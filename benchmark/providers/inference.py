"""Persistent-connection HTTP client for every API call and download (DESIGN.md §5.3, §5.6, §10.3).

Stdlib only (``http.client``, ``ssl``, ``selectors``), no provider SDK (DESIGN.md §9.1).
One :class:`HttpClient` keeps one kept-alive connection per ``(scheme, host, port)`` for its whole
life, so a call does not pay a TCP and TLS handshake and the timed region is always one request and
one response on an open connection:

- every new connection is opened by an explicit ``connect()`` before the timer starts
  (``http.client`` would otherwise connect lazily inside ``request()``);
- a pooled connection is checked for a server-side close before the timer (:func:`_is_healthy`);
- a reused connection that fails before any response byte is replaced and the request resent once,
  still without counting a failed attempt (``stale_reconnects``).

The connectors (Cohere, VLM) build their requests and read their provider's response format; this
module knows only HTTP, JSON, retries and the :class:`CallRecord`. A client is single-threaded: the
run uses one, and each ``data fetch`` worker thread owns its own.

Probe findings (Python 3.13.18, OpenSSL 3.x, 2026-12-12; ``scratch/``):

- ``SSLSocket.recv(1)`` with timeout 0 on a healthy idle TLS connection raises ``SSLWantReadError``,
  also after a TLS 1.3 key update (``openssl s_server``, command ``k``) made the socket readable;
  after a server-side close it gives ``b""`` (close notification), ``ConnectionResetError`` or
  ``SSLEOFError``.
- A read that exceeds the socket timeout raises ``TimeoutError``, not an ``ssl.SSLError``.
- ``HTTPResponse.read(amt)`` on a body cut short returns the short data and then ``b""`` without an
  exception, whereas ``read()`` raises ``IncompleteRead``; so streams are checked by byte count.
"""

from __future__ import annotations

import email.utils
import http.client
import json
import os
import re
import selectors
import ssl
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from benchmark.common.logging_setup import get_logger
from benchmark.common.models import CallRecord, FailedAttempt
from benchmark.config import HttpConfig

logger = get_logger(__name__)

#: Statuses retried (DESIGN.md §5.6): 429 and every 5xx.
_RETRY_STATUS_MIN_5XX = 500
_RETRY_STATUS_429 = 429
#: Error response bodies are bounded; a longer one is truncated and its connection evicted.
_MAX_ERROR_BODY = 1024 * 1024
#: Download read size.
_DOWNLOAD_CHUNK = 256 * 1024
#: A pooled connection is replaced this long before the server's ``Keep-Alive: timeout=`` (s).
_KEEP_ALIVE_MARGIN_S = 1.0
#: Backoff jitter: the computed backoff is multiplied by ``1 + _JITTER_FRACTION * U[0, 1)``.
_JITTER_FRACTION = 0.25
#: Exceptions that, on a reused connection and before any response byte, mean the server had
#: already closed it (DESIGN.md §10.3). ``RemoteDisconnected`` is also a ``ConnectionResetError``.
_STALE_ERRORS = (
    http.client.RemoteDisconnected,
    ConnectionResetError,
    BrokenPipeError,
    ssl.SSLError,
)
_KEEP_ALIVE_PARAM = re.compile(r"(timeout|max)\s*=\s*(\d+)", re.IGNORECASE)

_Target = tuple[str, str, int]  # (scheme, host, port)


class ProviderError(RuntimeError):
    """A request failed unrecoverably; carries the raw context for inspection (DESIGN.md §5.6).

    ``status`` is the HTTP status (``None`` without a response); ``body`` the raw response body
    (bounded) or the connection error text, truncated in the message and whole on the attribute;
    ``error_code`` one of the scalar codes of DESIGN.md §5.6; ``record`` the :class:`CallRecord` of
    the failed call (attempts and failed attempts), ``None`` for downloads and non-HTTP failures.
    """

    def __init__(
        self,
        provider: str,
        status: int | None,
        url: str,
        body: str,
        *,
        error_code: str,
        record: CallRecord | None = None,
    ) -> None:
        self.provider = provider
        self.status = status
        self.url = url
        self.body = body
        self.error_code = error_code
        self.record = record
        status_str = "no HTTP response" if status is None else f"HTTP {status}"
        super().__init__(f"{provider} request to {url} failed ({status_str}, {error_code}): {body[:500]}")


class RateLimiter:
    """Single-thread request spacing from ``http.index_rate_limit_rps`` (DESIGN.md §5.6, §10.3).

    Enforces a minimum interval of ``1 / requests_per_second`` between successive :meth:`acquire`
    calls on a monotonic clock. ``None`` disables it. Only ``index build`` constructs one; ``run``
    never does, so no timed region ever includes a limiter wait.
    """

    def __init__(
        self,
        requests_per_second: float | None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if requests_per_second is not None and requests_per_second <= 0:
            raise ValueError(f"requests_per_second must be positive or None, got {requests_per_second}")
        self._min_interval_s = 0.0 if requests_per_second is None else 1.0 / requests_per_second
        self._sleep = sleep
        self._monotonic = monotonic
        self._next_allowed = 0.0

    def acquire(self) -> None:
        if self._min_interval_s <= 0.0:
            return
        now = self._monotonic()
        if now < self._next_allowed:
            self._sleep(self._next_allowed - now)
            now = self._next_allowed
        self._next_allowed = now + self._min_interval_s


def _retry_after_seconds(value: str, wall_clock: Callable[[], float]) -> float | None:
    """``Retry-After`` as seconds from now (integer seconds or an RFC 9110 HTTP date), else ``None``."""
    text = value.strip()
    if re.fullmatch(r"\d+", text):
        return float(text)
    try:
        when = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)  # asctime format and "-0000" carry no zone: HTTP dates are UTC
    return max(0.0, when.timestamp() - wall_clock())


def _retry_delay(
    retry_after: str | None,
    retry_index: int,
    *,
    base_s: float,
    cap_s: float,
    timeout_s: float,
    rng: np.random.Generator,
    wall_clock: Callable[[], float] = time.time,
) -> float | None:
    """Seconds to wait before retry number ``retry_index`` (from 0), or ``None`` to stop retrying.

    A server ``Retry-After`` is honoured as asked, never capped, when it is at most ``timeout_s``
    (the call type's timeout); a longer one (an hourly quota) returns ``None`` so the call fails
    with its HTTP error code (DESIGN.md §5.6). Otherwise: exponential backoff ``base_s * 2**k``
    with jitter, capped at ``cap_s`` (the cap applies to the computed backoff only).
    """
    if retry_after is not None:
        seconds = _retry_after_seconds(retry_after, wall_clock)
        if seconds is not None:
            return seconds if seconds <= timeout_s else None
        logger.warning("unparseable Retry-After %r; using backoff", retry_after)
    jitter = 1.0 + _JITTER_FRACTION * float(rng.random())
    return min(base_s * (2**retry_index) * jitter, cap_s)


@dataclass(frozen=True)
class JsonResponse:
    """The parsed JSON object of a successful call and its :class:`CallRecord`."""

    body: dict[str, Any]
    record: CallRecord


@dataclass
class _Pooled:
    """One pooled connection and what the server told us about keeping it."""

    conn: http.client.HTTPConnection
    last_response_end: float = 0.0
    requests_done: int = 0
    keep_alive_timeout_s: float | None = None
    keep_alive_max: int | None = None


@dataclass
class _Exchange:
    """State of one attempt's request and response, readable even when the attempt raised."""

    perf: Callable[[], int]
    attempt_start_ns: int = field(init=False)  # before any connect of this attempt
    started_ns: int | None = None  # None while the timer has not started (connect failed)
    reused: bool | None = None  # whether the connection came from the pool; set on first checkout
    stale_reconnects: int = 0

    def __post_init__(self) -> None:
        self.attempt_start_ns = self.perf()

    def success_ms(self, end_ns: int) -> float:
        """The timed region: request and response on an open connection (the connect is outside)."""
        assert self.started_ns is not None
        return (end_ns - self.started_ns) / 1e6

    def failed_ms(self, end_ns: int, *, first_attempt: bool) -> float:
        """A failed attempt's whole wall time (DESIGN.md §5.6): a connect that failed, or that a
        retry made, is included; only the connect before the first attempt's timer is not."""
        if self.started_ns is None or not first_attempt:
            return (end_ns - self.attempt_start_ns) / 1e6
        return (end_ns - self.started_ns) / 1e6


def _is_healthy(conn: http.client.HTTPConnection) -> bool:
    """Whether an idle pooled connection is still open (DESIGN.md §5.3). Never blocks.

    A socket that is not readable is healthy. A readable one is closed unless it is a TLS socket
    holding only post-handshake records (session tickets, key updates), which one non-blocking
    read through the TLS layer tells apart; raw bytes under TLS are never peeked.
    """
    sock = conn.sock
    if sock is None:
        return False
    with selectors.DefaultSelector() as selector:
        selector.register(sock, selectors.EVENT_READ)
        if not selector.select(0):
            return True
    if not isinstance(sock, ssl.SSLSocket):
        return False  # plain socket: readable means EOF, or bytes that nobody asked for
    sock.settimeout(0)
    try:
        sock.recv(1)
    except (ssl.SSLWantReadError, ssl.SSLWantWriteError):
        return True  # only TLS records were waiting; the connection is healthy
    except OSError:  # includes SSLZeroReturnError and SSLEOFError
        return False
    # Returned without an exception: b"" is a close (the same value follows a TLS close notification
    # and a bare TCP close); an application byte means the connection is out of step with HTTP.
    return False


def _error_code_of(exc: BaseException) -> str:
    return "timeout" if isinstance(exc, TimeoutError) else "connection"


class HttpClient:
    """Keep-alive HTTP(S) client with the retry policy of DESIGN.md §5.6 (§10.3).

    ``rng`` seeds the backoff jitter (``derive_rng(seed, "http_backoff")``); ``ssl_context`` lets a
    test trust a self-signed certificate; ``sleep``, ``monotonic`` and ``wall_clock`` are injectable
    so tests never wait for real.
    """

    def __init__(
        self,
        config: HttpConfig,
        *,
        rng: np.random.Generator,
        ssl_context: ssl.SSLContext | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        perf_counter_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self._config = config
        self._rng = rng
        self._ssl_context = ssl_context
        self._sleep = sleep
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._perf = perf_counter_ns
        self._pool: dict[_Target, _Pooled] = {}

    def close(self) -> None:
        """Close every pooled connection."""
        for target in list(self._pool):
            self._evict(target)

    # --- connection management (all before the timer) ------------------------------------

    @staticmethod
    def _split(url: str) -> tuple[_Target, str]:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"unsupported URL scheme or host: {parts.scheme!r} in {url!r}")
        port = parts.port or (443 if parts.scheme == "https" else 80)
        path = parts.path or "/"
        if parts.query:
            path = f"{path}?{parts.query}"
        return (parts.scheme, parts.hostname, port), path

    def _evict(self, target: _Target) -> None:
        pooled = self._pool.pop(target, None)
        if pooled is not None:
            pooled.conn.close()

    def _reusable(self, pooled: _Pooled) -> bool:
        if pooled.keep_alive_max is not None and pooled.requests_done >= pooled.keep_alive_max:
            return False
        if pooled.keep_alive_timeout_s is not None:
            idle_s = self._monotonic() - pooled.last_response_end
            if idle_s >= pooled.keep_alive_timeout_s - _KEEP_ALIVE_MARGIN_S:
                return False
        return _is_healthy(pooled.conn)

    def _checkout(self, target: _Target, timeout_s: float) -> tuple[_Pooled, bool]:
        """A connection to ``target`` set to this call type's timeout; ``True`` if it was pooled.

        A new connection is opened here by an explicit ``connect()``, so no handshake can land in
        the timed region. ``conn.timeout`` is set first because ``connect()`` creates the socket
        with it; a reused socket gets its timeout set directly.
        """
        pooled = self._pool.get(target)
        if pooled is not None and not self._reusable(pooled):
            self._evict(target)
            pooled = None
        if pooled is not None:
            pooled.conn.timeout = timeout_s
            assert pooled.conn.sock is not None
            pooled.conn.sock.settimeout(timeout_s)
            return pooled, True
        scheme, host, port = target
        conn: http.client.HTTPConnection
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=timeout_s, context=self._ssl_context)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
        try:
            conn.connect()
        except BaseException:
            conn.close()
            raise
        pooled = _Pooled(conn)
        self._pool[target] = pooled
        return pooled, False

    def _send(
        self,
        exchange: _Exchange,
        target: _Target,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_s: float,
    ) -> http.client.HTTPResponse:
        """Send one request and return its response, with the timer started just before sending.

        A reused connection that fails before any response byte is replaced and the request is
        resent at once, at most once per attempt, without backoff and without a failed attempt;
        the timer restarts and ``stale_reconnects`` counts it (DESIGN.md §5.3). Any other
        exception evicts the connection and propagates.
        """
        while True:
            pooled, reused = self._checkout(target, timeout_s)
            if exchange.reused is None:
                exchange.reused = reused
            exchange.started_ns = self._perf()
            try:
                pooled.conn.request(method, path, body=body, headers=dict(headers))
                return pooled.conn.getresponse()
            except TimeoutError:
                self._evict(target)
                raise
            except _STALE_ERRORS:
                self._evict(target)
                if not reused:
                    raise
                exchange.stale_reconnects += 1
            except BaseException:
                self._evict(target)
                raise

    def _finish(self, target: _Target, response: http.client.HTTPResponse) -> None:
        """Bookkeeping after a fully drained response: evict on ``Connection: close``, else note
        when it ended and the server's ``Keep-Alive`` limits."""
        pooled = self._pool.get(target)
        if pooled is None:
            return
        if response.will_close:
            self._evict(target)
            return
        pooled.requests_done += 1
        pooled.last_response_end = self._monotonic()
        pooled.keep_alive_timeout_s = None
        pooled.keep_alive_max = None
        for key, value in _KEEP_ALIVE_PARAM.findall(response.getheader("Keep-Alive") or ""):
            if key.lower() == "timeout":
                pooled.keep_alive_timeout_s = float(value)
            else:
                pooled.keep_alive_max = int(value)

    def _backoff_or_stop(self, retry_after: str | None, retry_index: int, timeout_s: float) -> float | None:
        return _retry_delay(
            retry_after,
            retry_index,
            base_s=self._config.backoff_base_s,
            cap_s=self._config.backoff_cap_s,
            timeout_s=timeout_s,
            rng=self._rng,
            wall_clock=self._wall_clock,
        )

    @staticmethod
    def _retryable_status(status: int) -> bool:
        return status == _RETRY_STATUS_429 or status >= _RETRY_STATUS_MIN_5XX

    # --- JSON calls ----------------------------------------------------------------------

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str],
        provider: str,
        timeout_s: float,
        via_proxy: bool = False,
        usage_path: Sequence[str] = ("usage",),
        rate_limiter: RateLimiter | None = None,
    ) -> JsonResponse:
        """POST ``payload`` as JSON and return the parsed object with its :class:`CallRecord`.

        ``headers`` carries the provider's authentication (never logged). ``timeout_s`` is this
        call type's timeout (DESIGN.md §5.6); it also bounds an honoured ``Retry-After``.
        ``via_proxy`` sends ``Cache-Control: no-cache`` and records the response's ``X-Cache`` as
        ``cache_status``; without it ``X-Cache`` is ignored (DESIGN.md §5.3). ``usage_path`` walks
        the response to the raw usage block (``None`` when absent).

        ``ms`` is the successful attempt's request plus response time on an open connection;
        ``ms_incl_retries`` adds the failed attempts' time and the backoff waits. Raises
        :class:`ProviderError` (with the failed call's record) when the call fails for good.
        """
        target, path = self._split(url)
        data = json.dumps(payload).encode("utf-8")
        request_headers = {**headers, "Content-Type": "application/json"}
        if via_proxy:
            request_headers["Cache-Control"] = "no-cache"
        failed: list[FailedAttempt] = []
        call_start_ns: int | None = None  # start of the first attempt's timed region
        stale_total = 0
        max_attempts = self._config.max_retries + 1
        for attempt in range(1, max_attempts + 1):
            if rate_limiter is not None:
                rate_limiter.acquire()
            exchange = _Exchange(self._perf)
            status: int | None = None
            error_code: str
            body_text = ""
            retry_after: str | None = None
            cache_status: str | None = None
            parsed: dict[str, Any] | None = None
            try:
                response = self._send(exchange, target, "POST", path, request_headers, data, timeout_s)
                status = response.status
                ok = 200 <= status < 300
                raw = response.read() if ok else response.read(_MAX_ERROR_BODY + 1)
                end_ns = self._perf()
                if not ok and len(raw) > _MAX_ERROR_BODY:
                    raw = raw[:_MAX_ERROR_BODY]
                    self._evict(target)  # the rest of the body is unread
                else:
                    self._finish(target, response)
                retry_after = None if ok else response.getheader("Retry-After")
                cache_status = response.getheader("X-Cache") if via_proxy else None
                body_text = raw.decode("utf-8", errors="replace")
                if ok:
                    parsed = self._parse_object(body_text)
                    error_code = "" if parsed is not None else "invalid_response"
                else:
                    error_code = f"http_{status}"
            except (OSError, http.client.HTTPException) as exc:
                # TimeoutError is an OSError; IncompleteRead and BadStatusLine are HTTPExceptions.
                self._evict(target)
                end_ns = self._perf()
                status = None  # no complete response, whatever status line arrived first
                error_code = _error_code_of(exc)
                body_text = str(exc) or type(exc).__name__
            stale_total += exchange.stale_reconnects
            if call_start_ns is None:
                # A connect that failed on the first attempt is part of the call; a successful one is not.
                call_start_ns = exchange.attempt_start_ns if exchange.started_ns is None else exchange.started_ns
            total_ms = (end_ns - call_start_ns) / 1e6
            if error_code == "":
                assert parsed is not None and exchange.started_ns is not None
                ms = exchange.success_ms(end_ns)
                record = CallRecord(
                    attempts=attempt,
                    failed_attempts=tuple(failed),
                    ms=ms,
                    ms_incl_retries=total_ms,
                    usage=_walk(parsed, usage_path),
                    connection_reused=exchange.reused,
                    stale_reconnects=stale_total,
                    error_code=None,
                    cache_status=cache_status,
                )
                return JsonResponse(parsed, record)
            ms = exchange.failed_ms(end_ns, first_attempt=attempt == 1)
            failed.append(FailedAttempt(attempt, error_code, status, ms))
            retryable = error_code in ("timeout", "connection") or (
                status is not None and self._retryable_status(status)
            )
            delay: float | None = None
            if retryable and attempt < max_attempts:
                delay = self._backoff_or_stop(retry_after, attempt - 1, timeout_s)
            if delay is None:
                record = CallRecord(
                    attempts=attempt,
                    failed_attempts=tuple(failed),
                    ms=None,
                    ms_incl_retries=total_ms,
                    usage=None,
                    connection_reused=None,
                    stale_reconnects=stale_total,
                    error_code=error_code,
                    cache_status=cache_status,
                )
                raise ProviderError(provider, status, url, body_text, error_code=error_code, record=record)
            logger.warning(
                "%s %s (attempt %d/%d); retrying in %.1fs: %s",
                provider, error_code, attempt, max_attempts, delay, body_text[:200],
            )
            self._sleep(delay)
        raise AssertionError("unreachable: the loop returns or raises on its last attempt")

    @staticmethod
    def _parse_object(text: str) -> dict[str, Any] | None:
        try:
            value = json.loads(text)
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    # --- downloads -----------------------------------------------------------------------

    def download(
        self,
        url: str,
        dest: Path,
        *,
        expected_size: int,
        timeout_s: float,
        headers: Mapping[str, str] | None = None,
        provider: str = "download",
    ) -> None:
        """Stream ``url`` to ``<dest>.part`` and rename it to ``dest`` once it has ``expected_size`` bytes.

        Never buffers a whole file. An existing ``.part`` resumes with ``Range: bytes=<size>-``: a
        ``206`` is appended, a ``200`` (range ignored) overwrites from the start, a ``416`` or a
        ``.part`` larger than ``expected_size`` restarts from zero. A stream that ends short is
        retried (connection evicted, resumed with ``Range``) under the retry policy of DESIGN.md
        §5.6 (429, 5xx, connection errors, timeouts); other 4xx fail at once. Raises
        :class:`ProviderError`; the ``.part`` file stays for the next run to resume.
        """
        target, path = self._split(url)
        part = dest.with_name(dest.name + ".part")
        max_attempts = self._config.max_retries + 1
        attempt = 0
        restarted = False
        while True:
            if part.exists() and part.stat().st_size > expected_size:
                part.unlink()
            offset = part.stat().st_size if part.exists() else 0
            if offset == expected_size and part.exists():
                os.replace(part, dest)
                return
            attempt += 1
            request_headers = dict(headers or {})
            if offset > 0:
                request_headers["Range"] = f"bytes={offset}-"
            exchange = _Exchange(self._perf)
            status: int | None = None
            error_code = ""
            detail = ""
            retry_after: str | None = None
            streaming: http.client.HTTPResponse | None = None
            try:
                response = self._send(exchange, target, "GET", path, request_headers, None, timeout_s)
                status = response.status
                if status in (200, 206):
                    streaming = response  # streamed below, outside this network-only try
                elif status == 416 and offset > 0 and not restarted:
                    response.read(_MAX_ERROR_BODY)
                    self._finish(target, response)
                    part.unlink()
                    restarted = True
                    attempt -= 1  # restarting is not a failed attempt
                    continue
                else:
                    raw = response.read(_MAX_ERROR_BODY + 1)
                    detail = raw[:_MAX_ERROR_BODY].decode("utf-8", errors="replace")
                    if len(raw) > _MAX_ERROR_BODY:
                        self._evict(target)
                    else:
                        self._finish(target, response)
                    error_code = f"http_{status}"
                    retry_after = response.getheader("Retry-After")
            except (OSError, http.client.HTTPException) as exc:
                self._evict(target)
                error_code, detail = _error_code_of(exc), str(exc) or type(exc).__name__
                status = None
            if streaming is not None:
                try:
                    error_code, detail = self._stream_to_part(streaming, part, offset, status, expected_size)
                except BaseException:
                    # A local file error propagates unchanged; the body is unread, so the
                    # connection cannot serve another request.
                    self._evict(target)
                    raise
                if error_code == "":
                    self._finish(target, streaming)
                else:
                    self._evict(target)  # a short or unread stream: the connection is out of step
                if error_code in ("timeout", "connection"):
                    status = None  # no complete response
            if error_code == "":
                os.replace(part, dest)
                return
            if error_code == "invalid_response":
                part.unlink(missing_ok=True)
                raise ProviderError(provider, status, url, detail, error_code=error_code)
            retryable = error_code in ("timeout", "connection", "short_stream") or (
                status is not None and self._retryable_status(status)
            )
            delay = None
            if retryable and attempt < max_attempts:
                delay = self._backoff_or_stop(retry_after, attempt - 1, timeout_s)
            if delay is None:
                code = "connection" if error_code == "short_stream" else error_code
                raise ProviderError(provider, status, url, detail, error_code=code)
            logger.warning("%s %s (attempt %d/%d); retrying in %.1fs", provider, error_code, attempt, max_attempts, delay)
            self._sleep(delay)

    @staticmethod
    def _stream_to_part(
        response: http.client.HTTPResponse, part: Path, offset: int, status: int | None, expected_size: int
    ) -> tuple[str, str]:
        """Write the response body to ``part``; return ``("", "")`` on success, else an error code
        (``short_stream`` when the stream ended before ``expected_size``) and a detail text."""
        if status == 206:
            content_range = response.getheader("Content-Range") or ""
            if not content_range.startswith(f"bytes {offset}-"):
                return "invalid_response", f"206 with Content-Range {content_range!r} for offset {offset}"
            mode = "ab"
        else:
            mode = "wb"
        written = offset if status == 206 else 0
        with part.open(mode) as out:  # file errors propagate: they are not network errors
            while True:
                try:
                    chunk = response.read(_DOWNLOAD_CHUNK)  # b"" at an early end, without an exception
                except (OSError, http.client.HTTPException) as exc:
                    return _error_code_of(exc), str(exc) or type(exc).__name__
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if written > expected_size:
                    break
        if written > expected_size:
            return "invalid_response", f"received more than the listed {expected_size} bytes"
        if written < expected_size:
            return "short_stream", f"stream ended after {written} of {expected_size} bytes"
        return "", ""


def _walk(value: Mapping[str, Any], path: Sequence[str]) -> Mapping[str, Any] | None:
    """The mapping at ``path`` inside ``value``, or ``None`` if any step is missing or not a mapping."""
    node: Any = value
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node if isinstance(node, Mapping) else None

