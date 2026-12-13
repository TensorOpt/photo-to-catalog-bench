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

The Cohere and VLM connectors below build their requests and read their provider's response format
on top of the client; the client itself knows only HTTP, JSON, retries and the :class:`CallRecord`.
A client is single-threaded: the run uses one, and each ``data fetch`` worker thread owns its own.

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

import base64
import email.utils
import http.client
import json
import math
import os
import re
import selectors
import ssl
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from benchmark.common.cache import CacheScope, CallMeta
from benchmark.common.determinism import thaw
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import CallError, CallRecord, Caption, FailedAttempt
from benchmark.common.protocols import Captioner, Embedder, ImageEmbedder, RerankClient
from benchmark.config import (
    PIN_BEFORE_RUN,
    RERANK_BILLED_FIELD,
    ConfigError,
    EmbedConfig,
    HttpConfig,
    ProxyConfig,
    RerankConfig,
    Secret,
    VlmConfig,
    output_dimension_of,
)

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
#: Error codes of a failure with no complete response, retried under the policy of DESIGN.md §5.6.
_RETRYABLE_ERROR_CODES = ("timeout", "connection")
_KEEP_ALIVE_PARAM = re.compile(r"(timeout|max)\s*=\s*(\d+)", re.IGNORECASE)

_Target = tuple[str, str, int]  # (scheme, host, port)


class ProviderError(CallError):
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
    """Keep-alive HTTP(S) client with the retry policy of DESIGN.md §5.6 (DESIGN.md §10.3).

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
    def _retryable(error_code: str, status: int | None) -> bool:
        """Whether a failed attempt is retried (DESIGN.md §5.6): no complete response, 429 or 5xx."""
        if error_code in _RETRYABLE_ERROR_CODES:
            return True
        return status is not None and (status == _RETRY_STATUS_429 or status >= _RETRY_STATUS_MIN_5XX)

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
            retryable = self._retryable(error_code, status)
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
        range_start: int | None = None,
    ) -> None:
        """Stream ``url`` to ``<dest>.part`` and rename it to ``dest`` once it has ``expected_size`` bytes.

        Never buffers a whole file. An existing ``.part`` resumes with ``Range: bytes=<size>-``: a
        ``206`` is appended, a ``200`` (range ignored) overwrites from the start, a ``416`` or a
        ``.part`` larger than ``expected_size`` restarts from zero. A stream that ends short is
        retried (connection evicted, resumed with ``Range``) under the retry policy of DESIGN.md
        §5.6 (429, 5xx, connection errors, timeouts); other 4xx fail at once. Raises
        :class:`ProviderError`; the ``.part`` file stays for the next run to resume.

        With ``range_start`` the file is the ``expected_size`` bytes of the object that begin at that
        offset (a member of an archive, DESIGN.md §3.1): every request carries
        ``Range: bytes=<range_start + part size>-<range_start + expected_size - 1>``, and a ``200``
        (the server ignored the range and would send the whole object) is an ``invalid_response``.
        """
        if range_start is not None and (range_start < 0 or expected_size <= 0):
            raise ValueError(f"a ranged download needs range_start >= 0 and expected_size > 0, got {range_start}, {expected_size}")
        target, path = self._split(url)
        # A resumable stream, not a whole-bytes write: it keeps its own ``.part`` then rename instead of
        # ``io_csv.write_bytes_atomic`` (DESIGN.md §3.1).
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
            if range_start is not None:
                request_headers["Range"] = f"bytes={range_start + offset}-{range_start + expected_size - 1}"
            elif offset > 0:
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
                    error_code, detail = self._stream_to_part(
                        streaming, part, offset, status, expected_size, range_start=range_start
                    )
                except BaseException:
                    # A local file error propagates unchanged; the body is unread, so the
                    # connection cannot serve another request.
                    self._evict(target)
                    raise
                if error_code == "":
                    self._finish(target, streaming)
                else:
                    self._evict(target)  # a short or unread stream: the connection is out of step
                if error_code in _RETRYABLE_ERROR_CODES:
                    status = None  # no complete response
            if error_code == "":
                os.replace(part, dest)
                return
            if error_code == "invalid_response":
                part.unlink(missing_ok=True)
                raise ProviderError(provider, status, url, detail, error_code=error_code)
            retryable = error_code == "short_stream" or self._retryable(error_code, status)
            delay = None
            if retryable and attempt < max_attempts:
                delay = self._backoff_or_stop(retry_after, attempt - 1, timeout_s)
            if delay is None:
                code = "connection" if error_code == "short_stream" else error_code
                raise ProviderError(provider, status, url, detail, error_code=code)
            logger.warning("%s %s (attempt %d/%d); retrying in %.1fs", provider, error_code, attempt, max_attempts, delay)
            self._sleep(delay)

    def get_bytes(
        self,
        url: str,
        *,
        timeout_s: float,
        headers: Mapping[str, str] | None = None,
        byte_range: tuple[int, int] | None = None,
        provider: str = "download",
    ) -> bytes:
        """GET a small body into memory: a listing page, a tar header, a metadata file.

        Retry policy of DESIGN.md §5.6: a body cut short, a timeout, a connection error, 429 and 5xx are
        retried with backoff; other 4xx fail at once. With ``byte_range=(first, last)`` (inclusive) the
        request carries ``Range: bytes=first-last`` and the answer must be a ``206`` whose
        ``Content-Range`` starts at ``first`` and whose body has exactly ``last - first + 1`` bytes; a
        ``200`` (range ignored) or anything else is an ``invalid_response``, not retried. Raises
        :class:`ProviderError`. Use :meth:`download` for anything large: this buffers the whole body.
        """
        target, path = self._split(url)
        request_headers = dict(headers or {})
        expected_status = 200
        if byte_range is not None:
            first, last = byte_range
            request_headers["Range"] = f"bytes={first}-{last}"
            expected_status = 206
        max_attempts = self._config.max_retries + 1
        for attempt in range(1, max_attempts + 1):
            exchange = _Exchange(self._perf)
            status: int | None = None
            error_code = ""
            detail = ""
            retry_after: str | None = None
            try:
                response = self._send(exchange, target, "GET", path, request_headers, None, timeout_s)
                status = response.status
                if status == expected_status:
                    body = response.read()  # IncompleteRead (an HTTPException) when the body is cut short
                    self._finish(target, response)
                    problem = self._range_problem(response, byte_range, len(body))
                    if problem is None:
                        return body
                    error_code, detail = "invalid_response", problem
                else:
                    raw = response.read(_MAX_ERROR_BODY + 1)
                    detail = raw[:_MAX_ERROR_BODY].decode("utf-8", errors="replace")
                    if len(raw) > _MAX_ERROR_BODY:
                        self._evict(target)
                    else:
                        self._finish(target, response)
                    retry_after = response.getheader("Retry-After")
                    error_code = "invalid_response" if status in (200, 206) else f"http_{status}"
            except (OSError, http.client.HTTPException) as exc:
                self._evict(target)
                error_code, detail = _error_code_of(exc), str(exc) or type(exc).__name__
                status = None  # no complete response
            retryable = error_code != "invalid_response" and self._retryable(error_code, status)
            delay = None
            if retryable and attempt < max_attempts:
                delay = self._backoff_or_stop(retry_after, attempt - 1, timeout_s)
            if delay is None:
                raise ProviderError(provider, status, url, detail, error_code=error_code)
            logger.warning("%s %s (attempt %d/%d); retrying in %.1fs", provider, error_code, attempt, max_attempts, delay)
            self._sleep(delay)
        raise AssertionError("unreachable: the loop returns or raises on its last attempt")

    @staticmethod
    def _range_problem(response: http.client.HTTPResponse, byte_range: tuple[int, int] | None, length: int) -> str | None:
        """Why a ``206`` answer is not the requested range, or ``None`` when it is."""
        if byte_range is None:
            return None
        first, last = byte_range
        content_range = response.getheader("Content-Range") or ""
        if not content_range.startswith(f"bytes {first}-{last}/"):
            return f"206 with Content-Range {content_range!r} for bytes {first}-{last}"
        if length != last - first + 1:
            return f"{length} bytes received for bytes {first}-{last}"
        return None

    @staticmethod
    def _stream_to_part(
        response: http.client.HTTPResponse,
        part: Path,
        offset: int,
        status: int | None,
        expected_size: int,
        *,
        range_start: int | None = None,
    ) -> tuple[str, str]:
        """Write the response body to ``part``; return ``("", "")`` on success, else an error code
        (``short_stream`` when the stream ended before ``expected_size``) and a detail text.
        ``range_start`` is the object offset of the file's first byte (a ranged download)."""
        if range_start is not None and status != 206:
            return "invalid_response", f"HTTP {status} to a range request: the server ignored the range"
        if status == 206:
            first = (range_start or 0) + offset
            content_range = response.getheader("Content-Range") or ""
            if not content_range.startswith(f"bytes {first}-"):
                return "invalid_response", f"206 with Content-Range {content_range!r} for offset {first}"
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



# --- Cohere connectors (DESIGN.md §4.1, §4.3, §10.3) -----------------------------------------

#: The ``input_type`` of query and catalog (document) inputs (DESIGN.md §4.1); the one home, also read by the verify commands
#: (the callers say ``query`` or ``document``).
INPUT_TYPES: Mapping[str, str] = {"query": "search_query", "document": "search_document"}

#: Usage field billing a text batch (``meta.billed_units``); the one home, also read by the verify commands.
TEXT_TOKEN_FIELD = "input_tokens"

#: unconfirmed until DESIGN.md §2 items 7 and 8: the response field with the model ID; the
#: responses are not documented to carry one, so ``model_id_returned`` is usually ``None``.
_MODEL_ID_FIELD = "model"

#: unconfirmed until DESIGN.md §2 item 7: the request field holding image data URLs.
_IMAGE_INPUT_FIELD = "images"
#: unconfirmed until DESIGN.md §2 item 7: the data URL prefix (prepared images are JPEG, §3.6).
_IMAGE_DATA_URL_PREFIX = "data:image/jpeg;base64,"
#: unconfirmed until DESIGN.md §2 item 7: the usage field billing an image batch.
IMAGE_TOKEN_FIELD = "image_tokens"


def is_proxy_cache_hit(cache_status: str | None) -> bool:
    """Whether a recorded ``X-Cache`` header says the model proxy answered from its cache (DESIGN.md §5.3).

    The first whitespace-separated token, upper-cased, ends in ``HIT`` (``HIT``, ``RefreshHit``) or is ``STALE``;
    no header, an empty one and ``MISS``, ``BYPASS``, ``EXPIRED`` and the like are not hits.
    """
    tokens = (cache_status or "").split()
    if not tokens:
        return False
    first = tokens[0].upper()
    return first.endswith("HIT") or first == "STALE"


def _image_inputs(images: Sequence[bytes]) -> dict[str, Any]:
    """The image part of an embed request body: base64 data URLs.

    The one place that knows the image request shape, unconfirmed until DESIGN.md §2 item 7.
    """
    return {
        _IMAGE_INPUT_FIELD: [_IMAGE_DATA_URL_PREFIX + base64.b64encode(image).decode("ascii") for image in images]
    }


def _invalid_response(provider: str, url: str, response: JsonResponse, message: str) -> ProviderError:
    """An ``invalid_response`` error for a call that succeeded at HTTP level (DESIGN.md §5.6)."""
    return ProviderError(provider, 200, url, message, error_code="invalid_response", record=response.record)


def _call_meta(response: JsonResponse, model_field: str) -> CallMeta:
    """The :class:`CallMeta` of a response: its record and the model ID it names, if any."""
    returned = response.body.get(model_field)
    return CallMeta(response.record, returned if isinstance(returned, str) else None)


def _number(value: Any) -> float | None:
    """``value`` as a float if it is a JSON number (not a bool), else ``None``."""
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


class _CohereConnector:
    """Shared Cohere plumbing: URL, bearer auth, timeout, counters and the last call's metadata.

    Every request goes through ``HttpClient.post_json``; the latency in the ``CallRecord`` is the
    only timing (DESIGN.md §5.3). The API key is read from its :class:`Secret` on the first call
    and never logged.
    """

    provider = "cohere"

    def __init__(
        self,
        http: HttpClient,
        *,
        base_url: str,
        api_path: str,
        api_key: Secret,
        model_id: str,
        timeout_s: float,
        via_proxy: bool,
        rate_limiter: RateLimiter | None,
    ) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._api_path = api_path
        self._url = self._base_url + api_path
        self._api_key = api_key
        self._bearer: str | None = None
        self._model_id = model_id
        self._timeout_s = timeout_s
        self._via_proxy = via_proxy
        self._rate_limiter = rate_limiter
        # Cost cross-check counters (the house ones); the build log and calls_{ts}.jsonl are the
        # source of truth for spend (DESIGN.md §10.3).
        self._n_calls = 0
        self._n_docs = 0
        self._n_tokens = 0
        self._last_call: CallMeta | None = None

    def counters(self) -> dict[str, int]:
        """The cost cross-check counters ``n_calls``, ``n_docs``, ``n_tokens`` (DESIGN.md §10.3)."""
        return {"n_calls": self._n_calls, "n_docs": self._n_docs, "n_tokens": self._n_tokens}

    def read_call(self) -> CallMeta | None:
        """The :class:`CallRecord` and returned model ID of the most recent API call, ``None`` before the first.

        A caching decorator reads it right after each inner call, which it keeps to one API
        request by chunking at :attr:`CohereEmbedder.text_batch_limit` or ``image_batch_limit``.
        """
        return self._last_call

    def _post(self, payload: Mapping[str, Any], *, n_docs: int) -> JsonResponse:
        if self._bearer is None:
            self._bearer = f"Bearer {self._api_key.value()}"
        response = self._http.post_json(
            self._url,
            payload,
            headers={"Authorization": self._bearer},
            provider=self.provider,
            timeout_s=self._timeout_s,
            via_proxy=self._via_proxy,
            usage_path=("meta", "billed_units"),
            rate_limiter=self._rate_limiter,
        )
        self._n_calls += 1
        self._n_docs += n_docs
        self._last_call = _call_meta(response, _MODEL_ID_FIELD)
        return response

    def _invalid(self, response: JsonResponse, message: str) -> ProviderError:
        return _invalid_response(self.provider, self._url, response, message)

    def _billed(self, response: JsonResponse, field_name: str) -> float:
        """The number under ``meta.billed_units.<field_name>``, or ``invalid_response``."""
        usage = response.record.usage
        value = _number(usage.get(field_name)) if usage is not None else None
        if value is None:
            raise self._invalid(response, f"meta.billed_units has no numeric {field_name!r}: {usage!r}")
        return value


class CohereEmbedder(_CohereConnector, Embedder, ImageEmbedder):
    """Cohere ``/v2/embed``: text and image embeddings, L2-normalised client-side (DESIGN.md §4.1).

    ``input_type`` is ``search_query`` for queries and ``search_document`` for catalog entries,
    for images too (as far as DESIGN.md §2 item 7 confirms). Every vector is checked against
    ``output_dimension`` (``invalid_response`` on a mismatch) and normalised to unit length, so
    catalog and query vectors never depend on what the API returns. Image tokens are the batch's
    ``meta.billed_units`` image field, informational for the counters; the raw usage is what the
    run records (DESIGN.md §5.4).
    """

    def __init__(
        self,
        config: EmbedConfig,
        http: HttpClient,
        *,
        timeout_s: float,
        via_proxy: bool = False,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        if config.embedding_type != "float":
            raise ConfigError(f"models.embed.embedding_type must be 'float', got {config.embedding_type!r}")
        super().__init__(
            http,
            base_url=config.base_url,
            api_path="/v2/embed",
            api_key=config.api_key,
            model_id=config.model_id,
            timeout_s=timeout_s,
            via_proxy=via_proxy,
            rate_limiter=rate_limiter,
        )
        self._config = config
        self.id = config.model_id

    @property
    def dim(self) -> int:
        return output_dimension_of(self._config)

    @property
    def text_batch_limit(self) -> int:
        """Most texts per API request (``batch_size_text``); the caching decorator chunks at it."""
        return self._config.batch_size_text

    @property
    def image_batch_limit(self) -> int:
        """Most images per API request: ``batch_size_image``, or 1 while it is null (DESIGN.md §9.6)."""
        return 1 if self._config.batch_size_image is None else self._config.batch_size_image

    def _request_params(self) -> dict[str, Any]:
        """Every request parameter besides the model, the inputs and ``input_type``.

        The one builder: the request body sends it (without the ``None`` entries, which are not
        sent) and :meth:`cache_scope` keys on all of it, so a parameter added here reaches both.
        """
        return {
            "output_dimension": self._config.output_dimension,
            "embedding_types": [self._config.embedding_type],
            "truncate": self._config.truncate,
        }

    def cache_scope(self, call_type: str, proxy: ProxyConfig) -> CacheScope:
        """The cache scope of this connector's ``embed_text`` or ``embed_image`` calls (DESIGN.md §5.9)."""
        if call_type not in ("embed_text", "embed_image"):
            raise ValueError(f"expected call type 'embed_text' or 'embed_image', got {call_type!r}")
        return CacheScope(
            call_type=call_type,
            provider=self.provider,
            api_path=self._api_path,
            base_url=self._base_url,
            model_id=self._model_id,
            params=self._request_params(),
            proxy_layer=proxy.layer,
            proxy_epoch=proxy.epoch,
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_texts(texts, "document")

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_texts(texts, "query")

    def embed_image_documents(self, images: Sequence[bytes]) -> list[list[float]]:
        return self._embed_images(images, "document")

    def embed_image_queries(self, images: Sequence[bytes]) -> list[list[float]]:
        return self._embed_images(images, "query")

    def _embed_texts(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        return self._embed_batched(
            texts, kind, self.text_batch_limit, lambda batch: {"texts": list(batch)}, TEXT_TOKEN_FIELD
        )

    def _embed_images(self, images: Sequence[bytes], kind: str) -> list[list[float]]:
        if not images:
            return []
        return self._embed_batched(images, kind, self.image_batch_limit, _image_inputs, IMAGE_TOKEN_FIELD)

    def _embed_batched(
        self,
        items: Sequence[Any],
        kind: str,
        batch_size: int,
        inputs: Callable[[Sequence[Any]], dict[str, Any]],
        token_field: str,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            payload: dict[str, Any] = {
                "model": self._model_id,
                **inputs(batch),
                "input_type": INPUT_TYPES[kind],
                **{name: value for name, value in self._request_params().items() if value is not None},
            }
            response = self._post(payload, n_docs=len(batch))
            vectors.extend(self._normalised_vectors(response, expected=len(batch)))
            self._n_tokens += int(self._billed(response, token_field))
        return vectors

    def _normalised_vectors(self, response: JsonResponse, *, expected: int) -> list[list[float]]:
        embeddings = response.body.get("embeddings")
        rows = embeddings.get(self._config.embedding_type) if isinstance(embeddings, Mapping) else None
        if not isinstance(rows, list):
            raise self._invalid(response, f"response has no embeddings.{self._config.embedding_type} list")
        if len(rows) != expected:
            raise self._invalid(response, f"expected {expected} vectors, got {len(rows)}")
        want = self._config.output_dimension
        vectors: list[list[float]] = []
        for position, row in enumerate(rows):
            if not isinstance(row, list) or not row or not all(_number(x) is not None for x in row):
                raise self._invalid(response, f"vector {position} is not a non-empty list of numbers")
            if want is None:
                want = len(row)  # verify commands: no dimension requested, the first vector sets it
            if len(row) != want:
                raise self._invalid(response, f"vector {position} has length {len(row)}, expected {want}")
            array = np.asarray(row, dtype=np.float64)
            norm = float(np.linalg.norm(array))
            if not math.isfinite(norm) or norm <= 0.0:
                raise self._invalid(response, f"vector {position} cannot be normalised (norm {norm})")
            vectors.append((array / norm).tolist())
        return vectors


class CohereReranker(_CohereConnector, RerankClient):
    """Cohere ``/v2/rerank``: one score per document, realigned to the input order (DESIGN.md §4.3).

    Requests a score for every document (``top_n = len(documents)``), places each score at its
    input ``index`` and raises ``invalid_response`` for a missing, duplicate or out-of-range index.
    With ``billing_unit`` set, every response must report that unit in ``meta.billed_units``.
    """

    def __init__(
        self,
        config: RerankConfig,
        http: HttpClient,
        *,
        timeout_s: float,
        via_proxy: bool = False,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        super().__init__(
            http,
            base_url=config.base_url,
            api_path="/v2/rerank",
            api_key=config.api_key,
            model_id=config.model_id,
            timeout_s=timeout_s,
            via_proxy=via_proxy,
            rate_limiter=rate_limiter,
        )
        self._config = config

    def _request_params(self) -> dict[str, Any]:
        """Every request parameter besides the model, the query, the documents and ``top_n``.

        The one builder of the body and of the cache scope (``top_n`` is the document count and
        enters the key through the decorator, DESIGN.md §5.9).
        """
        return {"max_tokens_per_doc": self._config.max_tokens_per_doc}

    def cache_scope(self, proxy: ProxyConfig) -> CacheScope:
        """The cache scope of this connector's ``rerank`` calls (DESIGN.md §5.9)."""
        return CacheScope(
            call_type="rerank",
            provider=self.provider,
            api_path=self._api_path,
            base_url=self._base_url,
            model_id=self._model_id,
            params=self._request_params(),
            proxy_layer=proxy.layer,
            proxy_epoch=proxy.epoch,
        )

    def rerank_scores(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        response = self._post(
            {
                "model": self._model_id,
                "query": query,
                "documents": list(documents),
                "top_n": len(documents),
                **self._request_params(),
            },
            n_docs=len(documents),
        )
        self._check_billing_unit(response)
        return self._realigned_scores(response, n_documents=len(documents))

    def _check_billing_unit(self, response: JsonResponse) -> None:
        unit = self._config.billing_unit
        if unit is None:
            return  # the verify commands run before DESIGN.md §2 item 8 sets it (DESIGN.md §9.6)
        field_name = RERANK_BILLED_FIELD[unit]  # the config parser admits only these units
        usage = response.record.usage
        if usage is None or _number(usage.get(field_name)) is None:
            raise self._invalid(
                response, f"billing_unit {unit!r} expects meta.billed_units.{field_name}, got {usage!r}"
            )

    def _realigned_scores(self, response: JsonResponse, *, n_documents: int) -> list[float]:
        results = response.body.get("results")
        if not isinstance(results, list):
            raise self._invalid(response, "response has no results list")
        scores: list[float | None] = [None] * n_documents
        for item in results:
            index = item.get("index") if isinstance(item, Mapping) else None
            score = _number(item.get("relevance_score")) if isinstance(item, Mapping) else None
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < n_documents:
                raise self._invalid(response, f"result index {index!r} is not in 0..{n_documents - 1}")
            if scores[index] is not None:
                raise self._invalid(response, f"result index {index} appears twice")
            if score is None or not math.isfinite(score):
                raise self._invalid(response, f"result {index} has no finite relevance_score")
            scores[index] = score
        missing = [index for index, score in enumerate(scores) if score is None]
        if missing:
            raise self._invalid(
                response,
                f"no score for input indices {missing[:10]} ({len(missing)} of {n_documents} documents unscored)",
            )
        return [score for score in scores if score is not None]


# --- VLM captioner connectors (DESIGN.md §4.2, §5.6, §10.3) ----------------------------------

#: Everything below marked ``unconfirmed until DESIGN.md §2 item 9`` is a fact about a provider's
#: API that is taken from its public documentation and not yet checked against the pinned model
#: (that needs paid calls). Each sits in one named place so the confirmation edits one line.

#: Request paths appended to ``base_url`` (DESIGN.md §10.3). The Gemini API version is
#: unconfirmed until DESIGN.md §2 item 9.
_OPENAI_PATH = "/chat/completions"
_ANTHROPIC_PATH = "/v1/messages"
_GEMINI_PATH = "/v1beta/models/{model_id}:generateContent"
#: ``anthropic-version`` header (DESIGN.md §10.3).
_ANTHROPIC_VERSION = "2023-06-01"
#: Where a refusal came from when the stop reason is not the signal (``Caption.refusal_source``).
_OPENAI_REFUSAL_SOURCE = "message.refusal"
_GEMINI_BLOCK_SOURCE = "promptFeedback.blockReason"
#: unconfirmed until DESIGN.md §2 item 9: prepared images are JPEG (DESIGN.md §3.6) and every
#: provider accepts it as base64 input.
_VLM_IMAGE_MEDIA_TYPE = "image/jpeg"
#: unconfirmed until DESIGN.md §2 item 9: the response field holding the model that answered.
_OPENAI_MODEL_FIELD = "model"
_ANTHROPIC_MODEL_FIELD = "model"
_GEMINI_MODEL_FIELD = "modelVersion"
#: unconfirmed until DESIGN.md §2 item 9: usage fields. OpenAI and Anthropic output counts already
#: include hidden reasoning; Gemini reports ``thoughtsTokenCount`` apart and bills it as output.
_OPENAI_INPUT_TOKENS = "prompt_tokens"
_OPENAI_OUTPUT_TOKENS = "completion_tokens"
_OPENAI_IMAGE_TOKENS = ("prompt_tokens_details", "image_tokens")
_ANTHROPIC_INPUT_TOKENS = "input_tokens"
_ANTHROPIC_OUTPUT_TOKENS = "output_tokens"
_GEMINI_INPUT_TOKENS = "promptTokenCount"
_GEMINI_OUTPUT_TOKENS = "candidatesTokenCount"
_GEMINI_THOUGHT_TOKENS = "thoughtsTokenCount"
_GEMINI_DETAILS = "promptTokensDetails"
_GEMINI_IMAGE_MODALITY = "IMAGE"


class _Stop(StrEnum):
    """What a provider's stop reason means for the caption (DESIGN.md §5.6)."""

    NORMAL = "normal"
    TOKEN_LIMIT = "token_limit"
    REFUSAL = "refusal"


@dataclass(frozen=True)
class _StopMap:
    """One provider's stop reasons, by meaning. Any other value is ``invalid_response``."""

    normal: frozenset[str]
    token_limit: frozenset[str]
    refusal: frozenset[str]

    def classify(self, reason: str) -> _Stop | None:
        if reason in self.normal:
            return _Stop.NORMAL
        if reason in self.token_limit:
            return _Stop.TOKEN_LIMIT
        if reason in self.refusal:
            return _Stop.REFUSAL
        return None


#: The mappings of DESIGN.md §5.6, confirmed against the pinned provider in DESIGN.md §2 item 9.
_OPENAI_STOPS = _StopMap(frozenset({"stop"}), frozenset({"length"}), frozenset({"content_filter"}))
_ANTHROPIC_STOPS = _StopMap(frozenset({"end_turn", "stop_sequence"}), frozenset({"max_tokens"}), frozenset({"refusal"}))
_GEMINI_STOPS = _StopMap(
    frozenset({"STOP"}),
    frozenset({"MAX_TOKENS"}),
    frozenset({"SAFETY", "IMAGE_SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}),
)


@dataclass(frozen=True)
class _Reply:
    """What a provider's response says about the caption, before the shared refusal rule."""

    text: str
    stop_reason: str
    stop: _Stop
    refusal_source: str | None = None


def _merge_extra_params(body: dict[str, Any], extra: Mapping[str, Any], path: str = "") -> None:
    """Merge ``extra`` into ``body`` recursively, thawing every value into fresh plain data.

    A key present in both with at least one non-mapping side is a ``ConfigError`` (DESIGN.md §10.3):
    the connector owns it. ``extra`` is never mutated nor aliased by ``body``.
    """
    for key, value in extra.items():
        where = f"{path}{key}"
        if key not in body:
            body[key] = thaw(value)
        elif isinstance(body[key], dict) and isinstance(value, Mapping):
            _merge_extra_params(body[key], value, where + ".")
        else:
            raise ConfigError(f"models.vlm.extra_params sets {where!r}, which the connector already sets")


class _VlmConnector(Captioner):
    """Shared VLM plumbing: one image plus the fixed prompt in, one :class:`Caption` out.

    A subclass states its provider's wire format: path, headers, request body, response reading,
    stop mapping and usage fields. This base owns what is common: the ``extra_params`` merge, the
    one POST through ``HttpClient.post_json`` (whose ``CallRecord.ms`` is the only timing,
    DESIGN.md §5.3), the API key read from its :class:`Secret` on the first call, the refusal and
    truncation rule of DESIGN.md §5.6 and :meth:`read_call`.

    A refusal is returned as ``Caption(refused=True)``; ``empty_output`` and every HTTP or format
    failure raise :class:`ProviderError`. Token counts are the total billed input and output of
    DESIGN.md §5.2; image tokens are informational and never added to the input.
    """

    provider: str
    _stops: _StopMap
    _usage_path: tuple[str, ...] = ("usage",)
    _model_field: str

    def __init__(self, config: VlmConfig, http: HttpClient, *, timeout_s: float, via_proxy: bool = False) -> None:
        self._http = http
        self._config = config
        self._base_url = config.base_url.rstrip("/")
        self._api_path = self._path(config.model_id)
        self._url = self._base_url + self._api_path
        self._timeout_s = timeout_s
        self._via_proxy = via_proxy
        self._prompt = config.prompt_file.read_text(encoding="utf-8")
        self._headers: dict[str, str] | None = None
        self._last_call: CallMeta | None = None
        self.id = config.model_id
        self._body("")  # a key set by extra_params and the connector is a ConfigError now, not mid-run

    # --- provider wire format -----------------------------------------------------------------
    def _path(self, model_id: str) -> str:
        raise NotImplementedError

    def _auth_headers(self, key: str) -> dict[str, str]:
        raise NotImplementedError

    @staticmethod
    def _connector_body(model_id: str, image_b64: str, media_type: str, params: Mapping[str, Any]) -> dict[str, Any]:
        """The request body: a function of the model ID, the image and its media type, and ``params`` only.

        One user message, image first, no system prompt. It reads nothing from the connector, so a
        setting reaches the request only through :meth:`_request_params` (and so the cache key).
        """
        raise NotImplementedError

    def _reply(self, response: JsonResponse) -> _Reply:
        raise NotImplementedError

    def _tokens(self, usage: Mapping[str, Any] | None) -> tuple[int | None, int | None, int | None]:
        """``(input, output, image)`` tokens of a usage object; ``None`` where not reported."""
        raise NotImplementedError

    # --- shared -------------------------------------------------------------------------------
    def read_call(self) -> CallMeta | None:
        """The :class:`CallRecord` and returned model ID of the most recent API call, ``None`` before the first."""
        return self._last_call

    def cache_scope(self, proxy: ProxyConfig) -> CacheScope:
        """The cache scope of this connector's ``vlm`` calls (DESIGN.md §5.9).

        Holds the full prompt text and every setting that can change the output; the secret and the
        image are not part of it (the image enters the key as its SHA-512).
        """
        return CacheScope(
            call_type="vlm",
            provider=self.provider,
            api_path=self._api_path,
            base_url=self._base_url,
            model_id=self.id,
            params=self._request_params(),
            proxy_layer=proxy.layer,
            proxy_epoch=proxy.epoch,
        )

    def _request_params(self) -> dict[str, Any]:
        """Every setting that can change the request, apart from the image.

        The one builder: :meth:`_body` builds the request from it and :meth:`cache_scope` keys on
        all of it, so a parameter added here reaches both.
        """
        return {
            "prompt": self._prompt,
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_tokens,
            "max_tokens_field": self._config.max_tokens_field,
            "extra_params": self._config.extra_params,
        }

    def _body(self, image_b64: str) -> dict[str, Any]:
        params = self._request_params()
        body = self._connector_body(self.id, image_b64, _VLM_IMAGE_MEDIA_TYPE, params)
        _merge_extra_params(body, params["extra_params"])
        return body

    def caption(self, image_bytes: bytes) -> Caption:
        if self._headers is None:
            self._headers = self._auth_headers(self._config.api_key.value())
        response = self._http.post_json(
            self._url,
            self._body(base64.b64encode(image_bytes).decode("ascii")),
            headers=self._headers,
            provider=self.provider,
            timeout_s=self._timeout_s,
            via_proxy=self._via_proxy,
            usage_path=self._usage_path,
        )
        self._last_call = _call_meta(response, self._model_field)
        reply = self._reply(response)
        input_tokens, output_tokens, image_tokens = self._tokens(response.record.usage)
        refused = reply.stop is _Stop.REFUSAL
        truncated = reply.stop is _Stop.TOKEN_LIMIT
        if not refused and not reply.text.strip():
            if truncated:
                # Typically hidden reasoning used the whole budget; the same settings give the same result.
                raise ProviderError(
                    self.provider,
                    200,
                    self._url,
                    f"stopped at the token limit ({reply.stop_reason}) without visible text",
                    error_code="empty_output",
                    record=response.record,
                )
            refused = True
        return Caption(
            text=reply.text,
            truncated=truncated and not refused,
            refused=refused,
            stop_reason=reply.stop_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            image_tokens=image_tokens,
            record=response.record,
            refusal_source=reply.refusal_source,
        )

    def _invalid(self, response: JsonResponse, message: str) -> ProviderError:
        return _invalid_response(self.provider, self._url, response, message)

    def _stop(self, response: JsonResponse, reason: Any) -> _Stop:
        """The meaning of the provider's stop reason; an unknown or missing one is ``invalid_response``."""
        stop = self._stops.classify(reason) if isinstance(reason, str) else None
        if stop is None:
            raise self._invalid(response, f"unknown or missing stop reason {reason!r}")
        return stop

    def _count(self, usage: Mapping[str, Any] | None, name: str) -> int | None:
        value = _number(usage.get(name)) if usage is not None else None
        return None if value is None else int(value)


class OpenAiCaptioner(_VlmConnector):
    """OpenAI-compatible ``/chat/completions`` (DESIGN.md §10.3).

    Bearer auth; the token limit goes in the field named by ``models.vlm.max_tokens_field``.
    Refusal: ``finish_reason == "content_filter"`` or a truthy ``message.refusal``; token limit:
    ``finish_reason == "length"``. ``completion_tokens`` already includes reasoning.
    """

    provider = "openai"
    _stops = _OPENAI_STOPS
    _model_field = _OPENAI_MODEL_FIELD

    def _path(self, model_id: str) -> str:
        return _OPENAI_PATH

    def _auth_headers(self, key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}"}

    @staticmethod
    def _connector_body(model_id: str, image_b64: str, media_type: str, params: Mapping[str, Any]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_b64}"}},
                        {"type": "text", "text": params["prompt"]},
                    ],
                }
            ],
            params["max_tokens_field"]: params["max_tokens"],
        }
        if params["temperature"] is not None:
            body["temperature"] = params["temperature"]
        return body

    def _reply(self, response: JsonResponse) -> _Reply:
        choices = response.body.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, Mapping):
            raise self._invalid(response, "response has no choices[0]")
        finish = choice.get("finish_reason")
        stop = self._stop(response, finish)
        message = choice.get("message", {})
        if not isinstance(message, Mapping):
            raise self._invalid(response, "choices[0].message is not an object")
        text = message.get("content", "")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise self._invalid(response, "choices[0].message.content is not a string")
        if message.get("refusal"):  # some compatible servers send "" instead of null
            return _Reply(text, str(finish), _Stop.REFUSAL, _OPENAI_REFUSAL_SOURCE)
        return _Reply(text, str(finish), stop)

    def _tokens(self, usage: Mapping[str, Any] | None) -> tuple[int | None, int | None, int | None]:
        details = _walk(usage, _OPENAI_IMAGE_TOKENS[:-1]) if usage is not None else None
        return (
            self._count(usage, _OPENAI_INPUT_TOKENS),
            self._count(usage, _OPENAI_OUTPUT_TOKENS),
            self._count(details, _OPENAI_IMAGE_TOKENS[-1]),
        )


class AnthropicCaptioner(_VlmConnector):
    """Anthropic Messages API, ``/v1/messages`` (DESIGN.md §10.3).

    ``x-api-key`` plus ``anthropic-version``; the token limit is always ``max_tokens``. The caption
    is the concatenation of ``text`` blocks; ``thinking`` and ``redacted_thinking`` blocks are
    skipped. Refusal: ``stop_reason == "refusal"``; token limit: ``"max_tokens"``. ``output_tokens``
    already includes thinking; image tokens are not reported separately.
    """

    provider = "anthropic"
    _stops = _ANTHROPIC_STOPS
    _model_field = _ANTHROPIC_MODEL_FIELD

    def _path(self, model_id: str) -> str:
        return _ANTHROPIC_PATH

    def _auth_headers(self, key: str) -> dict[str, str]:
        return {"x-api-key": key, "anthropic-version": _ANTHROPIC_VERSION}

    @staticmethod
    def _connector_body(model_id: str, image_b64: str, media_type: str, params: Mapping[str, Any]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model_id,
            "max_tokens": params["max_tokens"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": media_type, "data": image_b64},
                        },
                        {"type": "text", "text": params["prompt"]},
                    ],
                }
            ],
        }
        if params["temperature"] is not None:
            body["temperature"] = params["temperature"]
        return body

    def _reply(self, response: JsonResponse) -> _Reply:
        reason = response.body.get("stop_reason")
        stop = self._stop(response, reason)
        blocks = response.body.get("content", [])
        if not isinstance(blocks, list):
            raise self._invalid(response, "content is not a list")
        texts: list[str] = []
        for block in blocks:
            if isinstance(block, Mapping) and block.get("type") == "text":
                text = block.get("text", "")
                if not isinstance(text, str):
                    raise self._invalid(response, "a text block has no string text")
                texts.append(text)
        return _Reply("".join(texts), str(reason), stop)

    def _tokens(self, usage: Mapping[str, Any] | None) -> tuple[int | None, int | None, int | None]:
        return self._count(usage, _ANTHROPIC_INPUT_TOKENS), self._count(usage, _ANTHROPIC_OUTPUT_TOKENS), None


class GeminiCaptioner(_VlmConnector):
    """Google Gemini ``generateContent`` (DESIGN.md §10.3).

    The key goes only in ``x-goog-api-key``, never in the URL, because ``ProviderError`` and the log
    record the URL. The token limit is ``generationConfig.maxOutputTokens``. ``promptFeedback.
    blockReason`` is checked first (``candidates`` is often absent on a prompt-level block); a
    candidate without ``content`` or ``parts`` reads with empty defaults. The caption is the
    concatenation of the parts without ``"thought": true``. Output tokens are ``candidatesTokenCount
    + thoughtsTokenCount`` (a missing count is 0, none reported gives ``None``), since Gemini bills
    thinking as output but reports it apart; image tokens come from ``promptTokensDetails`` and are
    already inside the input total.
    """

    provider = "gemini"
    _stops = _GEMINI_STOPS
    _usage_path = ("usageMetadata",)
    _model_field = _GEMINI_MODEL_FIELD

    def _path(self, model_id: str) -> str:
        return _GEMINI_PATH.format(model_id=model_id)

    def _auth_headers(self, key: str) -> dict[str, str]:
        return {"x-goog-api-key": key}

    @staticmethod
    def _connector_body(model_id: str, image_b64: str, media_type: str, params: Mapping[str, Any]) -> dict[str, Any]:
        generation: dict[str, Any] = {"maxOutputTokens": params["max_tokens"]}
        if params["temperature"] is not None:
            generation["temperature"] = params["temperature"]
        return {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": media_type, "data": image_b64}},
                        {"text": params["prompt"]},
                    ],
                }
            ],
            "generationConfig": generation,
        }

    def _reply(self, response: JsonResponse) -> _Reply:
        feedback = response.body.get("promptFeedback")
        block = feedback.get("blockReason") if isinstance(feedback, Mapping) else None
        if block:
            return _Reply("", str(block), _Stop.REFUSAL, _GEMINI_BLOCK_SOURCE)
        candidates = response.body.get("candidates")
        candidate = candidates[0] if isinstance(candidates, list) and candidates else None
        if not isinstance(candidate, Mapping):
            raise self._invalid(response, "response has no candidates[0] and no promptFeedback.blockReason")
        reason = candidate.get("finishReason")
        stop = self._stop(response, reason)
        content = candidate.get("content") or {}  # missing or null: empty default
        parts = (content.get("parts") or []) if isinstance(content, Mapping) else None
        if not isinstance(parts, list):
            raise self._invalid(response, "candidates[0].content.parts is not a list")
        texts: list[str] = []
        for part in parts:
            if isinstance(part, Mapping) and "text" in part and not part.get("thought"):
                if not isinstance(part["text"], str):
                    raise self._invalid(response, "a part has a non-string text")
                texts.append(part["text"])
        return _Reply("".join(texts), str(reason), stop)

    def _tokens(self, usage: Mapping[str, Any] | None) -> tuple[int | None, int | None, int | None]:
        candidates = self._count(usage, _GEMINI_OUTPUT_TOKENS)
        thoughts = self._count(usage, _GEMINI_THOUGHT_TOKENS)
        output = None if candidates is None and thoughts is None else (candidates or 0) + (thoughts or 0)
        image: int | None = None
        details = usage.get(_GEMINI_DETAILS) if usage is not None else None
        if isinstance(details, list):
            for entry in details:
                if isinstance(entry, Mapping) and entry.get("modality") == _GEMINI_IMAGE_MODALITY:
                    image = self._count(entry, "tokenCount")
        return self._count(usage, _GEMINI_INPUT_TOKENS), output, image


def make_captioner(
    config: VlmConfig, http: HttpClient, *, timeout_s: float, via_proxy: bool = False
) -> OpenAiCaptioner | AnthropicCaptioner | GeminiCaptioner:
    """The connector for ``config.provider``; ``ConfigError`` for ``PIN_BEFORE_RUN`` or an unknown one."""
    match config.provider:
        case "openai":
            return OpenAiCaptioner(config, http, timeout_s=timeout_s, via_proxy=via_proxy)
        case "anthropic":
            return AnthropicCaptioner(config, http, timeout_s=timeout_s, via_proxy=via_proxy)
        case "gemini":
            return GeminiCaptioner(config, http, timeout_s=timeout_s, via_proxy=via_proxy)
        case _:
            raise ConfigError(
                f"models.vlm.provider is {config.provider!r}; expected one of openai, anthropic, gemini "
                f"(the VLM must be pinned, not {PIN_BEFORE_RUN})"
            )
