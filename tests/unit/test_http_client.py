"""HTTP client tests (DESIGN.md §5.3, §5.6, §10.3; the HTTP client bullets of §9.4).

Everything runs against local servers on 127.0.0.1 (plain HTTP, and TLS with a self-signed
certificate generated here with the ``openssl`` binary; TLS tests are skipped without it). Waits are
asserted on an injected ``sleep`` and clock, so nothing sleeps for real beyond fractions of a second.
"""

from __future__ import annotations

import calendar
import dataclasses
import email.utils
import http.client
import json
import logging
import os
import shutil
import socket
import ssl
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from benchmark.common.determinism import derive_rng
from benchmark.common.models import CallRecord
from benchmark.config import HttpConfig, HttpTimeouts, IndexRateLimits
from benchmark.providers.inference import (
    HttpClient,
    ProviderError,
    RateLimiter,
    _retry_delay,
    is_proxy_cache_hit,
)

# --- constants -------------------------------------------------------------------------------

LOOPBACK = "127.0.0.1"
OPENSSL = shutil.which("openssl")
TIMEOUT_S = 5.0  # generous socket timeout for calls that must not time out
HANDSHAKE_DELAY_S = 0.5
HANDSHAKE_TOLERANCE_MS = 400.0  # ms of a call must stay far below the 500 ms handshake delay
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 4.0
JITTER_MAX_FACTOR = 1.25  # the jitter multiplies the backoff by at most this much
TIME_ABS_TOL = 1e-6
SLEEP_ABS_TOL = 0.05
THREE_MB = 3 * 1024 * 1024
ONE_MB = 1024 * 1024
SETTLE_S = 0.1  # lets a server-side close reach the client socket on loopback
KEY_UPDATE_SETTLE_S = 0.5
WAIT_S = 5.0

OK_BODY = json.dumps({"ok": True, "usage": {"tokens": 7}}).encode()

BASE_CONFIG = HttpConfig(
    timeout_s=HttpTimeouts(vlm=60.0, embed=30.0, rerank=30.0),
    fetch_workers=1,
    max_retries=3,
    backoff_base_s=BACKOFF_BASE_S,
    backoff_cap_s=BACKOFF_CAP_S,
    index_rate_limit_per_min=IndexRateLimits(text=None, image=None),
)


# --- stub server -----------------------------------------------------------------------------


@dataclass
class Req:
    conn_id: int
    seq: int  # index of the request on its connection, from 0
    method: str
    path: str
    headers: dict[str, str]  # lower-case names
    body: bytes


@dataclass
class Reply:
    status: int = 200
    body: bytes = OK_BODY
    headers: dict[str, str] = field(default_factory=dict)
    content_length: int | None = None  # overrides the declared length (to cut a body short)
    close_after: bool = False  # close the socket after sending, without a Connection header
    drop: bool = False  # close the socket without sending anything
    delay_s: float = 0.0


Handler = Callable[[Req], Reply]


class StubServer:
    """A scripted HTTP/1.1 server: one thread per connection, the handler decides each reply."""

    def __init__(
        self,
        handler: Handler,
        *,
        ssl_context: ssl.SSLContext | None = None,
        handshake_delay_s: float = 0.0,
    ) -> None:
        self._handler = handler
        self._ssl_context = ssl_context
        self._handshake_delay_s = handshake_delay_s
        self.scheme = "https" if ssl_context else "http"
        self.accepted = 0
        self.requests: list[Req] = []
        self._conns: list[socket.socket] = []
        self._lock = threading.Lock()
        self._listener = socket.socket()
        self._listener.bind((LOOPBACK, 0))
        self._listener.listen(16)
        self.port: int = self._listener.getsockname()[1]
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def url(self, path: str = "/v1/call") -> str:
        return f"{self.scheme}://{LOOPBACK}:{self.port}{path}"

    def close_idle(self) -> None:
        """Close every open connection from the server side, as a load balancer would."""
        with self._lock:
            conns, self._conns = self._conns, []
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # already closed by the client or the handler
            conn.close()

    def stop(self) -> None:
        self._listener.close()
        self.close_idle()

    def _accept_loop(self) -> None:
        while True:
            try:
                raw, _ = self._listener.accept()
            except OSError:
                return  # listener closed by stop()
            with self._lock:
                conn_id = self.accepted
                self.accepted += 1
            threading.Thread(target=self._serve, args=(raw, conn_id), daemon=True).start()

    def _serve(self, raw: socket.socket, conn_id: int) -> None:
        try:
            sock: socket.socket = raw
            if self._ssl_context is not None:
                time.sleep(self._handshake_delay_s)
                sock = self._ssl_context.wrap_socket(raw, server_side=True)
            with self._lock:
                self._conns.append(sock)
            seq = 0
            while True:
                req = self._read_request(sock, conn_id, seq)
                if req is None:
                    return
                with self._lock:
                    self.requests.append(req)
                reply = self._handler(req)
                if reply.delay_s:
                    time.sleep(reply.delay_s)
                if reply.drop:
                    sock.close()
                    return
                sock.sendall(self._render(reply))
                if reply.close_after:
                    sock.close()
                    return
                seq += 1
        except OSError:
            return  # the client went away or the server closed the socket: nothing to report

    @staticmethod
    def _read_request(sock: socket.socket, conn_id: int, seq: int) -> Req | None:
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                return None
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        method, path, _version = lines[0].split(" ", 2)
        headers = {k.lower(): v.strip() for k, _, v in (line.partition(":") for line in lines[1:])}
        length = int(headers.get("content-length", "0"))
        while len(rest) < length:
            chunk = sock.recv(65536)
            if not chunk:
                return None
            rest += chunk
        return Req(conn_id, seq, method, path, headers, rest[:length])

    @staticmethod
    def _render(reply: Reply) -> bytes:
        length = len(reply.body) if reply.content_length is None else reply.content_length
        lines = [f"HTTP/1.1 {reply.status} X", f"Content-Length: {length}"]
        lines += [f"{k}: {v}" for k, v in reply.headers.items()]
        return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + reply.body


# --- fixtures --------------------------------------------------------------------------------


@dataclass
class Tls:
    server_context: ssl.SSLContext
    client_context: ssl.SSLContext
    cert: Path
    key: Path


@pytest.fixture(scope="session")
def tls(tmp_path_factory: pytest.TempPathFactory) -> Tls:
    if OPENSSL is None:
        pytest.skip("the openssl binary is needed to generate a self-signed certificate")
    directory = tmp_path_factory.mktemp("tls")
    cert, key = directory / "cert.pem", directory / "key.pem"
    subprocess.run(
        [
            OPENSSL, "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
            "-nodes", "-keyout", str(key), "-out", str(cert), "-days", "1",
            "-subj", "/CN=localhost", "-addext", f"subjectAltName=IP:{LOOPBACK}",
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(cert, key)
    return Tls(server_context, ssl.create_default_context(cafile=str(cert)), cert, key)


class Clock:
    """A settable monotonic clock."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Harness:
    """Builds clients and servers for one test and cleans up after it."""

    def __init__(self, scheme: str, tls_getter: Callable[[], Tls]) -> None:
        self.scheme = scheme
        self._tls_getter = tls_getter
        self.sleeps: list[float] = []
        self.perf_offset_ns = 0  # injected time added to the real perf counter
        self.clock = Clock()
        self.wall_now = 1_700_000_000.0
        self._servers: list[StubServer] = []
        self._clients: list[HttpClient] = []

    def server(self, handler: Handler, *, handshake_delay_s: float = 0.0) -> StubServer:
        context = self._tls_getter().server_context if self.scheme == "https" else None
        server = StubServer(handler, ssl_context=context, handshake_delay_s=handshake_delay_s)
        self._servers.append(server)
        return server

    def _sleep(self, seconds: float) -> None:
        """Record the wait and advance the injected perf clock instead of sleeping."""
        self.sleeps.append(seconds)
        self.advance_perf_ms(seconds * 1000.0)

    def advance_perf_ms(self, milliseconds: float) -> None:
        self.perf_offset_ns += int(milliseconds * 1e6)

    def perf_ns(self) -> int:
        return time.perf_counter_ns() + self.perf_offset_ns

    def client(self, **config_changes: Any) -> HttpClient:
        config = dataclasses.replace(BASE_CONFIG, **config_changes)
        context = self._tls_getter().client_context if self.scheme == "https" else None
        client = HttpClient(
            config,
            rng=derive_rng(7, "http_backoff"),
            ssl_context=context,
            sleep=self._sleep,
            monotonic=self.clock,
            wall_clock=lambda: self.wall_now,
            perf_counter_ns=self.perf_ns,
        )
        self._clients.append(client)
        return client

    def close(self) -> None:
        for client in self._clients:
            client.close()
        for server in self._servers:
            server.stop()


@pytest.fixture(params=["http", "https"])
def harness(request: pytest.FixtureRequest) -> Iterator[Harness]:
    """A harness for both schemes; the https variant is skipped without ``openssl``."""
    scheme: str = request.param
    h = Harness(scheme, lambda: request.getfixturevalue("tls"))
    if scheme == "https":
        request.getfixturevalue("tls")
    yield h
    h.close()


@pytest.fixture
def plain(request: pytest.FixtureRequest) -> Iterator[Harness]:
    h = Harness("http", lambda: request.getfixturevalue("tls"))
    yield h
    h.close()


@pytest.fixture
def secure(request: pytest.FixtureRequest) -> Iterator[Harness]:
    h = Harness("https", lambda: request.getfixturevalue("tls"))
    request.getfixturevalue("tls")
    yield h
    h.close()


def ok_handler(_req: Req) -> Reply:
    return Reply()


def post(
    client: HttpClient,
    server: StubServer,
    *,
    timeout_s: float = TIMEOUT_S,
    payload: dict[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[dict[str, Any], CallRecord]:
    result = client.post_json(
        server.url(),
        payload if payload is not None else {"q": 1},
        headers={"Authorization": "Bearer SECRET-KEY"},
        provider="stub",
        timeout_s=timeout_s,
        **kwargs,
    )
    return result.body, result.record


def failing_post(client: HttpClient, server: StubServer, **kwargs: Any) -> ProviderError:
    with pytest.raises(ProviderError) as info:
        post(client, server, **kwargs)
    return info.value


def wait_until(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT_S
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.01)


# --- connection reuse and the request itself -------------------------------------------------


def test_two_calls_reuse_one_connection(harness: Harness) -> None:
    server = harness.server(ok_handler)
    client = harness.client()
    body, first = post(client, server)
    _, second = post(client, server)
    assert body == {"ok": True, "usage": {"tokens": 7}}
    assert server.accepted == 1
    assert first.connection_reused is False
    assert second.connection_reused is True
    assert (first.attempts, second.attempts) == (1, 1)
    assert first.failed_attempts == () and first.error_code is None
    assert first.ms is not None and first.ms > 0.0
    assert first.ms_incl_retries == first.ms


def test_request_shape_and_usage_path(plain: Harness) -> None:
    body = json.dumps({"meta": {"billed_units": {"input_tokens": 3}}, "usage": {"x": 1}}).encode()
    server = plain.server(lambda _r: Reply(body=body))
    client = plain.client()
    _, record = post(client, server, payload={"a": "é"}, usage_path=("meta", "billed_units"))
    assert record.usage == {"input_tokens": 3}
    req = server.requests[0]
    assert req.method == "POST" and req.path == "/v1/call"
    assert json.loads(req.body) == {"a": "é"}
    assert req.headers["content-type"] == "application/json"
    assert req.headers["authorization"] == "Bearer SECRET-KEY"
    assert "cache-control" not in req.headers
    _, missing = post(client, server, usage_path=("nope", "deeper"))
    assert missing.usage is None


def test_proxy_sends_no_cache_and_records_x_cache(plain: Harness) -> None:
    server = plain.server(lambda _r: Reply(headers={"X-Cache": "MISS"}))
    client = plain.client()
    _, via_proxy = post(client, server, via_proxy=True)
    _, direct = post(client, server)
    assert server.requests[0].headers["cache-control"] == "no-cache"
    assert via_proxy.cache_status == "MISS"
    # Without the proxy no header is sent and a CDN's X-Cache is ignored (DESIGN.md §5.3).
    assert "cache-control" not in server.requests[1].headers
    assert direct.cache_status is None


def test_secret_never_reaches_the_log(plain: Harness, caplog: pytest.LogCaptureFixture) -> None:
    server = plain.server(lambda r: Reply(status=503) if r.seq == 0 else Reply())
    client = plain.client()
    with caplog.at_level(logging.DEBUG):
        post(client, server)
    assert "SECRET-KEY" not in caplog.text


# --- timer boundaries and stale connections --------------------------------------------------


def test_tls_handshake_delay_is_outside_ms(secure: Harness) -> None:
    server = secure.server(ok_handler, handshake_delay_s=HANDSHAKE_DELAY_S)
    client = secure.client()
    started = time.perf_counter()
    _, record = post(client, server)
    wall_ms = (time.perf_counter() - started) * 1000.0
    assert wall_ms >= HANDSHAKE_DELAY_S * 1000.0 * 0.9  # the delay really happened
    assert record.ms is not None and record.ms < HANDSHAKE_TOLERANCE_MS
    assert record.connection_reused is False


def test_idle_closed_connection_replaced_before_timer(harness: Harness) -> None:
    server = harness.server(ok_handler)
    client = harness.client()
    post(client, server)
    server.close_idle()
    time.sleep(SETTLE_S)
    _, record = post(client, server)
    assert server.accepted == 2
    assert record.connection_reused is False
    assert record.attempts == 1 and record.failed_attempts == ()
    assert record.stale_reconnects == 0 and record.error_code is None


def test_keep_alive_timeout_replaces_before_it_expires(plain: Harness) -> None:
    server = plain.server(lambda _r: Reply(headers={"Keep-Alive": "timeout=5"}))
    client = plain.client()
    post(client, server)
    plain.clock.now += 3.0  # well inside timeout=5 minus the 1 s margin
    _, early = post(client, server)
    assert early.connection_reused is True
    plain.clock.now += 4.5  # timeout= minus 0.5 s: within the 1 s margin
    _, late = post(client, server)
    assert late.connection_reused is False
    assert late.attempts == 1 and late.stale_reconnects == 0 and late.failed_attempts == ()
    assert server.accepted == 2


def test_keep_alive_max_replaces_after_max_requests(plain: Harness) -> None:
    server = plain.server(lambda _r: Reply(headers={"Keep-Alive": "timeout=60, max=2"}))
    client = plain.client()
    reused = [post(client, server)[1].connection_reused for _ in range(3)]
    assert reused == [False, True, False]
    assert server.accepted == 2


def test_post_handshake_tls_record_keeps_the_connection(secure: Harness, tls: Tls) -> None:
    """A TLS 1.3 key update makes the idle socket readable but healthy (DESIGN.md §5.3)."""
    if OPENSSL is None:
        pytest.skip("openssl missing")
    probe = socket.socket()
    probe.bind((LOOPBACK, 0))
    port = probe.getsockname()[1]
    probe.close()
    # Without -quiet, the line "k" on stdin makes s_server send a KeyUpdate. It is an echo-style
    # server: each request it prints is answered by writing a response to its stdin.
    proc = subprocess.Popen(
        [OPENSSL, "s_server", "-accept", str(port), "-cert", str(tls.cert), "-key", str(tls.key), "-tls1_3"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )  # fmt: skip
    assert proc.stdin is not None and proc.stdout is not None
    output = bytearray()

    def pump() -> None:
        assert proc.stdout is not None
        while chunk := proc.stdout.read1(65536):  # type: ignore[attr-defined]
            output.extend(chunk)

    threading.Thread(target=pump, daemon=True).start()
    response = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"
    try:
        wait_until(lambda: b"ACCEPT" in output)
        client = secure.client()
        url = f"https://{LOOPBACK}:{port}/v1/call"

        def call_with_reply(expected_requests: int) -> CallRecord:
            result: list[CallRecord] = []
            caller = threading.Thread(
                target=lambda: result.append(
                    client.post_json(
                        url, {"q": 1}, headers={}, provider="stub", timeout_s=TIMEOUT_S
                    ).record
                )
            )
            caller.start()
            wait_until(lambda: output.count(b"POST /v1/call") >= expected_requests)
            time.sleep(SETTLE_S)  # the request body follows its header
            assert proc.stdin is not None
            proc.stdin.write(response)
            proc.stdin.flush()
            caller.join(WAIT_S)
            assert not caller.is_alive()
            return result[0]

        first = call_with_reply(1)
        proc.stdin.write(b"k\n")  # key update, sent to the idle client
        proc.stdin.flush()
        time.sleep(KEY_UPDATE_SETTLE_S)
        second = call_with_reply(2)
        assert first.connection_reused is False
        assert second.connection_reused is True
        assert second.attempts == 1 and second.stale_reconnects == 0 and second.failed_attempts == ()
    finally:
        proc.kill()
        proc.wait()


def test_close_noticed_after_sending_resends_once(harness: Harness) -> None:
    def handler(req: Req) -> Reply:
        # The server closes the connection just as the second request arrives.
        return Reply(drop=True) if (req.conn_id, req.seq) == (0, 1) else Reply()

    server = harness.server(handler)
    client = harness.client()
    post(client, server)
    body, record = post(client, server)
    assert body["ok"] is True
    assert server.accepted == 2
    assert record.stale_reconnects == 1
    assert record.attempts == 1 and record.failed_attempts == () and record.error_code is None
    assert record.connection_reused is True  # reused when the call started (DESIGN.md §5.3)
    assert harness.sleeps == []  # resent at once, without backoff


def test_stale_resend_happens_at_most_once(plain: Harness) -> None:
    server = plain.server(lambda r: Reply() if r.conn_id == 0 and r.seq == 0 else Reply(drop=True))
    client = plain.client(max_retries=0)
    post(client, server)
    error = failing_post(client, server)
    assert error.error_code == "connection"
    assert error.record is not None
    assert error.record.stale_reconnects == 1
    assert error.record.attempts == 1
    assert [f.error_code for f in error.record.failed_attempts] == ["connection"]
    assert server.accepted == 2  # the original and the one resend, nothing more


def test_ssl_eof_on_reused_connection_triggers_resend(secure: Harness) -> None:
    """The load balancer drops the TLS connection without a close notification."""
    server = secure.server(lambda r: Reply(drop=True) if (r.conn_id, r.seq) == (0, 1) else Reply())
    client = secure.client()
    post(client, server)
    _, record = post(client, server)
    assert record.stale_reconnects == 1 and record.failed_attempts == ()
    assert server.accepted == 2


def test_reconnect_keeps_the_call_types_timeout(plain: Harness) -> None:
    """After a transparent resend the new socket runs under this call's timeout, not a stale one."""
    short_timeout_s = 0.3
    slow_s = 1.0

    def handler(req: Req) -> Reply:
        if (req.conn_id, req.seq) == (0, 1):
            return Reply(drop=True)
        return Reply(delay_s=slow_s) if req.conn_id == 1 else Reply()

    server = plain.server(handler)
    client = plain.client(max_retries=0)
    post(client, server, timeout_s=TIMEOUT_S)
    error = failing_post(client, server, timeout_s=short_timeout_s)
    assert error.error_code == "timeout"
    assert error.record is not None and error.record.stale_reconnects == 1


def test_two_call_types_run_under_their_own_timeouts(harness: Harness) -> None:
    short_timeout_s = 0.3
    slow_s = 0.8

    def handler(req: Req) -> Reply:
        return Reply(delay_s=slow_s) if req.seq == 1 else Reply()

    server = harness.server(handler)
    client = harness.client(max_retries=0)
    post(client, server, timeout_s=TIMEOUT_S)  # call type with a long timeout opens the connection
    error = failing_post(client, server, timeout_s=short_timeout_s)  # reused socket, short timeout
    assert error.error_code == "timeout"
    # The timed-out connection was evicted; a long-timeout call on the next one succeeds.
    _, record = post(client, server, timeout_s=TIMEOUT_S)
    assert record.attempts == 1 and record.connection_reused is False


# --- draining, sizes, truncation -------------------------------------------------------------


def test_500_with_body_is_drained_and_connection_reused(harness: Harness) -> None:
    big = b"x" * 100_000

    def handler(req: Req) -> Reply:
        return Reply(status=500, body=big) if req.seq == 0 else Reply()

    server = harness.server(handler)
    client = harness.client()
    _, record = post(client, server)
    assert record.attempts == 2
    assert [(f.attempt, f.error_code, f.status) for f in record.failed_attempts] == [(1, "http_500", 500)]
    assert record.connection_reused is True  # the retry went out on the same connection
    assert server.accepted == 1
    assert len(harness.sleeps) == 1


def test_oversized_error_body_is_bounded_and_connection_evicted(plain: Harness) -> None:
    server = plain.server(lambda r: Reply(status=400, body=b"e" * (2 * ONE_MB)) if r.conn_id == 0 else Reply())
    client = plain.client()
    error = failing_post(client, server)
    assert error.status == 400 and error.error_code == "http_400"
    assert ONE_MB // 2 < len(error.body) <= ONE_MB
    _, record = post(client, server)
    assert record.connection_reused is False
    assert server.accepted == 2


def test_connection_close_header_evicts_without_a_failed_attempt(plain: Harness) -> None:
    server = plain.server(lambda r: Reply(headers={"Connection": "close"}) if r.conn_id == 0 else Reply())
    client = plain.client()
    post(client, server)
    _, record = post(client, server)
    assert record.connection_reused is False
    assert record.attempts == 1 and record.failed_attempts == ()
    assert server.accepted == 2


def test_3mb_response_is_read_in_full_and_connection_kept(harness: Harness) -> None:
    body = json.dumps({"data": "y" * THREE_MB}).encode()
    server = harness.server(lambda _r: Reply(body=body))
    client = harness.client()
    parsed, first = post(client, server)
    _, second = post(client, server)
    assert len(parsed["data"]) == THREE_MB
    assert first.attempts == 1 and second.connection_reused is True
    assert server.accepted == 1


def test_body_cut_short_is_retried_as_connection(harness: Harness) -> None:
    def handler(req: Req) -> Reply:
        if req.seq == 0 and req.conn_id == 0:
            return Reply(body=OK_BODY[:10], content_length=len(OK_BODY), close_after=True)
        return Reply()

    server = harness.server(handler)
    client = harness.client()
    body, record = post(client, server)
    assert body["ok"] is True
    assert record.attempts == 2
    assert [f.error_code for f in record.failed_attempts] == ["connection"]
    assert record.failed_attempts[0].status is None
    assert server.accepted == 2  # the connection was evicted


def test_bad_status_line_is_retried_as_connection(plain: Harness) -> None:
    listener = socket.socket()
    listener.bind((LOOPBACK, 0))
    listener.listen(4)
    port = listener.getsockname()[1]

    def serve() -> None:
        for garbage in (True, False):
            conn, _ = listener.accept()
            conn.recv(65536)
            conn.sendall(b"NOT-HTTP garbage\r\n\r\n" if garbage else b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
            conn.close()

    threading.Thread(target=serve, daemon=True).start()
    try:
        client = plain.client()
        result = client.post_json(f"http://{LOOPBACK}:{port}/", {}, headers={}, provider="stub", timeout_s=TIMEOUT_S)
        assert [f.error_code for f in result.record.failed_attempts] == ["connection"]
    finally:
        listener.close()


def test_invalid_json_is_invalid_response_and_not_retried(plain: Harness) -> None:
    server = plain.server(lambda _r: Reply(body=b"<html>not json"))
    client = plain.client()
    error = failing_post(client, server)
    assert error.error_code == "invalid_response"
    assert error.record is not None and error.record.attempts == 1
    assert plain.sleeps == []
    assert len(server.requests) == 1


def test_json_that_is_not_an_object_is_invalid_response(plain: Harness) -> None:
    server = plain.server(lambda _r: Reply(body=b"[1, 2]"))
    error = failing_post(plain.client(), server)
    assert error.error_code == "invalid_response"


# --- retries ---------------------------------------------------------------------------------


def test_429_retry_after_6_waits_6_despite_backoff_cap_4(plain: Harness) -> None:
    server = plain.server(lambda r: Reply(status=429, headers={"Retry-After": "6"}) if r.seq == 0 else Reply())
    client = plain.client()
    _, record = post(client, server, timeout_s=60.0)
    assert len(plain.sleeps) == 1
    assert plain.sleeps[0] == pytest.approx(6.0, abs=SLEEP_ABS_TOL)
    assert BACKOFF_CAP_S < plain.sleeps[0]
    assert record.attempts == 2
    assert record.failed_attempts[0].error_code == "http_429"
    assert record.ms is not None
    assert record.ms_incl_retries >= 6000.0 + record.ms  # the wait and the failed attempt count


def test_retry_after_longer_than_the_timeout_stops_retries(plain: Harness) -> None:
    server = plain.server(lambda _r: Reply(status=429, body=b"quota", headers={"Retry-After": "3600"}))
    client = plain.client()
    error = failing_post(client, server, timeout_s=60.0)
    assert error.status == 429 and error.error_code == "http_429" and error.body == "quota"
    assert plain.sleeps == []
    assert error.record is not None
    assert error.record.attempts == 1
    assert [f.error_code for f in error.record.failed_attempts] == ["http_429"]
    assert error.record.ms is None


def test_retry_after_on_503_is_honoured(plain: Harness) -> None:
    server = plain.server(lambda r: Reply(status=503, headers={"Retry-After": "2"}) if r.seq == 0 else Reply())
    post(plain.client(), server)
    assert plain.sleeps == [pytest.approx(2.0, abs=SLEEP_ABS_TOL)]


def _slow_connect(monkeypatch: pytest.MonkeyPatch, h: Harness, *, advance_ms: float, fail_first: bool) -> None:
    """Make every ``connect()`` take ``advance_ms`` of injected time; the first one may time out."""
    original = http.client.HTTPConnection.connect
    calls = {"n": 0}

    def connect(self: http.client.HTTPConnection) -> None:
        calls["n"] += 1
        h.advance_perf_ms(advance_ms)
        if fail_first and calls["n"] == 1:
            raise TimeoutError("connect timed out")
        original(self)

    monkeypatch.setattr(http.client.HTTPConnection, "connect", connect)


def test_a_timed_out_connect_counts_in_the_failed_attempt_and_the_call(
    plain: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    connect_ms = 2000.0
    _slow_connect(monkeypatch, plain, advance_ms=connect_ms, fail_first=True)
    server = plain.server(ok_handler)
    _, record = post(plain.client(), server)
    assert record.attempts == 2
    first = record.failed_attempts[0]
    assert first.error_code == "timeout" and first.status is None
    assert first.ms >= connect_ms
    assert record.ms_incl_retries >= connect_ms + connect_ms + plain.sleeps[0] * 1000.0  # both connects, backoff
    assert record.ms is not None and record.ms < connect_ms  # the successful attempt's own timed region


def test_reconnect_before_a_retry_is_in_ms_incl_retries_but_not_in_ms(
    plain: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    connect_ms = 1500.0
    _slow_connect(monkeypatch, plain, advance_ms=connect_ms, fail_first=False)
    # 503 with Connection: close evicts the connection, so the retry must connect again.
    server = plain.server(lambda r: Reply(status=503, headers={"Connection": "close"}) if r.conn_id == 0 else Reply())
    _, record = post(plain.client(), server)
    backoff_ms = plain.sleeps[0] * 1000.0
    assert record.attempts == 2
    # Only the second connect counts: the one before the first attempt is excluded, as for ms.
    assert connect_ms + backoff_ms <= record.ms_incl_retries < 2 * connect_ms + backoff_ms
    assert record.failed_attempts[0].ms < connect_ms  # first attempt: connect excluded
    assert record.ms is not None and record.ms < connect_ms  # successful attempt: connect excluded


def test_backoff_doubles_with_jitter_and_stops_after_max_retries(plain: Harness) -> None:
    server = plain.server(lambda _r: Reply(status=503, body=b"down"))
    client = plain.client()
    error = failing_post(client, server)
    assert error.record is not None
    assert error.record.attempts == 4  # 1 try + max_retries 3
    assert len(error.record.failed_attempts) == 4
    assert [f.attempt for f in error.record.failed_attempts] == [1, 2, 3, 4]
    assert error.record.ms is None and error.record.connection_reused is None
    assert len(plain.sleeps) == 3
    for sleep_s, floor_s in zip(plain.sleeps, (1.0, 2.0, 4.0), strict=True):
        assert floor_s - TIME_ABS_TOL <= min(sleep_s, BACKOFF_CAP_S) <= floor_s * JITTER_MAX_FACTOR
        assert sleep_s <= BACKOFF_CAP_S + TIME_ABS_TOL
    assert error.status == 503 and error.error_code == "http_503"
    expected_wait_ms = sum(plain.sleeps) * 1000.0
    assert error.record.ms_incl_retries >= expected_wait_ms


def test_non_retryable_4xx_fails_at_once_with_the_body(plain: Harness) -> None:
    server = plain.server(lambda _r: Reply(status=401, body=b'{"error": "bad key"}'))
    error = failing_post(plain.client(), server)
    assert error.status == 401 and error.error_code == "http_401"
    assert "bad key" in error.body and "bad key" in str(error)
    assert error.url == server.url() and error.provider == "stub"
    assert plain.sleeps == []
    assert len(server.requests) == 1


def test_timeout_is_a_retryable_timeout_error(plain: Harness) -> None:
    short_timeout_s = 0.15
    server = plain.server(lambda _r: Reply(delay_s=0.5))
    client = plain.client(max_retries=1)
    error = failing_post(client, server, timeout_s=short_timeout_s)
    assert error.error_code == "timeout" and error.status is None
    assert error.record is not None and error.record.attempts == 2
    assert [f.error_code for f in error.record.failed_attempts] == ["timeout", "timeout"]
    assert all(f.ms > 0.0 for f in error.record.failed_attempts)


def test_connection_refused_is_retryable_connection_error(plain: Harness) -> None:
    probe = socket.socket()
    probe.bind((LOOPBACK, 0))
    port = probe.getsockname()[1]
    probe.close()  # nothing listens here now
    client = plain.client(max_retries=2)
    with pytest.raises(ProviderError) as info:
        client.post_json(f"http://{LOOPBACK}:{port}/", {}, headers={}, provider="stub", timeout_s=TIMEOUT_S)
    assert info.value.error_code == "connection" and info.value.status is None
    assert info.value.record is not None and info.value.record.attempts == 3
    assert len(plain.sleeps) == 2


def test_rate_limiter_is_asked_before_every_attempt(plain: Harness) -> None:
    calls: list[int] = []

    class Spy(RateLimiter):
        def __init__(self) -> None:
            super().__init__(None)

        def acquire(self) -> None:
            calls.append(1)

    server = plain.server(lambda r: Reply(status=503) if r.seq == 0 else Reply())
    post(plain.client(), server, rate_limiter=Spy())
    assert len(calls) == 2


def test_unsupported_scheme_is_rejected(plain: Harness) -> None:
    with pytest.raises(ValueError, match="scheme"):
        plain.client().post_json("ftp://example.invalid/x", {}, headers={}, provider="stub", timeout_s=1.0)


# --- _retry_delay ----------------------------------------------------------------------------


def _delay(retry_after: str | None, retry_index: int = 0, *, timeout_s: float = 60.0, now: float = 0.0) -> float | None:
    return _retry_delay(
        retry_after,
        retry_index,
        base_s=BACKOFF_BASE_S,
        cap_s=BACKOFF_CAP_S,
        timeout_s=timeout_s,
        rng=derive_rng(1, "http_backoff"),
        wall_clock=lambda: now,
    )


def test_retry_delay_backoff_is_capped_and_jittered() -> None:
    delays = [_delay(None, k) for k in range(5)]
    assert all(d is not None for d in delays)
    floors = [1.0, 2.0, 4.0, 4.0, 4.0]
    for delay, floor in zip(delays, floors, strict=True):
        assert delay is not None
        assert floor - TIME_ABS_TOL <= delay <= BACKOFF_CAP_S + TIME_ABS_TOL
        assert delay <= floor * JITTER_MAX_FACTOR + TIME_ABS_TOL


def test_retry_delay_is_reproducible_for_a_seed() -> None:
    assert _delay(None, 1) == _delay(None, 1)  # same seed, same draw: exact equality is intended
    other = _retry_delay(
        None, 1, base_s=1.0, cap_s=100.0, timeout_s=60.0, rng=derive_rng(2, "http_backoff"), wall_clock=lambda: 0.0
    )
    same = _retry_delay(
        None, 1, base_s=1.0, cap_s=100.0, timeout_s=60.0, rng=derive_rng(1, "http_backoff"), wall_clock=lambda: 0.0
    )
    assert other is not None and same is not None and other != same


def test_retry_delay_integer_retry_after_ignores_the_cap() -> None:
    delay = _delay("6")
    assert delay is not None and abs(delay - 6.0) < TIME_ABS_TOL


def test_retry_delay_retry_after_up_to_the_timeout_is_honoured() -> None:
    at_limit = _delay("60", timeout_s=60.0)
    assert at_limit is not None and abs(at_limit - 60.0) < TIME_ABS_TOL
    assert _delay("61", timeout_s=60.0) is None
    assert _delay("3600", timeout_s=60.0) is None


def test_retry_delay_parses_an_http_date() -> None:
    now = 1_700_000_000.0
    header = email.utils.formatdate(now + 5.0, usegmt=True)
    delay = _delay(header, now=now)
    assert delay is not None and abs(delay - 5.0) < 1.0  # the date has one-second resolution
    assert _delay(email.utils.formatdate(now + 7200.0, usegmt=True), now=now) is None
    past = _delay(email.utils.formatdate(now - 100.0, usegmt=True), now=now)
    assert past is not None and abs(past) < TIME_ABS_TOL


@pytest.fixture
def new_york_time(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run with a non-UTC local zone, so a date wrongly read as local time is off by hours."""
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.usefixtures("new_york_time")
def test_retry_delay_asctime_date_is_read_as_utc() -> None:
    now = float(calendar.timegm((1994, 11, 6, 8, 49, 37)))
    delay = _delay("Sun Nov  6 08:49:42 1994", now=now)  # asctime format carries no zone
    assert delay is not None and abs(delay - 5.0) < TIME_ABS_TOL


def test_retry_delay_unparseable_retry_after_falls_back_to_backoff(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        delay = _delay("soon-ish")
    assert delay is not None and 1.0 - TIME_ABS_TOL <= delay <= 1.25 + TIME_ABS_TOL
    assert "Retry-After" in caplog.text


# --- RateLimiter -----------------------------------------------------------------------------


def test_rate_limiter_spaces_requests() -> None:
    clock = Clock()
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        clock.now += seconds

    limiter = RateLimiter(2.0, sleep=sleep, monotonic=clock)  # one request per 0.5 s
    limiter.acquire()
    limiter.acquire()
    limiter.acquire()
    assert waits == [pytest.approx(0.5, abs=TIME_ABS_TOL), pytest.approx(0.5, abs=TIME_ABS_TOL)]
    clock.now += 10.0  # idle longer than the interval: no wait
    limiter.acquire()
    assert len(waits) == 2


def test_rate_limiter_none_is_a_no_op() -> None:
    clock = Clock()
    waits: list[float] = []
    limiter = RateLimiter(None, sleep=waits.append, monotonic=clock)
    for _ in range(5):
        limiter.acquire()
    assert waits == []


def test_rate_limiter_rejects_non_positive_rate() -> None:
    with pytest.raises(ValueError, match="requests_per_second"):
        RateLimiter(0.0)


# --- ProviderError ---------------------------------------------------------------------------


def test_provider_error_carries_context_and_truncates_the_message() -> None:
    error = ProviderError("cohere", 503, "https://h/v2/embed", "b" * 2000, error_code="http_503")
    assert (error.provider, error.status, error.url, error.error_code) == ("cohere", 503, "https://h/v2/embed", "http_503")
    assert len(error.body) == 2000 and len(str(error)) < 700
    assert "HTTP 503" in str(error)
    no_response = ProviderError("cohere", None, "https://h/x", "reset", error_code="connection")
    assert "no HTTP response" in str(no_response) and no_response.record is None


# --- downloads -------------------------------------------------------------------------------

BLOB = bytes(range(256)) * 400  # 102,400 bytes


def range_handler(blob: bytes, *, ignore_range: bool = False, first_cut: int | None = None) -> Handler:
    """Serves ``blob`` with Range support; the first response is cut at ``first_cut`` bytes."""
    served = {"n": 0}

    def handler(req: Req) -> Reply:
        served["n"] += 1
        start = 0
        status = 200
        headers: dict[str, str] = {}
        rng = req.headers.get("range")
        if rng and not ignore_range:
            start = int(rng.removeprefix("bytes=").rstrip("-"))
            if start >= len(blob):
                return Reply(status=416, body=b"", headers={"Content-Range": f"bytes */{len(blob)}"})
            status = 206
            headers["Content-Range"] = f"bytes {start}-{len(blob) - 1}/{len(blob)}"
        body = blob[start:]
        if first_cut is not None and served["n"] == 1:
            return Reply(status=status, body=body[:first_cut], content_length=len(body), headers=headers, close_after=True)
        return Reply(status=status, body=body, headers=headers)

    return handler


def test_download_streams_to_part_and_renames_after_the_size_matches(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(range_handler(BLOB))
    dest = tmp_path / "obj.bin"
    plain.client().download(server.url("/obj"), dest, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert dest.read_bytes() == BLOB
    assert sorted(p.name for p in tmp_path.iterdir()) == ["obj.bin"]
    assert "range" not in server.requests[0].headers


def test_download_short_stream_is_retried_and_resumed_with_range(plain: Harness, tmp_path: Path) -> None:
    cut = 30_000
    server = plain.server(range_handler(BLOB, first_cut=cut))
    dest = tmp_path / "obj.bin"
    plain.client().download(server.url("/obj"), dest, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert dest.read_bytes() == BLOB
    assert [r.headers.get("range") for r in server.requests] == [None, f"bytes={cut}-"]
    assert server.accepted == 2  # the short stream's connection was evicted
    assert len(plain.sleeps) == 1


def test_download_resumes_an_existing_part_file(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(range_handler(BLOB))
    dest = tmp_path / "obj.bin"
    (tmp_path / "obj.bin.part").write_bytes(BLOB[:5000])
    plain.client().download(server.url("/obj"), dest, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert dest.read_bytes() == BLOB
    assert server.requests[0].headers["range"] == "bytes=5000-"
    assert not (tmp_path / "obj.bin.part").exists()


def test_download_200_to_a_range_request_overwrites_from_the_start(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(range_handler(BLOB, ignore_range=True))
    dest = tmp_path / "obj.bin"
    (tmp_path / "obj.bin.part").write_bytes(b"stale garbage that must go")
    plain.client().download(server.url("/obj"), dest, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert dest.read_bytes() == BLOB


def test_download_full_size_part_is_renamed_without_a_request(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(range_handler(BLOB))
    dest = tmp_path / "obj.bin"
    (tmp_path / "obj.bin.part").write_bytes(BLOB)  # killed between the last chunk and the rename
    plain.client().download(server.url("/obj"), dest, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert server.requests == []
    assert dest.read_bytes() == BLOB


def test_download_416_from_the_server_restarts_the_part(plain: Harness, tmp_path: Path) -> None:
    served: list[str | None] = []

    def handler(req: Req) -> Reply:
        served.append(req.headers.get("range"))
        if "range" in req.headers:
            return Reply(status=416, body=b"", headers={"Content-Range": f"bytes */{len(BLOB)}"})
        return Reply(body=BLOB)

    server = plain.server(handler)
    dest = tmp_path / "obj.bin"
    (tmp_path / "obj.bin.part").write_bytes(BLOB[:100])
    plain.client().download(server.url("/obj"), dest, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert served == ["bytes=100-", None]
    assert dest.read_bytes() == BLOB
    assert plain.sleeps == []  # restarting is immediate, not a backoff retry


def test_download_part_larger_than_listed_size_restarts(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(range_handler(BLOB))
    dest = tmp_path / "obj.bin"
    (tmp_path / "obj.bin.part").write_bytes(b"z" * (len(BLOB) + 10))
    plain.client().download(server.url("/obj"), dest, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert dest.read_bytes() == BLOB
    assert "range" not in server.requests[0].headers


def test_download_failure_leaves_only_the_part_file(plain: Harness, tmp_path: Path) -> None:
    cut = 20_000
    server = plain.server(lambda _r: Reply(body=BLOB[:cut], content_length=len(BLOB), close_after=True))
    dest = tmp_path / "obj.bin"
    client = plain.client(max_retries=1)
    with pytest.raises(ProviderError) as info:
        client.download(server.url("/obj"), dest, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert info.value.error_code == "connection"
    assert not dest.exists()
    assert (tmp_path / "obj.bin.part").stat().st_size >= cut


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="/dev/full is needed to fail a write")
def test_download_local_write_error_propagates_without_retry(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(lambda _r: Reply(body=BLOB))
    dest = tmp_path / "obj.bin"
    (tmp_path / "obj.bin.part").symlink_to("/dev/full")  # every write fails with ENOSPC
    client = plain.client()
    with pytest.raises(OSError) as info:
        client.download(server.url("/obj"), dest, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert not isinstance(info.value, ProviderError)
    assert len(server.requests) == 1 and plain.sleeps == []
    assert not dest.exists()


def test_download_mid_stream_timeout_has_no_status(plain: Harness, tmp_path: Path) -> None:
    short_timeout_s = 0.3
    server = plain.server(lambda _r: Reply(body=BLOB[:1000], content_length=len(BLOB)))  # then silence
    client = plain.client(max_retries=0)
    with pytest.raises(ProviderError) as info:
        client.download(server.url("/obj"), tmp_path / "obj.bin", expected_size=len(BLOB), timeout_s=short_timeout_s)
    assert info.value.error_code == "timeout" and info.value.status is None
    assert not (tmp_path / "obj.bin").exists()


def test_download_http_errors_follow_the_retry_policy(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(lambda r: Reply(status=503, body=b"") if r.seq == 0 else Reply(body=BLOB))
    dest = tmp_path / "obj.bin"
    plain.client().download(server.url("/obj"), dest, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert dest.read_bytes() == BLOB and len(plain.sleeps) == 1
    forbidden = plain.server(lambda _r: Reply(status=403, body=b"denied"))
    with pytest.raises(ProviderError) as info:
        plain.client().download(forbidden.url("/o"), tmp_path / "o.bin", expected_size=1, timeout_s=TIMEOUT_S)
    assert info.value.status == 403 and info.value.error_code == "http_403"


def test_download_more_bytes_than_listed_is_invalid_response(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(lambda _r: Reply(body=BLOB))
    dest = tmp_path / "obj.bin"
    with pytest.raises(ProviderError) as info:
        plain.client().download(server.url("/obj"), dest, expected_size=len(BLOB) - 1, timeout_s=TIMEOUT_S)
    assert info.value.error_code == "invalid_response"
    assert not dest.exists() and not (tmp_path / "obj.bin.part").exists()


def test_download_reuses_the_connection_across_files(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(range_handler(BLOB))
    client = plain.client()
    for name in ("a", "b", "c"):
        client.download(server.url(f"/{name}"), tmp_path / name, expected_size=len(BLOB), timeout_s=TIMEOUT_S)
    assert server.accepted == 1
    assert os.listdir(tmp_path) and all((tmp_path / n).read_bytes() == BLOB for n in "abc")


@pytest.mark.parametrize(
    ("header", "is_hit"),
    [
        ("HIT", True), ("hit", True), ("HIT from cache.example", True), ("RefreshHit from cloudfront", True),
        ("Hit from cloudfront", True), ("STALE", True), ("stale", True),
        ("MISS", False), ("Miss from cloudfront", False), ("BYPASS", False), ("EXPIRED", False), ("REVALIDATED", False),
        ("", False), ("   ", False), (None, False), ("Error from cloudfront", False), ("MISS, HIT", False),
    ],
)  # fmt: skip
def test_is_proxy_cache_hit(header: str | None, is_hit: bool) -> None:
    assert is_proxy_cache_hit(header) is is_hit
