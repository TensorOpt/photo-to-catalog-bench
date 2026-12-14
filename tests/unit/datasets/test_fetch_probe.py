"""The ``http.fetch_workers`` throughput probe (DESIGN.md §3.1, §9.3)."""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from benchmark.config import Config
from benchmark.datasets import fetch_probe as probe_module
from benchmark.datasets.fetch import FetchError, default_client_factory
from benchmark.datasets.fetch_probe import (
    STRIDE,
    LevelResult,
    best_level,
    probe_level,
    probe_offset,
    run_probe,
)
from benchmark.datasets.layout import RENDER_ARCHIVE_KEY
from benchmark.datasets.tar_index import BLOCK, ReadRange
from benchmark.providers.inference import HttpClient, ProviderError
from scripts import fetch_probe
from tests.fixture_files import FIXTURE_CONFIG
from tests.unit.datasets.bucket import bucket_handler
from tests.unit.datasets.test_abo import make_config
from tests.unit.test_http_client import Harness, Reply, Req, StubServer

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE_SIZE = 64 * 1024 * 1024
RATE_ABS_TOL = 1e-6


@pytest.fixture(autouse=True)
def _no_log_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")


def _failure() -> ProviderError:
    return ProviderError("render-archive", 503, "https://bucket.example/archive.tar", "SlowDown", error_code="http_503")


# --- offsets ---------------------------------------------------------------------------------


@pytest.mark.parametrize("workers", [1, 3, 64])
def test_offsets_are_aligned_blocks_inside_the_archive(workers: int) -> None:
    for worker in range(workers):
        for read_number in (0, 1, 7, 10_000):
            offset = probe_offset(ARCHIVE_SIZE, workers, worker, read_number)
            assert offset % BLOCK == 0
            assert 0 <= offset and offset + BLOCK <= ARCHIVE_SIZE


def test_a_thread_starts_at_its_walk_segment_and_moves_one_stride_per_read() -> None:
    assert probe_offset(ARCHIVE_SIZE, 4, 0, 0) == 0
    assert probe_offset(ARCHIVE_SIZE, 4, 2, 0) == ARCHIVE_SIZE // 2
    assert probe_offset(ARCHIVE_SIZE, 4, 2, 3) == ARCHIVE_SIZE // 2 + 3 * STRIDE


def test_offsets_wrap_at_the_archive_end_and_an_unaligned_tail_is_never_read() -> None:
    size = 10 * BLOCK + 100
    offsets = {probe_offset(size, 1, 0, read_number) for read_number in range(50)}
    assert offsets <= {block * BLOCK for block in range(10)}


def test_an_archive_smaller_than_one_block_is_an_error() -> None:
    with pytest.raises(ValueError, match="smaller than one block"):
        probe_offset(BLOCK - 1, 1, 0, 0)


# --- one level -------------------------------------------------------------------------------


def test_a_level_counts_the_reads_of_every_thread_and_not_the_connecting_read() -> None:
    lock = threading.Lock()
    reads: dict[int, list[tuple[int, int]]] = {}

    def make_reader(worker: int) -> ReadRange:
        def read_range(first: int, last: int) -> bytes:
            with lock:
                reads.setdefault(worker, []).append((first, last))
            return b"\0" * BLOCK

        return read_range

    result = probe_level(make_reader, ARCHIVE_SIZE, 4, 0.2)
    assert result.workers == 4 and result.failed == 0 and result.ok > 0
    assert sorted(reads) == [0, 1, 2, 3]
    assert all(calls[0] == (0, BLOCK - 1) for calls in reads.values())
    # a read that ends after the deadline is made but not counted: at most one per thread
    made = sum(len(calls) - 1 for calls in reads.values())
    assert made - 4 <= result.ok <= made
    assert all(last - first + 1 == BLOCK for calls in reads.values() for first, last in calls)
    assert abs(result.window_s - 0.2) <= RATE_ABS_TOL and result.elapsed_s >= 0.2
    assert abs(result.rate - result.ok / 0.2) <= RATE_ABS_TOL


def test_a_read_in_flight_at_the_deadline_is_not_counted_and_the_rate_uses_the_window() -> None:
    def make_reader(_worker: int) -> ReadRange:
        calls = [0]

        def read_range(first: int, last: int) -> bytes:
            calls[0] += 1
            if calls[0] > 1:  # the connecting read is quick; every counted read outlasts the window
                time.sleep(0.5)
            return b"\0" * BLOCK

        return read_range

    result = probe_level(make_reader, ARCHIVE_SIZE, 1, 0.2)
    assert result.ok == 0 and result.failed == 0
    assert abs(result.window_s - 0.2) <= RATE_ABS_TOL
    assert result.elapsed_s >= 0.5  # the real time is kept, as such
    assert abs(result.rate) <= RATE_ABS_TOL


def test_failed_reads_are_counted_and_the_thread_goes_on() -> None:
    def make_reader(worker: int) -> ReadRange:
        calls = [0]

        def read_range(first: int, last: int) -> bytes:
            calls[0] += 1
            if worker == 1 and calls[0] % 2 == 0:
                raise _failure()
            return b"\0" * BLOCK

        return read_range

    result = probe_level(make_reader, ARCHIVE_SIZE, 2, 0.2)
    assert result.failed > 0 and result.ok > result.failed


def test_a_thread_that_cannot_connect_counts_one_failure_and_reads_nothing_more() -> None:
    lock = threading.Lock()
    calls_of_broken: list[int] = []

    def make_reader(worker: int) -> ReadRange:
        def read_range(first: int, last: int) -> bytes:
            if worker == 0:
                with lock:
                    calls_of_broken.append(first)
                raise _failure()
            return b"\0" * BLOCK

        return read_range

    result = probe_level(make_reader, ARCHIVE_SIZE, 2, 0.1)
    assert result.failed == 1 and result.ok > 0 and calls_of_broken == [0]


@pytest.mark.parametrize("fail_on_call", [1, 3])
def test_an_unexpected_error_stops_the_level_and_is_raised(fail_on_call: int) -> None:
    def make_reader(worker: int) -> ReadRange:
        calls = [0]

        def read_range(first: int, last: int) -> bytes:
            calls[0] += 1
            if worker == 1 and calls[0] == fail_on_call:
                raise RuntimeError("a bug in the reader")
            return b"\0" * BLOCK

        return read_range

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="a bug in the reader"):
        probe_level(make_reader, ARCHIVE_SIZE, 3, 30.0)
    assert time.monotonic() - started < 10.0  # the other threads stopped; they did not run the 30 s


def test_an_interrupt_of_the_calling_thread_releases_the_threads_at_the_barrier(monkeypatch: pytest.MonkeyPatch) -> None:
    # If the production abort regresses, the pool's threads wait at the barrier for ever and pytest never exits;
    # the test aborts every barrier it saw in the ``finally`` so that the failure is reported and the process ends.
    barriers: list[threading.Barrier] = []
    real_barrier = threading.Barrier

    class RecordingBarrier(real_barrier):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            barriers.append(self)

    monkeypatch.setattr(threading, "Barrier", RecordingBarrier)
    first_reads_started = threading.Event()
    release_first_reads = threading.Event()

    def make_reader(_worker: int) -> ReadRange:
        def read_range(first: int, last: int) -> bytes:
            first_reads_started.set()
            release_first_reads.wait(5.0)
            return b"\0" * BLOCK

        return read_range

    def interrupted_wait(_seconds: float) -> None:
        first_reads_started.wait(5.0)
        release_first_reads.set()
        time.sleep(0.2)  # the threads are at the barrier by now
        raise KeyboardInterrupt

    outcome: list[BaseException] = []

    def run() -> None:
        try:
            probe_level(make_reader, ARCHIVE_SIZE, 3, 30.0, sleep=interrupted_wait)
        except BaseException as exc:  # noqa: BLE001 - the interrupt is the result under test
            outcome.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    started = time.monotonic()
    thread.start()
    try:
        thread.join(10.0)
        hung = thread.is_alive()
    finally:
        for barrier in barriers:
            barrier.abort()  # frees the pool's threads when the production abort is missing
        thread.join(10.0)
    assert not hung, "probe_level hangs after an interrupt"
    assert time.monotonic() - started < 10.0
    assert len(outcome) == 1 and isinstance(outcome[0], KeyboardInterrupt)


# --- recommendation --------------------------------------------------------------------------


def test_the_best_level_is_the_fastest_one_without_a_failure() -> None:
    results = [
        LevelResult(64, 3_750, 0, 15.0, 15.2),
        LevelResult(512, 38_000, 0, 15.0, 15.1),
        LevelResult(1024, 60_000, 18, 15.0, 17.0),
    ]
    best = best_level(results)
    assert best is not None and best.workers == 512


def test_a_slower_higher_level_does_not_win_and_a_tie_goes_to_fewer_workers() -> None:
    slower = best_level([LevelResult(256, 3_000, 0, 1.0, 1.0), LevelResult(512, 2_000, 0, 1.0, 1.0)])
    tie = best_level([LevelResult(512, 3_000, 0, 1.0, 1.0), LevelResult(256, 3_000, 0, 1.0, 1.0)])
    assert slower is not None and slower.workers == 256
    assert tie is not None and tie.workers == 256


def test_there_is_no_best_level_when_every_level_failed_or_read_nothing() -> None:
    assert best_level([LevelResult(64, 10, 1, 1.0, 1.0), LevelResult(128, 0, 0, 1.0, 1.0)]) is None
    assert best_level([]) is None


def test_a_level_without_a_window_has_rate_zero() -> None:
    assert abs(LevelResult(1, 0, 0, 0.0, 0.0).rate) <= RATE_ABS_TOL


# --- the whole probe against a local stand-in bucket -----------------------------------------


@pytest.fixture
def harness(request: pytest.FixtureRequest) -> Iterator[Harness]:
    h = Harness("http", lambda: request.getfixturevalue("tls"))
    yield h
    h.close()


ARCHIVE = b"\0" * (4 * 1024 * 1024)


def probe_config(tmp_path: Path, server: StubServer) -> Config:
    config = make_config(tmp_path)
    return dataclasses.replace(config, dataset=dataclasses.replace(config.dataset, s3_base_url=server.url("")))


def range_requests(server: StubServer) -> list[Req]:
    return [req for req in server.requests if "range" in req.headers]


def test_a_failed_read_is_counted_and_not_retried(harness: Harness, tmp_path: Path) -> None:
    ordinal = [0]

    def interceptor(req: Req) -> Reply | None:
        if "range" not in req.headers:
            return None
        ordinal[0] += 1
        return Reply(status=503, body=b"<Error><Code>SlowDown</Code></Error>") if ordinal[0] == 2 else None

    server = harness.server(bucket_handler({RENDER_ARCHIVE_KEY: ARCHIVE}, interceptor=interceptor))
    # the default clients: no client_factory, so the probe's own max_retries=0 is what is under test
    [result] = run_probe(probe_config(tmp_path, server), [1], 0.3, pause_s=0)
    ranges = [req.headers["range"] for req in range_requests(server)]
    assert result.failed == 1 and result.ok > 0
    # request 1 connects (bytes 0-511), request 2 is the first counted read and answers 503; a retry would repeat it
    assert ranges[:3] == ["bytes=0-511", "bytes=0-511", f"bytes={STRIDE}-{STRIDE + BLOCK - 1}"]
    assert 2 + result.ok <= len(ranges) <= 3 + result.ok  # one request per read; one more may end past the deadline
    assert not (tmp_path / "data").exists()


def test_a_listing_failure_is_a_fetch_error(harness: Harness, tmp_path: Path) -> None:
    server = harness.server(lambda _req: Reply(status=503, body=b"<Error><Code>SlowDown</Code></Error>"))
    with pytest.raises(FetchError, match="could not list the render archive"):
        run_probe(probe_config(tmp_path, server), [1], 0.1, pause_s=0)
    assert len(server.requests) == 1  # not retried either


@pytest.mark.parametrize("keys", [[], [RENDER_ARCHIVE_KEY + ".bak"]])
def test_a_listing_without_exactly_the_archive_key_is_a_fetch_error(harness: Harness, tmp_path: Path, keys: list[str]) -> None:
    server = harness.server(bucket_handler(dict.fromkeys(keys, ARCHIVE)))
    with pytest.raises(FetchError, match="expected one object"):
        run_probe(probe_config(tmp_path, server), [1], 0.1, pause_s=0)
    assert range_requests(server) == []


def track_clients(monkeypatch: pytest.MonkeyPatch, config: Config, harness: Harness) -> tuple[Callable[[int], HttpClient], list[HttpClient], list[HttpClient]]:
    created: list[HttpClient] = []
    closed: list[HttpClient] = []
    original_close = HttpClient.close

    def recording_close(self: HttpClient) -> None:
        closed.append(self)
        original_close(self)

    monkeypatch.setattr(HttpClient, "close", recording_close)
    plain = default_client_factory(dataclasses.replace(config, http=dataclasses.replace(config.http, max_retries=0)))

    def factory(number: int) -> HttpClient:
        client = plain(number)
        created.append(client)
        return client

    return factory, created, closed


def test_every_client_is_closed_after_its_level(harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = harness.server(bucket_handler({RENDER_ARCHIVE_KEY: ARCHIVE}))
    config = probe_config(tmp_path, server)
    factory, created, closed = track_clients(monkeypatch, config, harness)
    results = run_probe(config, [2, 3], 0.2, pause_s=0, client_factory=factory)
    assert [r.workers for r in results] == [2, 3] and all(r.failed == 0 and r.ok > 0 for r in results)
    assert len(created) == 1 + 2 + 3  # the lister and the clients of the two levels
    assert {id(c) for c in closed} == {id(c) for c in created}
    assert len(closed) == len(created)


def test_the_clients_are_closed_when_a_level_raises(harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = harness.server(bucket_handler({RENDER_ARCHIVE_KEY: ARCHIVE}))
    config = probe_config(tmp_path, server)
    factory, created, closed = track_clients(monkeypatch, config, harness)

    def broken_reader(_client: HttpClient, _url: str, *, timeout_s: float) -> ReadRange:
        def read_range(first: int, last: int) -> bytes:
            raise RuntimeError("a bug in the reader")

        return read_range

    monkeypatch.setattr(probe_module, "archive_reader", broken_reader)
    with pytest.raises(RuntimeError, match="a bug in the reader"):
        run_probe(config, [2, 3], 0.2, pause_s=0, client_factory=factory)
    assert len(created) == 1 + 2  # the second level never started
    assert {id(c) for c in closed} == {id(c) for c in created}


def test_the_recommendation_is_logged(harness: Harness, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    server = harness.server(bucket_handler({RENDER_ARCHIVE_KEY: ARCHIVE}))
    with caplog.at_level(logging.INFO, logger=probe_module.logger.name):
        results = run_probe(probe_config(tmp_path, server), [1, 2], 0.2, pause_s=0)
    messages = [record.getMessage() for record in caplog.records]
    assert sum("reads/s" in m and "window" in m for m in messages) == 2
    best = best_level(results)
    assert best is not None
    assert any(f"http.fetch_workers = {best.workers}" in m for m in messages)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_probe_where_every_level_failed_warns(harness: Harness, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    def interceptor(req: Req) -> Reply | None:
        return Reply(status=503, body=b"<Error><Code>SlowDown</Code></Error>") if "range" in req.headers else None

    server = harness.server(bucket_handler({RENDER_ARCHIVE_KEY: ARCHIVE}, interceptor=interceptor))
    with caplog.at_level(logging.INFO, logger=probe_module.logger.name):
        results = run_probe(probe_config(tmp_path, server), [2], 0.1, pause_s=0)
    assert results[0].ok == 0 and results[0].failed == 2
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["every level had failed reads: probe lower worker counts (--levels)"]


# --- command line ----------------------------------------------------------------------------


def test_the_hatch_eval_script_is_listed() -> None:
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["envs"]["eval"]["scripts"]
    assert scripts["fetch-probe"] == "python -m scripts.fetch_probe {args}"


def test_main_passes_the_config_levels_and_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, list[int], float]] = []
    monkeypatch.setattr(fetch_probe, "run_probe", lambda config, levels, duration: calls.append((config.seed, levels, duration)))
    assert fetch_probe.main(["--config", str(FIXTURE_CONFIG), "--levels", "8", "16", "--duration", "2.5"]) == 0
    assert fetch_probe.main(["--config", str(FIXTURE_CONFIG)]) == 0
    assert calls[0][0] == 20261212 and calls[0][1] == [8, 16] and abs(calls[0][2] - 2.5) <= RATE_ABS_TOL
    assert calls[1][1] == [64, 128, 256, 512, 1024] and abs(calls[1][2] - 15.0) <= RATE_ABS_TOL


def test_main_maps_failures_to_exit_codes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def failing(*_args: Any, **_kwargs: Any) -> None:
        raise FetchError("could not list the render archive")

    monkeypatch.setattr(fetch_probe, "run_probe", failing)
    assert fetch_probe.main(["--config", str(FIXTURE_CONFIG)]) == 1
    assert fetch_probe.main(["--config", str(tmp_path / "missing.yaml")]) == 2


@pytest.mark.parametrize(
    "argv",
    [["--levels", "0"], ["--levels", "-4"], ["--duration", "0"], ["--duration", "inf"], ["--duration", "nan"], ["--levels"]],
)
def test_main_rejects_invalid_levels_and_durations(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        fetch_probe.main(["--config", str(FIXTURE_CONFIG), *argv])
    assert caught.value.code == 2
