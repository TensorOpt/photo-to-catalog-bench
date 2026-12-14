"""The ``http.fetch_workers`` throughput probe (DESIGN.md §3.1, §9.3)."""

from __future__ import annotations

import threading
import tomllib
from pathlib import Path
from typing import Any

import pytest

from benchmark.datasets.fetch import FetchError
from benchmark.datasets.fetch_probe import (
    STRIDE,
    LevelResult,
    best_level,
    probe_level,
    probe_offset,
)
from benchmark.datasets.tar_index import BLOCK, ReadRange
from benchmark.providers.inference import ProviderError
from scripts import fetch_probe
from tests.fixture_files import FIXTURE_CONFIG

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
    assert result.ok == sum(len(calls) - 1 for calls in reads.values())
    assert all(last - first + 1 == BLOCK for calls in reads.values() for first, last in calls)
    assert result.seconds >= 0.2
    assert abs(result.rate - result.ok / result.seconds) <= RATE_ABS_TOL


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

    with pytest.raises(RuntimeError, match="a bug in the reader"):
        probe_level(make_reader, ARCHIVE_SIZE, 3, 30.0)


# --- recommendation --------------------------------------------------------------------------


def test_the_best_level_is_the_fastest_one_without_a_failure() -> None:
    results = [
        LevelResult(64, 3_750, 0, 15.0),
        LevelResult(512, 38_000, 0, 15.0),
        LevelResult(1024, 60_000, 18, 15.0),
    ]
    best = best_level(results)
    assert best is not None and best.workers == 512


def test_a_slower_higher_level_does_not_win_and_a_tie_goes_to_fewer_workers() -> None:
    slower = best_level([LevelResult(256, 3_000, 0, 1.0), LevelResult(512, 2_000, 0, 1.0)])
    tie = best_level([LevelResult(512, 3_000, 0, 1.0), LevelResult(256, 3_000, 0, 1.0)])
    assert slower is not None and slower.workers == 256
    assert tie is not None and tie.workers == 256


def test_there_is_no_best_level_when_every_level_failed_or_read_nothing() -> None:
    assert best_level([LevelResult(64, 10, 1, 1.0), LevelResult(128, 0, 0, 1.0)]) is None
    assert best_level([]) is None


def test_a_level_without_time_has_rate_zero() -> None:
    assert abs(LevelResult(1, 0, 0, 0.0).rate) <= RATE_ABS_TOL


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


@pytest.mark.parametrize("argv", [["--levels", "0"], ["--levels", "-4"], ["--duration", "0"], ["--levels"]])
def test_main_rejects_invalid_levels_and_durations(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        fetch_probe.main(["--config", str(FIXTURE_CONFIG), *argv])
    assert caught.value.code == 2
