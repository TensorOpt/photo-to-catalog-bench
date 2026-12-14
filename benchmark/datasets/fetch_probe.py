"""Throughput probe for ``http.fetch_workers`` (DESIGN.md §3.1, §9.3).

The render archive walk makes one 512-byte ``Range`` read per tar header, so its speed is the number of
worker threads times the round trips per second of one connection, until the network or the bucket
stops scaling. The probe measures that: for each worker count it runs that many threads, each with its
own persistent connection and no retries, reading 512-byte blocks of the render archive for a fixed time,
and counts the reads that succeeded before the deadline and the reads that failed. The rate of a level is
its counted reads over the fixed duration, so a read still in flight at the deadline does not bias it. The highest
count without a failure whose rate is still the best is the value to configure.

The probe reads from the public bucket and writes nothing under ``data/``.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from benchmark.common.logging_setup import get_logger
from benchmark.config import Config
from benchmark.datasets.fetch import (
    FetchError,
    archive_reader,
    default_client_factory,
    list_objects,
    object_url,
)
from benchmark.datasets.layout import RENDER_ARCHIVE_KEY
from benchmark.datasets.tar_index import BLOCK, ReadRange, segment_bounds
from benchmark.providers.inference import HttpClient, ProviderError

logger = get_logger(__name__)

DEFAULT_LEVELS = (64, 128, 256, 512, 1024)
DEFAULT_DURATION_S = 15.0
#: Shorter than the fetch's own timeout: a hung read must not stretch a level far past its duration.
PROBE_TIMEOUT_S = 20.0
#: Distance between two reads of one thread, so that reads spread over the thread's segment as the walk's do.
STRIDE = 1024 * 1024
#: Seconds between two levels, so the bucket's view of one level does not leak into the next.
PAUSE_S = 5.0


@dataclass(frozen=True)
class LevelResult:
    """What one worker count achieved: reads that succeeded within the ``window_s`` of the level, and reads that failed.

    ``elapsed_s`` is the real time from the start to the last thread's end, which is longer than the window by the
    reads still in flight at the deadline; it is not part of the rate."""

    workers: int
    ok: int
    failed: int
    window_s: float
    elapsed_s: float

    @property
    def rate(self) -> float:
        """Reads that succeeded before the deadline, per second of the window."""
        return self.ok / self.window_s if self.window_s > 0 else 0.0


def probe_offset(archive_size: int, workers: int, worker: int, read_number: int) -> int:
    """The 512-byte-aligned offset of a thread's ``read_number``-th read: its walk segment's start plus a
    fixed stride per read, wrapped so that the block always lies inside the archive."""
    last_block = archive_size // BLOCK - 1
    if last_block < 0:
        raise ValueError(f"the archive is smaller than one block: {archive_size} bytes")
    start = segment_bounds(archive_size, workers)[worker]
    return (start // BLOCK + read_number * (STRIDE // BLOCK)) % (last_block + 1) * BLOCK


def probe_level(
    make_reader: Callable[[int], ReadRange],
    archive_size: int,
    workers: int,
    duration_s: float,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> LevelResult:
    """Run ``workers`` threads for ``duration_s`` seconds, each reading blocks through its own reader.

    Every thread makes one read first (it opens the connection, and is not counted), then all start
    together. A successful read counts only when it finishes before the deadline (a read in flight at the
    deadline is not counted, so one slow read does not under-rate the level); a read that raises
    :class:`ProviderError` counts as failed whenever it ends, and so does a thread whose first read failed
    (it makes no further reads). Any other exception of a reader stops the level and is raised here, and so
    does an exception of the calling thread (an interrupt): every thread is released first. ``sleep`` is the
    calling thread's wait for the threads to connect."""
    clock = time.monotonic
    counts_lock = threading.Lock()
    totals = {"ok": 0, "failed": 0}
    connected = threading.Barrier(workers + 1)
    deadline = [0.0]

    def work(worker: int) -> None:
        read_range = make_reader(worker)
        ok = failed = 0
        try:
            read_range(0, BLOCK - 1)
        except ProviderError as exc:
            logger.debug("worker %d could not connect: %s", worker, exc)
            failed += 1
            usable = False
        else:
            usable = True
        connected.wait()
        read_number = 0
        while usable and clock() < deadline[0]:
            first = probe_offset(archive_size, workers, worker, read_number)
            read_number += 1
            try:
                read_range(first, first + BLOCK - 1)
            except ProviderError as exc:
                logger.debug("worker %d read at %d failed: %s", worker, first, exc)
                failed += 1
            else:
                if clock() <= deadline[0]:
                    ok += 1
        with counts_lock:
            totals["ok"] += ok
            totals["failed"] += failed

    def guarded(worker: int) -> None:
        # Anything but a failed read is a bug or a broken set-up: stop every thread instead of leaving the
        # others waiting at the barrier; the exception reaches probe_level through the worker's future.
        completed = False
        try:
            work(worker)
            completed = True
        except threading.BrokenBarrierError:
            logger.debug("worker %d stopped: another worker failed", worker)
            completed = True
        finally:
            if not completed:
                deadline[0] = 0.0
                connected.abort()

    started = clock()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fetch-probe") as pool:
        futures = [pool.submit(guarded, worker) for worker in range(workers)]
        try:
            # The barrier releases once every thread has made its first read; the deadline is set just before.
            while connected.n_waiting < workers and not connected.broken:
                sleep(0.01)
            started = clock()
            deadline[0] = 0.0 if connected.broken else started + duration_s
            try:
                connected.wait()
            except threading.BrokenBarrierError:
                logger.debug("the probe of %d workers was stopped by a worker's error", workers)
        except BaseException:
            # An interrupt of this thread: the pool's exit joins threads that would wait for the barrier for ever.
            deadline[0] = 0.0
            connected.abort()
            raise
    for future in futures:
        future.result()
    return LevelResult(workers, totals["ok"], totals["failed"], window_s=duration_s, elapsed_s=clock() - started)


def best_level(results: Sequence[LevelResult]) -> LevelResult | None:
    """The result with the highest rate among those without a failed read (the lower worker count wins a
    tie); ``None`` when every level had a failure or made no read."""
    clean = [result for result in results if result.failed == 0 and result.ok > 0]
    if not clean:
        return None
    return min(clean, key=lambda result: (-result.rate, result.workers))


def run_probe(
    config: Config,
    levels: Sequence[int] = DEFAULT_LEVELS,
    duration_s: float = DEFAULT_DURATION_S,
    *,
    pause_s: float = PAUSE_S,
    client_factory: Callable[[int], HttpClient] | None = None,
) -> list[LevelResult]:
    """Probe each worker count against the render archive of ``config.dataset.s3_base_url`` and log one
    line per level and the recommendation. Raises :class:`FetchError` when the archive cannot be listed.

    ``client_factory`` is for tests; the default makes the fetch's clients without retries (a retry would hide
    the failure being counted)."""
    base_url = config.dataset.s3_base_url
    new_client = client_factory or default_client_factory(
        dataclasses.replace(config, http=dataclasses.replace(config.http, max_retries=0))
    )
    url = object_url(base_url, RENDER_ARCHIVE_KEY)

    lister = new_client(0)
    try:
        listed = [obj for obj in list_objects(lister, base_url, RENDER_ARCHIVE_KEY) if obj.key == RENDER_ARCHIVE_KEY]
    except ProviderError as exc:
        raise FetchError(f"could not list the render archive ({exc})") from exc
    finally:
        lister.close()
    if len(listed) != 1:
        raise FetchError(f"expected one object with key {RENDER_ARCHIVE_KEY!r}, found {len(listed)}")
    archive_size = listed[0].size

    results: list[LevelResult] = []
    for position, workers in enumerate(levels):
        if position:
            time.sleep(pause_s)
        clients: list[HttpClient] = []
        clients_lock = threading.Lock()

        def make_reader(number: int, clients: list[HttpClient] = clients, clients_lock: threading.Lock = clients_lock) -> ReadRange:
            client = new_client(number)
            with clients_lock:
                clients.append(client)
            return archive_reader(client, url, timeout_s=PROBE_TIMEOUT_S)

        try:
            result = probe_level(make_reader, archive_size, workers, duration_s)
        finally:
            for client in clients:
                client.close()
        results.append(result)
        logger.info(
            "fetch_workers %5d: %7.0f reads/s (%.2f per worker), %d ok, %d failed in a %.1f s window (%.1f s elapsed)",
            result.workers, result.rate, result.rate / result.workers, result.ok, result.failed, result.window_s,
            result.elapsed_s,
        )  # fmt: skip
    best = best_level(results)
    if best is None:
        logger.warning("every level had failed reads: probe lower worker counts (--levels)")
    else:
        logger.info(
            "highest throughput without a failed read: http.fetch_workers = %d (%.0f reads/s); a level above it "
            "that is slower or has failures is past what this network and the bucket sustain",
            best.workers, best.rate,
        )  # fmt: skip
    return results
