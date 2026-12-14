"""Throughput probe for ``http.fetch_workers`` (DESIGN.md §3.1, §9.3).

The render archive walk makes one 512-byte ``Range`` read per tar header, so its speed is the number of
worker threads times the round trips per second of one connection, until the network or the bucket
stops scaling. The probe measures that: for each worker count it runs that many threads, each with its
own persistent connection and no retries, reading 512-byte blocks of the render archive for a fixed time,
and counts the reads that succeeded and failed. The highest count without a failure whose rate is still
the best is the value to configure.

The probe reads from the public bucket and writes nothing under ``data/``.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from benchmark.common.determinism import derive_rng
from benchmark.common.logging_setup import get_logger
from benchmark.config import Config
from benchmark.datasets.fetch import FetchError, list_objects, object_url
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
    """What one worker count achieved: successful and failed reads over ``seconds``."""

    workers: int
    ok: int
    failed: int
    seconds: float

    @property
    def rate(self) -> float:
        """Successful reads per second."""
        return self.ok / self.seconds if self.seconds > 0 else 0.0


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
    clock: Callable[[], float] = time.monotonic,
) -> LevelResult:
    """Run ``workers`` threads for ``duration_s`` seconds, each reading blocks through its own reader.

    Every thread makes one read first (it opens the connection, and is not counted), then all start
    together. A read that raises :class:`ProviderError` counts as failed, and so does a thread whose
    first read failed (it makes no further reads). Any other exception of a reader stops the level and is
    raised here."""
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

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fetch-probe") as pool:
        futures = [pool.submit(guarded, worker) for worker in range(workers)]
        # The barrier releases once every thread has made its first read; the deadline is set just before.
        while connected.n_waiting < workers and not connected.broken:
            time.sleep(0.01)
        started = clock()
        deadline[0] = 0.0 if connected.broken else started + duration_s
        try:
            connected.wait()
        except threading.BrokenBarrierError:
            logger.debug("the probe of %d workers was stopped by a worker's error", workers)
    for future in futures:
        future.result()
    return LevelResult(workers=workers, ok=totals["ok"], failed=totals["failed"], seconds=clock() - started)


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
) -> list[LevelResult]:
    """Probe each worker count against the render archive of ``config.dataset.s3_base_url`` and log one
    line per level and the recommendation. Raises :class:`FetchError` when the archive cannot be listed."""
    base_url = config.dataset.s3_base_url
    http = dataclasses.replace(config.http, max_retries=0)  # a retry would hide the failure being counted
    url = object_url(base_url, RENDER_ARCHIVE_KEY)

    def new_client(number: int) -> HttpClient:
        return HttpClient(http, rng=derive_rng(config.seed, "http_backoff", "fetch", str(number)))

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

            def read_range(first: int, last: int) -> bytes:
                return client.get_bytes(url, timeout_s=PROBE_TIMEOUT_S, byte_range=(first, last), provider="render-archive")

            return read_range

        try:
            result = probe_level(make_reader, archive_size, workers, duration_s)
        finally:
            for client in clients:
                client.close()
        results.append(result)
        logger.info(
            "fetch_workers %5d: %7.0f reads/s (%.2f per worker), %d ok, %d failed in %.1f s",
            result.workers, result.rate, result.rate / result.workers, result.ok, result.failed, result.seconds,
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
