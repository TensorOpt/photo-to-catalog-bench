"""Member index of the render archive by a parallel, resynchronised tar header walk (DESIGN.md §3.1).

The renders exist only as members of ``archives/abo-benchmark-material.tar``, an uncompressed POSIX tar of
about 290 GB whose members are in no computable order, so fetch builds an index of the members first
(``docs/data-notes.md`` item 3: a sequential walk of the headers would take about 65 h):

- the byte range is cut into ``n_workers`` equal, 512-byte-aligned segments;
- segment 0 starts at offset 0, every other worker reads ``window`` bytes from its segment start and
  resynchronises on the first 512-byte-aligned block that is a valid header (``ustar`` magic, matching
  checksum, a name under ``abo-benchmark-material/`` or the top-level licence);
- each worker hops header to header with one 512-byte ``Range`` read each and stops at the first header
  at or past the next segment's start; that offset must equal the next worker's resynchronisation point,
  otherwise a false header was found inside file data and the walk fails, never merging silently;
- only typeflags ``0`` (file) and ``5`` (directory) are expected; pax and GNU long-name records are errors;
- the end-of-archive marker (two zero blocks) ends the last segment; a zero block anywhere else, or a
  lone one, is an error;
- each worker appends to its own progress file, so an interrupted walk resumes where each segment
  stopped; the index is written once every segment is complete and checked against the next.

The module reads through a ``ReadRange`` callable and knows nothing about HTTP.
"""

from __future__ import annotations

import heapq
import itertools
import json
import os
import shutil
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_EXCEPTION, Executor, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from benchmark.common.determinism import canonical_json
from benchmark.common.logging_setup import get_logger
from benchmark.datasets.layout import RENDER_MEMBER_ROOT

logger = get_logger(__name__)

#: ``read_range(first, last)`` returns the bytes ``first..last`` (inclusive) of the archive.
ReadRange = Callable[[int, int], bytes]

BLOCK = 512
LICENSE_NAME = "LICENSE-CC-BY-4.0.txt"
_FILE, _DIRECTORY = "0", "5"
_NAME_END, _PREFIX_START, _PREFIX_END = 100, 345, 500
_SIZE_START, _SIZE_END = 124, 136
_CHECKSUM_START, _CHECKSUM_END, _TYPEFLAG = 148, 156, 156


class TarIndexError(RuntimeError):
    """The archive does not look the way DESIGN.md §3.1 says; never merged silently."""


class _WalkStopped(Exception):
    """A worker saw the stop event: another segment failed and its error is the one to report."""


@dataclass(frozen=True)
class TarHeader:
    """What the walk needs from a header block."""

    name: str
    size: int
    typeflag: str

    @property
    def data_blocks(self) -> int:
        return -(-self.size // BLOCK)


def _text_field(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8")


def _octal(raw: bytes) -> int:
    return int(raw.split(b"\0", 1)[0].strip() or b"0", 8)


def parse_header(block: bytes, *, check_name: bool = True) -> TarHeader | None:
    """Parse a 512-byte header block, or ``None`` if it is not a valid header.

    Valid means: ``ustar`` magic at byte 257, the checksum field equals the sum of the block with that
    field read as spaces, a decodable name and size, and (with ``check_name``) a name under
    ``abo-benchmark-material/`` or the licence file. ``check_name=False`` is for the walk, which must
    still see (and reject by typeflag) pax and GNU records whose names are something else.
    """
    if len(block) != BLOCK or block[257:262] != b"ustar":
        return None
    try:
        stored = _octal(block[_CHECKSUM_START:_CHECKSUM_END])
        computed = sum(block[:_CHECKSUM_START]) + 8 * 0x20 + sum(block[_CHECKSUM_END:])
        if stored != computed:
            return None
        name = _text_field(block[:_NAME_END])
        if block[257:263] == b"ustar\0":  # POSIX ustar: a prefix field extends the name; GNU's has none
            prefix = _text_field(block[_PREFIX_START:_PREFIX_END])
            if prefix:
                name = f"{prefix}/{name}"
        size_field = block[_SIZE_START:_SIZE_END]
        if size_field[0] & 0x80:  # base-256 for sizes that do not fit in octal
            size = int.from_bytes(bytes([size_field[0] & 0x7F]) + size_field[1:], "big")
        else:
            size = _octal(size_field)
    except ValueError:  # UnicodeDecodeError is a ValueError; so is a non-octal digit
        return None
    if check_name and not (name.startswith(f"{RENDER_MEMBER_ROOT}/") or name == LICENSE_NAME):
        return None
    return TarHeader(name, size, chr(block[_TYPEFLAG]))


def segment_bounds(archive_size: int, n_segments: int) -> list[int]:
    """``n_segments + 1`` offsets: equal segments, every start but the end 512-byte aligned."""
    if n_segments < 1:
        raise ValueError(f"n_segments must be at least 1, got {n_segments}")
    width = archive_size // n_segments // BLOCK * BLOCK
    return [k * width for k in range(n_segments)] + [archive_size]


def resync(read_range: ReadRange, start: int, archive_size: int, *, window: int) -> int:
    """The offset of the first valid header block at or after ``start`` within ``window`` bytes."""
    first = -(-start // BLOCK) * BLOCK
    last = min(start + window, archive_size) - 1
    if last - first + 1 < BLOCK:
        raise TarIndexError(f"no valid header at or after offset {start}: the window is past the archive end")
    data = read_range(first, last)
    for position in range(0, len(data) - BLOCK + 1, BLOCK):
        if parse_header(data[position : position + BLOCK]) is not None:
            return first + position
    raise TarIndexError(f"no valid header in the {len(data)} bytes from offset {start} (window {window})")


# --- one segment -----------------------------------------------------------------------------


@dataclass
class _Progress:
    """What a segment's progress file says: where it started, where to continue, whether it ended."""

    start: int | None = None
    next_offset: int | None = None
    end: int | None = None


def _load_progress(path: Path) -> _Progress:
    """Read a progress file, dropping a torn last line (a write cut short by a crash)."""
    state = _Progress()
    if not path.exists():
        return state
    good = 0
    with path.open("rb") as handle:
        for raw in handle:
            try:
                record = json.loads(raw)
            except ValueError:
                break  # a torn line: everything before it is intact
            if "start" in record:
                state.start = state.next_offset = record["start"]
            elif "end" in record:
                state.end = record["end"]
            else:
                state.next_offset = record["data_offset"] + -(-record["size"] // BLOCK) * BLOCK
            good = handle.tell()
    if good != path.stat().st_size:
        with path.open("r+b") as handle:
            handle.truncate(good)
    return state


def walk_segment(
    read_range: ReadRange,
    progress: Path,
    *,
    start: int,
    bound: int,
    archive_size: int,
    is_last: bool,
    stop: threading.Event | None = None,
) -> int:
    """Walk the headers from ``start`` to the first header at or past ``bound``; return that offset.

    Appends one JSON line per regular-file member (``name``, ``data_offset``, ``size``) to ``progress``,
    after a ``start`` line and before a closing ``end`` line; a progress file with an ``end`` line
    returns at once, one without resumes after its last member. The last segment ends at the two zero
    blocks of the end-of-archive marker or at ``archive_size``. ``stop`` is checked before every header read;
    when it is set the walk raises :class:`_WalkStopped` (the progress so far stays, so a later run resumes).
    """
    state = _load_progress(progress)
    if state.end is not None:
        return state.end
    with progress.open("a", encoding="utf-8") as out:
        if state.start is None:
            out.write(canonical_json({"start": start}) + "\n")
            out.flush()
        offset = start if state.next_offset is None else state.next_offset
        while offset < (archive_size if is_last else bound):
            if stop is not None and stop.is_set():
                raise _WalkStopped
            block = read_range(offset, offset + BLOCK - 1)
            if len(block) != BLOCK:
                raise TarIndexError(f"short header read at offset {offset}: {len(block)} bytes")
            if block == bytes(BLOCK):
                if not is_last:
                    raise TarIndexError(f"zero block at offset {offset}, before the last segment")
                if read_range(offset + BLOCK, offset + 2 * BLOCK - 1) != bytes(BLOCK):
                    raise TarIndexError(f"a zero block at offset {offset} is not followed by a second: no two zero blocks")
                break
            header = parse_header(block, check_name=False)
            if header is None:
                raise TarIndexError(f"invalid header at offset {offset}")
            if header.typeflag not in (_FILE, _DIRECTORY):
                raise TarIndexError(f"unexpected typeflag {header.typeflag!r} at offset {offset} ({header.name!r})")
            if header.typeflag == _FILE:
                out.write(canonical_json({"name": header.name, "data_offset": offset + BLOCK, "size": header.size}) + "\n")
                out.flush()
            offset += BLOCK + header.data_blocks * BLOCK
        if offset > archive_size:
            raise TarIndexError(f"the archive ends inside a member: next header at {offset}, size {archive_size}")
        out.write(canonical_json({"end": offset}) + "\n")
    return offset


# --- the whole index -------------------------------------------------------------------------


def _progress_path(progress_dir: Path, index_path: Path, archive_size: int, n_workers: int, segment: int) -> Path:
    return progress_dir / f"{index_path.stem}.walk-{archive_size}-{n_workers}-{segment}.jsonl"


def _segment_start(progress: Path) -> int | None:
    return _load_progress(progress).start


def _walk_worker(
    make_reader: Callable[[], ReadRange],
    segment: int,
    bounds: list[int],
    archive_size: int,
    progress: Path,
    window: int,
    stop: threading.Event,
) -> int:
    """One worker: resynchronise (segment 0 starts at 0) and walk its segment; return the exit offset."""
    read_range = make_reader()
    start = _segment_start(progress)
    if start is None:
        if stop.is_set():
            raise _WalkStopped
        start = 0 if segment == 0 else resync(read_range, bounds[segment], archive_size, window=window)
    return walk_segment(
        read_range, progress, start=start, bound=bounds[segment + 1], archive_size=archive_size,
        is_last=segment == len(bounds) - 2, stop=stop,
    )  # fmt: skip


def _members_of(progress: Path) -> Iterator[tuple[str, int, int]]:
    with progress.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if "name" in record:
                yield record["name"], record["data_offset"], record["size"]


def _sorted_members(progress_files: list[Path], run_dir: Path, run_size: int) -> Iterator[tuple[str, int, int]]:
    """Every member of the progress files sorted by ``(name, data_offset)``, without holding them all in
    memory: sorted runs of ``run_size`` members are spilled to ``run_dir`` and merged."""
    run_dir.mkdir(parents=True, exist_ok=True)
    runs: list[Path] = []
    members = itertools.chain.from_iterable(_members_of(path) for path in progress_files)
    while chunk := sorted(itertools.islice(members, run_size)):
        run = run_dir / f"run-{len(runs)}.jsonl"
        run.write_text("".join(canonical_json(list(item)) + "\n" for item in chunk), encoding="utf-8")
        runs.append(run)
    handles = [run.open(encoding="utf-8") for run in runs]
    try:
        streams = [(tuple(json.loads(line)) for line in handle) for handle in handles]
        yield from heapq.merge(*streams)
    finally:
        for handle in handles:
            handle.close()
        shutil.rmtree(run_dir, ignore_errors=True)


def build_member_index(
    make_reader: Callable[[], ReadRange],
    archive_size: int,
    *,
    n_workers: int,
    progress_dir: Path,
    index_path: Path,
    window: int = 1024 * 1024,
    run_size: int = 250_000,
    executor: Executor | None = None,
) -> None:
    """Write ``index_path``: one JSON line per regular-file member (``name``, ``data_offset``, ``size``),
    sorted by ``name``. Does nothing when ``index_path`` exists.

    ``make_reader`` is called once in each worker thread, so every worker can own its connection;
    ``executor`` (with at least ``n_workers`` threads) lets the caller lend its own worker threads.
    Progress files in ``progress_dir`` make an interrupted walk resumable. Raises
    :class:`TarIndexError` when a segment does not end where the next one starts, and for every
    unexpected header (invalid, pax or GNU record).
    """
    if index_path.exists():
        return
    progress_dir.mkdir(parents=True, exist_ok=True)
    bounds = segment_bounds(archive_size, n_workers)
    progress = [_progress_path(progress_dir, index_path, archive_size, n_workers, k) for k in range(n_workers)]
    pool = executor or ThreadPoolExecutor(max_workers=n_workers)
    stop = threading.Event()
    try:
        futures = [
            pool.submit(_walk_worker, make_reader, k, bounds, archive_size, progress[k], window, stop) for k in range(n_workers)
        ]
        try:
            wait(futures, return_when=FIRST_EXCEPTION)
        finally:  # the first failure (or an interrupt) stops the other workers between two header reads
            stop.set()
            wait(futures)
        errors = [error for future in futures if (error := future.exception()) is not None and not isinstance(error, _WalkStopped)]
        if errors:
            raise errors[0]
        ends = [future.result() for future in futures]
    finally:
        if executor is None:
            pool.shutdown()
    starts = [_segment_start(path) for path in progress]
    for k in range(n_workers - 1):
        if ends[k] != starts[k + 1]:
            raise TarIndexError(
                f"segment {k} ends at header offset {ends[k]} but segment {k + 1} resynchronised at "
                f"{starts[k + 1]}: they do not meet (a false header inside file data, or stale progress). Delete "
                f"the progress files {progress[k].name} and {progress[k + 1].name} in {progress_dir} to walk those "
                "segments again; if they still do not meet, the resynchronisation point is a false header for this "
                "worker count, so change http.fetch_workers. Keep http.fetch_workers unchanged to resume an "
                "interrupted walk: the progress files are named after it"
            )
    # Streamed line by line (the index is never held whole), so it is not a whole-bytes write for
    # ``io_csv.write_bytes_atomic``; like the resumable downloads it keeps its own ``.part`` then rename
    # (DESIGN.md §3.1).
    temporary = index_path.with_name(index_path.name + ".part")
    previous: tuple[str, int, int] | None = None
    count = 0
    with temporary.open("w", encoding="utf-8") as out:
        for member in _sorted_members(progress, index_path.with_name(index_path.name + ".runs"), run_size):
            if previous is not None and previous[0] == member[0]:
                logger.warning("archive member %s appears twice; the later one wins", member[0])
            elif previous is not None:
                out.write(canonical_json({"name": previous[0], "data_offset": previous[1], "size": previous[2]}) + "\n")
                count += 1
            previous = member
        if previous is not None:
            out.write(canonical_json({"name": previous[0], "data_offset": previous[1], "size": previous[2]}) + "\n")
            count += 1
    os.replace(temporary, index_path)
    logger.info("member index of %d files written to %s", count, index_path)


def iter_index(index_path: Path) -> Iterator[tuple[str, int, int]]:
    """``(name, data_offset, size)`` of every indexed member, in name order."""
    with index_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            yield record["name"], record["data_offset"], record["size"]


def read_members(index_path: Path, wanted: set[str]) -> dict[str, tuple[int, int]]:
    """``name -> (data_offset, size)`` for the wanted names the index holds (streamed, never loaded whole)."""
    found: dict[str, tuple[int, int]] = {}
    for name, data_offset, size in iter_index(index_path):
        if name in wanted:
            found[name] = (data_offset, size)
    return found
