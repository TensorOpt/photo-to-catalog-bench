"""The render member index: parallel, resynchronised tar header walk (DESIGN.md §3.1, §9.4)."""

from __future__ import annotations

import io
import json
import tarfile
import threading
import time
from pathlib import Path

import pytest

from benchmark.datasets.layout import RENDER_MEMBER_ROOT
from benchmark.datasets.tar_index import (
    TarIndexError,
    build_member_index,
    parse_header,
    read_members,
    resync,
    segment_bounds,
)
from tests.unit.datasets.world import make_tar

BLOCK = 512


def archive_members(count: int = 40) -> list[tuple[str, bytes | None]]:
    members: list[tuple[str, bytes | None]] = [("LICENSE-CC-BY-4.0.txt", b"l" * 100), (f"{RENDER_MEMBER_ROOT}/", None)]
    for index in range(count):
        model = f"M{index // 5}"
        if index % 5 == 0:
            members.append((f"{RENDER_MEMBER_ROOT}/{model}/", None))
        members.append((f"{RENDER_MEMBER_ROOT}/{model}/render/{index % 3}/render_{index}.jpg", bytes([index]) * (300 + index * 97)))
    return members


def reader_of(blob: bytes, counter: list[int] | None = None):  # type: ignore[no-untyped-def]
    def read_range(first: int, last: int) -> bytes:
        if counter is not None:
            counter.append(first)
        return blob[first : last + 1]

    return read_range


def header_offsets(blob: bytes) -> list[int]:
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        return [info.offset for info in tar.getmembers()]


def expected_files(blob: bytes) -> dict[str, tuple[int, int]]:
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        return {i.name: (i.offset_data, i.size) for i in tar.getmembers() if i.isfile()}


# --- parse_header ----------------------------------------------------------------------------


def first_block(blob: bytes) -> bytes:
    return blob[:BLOCK]


def test_parse_header_reads_name_size_and_typeflag() -> None:
    blob = make_tar([(f"{RENDER_MEMBER_ROOT}/M1/render/0/render_1.jpg", b"x" * 1234)])
    header = parse_header(first_block(blob))
    assert header is not None
    assert (header.name, header.size, header.typeflag) == (f"{RENDER_MEMBER_ROOT}/M1/render/0/render_1.jpg", 1234, "0")


def test_parse_header_accepts_the_top_level_license_and_directories() -> None:
    assert parse_header(first_block(make_tar([("LICENSE-CC-BY-4.0.txt", b"x")]))) is not None
    directory = parse_header(first_block(make_tar([(f"{RENDER_MEMBER_ROOT}/M1/", None)])))
    assert directory is not None and directory.typeflag == "5"


def test_parse_header_joins_the_ustar_prefix_field() -> None:
    long_name = f"{RENDER_MEMBER_ROOT}/" + "d" * 80 + "/" + "e" * 60 + "/render_1.jpg"  # > 100 bytes: prefix field
    header = parse_header(first_block(make_tar([(long_name, b"x")])))
    assert header is not None and header.name == long_name


def test_parse_header_rejects_a_bad_checksum_magic_name_and_zero_block() -> None:
    good = bytearray(first_block(make_tar([(f"{RENDER_MEMBER_ROOT}/a", b"x")])))
    assert parse_header(bytes(good)) is not None
    bad_checksum = bytearray(good)
    bad_checksum[0] ^= 1
    assert parse_header(bytes(bad_checksum)) is None
    bad_magic = bytearray(good)
    bad_magic[257:262] = b"nope!"
    assert parse_header(bytes(bad_magic)) is None
    assert parse_header(first_block(make_tar([("elsewhere/a", b"x")]))) is None  # name prefix
    assert parse_header(bytes(BLOCK)) is None
    assert parse_header(b"short") is None


def test_parse_header_reads_base256_sizes() -> None:
    block = bytearray(first_block(make_tar([(f"{RENDER_MEMBER_ROOT}/a", b"x")])))
    block[124:136] = (0x80).to_bytes(1, "big") + (5 * 1024**3).to_bytes(11, "big")
    block[148:156] = b" " * 8
    checksum = sum(block)
    block[148:156] = f"{checksum:06o}\0 ".encode()
    header = parse_header(bytes(block))
    assert header is not None and header.size == 5 * 1024**3


# --- segments and resynchronisation ----------------------------------------------------------


def test_segment_bounds_are_block_aligned_and_cover_the_archive() -> None:
    bounds = segment_bounds(10_000_000_000, 16)
    assert bounds[0] == 0 and bounds[-1] == 10_000_000_000 and len(bounds) == 17
    assert all(b % BLOCK == 0 for b in bounds[:-1])
    assert bounds == sorted(set(bounds))


def test_resync_finds_the_first_valid_header_at_or_after_any_offset() -> None:
    blob = make_tar(archive_members())
    headers = header_offsets(blob)
    read_range = reader_of(blob)
    for start in range(0, headers[-1] + 1, 97):  # arbitrary, mostly unaligned offsets
        expected = min(h for h in headers if h >= start)
        assert resync(read_range, start, len(blob), window=len(blob)) == expected


def test_resync_without_a_valid_header_in_the_window_is_an_error() -> None:
    blob = make_tar([(f"{RENDER_MEMBER_ROOT}/big.bin", b"\x07" * 100_000)])
    with pytest.raises(TarIndexError, match="no valid header"):
        resync(reader_of(blob), 2 * BLOCK, len(blob), window=10_000)


# --- the whole index -------------------------------------------------------------------------


@pytest.mark.parametrize("n_workers", [1, 2, 3, 5, 9])
def test_index_lists_every_regular_file_member_sorted_by_name(n_workers: int, tmp_path: Path) -> None:
    blob = make_tar(archive_members())
    index = tmp_path / "members.jsonl"
    build_member_index(
        lambda: reader_of(blob), len(blob), n_workers=n_workers, progress_dir=tmp_path, index_path=index,
        window=len(blob), run_size=7,
    )  # fmt: skip
    lines = [json.loads(line) for line in index.read_text().splitlines()]
    assert [(m["name"], m["data_offset"], m["size"]) for m in lines] == sorted(
        (name, off, size) for name, (off, size) in expected_files(blob).items()
    )
    assert all(blob[m["data_offset"] : m["data_offset"] + m["size"]] for m in lines)
    assert not any(m["name"].endswith("/") for m in lines)  # directories are not indexed


def test_adjacent_segments_meet_at_the_same_header(tmp_path: Path) -> None:
    blob = make_tar(archive_members())
    build_member_index(
        lambda: reader_of(blob), len(blob), n_workers=4, progress_dir=tmp_path, index_path=tmp_path / "m.jsonl",
        window=len(blob),
    )  # fmt: skip
    progress = sorted(tmp_path.glob("*.walk-*.jsonl"))
    assert len(progress) == 4
    starts, ends = [], []
    for path in progress:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        starts.append(records[0]["start"])
        ends.append(records[-1]["end"])
    assert ends[:-1] == starts[1:]
    assert starts[0] == 0


def test_the_end_of_archive_marker_ends_the_last_segment(tmp_path: Path) -> None:
    blob = make_tar(archive_members(40)) + bytes(10 * BLOCK)  # extra zero padding after the marker
    index = tmp_path / "m.jsonl"
    build_member_index(
        lambda: reader_of(blob), len(blob), n_workers=3, progress_dir=tmp_path, index_path=index, window=len(blob)
    )  # fmt: skip
    assert len(index.read_text().splitlines()) == len(expected_files(blob))


def test_a_false_header_inside_file_data_is_an_error(tmp_path: Path) -> None:
    forged = make_tar([(f"{RENDER_MEMBER_ROOT}/forged/render_1.jpg", b"y" * 100)])[:BLOCK]  # a valid header block
    decoy = (forged + b"\0" * BLOCK) * 40  # file data full of valid-looking headers
    blob = make_tar([(f"{RENDER_MEMBER_ROOT}/a.bin", b"a" * 2000), (f"{RENDER_MEMBER_ROOT}/decoy.bin", decoy),
                     (f"{RENDER_MEMBER_ROOT}/z.bin", b"z" * 2000)])  # fmt: skip
    with pytest.raises(TarIndexError, match="do not meet"):
        build_member_index(
            lambda: reader_of(blob), len(blob), n_workers=2, progress_dir=tmp_path, index_path=tmp_path / "m.jsonl",
            window=len(blob),
        )  # fmt: skip
    assert not (tmp_path / "m.jsonl").exists()


def test_a_mismatch_names_the_progress_files_to_delete_and_the_setting_to_keep(tmp_path: Path) -> None:
    forged = make_tar([(f"{RENDER_MEMBER_ROOT}/forged/render_1.jpg", b"y" * 100)])[:BLOCK]
    decoy = (forged + b"\0" * BLOCK) * 40
    blob = make_tar([(f"{RENDER_MEMBER_ROOT}/a.bin", b"a" * 2000), (f"{RENDER_MEMBER_ROOT}/decoy.bin", decoy),
                     (f"{RENDER_MEMBER_ROOT}/z.bin", b"z" * 2000)])  # fmt: skip
    with pytest.raises(TarIndexError, match="do not meet") as caught:
        build_member_index(
            lambda: reader_of(blob), len(blob), n_workers=2, progress_dir=tmp_path, index_path=tmp_path / "m.jsonl",
            window=len(blob),
        )  # fmt: skip
    progress = sorted(path.name for path in tmp_path.glob("*.walk-*.jsonl"))
    assert len(progress) == 2 and all(name in str(caught.value) for name in progress)
    assert "delete" in str(caught.value).lower() and "fetch_workers" in str(caught.value)


def test_a_failing_segment_stops_the_other_workers_between_header_reads(tmp_path: Path) -> None:
    blob = make_tar([(f"{RENDER_MEMBER_ROOT}/m{n}.bin", b"x" * 600) for n in range(300)])
    bounds = segment_bounds(len(blob), 3)
    reads = {"slow": 0}
    lock = threading.Lock()

    def make_reader():  # type: ignore[no-untyped-def]
        def read_range(first: int, last: int) -> bytes:
            if first >= bounds[2]:
                raise RuntimeError("boom")  # segment 2 fails on its first read
            time.sleep(0.03)  # segments 0 and 1 need over 100 header reads each: about 4 s
            with lock:
                reads["slow"] += 1
            return blob[first : last + 1]

        return read_range

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="boom"):
        build_member_index(make_reader, len(blob), n_workers=3, progress_dir=tmp_path, index_path=tmp_path / "m.jsonl", window=len(blob))
    assert time.monotonic() - started < 1.5
    settled = reads["slow"]
    time.sleep(0.2)
    assert reads["slow"] == settled  # no worker is still walking after the error surfaced
    assert not (tmp_path / "m.jsonl").exists()


def test_a_pax_record_is_an_error(tmp_path: Path) -> None:
    blob = make_tar([(f"{RENDER_MEMBER_ROOT}/é.bin", b"a" * 10)], fmt=tarfile.PAX_FORMAT)  # non-ASCII name: pax record
    with pytest.raises(TarIndexError, match="typeflag"):
        build_member_index(
            lambda: reader_of(blob), len(blob), n_workers=1, progress_dir=tmp_path, index_path=tmp_path / "m.jsonl",
        )  # fmt: skip


def test_a_gnu_long_name_record_is_an_error(tmp_path: Path) -> None:
    blob = make_tar([(f"{RENDER_MEMBER_ROOT}/" + "n" * 300, b"a" * 10)], fmt=tarfile.GNU_FORMAT)
    with pytest.raises(TarIndexError, match="typeflag"):
        build_member_index(
            lambda: reader_of(blob), len(blob), n_workers=1, progress_dir=tmp_path, index_path=tmp_path / "m.jsonl",
        )  # fmt: skip


def test_garbage_where_a_header_must_be_is_an_error(tmp_path: Path) -> None:
    blob = bytearray(make_tar(archive_members(6)))
    second = header_offsets(bytes(blob))[2]
    blob[second : second + BLOCK] = b"\x01" * BLOCK
    with pytest.raises(TarIndexError, match="invalid header"):
        build_member_index(
            lambda: reader_of(bytes(blob)), len(blob), n_workers=1, progress_dir=tmp_path, index_path=tmp_path / "m.jsonl",
        )  # fmt: skip


def test_an_interrupted_walk_resumes_where_each_segment_stopped(tmp_path: Path) -> None:
    blob = make_tar(archive_members(60))
    index = tmp_path / "m.jsonl"
    reads: list[int] = []

    def flaky_reader() -> object:
        def read_range(first: int, last: int) -> bytes:
            if len(reads) >= 40:
                raise RuntimeError("connection lost")
            reads.append(first)
            return blob[first : last + 1]

        return read_range

    with pytest.raises(RuntimeError, match="connection lost"):
        build_member_index(flaky_reader, len(blob), n_workers=1, progress_dir=tmp_path, index_path=index)  # type: ignore[arg-type]
    assert not index.exists() and list(tmp_path.glob("*.walk-*.jsonl"))
    resumed: list[int] = []
    build_member_index(lambda: reader_of(blob, resumed), len(blob), n_workers=1, progress_dir=tmp_path, index_path=index)
    total_headers = len(header_offsets(blob))
    assert len(resumed) < total_headers - 20  # it did not start over
    assert len(set(resumed) & set(reads)) <= 3  # at most the directory entries after the last recorded file
    assert [json.loads(line)["name"] for line in index.read_text().splitlines()] == sorted(expected_files(blob))


def test_a_torn_last_progress_line_is_dropped_on_resume(tmp_path: Path) -> None:
    blob = make_tar(archive_members(20))
    index = tmp_path / "m.jsonl"
    build_member_index(lambda: reader_of(blob), len(blob), n_workers=1, progress_dir=tmp_path, index_path=index)
    progress = next(tmp_path.glob("*.walk-*.jsonl"))
    lines = progress.read_text().splitlines()
    progress.write_text("\n".join(lines[:-3]) + '\n{"name": "abo-benchmark-mat')  # killed mid-write
    index.unlink()
    build_member_index(lambda: reader_of(blob), len(blob), n_workers=1, progress_dir=tmp_path, index_path=index)
    assert [json.loads(line)["name"] for line in index.read_text().splitlines()] == sorted(expected_files(blob))


def test_a_finished_index_is_not_rebuilt(tmp_path: Path) -> None:
    blob = make_tar(archive_members(10))
    index = tmp_path / "m.jsonl"
    build_member_index(lambda: reader_of(blob), len(blob), n_workers=2, progress_dir=tmp_path, index_path=index, window=len(blob))
    reads: list[int] = []
    build_member_index(lambda: reader_of(blob, reads), len(blob), n_workers=2, progress_dir=tmp_path, index_path=index, window=len(blob))
    assert reads == []


def test_read_members_streams_only_the_wanted_names(tmp_path: Path) -> None:
    blob = make_tar(archive_members(10))
    index = tmp_path / "m.jsonl"
    build_member_index(lambda: reader_of(blob), len(blob), n_workers=2, progress_dir=tmp_path, index_path=index, window=len(blob))
    files = expected_files(blob)
    wanted = {name for name in files if name.endswith("render_3.jpg")} | {"missing/name"}
    found = read_members(index, wanted)
    assert set(found) == wanted - {"missing/name"}
    assert all(found[name] == files[name] for name in found)


def test_resync_skips_a_valid_header_with_a_foreign_name() -> None:
    blob = make_tar([("other/x", b"a" * 10), (f"{RENDER_MEMBER_ROOT}/real.bin", b"b" * 10)])
    headers = header_offsets(blob)
    assert resync(reader_of(blob), 0, len(blob), window=len(blob)) == headers[1]
    assert parse_header(blob[:BLOCK], check_name=False) is not None  # it is a valid ustar header


def test_a_member_name_that_appears_twice_keeps_the_later_one_and_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    name = f"{RENDER_MEMBER_ROOT}/dup.bin"
    blob = make_tar([(name, b"first"), (f"{RENDER_MEMBER_ROOT}/other.bin", b"o" * 20), (name, b"second one")])
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        offsets = [info.offset_data for info in tar.getmembers() if info.name == name]
    index = tmp_path / "m.jsonl"
    with caplog.at_level("WARNING"):
        build_member_index(lambda: reader_of(blob), len(blob), n_workers=1, progress_dir=tmp_path, index_path=index)
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    dup = [r for r in rows if r["name"] == name]
    assert dup == [{"name": name, "data_offset": offsets[1], "size": len(b"second one")}]
    assert any(name in record.getMessage() for record in caplog.records)


def test_the_archive_ends_only_at_two_zero_blocks(tmp_path: Path) -> None:
    good = make_tar([(f"{RENDER_MEMBER_ROOT}/a.bin", b"a" * 10)])
    end = header_offsets(good)[-1] + 2 * BLOCK  # after the single member: where the marker starts
    assert good[end : end + 2 * BLOCK] == bytes(2 * BLOCK)
    one_zero = good[:end] + bytes(BLOCK) + b"\x01" * BLOCK  # a lone zero block, then something else
    with pytest.raises(TarIndexError, match="two zero blocks"):
        build_member_index(lambda: reader_of(one_zero), len(one_zero), n_workers=1, progress_dir=tmp_path, index_path=tmp_path / "m.jsonl")
    cut = good[: end + BLOCK]  # the archive stops after one zero block
    with pytest.raises(TarIndexError, match="two zero blocks"):
        build_member_index(lambda: reader_of(cut), len(cut), n_workers=1, progress_dir=tmp_path, index_path=tmp_path / "n.jsonl")


def test_a_zero_block_before_the_last_segment_is_an_error(tmp_path: Path) -> None:
    blob = bytearray(make_tar(archive_members(40)))
    third = header_offsets(bytes(blob))[3]
    blob[third : third + BLOCK] = bytes(BLOCK)
    with pytest.raises(TarIndexError, match="before the last segment"):
        build_member_index(
            lambda: reader_of(bytes(blob)), len(blob), n_workers=2, progress_dir=tmp_path, index_path=tmp_path / "m.jsonl",
            window=len(blob),
        )  # fmt: skip
