"""``bench data fetch`` against a local stand-in bucket (DESIGN.md §3.1, §9.3, §9.4).

Every request goes to a loopback stub server; the suite guard of ``tests/conftest.py`` refuses anything else.
"""

from __future__ import annotations

import csv
import dataclasses
import gzip
import io
import json
import logging
import re
import tarfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from benchmark.config import Config, ConfigError
from benchmark.datasets.abo import SelectedObject, select_candidates_for_fetch
from benchmark.datasets.fetch import (
    MANIFEST_COLUMNS,
    FetchError,
    S3Object,
    _listing_prefix,
    extract_archive,
    list_objects,
    listing_filename,
    load_or_list,
    object_url,
    read_manifest,
    run_fetch,
    write_manifest,
)
from benchmark.datasets.layout import (
    IMAGES_METADATA_KEY,
    SMALL_IMAGES_ARCHIVE_KEY,
    SPINS_METADATA_KEY,
)
from benchmark.providers.inference import HttpClient
from tests.unit.datasets.bucket import bucket_handler
from tests.unit.datasets.test_abo import make_config
from tests.unit.datasets.world import (
    World,
    make_tar,
    spin_id,
    spin_path,
    zero_padded_rel_path,
)
from tests.unit.test_http_client import Harness, Reply, Req, StubServer

LISTING_KEYS = 2_500
RENDER_ARCHIVE = "archives/abo-benchmark-material.tar"


@pytest.fixture
def harness(request: pytest.FixtureRequest) -> Iterator[Harness]:
    h = Harness("http", lambda: request.getfixturevalue("tls"))
    yield h
    h.close()


@pytest.fixture(scope="module")
def world() -> World:
    return World.build()


def listing_requests(server: StubServer) -> list[Req]:
    return [r for r in server.requests if "list-type=2" in r.path]


def object_requests(server: StubServer) -> list[Req]:
    return [r for r in server.requests if "list-type=2" not in r.path]


# --- listings --------------------------------------------------------------------------------


def test_object_url_quotes_the_key_and_tolerates_a_trailing_slash() -> None:
    assert object_url("https://h/", "images/small/a b+c.jpg") == "https://h/images/small/a%20b%2Bc.jpg"
    assert object_url("https://h", "x") == "https://h/x"


def test_listing_file_names_replace_slashes_with_double_underscores() -> None:
    assert listing_filename("images/original/ab/") == "images__original__ab__.jsonl"
    assert listing_filename("archives/abo-listings.tar") == "archives__abo-listings.tar.jsonl"


def test_a_listing_of_2500_keys_is_read_across_three_pages(harness: Harness) -> None:
    files = {f"bulk/{n:05d}.bin": b"x" * (n % 7 + 1) for n in range(LISTING_KEYS)}
    files["other/zzz"] = b"not under the prefix"
    server = harness.server(bucket_handler(files))
    found = list_objects(harness.client(), server.url(""), "bulk/")
    assert [o.key for o in found] == sorted(k for k in files if k.startswith("bulk/"))
    assert len(found) == LISTING_KEYS
    assert found[3] == S3Object(key="bulk/00003.bin", size=3 % 7 + 1, etag=found[3].etag, last_modified="2020-01-01T00:00:00.000Z")
    pages = listing_requests(server)
    assert len(pages) == 3
    queries = [parse_qs(urlsplit(r.path).query) for r in pages]
    assert "continuation-token" not in queries[0]
    assert queries[1]["continuation-token"] == ["1000"] and queries[2]["continuation-token"] == ["2000"]
    assert all(q["prefix"] == ["bulk/"] and q["list-type"] == ["2"] for q in queries)


def test_a_listing_of_nothing_is_empty(harness: Harness) -> None:
    server = harness.server(bucket_handler({"a": b"1"}))
    assert list_objects(harness.client(), server.url(""), "zzz/") == []


def test_a_malformed_listing_is_an_error(harness: Harness) -> None:
    server = harness.server(lambda _r: Reply(body=b"<html>not a listing"))
    with pytest.raises(FetchError, match="listing"):
        list_objects(harness.client(), server.url(""), "a/")


def test_load_or_list_saves_a_sorted_jsonl_and_reuses_it(harness: Harness, tmp_path: Path) -> None:
    files = {f"p/{name}": b"x" * n for n, name in enumerate(["b", "a", "c"], start=1)}
    server = harness.server(bucket_handler(files))
    first = load_or_list(harness.client(), server.url(""), "p/", tmp_path)
    saved = tmp_path / "p__.jsonl"
    rows = [json.loads(line) for line in saved.read_text().splitlines()]
    assert [r["key"] for r in rows] == ["p/a", "p/b", "p/c"]
    assert set(rows[0]) == {"key", "size", "etag", "last_modified"} and rows[0]["size"] == 2
    n_requests = len(server.requests)
    again = load_or_list(harness.client(), server.url(""), "p/", tmp_path)
    assert again == first and len(server.requests) == n_requests  # the saved listing is reused
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p__.jsonl"]  # no temporary file left


# --- archive extraction ----------------------------------------------------------------------


def test_extract_archive_writes_members_and_a_marker_holding_the_size(tmp_path: Path) -> None:
    archive = tmp_path / "archives" / "a.tar"
    archive.parent.mkdir()
    archive.write_bytes(make_tar([("listings/", None), ("listings/metadata/x.txt", b"hello"), ("LICENSE.txt", b"l")]))
    raw = tmp_path / "raw"
    extract_archive(archive, raw)
    assert (raw / "listings" / "metadata" / "x.txt").read_bytes() == b"hello"
    assert (raw / "LICENSE.txt").read_bytes() == b"l"
    marker = archive.with_name("a.tar.extracted")
    assert marker.read_text().strip() == str(archive.stat().st_size)


def test_extract_archive_is_skipped_with_a_marker_and_redone_without_one(tmp_path: Path) -> None:
    archive = tmp_path / "a.tar"
    archive.write_bytes(make_tar([("d/f.txt", b"one")]))
    raw = tmp_path / "raw"
    extract_archive(archive, raw)
    (raw / "d" / "f.txt").write_bytes(b"changed")
    extract_archive(archive, raw)
    assert (raw / "d" / "f.txt").read_bytes() == b"changed"  # marker present: nothing extracted again
    (tmp_path / "a.tar.extracted").unlink()  # an interrupted extraction leaves no marker
    extract_archive(archive, raw)
    assert (raw / "d" / "f.txt").read_bytes() == b"one"


def test_extract_archive_redoes_the_work_when_the_marker_names_another_size(tmp_path: Path) -> None:
    archive = tmp_path / "a.tar"
    archive.write_bytes(make_tar([("d/f.txt", b"one")]))
    raw = tmp_path / "raw"
    extract_archive(archive, raw)
    (tmp_path / "a.tar.extracted").write_text("1\n")
    (raw / "d" / "f.txt").unlink()
    extract_archive(archive, raw)
    assert (raw / "d" / "f.txt").read_bytes() == b"one"


@pytest.mark.parametrize("name", ["../escape.txt", "/abs/escape.txt", "a/../../escape.txt"])
def test_extract_archive_refuses_members_outside_the_target(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "a.tar"
    archive.write_bytes(make_tar([(name, b"x")]))
    with pytest.raises(FetchError, match="unsafe"):
        extract_archive(archive, tmp_path / "raw")
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path / "a.tar.extracted").exists()


def test_extract_archive_refuses_links(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    archive = tmp_path / "a.tar"
    archive.write_bytes(buffer.getvalue())
    with pytest.raises(FetchError, match="unsafe"):
        extract_archive(archive, tmp_path / "raw")


# --- manifest --------------------------------------------------------------------------------


def row(key: str, **changes: str) -> dict[str, str]:
    base = {c: "" for c in MANIFEST_COLUMNS} | {"kind": "original", "key": key, "listed_size": "5", "status": "ok"}
    return base | changes


def test_manifest_is_sorted_by_key_and_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "fetch_manifest.csv"
    write_manifest(path, {"b": row("b"), "a": row("a", status="absent", listed_size="")})
    lines = path.read_text().splitlines()
    assert lines[0] == ",".join(MANIFEST_COLUMNS)
    assert [line.split(",")[1] for line in lines[1:]] == ["a", "b"]
    assert read_manifest(path) == {"a": row("a", status="absent", listed_size=""), "b": row("b")}
    assert read_manifest(tmp_path / "missing.csv") == {}


# --- the whole command -----------------------------------------------------------------------


def fetch_config(tmp_path: Path, server: StubServer, *, workers: int = 3, **options: Any) -> Config:
    config = make_config(tmp_path, **options)
    dataset = dataclasses.replace(config.dataset, s3_base_url=server.url(""))
    return dataclasses.replace(config, dataset=dataset, http=dataclasses.replace(config.http, fetch_workers=workers))


def manifest_rows(raw: Path) -> list[dict[str, str]]:
    with (raw / "fetch_manifest.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_fetch_downloads_extracts_selects_and_records_everything(harness: Harness, world: World, tmp_path: Path) -> None:
    server = harness.server(bucket_handler(world.files))
    config = fetch_config(tmp_path, server)
    usage: dict[int, set[int]] = defaultdict(set)

    def factory(_n: int) -> HttpClient:
        client = harness.client()
        for name in ("download", "get_bytes"):
            original = getattr(client, name)

            def traced(*args: Any, _f: Callable[..., Any] = original, _id: int = id(client), **kwargs: Any) -> Any:
                usage[_id].add(threading.get_ident())
                return _f(*args, **kwargs)

            setattr(client, name, traced)
        return client

    run_fetch(config, allow_large_fetch=False, client_factory=factory)
    data = tmp_path / "data"
    raw = data / "raw"
    assert sorted(p.name for p in data.iterdir()) == ["raw"]  # fetch writes only data/raw/
    assert all(len(threads) == 1 for threads in usage.values())  # no client is ever shared between threads
    assert 1 <= len(usage) <= config.http.fetch_workers + 1

    # step 1: archives and metadata
    for key in ("archives/abo-listings.tar", "archives/abo-images-small.tar", "benchmarks/abo-mvr.csv.xz",
                "images/metadata/images.csv.gz", "spins/metadata/spins.csv.gz"):  # fmt: skip
        assert (raw / key).read_bytes() == world.files[key]
    assert (raw / "archives" / "abo-listings.tar.extracted").read_text().strip() == str(len(world.files["archives/abo-listings.tar"]))
    for key, blob in world.extracted.items():
        assert (raw / key).read_bytes() == blob
    assert not (raw / "archives" / "abo-benchmark-material.tar").exists()  # never downloaded as an archive

    # step 2: the selection, from metadata only
    selection = select_candidates_for_fetch(raw, config)
    rows = {r["key"]: r for r in manifest_rows(raw)}
    assert [r["key"] for r in manifest_rows(raw)] == sorted(rows)
    wanted = [*selection.renders, *selection.spin_frames, *selection.originals]
    assert set(rows) == {o.key for o in wanted}
    assert set(rows[selection.renders[0].key]) == set(MANIFEST_COLUMNS)

    absent = {k for k, r in rows.items() if r["status"] == "absent"}
    assert {o.key for o in selection.renders if o.product_id == "A16@amazon.com"} == absent  # M16 is not in the archive
    for obj in wanted:
        if obj.key in absent:
            assert not (raw / obj.dest).exists() and rows[obj.key]["listed_size"] == ""
        else:
            if obj.kind != "render":
                assert (raw / obj.dest).read_bytes() == world.files[obj.key]
            assert rows[obj.key]["status"] == "ok" and int(rows[obj.key]["listed_size"]) == (raw / obj.dest).stat().st_size

    # renders come out of the archive by byte range, and match the archive's own members
    with tarfile.open(fileobj=io.BytesIO(world.files[RENDER_ARCHIVE])) as tar:
        for obj in selection.renders:
            if obj.key not in absent:
                member = tar.extractfile(obj.key)
                assert member is not None and (raw / obj.dest).read_bytes() == member.read()
    render_row = rows[selection.renders[0].key]
    assert render_row["kind"] == "render" and render_row["product_id"] == selection.renders[0].product_id
    assert (render_row["env_map"], render_row["view_id"]) == (str(selection.renders[0].env_map), str(selection.renders[0].view_id))
    assert render_row["frame_index"] == "" and render_row["image_id"] == ""
    frame = selection.spin_frames[0]
    assert rows[frame.key]["kind"] == "spin_frame" and rows[frame.key]["frame_index"] == str(frame.frame_index)

    # requests: only what the selection needs; the render archive only by Range
    requested = {unquote(urlsplit(r.path).path.lstrip("/")) for r in object_requests(server)}
    allowed = {"archives/abo-listings.tar", "archives/abo-images-small.tar", "benchmarks/abo-mvr.csv.xz",
               "images/metadata/images.csv.gz", "spins/metadata/spins.csv.gz", RENDER_ARCHIVE,
               *(o.key for o in selection.spin_frames)}  # fmt: skip
    assert requested == allowed
    assert not any(r.path.startswith("/images/original") for r in server.requests)
    archive_gets = [r for r in object_requests(server) if r.path.endswith("abo-benchmark-material.tar")]
    assert archive_gets and all("range" in r.headers for r in archive_gets)
    spin_listings = {parse_qs(urlsplit(r.path).query)["prefix"][0] for r in listing_requests(server)}
    assert f"spins/original/{spin_id('d')[:2]}/{spin_id('d')}/" in spin_listings
    assert (raw / "s3_listings" / "abo-benchmark-material.members.jsonl").is_file()
    assert (raw / "s3_listings" / "archives__abo-benchmark-material.tar.jsonl").is_file()


def test_a_second_run_makes_no_requests_at_all(harness: Harness, world: World, tmp_path: Path) -> None:
    server = harness.server(bucket_handler(world.files))
    config = fetch_config(tmp_path, server)
    run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client())
    before = (tmp_path / "data" / "raw" / "fetch_manifest.csv").read_bytes()
    n_requests = len(server.requests)
    run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client())
    assert len(server.requests) == n_requests  # files, listings and the member index are all reused
    assert (tmp_path / "data" / "raw" / "fetch_manifest.csv").read_bytes() == before


def test_an_interrupted_download_leaves_only_a_part_file_and_resumes(harness: Harness, world: World, tmp_path: Path) -> None:
    victim = f"spins/original/{spin_path(spin_id('d'), 10)}"
    cut = 10

    def interceptor(req: Req) -> Reply | None:
        if unquote(req.path.lstrip("/")) == victim and "range" not in req.headers:
            blob = world.files[victim]
            return Reply(body=blob[:cut], content_length=len(blob), close_after=True)
        return None

    server = harness.server(bucket_handler(world.files, interceptor=interceptor))
    config = fetch_config(tmp_path, server)
    raw = tmp_path / "data" / "raw"
    with pytest.raises(FetchError, match="1 "):
        run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client(max_retries=0))
    assert not (raw / victim).exists()
    assert (raw / (victim + ".part")).stat().st_size == cut
    assert [p for p in raw.rglob("*.part")] == [raw / (victim + ".part")]  # only the interrupted one
    first_rows = {r["key"] for r in manifest_rows(raw)}  # the other objects are recorded
    assert victim not in first_rows and len(first_rows) > 5

    n_before = len(server.requests)
    run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client())
    new = server.requests[n_before:]
    assert [unquote(r.path.lstrip("/")) for r in new if "list-type=2" not in r.path] == [victim]  # nothing else again
    assert next(r for r in new if "list-type=2" not in r.path).headers["range"] == f"bytes={cut}-"
    assert (raw / victim).read_bytes() == world.files[victim]
    assert not list(raw.rglob("*.part"))
    assert victim in {r["key"] for r in manifest_rows(raw)}


def test_a_short_stream_is_retried_with_range(harness: Harness, world: World, tmp_path: Path) -> None:
    victim = f"spins/original/{spin_path(spin_id('d'), 11)}"
    calls: list[int] = []

    def interceptor(req: Req) -> Reply | None:
        if unquote(req.path.lstrip("/")) == victim and not calls:
            calls.append(1)
            blob = world.files[victim]
            return Reply(body=blob[:20], content_length=len(blob), close_after=True)
        return None

    server = harness.server(bucket_handler(world.files, interceptor=interceptor))
    run_fetch(fetch_config(tmp_path, server), allow_large_fetch=False, client_factory=lambda _n: harness.client())
    mine = [r for r in server.requests if unquote(r.path.lstrip("/")) == victim]
    assert [r.headers.get("range") for r in mine] == [None, "bytes=20-"]
    assert (tmp_path / "data" / "raw" / victim).read_bytes() == world.files[victim]


def test_an_object_missing_from_the_bucket_listing_is_recorded_as_absent(harness: Harness, world: World, tmp_path: Path) -> None:
    victim = f"spins/original/{spin_path(spin_id('d'), 12)}"
    files = {k: v for k, v in world.files.items() if k != victim}
    server = harness.server(bucket_handler(files))
    run_fetch(fetch_config(tmp_path, server), allow_large_fetch=False, client_factory=lambda _n: harness.client())
    raw = tmp_path / "data" / "raw"
    rows = {r["key"]: r for r in manifest_rows(raw)}
    assert rows[victim]["status"] == "absent" and rows[victim]["listed_size"] == ""
    assert not (raw / victim).exists()
    assert victim not in {unquote(r.path.lstrip("/")) for r in object_requests(server)}


def test_the_absent_objects_are_logged_per_kind(
    harness: Harness, world: World, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    victim = f"spins/original/{spin_path(spin_id('d'), 12)}"
    files = {k: v for k, v in world.files.items() if k != victim}
    server = harness.server(bucket_handler(files))
    with caplog.at_level(logging.INFO, logger="benchmark.datasets.fetch"):
        run_fetch(fetch_config(tmp_path, server), allow_large_fetch=False, client_factory=lambda _n: harness.client())
    rows = manifest_rows(tmp_path / "data" / "raw")
    expected = {kind: sum(r["kind"] == kind and r["status"] == "absent" for r in rows) for kind in ("render", "spin_frame", "original")}
    assert expected["spin_frame"] == 1 and expected["render"] >= 1
    assert any(
        f"absent: render={expected['render']}, spin_frame=1, original=0" in record.getMessage() for record in caplog.records
    )


def test_a_render_missing_from_the_member_index_is_absent_and_a_found_one_is_fetched_by_range(
    harness: Harness, world: World, tmp_path: Path
) -> None:
    server = harness.server(bucket_handler(world.files))
    run_fetch(fetch_config(tmp_path, server, workers=2), allow_large_fetch=False, client_factory=lambda _n: harness.client())
    raw = tmp_path / "data" / "raw"
    renders = {r["product_id"]: r for r in manifest_rows(raw) if r["kind"] == "render"}
    assert renders["A16@amazon.com"]["status"] == "absent"
    assert {renders[p]["status"] for p in ("A1@amazon.com", "A3@amazon.com", "A5@amazon.com")} == {"ok"}
    sizes = [int(renders[p]["listed_size"]) for p in ("A1@amazon.com", "A3@amazon.com", "A5@amazon.com")]
    ranged = [r for r in object_requests(server) if r.path.endswith("abo-benchmark-material.tar") and "range" in r.headers]
    lengths = {int(r.headers["range"].split("-")[1]) - int(r.headers["range"].split("=")[1].split("-")[0]) + 1 for r in ranged}
    assert set(sizes) <= lengths  # one Range read of exactly the member's bytes per selected render


def test_originals_are_fetched_only_for_galleries_set_to_original(harness: Harness, world: World, tmp_path: Path) -> None:
    server = harness.server(bucket_handler(world.files))
    config = fetch_config(tmp_path, server, small="original")
    run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client())
    raw = tmp_path / "data" / "raw"
    selection = select_candidates_for_fetch(raw, config)
    assert selection.originals
    for obj in selection.originals:
        assert (raw / obj.dest).read_bytes() == world.files[obj.key]
    requested = {unquote(urlsplit(r.path).path.lstrip("/")) for r in object_requests(server)}
    assert {k for k in requested if k.startswith("images/original/")} == {o.key for o in selection.originals}
    prefixes = {parse_qs(urlsplit(r.path).query)["prefix"][0] for r in listing_requests(server)}
    assert {p for p in prefixes if p.startswith("images/original/")} <= {
        f"images/original/{o.key.split('/')[2]}/" for o in selection.originals
    }  # only the two-character folders it needs are listed


def test_the_full_gallery_at_original_needs_allow_large_fetch(harness: Harness, world: World, tmp_path: Path) -> None:
    server = harness.server(bucket_handler(world.files))
    config = fetch_config(tmp_path, server, full="original")
    with pytest.raises(ConfigError, match="allow-large-fetch"):
        run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client())
    assert server.requests == [] and not (tmp_path / "data").exists()  # refused before any work
    run_fetch(config, allow_large_fetch=True, client_factory=lambda _n: harness.client())
    raw = tmp_path / "data" / "raw"
    assert len([r for r in manifest_rows(raw) if r["kind"] == "original"]) >= 15


def test_a_rerun_after_a_config_change_merges_new_rows_and_keeps_old_ones(harness: Harness, world: World, tmp_path: Path) -> None:
    server = harness.server(bucket_handler(world.files))
    run_fetch(fetch_config(tmp_path, server), allow_large_fetch=False, client_factory=lambda _n: harness.client())
    raw = tmp_path / "data" / "raw"
    before = {r["key"] for r in manifest_rows(raw)}
    run_fetch(fetch_config(tmp_path, server, small="original"), allow_large_fetch=False, client_factory=lambda _n: harness.client())
    rows = manifest_rows(raw)
    after = {r["key"] for r in rows}
    assert before < after and any(r["kind"] == "original" for r in rows)
    assert [r["key"] for r in rows] == sorted(after)  # one row per key, sorted


def test_the_member_index_walks_in_fetch_workers_segments(harness: Harness, world: World, tmp_path: Path) -> None:
    server = harness.server(bucket_handler(world.files))
    run_fetch(fetch_config(tmp_path, server, workers=4), allow_large_fetch=False, client_factory=lambda _n: harness.client())
    progress = list((tmp_path / "data" / "raw" / "s3_listings").glob("abo-benchmark-material.members.walk-*.jsonl"))
    assert len(progress) == 4


def test_an_interrupted_member_index_walk_resumes_on_the_next_run(harness: Harness, world: World, tmp_path: Path) -> None:
    served = {"n": 0}

    def interceptor(req: Req) -> Reply | None:
        if req.path.endswith("abo-benchmark-material.tar") and "range" in req.headers:
            served["n"] += 1
            if served["n"] > 12:
                return Reply(status=503, body=b"")
        return None

    server = harness.server(bucket_handler(world.files, interceptor=interceptor))
    config = fetch_config(tmp_path, server, workers=1)
    with pytest.raises(FetchError, match="member index"):
        run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client(max_retries=0))
    raw = tmp_path / "data" / "raw"
    assert not (raw / "s3_listings" / "abo-benchmark-material.members.jsonl").exists()
    assert not (raw / "fetch_manifest.csv").exists()

    def starts(requests: list[Req]) -> list[int]:
        archive_reads = [r for r in requests if r.path.endswith("abo-benchmark-material.tar") and "range" in r.headers]
        return [int(r.headers["range"].split("=")[1].split("-")[0]) for r in archive_reads]

    n_before = len(server.requests)
    served["n"] = -(10**9)  # no more failures
    run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client())
    first, second = starts(server.requests[:n_before]), starts(server.requests[n_before:])
    assert len(set(first) & set(second)) <= 3  # the headers read before the failure are not read again
    assert (raw / "s3_listings" / "abo-benchmark-material.members.jsonl").is_file()
    assert any(r["kind"] == "render" and r["status"] == "ok" for r in manifest_rows(raw))


def test_a_failing_render_archive_listing_is_a_fetch_error(harness: Harness, world: World, tmp_path: Path) -> None:
    def interceptor(req: Req) -> Reply | None:
        if "list-type=2" in req.path and "abo-benchmark-material" in req.path:
            return Reply(status=503, body=b"")
        return None

    server = harness.server(bucket_handler(world.files, interceptor=interceptor))
    with pytest.raises(FetchError, match="render archive"):
        run_fetch(fetch_config(tmp_path, server), allow_large_fetch=False, client_factory=lambda _n: harness.client(max_retries=0))


def test_an_unexpected_tar_record_in_the_render_archive_is_a_fetch_error(harness: Harness, world: World, tmp_path: Path) -> None:
    files = dict(world.files)
    files[RENDER_ARCHIVE] = make_tar([("abo-benchmark-material/\u00e9.bin", b"a" * 10)], fmt=tarfile.PAX_FORMAT)
    server = harness.server(bucket_handler(files))
    with pytest.raises(FetchError, match="typeflag"):
        run_fetch(fetch_config(tmp_path, server, workers=1), allow_large_fetch=False, client_factory=lambda _n: harness.client())


def test_a_spin_id_the_metadata_does_not_list_is_a_fetch_error_not_a_traceback(harness: Harness, world: World, tmp_path: Path) -> None:
    files = dict(world.files)
    files[SPINS_METADATA_KEY] = gzip.compress(b"spin_id,azimuth,image_id,height,width,path\n")
    server = harness.server(bucket_handler(files))
    with pytest.raises(FetchError, match=r"spin_id .* spins\.csv\.gz does not list"):
        run_fetch(fetch_config(tmp_path, server), allow_large_fetch=False, client_factory=lambda _n: harness.client())


# --- render names are the CSV's own spelling (DESIGN.md section 3.1) -------------------------------


def test_a_zero_padded_render_name_is_found_in_the_member_index_and_fetched(harness: Harness, tmp_path: Path) -> None:
    padded = World.build(zero_padded_rel_path)  # abo-mvr.csv and the archive both write env "00", view "01", ...
    server = harness.server(bucket_handler(padded.files))
    config = fetch_config(tmp_path, server)
    run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client())
    raw = tmp_path / "data" / "raw"
    renders = {r["product_id"]: r for r in manifest_rows(raw) if r["kind"] == "render"}
    assert renders["A16@amazon.com"]["status"] == "absent"  # the archive lacks M16, as before
    chosen = select_candidates_for_fetch(raw, config).renders
    assert {o.product_id for o in chosen if renders[o.product_id]["status"] == "ok"} == {"A1@amazon.com", "A3@amazon.com", "A5@amazon.com"}
    with tarfile.open(fileobj=io.BytesIO(padded.files[RENDER_ARCHIVE])) as tar:
        for obj in chosen:
            if renders[obj.product_id]["status"] != "ok":
                continue
            assert re.fullmatch(r"abo-benchmark-material/M\d+/render/\d\d/render_\d\d\.jpg", obj.key)
            assert re.fullmatch(r"renders/M\d+/\d\d/render_\d\d\.jpg", obj.dest)
            member = tar.extractfile(obj.key)
            assert member is not None and (raw / obj.dest).read_bytes() == member.read()
            assert renders[obj.product_id]["key"] == obj.key
            assert (renders[obj.product_id]["env_map"], renders[obj.product_id]["view_id"]) == (str(obj.env_map), str(obj.view_id))


# --- standalone metadata wins over archive members (DESIGN.md section 3.1) -------------------------


def test_an_archive_member_never_replaces_a_standalone_metadata_file(harness: Harness, world: World, tmp_path: Path) -> None:
    files = dict(world.files)
    with tarfile.open(fileobj=io.BytesIO(world.files[SMALL_IMAGES_ARCHIVE_KEY])) as tar:
        members = [(m.name, tar.extractfile(m).read()) for m in tar.getmembers() if m.isfile()]  # type: ignore[union-attr]
    other = gzip.compress(b"image_id,height,width,path\nnot,the,standalone,file\n", mtime=0)
    assert other != world.files[IMAGES_METADATA_KEY]
    files[SMALL_IMAGES_ARCHIVE_KEY] = make_tar([*members, (IMAGES_METADATA_KEY, other)])
    server = harness.server(bucket_handler(files))
    config = fetch_config(tmp_path, server)
    run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client())
    raw = tmp_path / "data" / "raw"
    assert (raw / IMAGES_METADATA_KEY).read_bytes() == world.files[IMAGES_METADATA_KEY]  # the standalone bytes
    assert (raw / "archives" / "abo-images-small.tar.extracted").is_file()
    assert all((raw / key).read_bytes() == blob for key, blob in world.extracted.items())  # the rest was extracted
    n_requests = len(server.requests)
    run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client())
    assert len(server.requests) == n_requests  # nothing is downloaded again
    assert (raw / IMAGES_METADATA_KEY).read_bytes() == world.files[IMAGES_METADATA_KEY]


def test_extract_archive_skips_a_standalone_path_however_the_member_spells_it(tmp_path: Path) -> None:
    archive = tmp_path / "a.tar"
    archive.write_bytes(make_tar([("./keep/me.txt", b"archive"), ("keep//too.txt", b"archive")]))
    raw = tmp_path / "raw"
    (raw / "keep").mkdir(parents=True)
    (raw / "keep" / "me.txt").write_bytes(b"standalone")
    (raw / "keep" / "too.txt").write_bytes(b"standalone")
    extract_archive(archive, raw, skip=frozenset({"keep/me.txt", "keep/too.txt"}))
    assert (raw / "keep" / "me.txt").read_bytes() == b"standalone" and (raw / "keep" / "too.txt").read_bytes() == b"standalone"


def test_extract_archive_skips_the_members_it_is_told_to(tmp_path: Path) -> None:
    archive = tmp_path / "a.tar"
    archive.write_bytes(make_tar([("keep/me.txt", b"archive"), ("other.txt", b"o")]))
    raw = tmp_path / "raw"
    (raw / "keep").mkdir(parents=True)
    (raw / "keep" / "me.txt").write_bytes(b"standalone")
    extract_archive(archive, raw, skip=frozenset({"keep/me.txt"}))
    assert (raw / "keep" / "me.txt").read_bytes() == b"standalone" and (raw / "other.txt").read_bytes() == b"o"


def test_the_listing_prefix_branches_on_every_kind_and_raises_on_any_other() -> None:
    original = SelectedObject("original", "images/original/ab/abc.jpg", "images/original/ab/abc.jpg", "P", "abc")
    frame = SelectedObject("spin_frame", "spins/original/5b/5b000000/5b000000_01.jpg", "x", "P", frame_index=1)
    assert _listing_prefix(original) == "images/original/ab/"
    assert _listing_prefix(frame) == "spins/original/5b/5b000000/"
    for kind in ("render", "texture"):  # renders are read from the archive, never listed; the rest is unknown
        with pytest.raises(ValueError, match=kind):
            _listing_prefix(SelectedObject(kind, "a/b/c/d", "d", "P"))


# --- a failing walk segment ends the fetch promptly ------------------------------------------------


def test_a_failing_walk_segment_ends_the_fetch_in_seconds_not_after_the_other_segments(harness: Harness, world: World, tmp_path: Path) -> None:
    archive_size = len(world.files[RENDER_ARCHIVE])
    last_segment = archive_size // 4 // 512 * 512 * 3  # where the fourth of four workers starts
    delay_s = 0.4

    def interceptor(req: Req) -> Reply | None:
        match = re.fullmatch(r"bytes=(\d+)-\d*", req.headers.get("range", ""))
        if not req.path.endswith("abo-benchmark-material.tar") or match is None:
            return None
        if int(match.group(1)) >= last_segment:
            return Reply(status=503, body=b"")  # the fourth segment fails at once
        time.sleep(delay_s)  # every header read of the others is slow: they would need many seconds
        return None

    server = harness.server(bucket_handler(world.files, interceptor=interceptor))
    config = fetch_config(tmp_path, server, workers=4)
    started = time.monotonic()
    with pytest.raises(FetchError, match="member index"):
        run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client(max_retries=0), walk_window=archive_size)
    elapsed = time.monotonic() - started
    assert elapsed < 4 * delay_s, f"the fetch took {elapsed:.1f} s: the other segments were not stopped"
