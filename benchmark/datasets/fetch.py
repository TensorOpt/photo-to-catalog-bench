"""``bench data fetch``: archives, metadata and the individual objects of the selection (DESIGN.md §3.1).

Plain HTTPS against the public bucket (``dataset.s3_base_url``): ``GET`` for objects, ``ListObjectsV2``
(``?list-type=2&prefix=...``, paged on ``IsTruncated`` and ``NextContinuationToken``) for keys and sizes.
Fetch writes only below ``data/raw/``, and every bucket key sits at the same relative path there:

1. the metadata archives (``abo-listings.tar``, ``abo-images-small.tar``), ``abo-mvr.csv.xz``,
   ``images/metadata/images.csv.gz`` (always, whether or not an extracted archive also holds it) and
   (unless the spin set is off) ``spins/metadata/spins.csv.gz`` are downloaded whole and the archives
   extracted, never over one of those standalone files (``<archive>.extracted`` marks a finished extraction);
2. :func:`benchmark.datasets.abo.select_candidates_for_fetch` chooses the individual objects;
3. their listings (per two-character folder for originals, per sequence for spin frames) give the sizes;
4. renders are read out of ``archives/abo-benchmark-material.tar`` by ``Range`` through the member index
   of :mod:`benchmark.datasets.tar_index`, never as a whole archive;
5. everything is downloaded with ``http.fetch_workers`` workers, each thread with its own persistent
   connection, and ``fetch_manifest.csv`` records one row per key (``ok`` or ``absent``), merged on re-run.

Every ``ListObjectsV2`` result is saved under ``data/raw/s3_listings/`` and reused on a re-run.
"""

from __future__ import annotations

import csv
import io
import itertools
import json
import shutil
import tarfile
import threading
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TypeVar
from urllib.parse import quote

from benchmark.common.determinism import canonical_json, derive_rng
from benchmark.common.logging_setup import get_logger
from benchmark.config import Config, ConfigError
from benchmark.datasets.abo import (
    AboDataError,
    FetchSelection,
    SelectedObject,
    select_candidates_for_fetch,
)
from benchmark.datasets.layout import (
    IMAGES_METADATA_KEY,
    KIND_ORIGINAL,
    KIND_RENDER,
    KIND_SPIN_FRAME,
    KINDS,
    LISTINGS_CACHE_DIR,
    MANIFEST_NAME,
    METADATA_ARCHIVES,
    MVR_KEY,
    RENDER_ARCHIVE_KEY,
    SPINS_METADATA_KEY,
    STANDALONE_METADATA_KEYS,
    STATUS_ABSENT,
    STATUS_OK,
    raw_path,
)
from benchmark.datasets.tar_index import (
    ReadRange,
    TarIndexError,
    build_member_index,
    read_members,
)
from benchmark.io_csv import write_bytes_atomic
from benchmark.providers.inference import HttpClient, ProviderError

logger = get_logger(__name__)

#: Socket timeout of every fetch request (s): fixed, not configurable (DESIGN.md §3.1). It
#: bounds one socket read, not a whole file, so a large archive still streams.
FETCH_TIMEOUT_S = 60.0
MANIFEST_COLUMNS = (
    "kind", "key", "product_id", "image_id", "env_map", "view_id", "frame_index", "listed_size", "status",
)  # fmt: skip
MEMBER_INDEX_NAME = "abo-benchmark-material.members.jsonl"
_LISTING_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_T = TypeVar("_T")
_R = TypeVar("_R")


class FetchError(RuntimeError):
    """Some objects could not be fetched, or an archive or listing is not as expected."""


@dataclass(frozen=True)
class S3Object:
    """One key of a ``ListObjectsV2`` result."""

    key: str
    size: int
    etag: str
    last_modified: str


# --- listings --------------------------------------------------------------------------------


def object_url(base_url: str, key: str) -> str:
    return f"{base_url.rstrip('/')}/{quote(key, safe='/')}"


def listing_filename(prefix: str) -> str:
    """The saved listing of a prefix: its name with ``/`` replaced by ``__`` (DESIGN.md §3.1)."""
    return prefix.replace("/", "__") + ".jsonl"


def _parse_page(body: bytes, prefix: str) -> tuple[list[S3Object], str | None]:
    """The objects of one page and the continuation token (``None`` on the last page)."""
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        raise FetchError(f"malformed listing for prefix {prefix!r}: {exc}") from exc
    if root.tag != f"{_LISTING_NS}ListBucketResult":
        raise FetchError(f"listing for prefix {prefix!r} is not a ListBucketResult: {root.tag}")

    def text(element: ET.Element, name: str) -> str:
        child = element.find(f"{_LISTING_NS}{name}")
        if child is None or child.text is None:
            raise FetchError(f"listing for prefix {prefix!r}: an entry has no {name}")
        return child.text

    objects = [
        S3Object(text(c, "Key"), int(text(c, "Size")), text(c, "ETag"), text(c, "LastModified"))
        for c in root.findall(f"{_LISTING_NS}Contents")
    ]
    truncated = text(root, "IsTruncated") == "true"
    return objects, text(root, "NextContinuationToken") if truncated else None


def list_objects(client: HttpClient, base_url: str, prefix: str, *, timeout_s: float = FETCH_TIMEOUT_S) -> list[S3Object]:
    """Every object under ``prefix``, sorted by key: pages of at most 1,000 keys until ``IsTruncated`` is false."""
    objects: list[S3Object] = []
    token: str | None = None
    while True:
        query = f"list-type=2&prefix={quote(prefix, safe='')}"
        if token is not None:
            query += f"&continuation-token={quote(token, safe='')}"
        body = client.get_bytes(f"{base_url.rstrip('/')}/?{query}", timeout_s=timeout_s, provider="s3-list")
        page, token = _parse_page(body, prefix)
        objects += page
        if token is None:
            return sorted(objects, key=lambda obj: obj.key)


def _atomic_write(path: Path, text: str) -> None:
    """A small whole-text file, written by the one atomic writer; the streamed downloads keep their own
    ``.part`` pattern, which resumes (DESIGN.md §3.1)."""
    write_bytes_atomic(path.parent, path.name, text.encode("utf-8"))


def load_or_list(client: HttpClient, base_url: str, prefix: str, listings_dir: Path) -> list[S3Object]:
    """The listing of ``prefix``: the saved file when there is one, else list it and save it.

    Saved as JSON Lines (``key``, ``size``, ``etag``, ``last_modified``), sorted by key (DESIGN.md §3.1).
    A saved listing is never refreshed: delete its file to list the prefix again.
    """
    path = listings_dir / listing_filename(prefix)
    if path.is_file():
        return [S3Object(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]
    objects = list_objects(client, base_url, prefix)
    _atomic_write(path, "".join(canonical_json(vars(obj)) + "\n" for obj in objects))
    return objects


# --- archives --------------------------------------------------------------------------------


def _safe_destination(name: str, raw_dir: Path, archive: Path) -> Path:
    pure = PurePosixPath(name)
    if pure.is_absolute() or ".." in pure.parts:
        raise FetchError(f"unsafe member {name!r} in {archive}")
    return raw_dir.joinpath(*pure.parts)


def extract_archive(archive: Path, raw_dir: Path, *, skip: frozenset[str] = frozenset()) -> None:
    """Extract ``archive`` into ``raw_dir`` and write ``<archive>.extracted`` holding the archive's size.

    Skipped when the marker names the archive's current size; a missing marker (an interrupted
    extraction) or another size extracts everything again. Only regular files and directories are
    accepted; an absolute or ``..`` path or any other member type is a :class:`FetchError`. A regular
    file whose path is in ``skip`` is left out (a file downloaded on its own wins over the same path in an
    archive, DESIGN.md §3.1).
    """
    marker = archive.with_name(archive.name + ".extracted")
    size = archive.stat().st_size
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == str(size):
        return
    logger.info("extracting %s into %s", archive, raw_dir)
    with tarfile.open(archive) as tar:
        for member in tar:
            destination = _safe_destination(member.name, raw_dir, archive)
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            elif member.isreg() and destination.relative_to(raw_dir).as_posix() in skip:  # normalised, as ``./x`` is ``x``
                logger.info("not extracting %s from %s: the standalone file wins", member.name, archive)
            elif member.isreg():
                source = tar.extractfile(member)
                assert source is not None  # a regular file always has data
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source, destination.open("wb") as out:
                    shutil.copyfileobj(source, out)
            else:
                raise FetchError(f"unsafe member {member.name!r} of type {member.type!r} in {archive}")
    _atomic_write(marker, f"{size}\n")


# --- manifest --------------------------------------------------------------------------------


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    """``fetch_manifest.csv`` as ``key -> row``; empty when the file does not exist."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise FetchError(f"{path} has columns {reader.fieldnames}, expected {list(MANIFEST_COLUMNS)}")
        return {row["key"]: row for row in reader}


def write_manifest(path: Path, rows: dict[str, dict[str, str]]) -> None:
    """Write one row per key, sorted by key (atomically)."""
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows[key] for key in sorted(rows))
    _atomic_write(path, text.getvalue())


def _manifest_row(obj: SelectedObject, size: int | None) -> dict[str, str]:
    def cell(value: object) -> str:
        return "" if value is None else str(value)

    return {
        "kind": obj.kind, "key": obj.key, "product_id": obj.product_id, "image_id": obj.image_id,
        "env_map": cell(obj.env_map), "view_id": cell(obj.view_id), "frame_index": cell(obj.frame_index),
        "listed_size": cell(size), "status": STATUS_ABSENT if size is None else STATUS_OK,
    }  # fmt: skip


# --- workers ---------------------------------------------------------------------------------


class Clients:
    """``workers`` long-lived threads and one :class:`HttpClient` per thread, never shared (DESIGN.md
    §3.1); the connections persist across the stages of a fetch."""

    def __init__(self, factory: Callable[[int], HttpClient], workers: int) -> None:
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self._factory = factory
        self._local = threading.local()
        self._all: list[HttpClient] = []
        self._lock = threading.Lock()
        self._numbers = itertools.count()

    def get(self) -> HttpClient:
        client: HttpClient | None = getattr(self._local, "client", None)
        if client is None:
            with self._lock:
                client = self._factory(next(self._numbers))
                self._all.append(client)
            self._local.client = client
        return client

    def close(self) -> None:
        self.pool.shutdown()
        for client in self._all:
            client.close()


def map_on_workers(
    clients: Clients, items: Sequence[_T], work: Callable[[HttpClient, _T], _R]
) -> list[_R | ProviderError]:
    """Run ``work`` over ``items`` on the worker threads, in input order; a failed request is returned as
    its :class:`ProviderError` in place of the result (other exceptions propagate)."""

    def call(item: _T) -> _R | ProviderError:
        try:
            return work(clients.get(), item)
        except ProviderError as exc:
            logger.error("%s", exc)
            return exc

    return list(clients.pool.map(call, items))


def _fetch_object(client: HttpClient, base_url: str, key: str, size: int, dest: Path, *, range_url_key: str | None = None,
                  range_start: int | None = None) -> None:  # fmt: skip
    """Download ``key`` to ``dest`` unless a file of the right size is already there."""
    if dest.is_file() and dest.stat().st_size == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    client.download(
        object_url(base_url, range_url_key or key), dest, expected_size=size, timeout_s=FETCH_TIMEOUT_S, range_start=range_start
    )


def _exact(objects: Iterable[S3Object], key: str) -> S3Object:
    for obj in objects:
        if obj.key == key:
            return obj
    raise FetchError(f"{key} is not in the bucket listing")


def _listing_prefix(obj: SelectedObject) -> str:
    """The prefix whose listing holds this object's size: its folder (a spin sequence) or its
    two-character folder under ``images/original/``. Renders are sized by the member index, not listed;
    ``ValueError`` for them and for any other kind."""
    parts = obj.key.split("/")
    if obj.kind == KIND_ORIGINAL:
        return "/".join(parts[:3]) + "/"
    if obj.kind == KIND_SPIN_FRAME:
        return "/".join(parts[:-1]) + "/"
    raise ValueError(f"no bucket listing holds the size of a {obj.kind!r} object ({obj.key})")


def default_client_factory(config: Config) -> Callable[[int], HttpClient]:
    """The factory of the fetch's clients: client ``number`` has its own persistent connection and seeded backoff."""

    def make(number: int) -> HttpClient:
        return HttpClient(config.http, rng=derive_rng(config.seed, "http_backoff", "fetch", str(number)))

    return make


def archive_reader(client: HttpClient, url: str, *, timeout_s: float = FETCH_TIMEOUT_S) -> ReadRange:
    """A ``ReadRange`` of the render archive at ``url`` over ``client``: inclusive byte ranges, one request each."""

    def read_range(first: int, last: int) -> bytes:
        return client.get_bytes(url, timeout_s=timeout_s, byte_range=(first, last), provider="render-archive")

    return read_range


# --- the command -----------------------------------------------------------------------------


def run_fetch(
    config: Config,
    *,
    allow_large_fetch: bool,
    client_factory: Callable[[int], HttpClient] | None = None,
    walk_window: int = 1024 * 1024,
) -> None:
    """Run ``bench data fetch`` (see the module docstring).

    ``ConfigError`` when the ``full`` gallery is set to ``original`` (about 110 GB of originals) and
    ``allow_large_fetch`` is false, before anything is written. :class:`FetchError` after the
    manifest of everything that did succeed is written when some objects failed for good; running
    fetch again resumes them. ``client_factory`` and ``walk_window`` are for tests.
    """
    if config.defaults.catalog_images.full == "original" and not allow_large_fetch:
        raise ConfigError(
            "defaults.catalog_images.full is 'original': that fetches every original image (about 110 GB, "
            "DESIGN.md §3.1); pass --allow-large-fetch to confirm"
        )
    raw = raw_path(config.paths.data_dir)
    listings_dir = raw / LISTINGS_CACHE_DIR
    base_url, workers = config.dataset.s3_base_url, config.http.fetch_workers
    clients = Clients(client_factory or default_client_factory(config), workers)
    try:
        _fetch_metadata(config, clients, raw, listings_dir)
        try:
            selection = select_candidates_for_fetch(raw, config)
        except AboDataError as exc:
            raise FetchError(str(exc)) from exc
        _fetch_selection(selection, clients, base_url, workers, raw, listings_dir, walk_window)
    finally:
        clients.close()


def _fetch_metadata(config: Config, clients: Clients, raw: Path, listings_dir: Path) -> None:
    base_url = config.dataset.s3_base_url
    keys = [*METADATA_ARCHIVES, MVR_KEY, IMAGES_METADATA_KEY]
    if config.dataset.spin.max_queries > 0:
        keys.append(SPINS_METADATA_KEY)
    listed = map_on_workers(clients, keys, lambda client, key: _exact(load_or_list(client, base_url, key, listings_dir), key))
    objects = [item for item in listed if isinstance(item, S3Object)]
    if len(objects) != len(keys):
        raise FetchError("could not list the archives and metadata; nothing to select from")
    sizes = map_on_workers(clients, objects, lambda client, obj: _fetch_object(client, base_url, obj.key, obj.size, raw / obj.key))
    if any(isinstance(result, ProviderError) for result in sizes):
        raise FetchError("could not download the archives and metadata; run fetch again to resume")
    for archive in METADATA_ARCHIVES:
        extract_archive(raw / archive, raw, skip=STANDALONE_METADATA_KEYS)


def _fetch_selection(
    selection: FetchSelection, clients: Clients, base_url: str, workers: int, raw: Path, listings_dir: Path, walk_window: int
) -> None:
    objects = selection.objects
    others = [obj for obj in objects if obj.kind != KIND_RENDER]
    prefixes = sorted({_listing_prefix(obj) for obj in others})
    listed = map_on_workers(clients, prefixes, lambda client, prefix: load_or_list(client, base_url, prefix, listings_dir))
    if any(isinstance(result, ProviderError) for result in listed):
        raise FetchError("could not list the objects of the selection; run fetch again to resume")
    sizes = {obj.key: obj.size for result in listed if not isinstance(result, ProviderError) for obj in result}

    members: dict[str, tuple[int, int]] = {}
    archive_size = 0
    if selection.renders:
        try:
            archive = _exact(load_or_list(clients.get(), base_url, RENDER_ARCHIVE_KEY, listings_dir), RENDER_ARCHIVE_KEY)
        except ProviderError as exc:
            raise FetchError(f"could not list the render archive ({exc}); run fetch again to resume") from exc
        archive_size = archive.size
        members = _render_members(selection, clients, base_url, workers, listings_dir, archive_size, walk_window)

    tasks: list[tuple[SelectedObject, int | None, int | None]] = []  # object, size, offset in the archive
    for obj in objects:
        if obj.kind == KIND_RENDER:
            found = members.get(obj.key)
            tasks.append((obj, found[1] if found else None, found[0] if found else None))
        else:
            tasks.append((obj, sizes.get(obj.key), None))
    present = [task for task in tasks if task[1] is not None]

    def download(client: HttpClient, task: tuple[SelectedObject, int | None, int | None]) -> None:
        obj, size, offset = task
        assert size is not None
        _fetch_object(
            client, base_url, obj.key, size, raw / obj.dest,
            range_url_key=RENDER_ARCHIVE_KEY if obj.kind == KIND_RENDER else None, range_start=offset,
        )  # fmt: skip

    results = map_on_workers(clients, present, download)
    failed = {task[0].key for task, result in zip(present, results, strict=True) if isinstance(result, ProviderError)}
    manifest_path = raw / MANIFEST_NAME
    rows = read_manifest(manifest_path)
    rows.update({obj.key: _manifest_row(obj, size) for obj, size, _ in tasks if obj.key not in failed})
    write_manifest(manifest_path, rows)
    absent = {kind: sum(obj.kind == kind and size is None for obj, size, _ in tasks) for kind in KINDS}
    logger.info(
        "fetch manifest: %d objects selected, %d absent: %s, %d failed", len(tasks), sum(absent.values()),
        ", ".join(f"{kind}={count}" for kind, count in absent.items()), len(failed),
    )  # fmt: skip
    if failed:
        raise FetchError(f"{len(failed)} of {len(tasks)} objects could not be downloaded; run fetch again to resume")


def _render_members(
    selection: FetchSelection, clients: Clients, base_url: str, workers: int, listings_dir: Path, archive_size: int,
    walk_window: int,
) -> dict[str, tuple[int, int]]:  # fmt: skip
    """Build (or resume) the member index of the render archive and look up the selected renders."""
    url = object_url(base_url, RENDER_ARCHIVE_KEY)

    def make_reader() -> ReadRange:
        return archive_reader(clients.get(), url)

    index_path = listings_dir / MEMBER_INDEX_NAME
    try:
        build_member_index(make_reader, archive_size, n_workers=workers, progress_dir=listings_dir, index_path=index_path, window=walk_window,
                           executor=clients.pool)
    except (ProviderError, TarIndexError) as exc:
        raise FetchError(f"the render member index walk failed ({exc}); run fetch again to resume it") from exc
    return read_members(index_path, {obj.key for obj in selection.renders})
