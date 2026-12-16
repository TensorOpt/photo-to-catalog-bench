"""``bench data customer``: the customer photo query set (DESIGN.md §3.8).

``--fetch N`` chooses the candidate photos (one per relevance group, in a seeded walk of the groups) and downloads
the first ``N`` of the walk below ``data/raw/customer_photos/``. ``--build`` reads the labels a reader wrote
(``labels.csv``) and writes ``queries_customer.csv``, ``queries/customer/`` and ``customer_meta.json`` below
``data/prepared/``. Neither changes a file of ``bench data fetch`` or ``bench data prepare``; no paid call.
"""

from __future__ import annotations

import csv
import hashlib
import json
import threading
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from PIL import Image

from benchmark.common.determinism import derive_rng
from benchmark.common.logging_setup import get_logger
from benchmark.config import CUSTOMER_QUERY_SET, Config
from benchmark.datasets.fetch import FETCH_TIMEOUT_S, Clients, map_on_workers
from benchmark.datasets.images import normalise_to_rgb
from benchmark.datasets.layout import (
    CUSTOMER_LABELS_NAME,
    CUSTOMER_MATCHES_DIR,
    CUSTOMER_PHOTOS_DIR,
    CUSTOMER_RAW_DIR,
    prepared_path,
    raw_path,
)
from benchmark.datasets.prepare import (
    LeakageCheck,
    encode_resized,
    perceptual_hash_of,
    query_id_of,
    remove_unlisted,
)
from benchmark.datasets.prepared import (
    read_catalog_images,
    read_prepare_meta,
    read_products,
    read_queries,
)
from benchmark.io_csv import (
    CUSTOMER_CANDIDATES_HEADER,
    CUSTOMER_CANDIDATES_NAME,
    ROLE_MEASURED,
    ROLE_SMOKE,
    ROLE_WARMUP,
    write_bytes_atomic,
    write_customer_candidates_csv,
    write_customer_meta,
    write_queries_csv,
)
from benchmark.providers.inference import HttpClient, ProviderError

logger = get_logger(__name__)

#: Stop screening at this many usable photos, the size of the spin set (DESIGN.md §3.8). A constant, not a config key:
#: a new key under ``dataset`` would make ``replay`` refuse every published run (DESIGN.md §5.9).
CUSTOMER_MAX_QUERIES = 1000
#: How many of the screened photos the second reader labels (DESIGN.md §3.8).
SECOND_READER_SIZE = 100
#: Download threads: a public image CDN, not S3 (DESIGN.md §3.8).
CUSTOMER_FETCH_WORKERS = 8
#: The only hosts a photo link may point to, over https.
PHOTO_HOSTS = ("images-na.ssl-images-amazon.com", "m.media-amazon.com")
#: HTTP statuses that make a photo ``absent``; any other failure aborts the fetch.
ABSENT_STATUSES = (403, 404, 410)
#: The fetch stops after this many failures that are neither ``ok`` nor ``absent`` (the CDN refuses us).
MAX_FETCH_FAILURES = 10
STATUS_OK = "ok"
STATUS_ABSENT = "absent"
#: The labels of DESIGN.md §3.8, in the order of its table, and the rotations (degrees clockwise).
LABEL_USABLE = "usable"
LABELS = (LABEL_USABLE, "not_visible", "other_product", "contents_only", "person", "unreadable")
ROTATIONS = (0, 90, 180, 270)
LABELS_HEADER = ("position", "group_id", "label", "rotation")
REASON_PHASH_MATCH = "phash_match"


class CustomerError(RuntimeError):
    """The matches, candidates or labels are not as DESIGN.md §3.8 requires, or a photo could not be fetched."""


@dataclass(frozen=True)
class Candidate:
    """One photo of the walk: one row of ``candidates.csv`` without its status."""

    position: int
    group_id: str
    product_id: str
    asin: str
    url: str

    @property
    def file(self) -> str:
        """The local file below ``data/raw/customer_photos/``, named from the position, never from the link."""
        return f"{CUSTOMER_PHOTOS_DIR}/{self.position:05d}.jpg"

    def key(self) -> tuple[str, ...]:
        """The cells of ``candidates.csv`` that the walk decides (everything but ``file`` and ``status``)."""
        return (str(self.position), self.group_id, self.product_id, self.asin, self.url)


@dataclass(frozen=True)
class Match:
    """One review of ``matches/*.jsonl`` with an ``asin`` match: the reviewed ``asin`` and its photo links."""

    asin: str
    urls: tuple[str, ...]


@dataclass(frozen=True)
class Label:
    """One row of ``labels.csv`` and the line it stands on."""

    position: int
    group_id: str
    label: str
    rotation: int
    line: int


#: Rotating clockwise by a label's degrees is Pillow's counter-clockwise transpose of the complement. Every valid
#: rotation has an entry (CLAUDE.md, exhaustive branching).
_CLOCKWISE = {
    0: None,
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


# --- the matches -----------------------------------------------------------------------------


def _check_url(url: str) -> str | None:
    """Why ``url`` is not an https link to one of :data:`PHOTO_HOSTS`, or ``None`` when it is."""
    if any(ord(char) <= 32 or ord(char) == 127 for char in url):
        return "a link with a space or control character"
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        return f"not a valid link ({exc})"
    if parts.scheme != "https":
        return "a link that is not https"
    if parts.hostname not in PHOTO_HOSTS:
        return f"a link to {parts.hostname!r}, not one of {', '.join(PHOTO_HOSTS)}"
    if parts.username is not None or parts.password is not None or port not in (None, 443):
        return "a link with credentials or a port"
    return None


def _parse_match(line: str) -> Match | None:
    """The :class:`Match` of one JSON line, ``None`` when it is not an ``asin`` match; ``ValueError`` for a bad line."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not JSON ({exc})") from exc
    if not isinstance(record, dict):
        raise ValueError("not a JSON object")  # noqa: TRY004 - every bad line is one ValueError, named by its caller
    asin, matched, urls = record.get("asin"), record.get("asin_match"), record.get("urls")
    if not isinstance(asin, str) or not isinstance(matched, bool) or not isinstance(urls, list) or not all(isinstance(u, str) for u in urls):
        raise ValueError("needs a string asin, a boolean asin_match and a list of string urls")
    if not matched:
        return None
    for url in urls:
        if (problem := _check_url(url)) is not None:
            raise ValueError(f"{problem}: {url!r}")
    return Match(asin, tuple(urls))


def read_matches(matches_dir: Path) -> list[Match]:
    """The ``asin_match`` rows of every ``*.jsonl`` file of ``matches_dir``, files in name order.

    ``CustomerError`` when there is no such file, a line is not a JSON object with ``asin``, ``asin_match`` and
    ``urls``, or a link of a counted row is not an https link to one of :data:`PHOTO_HOSTS`.
    """
    files = sorted(matches_dir.glob("*.jsonl"))
    if not files:
        raise CustomerError(f"no *.jsonl file in {matches_dir}: the review matches of DESIGN.md §3.8 are missing")
    matches: list[Match] = []
    for path in files:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    match = _parse_match(line)
                except ValueError as exc:
                    raise CustomerError(f"{path.name}:{number}: {exc}") from exc
                if match is not None:
                    matches.append(match)
    return matches


# --- the walk --------------------------------------------------------------------------------


def plan_walk(
    seed: int, listings: Iterable[tuple[str, str]], reserved_groups: Collection[str], matches: Iterable[Match]
) -> tuple[Candidate, ...]:
    """The walk of DESIGN.md §3.8: one candidate per eligible group, in the seeded order of the groups.

    ``listings`` are the ``(product_id, group_id)`` pairs of the gallery, an ``asin`` is the part of a ``product_id``
    before ``@``. An ``asin`` in more than one group has ambiguous photos, and so has a link that belongs to more than
    one group (through any of its ``asin``s, ambiguous or not); the reserved groups are left out after that. Each of
    the remaining groups is a candidate. The walk is a permutation of the sorted candidate groups
    (``customer_group_order``); in a group the photo is drawn from its links sorted ascending (``customer_photo``);
    its ``asin`` is the smallest ``asin`` of the link, its product the smallest listing of that ``asin``.
    Independent of the order of every input.
    """
    products_of_asin: dict[str, list[str]] = defaultdict(list)
    groups_of_asin: dict[str, set[str]] = defaultdict(set)
    for product_id, group_id in listings:
        asin = product_id.partition("@")[0]
        products_of_asin[asin].append(product_id)
        groups_of_asin[asin].add(group_id)
    asins_of_link: dict[str, set[str]] = defaultdict(set)
    groups_of_link: dict[str, set[str]] = defaultdict(set)
    for match in matches:
        if match.asin not in groups_of_asin:
            continue  # a product that is not in the gallery
        for url in match.urls:
            asins_of_link[url].add(match.asin)
            groups_of_link[url] |= groups_of_asin[match.asin]
    links_of_group: dict[str, list[str]] = defaultdict(list)
    for url, groups in groups_of_link.items():
        if len(groups) == 1:
            links_of_group[next(iter(groups))].append(url)
    eligible = sorted(group for group in links_of_group if group not in reserved_groups)
    order = derive_rng(seed, "customer_group_order").permutation(len(eligible))
    walk = []
    for position, index in enumerate(order):
        group = eligible[int(index)]
        links = sorted(links_of_group[group])
        url = links[int(derive_rng(seed, "customer_photo", group).integers(len(links)))]
        asin = min(asins_of_link[url])
        walk.append(Candidate(position, group, min(products_of_asin[asin]), asin, url))
    return tuple(walk)


def _walk_of(config: Config) -> tuple[Path, Path, tuple[Candidate, ...]]:
    """``(raw dir of the customer photos, prepared dir, the walk)`` of the config's prepared data and matches.

    ``PreparedDataError`` unless prepare has finished; ``CustomerError`` for the matches.
    """
    prepared = prepared_path(config.paths.data_dir)
    read_prepare_meta(prepared)  # written last by prepare: without it there is no prepared data
    customer_raw = raw_path(config.paths.data_dir) / CUSTOMER_RAW_DIR
    listings = [(product.product_id, product.group_id) for product in read_products(prepared)]
    reserved = {row.group_id for role in (ROLE_WARMUP, ROLE_SMOKE) for row in read_queries(prepared, "mvr", role)}
    matches = read_matches(customer_raw / CUSTOMER_MATCHES_DIR)
    walk = plan_walk(config.seed, listings, reserved, matches)
    logger.info("customer photos: %d candidate groups from %d reviews with a match", len(walk), len(matches))
    return customer_raw, prepared, walk


def read_candidates(path: Path) -> list[dict[str, str]]:
    """The rows of ``candidates.csv`` (empty when the file does not exist); ``CustomerError`` for a wrong header."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CUSTOMER_CANDIDATES_HEADER:
            raise CustomerError(f"{path} has columns {reader.fieldnames}, expected {list(CUSTOMER_CANDIDATES_HEADER)}")
        return list(reader)


def _check_prefix(rows: Sequence[Mapping[str, str]], walk: Sequence[Candidate]) -> None:
    """``CustomerError`` unless ``rows`` of ``candidates.csv`` are the first rows of ``walk`` (same position, group,
    product, asin and link): the matches or the prepared data changed since they were written."""
    if len(rows) > len(walk):
        raise CustomerError(f"candidates.csv has {len(rows)} rows but the walk of the current inputs has {len(walk)}")
    for row, candidate in zip(rows, walk, strict=False):
        if tuple(row[column] for column in CUSTOMER_CANDIDATES_HEADER[:5]) != candidate.key():
            raise CustomerError(
                f"candidates.csv row {row['position']} is not the walk of the current matches and prepared data: "
                "the inputs changed since it was written"
            )


# --- fetch -----------------------------------------------------------------------------------


class _Fetcher:
    """Downloads photos for the worker threads; counts the failures that are neither ``ok`` nor ``absent`` and stops
    asking the server once there are :data:`MAX_FETCH_FAILURES` of them."""

    def __init__(self, customer_raw: Path, total: int) -> None:
        self._customer_raw = customer_raw
        self._total = total
        self._lock = threading.Lock()
        self._done = 0
        self.failures = 0
        self.stopped = threading.Event()

    def fetch(self, client: HttpClient, candidate: Candidate) -> str | None:
        """``ok`` or ``absent`` for the photo, ``None`` when the fetch had already stopped; the
        :class:`ProviderError` of any other failure propagates."""
        if self.stopped.is_set():
            return None
        destination = self._customer_raw / candidate.file
        status = STATUS_OK
        if not destination.is_file():  # written atomically below, so a file there is a whole photo
            try:
                data = client.get_bytes(candidate.url, timeout_s=FETCH_TIMEOUT_S, provider="customer-photo")
            except ProviderError as exc:
                if exc.status not in ABSENT_STATUSES:
                    with self._lock:
                        self.failures += 1
                        if self.failures >= MAX_FETCH_FAILURES:
                            self.stopped.set()
                    raise
                status = STATUS_ABSENT
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                write_bytes_atomic(destination.parent, destination.name, data)
        with self._lock:
            self._done += 1
            if self._done % 200 == 0:
                logger.info("customer photos: %d of %d done", self._done, self._total)
        return status


def fetch_candidates(
    config: Config, count: int, *, client_factory: Callable[[int], HttpClient] | None = None
) -> Mapping[str, int]:
    """Run ``bench data customer --fetch count``; returns the counts of ``ok`` and ``absent`` rows now in ``candidates.csv``.

    Writes the first ``count`` rows of the walk (all of it when it is shorter) with their photos below
    ``data/raw/customer_photos/``, continuing after the rows an earlier call wrote, which stay as they are;
    ``count`` at or below their number changes nothing but fetches again an ``ok`` photo whose file is missing.
    A photo is ``absent`` after an HTTP 403, 404 or 410. Another failure (after the retries of the HTTP client)
    leaves the rows before the first one it hit, keeps the photos that arrived, and raises :class:`CustomerError`;
    so does a walk that no longer starts with ``candidates.csv``.
    """
    customer_raw, _prepared, walk = _walk_of(config)
    rows = read_candidates(customer_raw / CUSTOMER_CANDIDATES_NAME)
    _check_prefix(rows, walk)
    wanted = walk[: max(min(count, len(walk)), len(rows))]
    redo = [walk[int(row["position"])] for row in rows if row["status"] == STATUS_OK and not (customer_raw / row["file"]).is_file()]
    new = list(wanted[len(rows) :])
    outcomes: dict[int, str | ProviderError | None] = {}
    if redo or new:
        fetcher = _Fetcher(customer_raw, len(redo) + len(new))
        clients = Clients(client_factory or _default_factory(config), CUSTOMER_FETCH_WORKERS)
        try:
            items = [*redo, *new]
            results = map_on_workers(clients, items, fetcher.fetch)
        finally:
            clients.close()
        outcomes = {candidate.position: result for candidate, result in zip(items, results, strict=True)}
        rewritten = False
        failed = [position for position, result in outcomes.items() if not isinstance(result, str)]
        before = len(rows)
        for row in rows:  # an ``ok`` photo fetched again may have become ``absent``
            again = outcomes.get(int(row["position"]))
            if isinstance(again, str) and again != row["status"]:
                row["status"] = again
                rewritten = True
        for candidate in new:  # the rows are the unbroken start of the walk: they end at the first failure
            result = outcomes[candidate.position]
            if not isinstance(result, str):
                break
            rows.append({**dict(zip(CUSTOMER_CANDIDATES_HEADER, candidate.key(), strict=False)), "file": candidate.file, "status": result})
        if len(rows) > before or rewritten:
            write_customer_candidates_csv(rows, customer_raw)
        if failed:
            refused = "the image server keeps refusing requests, stopped early: " if fetcher.stopped.is_set() else ""
            raise CustomerError(
                f"{refused}{len(failed)} of {len(items)} photos could not be fetched; candidates.csv holds the "
                f"unbroken start of the walk ({len(rows)} rows), run it again to continue"
            )
    counts = {STATUS_OK: sum(row["status"] == STATUS_OK for row in rows), STATUS_ABSENT: sum(row["status"] == STATUS_ABSENT for row in rows)}
    logger.info("customer photos: %d candidates in candidates.csv, %d ok, %d absent", len(rows), counts[STATUS_OK], counts[STATUS_ABSENT])
    return counts


def _default_factory(config: Config) -> Callable[[int], HttpClient]:
    """Client ``number`` has its own persistent connection and seeded backoff jitter."""

    def make(number: int) -> HttpClient:
        return HttpClient(config.http, rng=derive_rng(config.seed, "http_backoff", "customer", str(number)))

    return make


# --- labels ----------------------------------------------------------------------------------


def read_labels(path: Path, candidates: Sequence[Mapping[str, str]]) -> list[Label]:
    """``labels.csv`` checked line by line; ``CustomerError`` names the first bad line.

    The columns are exactly :data:`LABELS_HEADER`; positions run 0, 1, 2 ... without a gap and each has a candidate
    whose group is the row's; the label is one of :data:`LABELS`, the rotation one of :data:`ROTATIONS`; a candidate
    that is ``absent`` is ``unreadable``; and at most :data:`CUSTOMER_MAX_QUERIES` rows are ``usable``.
    """
    if not path.is_file():
        raise CustomerError(f"{path} does not exist: the reader writes labels.csv after --fetch (DESIGN.md §3.8)")
    labels: list[Label] = []
    usable = 0
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if tuple(header or ()) != LABELS_HEADER:
            raise CustomerError(f"{path.name} line 1: columns must be {','.join(LABELS_HEADER)}, got {header}")
        for row in reader:
            line = reader.line_num
            if usable == CUSTOMER_MAX_QUERIES:
                raise CustomerError(f"{path.name} line {line}: a row after the end of the screening, at the usable photo number {CUSTOMER_MAX_QUERIES}")
            try:
                label = _label_of(row, line, len(labels), candidates)
            except ValueError as exc:
                raise CustomerError(f"{path.name} line {line}: {exc}") from exc
            usable += label.label == LABEL_USABLE
            labels.append(label)
    if not labels:
        raise CustomerError(f"{path.name} has no labels")
    return labels


def _label_of(row: Sequence[str], line: int, expected: int, candidates: Sequence[Mapping[str, str]]) -> Label:
    """The :class:`Label` of one row; ``ValueError`` says what is wrong with it."""
    if len(row) != len(LABELS_HEADER):
        raise ValueError(f"{len(row)} cells, expected {len(LABELS_HEADER)} columns")
    raw_position, group_id, label, raw_rotation = row
    try:
        position = int(raw_position)
    except ValueError:
        raise ValueError(f"position {raw_position!r} is not an integer") from None
    if position != expected:
        raise ValueError(f"position {position} where {expected} is expected (the labels run from 0 without a gap)")
    if position >= len(candidates):
        raise ValueError(f"position {position} has no candidate (candidates.csv has {len(candidates)} rows)")
    candidate = candidates[position]
    if group_id != candidate["group_id"]:
        raise ValueError(f"group_id {group_id!r} is not {candidate['group_id']!r}, the group of the candidate at position {position}")
    if label not in LABELS:
        raise ValueError(f"label {label!r} is not one of {', '.join(LABELS)}")
    try:
        rotation = int(raw_rotation)
    except ValueError:
        rotation = -1
    if rotation not in ROTATIONS:
        raise ValueError(f"rotation {raw_rotation!r} is not one of {', '.join(map(str, ROTATIONS))}")
    if candidate["status"] == STATUS_ABSENT and label != "unreadable":
        raise ValueError(f"the photo at position {position} is absent, its label must be 'unreadable', not {label!r}")
    return Label(position, group_id, label, rotation, line)


# --- the second reader -----------------------------------------------------------------------


def second_reader_sample(seed: int, positions: Iterable[int], size: int = SECOND_READER_SIZE) -> list[int]:
    """The positions the second reader labels (DESIGN.md §3.8): ``size`` of the screened ``positions`` (all of them when
    there are fewer), drawn with ``derive_rng(seed, "customer_second_reader")`` from the positions in ascending order and
    returned in ascending order. Independent of the order of ``positions``."""
    ordered = sorted(positions)
    permutation = derive_rng(seed, "customer_second_reader").permutation(len(ordered))
    return sorted(ordered[int(index)] for index in permutation[:size])


# --- build -----------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_customer(config: Config) -> Mapping[str, Any]:
    """Run ``bench data customer --build`` and return the content of ``customer_meta.json``.

    Needs a finished prepare, ``candidates.csv`` (the start of the current walk) and ``labels.csv``
    (:func:`read_labels`). Each usable photo is decoded, set upright and normalised (DESIGN.md §3.6), turned clockwise
    by its rotation, dropped as ``phash_match`` when its perceptual hash is within ``dataset.spin.phash_max_distance``
    of a catalog image of its product (DESIGN.md §3.4), and else resized and encoded as every query image. Writes
    ``queries_customer.csv``, ``queries/customer/`` (files of an earlier build that this one does not write are
    deleted) and, last, ``customer_meta.json``; changes no other file below ``data/prepared/``.
    ``CustomerError`` for a missing file, a bad label line or a usable photo that cannot be decoded.
    """
    customer_raw, prepared, walk = _walk_of(config)
    candidates = read_candidates(customer_raw / CUSTOMER_CANDIDATES_NAME)
    if not candidates:
        raise CustomerError(f"{customer_raw / CUSTOMER_CANDIDATES_NAME} does not exist or is empty: run --fetch first")
    _check_prefix(candidates, walk)
    labels = read_labels(customer_raw / CUSTOMER_LABELS_NAME, candidates)
    catalog = read_catalog_images(prepared)
    small = [entry for entry in catalog if entry.resolution == "small"]
    file_of = {entry.image_id: prepared / entry.path for entry in small}
    images_of: dict[str, list[str]] = defaultdict(list)
    for entry in small:
        images_of[entry.product_id].append(entry.image_id)
    leakage = LeakageCheck(file_of.__getitem__, config.dataset.spin.phash_max_distance)
    dataset = config.dataset
    query_dir = prepared / "queries" / CUSTOMER_QUERY_SET
    rows: list[dict[str, Any]] = []
    phash_matches = rotated = 0
    for label in labels:
        if label.label != LABEL_USABLE:
            continue
        candidate = candidates[label.position]
        source = f"{CUSTOMER_RAW_DIR}/{candidate['file']}"
        try:
            with Image.open(customer_raw / candidate["file"]) as image:
                image.load()
                upright = normalise_to_rgb(image)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise CustomerError(f"{CUSTOMER_LABELS_NAME} line {label.line}: the usable photo {source} cannot be decoded ({exc})") from exc
        transposition = _CLOCKWISE[label.rotation]
        photo = upright if transposition is None else upright.transpose(transposition)
        if leakage.rejects_hash(perceptual_hash_of(photo), images_of[candidate["product_id"]]):
            phash_matches += 1
            continue
        data, (width, height) = encode_resized(photo, dataset.query_long_side, dataset.jpeg_quality)
        query_id = query_id_of(CUSTOMER_QUERY_SET, label.group_id)
        relative = f"queries/{CUSTOMER_QUERY_SET}/{query_id}.jpg"
        write_bytes_atomic(query_dir, f"{query_id}.jpg", data)
        rotated += transposition is not None
        rows.append(
            {
                "query_id": query_id, "group_id": label.group_id, "product_id": candidate["product_id"], "role": ROLE_MEASURED,
                "source_path": source, "view_id": None, "env_map": None, "frame_index": None, "yaw_deg": None,
                "query_path": relative, "width": width, "height": height, "bytes": len(data),
                "sha512": hashlib.sha512(data).hexdigest(),
            }
        )  # fmt: skip
    remove_unlisted(query_dir, {f"{row['query_id']}.jpg" for row in rows})
    checksums = {f"{CUSTOMER_MATCHES_DIR}/{path.name}": _sha256(path) for path in sorted((customer_raw / CUSTOMER_MATCHES_DIR).glob("*.jsonl"))}
    checksums |= {name: _sha256(path) for name, path in (
        (CUSTOMER_CANDIDATES_NAME, customer_raw / CUSTOMER_CANDIDATES_NAME),
        (CUSTOMER_LABELS_NAME, customer_raw / CUSTOMER_LABELS_NAME),
        ("catalog_images.csv", prepared / "catalog_images.csv"),
        ("products.jsonl", prepared / "products.jsonl"),  # these two decide the groups and the reserved set
        ("queries_mvr.csv", prepared / "queries_mvr.csv"),
    )}  # fmt: skip
    meta = {
        "seed": config.seed,
        "source_checksums": checksums,
        "candidate_groups": len(walk),
        "screened": len(labels),
        "labels": {name: sum(label.label == name for label in labels) for name in LABELS},
        "phash_match": phash_matches,
        "rotated": rotated,
        "queries": len(rows),
    }
    write_queries_csv(rows, CUSTOMER_QUERY_SET, prepared)
    write_customer_meta(meta, prepared)
    logger.info("customer queries: %d from %d screened photos, %d phash matches, %d rotated", len(rows), len(labels), phash_matches, rotated)
    return meta
