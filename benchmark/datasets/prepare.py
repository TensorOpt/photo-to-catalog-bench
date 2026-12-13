"""``bench data prepare``: the shared gallery, its documents and its catalog images (DESIGN.md §3.2, §3.6, §3.7).

Reads only ``data/raw/`` and writes only ``data/prepared/``. This module holds the steps for the
gallery, its relevance groups and product documents, the MVR queries, the optional turntable (spin) queries
and the catalog images. Every output is sorted as DESIGN.md §3.7 says, so a
re-run on the same inputs with the same seed gives byte-identical files.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import imagehash
import PIL
from PIL import Image

from benchmark.common.determinism import canonical_json
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import Product
from benchmark.config import CatalogImages as CatalogImagesConfig
from benchmark.config import Config
from benchmark.datasets.abo import (
    GroupAssignment,
    Listing,
    MvrData,
    RenderRef,
    SmallImages,
    SpinFrame,
    assign_groups,
    draw_reserved_groups,
    fetched_spin_slice,
    frames_in_yaw_window,
    image_is_valid,
    listing_mvr_groups,
    listing_renders,
    mvr_listing_order,
    pick_render,
    read_image_index,
    read_listings,
    read_mvr,
    read_spin_index,
    spin_frame_order,
    spin_ids_in_two_mvr_groups,
    spin_product_order,
    spin_walk,
    spin_yaw_deg,
)
from benchmark.datasets.documents import (
    cap_text,
    document_fields,
    load_template,
    render_document,
)
from benchmark.datasets.fetch import read_manifest
from benchmark.datasets.images import (
    can_hard_link,
    encode_jpeg,
    link_or_copy,
    normalise_to_rgb,
    resize_long_side,
)
from benchmark.evaluation.stats import mde_by_discordance
from benchmark.io_csv import (
    PREPARE_META_NAME,
    write_bytes_atomic,
    write_catalog_images_csv,
    write_exclusions_csv,
    write_groups_csv,
    write_prepare_meta,
    write_products_jsonl,
    write_queries_csv,
)

logger = get_logger(__name__)

EXCLUSION_ENTITIES = ("product", "image", "group", "render", "spin_frame")
#: Raw inputs this step reads that are checksummed in ``prepare_meta.json``, by name and path below ``data/raw/``.
SOURCE_FILES = {
    "abo-listings.tar": "archives/abo-listings.tar",
    "abo-images-small.tar": "archives/abo-images-small.tar",
    "abo-mvr.csv.xz": "benchmarks/abo-mvr.csv.xz",
    "images.csv.gz": "images/metadata/images.csv.gz",
    "fetch_manifest.csv": "fetch_manifest.csv",
}
#: Read, and checksummed, only while the spin set is on (``dataset.spin.max_queries`` > 0, DESIGN.md §10.4).
SPIN_SOURCE_FILES = {"spins.csv.gz": "spins/metadata/spins.csv.gz"}
#: Reasons of ``exclusions.csv`` (DESIGN.md §3.7): products are tested in this order, one reason per listing.
REASON_NO_ENGLISH_ITEM_NAME = "no_english_item_name"
REASON_TWO_MVR_GROUPS = "two_mvr_groups"
REASON_NO_VALID_IMAGE = "no_valid_image"
REASON_INVALID = "invalid"
REASON_ABSENT = "absent"
#: Reason of a ``group`` row of ``exclusions.csv``: no listing of the group gave a usable render (DESIGN.md §3.3).
REASON_NO_QUERY_LISTING = "no_query_listing"
#: Reason of a ``group`` row for a group dropped from the spin set (DESIGN.md §3.4, §3.7); distinct from the MVR
#: set's, so a group dropped from both sets is counted once per set.
REASON_NO_SPIN_QUERY = "no_spin_query"
#: Reason of a ``spin_frame`` row for a frame the leakage check rejected (DESIGN.md §3.4, §3.7).
REASON_PHASH_MATCH = "phash_match"
#: Roles of a query (DESIGN.md §3.3, §3.7) and the galleries a product can belong to besides ``full`` (§3.2).
ROLE_MEASURED, ROLE_WARMUP, ROLE_SMOKE = "measured", "warmup", "smoke"
SMALL_MVR = "small-mvr"
SMALL_SPIN = "small-spin"
MVR_QUERY_SET = "mvr"
SPIN_QUERY_SET = "spin"


def query_id_of(query_set: str, group_id: str) -> str:
    """The opaque ID of a query: ``<query_set>-<16 hex>`` (DESIGN.md §3.3, §3.4, §4.7)."""
    digest = hashlib.sha256(canonical_json([query_set, group_id]).encode()).hexdigest()
    return f"{query_set}-{digest[:16]}"
#: Spin frames are below ``data/raw/spins/original/`` (``SpinFrame.path`` is relative to it) and ``prepare_meta.json``
#: records how their yaw was found (DESIGN.md §3.4, §10.4).
SPIN_FRAME_ROOT = "spins/original"
YAW_METHOD = "metadata"
_SMALL_DIR = "catalog_small"
_ORIGINAL_DIR = "catalog_512"


class PrepareError(RuntimeError):
    """The raw data is incomplete or inconsistent for the requested preparation."""


@dataclass(frozen=True)
class Exclusion:
    """One row of ``exclusions.csv`` (DESIGN.md §3.7)."""

    entity: str  # product | image | group | render | spin_frame
    id: str
    reason: str


@dataclass(frozen=True)
class CatalogImage:
    """One row of ``catalog_images.csv``; ``path`` is relative to ``data/prepared/``."""

    image_id: str
    product_id: str
    resolution: str  # small | original
    path: str
    width: int
    height: int
    bytes: int
    sha512: str


@dataclass(frozen=True)
class Gallery:
    """The products that pass the inclusion rule, with what was dropped and the document statistics."""

    products: tuple[Product, ...]  # sorted by product_id
    exclusions: tuple[Exclusion, ...]
    capped_documents: int
    max_doc_text_bytes: int
    images: SmallImages  # validity of the ``small`` images, decoded once
    listings: Mapping[str, Listing]  # the gallery listings by ``product_id``
    mvr: MvrData
    assignment: GroupAssignment  # relevance groups of the gallery listings and the merge counts


@dataclass(frozen=True)
class CatalogImages:
    """The catalog image files written and their rows."""

    rows: tuple[CatalogImage, ...]  # sorted by (product_id, image_id, resolution)
    re_encoded_small_images: int
    original_fallbacks: int


@dataclass(frozen=True)
class _File:
    """A prepared image file: its place below ``data/prepared/``, size in pixels and bytes, SHA-512."""

    path: str
    width: int
    height: int
    bytes: int
    sha512: str


def build_gallery(raw_dir: Path, config: Config) -> Gallery:
    """Decide the gallery: English ``item_name``, images in at most one MVR group, at least one valid
    ``small`` image; then relevance group and document text per product (DESIGN.md §3.2).

    The tests run in that order and stop at the first that fails, so each dropped listing has one reason
    (``no_english_item_name``, ``two_mvr_groups`` or ``no_valid_image``). An invalid image is recorded
    on its own (reason ``invalid``) whether or not its product stays.
    """
    dataset = config.dataset
    mvr = read_mvr(raw_dir / SOURCE_FILES["abo-mvr.csv.xz"])
    listings = read_listings(raw_dir / "listings" / "metadata", dataset.english_tag_preference)
    images = SmallImages(raw_dir, read_image_index(raw_dir / SOURCE_FILES["images.csv.gz"]), dataset.min_image_side)
    template = load_template(dataset.doc_template)
    exclusions: set[Exclusion] = set()
    kept = []
    for listing in listings:
        fields = document_fields(listing, dataset.english_tag_preference)
        if fields is None:
            exclusions.add(Exclusion("product", listing.product_id, REASON_NO_ENGLISH_ITEM_NAME))
            continue
        if len(listing_mvr_groups(listing, mvr.image_group)) > 1:
            exclusions.add(Exclusion("product", listing.product_id, REASON_TWO_MVR_GROUPS))
            continue
        valid = images.valid_ids(listing)
        exclusions.update(Exclusion("image", image, REASON_INVALID) for image in listing.image_ids if image not in valid)
        if not valid:
            exclusions.add(Exclusion("product", listing.product_id, REASON_NO_VALID_IMAGE))
            continue
        kept.append((listing, fields, valid))
    assignment = assign_groups([listing for listing, _, _ in kept], mvr.image_group)
    group_of = assignment.group_of
    products = []
    for listing, fields, valid in kept:  # ``listings`` is sorted by product_id
        document = cap_text(render_document(template, fields), dataset.doc_char_cap, dataset.doc_byte_cap)
        products.append(
            Product(
                product_id=listing.product_id,
                group_id=group_of[listing.product_id],
                small_galleries=(),  # set when the query groups are known
                item_name=fields.item_name,
                product_type=fields.first_product_type,
                doc_text=document.text,
                doc_capped=document.capped,
                lang_tags=fields.lang_tags,
                image_ids=valid,
            )
        )
    logger.info("gallery: %d of %d listings, %d exclusions", len(products), len(listings), len(exclusions))
    return Gallery(
        products=tuple(products),
        exclusions=tuple(sorted(exclusions, key=lambda e: (e.entity, e.id, e.reason))),
        capped_documents=sum(product.doc_capped for product in products),
        max_doc_text_bytes=max((len(product.doc_text.encode("utf-8")) for product in products), default=0),
        images=images,
        listings={listing.product_id: listing for listing, _, _ in kept},
        mvr=mvr,
        assignment=assignment,
    )


@dataclass(frozen=True)
class Query:
    """One row of ``queries_mvr.csv`` (DESIGN.md §3.7); paths are below ``data/raw/`` and ``data/prepared/``."""

    query_id: str
    group_id: str
    product_id: str
    role: str  # measured | warmup | smoke
    source_path: str  # the render, below data/raw/
    view_id: int
    env_map: int
    query_path: str
    width: int
    height: int
    bytes: int
    sha512: str


@dataclass(frozen=True)
class MvrQueries:
    """The primary query set and what it dropped (DESIGN.md §3.3)."""

    queries: tuple[Query, ...]  # sorted by group_id; the CSV is sorted by query_id
    exclusions: tuple[Exclusion, ...]  # entity ``render`` and ``group``
    with_renders_by_split: Mapping[str, int]  # train | val | test: groups with render rows in ``abo-mvr.csv``
    usable: int  # groups with a query before the reserved groups are taken out
    reserved: int
    measured: int


def _fetched_status(
    manifest: Mapping[str, Mapping[str, str]], raw_dir: Path, key: str, dest: str, min_side: int, label: str
) -> str | None:
    """``None`` when the fetched object passes, else the reason of its ``exclusions.csv`` row (DESIGN.md §3.3, §3.4).

    ``key`` is the manifest key and ``dest`` the file below ``data/raw/``. ``PrepareError`` when
    ``fetch_manifest.csv`` has no row for ``key`` or lists it ``ok`` while the file is missing: fetch has to run
    again. ``label`` names the object in the message.
    """
    row = manifest.get(key)
    if row is None:
        raise PrepareError(f"{label} is not in fetch_manifest.csv: run bench data fetch again")
    status = row["status"]
    if status == "absent":
        return REASON_ABSENT
    if status != "ok":
        raise PrepareError(f"fetch_manifest.csv: unknown status {status!r} for {key}")
    source = raw_dir / dest
    if not source.is_file():
        raise PrepareError(f"fetch_manifest.csv lists {dest} as ok but {source} is missing: run bench data fetch again")
    return None if image_is_valid(source, min_side) else REASON_INVALID


def _render_status(manifest: Mapping[str, Mapping[str, str]], raw_dir: Path, ref: RenderRef, min_side: int) -> str | None:
    """:func:`_fetched_status` of a render (DESIGN.md §3.3)."""
    label = f"the render {ref.member_name} (group {ref.group_id})"
    return _fetched_status(manifest, raw_dir, ref.member_name, ref.dest, min_side, label)


def _pick_queries(gallery: Gallery, raw_dir: Path, config: Config) -> tuple[dict[str, tuple[str, RenderRef]], set[Exclusion]]:
    """For each MVR group with renders, the first listing in the seeded order whose render is usable.

    The candidates of a group are the gallery listings in it (by their own images) whose ``3dmodel_id``
    names a model with render rows under that group, in :func:`mvr_listing_order`; each candidate's render is
    :func:`pick_render`, the pick fetch made (DESIGN.md §3.3). A failing render is recorded and the next
    candidate is tried; a group without a usable candidate is dropped and recorded.
    """
    mvr = gallery.mvr
    manifest = read_manifest(raw_dir / SOURCE_FILES["fetch_manifest.csv"])
    candidates: dict[str, list[str]] = {}
    for product_id, listing in gallery.listings.items():
        if refs := listing_renders(listing, mvr):
            candidates.setdefault(refs[0].group_id, []).append(product_id)
    picked: dict[str, tuple[str, RenderRef]] = {}
    exclusions: set[Exclusion] = set()
    for group in sorted({group for group, _model in mvr.renders}):
        for product_id in mvr_listing_order(config.seed, group, candidates.get(group, ())):
            listing = gallery.listings[product_id]
            ref = pick_render(config.seed, product_id, listing_renders(listing, mvr))
            reason = _render_status(manifest, raw_dir, ref, config.dataset.min_image_side)
            if reason is None:
                picked[group] = (product_id, ref)
                break
            exclusions.add(Exclusion("render", product_id, reason))
        else:
            exclusions.add(Exclusion("group", group, REASON_NO_QUERY_LISTING))
    return picked, exclusions


def build_mvr_queries(gallery: Gallery, raw_dir: Path, prepared_dir: Path, config: Config) -> MvrQueries:
    """Pick one query per MVR group, reserve the warm-up and smoke groups, and materialise the images.

    ``PrepareError`` (before anything is written) when fewer than ``reserved_groups.warmup + smoke`` usable
    validation-split groups or fewer than ``min_usable_groups`` measured groups (usable minus reserved) exist
    (DESIGN.md §3.3); a group is usable when it has a query. The reserved groups come out of the usable validation groups.
    """
    dataset = config.dataset
    picked, exclusions = _pick_queries(gallery, raw_dir, config)
    validation = sorted(set(picked) & gallery.mvr.validation_groups)
    wanted = dataset.reserved_groups.warmup + dataset.reserved_groups.smoke
    if len(validation) < wanted:
        raise PrepareError(
            f"{len(validation)} usable validation groups, fewer than the {wanted} to reserve "
            f"({dataset.reserved_groups.warmup} warm-up + {dataset.reserved_groups.smoke} smoke): see DESIGN.md §3.3"
        )
    measured = len(picked) - wanted
    if measured < dataset.min_usable_groups:
        raise PrepareError(
            f"{measured} measured groups ({len(picked)} usable minus {wanted} reserved), fewer than "
            f"dataset.min_usable_groups = {dataset.min_usable_groups}: see DESIGN.md §3.3"
        )
    warmup, smoke = draw_reserved_groups(config.seed, validation, dataset.reserved_groups.warmup, dataset.reserved_groups.smoke)
    role_of = {**dict.fromkeys(picked, ROLE_MEASURED), **dict.fromkeys(warmup, ROLE_WARMUP), **dict.fromkeys(smoke, ROLE_SMOKE)}
    queries: list[Query] = []
    directory = f"queries/{MVR_QUERY_SET}"
    for group, (product_id, ref) in sorted(picked.items()):
        query_id = query_id_of(MVR_QUERY_SET, group)
        relative = f"{directory}/{query_id}.jpg"
        data, (width, height) = _resized_jpeg(raw_dir / ref.dest, dataset.query_long_side, dataset.jpeg_quality)
        _write_image(prepared_dir / relative, data)
        queries.append(
            Query(query_id, group, product_id, role_of[group], ref.dest, ref.view_id, ref.env_map, relative,
                  width, height, len(data), hashlib.sha512(data).hexdigest())
        )  # fmt: skip
    _remove_unlisted(prepared_dir / "queries" / MVR_QUERY_SET, {f"{query.query_id}.jpg" for query in queries})
    mvr = gallery.mvr
    with_renders = {group for group, _model in mvr.renders}
    by_split = {
        "val": len(with_renders & mvr.validation_groups),
        "test": len(with_renders & mvr.test_groups),
    }
    by_split["train"] = len(with_renders) - by_split["val"] - by_split["test"]
    logger.info(
        "mvr queries: %d usable of %d groups with renders, %d reserved, %d measured",
        len(picked), len(with_renders), len(warmup) + len(smoke), len(picked) - len(warmup) - len(smoke),
    )  # fmt: skip
    return MvrQueries(
        queries=tuple(queries),
        exclusions=tuple(sorted(exclusions, key=lambda e: (e.entity, e.id, e.reason))),
        with_renders_by_split=dict(sorted(by_split.items())),
        usable=len(picked),
        reserved=len(warmup) + len(smoke),
        measured=len(picked) - len(warmup) - len(smoke),
    )


@dataclass(frozen=True)
class SpinQuery:
    """One row of ``queries_spin.csv`` (DESIGN.md §3.7); every spin query is ``measured``."""

    query_id: str  # ``spin-<16 hex>``, see ``query_id_of``
    group_id: str
    product_id: str
    role: str
    source_path: str  # the frame, below data/raw/
    frame_index: int
    yaw_deg: int
    query_path: str
    width: int
    height: int
    bytes: int
    sha512: str


@dataclass(frozen=True)
class SpinQueries:
    """The secondary query set and what it dropped (DESIGN.md §3.4)."""

    queries: tuple[SpinQuery, ...]  # sorted by group_id; the CSV is sorted by query_id
    exclusions: tuple[Exclusion, ...]  # entity ``spin_frame`` and ``group``
    fetched_slice_exhausted: bool  # the fetched slice ended before ``max_queries`` groups gave a query


def _perceptual_hash(path: Path) -> Any:
    """``imagehash.phash(img, hash_size=8, highfreq_factor=4)`` of an image file after the colour and orientation
    normalisation of DESIGN.md §3.6 (EXIF transpose, alpha onto white, RGB), the one recipe of the leakage check."""
    with Image.open(path) as image:
        image.load()
        return imagehash.phash(normalise_to_rgb(image), hash_size=8, highfreq_factor=4)


class _LeakageCheck:
    """The pHash leakage check of DESIGN.md §3.4: a frame leaks when its hash is within ``phash_max_distance``
    (Hamming) of any catalog image of its product. Catalog hashes are computed once, from the ``small`` files."""

    def __init__(self, gallery: Gallery, max_distance: int) -> None:
        self._gallery = gallery
        self._max_distance = max_distance
        self._memo: dict[str, Any] = {}

    def _catalog_hash(self, image_id: str) -> Any:
        if image_id not in self._memo:
            self._memo[image_id] = _perceptual_hash(self._gallery.images.file_of(image_id))
        return self._memo[image_id]

    def rejects(self, frame: Path, image_ids: Sequence[str]) -> bool:
        frame_hash = _perceptual_hash(frame)
        return any(frame_hash - self._catalog_hash(image_id) <= self._max_distance for image_id in image_ids)


def build_spin_queries(gallery: Gallery, raw_dir: Path, prepared_dir: Path, config: Config) -> SpinQueries:
    """Walk the fetched slice of the seeded spin-group order and pick one query per group (DESIGN.md §3.4).

    The walk is :func:`spin_walk` (validation-split groups skipped) cut to the slice fetch downloaded frames for
    (:func:`fetched_spin_slice`); prepare reads no frame of a group outside it, and none once ``max_queries``
    groups have a query. In a group, the spin products whose ``spin_id`` is not shared by listings of two MVR groups
    are tried in :func:`spin_product_order`, each product's frames inside the yaw window in
    :func:`spin_frame_order`; a frame is taken when it is valid and passes the leakage check. A rejected frame is
    recorded as ``<product_id>:<frame_index>``; a group with no usable frame is dropped and recorded.

    ``PrepareError`` when a frame it needs has no manifest row or its file is missing, or when a spin product's
    ``spin_id`` is not in the spin metadata (fetch has to run again).
    """
    spin = config.dataset.spin
    mvr = gallery.mvr
    group_of = gallery.assignment.group_of
    spin_listings = [listing for listing in gallery.listings.values() if listing.spin_id]
    products_of: dict[str, list[str]] = {}
    for listing in spin_listings:
        products_of.setdefault(group_of[listing.product_id], []).append(listing.product_id)
    blocked = spin_ids_in_two_mvr_groups(spin_listings, mvr.image_group)
    walk = spin_walk(config.seed, products_of, mvr.validation_groups)
    fetched = fetched_spin_slice(walk, spin)
    spin_index = read_spin_index(raw_dir / SPIN_SOURCE_FILES["spins.csv.gz"])
    manifest = read_manifest(raw_dir / SOURCE_FILES["fetch_manifest.csv"])
    leakage = _LeakageCheck(gallery, spin.phash_max_distance)
    exclusions: set[Exclusion] = set()
    picked: dict[str, tuple[str, SpinFrame]] = {}
    walked = 0
    for group in fetched:
        if len(picked) == spin.max_queries:
            break
        walked += 1
        eligible = [product for product in products_of[group] if gallery.listings[product].spin_id not in blocked]
        found = None
        for product_id in spin_product_order(config.seed, group, eligible):
            listing = gallery.listings[product_id]
            spin_id = str(listing.spin_id)
            if spin_id not in spin_index:
                raise PrepareError(f"{product_id} has spin_id {spin_id}, which spins.csv.gz does not list")
            for frame in spin_frame_order(config.seed, product_id, frames_in_yaw_window(spin_index[spin_id], spin)):
                dest = f"{SPIN_FRAME_ROOT}/{frame.path}"
                label = f"the spin frame {dest} ({product_id}, frame {frame.frame_index})"
                reason = _fetched_status(manifest, raw_dir, dest, dest, config.dataset.min_image_side, label)
                if reason is None and leakage.rejects(raw_dir / dest, gallery.images.valid_ids(listing)):
                    reason = REASON_PHASH_MATCH
                if reason is None:
                    found = (product_id, frame)
                    break
                exclusions.add(Exclusion("spin_frame", f"{product_id}:{frame.frame_index}", reason))
            if found is not None:
                break
        if found is None:
            exclusions.add(Exclusion("group", group, REASON_NO_SPIN_QUERY))
        else:
            picked[group] = found
    exhausted = len(picked) < spin.max_queries
    if exhausted and len(fetched) == len(walk):
        logger.warning(
            "spin set: the candidate spin groups ran out after %d groups with %d of %d queries (DESIGN.md §3.4)",
            len(fetched), len(picked), spin.max_queries,
        )  # fmt: skip
    elif exhausted:
        logger.warning(
            "spin set: the fetched slice of %d groups ended with %d of %d queries; raise dataset.spin.fetch_oversample "
            "and run bench data fetch again for more (DESIGN.md §3.4)",
            len(fetched), len(picked), spin.max_queries,
        )  # fmt: skip
    queries: list[SpinQuery] = []
    for group, (product_id, frame) in sorted(picked.items()):
        query_id = query_id_of(SPIN_QUERY_SET, group)
        relative = f"queries/{SPIN_QUERY_SET}/{query_id}.jpg"
        source = f"{SPIN_FRAME_ROOT}/{frame.path}"
        data, (width, height) = _resized_jpeg(raw_dir / source, config.dataset.query_long_side, config.dataset.jpeg_quality)
        _write_image(prepared_dir / relative, data)
        queries.append(
            SpinQuery(query_id, group, product_id, ROLE_MEASURED, source, frame.frame_index, spin_yaw_deg(frame), relative,
                      width, height, len(data), hashlib.sha512(data).hexdigest())
        )  # fmt: skip
    _remove_unlisted(prepared_dir / "queries" / SPIN_QUERY_SET, {f"{query.query_id}.jpg" for query in queries})
    logger.info("spin queries: %d from %d groups walked (slice of %d), %d rejected frames", len(queries), walked, len(fetched),
                sum(e.entity == "spin_frame" for e in exclusions))  # fmt: skip
    return SpinQueries(
        queries=tuple(queries),
        exclusions=tuple(sorted(exclusions, key=lambda e: (e.entity, e.id, e.reason))),
        fetched_slice_exhausted=exhausted,
    )


def _describe(prepared_dir: Path, relative: str, size: tuple[int, int]) -> _File:
    data = (prepared_dir / relative).read_bytes()
    return _File(relative, size[0], size[1], len(data), hashlib.sha512(data).hexdigest())


def _write_image(path: Path, data: bytes) -> None:
    write_bytes_atomic(path.parent, path.name, data)


def _prepare_small(gallery: Gallery, image_id: str, prepared_dir: Path, quality: int) -> tuple[_File, bool]:
    """Hard-link a ``small`` image or re-encode it; the second value is true when it was re-encoded."""
    source = gallery.images.file_of(image_id)
    relative = f"{_SMALL_DIR}/{image_id}.jpg"
    with Image.open(source) as image:
        image.load()
        if can_hard_link(image):
            link_or_copy(source, prepared_dir / relative)
            return _describe(prepared_dir, relative, image.size), False
        normalised = normalise_to_rgb(image)
    _write_image(prepared_dir / relative, encode_jpeg(normalised, quality))
    return _describe(prepared_dir, relative, normalised.size), True


def _resized_jpeg(source: Path, long_side: int, quality: int) -> tuple[bytes, tuple[int, int]]:
    """Decode ``source``, normalise it (DESIGN.md §3.6), resize to ``long_side`` (no upscaling) and encode
    it as baseline JPEG without metadata: the one recipe of ``catalog_512`` images and query images."""
    with Image.open(source) as image:
        image.load()
        resized = resize_long_side(normalise_to_rgb(image), long_side)
    return encode_jpeg(resized, quality), resized.size


def _prepare_original(source: Path, image_id: str, prepared_dir: Path, config: Config) -> _File:
    """Resize an original once to ``original_long_side`` (no upscaling) into ``catalog_512/``."""
    relative = f"{_ORIGINAL_DIR}/{image_id}.jpg"
    data, size = _resized_jpeg(source, config.dataset.original_long_side, config.dataset.jpeg_quality)
    _write_image(prepared_dir / relative, data)
    return _describe(prepared_dir, relative, size)


def _wants_original(product: Product, catalog_images: CatalogImagesConfig) -> bool:
    """Whether the product is in a gallery configured with ``original`` (DESIGN.md §3.6)."""
    return catalog_images.full == "original" or (catalog_images.small == "original" and bool(product.small_galleries))


def _remove_unlisted(directory: Path, keep: set[str]) -> None:
    """Delete what an earlier run left in ``directory`` that this run did not write (and the directory if empty)."""
    if not directory.is_dir():
        return
    for path in directory.iterdir():
        if path.name not in keep:
            path.unlink()
    if not keep:
        directory.rmdir()


def prepare_catalog_images(gallery: Gallery, raw_dir: Path, prepared_dir: Path, config: Config) -> CatalogImages:
    """Write ``catalog_small/`` (hard-linked or re-encoded) and, for products of galleries configured
    with ``original``, ``catalog_512/`` with the small-file fallback (DESIGN.md §3.2, §3.6).

    A product's ``original`` image falls back to its ``small`` file when the original is ``absent`` in
    ``fetch_manifest.csv`` or invalid (unreadable, or a shorter side under ``min_image_side``); the row
    then carries the small file's path and numbers. ``PrepareError`` when the manifest has no row for an
    original that is needed: fetch has to run again for the gallery's resolution.
    """
    quality = config.dataset.jpeg_quality
    catalog_images = config.defaults.catalog_images
    small: dict[str, _File] = {}
    re_encoded = 0
    for image_id in sorted({image for product in gallery.products for image in product.image_ids}):
        if Path(image_id).name != image_id:
            raise PrepareError(f"image id {image_id!r} is not a file name")
        small[image_id], was_re_encoded = _prepare_small(gallery, image_id, prepared_dir, quality)
        re_encoded += was_re_encoded
    wanted = sorted(
        {image for product in gallery.products if _wants_original(product, catalog_images) for image in product.image_ids}
    )
    original: dict[str, _File] = {}
    if wanted:
        manifest = read_manifest(raw_dir / SOURCE_FILES["fetch_manifest.csv"])
        for image_id in wanted:
            key = f"images/original/{gallery.images.path_of(image_id)}"
            if key not in manifest:
                raise PrepareError(
                    f"the original of image {image_id} ({key}) is not in fetch_manifest.csv: "
                    "run bench data fetch again for the configured resolution"
                )
            status = manifest[key]["status"]
            if status not in ("ok", "absent"):
                raise PrepareError(f"fetch_manifest.csv: unknown status {status!r} for {key}")
            source = raw_dir / key
            if status == "ok" and not source.is_file():
                raise PrepareError(f"fetch_manifest.csv lists {key} as ok but {source} is missing: run bench data fetch again")
            if status == "ok" and image_is_valid(source, config.dataset.min_image_side):
                original[image_id] = _prepare_original(source, image_id, prepared_dir, config)
            else:
                logger.info("original of image %s is %s: using its small file", image_id, "invalid" if status == "ok" else "absent")
    rows: list[CatalogImage] = []
    for product in gallery.products:
        wants = _wants_original(product, catalog_images)
        for image_id in product.image_ids:
            rows.append(CatalogImage(image_id, product.product_id, "small", **vars(small[image_id])))
            if wants:
                rows.append(CatalogImage(image_id, product.product_id, "original", **vars(original.get(image_id, small[image_id]))))
    _remove_unlisted(prepared_dir / _SMALL_DIR, {f"{image_id}.jpg" for image_id in small})
    _remove_unlisted(prepared_dir / _ORIGINAL_DIR, {f"{image_id}.jpg" for image_id in original})
    rows.sort(key=lambda row: (row.product_id, row.image_id, row.resolution))
    return CatalogImages(tuple(rows), re_encoded, len(set(wanted) - set(original)))


def source_checksums(raw_dir: Path, *, spin: bool) -> dict[str, str]:
    """SHA-256 of the raw files this step reads (``prepare_meta.json -> source_checksums``); the spin metadata
    only when the spin set is on (``spin``).

    ``PrepareError`` naming the file when one is missing: ``bench data fetch`` has not finished.
    """
    checksums: dict[str, str] = {}
    for name, relative in {**SOURCE_FILES, **(SPIN_SOURCE_FILES if spin else {})}.items():
        path = raw_dir / relative
        if not path.is_file():
            raise PrepareError(f"{name} is missing ({path}): run bench data fetch first")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        checksums[name] = digest.hexdigest()
    return checksums


def _with_small_galleries(gallery: Gallery, queries: MvrQueries, spin: SpinQueries | None) -> Gallery:
    """The gallery with ``small_galleries`` set (DESIGN.md §3.2): ``small-mvr`` holds every product of a group in
    ``queries_mvr.csv``, warm-up and smoke groups included; ``small-spin`` every product of a group in
    ``queries_spin.csv`` plus those of the MVR warm-up groups. ``spin`` is ``None`` when the spin set is off,
    and then no product lists ``small-spin``."""
    mvr_groups = {query.group_id for query in queries.queries}
    spin_groups = (
        {query.group_id for query in spin.queries} | {query.group_id for query in queries.queries if query.role == ROLE_WARMUP}
        if spin is not None
        else set()
    )
    products = tuple(
        replace(
            product,
            small_galleries=tuple(
                name for name, groups in ((SMALL_MVR, mvr_groups), (SMALL_SPIN, spin_groups)) if product.group_id in groups
            ),
        )
        for product in gallery.products
    )
    return replace(gallery, products=products)


def run_prepare(config: Config) -> Mapping[str, Any]:
    """Run ``bench data prepare`` and return the content of ``prepare_meta.json``.

    Reads only ``data/raw/`` and writes only ``data/prepared/``. It deletes ``prepare_meta.json`` first and
    writes it last, so a failed run leaves none (DESIGN.md §3.7). Steps: the gallery and its relevance groups,
    the MVR queries (``PrepareError`` below the group minimums, before anything else is written), the
    catalog images of the galleries configured with ``original`` (which products the ``small`` galleries
    hold is known by then) and the files. ``PrepareError`` also when a raw input is missing.
    """
    catalog_config = config.defaults.catalog_images
    raw_dir = config.paths.data_dir / "raw"
    prepared_dir = config.paths.data_dir / "prepared"
    # All or nothing (DESIGN.md §3.1, §3.7): without it every later command refuses to start, so a prepare
    # that fails part-way can never be read as valid. It is written again only as the very last step.
    (prepared_dir / PREPARE_META_NAME).unlink(missing_ok=True)
    spin_on = config.dataset.spin.max_queries > 0
    checksums = source_checksums(raw_dir, spin=spin_on)
    gallery = build_gallery(raw_dir, config)
    queries = build_mvr_queries(gallery, raw_dir, prepared_dir, config)
    spin = build_spin_queries(gallery, raw_dir, prepared_dir, config) if spin_on else None
    gallery = _with_small_galleries(gallery, queries, spin)
    catalog = prepare_catalog_images(gallery, raw_dir, prepared_dir, config)
    exclusions = sorted({*gallery.exclusions, *queries.exclusions, *(spin.exclusions if spin else ())}, key=lambda e: (e.entity, e.id, e.reason))
    excluded = {entity: sum(e.entity == entity for e in exclusions) for entity in EXCLUSION_ENTITIES}
    dataset = config.dataset
    assignment = gallery.assignment
    power_check = {
        "n_groups": queries.measured,
        "alpha": config.stats.power.alpha,
        "mde_by_discordance": [
            {"d": entry.d, "mde": entry.mde, "reachable": entry.reachable}
            for entry in mde_by_discordance(queries.measured, config.stats.power)
        ],
    }
    logger.info("power check: N = %d measured groups, %s", queries.measured, power_check["mde_by_discordance"])
    meta: dict[str, Any] = {
        "seed": config.seed,
        "pillow_version": PIL.__version__,
        "source_checksums": checksums,
        "settings": {
            "doc_char_cap": dataset.doc_char_cap,
            "doc_byte_cap": dataset.doc_byte_cap,
            "min_image_side": dataset.min_image_side,
            "query_long_side": dataset.query_long_side,
            "original_long_side": dataset.original_long_side,
            "catalog_images": {"full": catalog_config.full, "small": catalog_config.small},
        },
        "counts": {
            "gallery_products": len(gallery.products),
            "catalog_images": len(catalog.rows),
            "re_encoded_small_images": catalog.re_encoded_small_images,
            "original_fallbacks": catalog.original_fallbacks,
            "capped_documents": gallery.capped_documents,
            "excluded": excluded,
            "turntable_groups": assignment.turntable_groups,
            "listings_joined_mvr_by_spin": assignment.merged_into_mvr,
            "spin_ids_shared_by_two_mvr_groups": assignment.spin_ids_shared_by_two_mvr_groups,
        },
        "mvr_groups": {
            "with_renders_by_split": dict(queries.with_renders_by_split),
            "usable": queries.usable,
            "reserved": queries.reserved,
            "measured": queries.measured,
        },
        "max_doc_text_bytes": gallery.max_doc_text_bytes,
        "power_check": power_check,
    }
    meta["spin"] = None  # the set is off
    if spin is not None:
        meta["spin"] = {"queries": len(spin.queries), "fetched_slice_exhausted": spin.fetched_slice_exhausted, "yaw_method": YAW_METHOD}
    write_products_jsonl(
        (
            {
                "product_id": p.product_id, "group_id": p.group_id, "small_galleries": list(p.small_galleries),
                "item_name": p.item_name, "product_type": p.product_type, "doc_text": p.doc_text,
                "doc_capped": p.doc_capped, "lang_tags": dict(p.lang_tags), "image_ids": list(p.image_ids),
            }
            for p in gallery.products
        ),
        prepared_dir,
    )  # fmt: skip
    write_catalog_images_csv((vars(row) for row in catalog.rows), prepared_dir)
    write_groups_csv(({"group_id": p.group_id, "product_id": p.product_id} for p in gallery.products), prepared_dir)
    write_queries_csv((vars(query) | {"frame_index": None, "yaw_deg": None} for query in queries.queries), MVR_QUERY_SET, prepared_dir)
    if spin is not None:
        write_queries_csv((vars(query) | {"view_id": None, "env_map": None} for query in spin.queries), SPIN_QUERY_SET, prepared_dir)
    else:  # the set is off: nothing of an earlier run with it on stays behind
        (prepared_dir / f"queries_{SPIN_QUERY_SET}.csv").unlink(missing_ok=True)
        _remove_unlisted(prepared_dir / "queries" / SPIN_QUERY_SET, set())
    write_exclusions_csv((vars(e) for e in exclusions), prepared_dir)
    write_prepare_meta(meta, prepared_dir)
    return meta
