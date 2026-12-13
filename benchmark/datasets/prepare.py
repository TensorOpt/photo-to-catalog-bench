"""``bench data prepare``: the shared gallery, its documents and its catalog images (DESIGN.md §3.2, §3.6, §3.7).

Reads only ``data/raw/`` and writes only ``data/prepared/``. This module holds the steps for the
gallery, the product documents and the catalog images; the relevance-group, query and spin steps are
added to :func:`run_prepare` by their own tasks. Every output is sorted as DESIGN.md §3.7 says, so a
re-run on the same inputs with the same seed gives byte-identical files.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import PIL
from PIL import Image

from benchmark.common.logging_setup import get_logger
from benchmark.common.models import Product
from benchmark.config import CatalogImages as CatalogImagesConfig
from benchmark.config import Config
from benchmark.datasets.abo import (
    SmallImages,
    assign_groups,
    image_is_valid,
    listing_mvr_groups,
    read_image_index,
    read_listings,
    read_mvr,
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
from benchmark.io_csv import (
    write_bytes_atomic,
    write_catalog_images_csv,
    write_exclusions_csv,
    write_prepare_meta,
    write_products_jsonl,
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
#: Reasons of ``exclusions.csv`` (DESIGN.md §3.7): products are tested in this order, one reason per listing.
REASON_NO_ENGLISH_ITEM_NAME = "no_english_item_name"
REASON_TWO_MVR_GROUPS = "two_mvr_groups"
REASON_NO_VALID_IMAGE = "no_valid_image"
REASON_INVALID = "invalid"
REASON_ABSENT = "absent"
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
    group_of = assign_groups([listing for listing, _, _ in kept], mvr.image_group).group_of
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


def _prepare_original(source: Path, image_id: str, prepared_dir: Path, config: Config) -> _File:
    """Resize an original once to ``original_long_side`` (no upscaling) into ``catalog_512/``."""
    relative = f"{_ORIGINAL_DIR}/{image_id}.jpg"
    with Image.open(source) as image:
        image.load()
        resized = resize_long_side(normalise_to_rgb(image), config.dataset.original_long_side)
    _write_image(prepared_dir / relative, encode_jpeg(resized, config.dataset.jpeg_quality))
    return _describe(prepared_dir, relative, resized.size)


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


def source_checksums(raw_dir: Path) -> dict[str, str]:
    """SHA-256 of the raw files this step reads (``prepare_meta.json -> source_checksums``).

    ``PrepareError`` naming the file when one is missing: ``bench data fetch`` has not finished.
    """
    checksums: dict[str, str] = {}
    for name, relative in SOURCE_FILES.items():
        path = raw_dir / relative
        if not path.is_file():
            raise PrepareError(f"{name} is missing ({path}): run bench data fetch first")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        checksums[name] = digest.hexdigest()
    return checksums


def run_prepare(config: Config) -> Mapping[str, Any]:
    """Run ``bench data prepare`` and return the content of ``prepare_meta.json``.

    Reads only ``data/raw/`` and writes only ``data/prepared/``. ``PrepareError`` when a raw input is missing, or when the ``small`` galleries are
    configured at ``original`` while ``full`` is not: which products they hold is decided by the
    relevance-group step, which is not part of this run yet.
    """
    catalog_config = config.defaults.catalog_images
    if catalog_config.small == "original" and catalog_config.full != "original":
        raise PrepareError(
            "defaults.catalog_images.small is 'original' but full is not: the products of the small galleries "
            "are chosen by the query-group step, which this run does not include yet"
        )
    raw_dir = config.paths.data_dir / "raw"
    prepared_dir = config.paths.data_dir / "prepared"
    checksums = source_checksums(raw_dir)
    gallery = build_gallery(raw_dir, config)
    catalog = prepare_catalog_images(gallery, raw_dir, prepared_dir, config)
    excluded = {entity: sum(e.entity == entity for e in gallery.exclusions) for entity in EXCLUSION_ENTITIES}
    dataset = config.dataset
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
        },
        "max_doc_text_bytes": gallery.max_doc_text_bytes,
    }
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
    write_exclusions_csv((vars(e) for e in gallery.exclusions), prepared_dir)
    write_prepare_meta(meta, prepared_dir)
    return meta
