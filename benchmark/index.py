"""FAISS index build, build logs and the one checked loader (DESIGN.md §4.8, §5.5, §9.6, §10.4).

``bench index build`` embeds the products of a gallery (text index) or the catalog images of its products (image
index) through the local cache in ``read_write`` mode, and writes, as its last step, ``index.faiss``, ``index_map.csv``
and ``index_meta.json`` into ``indexes/<index_id>/``. :func:`load_index` is the only way a command loads an index: it
checks the row count, both file hashes and that model, dimension, preprocessing and gallery match the expected
:class:`IndexSettings`.

The settings that make an index what it is (:class:`IndexSettings`) are data: the model revision and the
``preprocess`` object are fields, not code paths, so an open-weight variant fills them in and changes nothing in the
loader. A variant's build is the same build over a different embedder: usage is GPU seconds instead of tokens.
Everything is built from the unique inputs of the gallery: products with identical ``doc_text`` and images with
identical bytes share one cache key and are embedded once (DESIGN.md §5.5).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from benchmark.common.cache import (
    CacheMode,
    CacheReport,
    CachingEmbedder,
    CachingImageEmbedder,
    DiskCache,
)
from benchmark.common.determinism import canonical_json, derive_rng, freeze, thaw
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import CallError, sha512_hex
from benchmark.common.usage import GPU_SECONDS_FIELD, SECONDS_PER_HOUR
from benchmark.config import (
    OPEN_WEIGHT_VARIANTS,
    PRICE_UNIT_BILLING,
    VARIANT_IDS,
    Config,
    ConfigError,
    Prices,
    open_weight_config,
    output_dimension_of,
    require_prices,
)
from benchmark.datasets.prepared import (
    GALLERIES,
    GALLERY_FULL,
    SMALL_MVR,
    SMALL_SPIN,
    PreparedDataError,
    check_doc_caps,
    read_catalog_images,
    read_prepare_meta,
    read_products,
)
from benchmark.io_csv import (
    BUILD_LOG_NAME,
    INDEX_FILE_NAME,
    INDEX_MAP_HEADER,
    INDEX_MAP_NAME,
    INDEX_META_NAME,
    PROBE_LOG_NAME,
    write_index_map_csv,
    write_index_meta,
)
from benchmark.providers.inference import (
    IMAGE_TOKEN_FIELD,
    INPUT_TYPES,
    TEXT_TOKEN_FIELD,
    CohereEmbedder,
    HttpClient,
    RateLimiter,
)
from benchmark.providers.local_image import (
    DEVICES,
    LoadedVariant,
    LocalEmbeddingError,
    ResolvedVariant,
    VariantLoader,
    load_variant,
    preprocess_settings,
)
from benchmark.search import normalise_rows

logger = get_logger(__name__)

INDEX_TEXT = "text"
INDEX_IMAGE = "image"
INDEX_KINDS = (INDEX_TEXT, INDEX_IMAGE)

#: Items of the cost probe (DESIGN.md §5.5) and the ``derive_rng`` purpose of its sample.
PROBE_SAMPLE_SIZE = 100
PROBE_SAMPLE_PURPOSE = "index_probe_sample"

#: Rows added to FAISS at a time, so duplicate rows never need a second copy of the whole matrix.
_ADD_BLOCK = 8192
_HASH_BLOCK = 1 << 20

#: The ``preprocess`` of the Cohere image index: the whole image is sent (DESIGN.md §3.6, §4.8).
PREPROCESS_NONE: Mapping[str, Any] = freeze({"mode": "none"})

#: The keys of the hashed settings object, named as in ``index_meta.json`` (DESIGN.md §4.8).
SETTINGS_KEYS = (
    "index",
    "gallery",
    "resolution",
    "model_id",
    "model_revision",
    "dimension",
    "input_type",
    "preprocess",
    "doc_char_cap",
    "doc_byte_cap",
    "doc_template_sha256",
    "gallery_data_sha256",
)
#: The one hashed key outside :data:`SETTINGS_KEYS`: the device of an open-weight index; absent for a Cohere index, so the
#: built Cohere directories keep their names (DESIGN.md §4.8).
DEVICE_KEY = "device"


class IndexBuildError(RuntimeError):
    """The build cannot finish: an embedding batch failed, or a result is unusable. No final file is written."""


class IndexIntegrityError(RuntimeError):
    """An existing index directory does not match the expected settings or fails its integrity check."""


# --- settings, hash and directory name (DESIGN.md §4.8, §9.3) ------------------------------------------------------


@dataclass(frozen=True)
class IndexSettings:
    """Every setting that makes an index what it is; the hash ingredients of DESIGN.md §4.8.

    A text index has ``resolution`` and ``preprocess`` null; an image index has ``doc_char_cap``, ``doc_byte_cap``
    and ``doc_template_sha256`` null, so a text index never changes with image settings and the reverse.
    """

    index: str
    gallery: str
    resolution: str | None
    model_id: str
    model_revision: str | None
    dimension: int
    input_type: str | None
    preprocess: Mapping[str, Any] | None
    doc_char_cap: int | None
    doc_byte_cap: int | None
    doc_template_sha256: str | None
    gallery_data_sha256: str
    device: str | None = None

    def __post_init__(self) -> None:
        if self.index not in INDEX_KINDS:
            raise ValueError(f"unknown index kind {self.index!r}, expected one of {INDEX_KINDS}")
        if self.gallery not in GALLERIES:
            raise ValueError(f"unknown gallery {self.gallery!r}, expected one of {GALLERIES}")
        object.__setattr__(self, "preprocess", None if self.preprocess is None else freeze(thaw(self.preprocess)))

    def as_meta_fields(self) -> dict[str, Any]:
        """The settings as plain JSON data, keyed as in ``index_meta.json``; ``device`` only for an open-weight index."""
        fields = {name: thaw(getattr(self, name)) for name in SETTINGS_KEYS}
        if self.device is not None:
            fields[DEVICE_KEY] = self.device
        return fields

    @property
    def cfg8(self) -> str:
        """First 8 hex characters of the SHA-256 of the canonical JSON of the settings (DESIGN.md §4.8)."""
        return hashlib.sha256(canonical_json(self.as_meta_fields()).encode("utf-8")).hexdigest()[:8]

    @property
    def index_id(self) -> str:
        """``<index>-<gallery>-<resolution>-<model>-<cfg8>``; text indexes omit the resolution (DESIGN.md §9.3)."""
        model = self.model_id.replace("/", "--")
        parts = [self.index, self.gallery, *([] if self.resolution is None else [self.resolution]), model, self.cfg8]
        return "-".join(parts)


def index_directory(index_root: Path, settings: IndexSettings) -> Path:
    """``indexes/<index_id>/`` for ``settings``."""
    return index_root / settings.index_id


# --- the gallery of an index (DESIGN.md §3.2, §4.8) ----------------------------------------------------------------


@dataclass(frozen=True)
class IndexRow:
    """One row of the index, in row order.

    ``content_id`` identifies the embedded content (SHA-256 of the ``doc_text``, SHA-512 of the image bytes): rows
    with the same ``content_id`` share one cache key. ``source`` is the ``doc_text`` itself (text index) or the
    image path relative to ``data/prepared/`` (image index).
    """

    entry_id: str
    product_id: str
    content_id: str
    source: str


@dataclass(frozen=True)
class GalleryRows:
    """The rows of one index in row order, and the ``gallery_data_sha256`` over them (DESIGN.md §4.8)."""

    rows: tuple[IndexRow, ...]
    data_sha256: str
    #: The catalog image resolution of an image index; ``None`` for a text index.
    resolution: str | None
    #: The inputs of some rows, as the API takes them: texts, or image bytes checked against their SHA-512.
    load_inputs: Callable[[Sequence[IndexRow]], list[Any]]


def _check_kind(index: str, gallery: str) -> None:
    if index not in INDEX_KINDS:
        raise ValueError(f"unknown index kind {index!r}, expected one of {INDEX_KINDS}")
    if gallery not in GALLERIES:
        raise ValueError(f"unknown gallery {gallery!r}, expected one of {GALLERIES}")


def _digest(rows: Sequence[Sequence[str]]) -> str:
    return hashlib.sha256(canonical_json(rows).encode("utf-8")).hexdigest()


def read_gallery_rows(prepared_dir: Path, *, index: str, gallery: str, resolution: str | None) -> GalleryRows:
    """The rows of the ``index`` of ``gallery`` from ``data/prepared/``, sorted as the contract says.

    Text index: one row per gallery product, sorted by ``product_id``. Image index: one row per catalog image of
    a gallery product at ``resolution``, sorted by ``image_id`` then ``product_id``. ``PreparedDataError`` when the
    gallery is empty or a gallery product has no catalog image at ``resolution``.
    """
    _check_kind(index, gallery)
    products = [
        product
        for product in read_products(prepared_dir)
        if gallery == GALLERY_FULL or gallery in product.small_galleries
    ]
    if not products:
        raise PreparedDataError(
            f"gallery {gallery!r} holds no product in {prepared_dir} (is the spin set off?): run `bench data prepare`"
        )
    if index == INDEX_TEXT:
        text_rows = tuple(
            IndexRow(p.product_id, p.product_id, hashlib.sha256(p.doc_text.encode("utf-8")).hexdigest(), p.doc_text)
            for p in sorted(products, key=lambda product: product.product_id)
        )
        return GalleryRows(
            rows=text_rows,
            data_sha256=_digest([[row.entry_id, row.content_id] for row in text_rows]),
            resolution=None,
            load_inputs=lambda rows: [row.source for row in rows],
        )
    elif index == INDEX_IMAGE:
        if resolution is None:
            raise ValueError("an image index needs a catalog image resolution")
        members = {product.product_id for product in products}
        images = [
            image
            for image in read_catalog_images(prepared_dir)
            if image.resolution == resolution and image.product_id in members
        ]
        missing = sorted(members - {image.product_id for image in images})
        if missing:
            raise PreparedDataError(
                f"{len(missing)} products of gallery {gallery!r} have no catalog image at resolution "
                f"{resolution!r} (first: {', '.join(missing[:3])}): prepare the gallery at that resolution"
            )
        images.sort(key=lambda image: (image.image_id, image.product_id))  # B's row order (DESIGN.md §4.4)
        image_rows = tuple(IndexRow(image.image_id, image.product_id, image.sha512, image.path) for image in images)

        def load_images(rows: Sequence[IndexRow]) -> list[Any]:
            return [_read_image(prepared_dir, row) for row in rows]

        return GalleryRows(
            rows=image_rows,
            data_sha256=_digest(sorted([image.image_id, image.product_id, image.sha512] for image in images)),
            resolution=resolution,
            load_inputs=load_images,
        )
    else:
        raise ValueError(f"unknown index kind {index!r}, expected one of {INDEX_KINDS}")


def _read_image(prepared_dir: Path, row: IndexRow) -> bytes:
    """The bytes of one catalog image; ``PreparedDataError`` when the file is missing or no longer matches its SHA-512."""
    path = prepared_dir / row.source
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise PreparedDataError(f"catalog image {row.entry_id} ({path}) is missing: run `bench data prepare`") from None
    if sha512_hex(data) != row.content_id:
        raise PreparedDataError(
            f"catalog image {row.entry_id} ({path}) does not match the SHA-512 in catalog_images.csv: "
            "run `bench data prepare` again"
        )
    return data


def catalog_resolution(config: Config, gallery: str) -> str:
    """The catalog image resolution of ``gallery``: ``defaults.catalog_images.full`` or ``.small`` (DESIGN.md §3.2)."""
    if gallery == GALLERY_FULL:
        return config.defaults.catalog_images.full
    elif gallery in (SMALL_MVR, SMALL_SPIN):
        return config.defaults.catalog_images.small
    else:
        raise ValueError(f"unknown gallery {gallery!r}, expected one of {GALLERIES}")


def cohere_index_settings(config: Config, gallery_rows: GalleryRows, *, index: str, gallery: str) -> IndexSettings:
    """The :class:`IndexSettings` of a Cohere index; ``ConfigError`` for a null ``output_dimension``.

    The text index hashes the document caps and the template; the image index hashes the catalog resolution of
    ``gallery_rows`` and sends the whole image (``preprocess`` mode ``none``, DESIGN.md §3.6).
    """
    _check_kind(index, gallery)
    embed = config.models.embed
    dimension = output_dimension_of(embed)
    common: dict[str, Any] = {
        "index": index,
        "gallery": gallery,
        "model_id": embed.model_id,
        "model_revision": None,
        "dimension": dimension,
        "input_type": INPUT_TYPES["document"],
        "gallery_data_sha256": gallery_rows.data_sha256,
    }
    if index == INDEX_TEXT:
        template = config.dataset.doc_template
        try:
            template_sha256 = hashlib.sha256(template.read_bytes()).hexdigest()
        except FileNotFoundError:
            raise ConfigError(f"dataset.doc_template {template} does not exist") from None
        return IndexSettings(
            **common,
            resolution=None,
            preprocess=None,
            doc_char_cap=config.dataset.doc_char_cap,
            doc_byte_cap=config.dataset.doc_byte_cap,
            doc_template_sha256=template_sha256,
        )
    elif index == INDEX_IMAGE:
        return IndexSettings(
            **common,
            resolution=gallery_rows.resolution,
            preprocess=PREPROCESS_NONE,
            doc_char_cap=None,
            doc_byte_cap=None,
            doc_template_sha256=None,
        )
    else:
        raise ValueError(f"unknown index kind {index!r}, expected one of {INDEX_KINDS}")


def open_weight_index_settings(gallery_rows: GalleryRows, resolved: ResolvedVariant, *, gallery: str) -> IndexSettings:
    """The :class:`IndexSettings` of an open-weight variant's image index (DESIGN.md §4.8).

    The model ID is the Hugging Face repo, the revision the resolved commit SHA, ``input_type`` null, and ``preprocess``
    the pad object with the input size from ``variants.<id>.image_size`` (carried by ``resolved``, which the loader fills
    from the config, never from the processor) and the processor's resample as a plain int. The Cohere settings
    (``output_dimension``) are not ingredients.
    """
    _check_kind(INDEX_IMAGE, gallery)
    return IndexSettings(
        index=INDEX_IMAGE,
        gallery=gallery,
        resolution=gallery_rows.resolution,
        model_id=resolved.hf_model,
        model_revision=resolved.revision,
        dimension=resolved.dimension,
        input_type=None,
        preprocess=preprocess_settings(resolved.image_size, resolved.resample),
        doc_char_cap=None,
        doc_byte_cap=None,
        doc_template_sha256=None,
        gallery_data_sha256=gallery_rows.data_sha256,
        device=resolved.device,
    )


def _gallery_rows(config: Config, prepared_dir: Path, *, index: str, gallery: str) -> GalleryRows:
    """The checked gallery rows of an index: everything that is checked without a model (DESIGN.md §4.8)."""
    _check_kind(index, gallery)
    meta = read_prepare_meta(prepared_dir)  # a prepare that failed half-way left none
    if index == INDEX_TEXT:
        check_doc_caps(meta, config)  # the hash claims the config's caps, so the documents must have them
    resolution = catalog_resolution(config, gallery) if index == INDEX_IMAGE else None
    return read_gallery_rows(prepared_dir, index=index, gallery=gallery, resolution=resolution)


def _settings(
    config: Config, rows: GalleryRows, *, index: str, gallery: str, variant: ResolvedVariant | None = None
) -> IndexSettings:
    if variant is not None:
        if index != INDEX_IMAGE:
            raise ConfigError(f"variant {variant.variant} has an image index only, not a {index} index")
        return open_weight_index_settings(rows, variant, gallery=gallery)
    return cohere_index_settings(config, rows, index=index, gallery=gallery)


def _resolve(
    config: Config, prepared_dir: Path, *, index: str, gallery: str, variant: ResolvedVariant | None = None
) -> tuple[GalleryRows, IndexSettings]:
    rows = _gallery_rows(config, prepared_dir, index=index, gallery=gallery)
    return rows, _settings(config, rows, index=index, gallery=gallery, variant=variant)


def expected_settings(
    config: Config, prepared_dir: Path, *, index: str, gallery: str, variant: ResolvedVariant | None = None
) -> IndexSettings:
    """The settings a command expects of its index, from the config and ``data/prepared/`` (what ``run`` loads by).

    ``variant`` (the resolved model of an open-weight variant) selects that variant's image index.
    """
    return _resolve(config, prepared_dir, index=index, gallery=gallery, variant=variant)[1]


# --- loading (DESIGN.md §4.8) ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedIndex:
    """A checked index: its metadata, the FAISS index and its id map aligned to the rows."""

    meta: Mapping[str, Any]
    index: faiss.IndexFlatIP
    entry_ids: list[str]
    product_ids: list[str]


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_HASH_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_meta(directory: Path) -> dict[str, Any]:
    path = directory / INDEX_META_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise IndexIntegrityError(f"{path} does not exist: build the index with `bench index build`") from None
    try:
        meta = json.loads(text)
    except json.JSONDecodeError as exc:
        raise IndexIntegrityError(f"{path} is not valid JSON ({exc}): delete the directory and rebuild") from exc
    if not isinstance(meta, dict):
        raise IndexIntegrityError(f"{path} is not a JSON object: delete the directory and rebuild")
    _check_device(meta, path)
    return meta


def _check_device(meta: Mapping[str, Any], path: Path) -> None:
    """``device`` is ``cuda`` or ``mps`` exactly when the index has a ``model_revision``, i.e. is an open-weight index (DESIGN.md §4.8)."""
    has_revision = meta.get("model_revision") is not None
    if has_revision != (DEVICE_KEY in meta):
        raise IndexIntegrityError(
            f"{path}: model_revision is {meta.get('model_revision')!r} and device is {meta.get(DEVICE_KEY, 'absent')!r}: an open-weight "
            "index has both and a Cohere index neither (device and model_revision): delete the directory and rebuild"
        )
    if has_revision and meta[DEVICE_KEY] not in DEVICES:
        raise IndexIntegrityError(f"{path}: device is {meta[DEVICE_KEY]!r}, expected one of {DEVICES}: delete the directory and rebuild")


def _differences(meta: Mapping[str, Any], expected: IndexSettings) -> list[str]:
    """The settings (and the directory name) in which ``meta`` differs from ``expected``, one description each."""
    wanted = {**expected.as_meta_fields(), "index_id": expected.index_id}
    return [
        f"{key} (index has {meta[key]!r}, expected {value!r})" if key in meta else f"{key} (missing, expected {value!r})"
        for key, value in wanted.items()
        if key not in meta or canonical_json(meta[key]) != canonical_json(value)
    ]


def _meta_int(meta: Mapping[str, Any], key: str) -> int:
    value = meta.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise IndexIntegrityError(f"index_meta.json has no integer {key}: delete the directory and rebuild")
    return value


def _check_file(directory: Path, name: str, meta: Mapping[str, Any], key: str) -> Path:
    path = directory / name
    if not path.is_file():
        raise IndexIntegrityError(f"{path} does not exist: delete the directory and rebuild")
    if file_sha256(path) != meta.get(key):
        raise IndexIntegrityError(f"{name} in {directory} does not match the SHA-256 in {INDEX_META_NAME}: the file changed")
    return path


def _read_map(path: Path) -> tuple[list[str], list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != list(INDEX_MAP_HEADER):
            raise IndexIntegrityError(f"{path} has header {header}, expected {list(INDEX_MAP_HEADER)}")
        entry_ids: list[str] = []
        product_ids: list[str] = []
        for position, row in enumerate(reader):
            if len(row) != len(INDEX_MAP_HEADER) or row[0] != str(position):
                raise IndexIntegrityError(f"{path} line {position + 2}: row_idx must be {position}, got {row[:1]}")
            entry_ids.append(row[1])
            product_ids.append(row[2])
    return entry_ids, product_ids


def load_index(directory: Path, expected: IndexSettings) -> LoadedIndex:
    """Load the index in ``directory`` after checking it against ``expected``; the only loader (DESIGN.md §4.8).

    ``IndexIntegrityError`` when ``index_meta.json`` is missing or differs from ``expected`` in any setting, when
    ``index.faiss`` or ``index_map.csv`` does not match its recorded SHA-256, or when the row counts of the meta,
    the FAISS index and the map disagree.
    """
    meta = _read_meta(directory)
    differences = _differences(meta, expected)
    if differences:
        raise IndexIntegrityError(f"{directory} was built with other settings than expected: {'; '.join(differences)}")
    n_rows = _meta_int(meta, "n_rows")
    index_path = _check_file(directory, INDEX_FILE_NAME, meta, "index_sha256")
    map_path = _check_file(directory, INDEX_MAP_NAME, meta, "map_sha256")
    try:
        index = faiss.read_index(str(index_path))
    except RuntimeError as exc:
        raise IndexIntegrityError(f"{index_path} cannot be read by FAISS ({exc})") from exc
    if not isinstance(index, faiss.IndexFlatIP):
        raise IndexIntegrityError(f"{index_path} is not an exact inner-product index (IndexFlatIP)")
    if int(index.ntotal) != n_rows:
        raise IndexIntegrityError(f"row count: {INDEX_META_NAME} says n_rows = {n_rows}, {INDEX_FILE_NAME} holds {index.ntotal}")
    if int(index.d) != expected.dimension:
        raise IndexIntegrityError(f"{INDEX_FILE_NAME} has dimension {index.d}, expected {expected.dimension}")
    entry_ids, product_ids = _read_map(map_path)
    if len(entry_ids) != n_rows:
        raise IndexIntegrityError(f"row count: {INDEX_MAP_NAME} has {len(entry_ids)} rows, {INDEX_FILE_NAME} holds {n_rows}")
    return LoadedIndex(meta, index, entry_ids, product_ids)


def settings_from_meta(meta: Mapping[str, Any], directory: Path) -> IndexSettings:
    """The :class:`IndexSettings` an existing index records about itself (``IndexIntegrityError`` when one is missing)."""
    missing = [key for key in SETTINGS_KEYS if key not in meta]
    if missing:
        raise IndexIntegrityError(f"{directory / INDEX_META_NAME} has no {', '.join(missing)}: delete the directory and rebuild")
    try:
        return IndexSettings(**{key: meta[key] for key in SETTINGS_KEYS}, device=meta.get(DEVICE_KEY))
    except ValueError as exc:
        raise IndexIntegrityError(f"{directory / INDEX_META_NAME} holds unusable settings ({exc})") from exc


def load_recorded_index(directory: Path, recorded_meta_sha256: str) -> LoadedIndex:
    """Load the index a finished run recorded (``replay``, DESIGN.md §5.9): the same checks as :func:`load_index`,
    against the index's own settings instead of settings rebuilt from the config.

    A run records each index's directory and the SHA-256 of its ``index_meta.json``. Replay never recomputes
    ``<cfg8>`` from the current config (that would need the open-weight models loaded to resolve their revisions):
    ``index_meta.json`` must still hash to the recorded value, its own settings must reproduce its recorded ``index_id``,
    and the files, row count and dimension must match it. ``IndexIntegrityError`` otherwise.
    """
    meta_path = directory / INDEX_META_NAME
    if not meta_path.is_file():
        raise IndexIntegrityError(f"{meta_path} does not exist: build the index with `bench index build`")
    if file_sha256(meta_path) != recorded_meta_sha256:
        raise IndexIntegrityError(f"{meta_path} no longer matches the SHA-256 the run recorded: the index was rebuilt or changed")
    return load_index(directory, settings_from_meta(_read_meta(directory), directory))


# --- the build (DESIGN.md §5.5, §9.6) -------------------------------------------------------------------------------


@dataclass(frozen=True)
class BuildPlan:
    """Everything the build needs, checked before any request is made."""

    settings: IndexSettings
    gallery: GalleryRows
    usage_field: str
    usage_unit: str
    price: float
    usage_per_price: float
    directory: Path
    seed: int
    variant: LoadedVariant | None = None

    @property
    def price_per_usage_unit(self) -> float:
        return self.price / self.usage_per_price


#: Tokens per price unit of a ``per_1m_tokens`` embedding model (DESIGN.md §5.4).
TOKENS_PER_PRICE = 1_000_000.0
USAGE_TOKENS = "tokens"


def plan_build(
    config: Config,
    prices: Prices,
    *,
    index: str,
    gallery: str,
    variant: str | None = None,
    load: VariantLoader = load_variant,
) -> BuildPlan:
    """Validate a build and resolve its inputs, before any paid call (DESIGN.md §4.8, §9.6).

    ``ConfigError`` for a null ``output_dimension``, a null ``batch_size_image`` (image index) or a missing price;
    ``PreparedDataError`` for missing, unfinished or stale prepared data. With ``variant`` (``b-dinov2`` or ``b-siglip2``,
    image index only) the model is priced from ``prices.yaml -> gpu`` and loaded last, after every cheaper check, through
    ``load`` (it resolves the revision, the resample and the dimension the settings need).
    """
    _check_kind(index, gallery)
    if variant is not None:
        return _plan_variant_build(config, prices, index=index, gallery=gallery, variant=variant, load=load)
    embed = config.models.embed
    output_dimension_of(embed)
    if index == INDEX_IMAGE and embed.batch_size_image is None:
        raise ConfigError("models.embed.batch_size_image is null; set it from DESIGN.md §2 item 7 before building the image index")
    require_prices(
        prices,
        model_ids=[embed.model_id],
        generative_model_ids=(),
        image_input_for=[embed.model_id] if index == INDEX_IMAGE else (),
    )
    entry = prices.models[embed.model_id]
    if PRICE_UNIT_BILLING.get(entry.unit or "") != "tokens":
        raise ConfigError(f"prices.yaml: models.{embed.model_id}.unit is {entry.unit!r}, an embedding build needs per_1m_tokens")
    price = entry.image_input if index == INDEX_IMAGE else entry.input
    assert price is not None  # require_prices checked it
    rows, settings = _resolve(config, config.paths.data_dir / "prepared", index=index, gallery=gallery)
    return BuildPlan(
        settings=settings,
        gallery=rows,
        usage_field=IMAGE_TOKEN_FIELD if index == INDEX_IMAGE else TEXT_TOKEN_FIELD,
        usage_unit=USAGE_TOKENS,
        price=price,
        usage_per_price=TOKENS_PER_PRICE,
        directory=index_directory(config.paths.index_dir, settings),
        seed=config.seed,
    )


def _plan_variant_build(
    config: Config, prices: Prices, *, index: str, gallery: str, variant: str, load: VariantLoader
) -> BuildPlan:
    if variant not in VARIANT_IDS:
        raise ConfigError(f"unknown variant {variant!r}; expected one of {VARIANT_IDS}")
    if variant not in OPEN_WEIGHT_VARIANTS:
        raise ConfigError(f"variant {variant} needs no index: only {', '.join(OPEN_WEIGHT_VARIANTS)} have one (DESIGN.md §9.3)")
    if index != INDEX_IMAGE:
        raise ConfigError(f"variant {variant} has an image index: use --index image, not --index {index} (DESIGN.md §9.3)")
    require_prices(prices, model_ids=(), generative_model_ids=(), gpu=True)
    price = prices.gpu.price_per_hour
    assert price is not None  # require_prices checked it
    rows = _gallery_rows(config, config.paths.data_dir / "prepared", index=index, gallery=gallery)
    loaded = load(variant, open_weight_config(config, variant), config.search.faiss_threads)  # last: it puts a model on the GPU
    settings = _settings(config, rows, index=index, gallery=gallery, variant=loaded.resolved)
    return BuildPlan(
        settings=settings,
        gallery=rows,
        usage_field=GPU_SECONDS_FIELD,
        usage_unit=GPU_SECONDS_FIELD,
        price=price,
        usage_per_price=SECONDS_PER_HOUR,
        directory=index_directory(config.paths.index_dir, settings),
        seed=config.seed,
        variant=loaded,
    )


@dataclass(frozen=True)
class BoundEmbedder:
    """The caching embedder of an index kind, seen uniformly: ``embed`` takes texts or image bytes."""

    embed: Callable[[Sequence[Any]], list[list[float]]]
    last_report: Callable[[], CacheReport]
    batch_limit: int


#: The one cache mode of an index build: a rerun resumes from the cache (DESIGN.md §5.9).
INDEX_BUILD_CACHE_MODE = CacheMode.READ_WRITE


def bind_embedder(index: str, caching: CachingEmbedder | CachingImageEmbedder) -> BoundEmbedder:
    """The document-side embedder of ``caching`` for ``index`` (``read_write`` mode is the command's to set)."""
    if index == INDEX_TEXT:
        if not isinstance(caching, CachingEmbedder):
            raise TypeError(f"a text index needs a CachingEmbedder, got {type(caching).__name__}")
        return BoundEmbedder(caching.embed_documents, caching.last_report, caching.text_batch_limit)
    elif index == INDEX_IMAGE:
        if not isinstance(caching, CachingImageEmbedder):
            raise TypeError(f"an image index needs a CachingImageEmbedder, got {type(caching).__name__}")
        return BoundEmbedder(caching.embed_image_documents, caching.last_report, caching.image_batch_limit)
    else:
        raise ValueError(f"unknown index kind {index!r}, expected one of {INDEX_KINDS}")


def index_request_rate(config: Config, index: str) -> float | None:
    """Requests per second of an index build of kind ``index``, from ``http.index_rate_limit_per_min`` (DESIGN.md §5.5).

    The limit is in inputs per minute; a request carries one batch of the configured size of the kind, so the build
    spaces its requests at ``limit / 60 / batch size`` (a short last batch is paced like a full one). ``None`` when
    the limit of the kind is null. ``ConfigError`` when a limit is set and the batch size of the kind is null.
    """
    limits = config.http.index_rate_limit_per_min
    embed = config.models.embed
    batch_size: int | None
    if index == INDEX_TEXT:
        per_minute, batch_size = limits.text, embed.batch_size_text
    elif index == INDEX_IMAGE:
        per_minute, batch_size = limits.image, embed.batch_size_image
    else:
        raise ValueError(f"unknown index kind {index!r}, expected one of {INDEX_KINDS}")
    if per_minute is None:
        return None
    if batch_size is None:
        raise ConfigError(f"models.embed.batch_size_{index} is null; the {index} rate limit needs the batch size")
    return per_minute / 60.0 / batch_size


def make_cohere_embedder(config: Config, http: HttpClient, cache: DiskCache, *, index: str) -> BoundEmbedder:
    """The Cohere document embedder of an index build: ``read_write`` cache, throttled by ``http.index_rate_limit_per_min``.

    The one place a :class:`RateLimiter` is constructed; ``run`` never does (DESIGN.md §10.3).
    """
    connector = CohereEmbedder(
        config.models.embed,
        http,
        timeout_s=config.http.timeout_s.embed,
        via_proxy=config.proxy.layer is not None,
        rate_limiter=RateLimiter(index_request_rate(config, index)),
    )
    if index == INDEX_TEXT:
        caching: CachingEmbedder | CachingImageEmbedder = CachingEmbedder(
            connector,
            cache,
            mode=INDEX_BUILD_CACHE_MODE,
            scope=connector.cache_scope("embed_text", config.proxy),
            read_call=connector.read_call,
        )
    elif index == INDEX_IMAGE:
        caching = CachingImageEmbedder(
            connector,
            cache,
            mode=INDEX_BUILD_CACHE_MODE,
            scope=connector.cache_scope("embed_image", config.proxy),
            read_call=connector.read_call,
        )
    else:
        raise ValueError(f"unknown index kind {index!r}, expected one of {INDEX_KINDS}")
    return bind_embedder(index, caching)


def make_local_embedder(config: Config, cache: DiskCache, loaded: LoadedVariant) -> BoundEmbedder:
    """The GPU embedder of an open-weight variant's index build: ``read_write`` cache, batches of ``variants.<id>.batch_size``.

    The same decorator as the Cohere image index, over the ``local_embed`` namespace of the resolved revision
    (DESIGN.md §5.9); each batch is timed and reports ``gpu_seconds`` usage like an API call (DESIGN.md §5.5).
    """
    connector = loaded.embedder(batch_size=open_weight_config(config, loaded.resolved.variant).batch_size)
    caching = CachingImageEmbedder(
        connector, cache, mode=INDEX_BUILD_CACHE_MODE, scope=connector.cache_scope(), read_call=connector.read_call
    )
    return bind_embedder(INDEX_IMAGE, caching)


@dataclass(frozen=True)
class CostEstimate:
    """The probe's estimate for the whole index (DESIGN.md §5.5); usage is tokens, or GPU seconds for a variant."""

    n_probe_items: int
    probe_usage: float
    n_unique_keys: int
    estimated_usage: float
    estimated_cost: float
    usage_unit: str = USAGE_TOKENS


STATUS_COMPLETE = "complete"
STATUS_PROBED = "probed"
STATUS_BUILT = "built"


@dataclass(frozen=True)
class BuildResult:
    """What ``index build`` did: ``complete`` (nothing written), ``probed`` (estimate computed) or ``built``."""

    status: str
    directory: Path
    estimate: CostEstimate | None = field(default=None)
    meta: Mapping[str, Any] | None = field(default=None)


def existing_index(plan: BuildPlan) -> BuildResult | None:
    """The ``complete`` result when the plan's directory holds a complete index matching its settings (DESIGN.md §4.8).

    ``None`` when there is no ``index_meta.json``; ``IndexIntegrityError`` when there is one that differs from the
    settings or whose files fail the integrity check: the index is never rebuilt over it (delete the directory).
    """
    if not (plan.directory / INDEX_META_NAME).exists():
        return None
    loaded = load_index(plan.directory, plan.settings)
    return BuildResult(STATUS_COMPLETE, plan.directory, meta=loaded.meta)


def utc_now() -> datetime:
    return datetime.now(UTC)


# --- build and probe logs (DESIGN.md §5.5, §10.4) ---------------------------------------------------------------------


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_stamp(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _read_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines: list[dict[str, Any]] = []
    for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            line = json.loads(text)
        except json.JSONDecodeError as exc:
            raise IndexBuildError(f"{path} line {number} is not valid JSON ({exc}): the log is corrupt") from exc
        if not isinstance(line, dict):
            raise IndexBuildError(f"{path} line {number} is not a JSON object: the log is corrupt")
        lines.append(line)
    return lines


def _read_logs(directory: Path) -> list[dict[str, Any]]:
    """Every line of the probe log and the build log."""
    return [*_read_log(directory / PROBE_LOG_NAME), *_read_log(directory / BUILD_LOG_NAME)]


def _append_lines(path: Path, lines: Sequence[Mapping[str, Any]]) -> None:
    if not lines:  # a call served wholly from the cache makes no request and leaves no trace
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(canonical_json(thaw(line)) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _next_session(logs: Sequence[Mapping[str, Any]]) -> int:
    """0 for the first build session of a directory, then one more than the highest session in either log."""
    return 1 + max((int(line["session"]) for line in logs), default=-1)


def _call_lines(
    *, session: int, batch_index: int, started: datetime, finished: datetime, report: CacheReport
) -> list[dict[str, Any]]:
    """The log lines of one decorator call: its completed request, and its failed attempts and failure (DESIGN.md §10.4).

    A failed attempt is a line with ``status = error`` and no usage; only ``ok`` lines count towards the paid cost.
    """
    base = {
        "session": session,
        "started_at": _stamp(started),
        "finished_at": _stamp(finished),
        "batch_index": batch_index,
        "namespace": report.namespace,
        "n_items": report.n_items_sent,
        "item_keys": [key for key in report.keys if key not in report.hits],
    }

    def error(attempt: int, code: str | None, ms: float | None, usage: Any = None) -> dict[str, Any]:
        return {**base, "attempt": attempt, "status": "error", "error_code": code, "ms": ms, "usage": usage}

    lines: list[dict[str, Any]] = []
    for meta in report.calls:
        record = meta.record
        lines.extend(error(failed.attempt, failed.error_code, failed.ms) for failed in record.failed_attempts)
        lines.append({**base, "attempt": record.attempts, "status": "ok", "error_code": None, "ms": record.ms, "usage": record.usage})
    failure = report.failure
    if failure is not None:
        failed_record = failure.record
        if failed_record is None:
            lines.append(error(1, failure.error_code or failure.error_type, None))
        else:
            lines.extend(error(failed.attempt, failed.error_code, failed.ms) for failed in failed_record.failed_attempts)
            if failed_record.error_code is None:  # the exchange succeeded but its answer was unusable: paid, never stored
                lines.append(error(failed_record.attempts, failure.error_code or failure.error_type, failed_record.ms, failed_record.usage))
    return lines


def _usage_of(usage: Mapping[str, Any] | None, usage_field: str, what: str) -> float:
    value = usage.get(usage_field) if usage is not None else None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise IndexBuildError(f"{what} has no numeric {usage_field!r} in its usage: {usage!r}")
    return value


def _paid(logs: Sequence[Mapping[str, Any]], usage_field: str) -> tuple[int | float, int]:
    """Usage (tokens, or GPU seconds) and number of calls over the ``ok`` lines of the logs, across every session (DESIGN.md §5.5)."""
    ok = [line for line in logs if line["status"] == "ok"]
    return sum((_usage_of(line["usage"], usage_field, "a build log line") for line in ok), 0), len(ok)


def _logged_keys(logs: Sequence[Mapping[str, Any]]) -> set[str]:
    return {key for line in logs if line["status"] == "ok" for key in line["item_keys"]}


def _wall_seconds(logs: Sequence[Mapping[str, Any]]) -> float:
    """Sum over sessions of the latest ``finished_at`` minus the earliest ``started_at`` (DESIGN.md §5.5)."""
    spans: dict[int, tuple[datetime, datetime]] = {}
    for line in logs:
        start, end = _parse_stamp(line["started_at"]), _parse_stamp(line["finished_at"])
        first, last = spans.get(int(line["session"]), (start, end))
        spans[int(line["session"])] = (min(first, start), max(last, end))
    return round(sum((last - first).total_seconds() for first, last in spans.values()), 3)


# --- embedding the rows ---------------------------------------------------------------------------------------------


@dataclass
class _Totals:
    """What a pass over some rows spent and found: usage of the calls it made, and the batch share of each cache hit."""

    call_usage: float = 0.0
    hit_shares: dict[str, float] = field(default_factory=dict)


def _embed_rows(
    plan: BuildPlan,
    embedder: BoundEmbedder,
    rows: Sequence[IndexRow],
    *,
    session: int,
    log_path: Path,
    clock: Callable[[], datetime],
    sink: Callable[[int, list[list[float]]], None],
) -> _Totals:
    """Embed ``rows`` in batches of the embedder's limit, one decorator call (so at most one API request) per batch.

    Every request is appended to ``log_path`` as it finishes, failures included. ``sink`` receives the vectors of
    each batch with the position of its first row. ``IndexBuildError`` when a request fails for good.
    """
    totals = _Totals()
    limit = embedder.batch_limit
    for batch_index, start in enumerate(range(0, len(rows), limit)):
        batch = rows[start : start + limit]
        inputs = plan.gallery.load_inputs(batch)
        started = clock()
        try:
            vectors = embedder.embed(inputs)
        except (CallError, LocalEmbeddingError) as exc:  # an API call that failed for good, or a local model's unusable output
            lines = _call_lines(
                session=session, batch_index=batch_index, started=started, finished=clock(), report=embedder.last_report()
            )
            _append_lines(log_path, lines)
            code = exc.error_code if isinstance(exc, CallError) else type(exc).__name__
            raise IndexBuildError(f"batch {batch_index} failed ({code}), no index written: {exc}") from exc
        report = embedder.last_report()
        _append_lines(log_path, _call_lines(session=session, batch_index=batch_index, started=started, finished=clock(), report=report))
        totals.call_usage += sum(_usage_of(meta.usage, plan.usage_field, "an embedding call") for meta in report.calls)
        for key, hit in report.hits.items():
            if hit.batch_size < 1:
                raise IndexBuildError(f"cache entry {key} stores a batch of {hit.batch_size} items")
            totals.hit_shares[key] = _usage_of(hit.usage, plan.usage_field, f"cache entry {key}") / hit.batch_size
        sink(start, vectors)
    return totals


def _usage_columns(plan: BuildPlan, value: float) -> dict[str, Any]:
    """The ``tokens`` and ``gpu_seconds`` entries of a usage block: the one the build measures is filled, the other null."""
    return {
        "tokens": value if plan.usage_unit == USAGE_TOKENS else None,
        "gpu_seconds": value if plan.usage_unit == GPU_SECONDS_FIELD else None,
    }


def _unique(rows: Sequence[IndexRow]) -> tuple[list[IndexRow], list[int]]:
    """The first row of each distinct content, and for every row the position of its content (DESIGN.md §5.5)."""
    position: dict[str, int] = {}
    unique: list[IndexRow] = []
    row_unique: list[int] = []
    for row in rows:
        if row.content_id not in position:
            position[row.content_id] = len(unique)
            unique.append(row)
        row_unique.append(position[row.content_id])
    return unique, row_unique


def _write_index_file(index: faiss.IndexFlatIP, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / INDEX_FILE_NAME
    temp = directory / f".{INDEX_FILE_NAME}.tmp"
    try:
        faiss.write_index(index, str(temp))
        with temp.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def build_index(
    plan: BuildPlan,
    embedder: BoundEmbedder,
    *,
    confirm_cost: bool,
    clock: Callable[[], datetime] = utc_now,
) -> BuildResult:
    """Probe (without ``confirm_cost``) or build the index of ``plan`` (DESIGN.md §4.8, §5.5).

    A directory that already holds a complete index matching the settings is left untouched. ``IndexIntegrityError``
    when its metadata differs or its files fail the check; ``IndexBuildError`` when a batch fails (the cache entries
    already stored stay, and no final file is written).
    """
    complete = existing_index(plan)
    if complete is not None:
        logger.info("index %s is complete and matches the current settings; nothing to do", plan.settings.index_id)
        return complete
    unique_rows, row_unique = _unique(plan.gallery.rows)
    session = _next_session(_read_logs(plan.directory))
    if not confirm_cost:
        return _probe(plan, embedder, unique_rows, session=session, clock=clock)
    return _build(plan, embedder, unique_rows, row_unique, session=session, clock=clock)


def _probe(
    plan: BuildPlan,
    embedder: BoundEmbedder,
    unique_rows: Sequence[IndexRow],
    *,
    session: int,
    clock: Callable[[], datetime],
) -> BuildResult:
    n_items = min(PROBE_SAMPLE_SIZE, len(unique_rows))
    rng = derive_rng(plan.seed, PROBE_SAMPLE_PURPOSE, plan.settings.index_id)
    picks = sorted(int(position) for position in rng.choice(len(unique_rows), size=n_items, replace=False))
    sample = [unique_rows[position] for position in picks]
    totals = _embed_rows(
        plan, embedder, sample, session=session, log_path=plan.directory / PROBE_LOG_NAME, clock=clock, sink=lambda _start, _vectors: None
    )
    probe_usage = totals.call_usage + sum(totals.hit_shares.values())
    estimated_usage = probe_usage / n_items * len(unique_rows)
    estimate = CostEstimate(
        n_probe_items=n_items,
        probe_usage=probe_usage,
        n_unique_keys=len(unique_rows),
        estimated_usage=estimated_usage,
        estimated_cost=estimated_usage * plan.price_per_usage_unit,
        usage_unit=plan.usage_unit,
    )
    logger.info(
        "cost estimate for %s: %d probe items took %g %s; the %d unique items need about %g %s, $%.5f "
        "(run again with --confirm-cost to build)",
        plan.settings.index_id, n_items, probe_usage, plan.usage_unit, len(unique_rows), estimated_usage, plan.usage_unit,
        estimate.estimated_cost,
    )  # fmt: skip
    return BuildResult(STATUS_PROBED, plan.directory, estimate=estimate)


def _build(
    plan: BuildPlan,
    embedder: BoundEmbedder,
    unique_rows: Sequence[IndexRow],
    row_unique: Sequence[int],
    *,
    session: int,
    clock: Callable[[], datetime],
) -> BuildResult:
    settings = plan.settings
    matrix = np.empty((len(unique_rows), settings.dimension), dtype=np.float32)

    def store(start: int, vectors: list[list[float]]) -> None:
        for offset, vector in enumerate(vectors):
            if len(vector) != settings.dimension:
                raise IndexBuildError(f"a vector has length {len(vector)}, the configured dimension is {settings.dimension}")
            matrix[start + offset] = vector

    totals = _embed_rows(plan, embedder, unique_rows, session=session, log_path=plan.directory / BUILD_LOG_NAME, clock=clock, sink=store)
    try:
        normalise_rows(matrix)
    except ValueError as exc:
        raise IndexBuildError(f"a vector cannot be normalised, no index written: {exc}") from exc

    logs = _read_logs(plan.directory)
    logged = _logged_keys(logs)
    outside = {key: share for key, share in totals.hit_shares.items() if key not in logged}  # cached outside this index's logs
    paid_usage, n_calls = _paid(logs, plan.usage_field)

    rows = plan.gallery.rows
    index = faiss.IndexFlatIP(settings.dimension)
    positions = np.asarray(row_unique, dtype=np.int64)
    for start in range(0, len(rows), _ADD_BLOCK):
        index.add(matrix[positions[start : start + _ADD_BLOCK]])
    index_path = _write_index_file(index, plan.directory)
    map_path = write_index_map_csv(
        ({"row_idx": position, "entry_id": row.entry_id, "product_id": row.product_id} for position, row in enumerate(rows)),
        plan.directory,
    )
    meta: dict[str, Any] = {
        **settings.as_meta_fields(),
        "index_id": settings.index_id,
        "n_rows": len(rows),
        "n_unique_keys": len(unique_rows),
        "n_duplicate_rows": len(rows) - len(unique_rows),
        "index_sha256": file_sha256(index_path),
        "map_sha256": file_sha256(map_path),
        "built_at": clock().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "paid_usage": {**_usage_columns(plan, paid_usage), "n_calls": n_calls},
        "from_scratch_usage": {
            **_usage_columns(plan, float(paid_usage + sum(outside.values()))),
            "n_items_by_batch_share": len(outside),
        },
        "wall_s_total": _wall_seconds(logs),
        "has_cache_hits": bool(outside),
    }
    write_index_meta(meta, plan.directory)  # last: its presence marks a complete index
    logger.info(
        "built %s: %d rows (%d unique), paid %s %s in %d calls, %g %s from scratch",
        settings.index_id, len(rows), len(unique_rows), paid_usage, plan.usage_unit, n_calls,
        meta["from_scratch_usage"][plan.usage_unit], plan.usage_unit,
    )  # fmt: skip
    return BuildResult(STATUS_BUILT, plan.directory, meta=meta)
