"""ABO catalog parsing, relevance groups and the fetch selection (DESIGN.md §3.1 to §3.5).

Everything here is shared by ``bench data fetch`` and ``bench data prepare`` (DESIGN.md §3.1: both make
the same seeded picks from the same metadata, so each rule has one home): the language rule, image
validity on ``small`` images, the relevance groups of §3.5, the seeded render pick and spin-group order,
and :func:`select_candidates_for_fetch`, which uses only the extracted listings, ``abo-mvr.csv.xz``,
``images.csv.gz``, the spin metadata and the ``small`` images under ``data/raw/``.

Layout under ``data/raw/``: every bucket key sits at the same relative path (``listings/metadata/...``,
``images/small/<path>``, ``benchmarks/abo-mvr.csv.xz``, ``spins/metadata/spins.csv.gz``); renders fetched
out of the archive are at ``renders/<3dmodel_id>/<env>/render_<n>.jpg``.
"""

from __future__ import annotations

import csv
import gzip
import json
import lzma
import math
import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from benchmark.common.determinism import derive_rng
from benchmark.common.logging_setup import get_logger
from benchmark.config import Config, SpinConfig

logger = get_logger(__name__)

RENDER_MEMBER_ROOT = "abo-benchmark-material"
MVR_SPLITS = ("train", "val-query", "val-target", "test-query", "test-target")
VALIDATION_SPLITS = frozenset({"val-query", "val-target"})
TEST_SPLITS = frozenset({"test-query", "test-target"})
#: Purpose labels of the seeded picks (DESIGN.md §3); the first part of every ``derive_rng`` call.
RENDER_PURPOSE = "render"
SPIN_GROUP_ORDER_PURPOSE = "spin_group_order"
#: Prepare's own picks (DESIGN.md §3.3): the order of a group's listings, and the draw of the reserved groups.
MVR_LISTING_ORDER_PURPOSE = "mvr_listing_order"
RESERVED_GROUPS_PURPOSE = "reserved_groups"
#: Prepare's own spin picks (DESIGN.md §3.4): the order of a group's spin products, and of a product's frames.
SPIN_PRODUCT_ORDER_PURPOSE = "spin_product_order"
SPIN_FRAME_ORDER_PURPOSE = "spin_frame_order"
#: Frames of a spin sequence are 5 degrees apart per azimuth index (DESIGN.md §3.4).
DEGREES_PER_AZIMUTH_STEP = 5
_RENDER_PATH = re.compile(r"(?:train|test)/(?P<model>[^/]+)/render/(?P<env>\d+)/render_(?P<view>\d+)\.jpg")
_BARE_ENGLISH = "en"
_TRAILING_PERIODS = re.compile(r"[.\s]+$")
#: Listing fields the product document uses (DESIGN.md §3.2); ``product_type`` and ``model_number`` carry no tags.
DOCUMENT_FIELDS = ("item_name", "brand", "product_type", "color", "material", "model_name", "model_number", "bullet_point")


@dataclass(frozen=True)
class Listing:
    """One catalog listing; ``product_id`` is ``<item_id>@<domain_name>`` (DESIGN.md §3.2)."""

    product_id: str
    item_id: str
    domain_name: str
    english_name: str | None  # the English ``item_name`` (language rule), ``None`` when there is none
    image_ids: tuple[str, ...]  # main image first, then the other images, duplicates dropped
    model_id: str | None  # the ``3dmodel_id`` field
    spin_id: str | None
    #: The raw values of the fields the product document is built from (``DOCUMENT_FIELDS``), as in the
    #: listings file; only prepare reads them, so they do not take part in equality.
    raw_fields: Mapping[str, object] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class RenderRef:
    """One render row of ``abo-mvr.csv``: a 3D model's view in an environment map, under a group."""

    group_id: str
    model_id: str
    env_map: int
    view_id: int

    @property
    def member_name(self) -> str:
        """The member of ``archives/abo-benchmark-material.tar`` (DESIGN.md §3.1)."""
        return f"{RENDER_MEMBER_ROOT}/{self.model_id}/render/{self.env_map}/render_{self.view_id}.jpg"

    @property
    def dest(self) -> str:
        """Where the render goes below ``data/raw/``."""
        return f"renders/{self.model_id}/{self.env_map}/render_{self.view_id}.jpg"


@dataclass(frozen=True)
class MvrData:
    """What ``abo-mvr.csv.xz`` says: image groups, validation-split groups, render rows per (group, model)."""

    image_group: Mapping[str, str]
    validation_groups: frozenset[str]
    test_groups: frozenset[str]  # groups with a ``test-query`` or ``test-target`` row; the rest are train groups
    renders: Mapping[tuple[str, str], tuple[RenderRef, ...]]  # sorted by (env_map, view_id)


@dataclass(frozen=True)
class SpinFrame:
    """One frame of a spin sequence; ``frame_index`` is the azimuth index of ``spins.csv.gz``."""

    spin_id: str
    frame_index: int
    image_id: str
    path: str  # below ``spins/original/``


@dataclass(frozen=True)
class GroupAssignment:
    """Relevance group per listing (DESIGN.md §3.5) and how many listings merged each way."""

    group_of: Mapping[str, str]
    merged_into_mvr: int  # outside listings that joined an MVR group through a shared ``spin_id``
    turntable_groups: int
    single_groups: int
    spin_ids_shared_by_two_mvr_groups: int  # ``spin_id``s whose listings sit in two different MVR groups


@dataclass(frozen=True)
class SelectedObject:
    """One individual object fetch will download (a row of ``fetch_manifest.csv``)."""

    kind: str  # render | spin_frame | original
    key: str  # bucket key; for a render the archive member name
    dest: str  # path below data/raw/
    product_id: str
    image_id: str = ""
    env_map: int | None = None
    view_id: int | None = None
    frame_index: int | None = None


@dataclass(frozen=True)
class FetchSelection:
    """The result of :func:`select_candidates_for_fetch`; every tuple is sorted by key."""

    renders: tuple[SelectedObject, ...]
    spin_frames: tuple[SelectedObject, ...]
    originals: tuple[SelectedObject, ...]
    spin_groups: tuple[str, ...]  # the oversampled candidate spin groups, in walk order

    @property
    def objects(self) -> tuple[SelectedObject, ...]:
        return (*self.renders, *self.spin_frames, *self.originals)


# --- language rule (DESIGN.md §3.2) ---------------------------------------------------------


def english_tag(tags: Iterable[str], preference: Sequence[str]) -> str | None:
    """The winning English tag: the first of ``preference`` present, else the alphabetically first
    ``en_*`` tag, else a bare ``en``; ``None`` when the field has no English tag."""
    present = set(tags)
    for tag in preference:
        if tag in present:
            return tag
    regional = sorted(tag for tag in present if tag.startswith("en_"))
    if regional:
        return regional[0]
    return _BARE_ENGLISH if _BARE_ENGLISH in present else None


def clean_text(text: str) -> str:
    """NFC, whitespace runs collapsed to one space, ends trimmed, trailing periods removed (DESIGN.md §3.2).

    Fetch and prepare clean every text this way, so an ``item_name`` that is empty afterwards excludes the
    listing in both.
    """
    normalised = " ".join(unicodedata.normalize("NFC", text).split())
    return _TRAILING_PERIODS.sub("", normalised)


def clean_values(values: Iterable[str]) -> tuple[str, ...]:
    """The values cleaned with :func:`clean_text`, in order, without empty values and duplicates."""
    return tuple(dict.fromkeys(cleaned for cleaned in map(clean_text, values) if cleaned))


def english_values(entries: Sequence[Mapping[str, str]], preference: Sequence[str]) -> tuple[str | None, tuple[str, ...]]:
    """The winning English tag of a tagged field and its values (DESIGN.md §3.2).

    ``entries`` are the ``{"language_tag", "value"}`` objects of the field. The values are those under
    the winning tag in source order, each cleaned with :func:`clean_text`, with empty values and duplicates
    of the cleaned values dropped (the one place for every multi-valued field); ``(None, ())`` when the
    field has no English tag.
    """
    tag = english_tag((entry["language_tag"] for entry in entries), preference)
    if tag is None:
        return None, ()
    return tag, clean_values(entry["value"] for entry in entries if entry["language_tag"] == tag)


# --- metadata readers ------------------------------------------------------------------------


def _english_item_name(values: Sequence[Mapping[str, str]], preference: Sequence[str]) -> str | None:
    _tag, names = english_values(values, preference)
    return names[0] if names else None


def _listing_from(row: Mapping[str, object], preference: Sequence[str]) -> Listing:
    item_id, domain = str(row["item_id"]), str(row["domain_name"])
    names = row.get("item_name") or []
    assert isinstance(names, list)
    images = [row["main_image_id"]] if row.get("main_image_id") else []
    others = row.get("other_image_id") or []
    assert isinstance(others, list)
    images += others
    model, spin = row.get("3dmodel_id"), row.get("spin_id")
    return Listing(
        product_id=f"{item_id}@{domain}",
        item_id=item_id,
        domain_name=domain,
        english_name=_english_item_name(names, preference),
        image_ids=tuple(dict.fromkeys(str(i) for i in images)),
        model_id=str(model) if model else None,
        spin_id=str(spin) if spin else None,
        raw_fields={name: row[name] for name in DOCUMENT_FIELDS if name in row},
    )


def read_listings(listings_dir: Path, preference: Sequence[str]) -> list[Listing]:
    """Every listing of ``listings_*.json.gz`` in ``listings_dir``, sorted by ``product_id``.

    Raises ``ValueError`` for a ``product_id`` that occurs twice (``(item_id, domain_name)`` is unique,
    ``docs/data-notes.md`` item 4).
    """
    listings: dict[str, Listing] = {}
    files = sorted(listings_dir.glob("listings_*.json.gz"))
    if not files:
        raise ValueError(f"no listings_*.json.gz in {listings_dir}")
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                listing = _listing_from(json.loads(line), preference)
                if listing.product_id in listings:
                    raise ValueError(f"product_id {listing.product_id} occurs twice (second time in {path.name})")
                listings[listing.product_id] = listing
    return [listings[product_id] for product_id in sorted(listings)]


def read_mvr(path: Path) -> MvrData:
    """Parse ``abo-mvr.csv.xz`` (columns ``split_set, class_id, group_id, image_id, image_type, path, meta``).

    A group is a validation-split group when it has a ``val-query`` or ``val-target`` row (DESIGN.md
    §3.3). A render's group is the group of its row; the ``train/`` or ``test/`` root of its path does not
    follow the split label and is ignored. ``ValueError`` on an unknown split label, image type or render
    path, and on an image listed under two groups.
    """
    image_group: dict[str, str] = {}
    validation: set[str] = set()
    test: set[str] = set()
    renders: dict[tuple[str, str], set[tuple[int, int]]] = {}
    with lzma.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            split, group, kind = row["split_set"], row["group_id"], row["image_type"]
            if split not in MVR_SPLITS:
                raise ValueError(f"unknown split_set {split!r} in {path.name}")
            if split in VALIDATION_SPLITS:
                validation.add(group)
            elif split in TEST_SPLITS:
                test.add(group)
            if kind == "image":
                if image_group.setdefault(row["image_id"], group) != group:
                    raise ValueError(f"image {row['image_id']} is in two groups in {path.name}")
            elif kind == "render":
                match = _RENDER_PATH.fullmatch(row["path"])
                if match is None:
                    raise ValueError(f"unexpected render path {row['path']!r} in {path.name}")
                renders.setdefault((group, match["model"]), set()).add((int(match["env"]), int(match["view"])))
            else:
                raise ValueError(f"unknown image_type {kind!r} in {path.name}")
    return MvrData(
        image_group=image_group,
        validation_groups=frozenset(validation),
        test_groups=frozenset(test),
        renders={
            (group, model): tuple(RenderRef(group, model, env, view) for env, view in sorted(views))
            for (group, model), views in renders.items()
        },
    )


def read_image_index(path: Path) -> dict[str, str]:
    """``image_id -> path`` (below ``images/small/`` and ``images/original/``) from ``images.csv.gz``."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return {row["image_id"]: row["path"] for row in csv.DictReader(handle)}


def read_spin_index(path: Path) -> dict[str, tuple[SpinFrame, ...]]:
    """``spin_id -> frames`` (sorted by frame index) from ``spins.csv.gz``."""
    frames: dict[str, list[SpinFrame]] = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            spin = row["spin_id"]
            frames.setdefault(spin, []).append(SpinFrame(spin, int(row["azimuth"]), row["image_id"], row["path"]))
    return {spin: tuple(sorted(items, key=lambda frame: frame.frame_index)) for spin, items in frames.items()}


# --- image validity (DESIGN.md §3.2) ---------------------------------------------------------


def image_is_valid(path: Path, min_side: int) -> bool:
    """Whether the file exists, Pillow opens and fully decodes it (``img.load()``, not ``img.verify()``)
    and its shorter side is at least ``min_side`` pixels."""
    try:
        with Image.open(path) as image:
            image.load()
            return min(image.size) >= min_side
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        # OSError covers a missing, truncated or unidentified file; SyntaxError is Pillow's way to
        # report some malformed PNG and similar chunks.
        logger.debug("invalid image %s: %s", path, exc)
        return False


# --- relevance groups (DESIGN.md §3.5) ---------------------------------------------------------


def listing_mvr_groups(listing: Listing, image_group: Mapping[str, str]) -> frozenset[str]:
    """The MVR groups of a listing's main and other images (``abo-mvr.csv`` ``image`` rows)."""
    return frozenset(image_group[image] for image in listing.image_ids if image in image_group)


def listing_renders(listing: Listing, mvr: MvrData) -> tuple[RenderRef, ...]:
    """The renders a listing can yield a query from (DESIGN.md §3.2): the render rows of its ``3dmodel_id`` under
    the one MVR group its own images are in. Empty for a listing with no group, two groups, no model, or a model
    without renders under its group; a listing that only joined a group through a shared ``spin_id`` has none.
    Fetch and prepare both use this, so they pick from the same renders."""
    groups = listing_mvr_groups(listing, mvr.image_group)
    if len(groups) != 1 or not listing.model_id:
        return ()
    return mvr.renders.get((next(iter(groups)), listing.model_id), ())


def assign_groups(listings: Sequence[Listing], image_group: Mapping[str, str]) -> GroupAssignment:
    """Relevance group of every listing (``listings`` are the gallery listings, DESIGN.md §3.5).

    A listing takes the MVR group of its images; an outside listing that shares a ``spin_id`` with the
    listings of exactly one MVR group joins that group; outside listings that share a ``spin_id`` (two
    or more, when no single MVR group claims it) form ``turntable-<spin_id>``; every other listing is
    ``single-<product_id>``. A ``spin_id`` shared by two different MVR groups merges nothing. Raises
    ``ValueError`` for a listing in two MVR groups: it is excluded from the gallery before this runs.
    """
    own: dict[str, str | None] = {}
    for listing in listings:
        groups = listing_mvr_groups(listing, image_group)
        if len(groups) > 1:
            raise ValueError(f"{listing.product_id} is in two MVR groups {sorted(groups)}")
        own[listing.product_id] = next(iter(groups), None)
    groups_of_spin: dict[str, set[str]] = {}
    outside_of_spin: dict[str, int] = {}
    for listing in listings:
        if listing.spin_id is None:
            continue
        group = own[listing.product_id]
        if group is None:
            outside_of_spin[listing.spin_id] = outside_of_spin.get(listing.spin_id, 0) + 1
        else:
            groups_of_spin.setdefault(listing.spin_id, set()).add(group)
    group_of: dict[str, str] = {}
    merged = 0
    turntables: set[str] = set()
    singles = 0
    for listing in sorted(listings, key=lambda item: item.product_id):
        group = own[listing.product_id]
        if group is not None:
            group_of[listing.product_id] = group
            continue
        spin = listing.spin_id
        claimed = groups_of_spin.get(spin, set()) if spin is not None else set()
        if spin is not None and len(claimed) == 1:
            group_of[listing.product_id] = next(iter(claimed))
            merged += 1
        elif spin is not None and outside_of_spin[spin] >= 2:
            group_of[listing.product_id] = f"turntable-{spin}"
            turntables.add(spin)
        else:
            group_of[listing.product_id] = f"single-{listing.product_id}"
            singles += 1
    shared_by_two = sum(len(groups) >= 2 for groups in groups_of_spin.values())
    return GroupAssignment(group_of, merged, len(turntables), singles, shared_by_two)


# --- seeded picks (DESIGN.md §3) -------------------------------------------------------------


def pick_render(seed: int, product_id: str, renders: Sequence[RenderRef]) -> RenderRef:
    """The render (environment map and view) of a listing: one draw from
    ``derive_rng(seed, "render", product_id)`` over the renders sorted by ``(env_map, view_id)``."""
    if not renders:
        raise ValueError(f"no renders to pick from for {product_id}")
    ordered = sorted(renders, key=lambda ref: (ref.env_map, ref.view_id))
    return ordered[int(derive_rng(seed, RENDER_PURPOSE, product_id).integers(len(ordered)))]


def spin_group_order(seed: int, group_ids: Iterable[str]) -> list[str]:
    """The seeded order in which the spin set walks its groups (DESIGN.md §3.4): a permutation drawn
    from ``derive_rng(seed, "spin_group_order")`` over the group IDs sorted ascending."""
    ordered = sorted(set(group_ids))
    permutation = derive_rng(seed, SPIN_GROUP_ORDER_PURPOSE).permutation(len(ordered))
    return [ordered[int(index)] for index in permutation]


def spin_yaw_deg(frame: SpinFrame) -> int:
    """The yaw of a spin frame in degrees: ``5 x azimuth`` (DESIGN.md §3.4)."""
    return DEGREES_PER_AZIMUTH_STEP * frame.frame_index


def frames_in_yaw_window(frames: Sequence[SpinFrame], spin: SpinConfig) -> tuple[SpinFrame, ...]:
    """The frames with ``yaw_min_deg <= yaw_deg <= yaw_max_deg``, in the order given (DESIGN.md §3.4)."""
    return tuple(frame for frame in frames if spin.yaw_min_deg <= spin_yaw_deg(frame) <= spin.yaw_max_deg)


def spin_ids_in_two_mvr_groups(listings: Iterable[Listing], image_group: Mapping[str, str]) -> frozenset[str]:
    """The ``spin_id``s shared by gallery listings of two different MVR groups; their listings are never spin
    query products (DESIGN.md §3.4)."""
    groups_of_spin: dict[str, set[str]] = {}
    for listing in listings:
        if listing.spin_id is not None:
            groups_of_spin.setdefault(listing.spin_id, set()).update(listing_mvr_groups(listing, image_group))
    return frozenset(spin_id for spin_id, groups in groups_of_spin.items() if len(groups) > 1)


def spin_walk(seed: int, spin_group_ids: Iterable[str], validation_groups: Collection[str]) -> list[str]:
    """The spin groups in walk order: :func:`spin_group_order` over all of them, validation-split groups
    skipped after the draw (DESIGN.md §3.4)."""
    skipped = set(validation_groups)
    return [group for group in spin_group_order(seed, spin_group_ids) if group not in skipped]


def fetched_spin_slice(walk: Sequence[str], spin: SpinConfig) -> list[str]:
    """The first ``ceil(fetch_oversample x max_queries)`` groups of the walk: what fetch downloaded frames
    for and all prepare may read (DESIGN.md §3.1, §3.4)."""
    return list(walk[: math.ceil(spin.fetch_oversample * spin.max_queries)])


def spin_product_order(seed: int, group_id: str, product_ids: Iterable[str]) -> list[str]:
    """The order in which prepare tries a group's spin products (DESIGN.md §3.4): a permutation drawn from
    ``derive_rng(seed, "spin_product_order", group_id)`` over the product IDs sorted ascending."""
    ordered = sorted(set(product_ids))
    permutation = derive_rng(seed, SPIN_PRODUCT_ORDER_PURPOSE, group_id).permutation(len(ordered))
    return [ordered[int(index)] for index in permutation]


def spin_frame_order(seed: int, product_id: str, frames: Iterable[SpinFrame]) -> list[SpinFrame]:
    """The order in which prepare tries a product's eligible frames (DESIGN.md §3.4): a permutation drawn
    from ``derive_rng(seed, "spin_frame_order", product_id)`` over the frames sorted by frame index."""
    ordered = sorted(frames, key=lambda frame: frame.frame_index)
    permutation = derive_rng(seed, SPIN_FRAME_ORDER_PURPOSE, product_id).permutation(len(ordered))
    return [ordered[int(index)] for index in permutation]


def mvr_listing_order(seed: int, group_id: str, product_ids: Iterable[str]) -> list[str]:
    """The order in which prepare tries a group's listings for its query (DESIGN.md §3.3): a permutation
    drawn from ``derive_rng(seed, "mvr_listing_order", group_id)`` over the product IDs sorted ascending."""
    ordered = sorted(set(product_ids))
    permutation = derive_rng(seed, MVR_LISTING_ORDER_PURPOSE, group_id).permutation(len(ordered))
    return [ordered[int(index)] for index in permutation]


def draw_reserved_groups(
    seed: int, validation_groups: Iterable[str], warmup: int, smoke: int
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The reserved warm-up and smoke groups (DESIGN.md §3.3): a permutation drawn from
    ``derive_rng(seed, "reserved_groups")`` over the usable validation-split groups sorted ascending; the
    first ``warmup`` are the warm-up groups, the next ``smoke`` the smoke groups.

    ``ValueError`` when there are fewer than ``warmup + smoke`` groups.
    """
    ordered = sorted(set(validation_groups))
    if len(ordered) < warmup + smoke:
        raise ValueError(f"{len(ordered)} validation groups are fewer than the {warmup + smoke} to reserve")
    permutation = derive_rng(seed, RESERVED_GROUPS_PURPOSE).permutation(len(ordered))
    drawn = [ordered[int(index)] for index in permutation[: warmup + smoke]]
    return tuple(drawn[:warmup]), tuple(drawn[warmup:])


# --- the fetch selection (DESIGN.md §3.1) ----------------------------------------------------


class SmallImages:
    """Validity of ``small`` images, decoded on first use and remembered."""

    def __init__(self, raw_dir: Path, paths: Mapping[str, str], min_side: int) -> None:
        self._root = raw_dir / "images" / "small"
        self._paths = paths
        self._min_side = min_side
        self._memo: dict[str, bool] = {}

    def is_valid(self, image_id: str) -> bool:
        if image_id not in self._memo:
            path = self._paths.get(image_id)
            self._memo[image_id] = path is not None and image_is_valid(self._root / path, self._min_side)
        return self._memo[image_id]

    def path_of(self, image_id: str) -> str:
        return self._paths[image_id]

    def file_of(self, image_id: str) -> Path:
        """The file of a ``small`` image below ``data/raw/images/small/``."""
        return self._root / self._paths[image_id]

    def valid_ids(self, listing: Listing) -> tuple[str, ...]:
        return tuple(image for image in listing.image_ids if self.is_valid(image))


def select_candidates_for_fetch(raw_dir: Path, config: Config) -> FetchSelection:
    """Choose the individual objects fetch downloads, from metadata, listings and ``small`` images only.

    A candidate listing has an English ``item_name``, at least one valid ``small`` image and images in at
    most one MVR group (these are the gallery listings of DESIGN.md §3.2, so fetch and prepare walk the
    same spin groups); only listings that can matter (in an MVR group or with a ``spin_id``, or every
    English listing when the ``full`` gallery is at ``original``) have their images decoded.

    - **Renders:** one per candidate listing whose ``3dmodel_id`` names a model with render rows under the
      group of the listing's own images, picked by :func:`pick_render`.
    - **Spin frames** (``dataset.spin.max_queries`` > 0): the candidate spin groups in
      :func:`spin_group_order`, validation-split groups skipped, cut at
      ``ceil(fetch_oversample * max_queries)``; for each spin product of those groups whose ``spin_id`` is
      not shared by candidate listings of two MVR groups, every frame inside the yaw window.
    - **Originals:** only for galleries configured with ``original`` (``defaults.catalog_images``): for
      ``small``, the listings of every candidate MVR group (``small-mvr``) and of the oversampled spin
      groups and every candidate validation-split group (``small-spin``); for ``full``, every candidate
      listing. Only images valid in ``small`` are listed.
    """
    dataset, spin = config.dataset, config.dataset.spin
    mvr = read_mvr(raw_dir / "benchmarks" / "abo-mvr.csv.xz")
    listings = read_listings(raw_dir / "listings" / "metadata", dataset.english_tag_preference)
    images = SmallImages(raw_dir, read_image_index(raw_dir / "images" / "metadata" / "images.csv.gz"), dataset.min_image_side)
    small_original = config.defaults.catalog_images.small == "original"
    full_original = config.defaults.catalog_images.full == "original"

    candidates: dict[str, Listing] = {}
    for listing in listings:
        if listing.english_name is None:
            continue
        own = listing_mvr_groups(listing, mvr.image_group)
        if len(own) > 1:
            continue  # two_mvr_groups: excluded from the gallery (DESIGN.md §3.2, §3.5)
        if not (full_original or own or listing.spin_id):
            continue  # its validity cannot change any group, render or spin selection
        if not images.valid_ids(listing):
            continue
        candidates[listing.product_id] = listing
    group_of = assign_groups(list(candidates.values()), mvr.image_group).group_of
    members: dict[str, list[str]] = {}
    for product_id, group in group_of.items():
        members.setdefault(group, []).append(product_id)

    renders: list[SelectedObject] = []
    candidate_mvr_groups: set[str] = set()
    for product_id, listing in candidates.items():
        refs = listing_renders(listing, mvr)
        if not refs:
            continue
        ref = pick_render(config.seed, product_id, refs)
        candidate_mvr_groups.add(ref.group_id)
        renders.append(SelectedObject("render", ref.member_name, ref.dest, product_id, env_map=ref.env_map, view_id=ref.view_id))

    spin_groups: tuple[str, ...] = ()
    frames: list[SelectedObject] = []
    if spin.max_queries > 0:
        spin_listings = [listing for listing in candidates.values() if listing.spin_id]
        walk = spin_walk(config.seed, {group_of[listing.product_id] for listing in spin_listings}, mvr.validation_groups)
        spin_groups = tuple(fetched_spin_slice(walk, spin))
        spin_index = read_spin_index(raw_dir / "spins" / "metadata" / "spins.csv.gz")
        shared_by_two = spin_ids_in_two_mvr_groups(spin_listings, mvr.image_group)
        selected = set(spin_groups)
        for listing in spin_listings:
            spin_id = str(listing.spin_id)
            if group_of[listing.product_id] not in selected or spin_id in shared_by_two:
                continue  # not in the oversampled slice, or never a spin query product (DESIGN.md §3.4)
            if spin_id not in spin_index:
                raise ValueError(f"{listing.product_id} has spin_id {spin_id}, which spins.csv.gz does not list")
            frames += [
                SelectedObject(
                    "spin_frame", f"spins/original/{frame.path}", f"spins/original/{frame.path}", listing.product_id,
                    image_id=frame.image_id, frame_index=frame.frame_index,
                )
                for frame in frames_in_yaw_window(spin_index[spin_id], spin)
            ]  # fmt: skip

    original_products: set[str] = set()
    if full_original:
        original_products |= set(candidates)
    if small_original:
        for group in candidate_mvr_groups:  # small-mvr
            original_products.update(members[group])
        if spin.max_queries > 0:  # small-spin: its spin groups and the validation groups warm-up is drawn from
            for group in (*spin_groups, *(candidate_mvr_groups & mvr.validation_groups)):
                original_products.update(members[group])
    originals = [
        SelectedObject("original", f"images/original/{images.path_of(image)}", f"images/original/{images.path_of(image)}",
                       product_id, image_id=image)
        for product_id in sorted(original_products)
        for image in images.valid_ids(candidates[product_id])
    ]  # fmt: skip

    def unique_by_key(objects: list[SelectedObject]) -> tuple[SelectedObject, ...]:
        first: dict[str, SelectedObject] = {}
        for obj in sorted(objects, key=lambda item: (item.key, item.product_id)):
            first.setdefault(obj.key, obj)
        return tuple(first.values())

    logger.info(
        "fetch selection: %d candidate listings, %d renders, %d spin groups, %d spin frames, %d originals",
        len(candidates), len(renders), len(spin_groups), len(frames), len(originals),
    )  # fmt: skip
    return FetchSelection(unique_by_key(renders), unique_by_key(frames), unique_by_key(originals), spin_groups)
