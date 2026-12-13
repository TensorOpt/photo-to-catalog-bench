"""``bench data prepare``: the turntable (spin) query set (DESIGN.md §3.4, §3.7, §9.4).

Every test builds its raw tree below ``tmp_path``; nothing reads or writes the real ``data/`` directory and
nothing touches the network.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from functools import cache
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pytest
from PIL import Image

from benchmark.config import Config
from benchmark.datasets import prepare
from benchmark.datasets.abo import (
    SpinFrame,
    frames_in_yaw_window,
    read_spin_index,
    select_candidates_for_fetch,
    spin_frame_order,
    spin_product_order,
    spin_walk,
)
from benchmark.datasets.images import normalise_to_rgb
from benchmark.datasets.prepare import PrepareError, query_id_of, run_prepare
from tests.unit.datasets.prepare_raw import (
    Raw,
    image_bytes,
    listing_row,
    make_config,
    prepared_dir,
    read_csv,
    read_products,
    snapshot,
    spin_azimuths,
    spin_frame_path,
    tagged,
)
from tests.unit.datasets.test_prepare_queries import (
    add_group,
    exclusions_of,
    reserved_config,
)

SMALL = (64, 48)  # catalog image size
BIG = (128, 96)  # spin frame size


@cache
def pattern(seed: int, size: tuple[int, int]) -> bytes:
    """A JPEG of a smooth random pattern: the same ``seed`` at another size has a pHash within a few bits, another
    ``seed`` has one about 30 bits away (``docs/data-notes.md``, probe of 2026-12-13)."""
    grid = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(grid).resize(size, Image.Resampling.BICUBIC).save(buffer, format="JPEG")
    return buffer.getvalue()


def frame_data(frames: int, *, leaky: tuple[int, ...] = (), catalog_seed: int = 0, size: tuple[int, int] = BIG) -> dict[int, bytes | None]:
    """The frames of a sequence: clean patterns, except the ``leaky`` azimuths, which are the catalog image's pattern."""
    return {az: pattern(catalog_seed if az in leaky else 1000 + az, size) for az in spin_azimuths(frames)}


def add_spin(raw: Raw, item: str, spin_id: str, *, frames: int = 24, leaky: tuple[int, ...] = (), **overrides: bytes | None) -> str:
    """A listing outside every MVR group with a spin sequence; its catalog image is pattern 0. ``overrides``
    (``f<azimuth>=bytes or None``) replace single frames. Returns the product ID (its group is ``single-<it>``)."""
    image = f"img-{item}"
    raw.add_small(image, pattern(0, SMALL))
    raw.listings.append(listing_row(item, tagged(("en_US", f"Chair {item}")), [image], spin_id=spin_id))
    sequence = frame_data(frames, leaky=leaky)
    sequence.update({int(key[1:]): value for key, value in overrides.items()})
    raw.spin_frames[spin_id] = sequence
    return f"{item}@amazon.com"


def give_spin(raw: Raw, item: str, spin_id: str, *, frames: int = 24, leaky: tuple[int, ...] = ()) -> None:
    """Add a spin sequence to a listing of an MVR group (made by ``add_group``); its image is not pattern 0, so
    a ``leaky`` frame is the pattern of that listing's own image: set it with ``catalog_pattern``."""
    row = next(row for row in raw.listings if row["item_id"] == item)
    row["spin_id"] = spin_id
    raw.spin_frames[spin_id] = frame_data(frames, leaky=leaky)
    raw.add_small(f"img-{item}", pattern(0, SMALL))


def sid(number: int) -> str:
    return f"sp{number:06d}"


def spin_config(tmp_path: Path, max_queries: int, oversample: float = 2.0, **dataset: Any) -> Config:
    return make_config(tmp_path, spin={"max_queries": max_queries, "fetch_oversample": oversample}, **dataset)


def run(raw: Raw, config: Config) -> dict[str, Any]:
    raw.write()
    return dict(run_prepare(config))


def spin_queries(config: Config) -> list[dict[str, str]]:
    return read_csv(prepared_dir(config) / "queries_spin.csv")


def single(item: str) -> str:
    return f"single-{item}@amazon.com"


def walk_of(config: Config, groups: list[str]) -> list[str]:
    return spin_walk(config.seed, groups, frozenset())


def window_frames(spin_id: str, frames: int = 24) -> tuple[SpinFrame, ...]:
    sequence = tuple(SpinFrame(spin_id, az, f"{spin_id}_{az}", spin_frame_path(spin_id, az)) for az in spin_azimuths(frames))
    return frames_in_yaw_window(sequence, make_config(Path()).dataset.spin)


# --- one query per group -----------------------------------------------------------------------


def test_two_spin_products_of_one_mvr_group_yield_one_query(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 5)
    raw = Raw(tmp_path / "data" / "raw")
    add_group(raw, "G1", "train", listings=2)
    give_spin(raw, "G1-0", sid(1))
    give_spin(raw, "G1-1", sid(2))
    run(raw, config)
    rows = spin_queries(config)
    assert len(rows) == 1
    assert rows[0]["query_id"] == query_id_of("spin", "G1") and rows[0]["group_id"] == "G1" and rows[0]["role"] == "measured"
    assert rows[0]["product_id"] in {"G1-0@amazon.com", "G1-1@amazon.com"}


def test_the_listing_that_is_tried_first_gives_the_query_and_the_other_is_not_touched(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 5)
    raw = Raw(tmp_path / "data" / "raw")
    add_group(raw, "G1", "train", listings=2)
    give_spin(raw, "G1-0", sid(1))
    give_spin(raw, "G1-1", sid(2))
    run(raw, config)
    first = spin_product_order(config.seed, "G1", ["G1-0@amazon.com", "G1-1@amazon.com"])[0]
    assert spin_queries(config)[0]["product_id"] == first
    assert not {e for e in exclusions_of(config) if e[0] == "spin_frame"}


def test_two_outside_listings_sharing_a_spin_make_one_turntable_group_and_one_query(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 5)
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "A", sid(7))
    add_spin(raw, "B", sid(7))
    run(raw, config)
    rows = spin_queries(config)
    assert [(r["query_id"], r["group_id"]) for r in rows] == [(query_id_of("spin", f"turntable-{sid(7)}"), f"turntable-{sid(7)}")]


def test_a_spin_id_shared_by_two_mvr_groups_never_gives_a_query_and_its_group_keeps_its_place(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 5)
    raw = Raw(tmp_path / "data" / "raw")
    add_group(raw, "GA", "train", listings=2)
    add_group(raw, "GB", "train", listings=1)
    give_spin(raw, "GA-0", sid(1))  # shared with GB-0: not eligible
    give_spin(raw, "GB-0", sid(1))
    give_spin(raw, "GA-1", sid(2))
    raw.spin_unfetched.add(sid(1))  # fetch downloads no frame of it, so prepare must not look for one
    run(raw, config)
    assert [(r["group_id"], r["product_id"]) for r in spin_queries(config)] == [("GA", "GA-1@amazon.com")]
    assert ("group", "GB", "no_spin_query") in exclusions_of(config)


# --- the cap, the walk and the fetched slice ---------------------------------------------------


def test_the_set_never_exceeds_max_queries_and_stops_reading_when_it_is_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = spin_config(tmp_path, 3, oversample=2.0)  # slice of 6 of the 8 groups
    raw = Raw(tmp_path / "data" / "raw")
    items = [f"S{n}" for n in range(8)]
    for number, item in enumerate(items):
        add_spin(raw, item, sid(number))
    run(raw, config)
    walk = walk_of(config, [single(item) for item in items])
    assert sorted(r["group_id"] for r in spin_queries(config)) == sorted(walk[:3])
    opened: list[str] = []
    real_open = Image.open

    def spy(fp: Any, *args: Any, **kwargs: Any) -> Image.Image:
        opened.append(str(fp))
        return real_open(fp, *args, **kwargs)

    monkeypatch.setattr(prepare.Image, "open", spy)
    run_prepare(config)
    sequences = {single(item): sid(number) for number, item in enumerate(items)}
    assert not [path for path in opened for group in walk[3:] if f"/{sequences[group]}/" in path]


def test_a_13_group_slice_with_5_failures_gives_8_queries_a_warning_and_reads_nothing_outside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    config = spin_config(tmp_path, 10, oversample=1.3)  # ceil(13.0) = 13 groups
    raw = Raw(tmp_path / "data" / "raw")
    items = [f"S{n:02d}" for n in range(20)]
    groups = {item: single(item) for item in items}
    walk = walk_of(config, list(groups.values()))
    in_slice, outside = walk[:13], set(walk[13:])
    failing = {in_slice[n] for n in (1, 3, 4, 8, 11)}
    for number, item in enumerate(items):
        group = groups[item]
        add_spin(raw, item, sid(number), **({f"f{az}": None for az in spin_azimuths(24)} if group in failing else {}))
        if group in outside:
            raw.spin_unfetched.add(sid(number))  # fetch selected no frame of it
    opened: list[str] = []
    real_open = Image.open

    def spy(fp: Any, *args: Any, **kwargs: Any) -> Image.Image:
        opened.append(str(fp))
        return real_open(fp, *args, **kwargs)

    monkeypatch.setattr(prepare.Image, "open", spy)
    with caplog.at_level(logging.WARNING):
        meta = run(raw, config)
    rows = spin_queries(config)
    assert len(rows) == 8
    assert {r["group_id"] for r in rows} == set(in_slice) - failing
    assert meta["spin"] == {"queries": 8, "fetched_slice_exhausted": True, "yaw_method": "metadata"}
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "fetch_oversample" in warnings[0] and "ran out" not in warnings[0]
    outside_sequences = {sid(number) for number, item in enumerate(items) if groups[item] in outside}
    assert not [path for path in opened if any(f"/{spin}/" in path for spin in outside_sequences)]
    assert {e[1] for e in exclusions_of(config) if e[0] == "group"} == failing
    fetched = {obj.dest for obj in select_candidates_for_fetch(raw.root, config).spin_frames}
    assert {r["source_path"] for r in rows} <= fetched


def test_when_the_candidate_groups_run_out_before_the_slice_ends_the_warning_does_not_suggest_a_larger_oversample(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = spin_config(tmp_path, 5, oversample=2.0)  # a slice of 10 over 3 candidate groups
    raw = Raw(tmp_path / "data" / "raw")
    for number in range(3):
        add_spin(raw, f"S{number}", sid(number))
    with caplog.at_level(logging.WARNING):
        meta = run(raw, config)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "ran out" in warnings[0] and "fetch_oversample" not in warnings[0]
    assert meta["spin"]["queries"] == 3


def test_a_slice_that_gives_max_queries_is_not_exhausted_and_does_not_warn(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    config = spin_config(tmp_path, 3, oversample=2.0)
    raw = Raw(tmp_path / "data" / "raw")
    for number in range(6):
        add_spin(raw, f"S{number}", sid(number))
    with caplog.at_level(logging.WARNING):
        meta = run(raw, config)
    assert meta["spin"]["queries"] == 3 and meta["spin"]["fetched_slice_exhausted"] is False
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_validation_split_groups_are_skipped_in_the_walk_and_give_no_spin_query(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 10, oversample=2.0)
    raw = Raw(tmp_path / "data" / "raw")
    for number in range(4):
        add_group(raw, f"V{number}", "val")
        give_spin(raw, f"V{number}-0", sid(number))
        raw.spin_unfetched.add(sid(number))  # fetch skips validation groups: any read would be an error
    for number in range(3):
        add_group(raw, f"T{number}", "train")
        give_spin(raw, f"T{number}-0", sid(10 + number))
    run(raw, config)
    assert sorted(r["group_id"] for r in spin_queries(config)) == ["T0", "T1", "T2"]
    assert all(r["role"] == "measured" for r in spin_queries(config))


# --- frame pick, yaw and the query image ---------------------------------------------------------


@pytest.mark.parametrize("frames", [24, 72])
def test_the_frame_is_inside_the_yaw_window_and_its_yaw_is_five_times_its_index(tmp_path: Path, frames: int) -> None:
    config = spin_config(tmp_path, 10)
    raw = Raw(tmp_path / "data" / "raw")
    for number in range(8):
        add_spin(raw, f"S{number}", sid(number), frames=frames)
    run(raw, config)
    rows = spin_queries(config)
    assert len(rows) == 8
    for row in rows:
        assert 45 <= int(row["yaw_deg"]) <= 135 and int(row["yaw_deg"]) == 5 * int(row["frame_index"])
        assert row["view_id"] == row["env_map"] == ""
    assert len({row["frame_index"] for row in rows}) > 1  # a seeded pick, not always the same frame


def test_the_first_frame_of_the_seeded_order_is_the_query_frame(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "S0", sid(0))
    run(raw, config)
    expected = spin_frame_order(config.seed, "S0@amazon.com", window_frames(sid(0)))[0]
    row = spin_queries(config)[0]
    assert int(row["frame_index"]) == expected.frame_index
    assert row["source_path"] == f"spins/original/{spin_frame_path(sid(0), expected.frame_index)}"


def test_the_query_image_is_materialised_once_and_matches_its_recorded_sha512(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "S0", sid(0), **{f"f{az}": pattern(2000 + az, (1600, 1200)) for az in spin_azimuths(24)})
    run(raw, config)
    row = spin_queries(config)[0]
    data = (prepared_dir(config) / row["query_path"]).read_bytes()
    assert row["query_path"] == f"queries/spin/{query_id_of('spin', single('S0'))}.jpg"
    assert hashlib.sha512(data).hexdigest() == row["sha512"] and len(data) == int(row["bytes"])
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "JPEG" and image.size == (768, 576) == (int(row["width"]), int(row["height"]))
        assert not image.getexif()


# --- leakage check (pHash) and invalid frames ----------------------------------------------------


def test_a_frame_rejected_by_phash_is_replaced_by_the_next_frame_of_the_seeded_order(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    order = spin_frame_order(config.seed, "S0@amazon.com", window_frames(sid(0)))
    add_spin(raw, "S0", sid(0), leaky=(order[0].frame_index, order[1].frame_index))
    run(raw, config)
    row = spin_queries(config)[0]
    assert int(row["frame_index"]) == order[2].frame_index
    rejected = {e for e in exclusions_of(config) if e[0] == "spin_frame"}
    assert rejected == {("spin_frame", f"S0@amazon.com:{frame.frame_index}", "phash_match") for frame in order[:2]}


def test_the_group_is_dropped_only_when_every_frame_of_its_only_product_is_rejected(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    frames = window_frames(sid(0))
    add_spin(raw, "S0", sid(0), leaky=tuple(f.frame_index for f in frames))
    add_spin(raw, "S1", sid(1))
    run(raw, config)
    assert [r["group_id"] for r in spin_queries(config)] == [single("S1")]
    excluded = exclusions_of(config)
    assert {e for e in excluded if e[0] == "spin_frame"} == {
        ("spin_frame", f"S0@amazon.com:{f.frame_index}", "phash_match") for f in frames
    }
    assert ("group", single("S0"), "no_spin_query") in excluded


def test_one_clean_frame_keeps_the_group(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    frames = window_frames(sid(0))
    kept = spin_frame_order(config.seed, "S0@amazon.com", frames)[-1]  # tried last
    add_spin(raw, "S0", sid(0), leaky=tuple(f.frame_index for f in frames if f != kept))
    run(raw, config)
    assert [int(r["frame_index"]) for r in spin_queries(config)] == [kept.frame_index]
    assert len({e for e in exclusions_of(config) if e[0] == "spin_frame"}) == len(frames) - 1
    assert not {e for e in exclusions_of(config) if e[0] == "group"}


def test_when_every_frame_of_a_product_is_rejected_the_groups_other_product_is_tried(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_group(raw, "G1", "train", listings=2)
    give_spin(raw, "G1-0", sid(1))
    give_spin(raw, "G1-1", sid(2))
    first, other = spin_product_order(config.seed, "G1", ["G1-0@amazon.com", "G1-1@amazon.com"])
    item = first.split("@")[0]
    row = next(r for r in raw.listings if r["item_id"] == item)
    frames = window_frames(str(row["spin_id"]))
    raw.spin_frames[str(row["spin_id"])] = frame_data(24, leaky=tuple(f.frame_index for f in frames))
    run(raw, config)
    assert [(r["group_id"], r["product_id"]) for r in spin_queries(config)] == [("G1", other)]
    assert {e for e in exclusions_of(config) if e[0] == "spin_frame"} == {
        ("spin_frame", f"{first}:{f.frame_index}", "phash_match") for f in frames
    }


def test_a_frame_is_compared_with_every_catalog_image_of_its_product(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    frames = window_frames(sid(0))
    add_spin(raw, "S0", sid(0), leaky=())
    raw.add_small("img-S0-2", pattern(77, SMALL))  # a second catalog image
    next(r for r in raw.listings if r["item_id"] == "S0")["other_image_id"] = ["img-S0-2"]
    raw.spin_frames[sid(0)] = frame_data(24, leaky=(), catalog_seed=77) | {f.frame_index: pattern(77, BIG) for f in frames}
    run(raw, config)
    assert spin_queries(config) == []  # every frame matches the second image
    assert len({e for e in exclusions_of(config) if e[0] == "spin_frame"}) == len(frames)


def test_absent_and_invalid_frames_are_handled_like_a_phash_rejection(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    order = spin_frame_order(config.seed, "S0@amazon.com", window_frames(sid(0)))
    bad = {
        f"f{order[0].frame_index}": None,  # absent in the bucket listing
        f"f{order[1].frame_index}": b"not an image",
        f"f{order[2].frame_index}": image_bytes((16, 16)),  # shorter side under min_image_side
    }
    add_spin(raw, "S0", sid(0), **bad)
    run(raw, config)
    assert int(spin_queries(config)[0]["frame_index"]) == order[3].frame_index
    assert {e for e in exclusions_of(config) if e[0] == "spin_frame"} == {
        ("spin_frame", f"S0@amazon.com:{order[0].frame_index}", "absent"),
        ("spin_frame", f"S0@amazon.com:{order[1].frame_index}", "invalid"),
        ("spin_frame", f"S0@amazon.com:{order[2].frame_index}", "invalid"),
    }


def phash_of(data: bytes, *, normalise: bool) -> Any:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return imagehash.phash(normalise_to_rgb(image) if normalise else image.convert("RGB"), hash_size=8, highfreq_factor=4)


def run_with_every_window_frame(tmp_path: Path, catalog: bytes, frame: bytes) -> tuple[Config, Raw]:
    """One spin product whose catalog image is ``catalog`` and whose every in-window frame is ``frame``."""
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "S0", sid(0), **{f"f{f.frame_index}": frame for f in window_frames(sid(0))})
    raw.add_small("img-S0", catalog)
    run(raw, config)
    return config, raw


def test_a_transparent_frame_is_composited_onto_white_before_the_hash(tmp_path: Path) -> None:
    patch = Image.open(io.BytesIO(pattern(3, (32, 48)))).convert("RGB")
    frame = Image.new("RGBA", BIG, (0, 0, 0, 0))  # transparent: black once converted without compositing
    frame.paste(patch, (48, 24))
    frame_png = io.BytesIO()
    frame.save(frame_png, format="PNG")
    catalog = Image.new("RGB", SMALL, (255, 255, 255))  # the same patch at half size, on white
    catalog.paste(patch.resize((16, 24)), (24, 12))
    catalog_jpeg = io.BytesIO()
    catalog.save(catalog_jpeg, format="JPEG", quality=95)
    close = phash_of(frame_png.getvalue(), normalise=True) - phash_of(catalog_jpeg.getvalue(), normalise=True)
    far = phash_of(frame_png.getvalue(), normalise=False) - phash_of(catalog_jpeg.getvalue(), normalise=False)
    assert close <= 8 < far  # the fixture separates compositing from a plain convert
    config, _ = run_with_every_window_frame(tmp_path, catalog_jpeg.getvalue(), frame_png.getvalue())
    assert spin_queries(config) == []
    assert {e[2] for e in exclusions_of(config) if e[0] == "spin_frame"} == {"phash_match"}


@pytest.mark.parametrize(("orientation", "undo"), [(3, Image.Transpose.ROTATE_180), (6, Image.Transpose.ROTATE_90), (8, Image.Transpose.ROTATE_270)])
def test_a_frame_stored_rotated_with_an_exif_orientation_is_hashed_upright(
    tmp_path: Path, orientation: int, undo: Image.Transpose
) -> None:
    upright = Image.open(io.BytesIO(pattern(4, BIG))).convert("RGB")
    exif = Image.Exif()
    exif[274] = orientation
    stored = io.BytesIO()
    upright.transpose(undo).save(stored, format="JPEG", quality=95, exif=exif)  # displays as ``upright``
    catalog = pattern(4, SMALL)
    close = phash_of(stored.getvalue(), normalise=True) - phash_of(catalog, normalise=True)
    far = phash_of(stored.getvalue(), normalise=False) - phash_of(catalog, normalise=False)
    assert close <= 8 < far
    config, _ = run_with_every_window_frame(tmp_path, catalog, stored.getvalue())
    assert spin_queries(config) == []


def test_the_threshold_is_inclusive_and_the_hash_is_the_documented_phash(tmp_path: Path) -> None:
    frame, catalog = pattern(5, BIG), pattern(0, SMALL)
    distance = int(phash_of(frame, normalise=True) - phash_of(catalog, normalise=True))
    assert distance > 8  # an unrelated frame under the default threshold
    for threshold, kept in ((distance, 0), (distance - 1, 1)):
        root = tmp_path / str(threshold)
        config = make_config(root, spin={"max_queries": 3, "phash_max_distance": threshold})
        raw = Raw(root / "data" / "raw")
        add_spin(raw, "S0", sid(0), **{f"f{f.frame_index}": frame for f in window_frames(sid(0))})
        run(raw, config)
        assert len(spin_queries(config)) == kept, threshold


# --- fetch manifest -------------------------------------------------------------------------------


def test_a_frame_without_a_manifest_row_is_an_error(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "S0", sid(0))
    raw.spin_unfetched.add(sid(0))  # inside the slice, but fetch never selected it
    with pytest.raises(PrepareError, match=r"spins/original/.*fetch_manifest\.csv"):
        run(raw, config)


def test_a_frame_listed_ok_but_missing_from_raw_is_an_error(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "S0", sid(0))
    raw.write()
    for path in (raw.root / "spins" / "original").rglob("*.jpg"):
        path.unlink()
    with pytest.raises(PrepareError, match="missing"):
        run_prepare(config)


def test_a_listing_whose_spin_id_is_not_in_the_metadata_is_an_error(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "S0", sid(0))
    add_spin(raw, "S1", sid(1))
    raw.write()
    next(r for r in raw.listings if r["item_id"] == "S0")["spin_id"] = sid(9)
    raw.write()
    with pytest.raises(PrepareError, match=sid(9)):
        run_prepare(config)


# --- galleries ------------------------------------------------------------------------------------


def test_small_spin_holds_every_spin_query_group_and_the_mvr_warmup_groups(tmp_path: Path) -> None:
    config = reserved_config(tmp_path, 2, 2, 0, spin={"max_queries": 10, "fetch_oversample": 2.0})
    raw = Raw(tmp_path / "data" / "raw")
    for number in range(8):
        add_group(raw, f"V{number}", "val", listings=2)
    for number in range(3):
        add_group(raw, f"T{number}", "train", listings=2)
    add_group(raw, "T3", "train")  # an MVR query group with no spin sequence
    for number in range(3):
        give_spin(raw, f"T{number}-0", sid(number))
    add_spin(raw, "S0", sid(10))
    run(raw, config)
    mvr_queries = read_csv(prepared_dir(config) / "queries_mvr.csv")
    warmup = {q["group_id"] for q in mvr_queries if q["role"] == "warmup"}
    smoke = {q["group_id"] for q in mvr_queries if q["role"] == "smoke"}
    assert len(warmup) == 2 and len(smoke) == 2
    spin_groups = {r["group_id"] for r in spin_queries(config)}
    assert spin_groups == {"T0", "T1", "T2", single("S0")}
    in_small_spin = {p["group_id"] for p in read_products(config) if "small-spin" in p["small_galleries"]}
    assert in_small_spin == spin_groups | warmup
    assert smoke.isdisjoint(in_small_spin)
    in_small_mvr = {p["group_id"] for p in read_products(config) if "small-mvr" in p["small_galleries"]}
    assert in_small_mvr == {q["group_id"] for q in mvr_queries} and "T3" in in_small_mvr
    every = {p["product_id"] for p in read_products(config) if p["group_id"] in spin_groups | warmup}
    assert every == {p["product_id"] for p in read_products(config) if "small-spin" in p["small_galleries"]}  # all listings of a group
    assert [p["small_galleries"] for p in read_products(config) if p["group_id"] == "T0"] == [["small-mvr", "small-spin"]] * 2


def test_a_spin_query_group_that_is_not_an_mvr_query_group_is_only_in_small_spin(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "S0", sid(0))
    run(raw, config)
    assert [p["small_galleries"] for p in read_products(config)] == [["small-spin"]]


# --- max_queries = 0 ------------------------------------------------------------------------------


def test_max_queries_zero_writes_no_spin_files_and_lists_no_small_spin(tmp_path: Path) -> None:
    config = reserved_config(tmp_path, 2, 2, 0)  # spin off
    assert config.dataset.spin.max_queries == 0
    raw = Raw(tmp_path / "data" / "raw")
    for number in range(6):
        add_group(raw, f"V{number}", "val")
    add_group(raw, "T0", "train")
    add_spin(raw, "S0", sid(0))
    raw.write()
    (raw.root / "spins" / "metadata" / "spins.csv.gz").unlink()  # not read, not checksummed
    meta = dict(run_prepare(config))
    prepared = prepared_dir(config)
    assert not (prepared / "queries_spin.csv").exists() and not (prepared / "queries" / "spin").exists()
    assert all("small-spin" not in p["small_galleries"] for p in read_products(config))  # warm-up groups included
    assert meta["spin"] is None and "spins.csv.gz" not in meta["source_checksums"]
    assert (prepared / "queries_mvr.csv").is_file()
    assert json.loads((prepared / "prepare_meta.json").read_text(encoding="utf-8")) == json.loads(json.dumps(meta))


def test_turning_the_spin_set_off_removes_what_an_earlier_run_wrote(tmp_path: Path) -> None:
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "S0", sid(0))
    on = spin_config(tmp_path, 3)
    run(raw, on)
    assert (prepared_dir(on) / "queries_spin.csv").is_file() and (prepared_dir(on) / "queries" / "spin").is_dir()
    run_prepare(make_config(tmp_path))
    assert not (prepared_dir(on) / "queries_spin.csv").exists() and not (prepared_dir(on) / "queries" / "spin").exists()


def test_a_smaller_spin_set_leaves_no_stale_query_images(tmp_path: Path) -> None:
    raw = Raw(tmp_path / "data" / "raw")
    for number in range(4):
        add_spin(raw, f"S{number}", sid(number))
    big = spin_config(tmp_path, 4)
    run(raw, big)
    assert len(list((prepared_dir(big) / "queries" / "spin").iterdir())) == 4
    small = spin_config(tmp_path, 2)
    run_prepare(small)
    assert len(list((prepared_dir(small) / "queries" / "spin").iterdir())) == 2 == len(spin_queries(small))


# --- outputs --------------------------------------------------------------------------------------


def test_the_spin_metadata_checksum_is_in_source_checksums_when_the_set_is_on(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "S0", sid(0))
    meta = run(raw, config)
    digest = hashlib.sha256((raw.root / "spins" / "metadata" / "spins.csv.gz").read_bytes()).hexdigest()
    assert meta["source_checksums"]["spins.csv.gz"] == digest
    assert read_spin_index(raw.root / "spins" / "metadata" / "spins.csv.gz")[sid(0)]


def test_a_missing_spin_metadata_file_is_a_prepare_error_when_the_set_is_on(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_spin(raw, "S0", sid(0))
    raw.write()
    (raw.root / "spins" / "metadata" / "spins.csv.gz").unlink()
    with pytest.raises(PrepareError, match=r"spins\.csv\.gz is missing"):
        run_prepare(config)


def test_prepare_with_the_spin_set_is_byte_identical_on_a_rerun_and_records_the_yaw_method(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 5)
    raw = Raw(tmp_path / "data" / "raw")
    add_group(raw, "T0", "train", listings=2)
    give_spin(raw, "T0-0", sid(1))
    give_spin(raw, "T0-1", sid(2))
    for number in range(4):
        add_spin(raw, f"S{number}", sid(10 + number), leaky=(12,))
    meta = run(raw, config)
    first = snapshot(prepared_dir(config))
    run_prepare(config)
    assert snapshot(prepared_dir(config)) == first
    assert meta["spin"] == {"queries": 5, "fetched_slice_exhausted": False, "yaw_method": "metadata"}
    assert "queries_spin.csv" in first and any(name.startswith("queries/spin/") for name in first)
    assert meta["counts"]["excluded"]["spin_frame"] == sum(1 for e in exclusions_of(config) if e[0] == "spin_frame")


def test_query_rows_have_the_documented_columns_and_are_sorted_by_query_id(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 6)
    raw = Raw(tmp_path / "data" / "raw")
    for number in range(5):
        add_spin(raw, f"S{number}", sid(number))
    run(raw, config)
    rows = spin_queries(config)
    assert list(rows[0]) == [
        "query_id", "group_id", "product_id", "role", "source_path", "view_id", "env_map", "frame_index", "yaw_deg",
        "query_path", "width", "height", "bytes", "sha512",
    ]  # fmt: skip
    assert [r["query_id"] for r in rows] == sorted(r["query_id"] for r in rows)
    assert {r["query_id"] for r in rows} == {query_id_of("spin", single(f"S{n}")) for n in range(5)}


def test_a_group_dropped_from_both_sets_has_two_exclusion_rows_and_counts_twice(tmp_path: Path) -> None:
    config = spin_config(tmp_path, 3)
    raw = Raw(tmp_path / "data" / "raw")
    add_group(raw, "G1", "train")
    give_spin(raw, "G1-0", sid(1), leaky=tuple(f.frame_index for f in window_frames(sid(1))))
    for key in list(raw.renders):
        raw.renders[key] = None  # no render: dropped from the MVR set
    meta = run(raw, config)
    assert {e for e in exclusions_of(config) if e[0] == "group"} == {
        ("group", "G1", "no_query_listing"), ("group", "G1", "no_spin_query"),
    }  # fmt: skip
    assert meta["counts"]["excluded"]["group"] == 2
