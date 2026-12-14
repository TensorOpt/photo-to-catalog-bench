"""The shared spin rules of ``datasets/abo.py``: yaw, the walk and the slice, eligibility and the seeded orders
(DESIGN.md §3.4, §9.4)."""

from __future__ import annotations

import dataclasses
import gzip
import math
from pathlib import Path

import pytest

from benchmark.common.determinism import derive_rng
from benchmark.config import SpinConfig, load_config
from benchmark.datasets import abo
from benchmark.datasets.abo import (
    AboDataError,
    Listing,
    SpinFrame,
    assign_groups,
    fetched_spin_slice,
    frames_in_yaw_window,
    read_spin_index,
    spin_candidates,
    spin_frame_order,
    spin_group_order,
    spin_product_frames,
    spin_product_order,
    spin_walk,
    spin_yaw_deg,
)
from tests.fixture_files import FIXTURE_CONFIG
from tests.unit.datasets.prepare_raw import spin_azimuths, spin_frame_path

SPIN = load_config(FIXTURE_CONFIG).dataset.spin


def sequence(spin_id: str, frames: int) -> tuple[SpinFrame, ...]:
    return tuple(SpinFrame(spin_id, az, f"{spin_id}_{az}", spin_frame_path(spin_id, az)) for az in spin_azimuths(frames))


def listing(item: str, images: tuple[str, ...], spin: str | None) -> Listing:
    return Listing(f"{item}@d", item, "d", f"name {item}", images, None, spin, None)


# --- yaw ----------------------------------------------------------------------------------------


def test_frame_6_of_24_has_yaw_90(tmp_path: Path) -> None:
    # A 24-frame sequence uses the azimuth indices 0, 3, ..., 69 (docs/data-notes.md item 5), so its frame 6 is
    # azimuth 18 and 5 x 18 = 90 degrees; read through the metadata reader, as prepare does.
    rows = ["spin_id,azimuth,image_id,height,width,path"]
    rows += [f"s24,{az},s24_{az},48,64,{spin_frame_path('s24', az)}" for az in spin_azimuths(24)]
    path = tmp_path / "spins.csv.gz"
    path.write_bytes(gzip.compress(("\n".join(rows) + "\n").encode()))
    frames = read_spin_index(path)["s24"]
    assert len(frames) == 24
    assert frames[6].frame_index == 18
    assert spin_yaw_deg(frames[6]) == 90


def test_yaw_is_five_degrees_per_azimuth_index_in_both_sequence_lengths() -> None:
    assert [spin_yaw_deg(frame) for frame in sequence("a", 72)[:4]] == [0, 5, 10, 15]
    assert [spin_yaw_deg(frame) for frame in sequence("b", 24)[:4]] == [0, 15, 30, 45]
    assert spin_yaw_deg(sequence("c", 72)[18]) == spin_yaw_deg(sequence("c", 24)[6]) == 90


def test_the_yaw_window_is_inclusive_and_one_sided() -> None:
    assert [spin_yaw_deg(f) for f in frames_in_yaw_window(sequence("a", 24), SPIN)] == [45, 60, 75, 90, 105, 120, 135]
    assert [f.frame_index for f in frames_in_yaw_window(sequence("b", 72), SPIN)] == list(range(9, 28))
    narrow = dataclasses.replace(SPIN, yaw_min_deg=46, yaw_max_deg=134)
    assert [spin_yaw_deg(f) for f in frames_in_yaw_window(sequence("a", 24), narrow)] == [60, 75, 90, 105, 120]
    assert frames_in_yaw_window((), SPIN) == ()


# --- eligibility ---------------------------------------------------------------------------------


def test_a_spin_id_shared_by_listings_of_two_mvr_groups_is_not_eligible() -> None:
    image_group = {"a": "G1", "b": "G2", "c": "G1", "d": "G1"}
    listings = [
        listing("L1", ("a",), "shared"), listing("L2", ("b",), "shared"),  # two groups
        listing("L3", ("c",), "twice"), listing("L4", ("d",), "twice"),  # one group, two listings
        listing("L5", ("z",), "shared"),  # outside every group
        listing("L6", ("a",), None),
    ]  # fmt: skip
    assert assign_groups(listings, image_group).shared_spin_ids == {"shared"}
    assert assign_groups([], image_group).shared_spin_ids == frozenset()


def test_spin_candidates_hold_the_walk_the_slice_the_eligible_products_and_the_blocked_spin_ids() -> None:
    image_group = {"a": "G1", "b": "G2", "c": "G1", "d": "G3", "v": "GV"}
    listings = [
        listing("L1", ("a",), "shared"), listing("L2", ("b",), "shared"),  # shared by G1 and G2: blocked
        listing("L3", ("c",), "own"), listing("L4", ("d",), "other"),
        listing("L5", ("z",), "own"),  # outside every group, joins G1 through ``own``
        listing("L6", ("v",), "val"),  # a validation-split group: drawn, then skipped
        listing("L7", ("a",), None),  # no spin_id: not a spin product
    ]  # fmt: skip
    assignment = assign_groups(listings, image_group)
    spin = dataclasses.replace(SPIN, max_queries=2, fetch_oversample=1.0)
    result = spin_candidates(5, spin, listings, assignment, {"GV"})
    assert result.blocked == {"shared"} == assignment.shared_spin_ids
    assert result.eligible == {"G1": ("L3@d", "L5@d"), "G2": (), "G3": ("L4@d",), "GV": ("L6@d",)}
    assert sorted(result.walk) == ["G1", "G2", "G3"]  # the groups of every spin listing, validation groups skipped
    assert result.walk == tuple(spin_walk(5, ["G1", "G2", "G3", "GV"], {"GV"}))
    assert result.fetched == result.walk[:2] == tuple(fetched_spin_slice(result.walk, spin))


def test_spin_product_frames_are_the_yaw_window_of_the_product_and_an_unlisted_spin_id_is_a_data_error() -> None:
    index = {"s": sequence("s", 24)}
    frames = spin_product_frames(index, listing("L1", ("a",), "s"), SPIN)
    assert frames and frames == frames_in_yaw_window(index["s"], SPIN)
    with pytest.raises(AboDataError, match=r"L2@d has spin_id t, which spins\.csv\.gz does not list"):
        spin_product_frames(index, listing("L2", ("a",), "t"), SPIN)


# --- the walk, the slice and the seeded orders ---------------------------------------------------


def test_the_walk_draws_over_every_group_and_then_skips_validation_groups() -> None:
    groups = [f"g{n:02d}" for n in range(30)]
    validation = {"g03", "g07", "g11", "g20"}
    walk = spin_walk(5, reversed(groups), validation)
    assert walk == [g for g in spin_group_order(5, groups) if g not in validation]
    assert len(walk) == 26
    # the draw includes the skipped groups: dropping them before the draw gives another order
    assert walk != spin_group_order(5, [g for g in groups if g not in validation])


def test_the_slice_is_the_first_ceil_oversample_times_max_queries_groups_of_the_walk() -> None:
    walk = [f"g{n}" for n in range(40)]
    spin = dataclasses.replace(SPIN, max_queries=10, fetch_oversample=1.3)
    assert fetched_spin_slice(walk, spin) == walk[:13]
    spin = dataclasses.replace(SPIN, max_queries=3, fetch_oversample=1.5)
    assert fetched_spin_slice(walk, spin) == walk[: math.ceil(4.5)]
    assert fetched_spin_slice(walk[:2], spin) == walk[:2]


def test_the_product_and_frame_orders_are_seeded_permutations_independent_of_input_order() -> None:
    products = [f"P{n}@d" for n in range(8)]
    order = spin_product_order(3, "G1", reversed(products))
    assert sorted(order) == products and order == spin_product_order(3, "G1", products)
    assert order != spin_product_order(3, "G2", products)
    assert order != spin_product_order(4, "G1", products)
    frames = sequence("s", 72)[9:28]
    shuffled = spin_frame_order(3, "P1@d", reversed(frames))
    assert sorted(f.frame_index for f in shuffled) == [f.frame_index for f in frames]
    assert shuffled == spin_frame_order(3, "P1@d", frames)
    assert shuffled != frames  # 19 frames: the identity order is (practically) impossible
    assert spin_product_order(3, "G1", []) == [] and spin_frame_order(3, "P", []) == []


def test_the_spin_orders_draw_from_their_documented_labels() -> None:
    products = [f"P{n:02d}@d" for n in range(30)]
    expected = derive_rng(5, "spin_product_order", "G1").permutation(30)
    assert spin_product_order(5, "G1", products) == [products[int(i)] for i in expected]
    frames = sequence("s", 72)[:30]
    expected = derive_rng(5, "spin_frame_order", "P1@d").permutation(30)
    assert spin_frame_order(5, "P1@d", frames) == [frames[int(i)] for i in expected]


def test_every_seeded_pick_has_its_own_purpose_label() -> None:
    labels = [
        abo.RENDER_PURPOSE, abo.SPIN_GROUP_ORDER_PURPOSE, abo.MVR_LISTING_ORDER_PURPOSE, abo.RESERVED_GROUPS_PURPOSE,
        abo.SPIN_PRODUCT_ORDER_PURPOSE, abo.SPIN_FRAME_ORDER_PURPOSE,
    ]  # fmt: skip
    assert len(set(labels)) == len(labels)


def test_spin_config_type_is_the_one_the_helpers_take() -> None:
    assert isinstance(SPIN, SpinConfig)
