"""Catalog parsing, relevance groups and the fetch selection (DESIGN.md §3.1 to §3.5, §9.4)."""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import random
from pathlib import Path

import pytest

from benchmark.common.determinism import derive_rng
from benchmark.config import Config, load_config
from benchmark.datasets.abo import (
    REASON_NO_ENGLISH_ITEM_NAME,
    REASON_NO_VALID_IMAGE,
    REASON_TWO_MVR_GROUPS,
    FetchSelection,
    Listing,
    MvrData,
    RenderRef,
    SmallImages,
    assign_groups,
    draw_reserved_groups,
    english_tag,
    gallery_exclusion,
    image_is_valid,
    listing_renders,
    mvr_listing_order,
    pick_render,
    read_image_index,
    read_listings,
    read_mvr,
    read_spin_index,
    select_candidates_for_fetch,
    spin_group_order,
)
from benchmark.datasets.layout import SMALL_IMAGE_ROOT
from tests.fixture_files import FIXTURE_CONFIG
from tests.unit.datasets.world import (
    IMAGE_GROUPS,
    LISTINGS,
    World,
    image_path,
    jpeg_bytes,
    render_rel_path,
    spin_id,
    spin_path,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PREFERENCE = ("en_US",)


def ref(group: str, model: str, env: int, view: int) -> RenderRef:
    return RenderRef(group, model, env, view, render_rel_path(model, env, view))


def make_config(tmp_path: Path, *, max_queries: int = 3, oversample: float = 1.5, small: str = "small", full: str = "small") -> Config:
    base = load_config(FIXTURE_CONFIG)
    spin = dataclasses.replace(base.dataset.spin, max_queries=max_queries, fetch_oversample=oversample)
    dataset = dataclasses.replace(base.dataset, spin=spin)
    defaults = dataclasses.replace(
        base.defaults, catalog_images=dataclasses.replace(base.defaults.catalog_images, small=small, full=full)
    )
    paths = dataclasses.replace(base.paths, data_dir=tmp_path / "data")
    return dataclasses.replace(base, dataset=dataset, defaults=defaults, paths=paths)


@pytest.fixture(scope="module")
def world() -> World:
    return World.build()


@pytest.fixture
def raw(tmp_path: Path, world: World) -> Path:
    raw_dir = tmp_path / "data" / "raw"
    world.write_raw(raw_dir)
    return raw_dir


# --- language rule ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (["de_DE", "en_US", "en_CA"], "en_US"),
        (["en_IN", "en_GB", "fr_FR"], "en_GB"),  # alphabetically first en_*
        (["en", "en_IN"], "en_IN"),  # a bare en ranks after every en_*
        (["en", "de_DE"], "en"),
        (["de_DE", "fr_FR"], None),
        ([], None),
        (["EN_US"], None),  # tags are not case-folded
    ],
)
def test_english_tag_follows_the_language_rule(tags: list[str], expected: str | None) -> None:
    assert english_tag(tags, PREFERENCE) == expected


def test_english_tag_honours_the_configured_preference_order() -> None:
    assert english_tag(["en_US", "en_GB"], ("en_GB", "en_US")) == "en_GB"


def test_read_listings_builds_product_ids_names_and_images(raw: Path) -> None:
    listings = {item.product_id: item for item in read_listings(raw / "listings" / "metadata", PREFERENCE)}
    assert len(listings) == len(LISTINGS)
    first = listings["A1@amazon.com"]
    assert first.english_name == "Chair A1"  # en_US wins over en_CA
    assert first.image_ids == ("i_a1", "i_a2") and first.model_id == "M1" and first.spin_id is None
    assert listings["A2@amazon.com"].english_name is None
    assert listings["A3@amazon.com"].spin_id == spin_id("b")


def test_read_listings_keeps_the_same_item_id_in_two_domains_apart(tmp_path: Path) -> None:
    rows = [
        {"item_id": "X", "domain_name": "amazon.ca", "item_name": [{"language_tag": "en_CA", "value": "n"}]},
        {"item_id": "X", "domain_name": "amazon.nl", "item_name": [{"language_tag": "nl_NL", "value": "m"}]},
    ]
    directory = tmp_path / "m"
    directory.mkdir()
    (directory / "listings_0.json.gz").write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    got = {item.product_id: item.english_name for item in read_listings(directory, PREFERENCE)}
    assert got == {"X@amazon.ca": "n", "X@amazon.nl": None}


def test_read_listings_treats_a_blank_english_name_as_missing_and_dedups_images(tmp_path: Path) -> None:
    rows = [{
        "item_id": "Y", "domain_name": "d", "item_name": [{"language_tag": "en_US", "value": "   "}],
        "main_image_id": "m1", "other_image_id": ["m1", "o1"],
    }]  # fmt: skip
    directory = tmp_path / "m"
    directory.mkdir()
    (directory / "listings_0.json.gz").write_bytes(gzip.compress((json.dumps(rows[0]) + "\n").encode()))
    (item,) = read_listings(directory, PREFERENCE)
    assert item.english_name is None and item.image_ids == ("m1", "o1")


# --- abo-mvr.csv.xz, images.csv.gz, spins.csv.gz ----------------------------------------------


def test_read_mvr_groups_images_validation_and_renders(raw: Path) -> None:
    mvr = read_mvr(raw / "benchmarks" / "abo-mvr.csv.xz")
    assert mvr.image_group == {image: group for image, (group, _split) in IMAGE_GROUPS.items()}
    assert mvr.validation_groups == frozenset({"G2"})  # val-query and val-target rows
    assert mvr.test_groups == frozenset({"G3"})  # test-query and test-target rows; the other groups are train
    assert mvr.renders[("G1", "M1")] == (ref("G1", "M1", 0, 1), ref("G1", "M1", 0, 2), ref("G1", "M1", 1, 3))
    # the path root (train/ or test/) does not follow the split label and plays no part
    assert mvr.renders[("G3", "M5")] == (ref("G3", "M5", 0, 8), ref("G3", "M5", 2, 7))


def test_render_ref_names_the_archive_member_and_the_raw_path() -> None:
    render = ref("G1", "M1", 1, 3)
    assert render.member_name == "abo-benchmark-material/M1/render/1/render_3.jpg"
    assert render.dest == "renders/M1/1/render_3.jpg"


def test_a_zero_padded_render_path_keeps_its_spelling_and_its_integers_only_sort(tmp_path: Path) -> None:
    import lzma

    rows = ["split_set,class_id,group_id,image_id,image_type,path,meta"]
    for path in ("train/M1/render/00/render_10.jpg", "train/M1/render/00/render_05.jpg", "test/M1/render/01/render_02.jpg"):
        rows.append(f"train,1,G1,x,render,{path},m")
    rows.append("train,1,G1,x,render,train/M1/render/00/render_5.jpg,m")  # a second spelling of view 5: the smaller string wins
    mvr_path = tmp_path / "abo-mvr.csv.xz"
    mvr_path.write_bytes(lzma.compress(("\n".join(rows) + "\n").encode()))
    refs = read_mvr(mvr_path).renders[("G1", "M1")]
    assert [(r.env_map, r.view_id) for r in refs] == [(0, 5), (0, 10), (1, 2)]  # sorted by the integers
    assert [r.member_name for r in refs] == [
        "abo-benchmark-material/M1/render/00/render_05.jpg",
        "abo-benchmark-material/M1/render/00/render_10.jpg",
        "abo-benchmark-material/M1/render/01/render_02.jpg",
    ]  # as written; the root (train/ or test/) is dropped
    assert refs[0].dest == "renders/M1/00/render_05.jpg"


def test_two_spellings_of_one_view_give_the_same_result_in_either_row_order(tmp_path: Path) -> None:
    import lzma

    paths = ("train/M1/render/00/render_5.jpg", "train/M1/render/00/render_05.jpg")
    for order in (paths, paths[::-1]):
        rows = ["split_set,class_id,group_id,image_id,image_type,path,meta"]
        rows += [f"train,1,G1,x,render,{path},m" for path in order]
        mvr_path = tmp_path / "abo-mvr.csv.xz"
        mvr_path.write_bytes(lzma.compress(("\n".join(rows) + "\n").encode()))
        refs = read_mvr(mvr_path).renders[("G1", "M1")]
        assert [r.rel_path for r in refs] == ["M1/render/00/render_05.jpg"]  # the smaller string, not the first row


def test_read_mvr_rejects_an_unknown_split_label(tmp_path: Path) -> None:
    import lzma

    path = tmp_path / "mvr.csv.xz"
    path.write_bytes(lzma.compress(b"split_set,class_id,group_id,image_id,image_type,path,meta\nbogus,0,G1,i,image,p,m\n"))
    with pytest.raises(ValueError, match="split_set"):
        read_mvr(path)


def test_read_image_index_and_spin_index(raw: Path) -> None:
    index = read_image_index(raw / "images" / "metadata" / "images.csv.gz")
    assert index["i_a1"] == image_path("i_a1")
    spins = read_spin_index(raw / "spins" / "metadata" / "spins.csv.gz")
    frames = spins[spin_id("b")]
    assert [f.frame_index for f in frames] == list(range(72))  # sorted by frame index
    assert frames[9].path == spin_path(spin_id("b"), 9)


# --- image validity --------------------------------------------------------------------------


def test_image_validity_needs_a_decodable_file_with_a_long_enough_short_side(tmp_path: Path) -> None:
    good, narrow, corrupt = tmp_path / "g.jpg", tmp_path / "n.jpg", tmp_path / "c.jpg"
    good.write_bytes(jpeg_bytes(64, 48))
    narrow.write_bytes(jpeg_bytes(300, 31))
    corrupt.write_bytes(b"\xff\xd8\xff\xe0 truncated")
    assert image_is_valid(good, 32)
    assert not image_is_valid(narrow, 32)
    assert not image_is_valid(corrupt, 32)
    assert not image_is_valid(tmp_path / "missing.jpg", 32)
    assert image_is_valid(narrow, 31)  # the limit itself is valid


def test_image_validity_decodes_the_pixels_not_only_the_header(tmp_path: Path) -> None:
    blob = jpeg_bytes(256, 256)
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(blob[: len(blob) // 2])  # header intact, pixel data cut short
    assert not image_is_valid(cut, 32)


# --- relevance groups (3.5) ------------------------------------------------------------------


def listing(item: str, images: tuple[str, ...], spin: str | None = None) -> Listing:
    return Listing(f"{item}@d", item, "d", f"name {item}", images, None, spin, None)


def test_groups_follow_the_mvr_group_of_the_images_else_turntable_else_single() -> None:
    image_group = {"a1": "G1", "a2": "G1", "b1": "G2"}
    listings = [
        listing("L1", ("a1", "a2")),
        listing("L2", ("b1",), spin="s1"),
        listing("L3", ("z1",), spin="s1"),  # outside MVR groups, shares s1 with an MVR listing: joins G2
        listing("L4", ("z2",), spin="s2"),
        listing("L5", ("z3",), spin="s2"),  # two outside listings share s2: turntable-s2
        listing("L6", ("z4",), spin="s3"),  # lone spin listing: single
        listing("L7", ("z5",)),
    ]
    result = assign_groups(listings, image_group)
    assert result.group_of == {
        "L1@d": "G1", "L2@d": "G2", "L3@d": "G2", "L4@d": "turntable-s2", "L5@d": "turntable-s2",
        "L6@d": "single-L6@d", "L7@d": "single-L7@d",
    }  # fmt: skip
    assert (result.merged_into_mvr, result.turntable_groups, result.single_groups) == (1, 1, 2)
    assert result.spin_ids_shared_by_two_mvr_groups == 0


def test_a_spin_id_shared_by_two_mvr_groups_leaves_both_groups_and_the_outsiders_alone() -> None:
    image_group = {"a": "G1", "b": "G2"}
    listings = [
        listing("L1", ("a",), spin="s"), listing("L2", ("b",), spin="s"),
        listing("L3", ("z1",), spin="s"), listing("L4", ("z2",), spin="s"),
    ]  # fmt: skip
    group_of = assign_groups(listings, image_group).group_of
    assert group_of["L1@d"] == "G1" and group_of["L2@d"] == "G2"
    assert group_of["L3@d"] == group_of["L4@d"] == "turntable-s"  # two or more outsiders still form one
    lone = assign_groups(listings[:3], image_group).group_of
    assert lone["L3@d"] == "single-L3@d"
    assert assign_groups(listings, image_group).spin_ids_shared_by_two_mvr_groups == 1
    assert assign_groups(listings[:3], image_group).spin_ids_shared_by_two_mvr_groups == 1


def test_an_excluded_listing_never_changes_a_group() -> None:
    """Merging runs over the gallery listings handed in: without the non-English L2, L1 and L3 stay apart."""
    image_group = {"b": "G2"}
    all_listings = [listing("L1", ("z1",), spin="s"), listing("L2", ("b",), spin="s"), listing("L3", ("z2",), spin="t")]
    gallery = [item for item in all_listings if item.item_id != "L2"]
    assert assign_groups(all_listings, image_group).group_of["L1@d"] == "G2"
    assert assign_groups(gallery, image_group).group_of["L1@d"] == "single-L1@d"


def test_a_listing_spanning_two_mvr_groups_is_not_assignable() -> None:
    with pytest.raises(ValueError, match="two MVR groups"):
        assign_groups([listing("L1", ("a", "b"))], {"a": "G1", "b": "G2"})


# --- seeded picks ----------------------------------------------------------------------------


def test_pick_render_is_seeded_from_the_product_and_independent_of_input_order() -> None:
    renders = [ref("G", "M", env, view) for env in (0, 1, 2) for view in (3, 10, 20)]
    shuffled = renders[:]
    random.Random(1).shuffle(shuffled)
    for product in ("P1@d", "P2@d", "P3@d"):
        assert pick_render(7, product, renders) == pick_render(7, product, shuffled)
    expected = sorted(renders, key=lambda r: (r.env_map, r.view_id))[int(derive_rng(7, "render", "P1@d").integers(9))]
    assert pick_render(7, "P1@d", renders) == expected
    picks = {pick_render(seed, "P1@d", renders) for seed in range(40)}
    assert len(picks) > 3  # the seed matters


def test_pick_render_sorts_numerically_not_as_text() -> None:
    renders = [ref("G", "M", 0, 9), ref("G", "M", 0, 10)]
    picks = {pick_render(seed, "P", renders).view_id for seed in range(30)}
    assert picks == {9, 10}
    only = pick_render(1, "P", [renders[1]])
    assert only.view_id == 10


def test_spin_group_order_is_a_seeded_permutation_independent_of_input_order() -> None:
    groups = [f"G{n:03d}" for n in range(50)] + ["single-X@d", "turntable-ab"]
    a = spin_group_order(11, groups)
    b = spin_group_order(11, list(reversed(groups)))
    assert a == b and sorted(a) == sorted(groups) and a != sorted(groups)
    assert spin_group_order(12, groups) != a


def test_listing_renders_are_those_of_the_single_group_of_the_listings_own_images() -> None:
    refs_g1, refs_g2 = (ref("G1", "M", 0, 1),), (ref("G2", "M", 0, 2),)
    mvr = MvrData(
        {"a": "G1", "b": "G2"}, frozenset(), frozenset(), {("G1", "M"): refs_g1, ("G2", "M"): refs_g2, ("G1", "N"): refs_g1}
    )

    def with_model(item: str, images: tuple[str, ...], model: str | None, spin: str | None = None) -> Listing:
        return dataclasses.replace(listing(item, images, spin), model_id=model)

    assert listing_renders(with_model("L1", ("a",), "M"), mvr) == refs_g1
    assert listing_renders(with_model("L2", ("b",), "M"), mvr) == refs_g2
    assert listing_renders(with_model("L3", ("z",), "M"), mvr) == ()  # no MVR group
    assert listing_renders(with_model("L4", ("a", "b"), "M"), mvr) == ()  # two groups
    assert listing_renders(with_model("L5", ("a",), "other"), mvr) == ()  # no renders of that model under the group
    assert listing_renders(with_model("L6", ("a",), None), mvr) == ()  # no 3dmodel_id
    # joined into G1 through a shared spin_id, but its own images are outside: never has renders
    assert listing_renders(with_model("L7", ("z",), "M", spin="s"), mvr) == ()


def test_mvr_listing_order_is_a_seeded_permutation_independent_of_input_order() -> None:
    products = [f"P{n:02d}@d" for n in range(30)]
    a = mvr_listing_order(5, "G1", products)
    assert a == mvr_listing_order(5, "G1", list(reversed(products))) and sorted(a) == products and a != products
    assert mvr_listing_order(5, "G2", products) != a and mvr_listing_order(6, "G1", products) != a
    expected = derive_rng(5, "mvr_listing_order", "G1").permutation(30)
    assert a == [products[int(index)] for index in expected]
    assert mvr_listing_order(5, "G1", ["only@d"]) == ["only@d"]


def test_draw_reserved_groups_is_a_seeded_draw_of_distinct_groups() -> None:
    groups = [f"G{n:03d}" for n in range(60)]
    warmup, smoke = draw_reserved_groups(3, groups, 20, 20)
    assert len(warmup) == len(smoke) == 20 and len(set(warmup) | set(smoke)) == 40 and set(warmup + smoke) <= set(groups)
    assert (warmup, smoke) == draw_reserved_groups(3, list(reversed(groups)), 20, 20)
    assert draw_reserved_groups(4, groups, 20, 20) != (warmup, smoke)
    permutation = derive_rng(3, "reserved_groups").permutation(60)
    assert warmup == tuple(groups[int(i)] for i in permutation[:20]) and smoke == tuple(groups[int(i)] for i in permutation[20:40])
    assert draw_reserved_groups(3, groups[:40], 20, 20)[0] != () and draw_reserved_groups(3, [], 0, 0) == ((), ())


def test_draw_reserved_groups_refuses_too_few_groups() -> None:
    with pytest.raises(ValueError, match="39 .* 40"):
        draw_reserved_groups(3, [f"G{n}" for n in range(39)], 20, 20)


# --- select_candidates_for_fetch -------------------------------------------------------------


def by_product(objects: tuple, kind_attr: str = "product_id") -> dict[str, list]:  # type: ignore[type-arg]
    out: dict[str, list] = {}  # type: ignore[type-arg]
    for obj in objects:
        out.setdefault(getattr(obj, kind_attr), []).append(obj)
    return out


def test_renders_are_picked_only_for_candidate_listings_with_a_group_and_a_model(raw: Path, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    selection = select_candidates_for_fetch(raw, config)
    products = {obj.product_id for obj in selection.renders}
    # A1, A3, A5 have a model with renders in their own group; A2 is German, A6 spans two groups,
    # A16's image is fine and its model has a render row (the archive lacks it, which is fetch's business)
    assert products == {"A1@amazon.com", "A3@amazon.com", "A5@amazon.com", "A16@amazon.com"}
    first = next(o for o in selection.renders if o.product_id == "A1@amazon.com")
    expected = pick_render(config.seed, "A1@amazon.com", [ref("G1", "M1", e, v) for e, v in ((0, 1), (0, 2), (1, 3))])
    assert (first.env_map, first.view_id) == (expected.env_map, expected.view_id)
    assert first.key == f"abo-benchmark-material/M1/render/{expected.env_map}/render_{expected.view_id}.jpg"
    assert first.dest == f"renders/M1/{expected.env_map}/render_{expected.view_id}.jpg"
    assert first.kind == "render"


def test_a_listing_whose_only_valid_image_is_missing_or_corrupt_is_not_a_candidate(raw: Path, tmp_path: Path) -> None:
    (raw / "images" / "small" / image_path("i_a1")).unlink()  # A1 still has i_a2
    selection = select_candidates_for_fetch(raw, make_config(tmp_path))
    assert "A1@amazon.com" in {o.product_id for o in selection.renders}
    (raw / "images" / "small" / image_path("i_a2")).write_bytes(b"corrupt")
    selection = select_candidates_for_fetch(raw, make_config(tmp_path))
    assert "A1@amazon.com" not in {o.product_id for o in selection.renders}


def test_selection_is_identical_when_the_listing_files_are_reordered(raw: Path, world: World, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    first = select_candidates_for_fetch(raw, config)
    other = tmp_path / "other_raw"
    world.write_raw(other)
    for path in (other / "listings" / "metadata").glob("*.json.gz"):
        lines = gzip.decompress(path.read_bytes()).decode().splitlines()
        path.write_bytes(gzip.compress(("\n".join(reversed(lines)) + "\n").encode()))
    assert select_candidates_for_fetch(other, config) == first


def test_no_originals_by_default(raw: Path, tmp_path: Path) -> None:
    assert select_candidates_for_fetch(raw, make_config(tmp_path)).originals == ()


def test_selection_needs_only_metadata_listings_and_small_images(raw: Path, tmp_path: Path) -> None:
    for name in ("renders", "originals"):
        assert not (raw / name).exists()
    assert not (raw / "images" / "original").exists() and not (raw / "spins" / "original").exists()
    selection = select_candidates_for_fetch(raw, make_config(tmp_path))
    assert selection.renders and selection.spin_frames  # worked without any other file


def test_spin_frames_only_for_the_oversampled_selection(raw: Path, tmp_path: Path) -> None:
    config = make_config(tmp_path, max_queries=3, oversample=1.5)  # ceil(4.5) = 5 groups
    selection = select_candidates_for_fetch(raw, config)
    assert len(selection.spin_groups) == math.ceil(1.5 * 3) == 5
    assert "G2" not in selection.spin_groups  # validation-split group skipped
    eligible = {  # candidate spin groups outside validation: 9 (see tests/unit/datasets/world.py)
        "G1", "G3", "turntable-sf", *[f"single-A{n}@amazon.com" for n in range(9, 15)],
    }  # fmt: skip
    assert set(selection.spin_groups) <= eligible
    # the order is drawn over every spin group, validation groups included, which are skipped in the walk
    walk = [g for g in spin_group_order(config.seed, [*sorted(eligible), "G2"]) if g != "G2"]
    assert list(selection.spin_groups) == walk[:5]
    # frames: only products of the selected groups, only the yaw window (frame index * 5 in [45, 135])
    assert {o.frame_index for o in selection.spin_frames} <= set(range(9, 28))
    group_of_product = {"A5@amazon.com": "G3", "A7@amazon.com": "turntable-sf", "A8@amazon.com": "turntable-sf",
                        **{f"A{n}@amazon.com": f"single-A{n}@amazon.com" for n in range(9, 15)}}  # fmt: skip
    for product, frames in by_product(selection.spin_frames).items():
        assert group_of_product[product] in selection.spin_groups
        assert [f.frame_index for f in frames] == list(range(9, 28))
        assert all(f.key.startswith("spins/original/") and f.dest == f.key for f in frames)


def test_spin_products_sharing_a_spin_id_across_two_mvr_groups_get_no_frames(raw: Path, tmp_path: Path) -> None:
    config = make_config(tmp_path, max_queries=1000, oversample=1.25)  # every candidate group is selected
    selection = select_candidates_for_fetch(raw, config)
    products = {o.product_id for o in selection.spin_frames}
    assert "A18@amazon.com" not in products and "A19@amazon.com" not in products  # spin sx: G1 and G3
    assert {"A5@amazon.com", "A7@amazon.com"} <= products  # A8 shares A7's sequence: fetched once, under A7
    assert "A3@amazon.com" not in products and "A4@amazon.com" not in products  # validation group G2
    assert "A15@amazon.com" not in products  # its image is not decodable: not a candidate
    assert "A6@amazon.com" not in products  # two_mvr_groups
    assert len(selection.spin_groups) == 9
    keys = [o.key for o in selection.spin_frames]
    assert len(keys) == len(set(keys))  # a spin shared by two listings of a group is fetched once


def test_a_zero_spin_budget_skips_the_spin_set_and_its_metadata(raw: Path, tmp_path: Path) -> None:
    (raw / "spins" / "metadata" / "spins.csv.gz").unlink()
    selection = select_candidates_for_fetch(raw, make_config(tmp_path, max_queries=0))
    assert selection.spin_frames == () and selection.spin_groups == () and selection.renders


def test_originals_for_small_galleries_cover_candidate_groups_only(raw: Path, tmp_path: Path) -> None:
    config = make_config(tmp_path, small="original", max_queries=3, oversample=1.5)
    selection: FetchSelection = select_candidates_for_fetch(raw, config)
    products = {o.product_id for o in selection.originals}
    # small-mvr: listings of candidate MVR groups (those with a candidate listing that has renders):
    # G1 {A1, A18}, G2 {A3, A4}, G3 {A5, A19}, G4 {A16}; A2 (German) and A6 (two groups) are not candidates
    assert {"A1@amazon.com", "A3@amazon.com", "A4@amazon.com", "A5@amazon.com", "A16@amazon.com"} <= products
    assert "A2@amazon.com" not in products and "A6@amazon.com" not in products
    assert "A15@amazon.com" not in products  # undecodable small image: not a candidate
    keys = {o.key for o in selection.originals}
    assert f"images/original/{image_path('i_a1')}" in keys
    assert f"images/original/{image_path('i_c1')}" not in keys  # too small in `small`: dropped on its own
    assert f"images/original/{image_path('i_c2')}" in keys
    assert all(o.kind == "original" and o.dest == o.key and o.image_id for o in selection.originals)
    selected_spin_products = {
        listing.product_id for listing in LISTINGS if listing.spin and any(
            o.product_id == listing.product_id for o in selection.spin_frames
        )
    }  # fmt: skip
    assert selected_spin_products <= products  # listings of oversampled spin groups too


def test_originals_for_the_full_gallery_cover_every_candidate_listing(raw: Path, tmp_path: Path) -> None:
    config = make_config(tmp_path, full="original")
    selection = select_candidates_for_fetch(raw, config)
    products = {o.product_id for o in selection.originals}
    candidates = {f"A{n}@amazon.com" for n in (1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 19)}
    assert products == candidates  # A2 German, A6 two groups, A15 corrupt: excluded


def test_the_full_gallery_at_small_never_selects_originals_beyond_the_small_gallery_rule(raw: Path, tmp_path: Path) -> None:
    assert select_candidates_for_fetch(raw, make_config(tmp_path, full="small", small="small")).originals == ()


def test_originals_with_both_small_galleries_at_original_cover_exactly_the_candidate_groups(raw: Path, tmp_path: Path) -> None:
    config = make_config(tmp_path, small="original", max_queries=3, oversample=1.5)
    selection = select_candidates_for_fetch(raw, config)
    products = {o.product_id for o in selection.originals}
    singles = {f"single-A{n}@amazon.com": f"A{n}@amazon.com" for n in range(9, 15)}
    spin_members = {"turntable-sf": {"A7@amazon.com", "A8@amazon.com"}, "G1": {"A1@amazon.com", "A18@amazon.com"},
                    "G3": {"A5@amazon.com", "A19@amazon.com"}, **{g: {p} for g, p in singles.items()}}  # fmt: skip
    in_selection = set().union(*(spin_members[g] for g in selection.spin_groups))
    outside = set().union(*(spin_members[g] for g in spin_members if g not in selection.spin_groups))
    mvr_groups = {"A1@amazon.com", "A18@amazon.com", "A3@amazon.com", "A4@amazon.com", "A5@amazon.com",
                  "A19@amazon.com", "A16@amazon.com"}  # fmt: skip
    assert outside - mvr_groups, "the fixture must leave spin groups outside the oversampled selection"
    assert products == mvr_groups | in_selection  # nothing beyond the candidate groups
    assert not (outside - mvr_groups) & products


# --- the gallery predicate (3.2) ---------------------------------------------------------------


def test_gallery_exclusion_tests_the_english_name_then_the_groups_then_the_images(tmp_path: Path) -> None:
    root = tmp_path / SMALL_IMAGE_ROOT
    root.mkdir(parents=True)
    (root / "ok.jpg").write_bytes(jpeg_bytes(64, 64))
    (root / "tiny.jpg").write_bytes(jpeg_bytes(16, 16))
    images = SmallImages(tmp_path, {"ok": "ok.jpg", "tiny": "tiny.jpg", "gone": "gone.jpg"}, 32)
    image_group = {"ok": "G1", "tiny": "G2"}

    def reason(name: str | None, ids: tuple[str, ...]) -> str | None:
        return gallery_exclusion(dataclasses.replace(listing("L", ids), english_name=name), image_group, images)

    assert reason("Chair", ("ok",)) is None
    assert reason("Chair", ("ok", "gone")) is None  # one valid image is enough
    assert reason(None, ("ok",)) == REASON_NO_ENGLISH_ITEM_NAME
    assert reason(None, ("ok", "tiny")) == REASON_NO_ENGLISH_ITEM_NAME  # the first failing test names the reason
    assert reason("Chair", ("ok", "tiny")) == REASON_TWO_MVR_GROUPS
    assert reason("Chair", ("tiny",)) == REASON_NO_VALID_IMAGE
    assert reason("Chair", ("gone",)) == REASON_NO_VALID_IMAGE
    assert reason("Chair", ()) == REASON_NO_VALID_IMAGE
