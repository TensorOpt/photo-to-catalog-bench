"""``bench data prepare``: relevance groups and MVR queries (DESIGN.md §3.3, §3.5, §3.6, §6.7, §9.4).

Every test builds its raw tree below ``tmp_path``; nothing reads or writes the real ``data/`` directory.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from benchmark import io_csv
from benchmark.config import Config, ReservedGroups
from benchmark.datasets import prepare
from benchmark.datasets.abo import mvr_listing_order, select_candidates_for_fetch
from benchmark.datasets.images import encode_jpeg
from benchmark.datasets.prepare import PrepareError, query_id_of, run_prepare
from benchmark.evaluation.stats import mde_by_discordance
from tests.unit.datasets.prepare_raw import (
    Raw,
    image_bytes,
    listing_row,
    make_config,
    prepared_dir,
    read_csv,
    read_products,
    snapshot,
    tagged,
)

VIEWS = ((0, 1), (1, 2))  # (env_map, view_id) of the renders every test model has


def product_of(group: str, number: int = 0) -> str:
    return f"{group}-{number}@amazon.com"


def model_of(group: str, number: int = 0) -> str:
    return f"M{group}-{number}"


def add_group(
    raw: Raw, group: str, split: str = "train", *, listings: int = 1, render: bytes | None = None, views: tuple[tuple[int, int], ...] = VIEWS
) -> list[str]:
    """An MVR group of ``listings`` English listings, each with one ``small`` image in the group, a 3D model and
    renders of ``views``. ``split`` is ``train``, ``val`` or ``test``. Returns the product IDs."""
    targets = {"train": "train", "val": "val-target", "test": "test-target"}[split]
    queries = {"train": "train", "val": "val-query", "test": "test-query"}[split]
    products = []
    for number in range(listings):
        image, model = f"img-{group}-{number}", model_of(group, number)
        raw.add_small(image, image_bytes())
        raw.image_groups[image] = (group, targets)
        raw.listings.append(
            listing_row(f"{group}-{number}", tagged(("en_US", f"Chair {group} {number}")), [image], **{"3dmodel_id": model})
        )
        for env, view in views:
            raw.render_rows.append((group, queries, model, env, view))
            raw.renders[(model, env, view)] = image_bytes((200, 150)) if render is None else render
        products.append(product_of(group, number))
    return products


def spoil(raw: Raw, group: str, data: bytes | None) -> None:
    """Replace every render of ``group`` with ``data`` (``None``: fetch recorded them as absent)."""
    for row_group, _split, model, env, view in raw.render_rows:
        if row_group == group:
            raw.renders[(model, env, view)] = data


def build(tmp_path: Path, *, val: int = 0, train: int = 0, test: int = 0, listings: int = 1) -> Raw:
    raw = Raw(tmp_path / "data" / "raw")
    for split, count, prefix in (("val", val, "V"), ("train", train, "T"), ("test", test, "E")):
        for number in range(count):
            add_group(raw, f"{prefix}{number:03d}", split, listings=listings)
    return raw


def run(raw: Raw, config: Config) -> dict[str, Any]:
    raw.write()
    return dict(run_prepare(config))


def queries_of(config: Config) -> list[dict[str, str]]:
    return read_csv(prepared_dir(config) / "queries_mvr.csv")


def exclusions_of(config: Config) -> set[tuple[str, str, str]]:
    return {(r["entity"], r["id"], r["reason"]) for r in read_csv(prepared_dir(config) / "exclusions.csv")}


def reserved_config(tmp_path: Path, warmup: int = 20, smoke: int = 20, minimum: int = 10, **kwargs: Any) -> Config:
    return make_config(tmp_path, reserved_groups=ReservedGroups(warmup, smoke), min_usable_groups=minimum, **kwargs)


# --- reserved groups ---------------------------------------------------------------------------


def test_reserved_groups_are_drawn_after_filtering_so_warmup_and_smoke_keep_20_each(tmp_path: Path) -> None:
    raw = build(tmp_path, val=45, train=12)
    unusable = [f"V{n:03d}" for n in range(5)]
    for group in unusable:
        spoil(raw, group, b"not an image")
    config = reserved_config(tmp_path)
    run(raw, config)
    queries = queries_of(config)
    assert Counter(q["role"] for q in queries) == {"warmup": 20, "smoke": 20, "measured": 12}
    reserved = {q["group_id"] for q in queries if q["role"] != "measured"}
    assert reserved == {f"V{n:03d}" for n in range(5, 45)}  # all 40 usable validation groups
    assert not reserved & set(unusable)
    assert {q["group_id"] for q in queries if q["role"] == "measured"} == {f"T{n:03d}" for n in range(12)}


def test_reserved_groups_are_validation_groups_and_never_measured(tmp_path: Path) -> None:
    raw = build(tmp_path, val=50, train=12, test=3)
    config = reserved_config(tmp_path)
    run(raw, config)
    queries = queries_of(config)
    by_role = {role: {q["group_id"] for q in queries if q["role"] == role} for role in ("warmup", "smoke", "measured")}
    assert len(by_role["warmup"]) == len(by_role["smoke"]) == 20
    assert not by_role["warmup"] & by_role["smoke"] and not (by_role["warmup"] | by_role["smoke"]) & by_role["measured"]
    assert all(group.startswith("V") for group in by_role["warmup"] | by_role["smoke"])
    leftover = {f"V{n:03d}" for n in range(50)} - by_role["warmup"] - by_role["smoke"]
    assert len(leftover) == 10 and by_role["measured"] == leftover | {f"T{n:03d}" for n in range(12)} | {f"E{n:03d}" for n in range(3)}


def test_the_reserved_draw_follows_the_seed(tmp_path: Path) -> None:
    drawn = []
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        config = dataclasses.replace(reserved_config(tmp_path / name, 3, 3, 2), seed=seed)
        run(build(tmp_path / name, val=30, train=2), config)
        drawn.append({q["group_id"]: q["role"] for q in queries_of(config)})
    assert drawn[0] == drawn[1] != drawn[2]


def test_prepare_stops_below_40_usable_validation_groups_and_writes_nothing(tmp_path: Path) -> None:
    raw = build(tmp_path, val=44, train=12)
    for group in [f"V{n:03d}" for n in range(5)]:
        spoil(raw, group, b"not an image")
    config = reserved_config(tmp_path)
    with pytest.raises(PrepareError, match=r"39 usable validation groups.*40"):
        run(raw, config)
    assert not prepared_dir(config).exists()


def test_prepare_stops_below_the_minimum_of_usable_groups(tmp_path: Path) -> None:
    config = make_config(tmp_path, min_usable_groups=4)
    with pytest.raises(PrepareError, match=r"3 measured groups.*4"):
        run(build(tmp_path, train=3), config)
    assert not prepared_dir(config).exists()
    exactly = make_config(tmp_path / "ok", min_usable_groups=3)
    run(build(tmp_path / "ok", train=3), exactly)
    assert len(queries_of(exactly)) == 3


def test_the_minimum_applies_to_the_measured_groups_after_the_reservation(tmp_path: Path) -> None:
    config = reserved_config(tmp_path / "ok", minimum=5)
    run(build(tmp_path / "ok", val=40, train=5), config)  # 45 usable = minimum + 40 reserved
    assert Counter(q["role"] for q in queries_of(config)) == {"warmup": 20, "smoke": 20, "measured": 5}
    short = reserved_config(tmp_path / "short", minimum=5)
    with pytest.raises(PrepareError, match=r"4 measured groups.*5"):
        run(build(tmp_path / "short", val=40, train=4), short)  # minimum + 39
    assert not prepared_dir(short).exists()


# --- one query per group -----------------------------------------------------------------------


def test_the_next_listing_is_used_when_the_first_seeded_one_fails_the_gallery_filters(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = build(tmp_path, train=6, listings=2)
    expected = {}
    for number in range(6):
        group = f"T{number:03d}"
        first, second = mvr_listing_order(config.seed, group, [product_of(group, 0), product_of(group, 1)])
        victim = next(row for row in raw.listings if f"{row['item_id']}@amazon.com" == first)
        victim["item_name"] = tagged(("de_DE", "Stuhl"))  # no English item_name: excluded from the gallery
        expected[group] = second
    run(raw, config)
    products = {p["product_id"] for p in read_products(config)}
    assert {q["group_id"]: q["product_id"] for q in queries_of(config)} == expected
    assert all(q["product_id"] in products for q in queries_of(config))


def test_the_first_seeded_listing_is_used_when_it_has_a_valid_render(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = build(tmp_path, train=8, listings=3)
    run(raw, config)
    for query in queries_of(config):
        group = query["group_id"]
        assert query["product_id"] == mvr_listing_order(config.seed, group, [product_of(group, n) for n in range(3)])[0]


@pytest.mark.parametrize(("bad", "reason"), [(None, "absent"), (b"not an image", "invalid"), (image_bytes((16, 16)), "invalid")])
def test_a_failed_render_makes_prepare_try_the_next_listing(tmp_path: Path, bad: bytes | None, reason: str) -> None:
    config = make_config(tmp_path)
    raw = build(tmp_path, train=5, listings=2)
    expected, failed = {}, set()
    for number in range(5):
        group = f"T{number:03d}"
        first, second = mvr_listing_order(config.seed, group, [product_of(group, 0), product_of(group, 1)])
        number = 0 if first == product_of(group, 0) else 1
        for env, view in VIEWS:
            raw.renders[(model_of(group, number), env, view)] = bad
        expected[group] = second
        failed.add(("render", first, reason))
    run(raw, config)
    assert {q["group_id"]: q["product_id"] for q in queries_of(config)} == expected
    assert {row for row in exclusions_of(config) if row[0] == "render"} == failed


def test_a_group_with_no_usable_render_is_dropped_and_recorded(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = build(tmp_path, train=4, listings=2)
    spoil(raw, "T001", None)
    spoil(raw, "T002", b"junk")
    meta = run(raw, config)
    assert sorted(q["group_id"] for q in queries_of(config)) == ["T000", "T003"]
    exclusions = exclusions_of(config)
    assert {("group", "T001", "no_query_listing"), ("group", "T002", "no_query_listing")} <= exclusions
    assert {("render", product_of("T001", n), "absent") for n in range(2)} <= exclusions
    assert {("render", product_of("T002", n), "invalid") for n in range(2)} <= exclusions
    assert meta["counts"]["excluded"]["group"] == 2 and meta["counts"]["excluded"]["render"] == 4
    assert meta["mvr_groups"]["usable"] == 2


def test_a_group_without_a_gallery_listing_that_has_renders_is_dropped(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = build(tmp_path, train=2)
    raw.listings[0]["item_name"] = tagged(("de_DE", "Stuhl"))  # the only listing of T000 with renders leaves the gallery
    run(raw, config)
    assert [q["group_id"] for q in queries_of(config)] == ["T001"]
    assert ("group", "T000", "no_query_listing") in exclusions_of(config)
    assert ("product", product_of("T000"), "no_english_item_name") in exclusions_of(config)


def test_a_listing_with_renders_but_outside_the_group_never_yields_a_query(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = build(tmp_path, train=1)
    raw.add_small("img-decoy", image_bytes())  # in no MVR group
    raw.listings.append(listing_row("decoy", tagged(("en_US", "Decoy")), ["img-decoy"], **{"3dmodel_id": "Mdecoy"}))
    for env, view in VIEWS:  # its model has renders, listed under T000 and under a group without gallery listings
        raw.render_rows += [("T000", "train", "Mdecoy", env, view), ("TX", "train", "Mdecoy", env, view)]
        raw.renders[("Mdecoy", env, view)] = image_bytes()
    run(raw, config)
    assert [(q["group_id"], q["product_id"]) for q in queries_of(config)] == [("T000", product_of("T000"))]
    assert ("group", "TX", "no_query_listing") in exclusions_of(config)
    assert "decoy@amazon.com" in {p["product_id"] for p in read_products(config)}


def test_a_render_missing_from_the_fetch_manifest_is_an_error(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = build(tmp_path, train=1)
    del raw.renders[(model_of("T000"), *VIEWS[0])], raw.renders[(model_of("T000"), *VIEWS[1])]
    with pytest.raises(PrepareError, match=r"MT000-0.*fetch_manifest\.csv"):
        run(raw, config)


def test_a_fetched_render_missing_from_raw_is_an_error(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = build(tmp_path, train=1)
    raw.write()
    for path in (raw.root / "renders").rglob("*.jpg"):
        path.unlink()
    with pytest.raises(PrepareError, match="renders/"):
        run_prepare(config)


def test_query_ids_and_the_render_pick_are_the_same_as_fetchs(tmp_path: Path) -> None:
    base = make_config(tmp_path)
    config = dataclasses.replace(base, dataset=dataclasses.replace(base.dataset, spin=dataclasses.replace(base.dataset.spin, max_queries=0)))
    raw = build(tmp_path, train=6, listings=2)
    run(raw, config)
    renders = {obj.product_id: obj for obj in select_candidates_for_fetch(raw.root, config).renders}
    queries = queries_of(config)
    assert sorted(q["query_id"] for q in queries) == sorted(query_id_of("mvr", f"T{n:03d}") for n in range(6))
    for query in queries:
        fetched = renders[query["product_id"]]
        assert (int(query["env_map"]), int(query["view_id"])) == (fetched.env_map, fetched.view_id)
        assert query["source_path"] == fetched.dest
        assert query["frame_index"] == query["yaw_deg"] == ""


def test_query_id_is_opaque_stable_and_differs_between_sets() -> None:
    expected = "mvr-" + hashlib.sha256(json.dumps(["mvr", "G1"], separators=(",", ":")).encode()).hexdigest()[:16]
    assert query_id_of("mvr", "G1") == expected == query_id_of("mvr", "G1")
    assert re.fullmatch(r"(mvr|spin)-[0-9a-f]{16}", query_id_of("spin", "G1"))
    assert query_id_of("mvr", "G1") != query_id_of("spin", "G1") and query_id_of("mvr", "G1") != query_id_of("mvr", "G2")


def test_no_query_id_or_image_name_contains_a_group_or_product_id_and_a_rerun_gives_the_same_ids(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(build(tmp_path, train=4), config)
    first = queries_of(config)
    for query in first:
        for secret in (query["group_id"], query["product_id"], query["product_id"].split("@")[0]):
            assert secret not in query["query_id"] and secret not in query["query_path"]
        assert query["query_path"] == f"queries/mvr/{query['query_id']}.jpg"
    run_prepare(config)
    assert [q["query_id"] for q in queries_of(config)] == [q["query_id"] for q in first]


def test_a_prepare_that_fails_after_the_query_images_leaves_no_prepare_meta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config(tmp_path)
    run(build(tmp_path, train=3), config)
    meta = prepared_dir(config) / "prepare_meta.json"
    assert meta.exists()

    def failing(*_args: Any, **_kwargs: Any) -> None:
        raise PrepareError("forced failure in a later step")

    monkeypatch.setattr(prepare, "prepare_catalog_images", failing)
    with pytest.raises(PrepareError, match="forced"):
        run_prepare(config)
    assert not meta.exists() and any((prepared_dir(config) / "queries" / "mvr").iterdir())


def test_prepare_meta_is_deleted_before_anything_is_written_and_written_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config(tmp_path)
    run(build(tmp_path, train=3), config)
    meta = prepared_dir(config) / "prepare_meta.json"
    original = prepare._write_image
    seen: list[bool] = []

    def spying(path: Path, data: bytes) -> None:
        seen.append(meta.exists())
        original(path, data)

    monkeypatch.setattr(prepare, "_write_image", spying)
    run_prepare(config)
    assert seen and not any(seen) and meta.exists()


def test_prepare_meta_is_the_last_file_written_by_write_order_not_by_mtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config(tmp_path)
    run(build(tmp_path, train=3), config)  # a first run, so the second has stale files to replace
    written: list[str] = []
    original = io_csv.write_bytes_atomic

    def spying(output_dir: str | Path, filename: str, data: bytes) -> Path:
        written.append(filename)
        return original(output_dir, filename, data)

    # prepare's image writer imports the name, the CSV and JSON writers of io_csv look it up: patch both
    monkeypatch.setattr(prepare, "write_bytes_atomic", spying)
    monkeypatch.setattr(io_csv, "write_bytes_atomic", spying)
    run_prepare(config)
    assert len(written) > 5 and any(name.endswith(".jpg") for name in written)
    assert written[-1] == "prepare_meta.json" and written.count("prepare_meta.json") == 1


@pytest.mark.parametrize("failure", ["missing raw input", "too few groups"])
def test_a_stale_prepare_meta_is_removed_when_prepare_fails_on_an_early_path(tmp_path: Path, failure: str) -> None:
    config = make_config(tmp_path)
    run(build(tmp_path, train=3), config)
    meta = prepared_dir(config) / "prepare_meta.json"
    assert meta.exists()  # from the first, successful run
    if failure == "missing raw input":
        (tmp_path / "data" / "raw" / "benchmarks" / "abo-mvr.csv.xz").unlink()
        expected = "abo-mvr.csv.xz"
    else:
        config = make_config(tmp_path, min_usable_groups=10)  # three usable groups are too few
        expected = "min_usable_groups"
    with pytest.raises(PrepareError, match=expected):
        run_prepare(config)
    assert not meta.exists()


# --- query images ------------------------------------------------------------------------------


def test_query_bytes_match_their_recorded_sha512_and_pixel_size(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = Raw(tmp_path / "data" / "raw")
    renders = {
        "Gbig": image_bytes((1600, 1000)),  # long side to 768, aspect kept
        "Gtiny": image_bytes((200, 150)),  # never upscaled
        "Gturn": image_bytes((800, 600), orientation=6),  # stored landscape, upright portrait
        "Gcmyk": image_bytes((900, 300), mode="CMYK"),
        "Galpha": image_bytes((1000, 1000), mode="RGBA", format="PNG"),
    }
    for group, data in renders.items():
        add_group(raw, group, listings=1, render=data, views=((0, 1),))
    run(raw, config)
    out = prepared_dir(config)
    rows = {q["group_id"]: q for q in queries_of(config)}
    assert {group: (int(q["width"]), int(q["height"])) for group, q in rows.items()} == {
        "Gbig": (768, 480), "Gtiny": (200, 150), "Gturn": (576, 768), "Gcmyk": (768, 256), "Galpha": (768, 768),
    }  # fmt: skip
    for query in rows.values():
        assert query["query_path"] == f"queries/mvr/{query['query_id']}.jpg"
        data = (out / query["query_path"]).read_bytes()
        assert int(query["bytes"]) == len(data) and query["sha512"] == hashlib.sha512(data).hexdigest()
        with Image.open(out / query["query_path"]) as image:
            image.load()
            assert image.format == "JPEG" and image.mode == "RGB" and not image.info.get("progressive")
            assert (image.width, image.height) == (int(query["width"]), int(query["height"]))
            assert len(image.getexif()) == 0 and "icc_profile" not in image.info and "comment" not in image.info
    with Image.open(out / rows["Gtiny"]["query_path"]) as image:  # quality 90 (DESIGN.md §3.6): same tables as the encoder's
        reference = Image.open(io.BytesIO(encode_jpeg(image.convert("RGB"), 90)))
        assert image.quantization == reference.quantization
        assert image.quantization != Image.open(io.BytesIO(encode_jpeg(image.convert("RGB"), 75))).quantization
    with Image.open(out / rows["Galpha"]["query_path"]) as image:
        assert min(image.getpixel((10, 10))) >= 250  # transparent pixels are white, not black


def test_query_long_side_follows_the_config(tmp_path: Path) -> None:
    config = make_config(tmp_path, query_long_side=100)
    raw = Raw(tmp_path / "data" / "raw")
    add_group(raw, "G1", render=image_bytes((400, 200)), views=((0, 1),))
    run(raw, config)
    assert (queries_of(config)[0]["width"], queries_of(config)[0]["height"]) == ("100", "50")


def test_queries_csv_columns_and_sorting(tmp_path: Path) -> None:
    config = reserved_config(tmp_path, 1, 1, 2)
    run(build(tmp_path, val=3, train=3), config)
    text = (prepared_dir(config) / "queries_mvr.csv").read_text(encoding="utf-8").splitlines()
    assert text[0] == (
        "query_id,group_id,product_id,role,source_path,view_id,env_map,frame_index,yaw_deg,query_path,width,height,bytes,sha512"
    )
    ids = [q["query_id"] for q in queries_of(config)]
    assert ids == sorted(ids) and ids == sorted(query_id_of("mvr", g) for g in ["T000", "T001", "T002", "V000", "V001", "V002"])
    assert {q["role"] for q in queries_of(config)} == {"measured", "warmup", "smoke"}
    for query in queries_of(config):
        assert query["source_path"] == f"renders/{model_of(query['group_id'])}/{query['env_map']}/render_{query['view_id']}.jpg"
    assert sorted(path.name for path in (prepared_dir(config) / "queries" / "mvr").iterdir()) == [f"{i}.jpg" for i in ids]


def test_stale_query_images_are_removed(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(build(tmp_path, train=2), config)
    stale = prepared_dir(config) / "queries" / "mvr" / "mvr-0000000000000000.jpg"
    stale.write_bytes(b"left over")
    run_prepare(config)
    assert not stale.exists() and (prepared_dir(config) / "queries" / "mvr" / f"{query_id_of('mvr', 'T000')}.jpg").exists()


# --- relevance groups and galleries ------------------------------------------------------------


def groups_raw(tmp_path: Path) -> Raw:
    raw = Raw(tmp_path / "data" / "raw")

    def listing(item: str, group: str | None, spin: str | None = None, names: Any = None, model: str | None = None) -> None:
        image = f"img-{item}"
        raw.add_small(image, image_bytes())
        if group:
            raw.image_groups[image] = (group, "train")
        extra: dict[str, object] = {}
        if spin:
            extra["spin_id"] = spin
        if model:
            extra["3dmodel_id"] = model
            raw.render_rows.append((str(group), "train", model, 0, 1))
            raw.renders[(model, 0, 1)] = image_bytes()
        raw.listings.append(listing_row(item, names or tagged(("en_US", f"Chair {item}")), [image], **extra))

    listing("L1", "G1", spin="sp1", model="M1")  # G1: has renders
    listing("O1", None, spin="sp1")  # outside, shares sp1 with exactly one MVR group: joins G1
    listing("S1", None, spin="lone")  # lone spin listing: single
    listing("T1", None, spin="tt")
    listing("T2", None, spin="tt")  # two outside listings sharing tt: turntable-tt
    listing("L2", "G2", spin="two", model="M2")
    listing("L3", "G3", spin="two", model="M3")  # two keeps G2 and G3 apart
    listing("X1", None, spin="two")
    listing("X2", None, spin="two")  # two outsiders on a spin_id of two MVR groups: turntable-two
    listing("L4", "G2", spin="two2")
    listing("L5", "G3", spin="two2")
    listing("X3", None, spin="two2")  # a lone outsider on such a spin_id: single
    listing("N1", None, spin="ex", names=tagged(("de_DE", "Stuhl")))  # excluded from the gallery
    listing("E1", None, spin="ex")  # so E1 stays single
    listing("L9", "G9")  # an MVR group without renders
    listing("P1", None)
    return raw


def test_groups_csv_and_the_merge_counts(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    meta = run(groups_raw(tmp_path), config)
    rows = [(r["group_id"], r["product_id"]) for r in read_csv(prepared_dir(config) / "groups.csv")]
    assert rows == sorted(rows)
    assert {product: group for group, product in rows} == {
        "L1@amazon.com": "G1", "O1@amazon.com": "G1",
        "S1@amazon.com": "single-S1@amazon.com",
        "T1@amazon.com": "turntable-tt", "T2@amazon.com": "turntable-tt",
        "L2@amazon.com": "G2", "L4@amazon.com": "G2", "L3@amazon.com": "G3", "L5@amazon.com": "G3",
        "X1@amazon.com": "turntable-two", "X2@amazon.com": "turntable-two",
        "X3@amazon.com": "single-X3@amazon.com",
        "E1@amazon.com": "single-E1@amazon.com",  # N1 is not in the gallery, so it never joined E1
        "L9@amazon.com": "G9", "P1@amazon.com": "single-P1@amazon.com",
    }  # fmt: skip
    assert len(rows) == len({product for _, product in rows}) == 15  # N1 is in no group
    counts = meta["counts"]
    assert (counts["turntable_groups"], counts["listings_joined_mvr_by_spin"], counts["spin_ids_shared_by_two_mvr_groups"]) == (2, 1, 2)
    assert {p["product_id"]: p["group_id"] for p in read_products(config)} == {product: group for group, product in rows}


def test_small_mvr_holds_every_group_of_the_queries_and_nothing_else(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(groups_raw(tmp_path), config)
    query_groups = {q["group_id"] for q in queries_of(config)}
    assert query_groups == {"G1", "G2", "G3"}  # G9 has no renders
    for product in read_products(config):
        expected = ["small-mvr"] if product["group_id"] in query_groups else []
        assert product["small_galleries"] == expected, product["product_id"]
    in_small = [p for p in read_products(config) if p["small_galleries"]]
    assert {p["product_id"] for p in in_small} >= {"O1@amazon.com", "L4@amazon.com"}  # joined and sibling listings are relevant too


def test_every_query_has_a_relevant_product_in_each_gallery(tmp_path: Path) -> None:
    config = reserved_config(tmp_path, 2, 2, 3)
    run(build(tmp_path, val=6, train=4, listings=2), config)
    products = read_products(config)
    for query in queries_of(config):
        full = [p for p in products if p["group_id"] == query["group_id"]]
        small = [p for p in full if "small-mvr" in p["small_galleries"]]
        assert query["product_id"] in {p["product_id"] for p in small} and len(small) == len(full) == 2


# --- original resolution for the small galleries -------------------------------------------------


def test_small_galleries_at_original_get_original_rows_only_for_their_products(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="small", small="original")
    raw = build(tmp_path, train=3, listings=2)
    add_group(raw, "Gnoq", listings=1, views=())  # a group without renders: its product is in no small gallery
    raw.originals = {
        "img-T000-0": image_bytes((1000, 600)),  # resized to 512
        "img-T000-1": b"truncated original",  # unreadable: falls back to the small file
        "img-T001-0": image_bytes((600, 20)),  # valid in small, too narrow in original: falls back
        "img-Gnoq-0": image_bytes((1000, 600)),  # fetched, but no small gallery wants it
    }  # img-T001-1, img-T002-*: absent in the manifest, fall back too
    meta = run(raw, config)
    out = prepared_dir(config)
    products = {p["product_id"]: p for p in read_products(config)}
    rows = read_csv(out / "catalog_images.csv")
    with_original = {r["product_id"] for r in rows if r["resolution"] == "original"}
    assert with_original == {pid for pid, p in products.items() if p["small_galleries"]} == {product_of(f"T{n:03d}", k) for n in range(3) for k in range(2)}
    assert "Gnoq-0@amazon.com" in products and "Gnoq-0@amazon.com" not in with_original
    by_key = {(r["image_id"], r["resolution"]): r for r in rows}
    big = by_key[("img-T000-0", "original")]
    assert big["path"] == "catalog_512/img-T000-0.jpg" and (big["width"], big["height"]) == ("512", "307")
    for image in ("img-T000-1", "img-T001-0", "img-T001-1", "img-T002-0"):
        fallback, small = by_key[(image, "original")], by_key[(image, "small")]
        assert fallback["path"] == small["path"] == f"catalog_small/{image}.jpg"
        assert {k: fallback[k] for k in ("width", "height", "bytes", "sha512")} == {k: small[k] for k in ("width", "height", "bytes", "sha512")}
    assert ("img-Gnoq-0", "original") not in by_key and not (out / "catalog_512" / "img-Gnoq-0.jpg").exists()
    assert meta["counts"]["original_fallbacks"] == 5  # img-T000-1, img-T001-0, img-T001-1, img-T002-0, img-T002-1


def test_full_at_small_and_small_at_small_have_no_original_rows(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = build(tmp_path, train=2)
    raw.originals = {"img-T000-0": image_bytes((1000, 600))}
    run(raw, config)
    assert {r["resolution"] for r in read_csv(prepared_dir(config) / "catalog_images.csv")} == {"small"}


# --- meta, reruns ------------------------------------------------------------------------------


def test_prepare_meta_records_groups_counts_and_the_power_check(tmp_path: Path) -> None:
    raw = build(tmp_path, val=45, train=12, test=3)
    for group in [f"V{n:03d}" for n in range(5)]:
        spoil(raw, group, b"not an image")
    config = reserved_config(tmp_path)
    meta = run(raw, config)
    assert json.loads((prepared_dir(config) / "prepare_meta.json").read_text(encoding="utf-8")) == meta
    assert meta["mvr_groups"] == {
        "with_renders_by_split": {"train": 12, "val": 45, "test": 3}, "usable": 55, "reserved": 40, "measured": 15,
    }  # fmt: skip
    assert meta["counts"]["excluded"] == {"product": 0, "image": 0, "group": 5, "render": 5, "spin_frame": 0}
    assert meta["counts"]["gallery_products"] == 60
    assert (meta["counts"]["turntable_groups"], meta["counts"]["listings_joined_mvr_by_spin"]) == (0, 0)
    expected = mde_by_discordance(15, config.stats.power)
    assert meta["power_check"] == {
        "n_groups": 15,
        "alpha": config.stats.power.alpha,
        "mde_by_discordance": [{"d": e.d, "mde": e.mde, "reachable": e.reachable} for e in expected],
    }
    assert [e["d"] for e in meta["power_check"]["mde_by_discordance"]] == list(config.stats.power.discordance_rates)


def test_running_prepare_twice_gives_byte_identical_files_with_queries(tmp_path: Path) -> None:
    config = reserved_config(tmp_path, 2, 2, 3, full="small", small="original")
    raw = build(tmp_path, val=8, train=4, listings=2)
    raw.originals = {"img-T000-0": image_bytes((1000, 600))}
    run(raw, config)
    first = snapshot(prepared_dir(config))
    assert any(name.startswith("queries/mvr/") for name in first) and "groups.csv" in first and "queries_mvr.csv" in first
    run_prepare(config)
    assert snapshot(prepared_dir(config)) == first
    other = reserved_config(tmp_path / "other", 2, 2, 3, full="small", small="original")
    other_raw = build(tmp_path / "other", val=8, train=4, listings=2)
    other_raw.originals = raw.originals
    run(other_raw, other)
    assert snapshot(prepared_dir(other)) == first


def test_the_query_steps_do_not_touch_the_raw_data(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = build(tmp_path, train=3)
    raw.write()
    before = snapshot(raw.root)
    run_prepare(config)
    assert snapshot(raw.root) == before


def test_purpose_labels_live_in_abo() -> None:
    from benchmark.datasets import abo

    assert (abo.MVR_LISTING_ORDER_PURPOSE, abo.RESERVED_GROUPS_PURPOSE) == ("mvr_listing_order", "reserved_groups")
    assert prepare.REASON_NO_QUERY_LISTING == "no_query_listing"
