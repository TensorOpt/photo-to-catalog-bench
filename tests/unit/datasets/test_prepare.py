"""``bench data prepare``: gallery, documents and catalog images (DESIGN.md §3.2, §3.6, §3.7, §9.4)."""

from __future__ import annotations

import csv
import dataclasses
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import PIL
import pytest
from PIL import Image

from benchmark.config import Config, load_config
from benchmark.datasets import prepare
from benchmark.datasets.abo import select_candidates_for_fetch
from benchmark.datasets.prepare import PrepareError, run_prepare
from tests.unit.datasets.prepare_raw import (
    ORIENTATION,
    Raw,
    image_bytes,
    listing_row,
    small_path,
    tagged,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def make_config(tmp_path: Path, *, full: str = "small", small: str = "small", **dataset: Any) -> Config:
    base = load_config(REPO_ROOT / "config.yaml")
    dataset_config = dataclasses.replace(base.dataset, doc_template=REPO_ROOT / "config" / "doc_template.txt", **dataset)
    catalog = dataclasses.replace(base.defaults.catalog_images, full=full, small=small)
    return dataclasses.replace(
        base,
        dataset=dataset_config,
        defaults=dataclasses.replace(base.defaults, catalog_images=catalog),
        paths=dataclasses.replace(base.paths, data_dir=tmp_path / "data"),
    )


def standard_raw(tmp_path: Path) -> Raw:
    raw = Raw(tmp_path / "data" / "raw")
    raw.add_small("i1", image_bytes())
    raw.add_small("i2", b"not an image")
    raw.add_small("i3", b"also not an image")
    raw.add_small("i4", image_bytes((16, 16)))
    raw.add_small("i5", image_bytes(mode="RGBA", format="PNG"), "png")
    raw.add_small("i6", image_bytes(mode="CMYK"))
    raw.add_small("i7", image_bytes(progressive=True))
    raw.add_small("i8", image_bytes(orientation=6))
    raw.add_small("i9", image_bytes(mode="L"))
    for image_id in ("i10", "i11", "i12", "i13"):
        raw.add_small(image_id, image_bytes(shade=90))
    raw.image_groups = {"i1": ("G9", "train"), "i10": ("G1", "train"), "i11": ("G2", "train")}
    raw.listings = [
        listing_row(
            "A1", tagged(("en_CA", "Oak Chair CA"), ("en_US", "Oak Chair.")), ["i1", "i2"],
            brand=tagged(("en_US", "Acme")), bullet_point=tagged(("en_US", "Sturdy."), ("en_US", "Easy assembly")),
        ),
        listing_row("A1", tagged(("en_IN", "Indian chair"), ("en_GB", "British chair")), ["i1"], domain="amazon.ca"),
        listing_row("A2", tagged(("de_DE", "Stuhl")), ["i1"]),
        listing_row("A3", tagged(("en_US", "Broken images chair")), ["i3", "i4"]),
        listing_row("A4", tagged(("en_US", "Many formats chair")), ["i5", "i6", "i7", "i8", "i9"]),
        listing_row("A5", tagged(("en_US", "Two groups chair")), ["i10", "i11"]),
        listing_row("A6", tagged(("en_US", "Spin chair six")), ["i12"], spin_id="s1"),
        listing_row("A7", tagged(("en_US", "Spin chair seven")), ["i13"], spin_id="s1"),
        listing_row("A8", tagged(("en_US", "No image chair")), []),
    ]
    return raw


def prepared_dir(config: Config) -> Path:
    return config.paths.data_dir / "prepared"


def read_products(config: Config) -> list[dict[str, Any]]:
    text = (prepared_dir(config) / "products.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run(raw: Raw, config: Config) -> dict[str, Any]:
    raw.write()
    return dict(run_prepare(config))


def snapshot(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


GALLERY = ["A1@amazon.ca", "A1@amazon.com", "A4@amazon.com", "A6@amazon.com", "A7@amazon.com"]


# --- inclusion -------------------------------------------------------------------------------


def test_gallery_membership_and_exclusions(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(standard_raw(tmp_path), config)
    assert [product["product_id"] for product in read_products(config)] == GALLERY
    exclusions = [(row["entity"], row["id"], row["reason"]) for row in read_csv(prepared_dir(config) / "exclusions.csv")]
    assert exclusions == [
        ("image", "i2", "invalid"),
        ("image", "i3", "invalid"),
        ("image", "i4", "invalid"),
        ("product", "A2@amazon.com", "no_english_item_name"),
        ("product", "A3@amazon.com", "no_valid_image"),
        ("product", "A5@amazon.com", "two_mvr_groups"),
        ("product", "A8@amazon.com", "no_valid_image"),
    ]


def test_one_unreadable_and_one_valid_image_keeps_the_valid_one(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(standard_raw(tmp_path), config)
    product = next(p for p in read_products(config) if p["product_id"] == "A1@amazon.com")
    assert product["image_ids"] == ["i1"]
    rows = read_csv(prepared_dir(config) / "catalog_images.csv")
    assert [row["image_id"] for row in rows if row["product_id"] == "A1@amazon.com"] == ["i1"]
    assert not (prepared_dir(config) / "catalog_small" / "i2.jpg").exists()


def test_product_without_a_valid_image_is_dropped_everywhere(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(standard_raw(tmp_path), config)
    out = prepared_dir(config)
    for dropped in ("A3@amazon.com", "A8@amazon.com"):
        assert dropped not in (out / "products.jsonl").read_text(encoding="utf-8")
        assert dropped not in {row["product_id"] for row in read_csv(out / "catalog_images.csv")}
    assert not (out / "catalog_small" / "i3.jpg").exists() and not (out / "catalog_small" / "i4.jpg").exists()


def test_image_validity_uses_min_image_side(tmp_path: Path) -> None:
    config = make_config(tmp_path, min_image_side=8)
    run(standard_raw(tmp_path), config)
    by_id = {p["product_id"]: p for p in read_products(config)}
    assert by_id["A3@amazon.com"]["image_ids"] == ["i4"]  # 16 px passes a side of 8; i3 stays unreadable
    assert (prepared_dir(config) / "catalog_small" / "i4.jpg").exists()


# --- products.jsonl --------------------------------------------------------------------------


def test_products_jsonl_rows(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(standard_raw(tmp_path), config)
    by_id = {p["product_id"]: p for p in read_products(config)}
    first = by_id["A1@amazon.com"]
    assert first == {
        "product_id": "A1@amazon.com",
        "group_id": "G9",
        "small_galleries": [],
        "item_name": "Oak Chair",
        "product_type": "CHAIR",
        "doc_text": "Oak Chair. Brand: Acme. Type: CHAIR. Sturdy. Easy assembly.",
        "doc_capped": False,
        "lang_tags": {"item_name": "en_US", "brand": "en_US", "bullet_point": "en_US"},
        "image_ids": ["i1"],
    }
    assert by_id["A1@amazon.ca"]["lang_tags"] == {"item_name": "en_GB"}  # en_GB beats en_IN
    assert by_id["A1@amazon.ca"]["item_name"] == "British chair"
    assert by_id["A4@amazon.com"]["image_ids"] == ["i5", "i6", "i7", "i8", "i9"]  # main image first
    assert by_id["A4@amazon.com"]["group_id"] == "single-A4@amazon.com"
    assert by_id["A6@amazon.com"]["group_id"] == by_id["A7@amazon.com"]["group_id"] == "turntable-s1"


def test_character_cap_sets_doc_capped_and_the_meta_counts(tmp_path: Path) -> None:
    config = make_config(tmp_path, doc_char_cap=40)
    meta = run(standard_raw(tmp_path), config)
    capped = {p["product_id"]: p for p in read_products(config)}
    assert capped["A1@amazon.com"]["doc_capped"] is True
    assert capped["A1@amazon.com"]["doc_text"] == "Oak Chair. Brand: Acme. Type: CHAIR. Stu"
    assert capped["A6@amazon.com"]["doc_capped"] is False  # "Spin chair six. Type: CHAIR." is 28 characters
    assert meta["counts"]["capped_documents"] == sum(p["doc_capped"] for p in capped.values())
    assert meta["max_doc_text_bytes"] == max(len(p["doc_text"].encode()) for p in capped.values())


def test_byte_cap_is_applied_to_wide_characters(tmp_path: Path) -> None:
    config = make_config(tmp_path, doc_char_cap=2000, doc_byte_cap=4096)
    raw = standard_raw(tmp_path)
    raw.listings[0]["item_name"] = tagged(("en_US", "中" * 2000))
    meta = run(raw, config)
    product = next(p for p in read_products(config) if p["product_id"] == "A1@amazon.com")
    assert product["doc_capped"] and len(product["doc_text"].encode()) <= 4096
    assert meta["max_doc_text_bytes"] <= 4096


# --- catalog images --------------------------------------------------------------------------


def test_small_images_are_hard_linked_or_re_encoded(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    meta = run(standard_raw(tmp_path), config)
    out = prepared_dir(config) / "catalog_small"
    raw_small = tmp_path / "data" / "raw" / "images" / "small"
    for image_id in ("i1", "i9", "i12"):  # baseline RGB and greyscale JPEGs, no rotation
        assert os.path.samefile(raw_small / small_path(image_id), out / f"{image_id}.jpg")
    for image_id, ext in (("i5", "png"), ("i6", "jpg"), ("i7", "jpg"), ("i8", "jpg")):
        assert not os.path.samefile(raw_small / small_path(image_id, ext), out / f"{image_id}.jpg")
    assert meta["counts"]["re_encoded_small_images"] == 4
    with Image.open(out / "i9.jpg") as grey:
        assert grey.mode == "L"  # only hard-linked small images can be greyscale
    for image_id in ("i5", "i6", "i7", "i8"):
        with Image.open(out / f"{image_id}.jpg") as image:
            assert image.format == "JPEG" and image.mode == "RGB" and not image.info.get("progressive")


def test_cmyk_small_image_is_re_encoded_not_linked(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(standard_raw(tmp_path), config)
    source = tmp_path / "data" / "raw" / "images" / "small" / small_path("i6")
    destination = prepared_dir(config) / "catalog_small" / "i6.jpg"
    assert not os.path.samefile(source, destination)
    with Image.open(destination) as image:
        assert image.mode == "RGB"


def test_rgba_transparency_becomes_white(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(standard_raw(tmp_path), config)
    with Image.open(prepared_dir(config) / "catalog_small" / "i5.jpg") as image:
        assert min(image.convert("RGB").getpixel((32, 24))) >= 250


def test_exif_rotated_small_image_is_upright(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(standard_raw(tmp_path), config)
    with Image.open(prepared_dir(config) / "catalog_small" / "i8.jpg") as image:
        assert image.size == (48, 64)  # stored 64 x 48 with orientation 6
        assert image.getexif().get(ORIENTATION) in (None, 1)
    row = next(r for r in read_csv(prepared_dir(config) / "catalog_images.csv") if r["image_id"] == "i8")
    assert (row["width"], row["height"]) == ("48", "64")


def test_catalog_images_csv_rows(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(standard_raw(tmp_path), config)
    out = prepared_dir(config)
    rows = read_csv(out / "catalog_images.csv")
    assert list(rows[0]) == ["image_id", "product_id", "resolution", "path", "width", "height", "bytes", "sha512"]
    assert [(r["product_id"], r["image_id"], r["resolution"]) for r in rows] == sorted(
        (r["product_id"], r["image_id"], r["resolution"]) for r in rows
    )
    assert {r["resolution"] for r in rows} == {"small"}  # full and small are both at small resolution
    assert len(rows) == 1 + 1 + 5 + 1 + 1  # A1.ca, A1.com, A4, A6, A7
    for row in rows:
        data = (out / row["path"]).read_bytes()
        assert row["path"] == f"catalog_small/{row['image_id']}.jpg"
        assert int(row["bytes"]) == len(data) and row["sha512"] == hashlib.sha512(data).hexdigest()
        with Image.open(out / row["path"]) as image:
            assert (int(row["width"]), int(row["height"])) == image.size


# --- original resolution ---------------------------------------------------------------------


def originals_raw(tmp_path: Path) -> Raw:
    raw = standard_raw(tmp_path)
    raw.originals = {
        "i1": image_bytes((1000, 600)),
        "i5": image_bytes((300, 200), mode="RGBA", format="PNG"),
        "i7": b"truncated original",  # unreadable: falls back to small
        "i8": image_bytes((1200, 800), orientation=6),
        "i9": image_bytes((600, 20), mode="L"),  # valid in small, too narrow in original: falls back
        "i12": image_bytes((300, 200)),
    }
    return raw


def test_original_images_are_resized_to_512_and_fall_back_to_small(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="original")
    meta = run(originals_raw(tmp_path), config)
    out = prepared_dir(config)
    rows = {(r["image_id"], r["product_id"], r["resolution"]): r for r in read_csv(out / "catalog_images.csv")}

    big = rows[("i1", "A1@amazon.com", "original")]
    assert big["path"] == "catalog_512/i1.jpg" and (big["width"], big["height"]) == ("512", "307")
    rotated = rows[("i8", "A4@amazon.com", "original")]
    assert (rotated["width"], rotated["height"]) == ("341", "512")  # upright: portrait
    with Image.open(out / "catalog_512" / "i12.jpg") as image:
        assert image.size == (300, 200)  # never upscaled
    with Image.open(out / "catalog_512" / "i5.jpg") as image:
        assert min(image.convert("RGB").getpixel((150, 100))) >= 250  # transparency is white

    for image_id, product_id in (("i9", "A4@amazon.com"), ("i7", "A4@amazon.com"), ("i6", "A4@amazon.com"), ("i13", "A7@amazon.com")):
        fallback = rows[(image_id, product_id, "original")]  # too narrow, unreadable, absent, absent
        small = rows[(fallback["image_id"], fallback["product_id"], "small")]
        assert fallback["path"] == small["path"] == f"catalog_small/{image_id}.jpg"
        assert {k: fallback[k] for k in ("width", "height", "bytes", "sha512")} == {
            k: small[k] for k in ("width", "height", "bytes", "sha512")
        }
    assert meta["counts"]["original_fallbacks"] == 4  # i9, i7, i6, i13


def test_original_fallback_count_is_per_image(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="original")
    meta = run(originals_raw(tmp_path), config)
    out = prepared_dir(config)
    rows = read_csv(out / "catalog_images.csv")
    fallbacks = {r["image_id"] for r in rows if r["resolution"] == "original" and r["path"].startswith("catalog_small/")}
    assert meta["counts"]["original_fallbacks"] == len(fallbacks)
    assert not (out / "catalog_512" / "i7.jpg").exists() and not (out / "catalog_512" / "i9.jpg").exists()


def test_full_membership_is_the_same_with_or_without_originals(tmp_path: Path) -> None:
    members: dict[str, list[str]] = {}
    for name, full, with_originals in (("small", "small", False), ("none", "original", False), ("some", "original", True)):
        config = make_config(tmp_path / name, full=full)
        raw = originals_raw(tmp_path / name) if with_originals else standard_raw(tmp_path / name)
        run(raw, config)
        members[name] = [p["product_id"] for p in read_products(config)]
        excluded = [(r["entity"], r["id"], r["reason"]) for r in read_csv(prepared_dir(config) / "exclusions.csv")]
        members[name + "-excluded"] = [" ".join(row) for row in excluded]
    assert members["small"] == members["none"] == members["some"] == GALLERY
    assert members["small-excluded"] == members["none-excluded"] == members["some-excluded"]


def test_no_original_rows_for_small_galleries_at_small(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="small", small="small")
    run(originals_raw(tmp_path), config)
    assert not (prepared_dir(config) / "catalog_512").exists() or not list((prepared_dir(config) / "catalog_512").iterdir())
    assert {r["resolution"] for r in read_csv(prepared_dir(config) / "catalog_images.csv")} == {"small"}


def test_gallery_switched_to_original_without_fetch_fails(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="original")
    raw = standard_raw(tmp_path)
    raw.manifest_skip = frozenset({"i12"})  # the manifest says nothing about this original
    raw.write()
    with pytest.raises(PrepareError, match="i12"):
        run_prepare(config)


def test_small_galleries_at_original_wait_for_the_group_step(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="small", small="original")
    raw = standard_raw(tmp_path)
    raw.write()
    with pytest.raises(PrepareError, match="small"):
        run_prepare(config)


# --- files and reruns ------------------------------------------------------------------------


def test_running_prepare_twice_gives_byte_identical_files(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="original")
    raw = originals_raw(tmp_path)
    run(raw, config)
    first = snapshot(prepared_dir(config))
    run_prepare(config)
    assert snapshot(prepared_dir(config)) == first
    # a fresh directory from the same raw data gives the same bytes too
    other = make_config(tmp_path / "other", full="original")
    shutil.copytree(config.paths.data_dir / "raw", other.paths.data_dir / "raw")
    run_prepare(other)
    assert snapshot(prepared_dir(other)) == first  # prepare_meta.json included


def test_prepare_meta_has_no_time_of_the_run(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    meta = run(standard_raw(tmp_path), config)
    assert "prepared_at" not in meta


def test_prepare_leaves_the_raw_data_untouched(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="original")
    raw = originals_raw(tmp_path)
    raw.write()
    before = snapshot(raw.root)
    run_prepare(config)
    assert snapshot(raw.root) == before
    assert {p.name for p in (tmp_path / "data").iterdir()} == {"raw", "prepared"}


def test_stale_catalog_files_are_removed(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = standard_raw(tmp_path)
    run(raw, config)
    stale = prepared_dir(config) / "catalog_small" / "old.jpg"
    stale.write_bytes(b"left over")
    run_prepare(config)
    assert not stale.exists() and (prepared_dir(config) / "catalog_small" / "i1.jpg").exists()


def test_prepare_meta_content(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="original")
    meta = run(originals_raw(tmp_path), config)
    assert json.loads((prepared_dir(config) / "prepare_meta.json").read_text(encoding="utf-8")) == meta
    assert meta["seed"] == config.seed and meta["pillow_version"] == PIL.__version__
    assert meta["settings"] == {
        "doc_char_cap": 2000, "doc_byte_cap": 4096, "min_image_side": 32, "query_long_side": 768,
        "original_long_side": 512, "catalog_images": {"full": "original", "small": "small"},
    }  # fmt: skip
    counts = meta["counts"]
    assert counts["gallery_products"] == len(GALLERY)
    assert counts["catalog_images"] == len(read_csv(prepared_dir(config) / "catalog_images.csv"))
    assert counts["excluded"] == {"product": 4, "image": 3, "group": 0, "render": 0, "spin_frame": 0}
    assert set(meta["source_checksums"]) == {
        "abo-listings.tar", "abo-images-small.tar", "abo-mvr.csv.xz", "images.csv.gz", "fetch_manifest.csv",
    }  # fmt: skip
    assert meta["source_checksums"]["abo-listings.tar"] == hashlib.sha256(b"listings tar").hexdigest()


def test_missing_raw_input_is_reported(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = standard_raw(tmp_path)
    raw.write()
    (raw.root / "benchmarks" / "abo-mvr.csv.xz").unlink()
    with pytest.raises(PrepareError, match="abo-mvr.csv.xz"):
        run_prepare(config)


def test_exclusion_reasons_are_the_named_constants(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run(standard_raw(tmp_path), config)
    reasons = {row["reason"] for row in read_csv(prepared_dir(config) / "exclusions.csv")}
    assert reasons == {
        prepare.REASON_NO_ENGLISH_ITEM_NAME, prepare.REASON_TWO_MVR_GROUPS, prepare.REASON_NO_VALID_IMAGE, prepare.REASON_INVALID,
    }  # fmt: skip
    assert prepare.REASON_ABSENT == "absent"
    assert (prepare.REASON_NO_ENGLISH_ITEM_NAME, prepare.REASON_TWO_MVR_GROUPS, prepare.REASON_NO_VALID_IMAGE) == (
        "no_english_item_name", "two_mvr_groups", "no_valid_image",
    )  # fmt: skip


def test_fetch_and_prepare_agree_on_an_item_name_that_is_empty_after_cleaning(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="original")
    raw = standard_raw(tmp_path)
    raw.add_small("i14", image_bytes())
    raw.listings.append(listing_row("A9", tagged(("en_US", " . ")), ["i14"]))
    raw.write()
    spins = raw.root / "spins" / "metadata"
    spins.mkdir(parents=True)
    rows = "".join(f"s1,{az},f{az},48,64,s1/s1_{az}.jpg\n" for az in range(9, 28, 3))
    (spins / "spins.csv.gz").write_bytes(gzip.compress(("spin_id,azimuth,image_id,height,width,path\n" + rows).encode()))
    selection = select_candidates_for_fetch(raw.root, config)
    assert "i14" not in {obj.image_id for obj in selection.originals}
    assert "A9@amazon.com" not in {obj.product_id for obj in selection.originals}
    assert {obj.image_id for obj in selection.originals} == {"i1", "i5", "i6", "i7", "i8", "i9", "i12", "i13"}
    run_prepare(config)
    assert [p["product_id"] for p in read_products(config)] == GALLERY
    assert ("product", "A9@amazon.com", "no_english_item_name") in {
        (r["entity"], r["id"], r["reason"]) for r in read_csv(prepared_dir(config) / "exclusions.csv")
    }


def test_product_reasons_are_tested_in_order_one_per_listing(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    raw = standard_raw(tmp_path)
    raw.listings += [
        listing_row("B1", tagged(("de_DE", "Stuhl")), ["i10", "i11"]),  # not English, and its images span two groups
        listing_row("B3", tagged(("en_US", "Chair")), ["i2", "i3"]),  # two groups, and no valid image either
    ]
    raw.image_groups["i2"] = ("G1", "train")
    raw.image_groups["i3"] = ("G2", "train")
    run(raw, config)
    rows = [(r["id"], r["reason"]) for r in read_csv(prepared_dir(config) / "exclusions.csv") if r["entity"] == "product"]
    assert [reason for pid, reason in rows if pid == "B1@amazon.com"] == ["no_english_item_name"]
    assert [reason for pid, reason in rows if pid == "B3@amazon.com"] == ["two_mvr_groups"]


def test_a_fetched_original_missing_from_raw_is_an_error(tmp_path: Path) -> None:
    config = make_config(tmp_path, full="original")
    raw = originals_raw(tmp_path)
    raw.write()
    (raw.root / "images" / "original" / small_path("i12")).unlink()
    with pytest.raises(PrepareError, match="images/original/.*i12"):
        run_prepare(config)
