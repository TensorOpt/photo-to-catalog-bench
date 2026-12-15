"""Index hash, directory names, gallery rows and build planning (DESIGN.md §4.8, §9.3, §9.6, §9.4 `index`)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from benchmark.common.determinism import canonical_json
from benchmark.config import ConfigError
from benchmark.datasets.prepared import PreparedDataError
from benchmark.index import (
    PREPROCESS_NONE,
    SETTINGS_KEYS,
    IndexSettings,
    cohere_index_settings,
    expected_settings,
    index_directory,
    plan_build,
    read_gallery_rows,
    settings_from_meta,
)
from benchmark.providers.inference import CohereEmbedder
from tests.unit.index_world import (
    DIM,
    PRICES_YAML,
    build_prepared,
    load_world_config,
    load_world_prices,
    product_id,
)
from tests.unit.test_cohere_connectors import FakeHttp


def image_settings(**overrides: Any) -> IndexSettings:
    fields: dict[str, Any] = {
        "index": "image", "gallery": "full", "resolution": "small", "model_id": "embed-v5.0-pro",
        "model_revision": None, "dimension": 1536, "input_type": "search_document", "preprocess": {"mode": "none"},
        "doc_char_cap": None, "doc_byte_cap": None, "doc_template_sha256": None, "gallery_data_sha256": "ab" * 32,
    }  # fmt: skip
    return IndexSettings(**{**fields, **overrides})


def text_settings(**overrides: Any) -> IndexSettings:
    fields: dict[str, Any] = {
        "index": "text", "resolution": None, "preprocess": None, "doc_char_cap": 2000, "doc_byte_cap": 4096,
        "doc_template_sha256": "cd" * 32,
    }  # fmt: skip
    return image_settings(**{**fields, **overrides})


# --- the hash and the directory name -----------------------------------------------------------------------------------


def test_the_hashed_object_has_exactly_the_documented_keys() -> None:
    assert list(image_settings().as_meta_fields()) == list(SETTINGS_KEYS)
    assert set(SETTINGS_KEYS) == {
        "index", "gallery", "resolution", "model_id", "model_revision", "dimension", "input_type", "preprocess",
        "doc_char_cap", "doc_byte_cap", "doc_template_sha256", "gallery_data_sha256",
    }  # fmt: skip


def test_cfg8_is_the_first_8_hex_of_the_sha256_of_the_canonical_json() -> None:
    settings = image_settings()
    expected = hashlib.sha256(canonical_json(settings.as_meta_fields()).encode()).hexdigest()[:8]
    assert settings.cfg8 == expected
    assert len(settings.cfg8) == 8


def test_directory_names_follow_the_design(tmp_path: Path) -> None:
    image = image_settings()
    assert image.index_id == f"image-full-small-embed-v5.0-pro-{image.cfg8}"
    text = text_settings(gallery="small-mvr")
    assert text.index_id == f"text-small-mvr-embed-v5.0-pro-{text.cfg8}"  # a text index has no resolution
    assert index_directory(tmp_path, image) == tmp_path / image.index_id
    slashed = image_settings(model_id="facebook/dinov2-large")
    assert slashed.index_id == f"image-full-small-facebook--dinov2-large-{slashed.cfg8}"


@pytest.mark.parametrize(
    "change",
    [
        {"gallery": "small-mvr"},
        {"resolution": "original"},
        {"model_id": "embed-v6"},
        {"model_revision": "abc123"},
        {"dimension": 1024},
        {"input_type": "search_query"},
        {"preprocess": {"mode": "pad", "size": 224, "pad_rgb": [255, 255, 255], "resample": 3}},
        {"gallery_data_sha256": "cd" * 32},
    ],
)
def test_every_image_ingredient_changes_the_hash(change: dict[str, Any]) -> None:
    assert image_settings(**change).cfg8 != image_settings().cfg8


@pytest.mark.parametrize(
    "change",
    [
        {"doc_char_cap": 1000},
        {"doc_byte_cap": 2048},
        {"doc_template_sha256": "ef" * 32},
        {"dimension": 1024},
        {"gallery_data_sha256": "cd" * 32},
        {"model_revision": "abc123"},
    ],
)
def test_every_text_ingredient_changes_the_hash(change: dict[str, Any]) -> None:
    assert text_settings(**change).cfg8 != text_settings().cfg8


def test_preprocess_is_hashed_as_data_not_by_identity() -> None:
    assert image_settings(preprocess=dict(PREPROCESS_NONE)).cfg8 == image_settings().cfg8
    padded = {"mode": "pad", "size": 224, "pad_rgb": [255, 255, 255], "resample": 3}
    assert image_settings(preprocess=padded).as_meta_fields()["preprocess"] == padded
    json.dumps(image_settings(preprocess=padded).as_meta_fields())  # plain JSON data, no frozen containers


def test_unknown_index_kind_and_gallery_are_rejected() -> None:
    with pytest.raises(ValueError, match="index kind"):
        image_settings(index="audio")
    with pytest.raises(ValueError, match="gallery"):
        image_settings(gallery="medium")


# --- the gallery rows ------------------------------------------------------------------------------------------------


def test_text_rows_are_the_gallery_products_sorted_by_product_id(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_products=6)
    full = read_gallery_rows(prepared, index="text", gallery="full", resolution=None)
    assert [row.entry_id for row in full.rows] == [product_id(i) for i in range(6)]
    assert all(row.entry_id == row.product_id for row in full.rows)
    small = read_gallery_rows(prepared, index="text", gallery="small-mvr", resolution=None)
    assert [row.entry_id for row in small.rows] == [product_id(i) for i in range(4)]
    assert full.load_inputs(full.rows[:2]) == ["document 0", "document 1"]


def test_image_rows_are_sorted_by_image_then_product_and_filtered_by_resolution(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_products=6, original=True)
    small = read_gallery_rows(prepared, index="image", gallery="small-mvr", resolution="small")
    assert [(row.product_id, row.entry_id) for row in small.rows] == [
        (product_id(i), f"img{i}{suffix}") for i in range(4) for suffix in ("a", "b")
    ]  # sorted by image_id, which here also orders the products
    assert small.rows[0].source == "catalog_small/img0a.jpg"
    original = read_gallery_rows(prepared, index="image", gallery="small-mvr", resolution="original")
    assert original.rows[0].source == "catalog_512/img0a.jpg"
    assert original.data_sha256 != small.data_sha256  # other files, other SHA-512


def test_an_image_shared_by_two_products_is_two_rows_with_one_content(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_products=3, shared_image=True)
    gallery = read_gallery_rows(prepared, index="image", gallery="full", resolution="small")
    shared = [row for row in gallery.rows if row.entry_id == "img0a"]
    assert [row.product_id for row in shared] == [product_id(0), product_id(1)]  # then by product_id
    assert shared[0].content_id == shared[1].content_id


def test_an_empty_gallery_is_refused(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_products=3)
    with pytest.raises(PreparedDataError, match="small-spin"):
        read_gallery_rows(prepared, index="text", gallery="small-spin", resolution=None)


def test_a_gallery_product_without_an_image_at_the_resolution_is_refused(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_products=3)  # no original rows
    with pytest.raises(PreparedDataError, match=r"original.*P000@amazon\.com"):
        read_gallery_rows(prepared, index="image", gallery="full", resolution="original")


def test_a_changed_image_file_is_refused_when_its_bytes_are_loaded(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_products=2)
    gallery = read_gallery_rows(prepared, index="image", gallery="full", resolution="small")
    assert gallery.load_inputs(gallery.rows[:1]) == [b"IMG:img0a"]
    (prepared / "catalog_small" / "img0a.jpg").write_bytes(b"changed")
    with pytest.raises(PreparedDataError, match="img0a"):
        gallery.load_inputs(gallery.rows[:1])


def test_the_text_data_hash_follows_doc_text_and_ignores_order(tmp_path: Path) -> None:
    first = read_gallery_rows(build_prepared(tmp_path / "a", n_products=5), index="text", gallery="full", resolution=None)
    again = read_gallery_rows(build_prepared(tmp_path / "b", n_products=5), index="text", gallery="full", resolution=None)
    assert first.data_sha256 == again.data_sha256
    changed = read_gallery_rows(
        build_prepared(tmp_path / "c", n_products=5, texts={product_id(2): "other"}), index="text", gallery="full", resolution=None
    )
    assert changed.data_sha256 != first.data_sha256
    expected = hashlib.sha256(
        canonical_json([[product_id(i), hashlib.sha256(f"document {i}".encode()).hexdigest()] for i in range(5)]).encode()
    ).hexdigest()
    assert first.data_sha256 == expected


def test_the_image_data_hash_follows_the_image_bytes_and_ids(tmp_path: Path) -> None:
    first = read_gallery_rows(build_prepared(tmp_path / "a", n_products=3), index="image", gallery="full", resolution="small")
    other = read_gallery_rows(
        build_prepared(tmp_path / "b", n_products=3, salt="x"), index="image", gallery="full", resolution="small"
    )
    assert other.data_sha256 != first.data_sha256


# The settings of the two Cohere indexes built on 2026-12-14, copied from their index_meta.json (the hash inputs need no
# data/): the device key is absent for a Cohere index, so the built directories keep their names (DESIGN.md §4.8).
BUILT_TEXT_FULL = {
    "index": "text", "gallery": "full", "resolution": None, "model_id": "embed-v5.0-pro", "model_revision": None, "dimension": 2048,
    "input_type": "search_document", "preprocess": None, "doc_char_cap": 2000, "doc_byte_cap": 4096,
    "doc_template_sha256": "99f088896e83e3243fd7e3f0ba0e2dc3a8040927832b84dbb6132e9392f12a71",
    "gallery_data_sha256": "3db605e0432ebcf9978d22d57ef8192e7fac1e14b5ffe6f95c2e6f2668fb67a3",
}  # fmt: skip
BUILT_IMAGE_FULL_SMALL = {
    "index": "image", "gallery": "full", "resolution": "small", "model_id": "embed-v5.0-pro", "model_revision": None, "dimension": 2048,
    "input_type": "search_document", "preprocess": {"mode": "none"}, "doc_char_cap": None, "doc_byte_cap": None,
    "doc_template_sha256": None, "gallery_data_sha256": "452bac7a2fbd02e4e05a331f05c1d71e77552a0a81fb773660fcb50822b39756",
}  # fmt: skip


@pytest.mark.parametrize(
    ("fields", "index_id"),
    [(BUILT_TEXT_FULL, "text-full-embed-v5.0-pro-f42dda98"), (BUILT_IMAGE_FULL_SMALL, "image-full-small-embed-v5.0-pro-bf1828c4")],
)
def test_a_cohere_index_keeps_the_hash_of_the_directories_built_before_the_device_key(fields: dict[str, Any], index_id: str) -> None:
    settings = IndexSettings(**fields)
    assert settings.index_id == index_id
    assert "device" not in settings.as_meta_fields()
    assert settings_from_meta({**fields, "index_id": index_id}, Path("x")).index_id == index_id


# --- settings from config and prepared data ---------------------------------------------------------------------------


def test_cohere_text_settings_come_from_the_config(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path)
    config = load_world_config(tmp_path)
    settings = expected_settings(config, prepared, index="text", gallery="full")
    template = Path(config.dataset.doc_template).read_bytes()
    assert settings.as_meta_fields() == {
        "index": "text", "gallery": "full", "resolution": None, "model_id": "embed-v5.0-pro", "model_revision": None,
        "dimension": DIM, "input_type": "search_document", "preprocess": None, "doc_char_cap": 2000,
        "doc_byte_cap": 4096, "doc_template_sha256": hashlib.sha256(template).hexdigest(),
        "gallery_data_sha256": read_gallery_rows(prepared, index="text", gallery="full", resolution=None).data_sha256,
    }  # fmt: skip


def test_cohere_image_settings_come_from_the_config_and_the_gallery_resolution(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path)
    config = load_world_config(tmp_path)
    settings = expected_settings(config, prepared, index="image", gallery="small-mvr")
    fields = settings.as_meta_fields()
    assert fields["resolution"] == "small"  # defaults.catalog_images.small
    assert fields["preprocess"] == {"mode": "none"}
    assert (fields["doc_char_cap"], fields["doc_byte_cap"], fields["doc_template_sha256"]) == (None, None, None)
    assert fields["input_type"] == "search_document" and fields["model_revision"] is None


@pytest.mark.parametrize("index", ["text", "image"])
def test_the_rate_limit_is_in_no_index_hash_and_no_cache_scope(tmp_path: Path, index: str) -> None:
    prepared = build_prepared(tmp_path)
    plain = load_world_config(tmp_path)
    limited = load_world_config(tmp_path, rate_limit_per_min=(120.0, 30.0))
    assert limited.http.index_rate_limit_per_min.text is not None  # the two configs differ in the setting only
    prices = load_world_prices(tmp_path)
    assert expected_settings(limited, prepared, index=index, gallery="full").cfg8 == expected_settings(plain, prepared, index=index, gallery="full").cfg8
    assert plan_build(limited, prices, index=index, gallery="full").directory == plan_build(plain, prices, index=index, gallery="full").directory
    scopes = [CohereEmbedder(c.models.embed, FakeHttp(lambda _p: {}), timeout_s=1.0, via_proxy=False).cache_scope(f"embed_{index}", c.proxy) for c in (plain, limited)]
    assert scopes[0] == scopes[1]


def test_the_resolution_of_the_full_gallery_follows_defaults_catalog_images_full(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, original=True)
    config = load_world_config(tmp_path)
    config = replace(config, defaults=replace(config.defaults, catalog_images=replace(config.defaults.catalog_images, full="original")))
    assert expected_settings(config, prepared, index="image", gallery="full").resolution == "original"
    assert expected_settings(config, prepared, index="image", gallery="small-mvr").resolution == "small"


def test_an_image_index_does_not_change_with_the_document_caps(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path)
    config = load_world_config(tmp_path)
    capped = replace(config, dataset=replace(config.dataset, doc_char_cap=1000))
    assert (
        expected_settings(capped, prepared, index="image", gallery="full").cfg8
        == expected_settings(config, prepared, index="image", gallery="full").cfg8
    )
    rows = read_gallery_rows(prepared, index="text", gallery="full", resolution=None)
    assert (
        cohere_index_settings(capped, rows, index="text", gallery="full").cfg8
        != cohere_index_settings(config, rows, index="text", gallery="full").cfg8
    )


def test_a_null_output_dimension_is_refused(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path)
    config = load_world_config(tmp_path, dimension=None)
    with pytest.raises(ConfigError, match="output_dimension"):
        expected_settings(config, prepared, index="text", gallery="full")
    gallery = read_gallery_rows(prepared, index="text", gallery="full", resolution=None)
    with pytest.raises(ConfigError, match="output_dimension"):
        cohere_index_settings(config, gallery, index="text", gallery="full")


def test_prepare_with_another_seed_changes_the_directory(tmp_path: Path) -> None:
    config = load_world_config(tmp_path)
    old = expected_settings(config, build_prepared(tmp_path / "a"), index="text", gallery="full")
    new = expected_settings(config, build_prepared(tmp_path / "b", salt="-other"), index="text", gallery="full")
    assert old.gallery_data_sha256 != new.gallery_data_sha256
    assert index_directory(tmp_path, old) != index_directory(tmp_path, new)


# --- planning ----------------------------------------------------------------------------------------------------------


def test_a_plan_has_the_directory_the_price_and_the_token_field(tmp_path: Path) -> None:
    build_prepared(tmp_path)
    config = load_world_config(tmp_path)
    prices = load_world_prices(tmp_path)
    text = plan_build(config, prices, index="text", gallery="full")
    assert text.directory == config.paths.index_dir / text.settings.index_id
    assert (text.usage_field, text.price, text.usage_per_price, text.seed) == ("input_tokens", 2.0, 1_000_000.0, config.seed)
    image = plan_build(config, prices, index="image", gallery="full")
    assert (image.usage_field, image.price) == ("image_tokens", 4.0)  # the image price


def test_a_null_batch_size_image_is_refused_for_the_image_index_only(tmp_path: Path) -> None:
    build_prepared(tmp_path)
    config = load_world_config(tmp_path, batch_image=None)
    prices = load_world_prices(tmp_path)
    with pytest.raises(ConfigError, match="batch_size_image"):
        plan_build(config, prices, index="image", gallery="full")
    plan_build(config, prices, index="text", gallery="full")


@pytest.mark.parametrize(
    ("index", "prices", "missing"),
    [
        ("text", PRICES_YAML.replace("input: 2.0", "input: null"), "embed-v5.0-pro.input"),
        ("image", PRICES_YAML.replace("image_input: 4.0", "image_input: null"), "embed-v5.0-pro.image_input"),
        ("text", "currency: USD\nmodels: {}\ngpu: {type: null, price_per_hour: null, source: null, looked_up: null}\ntraffic_scenarios: {queries_per_day: [1000]}\n", "no entry"),
        ("text", PRICES_YAML.replace("unit: per_1m_tokens", "unit: null"), "embed-v5.0-pro.unit"),
    ],
)
def test_missing_prices_are_refused(tmp_path: Path, index: str, prices: str, missing: str) -> None:
    build_prepared(tmp_path)
    config = load_world_config(tmp_path)
    with pytest.raises(ConfigError, match=missing.replace(".", r"\.")):
        plan_build(config, load_world_prices(tmp_path, prices), index=index, gallery="full")


def test_a_text_index_needs_no_image_price(tmp_path: Path) -> None:
    build_prepared(tmp_path)
    config = load_world_config(tmp_path)
    prices = load_world_prices(tmp_path, PRICES_YAML.replace("image_input: 4.0", "image_input: null"))
    plan_build(config, prices, index="text", gallery="full")


def test_a_per_search_unit_price_cannot_price_embedding_tokens(tmp_path: Path) -> None:
    build_prepared(tmp_path)
    config = load_world_config(tmp_path)
    prices = load_world_prices(tmp_path, PRICES_YAML.replace("per_1m_tokens", "per_1k_search_units"))
    with pytest.raises(ConfigError, match="per_1m_tokens"):
        plan_build(config, prices, index="text", gallery="full")


def test_prepared_data_older_than_the_config_is_refused_for_the_text_index(tmp_path: Path) -> None:
    build_prepared(tmp_path, doc_char_cap=1000)
    config = load_world_config(tmp_path)
    prices = load_world_prices(tmp_path)
    with pytest.raises(ConfigError, match="doc_char_cap"):
        plan_build(config, prices, index="text", gallery="full")
    plan_build(config, prices, index="image", gallery="full")  # the caps are not part of an image index


def test_an_unfinished_prepare_is_refused(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path)
    (prepared / "prepare_meta.json").unlink()
    with pytest.raises(PreparedDataError, match="prepare_meta.json"):
        plan_build(load_world_config(tmp_path), load_world_prices(tmp_path), index="text", gallery="full")


def test_an_unknown_gallery_or_index_is_refused(tmp_path: Path) -> None:
    build_prepared(tmp_path)
    config = load_world_config(tmp_path)
    prices = load_world_prices(tmp_path)
    with pytest.raises(ValueError, match="gallery"):
        plan_build(config, prices, index="text", gallery="medium")
    with pytest.raises(ValueError, match="index kind"):
        plan_build(config, prices, index="audio", gallery="full")
