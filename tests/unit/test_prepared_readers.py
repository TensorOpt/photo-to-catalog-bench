"""Readers of ``data/prepared/`` for the commands after prepare (DESIGN.md §3.7)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from benchmark.common.models import CatalogImage, sha512_hex
from benchmark.config import Config, ConfigError, load_config
from benchmark.datasets.prepared import (
    GALLERIES,
    SMALL_MVR,
    SMALL_SPIN,
    PreparedDataError,
    check_doc_caps,
    check_rerank_guard,
    load_query_image,
    read_catalog_images,
    read_prepare_meta,
    read_products,
    read_queries,
)
from tests.unit.verify_world import IMAGE_PREFIX, build_prepared, doc_text, product_id


def test_read_prepare_meta_returns_the_recorded_object(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, max_doc_text_bytes=321)
    meta = read_prepare_meta(prepared)
    assert meta["max_doc_text_bytes"] == 321
    assert meta["settings"]["doc_char_cap"] == 2000


def test_read_prepare_meta_requires_the_file(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, with_meta=False)
    with pytest.raises(PreparedDataError, match="prepare_meta.json"):
        read_prepare_meta(prepared)


@pytest.mark.parametrize("text", ["[1, 2]", "not json", ""])
def test_read_prepare_meta_rejects_anything_but_a_json_object(tmp_path: Path, text: str) -> None:
    prepared = build_prepared(tmp_path)
    (prepared / "prepare_meta.json").write_text(text)
    with pytest.raises(PreparedDataError, match="prepare_meta.json"):
        read_prepare_meta(prepared)


def test_read_products_returns_every_row_sorted(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_products=6)
    products = read_products(prepared)
    assert [p.product_id for p in products] == [product_id(i) for i in range(6)]
    first = products[0]
    assert first.group_id == "G000" and first.doc_text == doc_text(product_id(0))
    assert first.image_ids == ("img0",) and first.small_galleries == ()


def test_read_products_requires_the_file(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path)
    (prepared / "products.jsonl").unlink()
    with pytest.raises(PreparedDataError, match="products.jsonl"):
        read_products(prepared)


def test_read_queries_filters_by_role_and_sorts_by_query_id(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_measured=4)
    measured = read_queries(prepared, "mvr", "measured")
    smoke = read_queries(prepared, "mvr", "smoke")
    assert len(measured) == 4 and len(smoke) == 2
    assert [q.query_id for q in measured] == sorted(q.query_id for q in measured)
    assert {q.role for q in measured} == {"measured"}
    assert measured[0].product_id == product_id(0) and measured[0].group_id == "G000"


def test_read_queries_reads_the_image_columns_and_the_empty_cells_as_none(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_measured=2)
    first = read_queries(prepared, "mvr", "measured")[0]
    assert (first.view_id, first.frame_index) == ("v", None)  # an MVR query has a view and no frame
    assert (first.width, first.height) == (1, 1) and first.bytes == len(IMAGE_PREFIX + first.product_id.encode())


def test_read_queries_reads_a_spin_frame_and_no_view(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_measured=2)
    text = (prepared / "queries_mvr.csv").read_text()
    spin = text.replace(",v,", ",,").replace(",e,,", ",e,6,")  # view_id emptied, frame_index set
    (prepared / "queries_spin.csv").write_text(spin)
    first = read_queries(prepared, "spin", "measured")[0]
    assert (first.view_id, first.frame_index) == (None, 6)


def test_read_queries_refuses_a_cell_that_is_not_a_number(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_measured=2)
    path = prepared / "queries_mvr.csv"
    header, *rows = path.read_text().splitlines()
    columns = header.split(",")
    broken = rows[0].split(",")
    broken[columns.index("width")] = "wide"
    path.write_text("\n".join([header, ",".join(broken), *rows[1:]]) + "\n")
    with pytest.raises(PreparedDataError, match="not a query table"):
        read_queries(prepared, "mvr", "measured")


def test_read_queries_requires_the_file(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path)
    with pytest.raises(PreparedDataError, match="queries_spin.csv"):
        read_queries(prepared, "spin", "measured")


def test_read_queries_rejects_unknown_set_and_role(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path)
    with pytest.raises(ValueError, match="query set"):
        read_queries(prepared, "nope", "measured")
    with pytest.raises(ValueError, match="role"):
        read_queries(prepared, "mvr", "nope")


def test_load_query_image_returns_the_checked_bytes(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path)
    row = read_queries(prepared, "mvr", "measured")[0]
    image = load_query_image(prepared, row)
    assert image.query_id == row.query_id
    assert image.image_bytes == IMAGE_PREFIX + row.product_id.encode()
    assert image.sha512 == row.sha512 == sha512_hex(image.image_bytes)


def test_load_query_image_refuses_a_changed_file(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, corrupt_image_of=product_id(0))
    row = read_queries(prepared, "mvr", "measured")[0]
    with pytest.raises(PreparedDataError, match="SHA-512"):
        load_query_image(prepared, row)


def test_load_query_image_refuses_a_missing_file(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path)
    row = read_queries(prepared, "mvr", "measured")[0]
    (prepared / row.query_path).unlink()
    with pytest.raises(PreparedDataError, match=row.query_id):
        load_query_image(prepared, row)


@pytest.mark.parametrize("line", ['{"product_id": "P1"}', "not json", "[1]"])
def test_read_products_rejects_a_row_that_is_not_a_product(tmp_path: Path, line: str) -> None:
    prepared = build_prepared(tmp_path)
    (prepared / "products.jsonl").write_text(line + "\n")
    with pytest.raises(PreparedDataError, match="line 1"):
        read_products(prepared)


def test_gallery_names_are_the_three_of_the_design() -> None:
    assert GALLERIES == ("full", SMALL_MVR, SMALL_SPIN) == ("full", "small-mvr", "small-spin")


def test_read_catalog_images_returns_the_rows_in_file_order(tmp_path: Path) -> None:
    from benchmark.io_csv import write_catalog_images_csv

    rows = [
        {"image_id": "i2", "product_id": "P2", "resolution": "small", "path": "catalog_small/i2.jpg", "width": 5, "height": 6, "bytes": 7, "sha512": "ab"},
        {"image_id": "i1", "product_id": "P1", "resolution": "original", "path": "catalog_512/i1.jpg", "width": 1, "height": 2, "bytes": 3, "sha512": "cd"},
    ]  # fmt: skip
    write_catalog_images_csv(rows, tmp_path)
    assert read_catalog_images(tmp_path) == [
        CatalogImage("i1", "P1", "original", "catalog_512/i1.jpg", 1, 2, 3, "cd"),
        CatalogImage("i2", "P2", "small", "catalog_small/i2.jpg", 5, 6, 7, "ab"),
    ]


def test_read_catalog_images_requires_a_readable_table(tmp_path: Path) -> None:
    with pytest.raises(PreparedDataError, match="catalog_images.csv"):
        read_catalog_images(tmp_path)
    (tmp_path / "catalog_images.csv").write_text("image_id,product_id\nx,y\n")
    with pytest.raises(PreparedDataError, match="catalog_images.csv"):
        read_catalog_images(tmp_path)
    (tmp_path / "catalog_images.csv").write_text(
        "image_id,product_id,resolution,path,width,height,bytes,sha512\nx,y,small,p,wide,1,2,z\n"
    )
    with pytest.raises(PreparedDataError, match="catalog_images.csv"):
        read_catalog_images(tmp_path)


def test_check_doc_caps_compares_both_caps_with_the_config() -> None:
    config = load_config(Path(__file__).resolve().parents[2] / "config.yaml")
    meta = {"settings": {"doc_char_cap": config.dataset.doc_char_cap, "doc_byte_cap": config.dataset.doc_byte_cap}}
    check_doc_caps(meta, config)
    for setting in ("doc_char_cap", "doc_byte_cap"):
        stale = {"settings": {**meta["settings"], setting: meta["settings"][setting] + 1}}
        with pytest.raises(ConfigError, match=setting):
            check_doc_caps(stale, config)
    with pytest.raises(ConfigError, match="prepare_meta.json has no integer settings.doc_char_cap"):
        check_doc_caps({"settings": {}}, config)


# --- the rerank guard ------------------------------------------------------------------------------


@pytest.fixture
def config() -> Config:
    return load_config(Path(__file__).resolve().parents[2] / "config.yaml")


def guard_config(config: Config, **rerank: Any) -> Config:
    return dataclasses.replace(config, models=dataclasses.replace(config.models, rerank=dataclasses.replace(config.models.rerank, **rerank)))


def meta_for(config: Config, max_bytes: int = 400, **settings: int) -> dict[str, Any]:
    caps = {"doc_char_cap": config.dataset.doc_char_cap, "doc_byte_cap": config.dataset.doc_byte_cap, **settings}
    return {"settings": caps, "max_doc_text_bytes": max_bytes}


def test_guard_passes_when_the_longest_document_and_query_budget_fit(config: Config) -> None:
    limit = config.models.rerank.max_tokens_per_doc
    check_rerank_guard(meta_for(config, limit), config)  # budget 0: exactly the limit fits
    check_rerank_guard(meta_for(config, limit - 100), guard_config(config, query_budget_tokens=100))


def test_guard_refuses_documents_plus_query_budget_over_the_limit(config: Config) -> None:
    limit = config.models.rerank.max_tokens_per_doc
    with pytest.raises(ConfigError, match="max_tokens_per_doc"):
        check_rerank_guard(meta_for(config, limit + 1), config)
    with pytest.raises(ConfigError, match="query_budget_tokens"):
        check_rerank_guard(meta_for(config, limit - 99), guard_config(config, query_budget_tokens=100))


@pytest.mark.parametrize("setting", ["doc_char_cap", "doc_byte_cap"])
def test_guard_refuses_caps_that_differ_from_the_config(config: Config, setting: str) -> None:
    other = {setting: getattr(config.dataset, setting) + 1}
    with pytest.raises(ConfigError, match=setting):
        check_rerank_guard(meta_for(config, **other), config)


@pytest.mark.parametrize("meta", [{}, {"max_doc_text_bytes": 1}, {"settings": {}, "max_doc_text_bytes": 1}])
def test_guard_refuses_a_meta_without_the_recorded_values(config: Config, meta: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match="prepare_meta.json"):
        check_rerank_guard(meta, config)
