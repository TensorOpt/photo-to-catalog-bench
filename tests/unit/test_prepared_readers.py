"""Readers of ``data/prepared/`` for the commands after prepare (DESIGN.md §3.7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmark.common.models import sha512_hex
from benchmark.datasets.prepared import (
    PreparedDataError,
    load_query_image,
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
