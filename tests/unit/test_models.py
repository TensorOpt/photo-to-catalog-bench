"""Frozen models (DESIGN.md §3.7, §4.7, §10.3)."""

import dataclasses
import hashlib

import pytest

from benchmark.common.models import (
    CallRecord,
    FailedAttempt,
    ImageQuery,
    Product,
    RankedResult,
    ScoredDoc,
)


def test_image_query_fields_are_exactly_the_fair_inputs() -> None:
    names = {f.name for f in dataclasses.fields(ImageQuery)}
    assert names == {"query_id", "image_bytes", "sha512"}


def test_image_query_from_bytes_hashes() -> None:
    data = b"\xff\xd8 jpeg bytes"
    query = ImageQuery.from_bytes("mvr-1", data)
    assert query.query_id == "mvr-1"
    assert query.image_bytes == data
    assert query.sha512 == hashlib.sha512(data).hexdigest()
    assert len(query.sha512) == 128


def _product(**overrides: object) -> Product:
    fields: dict[str, object] = {
        "product_id": "B1",
        "group_id": "g1",
        "small_galleries": ["small-mvr"],
        "item_name": "Chair",
        "product_type": None,
        "doc_text": "Chair text",
        "doc_capped": False,
        "lang_tags": {"item_name": "en_US"},
        "image_ids": ["i1", "i2"],
    }
    fields.update(overrides)
    return Product(**fields)  # type: ignore[arg-type]


def test_product_containers_are_immutable() -> None:
    lang_tags = {"item_name": "en_US"}
    product = _product(lang_tags=lang_tags)
    assert isinstance(product.small_galleries, tuple)
    assert product.image_ids == ("i1", "i2")
    lang_tags["x"] = "y"  # mutating the caller's dict must not leak in
    assert dict(product.lang_tags) == {"item_name": "en_US"}
    with pytest.raises(TypeError):
        product.lang_tags["x"] = "y"  # type: ignore[index]


def test_product_field_set() -> None:
    assert [f.name for f in dataclasses.fields(Product)] == [
        "product_id", "group_id", "small_galleries", "item_name", "product_type",
        "doc_text", "doc_capped", "lang_tags", "image_ids",
    ]  # fmt: skip


def test_call_record_fields() -> None:
    assert [f.name for f in dataclasses.fields(CallRecord)] == [
        "attempts", "failed_attempts", "ms", "ms_incl_retries", "usage",
        "connection_reused", "stale_reconnects", "error_code", "cache_status", "ms_preprocess",
    ]  # fmt: skip
    assert [f.name for f in dataclasses.fields(FailedAttempt)] == [
        "attempt", "error_code", "status", "ms",
    ]  # fmt: skip


@pytest.mark.parametrize(
    "instance",
    [
        ScoredDoc("a", 1.0),
        RankedResult("q", (ScoredDoc("a", 1.0),)),
        ImageQuery.from_bytes("q", b"x"),
        _product(),
        FailedAttempt(1, "timeout", None, 1.0),
        CallRecord(1, (), 1.0, 1.0, None, None, 0, None, None),
    ],
)
def test_models_are_frozen(instance: object) -> None:
    first_field = dataclasses.fields(instance)[0].name  # type: ignore[arg-type]
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, first_field, "changed")
