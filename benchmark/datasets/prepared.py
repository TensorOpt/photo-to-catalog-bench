"""Readers of ``data/prepared/`` for the commands that run after prepare (DESIGN.md §3.7).

Every later command requires ``prepare_meta.json`` (written last by prepare, so a prepare that failed half-way
leaves none) and checks the SHA-512 of each query image it loads against the query CSV (DESIGN.md §3.7).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from benchmark.common.models import CatalogImage, ImageQuery, Product, sha512_hex
from benchmark.config import CUSTOMER_QUERY_SET, QUERY_SETS, Config, ConfigError
from benchmark.io_csv import (
    CATALOG_IMAGES_NAME,
    GROUPS_NAME,
    PREPARE_META_NAME,
    PRODUCTS_NAME,
    QUERY_ROLES,
    queries_name,
)

#: The galleries (DESIGN.md §3.2): ``full``, and the two small ones a product can list in ``small_galleries``.
GALLERY_FULL = "full"
SMALL_MVR = "small-mvr"
SMALL_SPIN = "small-spin"
GALLERIES = (GALLERY_FULL, SMALL_MVR, SMALL_SPIN)


class PreparedDataError(ConfigError):
    """``data/prepared/`` is missing, incomplete or inconsistent; run ``bench data prepare`` again."""


@dataclass(frozen=True)
class QueryRow:
    """The columns of ``queries_<set>.csv`` that the verify commands and the runner read (DESIGN.md §3.7).

    ``view_id`` is ``None`` on spin queries and ``frame_index`` on MVR queries (empty cells); ``width``,
    ``height`` and ``bytes`` describe the materialised query image.
    """

    query_id: str
    group_id: str
    product_id: str
    role: str
    query_path: str
    sha512: str
    view_id: str | None
    frame_index: int | None
    width: int
    height: int
    bytes: int


def read_prepare_meta(prepared_dir: Path) -> dict[str, Any]:
    """``prepare_meta.json`` as a dict; ``PreparedDataError`` when it is missing or not a JSON object."""
    path = prepared_dir / PREPARE_META_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise PreparedDataError(f"{path} does not exist: run `bench data prepare` first") from None
    try:
        meta = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PreparedDataError(f"{path} is not valid JSON ({exc}): run `bench data prepare` again") from exc
    if not isinstance(meta, dict):
        raise PreparedDataError(f"{path} is not a JSON object: run `bench data prepare` again")
    return meta


def read_products(prepared_dir: Path) -> list[Product]:
    """Every row of ``products.jsonl``, in file order (sorted by ``product_id``)."""
    path = prepared_dir / PRODUCTS_NAME
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise PreparedDataError(f"{path} does not exist: run `bench data prepare` first") from None
    names = [field.name for field in fields(Product)]
    products: list[Product] = []
    for number, line in enumerate(lines, start=1):
        if not line:
            continue
        try:
            record = json.loads(line)
            products.append(Product(**{name: record[name] for name in names}))
        except (json.JSONDecodeError, TypeError, KeyError) as exc:
            raise PreparedDataError(
                f"{path} line {number} is not a product row ({type(exc).__name__}: {exc}): run `bench data prepare` again"
            ) from exc
    return products


def read_groups(prepared_dir: Path) -> dict[str, frozenset[str]]:
    """``groups.csv`` as ``group_id -> the product IDs of the group`` (the relevant set of a query, DESIGN.md §3.5)."""
    path = prepared_dir / GROUPS_NAME
    try:
        handle = path.open(newline="", encoding="utf-8")
    except FileNotFoundError:
        raise PreparedDataError(f"{path} does not exist: run `bench data prepare` first") from None
    members: dict[str, set[str]] = {}
    with handle:
        reader = csv.DictReader(handle)
        try:
            for row in reader:
                members.setdefault(row["group_id"], set()).add(row["product_id"])
        except KeyError as exc:
            raise PreparedDataError(f"{path} has no column {exc}: run `bench data prepare` again") from exc
    return {group_id: frozenset(products) for group_id, products in members.items()}


def read_queries(prepared_dir: Path, query_set: str, role: str) -> list[QueryRow]:
    """The rows of ``queries_<query_set>.csv`` with ``role``, sorted by ``query_id``."""
    if query_set not in QUERY_SETS:
        raise ValueError(f"unknown query set {query_set!r}, expected one of {list(QUERY_SETS)}")
    if role not in QUERY_ROLES:
        raise ValueError(f"unknown query role {role!r}, expected one of {list(QUERY_ROLES)}")
    path = prepared_dir / queries_name(query_set)
    try:
        handle = path.open(newline="", encoding="utf-8")
    except FileNotFoundError:
        command = "bench data customer --build" if query_set == CUSTOMER_QUERY_SET else "bench data prepare"
        raise PreparedDataError(f"{path} does not exist: run `{command}` first") from None
    with handle:
        try:
            rows = [
                QueryRow(
                    query_id=row["query_id"],
                    group_id=row["group_id"],
                    product_id=row["product_id"],
                    role=row["role"],
                    query_path=row["query_path"],
                    sha512=row["sha512"],
                    view_id=row["view_id"] or None,
                    frame_index=int(row["frame_index"]) if row["frame_index"] else None,
                    width=int(row["width"]),
                    height=int(row["height"]),
                    bytes=int(row["bytes"]),
                )
                for row in csv.DictReader(handle)
                if row["role"] == role
            ]
        except (KeyError, ValueError) as exc:
            raise PreparedDataError(
                f"{path} is not a query table ({type(exc).__name__}: {exc}): run `bench data prepare` again"
            ) from exc
    return sorted(rows, key=lambda row: row.query_id)


def load_query_image(prepared_dir: Path, row: QueryRow) -> ImageQuery:
    """The materialised query image of ``row``; ``PreparedDataError`` if it is missing or its SHA-512 differs."""
    path = prepared_dir / row.query_path
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise PreparedDataError(f"query image {path} of {row.query_id} is missing: run `bench data prepare`") from None
    if sha512_hex(data) != row.sha512:
        raise PreparedDataError(
            f"query image {path} of {row.query_id} does not match the SHA-512 in its query CSV: "
            "run `bench data prepare` again"
        )
    return ImageQuery(row.query_id, data, row.sha512)


def read_catalog_images(prepared_dir: Path) -> list[CatalogImage]:
    """Every row of ``catalog_images.csv``, in file order (sorted by ``product_id, image_id, resolution``)."""
    path = prepared_dir / CATALOG_IMAGES_NAME
    try:
        handle = path.open(newline="", encoding="utf-8")
    except FileNotFoundError:
        raise PreparedDataError(f"{path} does not exist: run `bench data prepare` first") from None
    with handle:
        try:
            return [
                CatalogImage(
                    image_id=row["image_id"],
                    product_id=row["product_id"],
                    resolution=row["resolution"],
                    path=row["path"],
                    width=int(row["width"]),
                    height=int(row["height"]),
                    bytes=int(row["bytes"]),
                    sha512=row["sha512"],
                )
                for row in csv.DictReader(handle)
            ]
        except (KeyError, ValueError) as exc:
            raise PreparedDataError(
                f"{path} is not a catalog image table ({type(exc).__name__}: {exc}): run `bench data prepare` again"
            ) from exc


def recorded_int(meta: Mapping[str, Any], *path: str) -> int:
    """The integer at ``path`` in ``prepare_meta.json``; ``ConfigError`` when it is missing or not an integer."""
    value: Any = meta
    for name in path:
        value = value.get(name) if isinstance(value, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"prepare_meta.json has no integer {'.'.join(path)}: run `bench data prepare` again")
    return value


def check_doc_caps(meta: Mapping[str, Any], config: Config) -> None:
    """``ConfigError`` unless ``prepare_meta.json`` records the same ``doc_char_cap`` and ``doc_byte_cap`` as the
    config: the prepared documents are older than the config (DESIGN.md §3.2)."""
    for setting in ("doc_char_cap", "doc_byte_cap"):
        recorded = recorded_int(meta, "settings", setting)
        configured = getattr(config.dataset, setting)
        if recorded != configured:
            raise ConfigError(
                f"prepare_meta.json recorded {setting} = {recorded} but dataset.{setting} is {configured}: "
                "the prepared data is older than the config, run `bench data prepare` again"
            )


def check_rerank_guard(meta: Mapping[str, Any], config: Config) -> None:
    """``ConfigError`` unless ``prepare_meta.json`` agrees with the config on both caps and its longest document
    plus ``models.rerank.query_budget_tokens`` fits ``max_tokens_per_doc`` (DESIGN.md §3.2)."""
    check_doc_caps(meta, config)
    longest = recorded_int(meta, "max_doc_text_bytes")
    budget = config.models.rerank.query_budget_tokens
    limit = config.models.rerank.max_tokens_per_doc
    if longest + budget > limit:
        raise ConfigError(
            f"the longest document ({longest} UTF-8 bytes, prepare_meta.json -> max_doc_text_bytes) plus "
            f"models.rerank.query_budget_tokens ({budget}) exceeds models.rerank.max_tokens_per_doc ({limit}): "
            "the API would truncate documents silently"
        )
