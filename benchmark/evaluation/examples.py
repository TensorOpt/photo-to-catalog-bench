"""Example selection for the report (DESIGN.md §7.1): four buckets, no cherry-picking.

Queries with a transport failure (``a_error`` or ``q_error`` set) are excluded from every bucket; refused captions stay
eligible (refusing is real behaviour of A). "Right" is ``hit@1 = 1``. The buckets are processed in the fixed order
``b_over_a``, ``a_over_b``, ``c_over_a``, ``a_over_c``; each is sorted by ``query_id``, shuffled with
``derive_rng(seed, "example_order", bucket)`` and read in order, skipping a query an earlier bucket already took,
until its quota is full or it is exhausted. ``analyze`` pre-joins everything the report shows, so the report reads
no prepared data except image files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from benchmark.common.determinism import derive_rng
from benchmark.common.models import Product
from benchmark.config import ReportExamples

#: ``(bucket, right system, wrong system)`` in processing order.
BUCKETS: tuple[tuple[str, str, str], ...] = (
    ("b_over_a", "B", "A"),
    ("a_over_b", "A", "B"),
    ("c_over_a", "C", "A"),
    ("a_over_c", "A", "C"),
)
TOP_N = 3
SHOWN_SYSTEMS = ("A", "B", "C")


class ExampleError(ValueError):
    """A ranked or correct product is missing from ``products.jsonl``: the inputs contradict each other."""


def _top3(
    system: str,
    ranking: Sequence[tuple[str, float]],
    relevant: frozenset[str],
    products: Mapping[str, Product],
    image_path: Mapping[str, str],
) -> list[dict[str, Any]]:
    entries = []
    for product_id, score in ranking[:TOP_N]:
        product = _product(products, product_id, f"the top {TOP_N} of {system}")
        entries.append(
            {
                "product_id": product_id,
                "item_name": product.item_name,
                "score": score,
                "is_relevant": product_id in relevant,
                "image_path": image_path[product_id],
            }
        )
    return entries


def _product(products: Mapping[str, Product], product_id: str, where: str) -> Product:
    try:
        return products[product_id]
    except KeyError:
        raise ExampleError(f"{where}: product {product_id!r} is not in products.jsonl") from None


def _lookup(table: Mapping[str, Any], key: str, what: str) -> Any:
    try:
        return table[key]
    except KeyError:
        raise ExampleError(f"{what}: {key!r} is not in the prepared data") from None


def bucket_members(
    rows: Sequence[Mapping[str, Any]], hit1: Mapping[str, Mapping[str, float]]
) -> dict[str, list[str]]:
    """The eligible query IDs of every bucket, sorted ascending (the sizes the report prints)."""
    eligible = sorted(r["query_id"] for r in rows if r["a_error"] is None and r["q_error"] is None)
    members: dict[str, list[str]] = {}
    for bucket, right, wrong in BUCKETS:
        members[bucket] = [
            qid for qid in eligible if hit1[right][qid] > 0.5 and hit1[wrong][qid] < 0.5  # 0/1 values
        ]
    return members


def select_examples(
    rows: Sequence[Mapping[str, Any]],
    hit1: Mapping[str, Mapping[str, float]],
    rankings: Mapping[str, Mapping[str, Sequence[tuple[str, float]]]],
    *,
    groups: Mapping[str, frozenset[str]],
    products: Mapping[str, Product],
    query_paths: Mapping[str, str],
    catalog_image_dir: str,
    quotas: ReportExamples,
    seed: int,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """``(example_bucket_sizes, examples)`` of ``summary.json`` (DESIGN.md §7.1, §10.4).

    ``hit1[system][query_id]`` is the 0/1 Hit@1; ``rankings[system][query_id]`` the ranked list (absent or empty for a
    failed or refused stage, which gives an empty ``top3``). Image paths are ``catalog_image_dir/<image_id>.jpg`` of a
    product's first image and ``query_paths[query_id]`` for the query photo.
    """
    by_query = {r["query_id"]: r for r in rows}
    members = bucket_members(rows, hit1)
    quota = {
        "b_over_a": quotas.b_over_a,
        "a_over_b": quotas.a_over_b,
        "c_over_a": quotas.c_over_a,
        "a_over_c": quotas.a_over_c,
    }
    chosen: list[tuple[str, str]] = []
    taken: set[str] = set()
    for bucket, _, _ in BUCKETS:
        order = derive_rng(seed, "example_order", bucket).permutation(len(members[bucket]))
        picked = 0
        for index in order:
            if picked >= quota[bucket]:
                break
            query_id = members[bucket][int(index)]
            if query_id in taken:
                continue
            taken.add(query_id)
            chosen.append((bucket, query_id))
            picked += 1

    def image_path(product_id: str) -> str:
        product = _product(products, product_id, "an example")
        return f"{catalog_image_dir}/{product.image_ids[0]}.jpg"

    examples = []
    for bucket, query_id in chosen:
        row = by_query[query_id]
        relevant = _lookup(groups, row["group_id"], f"the group of query {query_id}")
        shown = {
            product_id: image_path(product_id)
            for system in SHOWN_SYSTEMS
            for product_id, _ in rankings.get(system, {}).get(query_id, ())[:TOP_N]
        }
        correct = _product(products, row["product_id"], f"the query {query_id}")
        examples.append(
            {
                "query_id": query_id,
                "bucket": bucket,
                "query_image_path": _lookup(query_paths, query_id, "the query image path of an example"),
                "a_caption": row["a_caption"] or "",
                "a_refused": bool(row["a_refused"]),
                "top3": {
                    system: _top3(system, rankings.get(system, {}).get(query_id, ()), relevant, products, shown)
                    for system in SHOWN_SYSTEMS
                },
                "correct_product_id": correct.product_id,
                "correct_item_name": correct.item_name,
                "correct_image_path": image_path(correct.product_id),
                "group_size": len(relevant),
            }
        )
    return {bucket: len(members[bucket]) for bucket, _, _ in BUCKETS}, examples
