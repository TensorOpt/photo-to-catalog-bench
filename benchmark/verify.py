"""The two standalone API checks of DESIGN.md §2 items 7 and 8 (``bench verify cross-modal`` and
``bench verify rerank-pointwise``, DESIGN.md §9.3).

Both run before any index exists, with the local cache off (no ``DiskCache`` anywhere in this module: a cache hit on
the repeat request would fake a zero noise floor), need neither prices nor ``--confirm-cost`` (DESIGN.md §9.6) and
accept a null ``output_dimension``, ``batch_size_image`` and ``billing_unit``. Every random pick goes through
``derive_rng`` with one of the purpose labels below, after sorting its candidates by their fixed key.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common.determinism import derive_rng
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import ImageQuery, Product
from benchmark.config import (
    PRICE_UNIT_BILLING,
    RERANK_BILLED_FIELD,
    Config,
    ConfigError,
    EmbedConfig,
    Prices,
    RerankConfig,
)
from benchmark.datasets.prepared import QueryRow
from benchmark.io_csv import write_bytes_atomic
from benchmark.providers.inference import (
    IMAGE_TOKEN_FIELD,
    INPUT_TYPES,
    TEXT_TOKEN_FIELD,
    CohereEmbedder,
    CohereReranker,
    is_proxy_cache_hit,
)

logger = get_logger(__name__)

#: The purpose labels of every seeded pick of this module (DESIGN.md §3); the one home. A label that takes a key
#: gets it as the next ``derive_rng`` part.
PURPOSE_CROSS_QUERIES = "verify_cross_modal_queries"  # which measured queries
PURPOSE_CROSS_OTHERS = "verify_cross_modal_others"  # + query_id: the 20 other products
PURPOSE_RERANK_QUERIES = "verify_rerank_queries"  # which measured queries
PURPOSE_RERANK_DOCUMENTS = "verify_rerank_documents"  # + product_id: the 99 other documents, then the order
PURPOSE_RERANK_PERMUTATION = "verify_rerank_permutation"  # + product_id: the shuffled order of check (b)
PURPOSE_RERANK_SUBSET = "verify_rerank_subset"  # + product_id: the 10 documents of check (c)

CROSS_MODAL_QUERIES = 5
CROSS_MODAL_OTHERS = 20
CROSS_MODAL_REQUIRED = 4
RERANK_QUERIES = 20
RERANK_DOCUMENTS = 100
RERANK_SUBSET = 10
NOISE_FLOOR_FACTOR = 3.0

CROSS_MODAL_FILE = "cross_modal"
RERANK_POINTWISE_FILE = "rerank_pointwise"

_PER_MILLION = 1_000_000.0
_PER_THOUSAND = 1_000.0


class VerifyError(RuntimeError):
    """An API answer that the check cannot compare (for example image and text vectors of different lengths)."""


class ProxyCacheHitError(VerifyError):
    """The model proxy answered a verify request from its cache (``X-Cache``, DESIGN.md §5.3): the command fails
    and writes no report."""


@dataclass(frozen=True)
class CrossModalPick:
    """One seeded cross-modal case: the query, its own product and the 20 others."""

    query: ImageQuery
    group_id: str
    own: Product
    others: tuple[Product, ...]


@dataclass(frozen=True)
class RerankPick:
    """One seeded pointwise case: the query text, the 100 ordered documents, the shuffled order and the subset.

    ``permutation[i]`` is the index in ``documents`` of the i-th document of request (b); ``subset`` is the
    ascending indices of the 10 documents of request (c).
    """

    product_id: str
    query: str
    documents: tuple[str, ...]
    permutation: tuple[int, ...]
    subset: tuple[int, ...]


@dataclass(frozen=True)
class EmbedUsage:
    """Billed tokens of a cross-modal run (``meta.billed_units``), by kind."""

    text_tokens: int
    image_tokens: int


@dataclass(frozen=True)
class ModelUsage:
    """Everything one rerank model's calls reported in ``meta.billed_units``: the sum per field, and the call count."""

    n_calls: int
    billed: Mapping[str, float]


# --- selection ----------------------------------------------------------------------------------------


def _draw(rng: np.random.Generator, n_items: int, n_drawn: int) -> list[int]:
    """``n_drawn`` distinct indices below ``n_items`` in draw order."""
    return [int(index) for index in rng.choice(n_items, size=n_drawn, replace=False)]


def _measured_in_draw_order(seed: int, queries: Sequence[QueryRow], count: int, purpose: str) -> list[QueryRow]:
    if len(queries) < count:
        raise ConfigError(f"the check needs {count} measured MVR queries, the prepared data has {len(queries)}")
    ordered = sorted(queries, key=lambda row: row.query_id)
    return [ordered[index] for index in _draw(derive_rng(seed, purpose), len(ordered), count)]


def _own_product(by_id: Mapping[str, Product], row: QueryRow) -> Product:
    try:
        return by_id[row.product_id]
    except KeyError:
        raise ConfigError(f"query {row.query_id} names product {row.product_id}, which is not in products.jsonl") from None


def select_cross_modal(
    seed: int, products: Sequence[Product], queries: Sequence[QueryRow], load_image: Callable[[QueryRow], ImageQuery]
) -> list[CrossModalPick]:
    """Pick 5 measured queries and 20 other products each (DESIGN.md §2 item 7); ``queries`` are the measured rows.

    Only the 5 picked queries' images are loaded, through ``load_image``. ``ConfigError`` when there are fewer than
    5 queries, a query's product is not in ``products``, or fewer than 20 products lie outside the query's group.
    """
    by_id = {product.product_id: product for product in products}
    ordered_products = sorted(products, key=lambda product: product.product_id)
    picks: list[CrossModalPick] = []
    for row in _measured_in_draw_order(seed, queries, CROSS_MODAL_QUERIES, PURPOSE_CROSS_QUERIES):
        own = _own_product(by_id, row)
        outside = [product for product in ordered_products if product.group_id != row.group_id]
        if len(outside) < CROSS_MODAL_OTHERS:
            raise ConfigError(
                f"query {row.query_id}: only {len(outside)} products lie outside group {row.group_id}, "
                f"the check needs {CROSS_MODAL_OTHERS}"
            )
        drawn = _draw(derive_rng(seed, PURPOSE_CROSS_OTHERS, row.query_id), len(outside), CROSS_MODAL_OTHERS)
        picks.append(CrossModalPick(load_image(row), row.group_id, own, tuple(outside[index] for index in drawn)))
    return picks


def select_rerank(seed: int, products: Sequence[Product], queries: Sequence[QueryRow]) -> list[RerankPick]:
    """Pick 20 measured queries' products and their 100 documents, permutation and subset (DESIGN.md §2 item 8)."""
    if len(products) < RERANK_DOCUMENTS:
        raise ConfigError(f"the check needs {RERANK_DOCUMENTS} documents, products.jsonl has {len(products)} products")
    by_id = {product.product_id: product for product in products}
    ordered_products = sorted(products, key=lambda product: product.product_id)
    picks: list[RerankPick] = []
    for row in _measured_in_draw_order(seed, queries, RERANK_QUERIES, PURPOSE_RERANK_QUERIES):
        own = _own_product(by_id, row)
        others = [product for product in ordered_products if product.product_id != own.product_id]
        rng = derive_rng(seed, PURPOSE_RERANK_DOCUMENTS, own.product_id)
        texts = [own.doc_text, *(others[index].doc_text for index in _draw(rng, len(others), RERANK_DOCUMENTS - 1))]
        documents = tuple(texts[index] for index in rng.permutation(len(texts)))
        permutation = tuple(int(index) for index in derive_rng(seed, PURPOSE_RERANK_PERMUTATION, own.product_id).permutation(RERANK_DOCUMENTS))
        subset = tuple(sorted(_draw(derive_rng(seed, PURPOSE_RERANK_SUBSET, own.product_id), RERANK_DOCUMENTS, RERANK_SUBSET)))
        picks.append(RerankPick(own.product_id, own.item_name, documents, permutation, subset))
    return picks


# --- the rerank guard -----------------------------------------------------------------------------------


def _recorded_int(meta: Mapping[str, Any], *path: str) -> int:
    value: Any = meta
    for name in path:
        value = value.get(name) if isinstance(value, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"prepare_meta.json has no integer {'.'.join(path)}: run `bench data prepare` again")
    return value


def check_rerank_guard(meta: Mapping[str, Any], config: Config) -> None:
    """``ConfigError`` unless ``prepare_meta.json`` agrees with the config on both caps and its longest document
    plus ``models.rerank.query_budget_tokens`` fits ``max_tokens_per_doc`` (DESIGN.md §3.2)."""
    for setting in ("doc_char_cap", "doc_byte_cap"):
        recorded = _recorded_int(meta, "settings", setting)
        configured = getattr(config.dataset, setting)
        if recorded != configured:
            raise ConfigError(
                f"prepare_meta.json recorded {setting} = {recorded} but dataset.{setting} is {configured}: "
                "the prepared data is older than the config, run `bench data prepare` again"
            )
    longest = _recorded_int(meta, "max_doc_text_bytes")
    budget = config.models.rerank.query_budget_tokens
    limit = config.models.rerank.max_tokens_per_doc
    if longest + budget > limit:
        raise ConfigError(
            f"the longest document ({longest} UTF-8 bytes, prepare_meta.json -> max_doc_text_bytes) plus "
            f"models.rerank.query_budget_tokens ({budget}) exceeds models.rerank.max_tokens_per_doc ({limit}): "
            "the API would truncate documents silently"
        )


# --- the checks ---------------------------------------------------------------------------------------------


def _after_request(connector: CohereEmbedder | CohereReranker, model_id: str, kind: str) -> Mapping[str, Any] | None:
    """``meta.billed_units`` of the connector's most recent request (``None`` if it reported none), from its
    ``CallRecord``; ``ProxyCacheHitError`` when the proxy answered that request from its cache."""
    call = connector.read_call()
    if call is None:
        raise VerifyError(f"{model_id}: no record of the {kind} request")
    if is_proxy_cache_hit(call.record.cache_status):
        raise ProxyCacheHitError(
            f"{model_id}: the {kind} request was answered from the proxy cache (X-Cache: {call.record.cache_status}); "
            "a cached response is not a measurement"
        )
    return call.usage


def _billed_tokens(usage: Mapping[str, Any] | None, field_name: str) -> int:
    """The token count under ``field_name``; the embed connector has already refused a response without it."""
    if usage is None:
        raise VerifyError(f"the embed request reported no meta.billed_units.{field_name}")
    return int(usage[field_name])


def _checked_at(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _embed_texts_counted(embedder: CohereEmbedder, texts: Sequence[str]) -> tuple[np.ndarray, int]:
    """Embed ``texts`` as documents in requests of at most the batch limit; the vectors and the billed text tokens."""
    vectors: list[list[float]] = []
    tokens = 0
    limit = embedder.text_batch_limit
    for start in range(0, len(texts), limit):
        vectors.extend(embedder.embed_documents(texts[start : start + limit]))
        tokens += _billed_tokens(_after_request(embedder, embedder.id, "text embedding"), TEXT_TOKEN_FIELD)
    return np.asarray(vectors, dtype=np.float64), tokens


def run_cross_modal(
    embedder: CohereEmbedder, embed: EmbedConfig, seed: int, picks: Sequence[CrossModalPick], checked_at: datetime
) -> tuple[dict[str, Any], EmbedUsage]:
    """Run the check and return the ``cross_modal_{ts}.json`` content (DESIGN.md §10.4) and the billed usage.

    A case passes when the own similarity is strictly greater than the largest of the 20 other similarities; the
    check passes at 4 of 5 cases.
    """
    cases: list[dict[str, Any]] = []
    text_tokens = 0
    image_tokens = 0
    vector_length: int | None = None
    for pick in picks:
        (image_vector,) = embedder.embed_image_queries([pick.query.image_bytes])  # one image per call (DESIGN.md §9.6)
        image_tokens += _billed_tokens(_after_request(embedder, embedder.id, "image embedding"), IMAGE_TOKEN_FIELD)
        documents = [pick.own, *pick.others]
        text_vectors, tokens = _embed_texts_counted(embedder, [product.doc_text for product in documents])
        text_tokens += tokens
        if text_vectors.shape[1] != len(image_vector):
            raise VerifyError(
                f"image vectors have length {len(image_vector)} but text vectors {text_vectors.shape[1]}: "
                "the two sides cannot be compared"
            )
        vector_length = len(image_vector)
        similarities = text_vectors @ np.asarray(image_vector, dtype=np.float64)  # unit vectors: the cosine
        own_similarity = float(similarities[0])
        max_other_similarity = float(similarities[1:].max())
        cases.append(
            {
                "query_id": pick.query.query_id,
                "product_id": pick.own.product_id,
                "own_similarity": own_similarity,
                "max_other_similarity": max_other_similarity,
                "n_others": len(pick.others),
                "passed": own_similarity > max_other_similarity,
            }
        )
    n_passed = sum(case["passed"] for case in cases)
    report: dict[str, Any] = {
        "checked_at": _checked_at(checked_at),
        "seed": seed,
        "model_id": embed.model_id,
        "output_dimension_sent": embed.output_dimension,
        "vector_length": vector_length,
        "query_input_type": INPUT_TYPES["query"],
        "document_input_type": INPUT_TYPES["document"],
        "cases": cases,
        "n_passed": n_passed,
        "required": CROSS_MODAL_REQUIRED,
        "passed": n_passed >= CROSS_MODAL_REQUIRED,
    }
    return report, EmbedUsage(text_tokens, image_tokens)


class _Scorer:
    """One rerank model's requests: scores plus the sum of everything the requests billed."""

    def __init__(self, reranker: CohereReranker, model_id: str) -> None:
        self._reranker = reranker
        self._model_id = model_id
        self.n_calls = 0
        self.billed: dict[str, float] = {}
        self.last_usage: Mapping[str, Any] | None = None

    def scores(self, kind: str, query: str, documents: Sequence[str]) -> np.ndarray:
        scores = self._reranker.rerank_scores(query, documents)
        self.n_calls += 1
        self.last_usage = _after_request(self._reranker, self._model_id, f"{kind} rerank")
        for name, value in (self.last_usage or {}).items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                self.billed[name] = self.billed.get(name, 0.0) + float(value)
        return np.asarray(scores, dtype=np.float64)


def _max_abs_diff(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.abs(first - second).max())


def run_rerank_pointwise(
    rerankers: Mapping[str, CohereReranker],
    rerank: RerankConfig,
    seed: int,
    picks: Sequence[RerankPick],
    checked_at: datetime,
) -> tuple[dict[str, Any], dict[str, ModelUsage]]:
    """Run the check for each ``model_id -> reranker`` and return the ``rerank_pointwise_{ts}.json`` content
    (DESIGN.md §10.4) and each model's usage."""
    if not picks:
        raise ValueError("no queries to check")
    entries: list[dict[str, Any]] = []
    usages: dict[str, ModelUsage] = {}
    for model_id, reranker in rerankers.items():
        scorer = _Scorer(reranker, model_id)
        noise_floor = permutation_diff = subset_diff = 0.0
        for pick in picks:
            documents = list(pick.documents)
            base = scorer.scores("base", pick.query, documents)
            repeat = scorer.scores("repeat", pick.query, documents)
            permuted = scorer.scores("permutation", pick.query, [documents[index] for index in pick.permutation])
            subset = scorer.scores("subset", pick.query, [documents[index] for index in pick.subset])
            noise_floor = max(noise_floor, _max_abs_diff(base, repeat))
            permutation_diff = max(permutation_diff, _max_abs_diff(base[list(pick.permutation)], permuted))
            subset_diff = max(subset_diff, _max_abs_diff(base[list(pick.subset)], subset))
            logger.info("%s: checked %s", model_id, pick.product_id)
        tolerance = max(rerank.pointwise_tolerance, NOISE_FLOOR_FACTOR * noise_floor)
        entries.append(
            {
                "model_id": model_id,
                "n_queries": len(picks),
                "n_docs": len(picks[0].documents),
                "noise_floor_max_diff": noise_floor,
                "permutation_max_diff": permutation_diff,
                "subset_max_diff": subset_diff,
                "tolerance": tolerance,
                "pointwise_passed": permutation_diff <= tolerance and subset_diff <= tolerance,
                "billed_units": dict(scorer.last_usage) if scorer.last_usage is not None else None,
            }
        )
        usages[model_id] = ModelUsage(scorer.n_calls, dict(scorer.billed))
    return {"checked_at": _checked_at(checked_at), "seed": seed, "models": entries}, usages


# --- cost ---------------------------------------------------------------------------------------------------


def embed_cost(prices: Prices | None, model_id: str, usage: EmbedUsage) -> float | None:
    """USD of ``usage``, or ``None`` when ``prices`` is unset or lacks a price the usage needs."""
    entry = prices.models.get(model_id) if prices is not None else None
    if entry is None or entry.unit != "per_1m_tokens" or entry.input is None or entry.image_input is None:
        return None
    return (usage.text_tokens * entry.input + usage.image_tokens * entry.image_input) / _PER_MILLION


def rerank_cost(prices: Prices | None, model_id: str, usage: ModelUsage) -> float | None:
    """USD of ``usage``, or ``None`` when ``prices`` is unset or lacks a price the usage needs."""
    entry = prices.models.get(model_id) if prices is not None else None
    if entry is None or entry.input is None or entry.unit is None:
        return None
    billed = usage.billed.get(RERANK_BILLED_FIELD[PRICE_UNIT_BILLING[entry.unit]])  # the parser admits only these units
    if billed is None:
        return None
    divisor = _PER_MILLION if entry.unit == "per_1m_tokens" else _PER_THOUSAND
    return billed * entry.input / divisor


# --- output -----------------------------------------------------------------------------------------------


def _verdict(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def render_cross_modal(report: Mapping[str, Any], cost: float | None) -> str:
    """The Markdown summary of the cross-modal report (stdout, DESIGN.md §9.3)."""
    cases = report["cases"]
    dimension = report["output_dimension_sent"]
    lines = [
        "## Cross-modal sanity check (DESIGN.md section 2 item 7)",
        "",
        f"- Checked at {report['checked_at']}, seed {report['seed']}, model `{report['model_id']}`.",
        f"- Vector length {report['vector_length']}; output dimension sent: {'none (API default)' if dimension is None else dimension}.",
        f"- Input types: query images `{report['query_input_type']}`, documents `{report['document_input_type']}`.",
        f"- **{_verdict(report['passed'])}**: {report['n_passed']} of {len(cases)} cases passed, {report['required']} required.",
    ]
    if cost is not None:
        lines.append(f"- Estimated cost: ${cost:.4f}.")
    lines += ["", "| query | product | own similarity | max other similarity | others | passed |", "|---|---|---:|---:|---:|---|"]
    lines += [
        f"| {c['query_id']} | {c['product_id']} | {c['own_similarity']:.4f} | {c['max_other_similarity']:.4f} "
        f"| {c['n_others']} | {'yes' if c['passed'] else 'no'} |"
        for c in cases
    ]
    return "\n".join(lines) + "\n"


def render_rerank_pointwise(report: Mapping[str, Any], costs: Mapping[str, float | None]) -> str:
    """The Markdown summary of the rerank-pointwise report (stdout, DESIGN.md §9.3)."""
    models = report["models"]
    lines = [
        "## Rerank pointwise check (DESIGN.md section 2 item 8)",
        "",
        f"Checked at {report['checked_at']}, seed {report['seed']}.",
        "",
        "| model | queries | documents | noise floor | permutation | subset | tolerance | result |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    lines += [
        f"| {m['model_id']} | {m['n_queries']} | {m['n_docs']} | {m['noise_floor_max_diff']:.6g} "
        f"| {m['permutation_max_diff']:.6g} | {m['subset_max_diff']:.6g} | {m['tolerance']:.6g} "
        f"| {_verdict(m['pointwise_passed'])} |"
        for m in models
    ]
    lines += ["", "Billed units of the last request, per model:", ""]
    lines += [f"- `{m['model_id']}`: {json.dumps(m['billed_units'], sort_keys=True)}" for m in models]
    priced = [(model_id, cost) for model_id, cost in costs.items() if cost is not None]
    if priced:
        lines += ["", *(f"- Estimated cost of `{model_id}`: ${cost:.4f}." for model_id, cost in priced)]
    if not all(m["pointwise_passed"] for m in models):
        lines += ["", "A model failed: set `models.rerank.pointwise_cache: false` in `config.yaml` (DESIGN.md section 9.7)."]
    return "\n".join(lines) + "\n"


def write_report(report: Mapping[str, Any], name: str, checked_at: datetime, verify_dir: Path) -> Path:
    """Write ``<name>_{ts}.json`` below ``verify_dir`` and return its path."""
    timestamp = checked_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path = write_bytes_atomic(verify_dir, f"{name}_{timestamp}.json", text.encode("utf-8"))
    logger.info("wrote %s", path)
    return path
