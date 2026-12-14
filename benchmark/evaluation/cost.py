"""Cost from usage and prices (DESIGN.md §5.4, §5.5, §10.4): per-query cost, actual spend, indexing cost, GPU ranges.

Prices live in ``prices.yaml``, so cost is computed here and never stored by the run. Per-query (steady-state) cost
comes from the usage columns of ``per_query_{ts}.csv``, actual spend from the raw usage of ``calls_{ts}.jsonl``.
Everything is a pure function of its inputs; nothing calls a model.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from benchmark.common.usage import (
    IMAGE_TOKEN_FIELD,
    SECONDS_PER_HOUR,
    TEXT_TOKEN_FIELD,
    vlm_tokens,
)
from benchmark.config import (
    OPEN_WEIGHT_VARIANTS,
    RERANK_BILLED_FIELD,
    ConfigError,
    Prices,
    require_prices,
    rerank_unit_price,
    token_price,
)
from benchmark.evaluation.chains import has_error, is_refused
from benchmark.io_csv import variant_prefix

QUERIES_PER_1000 = 1000.0


@dataclass(frozen=True)
class RunModels:
    """The models a run used and the facts needed to price them, from ``run_config_{ts}.json`` (never ``config.yaml``).

    ``vlm_providers`` maps a VLM model ID to its provider (for the raw usage fields of ``calls_{ts}.jsonl``).
    """

    embed_id: str
    rerank_id: str
    vlm_id: str
    large_vlm_id: str | None
    fast_rerank_id: str | None
    billing_unit: str
    vlm_providers: Mapping[str, str]
    variants: tuple[str, ...]

    @property
    def rerank_ids(self) -> tuple[str, ...]:
        return (self.rerank_id,) if self.fast_rerank_id is None else (self.rerank_id, self.fast_rerank_id)

    @property
    def vlm_ids(self) -> tuple[str, ...]:
        return (self.vlm_id,) if self.large_vlm_id is None else (self.vlm_id, self.large_vlm_id)


def run_models(run_config: Mapping[str, Any]) -> RunModels:
    """The models of a run from its ``run_config_{ts}.json``; ``ValueError`` naming what is missing."""
    try:
        snapshot = run_config["config"]
        variants = tuple(run_config["variants"])
        vlm = snapshot["models"]["vlm"]
        providers = {vlm["model_id"]: vlm["provider"]}
        large_id: str | None = None
        if "a-large" in variants:
            large = snapshot["variants"]["a-large"]["vlm"]
            large_id = large["model_id"]
            providers[large["model_id"]] = large["provider"]
        return RunModels(
            embed_id=snapshot["models"]["embed"]["model_id"],
            rerank_id=snapshot["models"]["rerank"]["model_id"],
            vlm_id=vlm["model_id"],
            large_vlm_id=large_id,
            fast_rerank_id=snapshot["variants"]["a+r-fast"]["rerank_model_id"] if "a+r-fast" in variants else None,
            billing_unit=run_config["rerank_billing_unit"],
            vlm_providers=providers,
            variants=variants,
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"run_config lacks {exc}: it is not the run_config_{{ts}}.json of a run") from exc


def check_prices(models: RunModels, prices: Prices) -> None:
    """``ConfigError`` unless ``prices.yaml`` prices every model of the run in the unit the run billed (DESIGN.md §5.4).

    Embedding text and image, the VLM(s), the rerankers (their unit must match ``rerank_billing_unit``) and, for an
    active open-weight variant, the GPU.
    """
    require_prices(
        prices,
        model_ids=[models.embed_id, *models.rerank_ids],
        generative_model_ids=models.vlm_ids,
        image_input_for=[models.embed_id],
        gpu=any(v in OPEN_WEIGHT_VARIANTS for v in models.variants),
    )
    for rerank_id in models.rerank_ids:
        rerank_unit_price(models.billing_unit, prices, rerank_id)  # raises on a unit that does not match


# --- per-query cost (steady state) -----------------------------------------------------------------------------


def components(system: str, models: RunModels, prices: Prices) -> list[tuple[str, str, float]]:
    """``(component, per-query column, price of one unit)`` of a token-priced system."""
    embed_text = token_price(prices, models.embed_id, "input")

    def caption_parts(prefix: str, vlm_id: str) -> list[tuple[str, str, float]]:
        return [
            ("vlm_input", f"{prefix}vlm_input_tokens", token_price(prices, vlm_id, "input")),
            ("vlm_output", f"{prefix}vlm_output_tokens", token_price(prices, vlm_id, "output")),
            ("embed", f"{prefix}embed_tokens", embed_text),
        ]

    match system:
        case "A":
            return caption_parts("a_", models.vlm_id)
        case "A+R":
            return [
                *caption_parts("a_", models.vlm_id),
                ("rerank", "r_billed", rerank_unit_price(models.billing_unit, prices, models.rerank_id)),
            ]
        case "B" | "C":
            return [("embed", "q_embed_tokens", token_price(prices, models.embed_id, "image_input"))]
        case "a-large":
            if models.large_vlm_id is None:
                raise ValueError("a-large is not active in this run")
            return caption_parts(variant_prefix("a-large"), models.large_vlm_id)
        case "a+r-fast":
            if models.fast_rerank_id is None:
                raise ValueError("a+r-fast is not active in this run")
            return [
                *caption_parts("a_", models.vlm_id),
                (
                    "rerank",
                    f"{variant_prefix('a+r-fast')}billed",
                    rerank_unit_price(models.billing_unit, prices, models.fast_rerank_id),
                ),
            ]
        case _:
            raise ValueError(f"system {system!r} is not priced per token: expected one of A, A+R, B, C, a-large, a+r-fast")


def query_costs(
    rows: Sequence[Mapping[str, Any]], system: str, models: RunModels, prices: Prices
) -> dict[str, dict[str, float]]:
    """USD per query and component, for the queries whose pipeline completed for ``system`` (DESIGN.md §5.4).

    A failed or refused query is left out. ``ValueError`` when a completed query has an empty usage cell (a run file
    that contradicts itself): a cost must never be silently zero.
    """
    parts_spec = components(system, models, prices)
    costs: dict[str, dict[str, float]] = {}
    for row in rows:
        if has_error(row, system) or is_refused(row, system):
            continue
        parts: dict[str, float] = {}
        for name, column, unit_price in parts_spec:
            usage = row[column]
            if usage is None:
                raise ValueError(f"query {row['query_id']}: completed for {system} but {column} is empty")
            parts[name] = parts.get(name, 0.0) + usage * unit_price
        costs[row["query_id"]] = parts
    return costs


def token_means(
    rows: Sequence[Mapping[str, Any]], system: str, models: RunModels, prices: Prices
) -> dict[str, float | None]:
    """Mean usage per completed query of each token or billed-unit column the system's chain prices (DESIGN.md §10.4).

    Keyed by the ``per_query_{ts}.csv`` column name; every value is ``None`` when no query completed. An open-weight
    variant has no such column and gets an empty mapping.
    """
    if system in OPEN_WEIGHT_VARIANTS:
        return {}
    columns = [column for _, column, _ in components(system, models, prices)]
    completed = [r for r in rows if not has_error(r, system) and not is_refused(r, system)]
    if not completed:
        return dict.fromkeys(columns)
    out: dict[str, float | None] = {}
    for column in columns:
        values = [r[column] for r in completed]
        if any(v is None for v in values):
            raise ValueError(f"a query completed for {system} but {column} is empty")
        out[column] = sum(values) / len(values)
    return out


def gpu_seconds(rows: Sequence[Mapping[str, Any]], variant: str) -> dict[str, float]:
    """GPU seconds per query of an open-weight variant, for queries without an error and with the cell filled."""
    column = f"{variant_prefix(variant)}gpu_seconds"
    return {
        row["query_id"]: row[column]
        for row in rows
        if not has_error(row, variant) and row[column] is not None
    }


def gpu_lower_bound_per_1000(seconds: Sequence[float], prices: Prices) -> list[float]:
    """Per-query cost x 1,000 at 100% utilisation: GPU seconds x price per second (a lower bound, DESIGN.md §5.4)."""
    per_hour = _gpu_price_per_hour(prices)
    return [s * per_hour / SECONDS_PER_HOUR * QUERIES_PER_1000 for s in seconds]


def _gpu_price_per_hour(prices: Prices) -> float:
    if prices.gpu.price_per_hour is None:
        raise ConfigError("prices.yaml has no gpu.price_per_hour")
    return prices.gpu.price_per_hour


def gpu_dedicated_per_1000(prices: Prices) -> dict[str, float]:
    """Dedicated GPU at assumed traffic: price per hour / queries per hour x 1,000, keyed by queries per day."""
    per_hour = _gpu_price_per_hour(prices)
    return {
        str(per_day): per_hour / (per_day / 24.0) * QUERIES_PER_1000
        for per_day in prices.traffic_scenarios.queries_per_day
    }


# --- actual spend ----------------------------------------------------------------------------------------------


def _number(usage: Mapping[str, Any] | None, field: str, call: Mapping[str, Any]) -> float:
    """A numeric usage field, 0.0 when the call reported no usage (failed after all retries)."""
    if usage is None or usage.get(field) is None:
        return 0.0
    value = usage[field]
    if isinstance(value, bool) or not isinstance(value, int | float) or math.isnan(value):
        raise ValueError(f"call of {call['query_id']}: usage field {field!r} is not a number: {value!r}")
    return float(value)


def call_cost(call: Mapping[str, Any], models: RunModels, prices: Prices) -> float:
    """USD of one call's live usage (DESIGN.md §10.4); 0.0 for a call served by the local cache or a local embedding."""
    if call["local_cache_hit"]:
        return 0.0
    usage = call["usage"]
    match call["call"]:
        case "vlm":
            provider = models.vlm_providers.get(call["model_id"])
            if provider is None:
                raise ValueError(f"a vlm call used model {call['model_id']!r}, which is not a model of the run")
            tokens_in, tokens_out, _ = vlm_tokens(provider, usage)
            return (tokens_in or 0) * token_price(prices, call["model_id"], "input") + (tokens_out or 0) * token_price(
                prices, call["model_id"], "output"
            )
        case "embed_text":
            return _number(usage, TEXT_TOKEN_FIELD, call) * token_price(prices, call["model_id"], "input")
        case "embed_image":
            return _number(usage, IMAGE_TOKEN_FIELD, call) * token_price(prices, call["model_id"], "image_input")
        case "rerank":
            return _number(usage, RERANK_BILLED_FIELD[models.billing_unit], call) * rerank_unit_price(
                models.billing_unit, prices, call["model_id"]
            )
        case "local_embed":
            return 0.0  # a rented GPU bills by the hour, not per forward pass (the GPU range covers it)
        case _:
            raise ValueError(f"unknown call type {call['call']!r}")


@dataclass(frozen=True)
class Spend:
    """Actual spend of a set of calls: the total, the split by phase and the GPU seconds of ``local_embed`` rows."""

    total: float
    by_phase: Mapping[str, float]
    gpu_seconds_total: float


def actual_spend(calls: Sequence[Mapping[str, Any]], models: RunModels, prices: Prices) -> Spend:
    """Price the live usage of ``calls``: every call with ``local_cache_hit = false``, whatever its phase (DESIGN.md §5.4).

    ``by_phase`` has a key for every phase present among the calls. Calls that were paid and then failed downstream
    count; a call that failed after all retries reports no usage and adds 0.0.
    """
    by_phase: dict[str, float] = {}
    gpu_total = 0.0
    for call in calls:
        by_phase[call["phase"]] = by_phase.get(call["phase"], 0.0) + call_cost(call, models, prices)
        if call["call"] == "local_embed" and not call["local_cache_hit"]:
            gpu_total += _number(call["usage"], "gpu_seconds", call)
    return Spend(sum(by_phase.values(), 0.0), dict(sorted(by_phase.items())), gpu_total)


# --- indexing cost ---------------------------------------------------------------------------------------------


def index_cost(meta: Mapping[str, Any], models: RunModels, prices: Prices, *, variant: str | None) -> dict[str, Any]:
    """The ``indexing_cost`` entry of one ``index_meta.json`` (DESIGN.md §5.5, §10.4): its usage, wall time and counts, priced.

    Tokens are priced at the text price (``index == "text"``) or the image price (``"image"``); an open-weight
    variant index (``variant`` set) is priced from its GPU seconds at ``gpu.price_per_hour``.
    """

    def priced(usage: Mapping[str, Any]) -> float:
        if variant is not None:
            seconds = usage["gpu_seconds"]
            return float(seconds) / SECONDS_PER_HOUR * _gpu_price_per_hour(prices)
        field = "input" if meta["index"] == "text" else "image_input"
        return float(usage["tokens"]) * token_price(prices, models.embed_id, field)

    paid, scratch = meta["paid_usage"], meta["from_scratch_usage"]
    return {
        "paid": {
            "tokens": paid["tokens"],
            "gpu_seconds": paid["gpu_seconds"],
            "n_calls": paid["n_calls"],
            "cost_usd": priced(paid),
        },
        "from_scratch": {
            "tokens": scratch["tokens"],
            "gpu_seconds": scratch["gpu_seconds"],
            "n_items_by_batch_share": scratch["n_items_by_batch_share"],
            "cost_usd": priced(scratch),
        },
        "wall_s_total": meta["wall_s_total"],
        "has_cache_hits": meta["has_cache_hits"],
        "n_rows": meta["n_rows"],
        "n_duplicate_rows": meta["n_duplicate_rows"],
    }

