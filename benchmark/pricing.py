"""Which per-query usage columns a system is billed for, and at what price (DESIGN.md §5.4, §9.6).

The one home of the column-to-price mapping: ``analyze`` prices the measured usage of a run with it
(:mod:`benchmark.evaluation.cost`) and the budget guard prices the usage of a smoke run with it
(:mod:`benchmark.budget`), so the two cannot disagree on a column or a price. Nothing here calls a model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from benchmark.common.usage import GPU_SECONDS_FIELD
from benchmark.config import (
    A_LARGE,
    A_R_FAST,
    Prices,
    rerank_unit_price,
    token_price,
)
from benchmark.io_csv import variant_prefix

#: The component names of a token-priced system (DESIGN.md §10.4 ``cost_per_1000_usd.breakdown``).
VLM_INPUT, VLM_OUTPUT, EMBED, RERANK = "vlm_input", "vlm_output", "embed", "rerank"


@dataclass(frozen=True)
class PricedModels:
    """The models a run bills and the unit its reranker is billed in."""

    embed_id: str
    rerank_id: str
    vlm_id: str
    large_vlm_id: str | None
    fast_rerank_id: str | None
    billing_unit: str | None

    @property
    def rerank_ids(self) -> tuple[str, ...]:
        return (self.rerank_id,) if self.fast_rerank_id is None else (self.rerank_id, self.fast_rerank_id)

    @property
    def vlm_ids(self) -> tuple[str, ...]:
        return (self.vlm_id,) if self.large_vlm_id is None else (self.vlm_id, self.large_vlm_id)


def gpu_seconds_column(variant: str) -> str:
    """The ``per_query_{ts}.csv`` column of an open-weight variant's GPU seconds."""
    return f"{variant_prefix(variant)}{GPU_SECONDS_FIELD}"


def components(system: str, models: PricedModels, prices: Prices) -> list[tuple[str, str, float]]:
    """``(component, per-query column, price of one unit)`` of a token-priced system."""
    embed_text = token_price(prices, models.embed_id, "input")

    def caption_parts(prefix: str, vlm_id: str) -> list[tuple[str, str, float]]:
        return [
            (VLM_INPUT, f"{prefix}vlm_input_tokens", token_price(prices, vlm_id, "input")),
            (VLM_OUTPUT, f"{prefix}vlm_output_tokens", token_price(prices, vlm_id, "output")),
            (EMBED, f"{prefix}embed_tokens", embed_text),
        ]

    match system:
        case "A":
            return caption_parts("a_", models.vlm_id)
        case "A+R":
            return [
                *caption_parts("a_", models.vlm_id),
                (RERANK, "r_billed", rerank_unit_price(models.billing_unit, prices, models.rerank_id)),
            ]
        case "B" | "C":
            return [(EMBED, "q_embed_tokens", token_price(prices, models.embed_id, "image_input"))]
        case _ if system == A_LARGE:
            if models.large_vlm_id is None:
                raise ValueError("a-large is not active in this run")
            return caption_parts(variant_prefix(A_LARGE), models.large_vlm_id)
        case _ if system == A_R_FAST:
            if models.fast_rerank_id is None:
                raise ValueError("a+r-fast is not active in this run")
            return [
                *caption_parts("a_", models.vlm_id),
                (RERANK, f"{variant_prefix(A_R_FAST)}billed", rerank_unit_price(models.billing_unit, prices, models.fast_rerank_id)),
            ]
        case _:
            raise ValueError(f"system {system!r} is not priced per token: expected one of A, A+R, B, C, a-large, a+r-fast")


def distinct_components(systems: Sequence[str], models: PricedModels, prices: Prices) -> list[tuple[str, str, str, float]]:
    """``(system, component, column, price)`` of every column the ``systems`` are billed for, each column once.

    A column shared by two systems (A+R and ``a+r-fast`` read A's caption columns) belongs to the first system
    that names it.
    """
    seen: set[str] = set()
    found = []
    for system in systems:
        for component, column, unit_price in components(system, models, prices):
            if column not in seen:
                seen.add(column)
                found.append((system, component, column, unit_price))
    return found
