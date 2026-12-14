"""What each system's call chain is and when a query counts as failed, refused or latency-eligible (DESIGN.md §5.6).

A system's *chain* is the set of per-query columns of the calls it depends on: A needs the VLM and the caption
embedding, A+R also the rerank, B and C the query-image embedding, a variant its own calls plus the main calls it
builds on (``a+r-fast``: A's chain; ``a-large``, ``b-dinov2``, ``b-siglip2``: only their own). The rules here are the
one home of those facts for ``bench run`` and ``bench analyze``; they read ``per_query_{ts}.csv`` rows as read by
``io_csv.read_per_query_csv`` (empty cells are ``None``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from benchmark.config import A_LARGE, A_R_FAST
from benchmark.io_csv import variant_prefix

REASON_FAILURE, REASON_REFUSAL, REASON_CACHE_HIT, REASON_RETRY = "failure", "refusal", "cache_hit", "retry"
#: The reasons a query is not latency-eligible, in the order they are tried (DESIGN.md §10.4).
EXCLUSION_REASONS = (REASON_FAILURE, REASON_REFUSAL, REASON_CACHE_HIT, REASON_RETRY)

#: The system a variant modifies (DESIGN.md §6.5): its automatic contrast is (variant, base).
VARIANT_BASE: Mapping[str, str] = {A_LARGE: "A", A_R_FAST: "A+R", "b-dinov2": "B", "b-siglip2": "B"}


@dataclass(frozen=True)
class Chain:
    """The per-query columns of one system.

    ``attempts`` are the attempt columns of the calls in the chain (none for a local model), ``errors`` the error
    columns, ``refused`` the refusal column (``None`` if the system cannot be refused), ``total`` and ``incl_retries``
    the composite timing columns, and ``stages`` the stage name to column of the latency breakdown.
    """

    system: str
    attempts: tuple[str, ...]
    errors: tuple[str, ...]
    refused: str | None
    total: str
    incl_retries: str
    stages: Mapping[str, str]


_A_STAGES = {"caption": "a_ms_caption", "embed": "a_ms_embed", "search": "a_ms_search"}
_A_ATTEMPTS = ("a_vlm_attempts", "a_embed_attempts")


def _open_weight(variant: str) -> Chain:
    p = variant_prefix(variant)
    total = f"{p}ms_total"
    return Chain(
        variant, (), (f"{p}error",), None, total, total,
        {"preprocess": f"{p}ms_preprocess", "embed": f"{p}ms_embed", "search": f"{p}ms_search"},
    )


_LARGE = variant_prefix(A_LARGE)
_FAST = variant_prefix(A_R_FAST)

CHAINS: Mapping[str, Chain] = {
    "A": Chain("A", _A_ATTEMPTS, ("a_error",), "a_refused", "a_ms_total", "a_ms_total_incl_retries", _A_STAGES),
    "A+R": Chain(
        "A+R", (*_A_ATTEMPTS, "r_attempts"), ("a_error", "r_error"), "a_refused", "r_ms_total",
        "r_ms_total_incl_retries", {**_A_STAGES, "rerank": "r_ms_rerank"},
    ),
    "B": Chain("B", ("q_attempts",), ("q_error",), None, "b_ms_total", "b_ms_total_incl_retries", {"embed": "q_ms_embed", "search": "b_ms_search"}),
    "C": Chain("C", ("q_attempts",), ("q_error",), None, "c_ms_total", "c_ms_total_incl_retries", {"embed": "q_ms_embed", "search": "c_ms_search"}),
    A_LARGE: Chain(
        A_LARGE, (f"{_LARGE}vlm_attempts", f"{_LARGE}embed_attempts"), (f"{_LARGE}error",), f"{_LARGE}refused",
        f"{_LARGE}ms_total", f"{_LARGE}ms_total_incl_retries",
        {"caption": f"{_LARGE}ms_caption", "embed": f"{_LARGE}ms_embed", "search": f"{_LARGE}ms_search"},
    ),
    A_R_FAST: Chain(
        A_R_FAST, (*_A_ATTEMPTS, f"{_FAST}attempts"), ("a_error", f"{_FAST}error"), "a_refused", f"{_FAST}ms_total",
        f"{_FAST}ms_total_incl_retries", {**_A_STAGES, "rerank": f"{_FAST}ms_rerank"},
    ),
    "b-dinov2": _open_weight("b-dinov2"),
    "b-siglip2": _open_weight("b-siglip2"),
}


def chain_of(system: str) -> Chain:
    """The chain of ``system``; ``ValueError`` for an unknown ID."""
    try:
        return CHAINS[system]
    except KeyError:
        raise ValueError(f"unknown system {system!r}; expected one of {list(CHAINS)}") from None


def has_error(row: Mapping[str, Any], system: str) -> bool:
    """Whether a call in ``system``'s chain failed after all retries."""
    return any(row[column] is not None for column in chain_of(system).errors)


def is_refused(row: Mapping[str, Any], system: str) -> bool:
    """Whether the caption of ``system``'s chain was refused (never for B, C and the open-weight variants)."""
    column = chain_of(system).refused
    return column is not None and row[column] is True


def is_miss_without_result(row: Mapping[str, Any], system: str) -> bool:
    """A failed or refused query has no ranking and is scored as a miss (DESIGN.md §5.6, §6.1)."""
    return has_error(row, system) or is_refused(row, system)


def exclusion_reason(row: Mapping[str, Any], system: str) -> str | None:
    """Why the query is not latency-eligible for ``system``, or ``None`` when it is (DESIGN.md §5.6).

    Eligible means every call in the system's own chain succeeded on the first attempt, with no refusal and no local
    cache hit. One reason per query, tried in the order failure, refusal, cache_hit, retry. A call whose attempts cell
    is empty, or a system whose total timing is empty, was served from the cache (smoke runs only).
    """
    chain = chain_of(system)
    if has_error(row, system):
        return REASON_FAILURE
    if is_refused(row, system):
        return REASON_REFUSAL
    if any(row[column] is None for column in chain.attempts) or row[chain.total] is None:
        return REASON_CACHE_HIT
    if any(row[column] != 1 for column in chain.attempts):
        # 0 attempts only follows a failure or refusal, which were tried first; so this is a retry
        return REASON_RETRY
    return None


def retry_ok(row: Mapping[str, Any], system: str) -> bool:
    """Whether the query enters the latency sensitivity row: every call succeeded eventually, timings filled."""
    return not is_miss_without_result(row, system) and row[chain_of(system).incl_retries] is not None
