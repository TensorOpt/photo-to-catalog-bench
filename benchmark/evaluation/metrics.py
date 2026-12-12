"""Retrieval metrics: Hit@k, reciprocal rank, first relevant rank (DESIGN.md §6.1, §10.5).

Written new; the house ``Evaluator`` is not reused (DESIGN.md §10.5). A ranking is a sequence of
product IDs in rank order (rank 1 first). The relevant set holds every product of the query's
group (DESIGN.md §3.5), so several products can be relevant. Accuracy is computed only by
``analyze`` (DESIGN.md §10.4); these are the pure per-query functions.
"""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Any

from benchmark.config import RANKING_DEPTH

HIT_CUTOFFS: tuple[int, ...] = (1, 5, RANKING_DEPTH)
"""The k of the ``hit@k`` columns of ``metrics_{ts}.csv`` (DESIGN.md §6.1, §10.4)."""

MRR_CUTOFF = RANKING_DEPTH
"""The k of ``mrr@100`` (DESIGN.md §6.1)."""


def _require_positive(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")


def _check_inputs(ranking: Sequence[str], relevant: AbstractSet[str]) -> None:
    """Reject inputs DESIGN.md §6.1 calls an error: they are upstream bugs, never scored."""
    if isinstance(ranking, str):
        raise ValueError("a ranking is a sequence of product IDs, not a string")  # noqa: TRY004 - ValueError by decision, like every other bad ranking
    if len(ranking) > RANKING_DEPTH:
        raise ValueError(f"a ranking holds at most {RANKING_DEPTH} products, got {len(ranking)}")
    if len(set(ranking)) != len(ranking):
        raise ValueError("a ranking holds unique product IDs, found a duplicate")
    if not relevant:
        raise ValueError("the relevant set is empty")


def _hit(rank: int | None, k: int) -> int:
    """The one home of the Hit@k rule, applied to a first relevant rank."""
    _require_positive(k)
    return int(rank is not None and rank <= k)


def _reciprocal(rank: int | None, k: int) -> float:
    """The one home of the reciprocal-rank cut-off, applied to a first relevant rank."""
    _require_positive(k)
    if rank is None or rank > k:
        return 0.0
    return 1.0 / rank


def first_relevant_rank(ranking: Sequence[str], relevant: AbstractSet[str]) -> int | None:
    """1-based rank of the first relevant product, or ``None`` on a miss (DESIGN.md §6.1).

    Raises ``ValueError`` for a ranking given as a string, longer than 100 or with a duplicate
    product ID, and for an empty relevant set. The public functions all go through this check.
    """
    _check_inputs(ranking, relevant)
    for rank, product_id in enumerate(ranking, start=1):
        if product_id in relevant:
            return rank
    return None


def hit_at_k(ranking: Sequence[str], relevant: AbstractSet[str], k: int) -> int:
    """1 if a relevant product is among the first ``k``, else 0; ``k`` must be positive."""
    return _hit(first_relevant_rank(ranking, relevant), k)


def reciprocal_rank(ranking: Sequence[str], relevant: AbstractSet[str], k: int) -> float:
    """``1 / rank`` of the first relevant product when that rank is at most ``k``, else 0.0."""
    return _reciprocal(first_relevant_rank(ranking, relevant), k)


def metrics_row(
    variant: str, query_id: str, ranking: Sequence[str], relevant: AbstractSet[str]
) -> dict[str, Any]:
    """One ``metrics_{ts}.csv`` row, keyed by ``io_csv.METRICS_HEADER`` (DESIGN.md §10.4).

    A miss, an empty ranking included, has hit columns 0, ``mrr@100`` 0.0 and a ``None``
    ``first_relevant_rank`` (an empty cell); ``n_results`` is ``len(ranking)``. An invalid input
    raises ``ValueError`` naming the variant and the query.
    """
    try:
        rank = first_relevant_rank(ranking, relevant)
    except ValueError as exc:
        raise ValueError(f"variant {variant!r}, query {query_id!r}: {exc}") from exc
    row: dict[str, Any] = {"variant": variant, "query_id": query_id}
    for k in HIT_CUTOFFS:
        row[f"hit@{k}"] = _hit(rank, k)
    row[f"mrr@{MRR_CUTOFF}"] = _reciprocal(rank, MRR_CUTOFF)
    row["first_relevant_rank"] = rank
    row["n_results"] = len(ranking)
    return row
