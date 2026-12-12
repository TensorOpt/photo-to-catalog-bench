"""Windowed reranking and the benchmark's tie-break rule (DESIGN.md §4.1, §10.1).

Pure Python; imports only ``benchmark.common.models`` and the standard library.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from benchmark.common.models import ScoredDoc


def ranking_sort_key(scored_doc: ScoredDoc) -> tuple[float, str]:
    """Sort key of every ranked list: score descending, then ``doc_id`` ascending (DESIGN.md §10.1).

    The one home of the tie-break rule; exact float comparison is intended here.
    """
    return (-scored_doc.score, scored_doc.doc_id)


def rerank_local(
    query: str,
    candidates: Sequence[ScoredDoc],
    *,
    rank_window_size: int,
    doc_text: Callable[[str], str],
    score_fn: Callable[[str, Sequence[str]], Sequence[float]],
) -> list[ScoredDoc]:
    """Re-rank the top ``rank_window_size`` candidates with ``score_fn`` (DESIGN.md §10.1).

    Only the head (top ``rank_window_size`` candidates) is rescored: ``score_fn`` is called once
    with ``(query, [doc_text(c.doc_id) for c in head])`` and returns one score per text (higher =
    more relevant). The head is returned as ``ScoredDoc(doc_id, model_score)`` sorted by
    :func:`ranking_sort_key`. The tail keeps its input order and scores and follows the head.
    Raises ``ValueError`` when ``score_fn`` returns a different number of scores than texts.
    """
    head = list(candidates[:rank_window_size])
    tail = list(candidates[rank_window_size:])

    model_scores = list(score_fn(query, [doc_text(candidate.doc_id) for candidate in head]))
    if len(model_scores) != len(head):
        raise ValueError(
            f"score_fn returned {len(model_scores)} scores for {len(head)} documents; "
            "it must return exactly one score per document."
        )

    reranked_head = [
        ScoredDoc(candidate.doc_id, model_score)
        for candidate, model_score in zip(head, model_scores, strict=True)
    ]
    reranked_head.sort(key=ranking_sort_key)
    return reranked_head + tail
