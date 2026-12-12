"""rerank_local and the tie-break rule (DESIGN.md §10.1)."""

from collections.abc import Sequence

import pytest

from benchmark.common.models import ScoredDoc
from benchmark.common.ranking import ranking_sort_key, rerank_local


def _texts(doc_id: str) -> str:
    return f"text-{doc_id}"


def test_sort_key_orders_score_desc_then_id_asc() -> None:
    docs = [ScoredDoc("b", 1.0), ScoredDoc("a", 1.0), ScoredDoc("c", 2.0)]
    assert [d.doc_id for d in sorted(docs, key=ranking_sort_key)] == ["c", "a", "b"]


def test_rerank_local_score_count_mismatch_raises() -> None:
    candidates = [ScoredDoc("a", 3.0), ScoredDoc("b", 2.0)]
    with pytest.raises(ValueError, match="one score per document"):
        rerank_local(
            "q", candidates, rank_window_size=2, doc_text=_texts, score_fn=lambda q, d: [1.0]
        )


def test_rerank_local_equal_scores_ordered_by_doc_id() -> None:
    candidates = [ScoredDoc("c", 3.0), ScoredDoc("a", 2.0), ScoredDoc("b", 1.0)]
    result = rerank_local(
        "q", candidates, rank_window_size=3, doc_text=_texts, score_fn=lambda q, d: [0.5, 0.5, 0.5]
    )
    assert [d.doc_id for d in result] == ["a", "b", "c"]


def test_rerank_local_reorders_head_by_model_score() -> None:
    candidates = [ScoredDoc("a", 3.0), ScoredDoc("b", 2.0)]
    result = rerank_local(
        "q", candidates, rank_window_size=2, doc_text=_texts, score_fn=lambda q, d: [0.1, 0.9]
    )
    assert result == [ScoredDoc("b", 0.9), ScoredDoc("a", 0.1)]


def test_rerank_local_tail_keeps_order_and_scores() -> None:
    candidates = [ScoredDoc("a", 5.0), ScoredDoc("b", 4.0), ScoredDoc("z", 3.0), ScoredDoc("c", 3.0)]
    seen: list[Sequence[str]] = []

    def score_fn(query: str, texts: Sequence[str]) -> list[float]:
        seen.append(texts)
        return [0.1, 0.9]

    result = rerank_local("q", candidates, rank_window_size=2, doc_text=_texts, score_fn=score_fn)
    assert seen == [["text-a", "text-b"]]
    assert result == [ScoredDoc("b", 0.9), ScoredDoc("a", 0.1), ScoredDoc("z", 3.0), ScoredDoc("c", 3.0)]
