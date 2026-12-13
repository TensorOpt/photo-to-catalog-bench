"""Exact search with deterministic cut-off, B's adaptive k and FAISS threads (DESIGN.md §4.1, §4.4, §5.3)."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Any, cast

import faiss
import numpy as np
import pytest

from benchmark.common.protocols import Searcher
from benchmark.search import (
    ExactSearcher,
    ImageProductSearcher,
    apply_faiss_threads,
    assert_faiss_threads,
    fetch_ranked,
    normalise_rows,
)

QUERY = np.array([1.0, 0.0], dtype=np.float32)


def _unit(angles: Sequence[float]) -> np.ndarray:
    """2-D unit vectors at the given angles; the score against ``QUERY`` is ``cos(angle)``."""
    radians = np.asarray(angles, dtype=np.float64)
    return np.stack([np.cos(radians), np.sin(radians)], axis=1).astype(np.float32)


def _index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


class _RecordingIndex:
    """Delegates to a real index and records every requested row count."""

    def __init__(self, index: faiss.IndexFlatIP) -> None:
        self._index = index
        self.requested: list[int] = []

    @property
    def ntotal(self) -> int:
        return int(self._index.ntotal)

    @property
    def d(self) -> int:
        return int(self._index.d)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        self.requested.append(k)
        return cast(tuple[np.ndarray, np.ndarray], self._index.search(queries, k))


@pytest.fixture
def restore_threads() -> Iterator[None]:
    original = faiss.omp_get_max_threads()
    yield
    faiss.omp_set_num_threads(original)


# --- FAISS threads (DESIGN.md §5.3) ---------------------------------------------------------------------


def test_apply_faiss_threads_sets_thread_count(restore_threads: None) -> None:
    apply_faiss_threads(2)
    assert faiss.omp_get_max_threads() == 2
    apply_faiss_threads(1)
    assert faiss.omp_get_max_threads() == 1


def test_assert_faiss_threads_passes_when_equal(restore_threads: None) -> None:
    apply_faiss_threads(1)
    assert_faiss_threads(1)


def test_assert_faiss_threads_raises_on_mismatch(restore_threads: None) -> None:
    apply_faiss_threads(1)
    with pytest.raises(RuntimeError, match="faiss_threads"):
        assert_faiss_threads(2)


@pytest.mark.parametrize("bad", [0, -1])
def test_apply_faiss_threads_rejects_non_positive(bad: int) -> None:
    with pytest.raises(ValueError, match="faiss_threads"):
        apply_faiss_threads(bad)


# --- exact search and cut-off (DESIGN.md §4.1) ----------------------------------------------------------


def test_identical_vectors_keep_smallest_ids_and_double_overfetch() -> None:
    # 130 identical vectors, ids inserted in reverse so row order is not ID order.
    ids = [f"e{n:03d}" for n in reversed(range(130))]
    recording = _RecordingIndex(_index(_unit([0.3] * 130)))
    result = fetch_ranked(
        cast(Any, recording), ids, QUERY, 100, 4, keep_tie_group=False
    )
    assert [d.doc_id for d in result] == [f"e{n:03d}" for n in range(100)]
    # over-fetch 4, 8, 16, then the clamp to ntotal ends the loop.
    assert recording.requested == [104, 108, 116, 130]


def test_identical_vectors_fewer_than_k_returns_all_without_padding() -> None:
    ids = [f"e{n:03d}" for n in range(80)]
    result = fetch_ranked(
        _index(_unit([0.3] * 80)), ids, QUERY, 100, 64, keep_tie_group=False
    )
    assert [d.doc_id for d in result] == ids
    assert all(d.doc_id in set(ids) for d in result)
    assert all(d.score > -1e30 for d in result)  # no -FLT_MAX padding read as a result


def test_loop_stops_at_ntotal_for_all_tied_index() -> None:
    recording = _RecordingIndex(_index(_unit([0.3] * 80)))
    fetch_ranked(
        cast(Any, recording),
        [f"e{n:03d}" for n in range(80)],
        QUERY,
        100,
        64,
        keep_tie_group=False,
    )
    assert recording.requested == [80]


def test_distinct_scores_rank_best_first_and_stop_after_one_pass() -> None:
    angles = [0.5, 0.1, 0.9, 0.3, 0.7]  # score order: row1, row3, row0, row4, row2
    ids = ["a", "b", "c", "d", "e"]
    recording = _RecordingIndex(_index(_unit(angles)))
    result = fetch_ranked(cast(Any, recording), ids, QUERY, 2, 1, keep_tie_group=False)
    assert [d.doc_id for d in result] == ["b", "d"]
    assert recording.requested == [3]


def test_tie_at_cutoff_is_broken_by_entry_id() -> None:
    # k = 2; rows 1..3 tie at the 2nd score; ids make row 3 the smallest of the tie.
    angles = [0.1, 0.4, 0.4, 0.4, 0.8]
    ids = ["z0", "m", "n", "b", "q"]
    result = fetch_ranked(_index(_unit(angles)), ids, QUERY, 2, 1, keep_tie_group=False)
    assert [d.doc_id for d in result] == ["z0", "b"]


def test_scores_are_descending_then_id_ascending() -> None:
    angles = [0.2, 0.2, 0.6, 0.1]
    ids = ["y", "x", "w", "v"]
    result = fetch_ranked(_index(_unit(angles)), ids, QUERY, 4, 8, keep_tie_group=False)
    assert [d.doc_id for d in result] == ["v", "x", "y", "w"]


def test_keep_tie_group_returns_every_entry_at_or_above_kth_score() -> None:
    angles = [0.1, 0.4, 0.4, 0.4, 0.8]
    ids = ["z0", "m", "n", "b", "q"]
    result = fetch_ranked(_index(_unit(angles)), ids, QUERY, 2, 1, keep_tie_group=True)
    assert [d.doc_id for d in result] == ["z0", "b", "m", "n"]


def test_empty_index_returns_nothing() -> None:
    assert fetch_ranked(_index(_unit([])), [], QUERY, 5, 4, keep_tie_group=False) == []


@pytest.mark.parametrize(
    ("k", "overfetch"),
    [(0, 4), (-1, 4), (3, 0), (3, -2)],
)
def test_fetch_ranked_rejects_non_positive_k_or_overfetch(k: int, overfetch: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        fetch_ranked(_index(_unit([0.1])), ["a"], QUERY, k, overfetch, keep_tie_group=False)


def test_fetch_ranked_rejects_id_map_of_wrong_length() -> None:
    with pytest.raises(ValueError, match="entry_ids"):
        fetch_ranked(_index(_unit([0.1, 0.2])), ["a"], QUERY, 1, 4, keep_tie_group=False)


def test_fetch_ranked_rejects_wrong_query_shape() -> None:
    bad = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="query_vector"):
        fetch_ranked(_index(_unit([0.1])), ["a"], bad, 1, 4, keep_tie_group=False)


def test_exact_searcher_is_a_searcher_and_ranks() -> None:
    searcher = ExactSearcher(_index(_unit([0.5, 0.1, 0.3])), ["a", "b", "c"], overfetch=4)
    assert isinstance(searcher, Searcher)
    assert [d.doc_id for d in searcher.search(QUERY, top_k=2)] == ["b", "c"]


def test_exact_searcher_bulk_search_is_aligned() -> None:
    searcher = ExactSearcher(_index(_unit([0.0, 1.5])), ["near", "far"], overfetch=4)
    up = np.array([0.0, 1.0], dtype=np.float32)
    results = searcher.bulk_search([QUERY, up], top_k=1)
    assert [r[0].doc_id for r in results] == ["near", "far"]


def test_exact_searcher_validates_id_map_at_construction() -> None:
    with pytest.raises(ValueError, match="entry_ids"):
        ExactSearcher(_index(_unit([0.1, 0.2])), ["a"], overfetch=4)


def test_exact_searcher_tie_at_cutoff_keeps_smallest_ids_and_stops_before_ntotal() -> None:
    # 5 identical top vectors (ids inserted in reverse), 10 entries scoring below the tie.
    tied_ids = [f"t{n}" for n in reversed(range(5))]
    low_ids = [f"l{n:02d}" for n in range(10)]
    angles = [0.1] * 5 + [0.5 + 0.01 * n for n in range(10)]
    recording = _RecordingIndex(_index(_unit(angles)))
    searcher = ExactSearcher(cast(Any, recording), tied_ids + low_ids, overfetch=1)

    result = searcher.search(QUERY, top_k=2)

    assert [d.doc_id for d in result] == ["t0", "t1"]  # exactly k, not the whole tie group
    assert recording.requested == [3, 4, 6]  # doubled until the tie was covered, then stopped
    assert max(recording.requested) < 15


def test_exact_searcher_rejects_non_positive_overfetch() -> None:
    with pytest.raises(ValueError, match="overfetch"):
        ExactSearcher(_index(_unit([0.1])), ["a"], overfetch=0)


# --- B: image-to-product aggregation and adaptive k (DESIGN.md §4.4) ------------------------------------


def _b_searcher(
    angles: Sequence[float],
    products: Sequence[str],
    *,
    image_ids: Sequence[str] | None = None,
    initial_k: int,
    overfetch: int,
) -> ImageProductSearcher:
    ids = image_ids or [f"i{n:05d}" for n in range(len(angles))]
    return ImageProductSearcher(
        _index(_unit(angles)), ids, products, initial_k=initial_k, overfetch=overfetch
    )


def test_one_product_owning_over_a_thousand_top_images_still_yields_100_products() -> None:
    # P0 owns 1,100 images that all outscore every other product's single image.
    n_heavy, n_other = 1100, 1400
    angles = [0.0001 * n for n in range(n_heavy)] + [0.2 + 0.0001 * n for n in range(n_other)]
    products = ["P0"] * n_heavy + [f"Q{n:04d}" for n in range(n_other)]
    searcher = _b_searcher(angles, products, initial_k=1000, overfetch=64)

    result = searcher.search_with_stats(QUERY, top_k=100)

    assert len(result.docs) == 100
    assert len({d.doc_id for d in result.docs}) == 100
    assert result.docs[0].doc_id == "P0"
    assert result.k_final == 2000
    assert result.n_images_kept == 2000


def test_boundary_tie_group_product_with_smaller_id_enters_top_100() -> None:
    # top_k = 3 products, initial k = 3 images. The 3rd and 4th images tie; the first of them
    # (smaller image ID) belongs to pC, the second to pA. Cutting at 3 images would keep pC, but
    # pA has the smaller product_id and must win the tie.
    angles = [0.1, 0.2, 0.5, 0.5, 0.9]
    products = ["pB", "pD", "pC", "pA", "pE"]
    image_ids = ["i1", "i2", "i3", "i4", "i5"]
    searcher = _b_searcher(angles, products, image_ids=image_ids, initial_k=3, overfetch=1)

    result = searcher.search_with_stats(QUERY, top_k=3)

    assert [d.doc_id for d in result.docs] == ["pB", "pD", "pA"]
    assert result.k_final == 3
    assert result.n_images_kept == 4


def test_product_score_is_max_image_score_and_ties_break_by_product_id() -> None:
    angles = [0.3, 0.1, 0.3, 0.6]
    products = ["pB", "pA", "pA", "pC"]
    searcher = _b_searcher(angles, products, initial_k=10, overfetch=4)
    docs = searcher.search(QUERY, top_k=10)
    assert [d.doc_id for d in docs] == ["pA", "pB", "pC"]
    assert docs[0].score == pytest.approx(float(np.cos(0.1)), abs=1e-6)
    # pA's second image (angle 0.3) does not lower or duplicate its product.
    assert len({d.doc_id for d in docs}) == 3


def test_fewer_than_100_products_returns_all_with_clamped_k() -> None:
    angles = [0.1, 0.2, 0.3, 0.4, 0.5]
    products = ["a", "b", "a", "c", "b"]
    searcher = _b_searcher(angles, products, initial_k=1000, overfetch=64)
    result = searcher.search_with_stats(QUERY, top_k=100)
    assert [d.doc_id for d in result.docs] == ["a", "b", "c"]
    assert result.k_final == 5
    assert result.n_images_kept == 5


def test_tie_group_reaching_ntotal_keeps_nominal_k() -> None:
    # DESIGN.md §4.4 example: the tie group at the k-th score runs to ntotal, so 15 images are kept
    # at nominal k = 10 and the loop ends with fewer than top_k products.
    products = ["a"] * 8 + ["b"] * 7
    searcher = _b_searcher([0.3] * 15, products, initial_k=10, overfetch=10)
    result = searcher.search_with_stats(QUERY, top_k=100)
    assert result.k_final == 10
    assert result.n_images_kept == 15
    assert [d.doc_id for d in result.docs] == ["a", "b"]


def test_k_doubles_to_ntotal_when_distinct_scores_leave_products_missing() -> None:
    # Distinct scores: nominal k = 10 keeps 10 images (1 product); k doubles, clamped to 15.
    angles = [0.01 * n for n in range(15)]
    products = ["a"] * 12 + ["b", "c", "d"]
    searcher = _b_searcher(angles, products, initial_k=10, overfetch=10)
    result = searcher.search_with_stats(QUERY, top_k=100)
    assert result.k_final == 15
    assert result.n_images_kept == 15
    assert [d.doc_id for d in result.docs] == ["a", "b", "c", "d"]


def test_enough_products_stops_without_doubling() -> None:
    angles = [0.01 * n for n in range(30)]
    products = [f"p{n:02d}" for n in range(30)]
    searcher = _b_searcher(angles, products, initial_k=10, overfetch=2)
    result = searcher.search_with_stats(QUERY, top_k=5)
    assert [d.doc_id for d in result.docs] == [f"p{n:02d}" for n in range(5)]
    assert result.k_final == 10
    assert result.n_images_kept == 10


def test_search_matches_search_with_stats_docs() -> None:
    angles = [0.4, 0.2, 0.6]
    searcher = _b_searcher(angles, ["a", "b", "c"], initial_k=2, overfetch=1)
    assert searcher.search(QUERY, top_k=2) == searcher.search_with_stats(QUERY, top_k=2).docs
    assert isinstance(searcher, Searcher)


def test_empty_image_index_returns_no_products() -> None:
    searcher = _b_searcher([], [], initial_k=1000, overfetch=64)
    result = searcher.search_with_stats(QUERY, top_k=100)
    assert result.docs == []
    assert result.k_final == 0
    assert result.n_images_kept == 0


def test_image_product_searcher_validates_alignment_and_settings() -> None:
    index = _index(_unit([0.1, 0.2]))
    with pytest.raises(ValueError, match="image_ids"):
        ImageProductSearcher(index, ["a"], ["p", "q"], initial_k=10, overfetch=4)
    with pytest.raises(ValueError, match="product_ids"):
        ImageProductSearcher(index, ["a", "b"], ["p"], initial_k=10, overfetch=4)
    with pytest.raises(ValueError, match="at least 1"):
        ImageProductSearcher(index, ["a", "b"], ["p", "q"], initial_k=0, overfetch=4)
    with pytest.raises(ValueError, match="at least 1"):
        ImageProductSearcher(index, ["a", "b"], ["p", "q"], initial_k=10, overfetch=0)
    searcher = ImageProductSearcher(index, ["a", "b"], ["p", "q"], initial_k=10, overfetch=4)
    with pytest.raises(ValueError, match="top_k"):
        searcher.search(QUERY, top_k=0)


def test_image_product_searcher_rejects_a_duplicate_image_product_pair() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ImageProductSearcher(_index(_unit([0.1, 0.2])), ["a", "a"], ["p", "p"], initial_k=10, overfetch=4)


def test_a_shared_image_returns_both_products_with_the_same_score() -> None:
    # image "s" is on products pB and pA (two rows, one vector); image "x" belongs to pC.
    angles = [0.1, 0.1, 0.5]
    searcher = _b_searcher(angles, ["pB", "pA", "pC"], image_ids=["s", "s", "x"], initial_k=10, overfetch=4)
    result = searcher.search_with_stats(QUERY, top_k=3)
    assert [d.doc_id for d in result.docs] == ["pA", "pB", "pC"]  # tied products sort by product_id
    assert math.isclose(result.docs[0].score, result.docs[1].score, abs_tol=1e-6)
    assert result.n_images_kept == 3  # rows are counted: the shared image counts twice


def _row_order(searcher: ImageProductSearcher, index_angles: Sequence[float]) -> list[tuple[str, str]]:
    """The (image_id, product_id) rows in the order B's cut-off ranks them."""
    ranked = fetch_ranked(
        _index(_unit(index_angles)), searcher._row_keys, QUERY, len(index_angles), 1, keep_tie_group=True
    )
    return [tuple(doc.doc_id.split("\0")) for doc in ranked]  # type: ignore[misc]


def test_tied_rows_sort_by_image_id_then_product_id() -> None:
    angles = [0.2, 0.2, 0.2, 0.2]
    searcher = _b_searcher(angles, ["p2", "p1", "p3", "p0"], image_ids=["b", "b", "a", "c"], initial_k=2, overfetch=1)
    assert _row_order(searcher, angles) == [("a", "p3"), ("b", "p1"), ("b", "p2"), ("c", "p0")]
    # the products of a tie group still sort by product_id
    assert [d.doc_id for d in searcher.search(QUERY, top_k=4)] == ["p0", "p1", "p2", "p3"]


def test_image_ids_that_prefix_each_other_sort_like_tuples() -> None:
    angles = [0.2, 0.2]
    searcher = _b_searcher(angles, ["pz", "pa"], image_ids=["a", "ab"], initial_k=2, overfetch=1)
    assert _row_order(searcher, angles) == [("a", "pz"), ("ab", "pa")]  # "a" < "ab", though "pz" > "pa"


# --- client-side L2 normalisation of catalog vectors (DESIGN.md §4.1) ---------------------------------


def test_normalise_rows_gives_unit_rows_in_place_and_keeps_directions() -> None:
    matrix = np.array([[3.0, 4.0], [0.0, 2.0], [1e-3, 0.0]], dtype=np.float32)
    normalise_rows(matrix)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, rtol=0.0, atol=1e-6)
    assert np.allclose(matrix, [[0.6, 0.8], [0.0, 1.0], [1.0, 0.0]], rtol=0.0, atol=1e-6)


def test_a_vector_of_norm_3_ranks_like_its_unit_norm_version() -> None:
    unit = _unit([0.1, 0.5, 1.0, 1.4])
    scaled = unit * np.array([[3.0], [0.5], [7.0], [1.0]], dtype=np.float32)
    normalise_rows(scaled)
    assert [d.doc_id for d in fetch_ranked(_index(scaled), list("abcd"), QUERY, 4, 4, keep_tie_group=False)] == list("abcd")
    assert np.allclose(scaled, unit, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_normalise_rows_refuses_a_row_it_cannot_normalise(bad: float) -> None:
    matrix = np.array([[1.0, 0.0], [bad, 0.0] if bad == 0.0 else [bad, bad]], dtype=np.float32)
    with pytest.raises(ValueError, match="row 1"):
        normalise_rows(matrix)


def test_normalise_rows_needs_a_2d_float32_matrix() -> None:
    with pytest.raises(ValueError, match="2-D float32"):
        normalise_rows(np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError, match="2-D float32"):
        normalise_rows(np.ones((2, 3), dtype=np.float64))
