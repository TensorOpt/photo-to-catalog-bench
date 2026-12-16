"""Retrieval metrics on hand-made rankings (DESIGN.md §6.1, §9.4 ``metrics``)."""

import math

import pytest

from benchmark.config import RANKING_DEPTH
from benchmark.evaluation.metrics import (
    first_relevant_rank,
    hit_at_k,
    metrics_row,
    reciprocal_rank,
)
from benchmark.io_csv import METRICS_HEADER

ZERO_ABS_TOL = 1e-6


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=ZERO_ABS_TOL)


def _filler(count: int) -> list[str]:
    return [f"x{i}" for i in range(count)]


def test_relevant_at_rank_one() -> None:
    ranking = ["g", "a", "b"]
    assert first_relevant_rank(ranking, {"g"}) == 1
    assert hit_at_k(ranking, {"g"}, 1) == 1
    assert _close(reciprocal_rank(ranking, {"g"}, 100), 1.0)


def test_relevant_at_rank_three() -> None:
    ranking = ["a", "b", "g", "c"]
    assert first_relevant_rank(ranking, {"g"}) == 3
    assert hit_at_k(ranking, {"g"}, 1) == 0
    assert hit_at_k(ranking, {"g"}, 5) == 1
    assert _close(reciprocal_rank(ranking, {"g"}, 100), 1 / 3)


def test_hit_at_5_boundary() -> None:
    assert hit_at_k([*_filler(4), "g"], {"g"}, 5) == 1
    assert hit_at_k([*_filler(5), "g"], {"g"}, 5) == 0


def test_hit_at_100_boundary() -> None:
    assert hit_at_k([*_filler(99), "g"], {"g"}, 100) == 1
    assert hit_at_k(_filler(100), {"g"}, 100) == 0


def test_reciprocal_rank_cutoff() -> None:
    assert _close(reciprocal_rank([*_filler(99), "g"], {"g"}, 100), 1 / 100)
    assert _close(reciprocal_rank(_filler(100), {"g"}, 100), 0.0)


def test_reciprocal_rank_cutoff_below_ranking_length() -> None:
    ranking = [*_filler(5), "g"]
    assert _close(reciprocal_rank(ranking, {"g"}, 5), 0.0)
    assert _close(reciprocal_rank(ranking, {"g"}, 6), 1 / 6)
    assert _close(reciprocal_rank([*_filler(4), "g"], {"g"}, 5), 1 / 5)


def test_no_hit_ranking() -> None:
    ranking = ["a", "b", "c"]
    assert first_relevant_rank(ranking, {"g"}) is None
    assert hit_at_k(ranking, {"g"}, 100) == 0
    assert _close(reciprocal_rank(ranking, {"g"}, 100), 0.0)


def test_empty_ranking_is_a_miss() -> None:
    assert first_relevant_rank([], {"g"}) is None
    assert hit_at_k([], {"g"}, 1) == 0
    assert hit_at_k([], {"g"}, 100) == 0
    assert _close(reciprocal_rank([], {"g"}, 100), 0.0)


def test_group_with_several_relevant_products_uses_the_best_rank() -> None:
    relevant = {"g1", "g2", "g3"}
    ranking = ["a", "g2", "b", "g1", "g3"]
    assert first_relevant_rank(ranking, relevant) == 2
    assert hit_at_k(ranking, relevant, 1) == 0
    assert hit_at_k(ranking, relevant, 5) == 1
    assert _close(reciprocal_rank(ranking, relevant, 100), 0.5)


def test_several_relevant_products_do_not_add_up() -> None:
    ranking = ["g1", "g2", "g3"]
    assert _close(reciprocal_rank(ranking, {"g1", "g2", "g3"}, 100), 1.0)


def test_ranking_of_exactly_100_is_valid() -> None:
    assert first_relevant_rank([*_filler(99), "g"], {"g"}) == 100


def test_duplicate_in_ranking_raises() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        first_relevant_rank(["a", "g", "g"], {"g"})
    with pytest.raises(ValueError, match="duplicate"):
        metrics_row("A", "q1", ["a", "a"], {"g"})


def test_empty_relevant_set_raises() -> None:
    with pytest.raises(ValueError, match="relevant set is empty"):
        first_relevant_rank(["a", "b"], set())
    with pytest.raises(ValueError, match="relevant set is empty"):
        hit_at_k(["a", "b"], set(), 5)
    with pytest.raises(ValueError, match="relevant set is empty"):
        metrics_row("A", "q1", [], set())


def test_ranking_longer_than_100_raises() -> None:
    long_ranking = [*_filler(100), "g"]
    with pytest.raises(ValueError, match="at most 100"):
        first_relevant_rank(long_ranking, {"g"})
    with pytest.raises(ValueError, match="at most 100"):
        reciprocal_rank(long_ranking, {"g"}, 100)
    with pytest.raises(ValueError, match="at most 100"):
        metrics_row("A", "q1", long_ranking, {"g"})


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_raises(k: int) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        hit_at_k(["a"], {"a"}, k)
    with pytest.raises(ValueError, match="k must be positive"):
        reciprocal_rank(["a"], {"a"}, k)


def test_metrics_row_keys_match_header() -> None:
    row = metrics_row("A", "q1", ["a", "g"], {"g"})
    assert tuple(row) == METRICS_HEADER


def test_metrics_row_hit() -> None:
    row = metrics_row("A", "q1", ["a", "b", "g"], {"g", "h"})
    assert row["variant"] == "A"
    assert row["query_id"] == "q1"
    assert (row["hit@1"], row["hit@5"], row["hit@100"]) == (0, 1, 1)
    assert _close(row["mrr@100"], 1 / 3)
    assert row["first_relevant_rank"] == 3
    assert row["n_results"] == 3


@pytest.mark.parametrize(
    ("rank", "hit5", "hit10"),
    [(5, 1, 1), (6, 0, 1), (10, 0, 1), (11, 0, 0), (None, 0, 0)],
)
def test_hit_at_10_cut_off_is_inclusive_at_rank_10(rank: int | None, hit5: int, hit10: int) -> None:
    ranking = [f"x{i}" for i in range(1, 100)]
    relevant = {"g"}
    if rank is not None:
        ranking.insert(rank - 1, "g")
    row = metrics_row("A", "q1", ranking[:RANKING_DEPTH], relevant)
    assert (row["hit@5"], row["hit@10"]) == (hit5, hit10)
    assert row["first_relevant_rank"] == rank
    assert hit_at_k(ranking[:RANKING_DEPTH], relevant, 10) == hit10


def test_metrics_row_misses_have_hit_at_10_zero() -> None:
    assert metrics_row("A", "q1", [], {"g"})["hit@10"] == 0
    assert metrics_row("A", "q1", ["a", "b"], {"g"})["hit@10"] == 0


def test_metrics_row_no_hit_encodes_empty_rank() -> None:
    row = metrics_row("B", "q2", ["a", "b"], {"g"})
    assert (row["hit@1"], row["hit@5"], row["hit@100"]) == (0, 0, 0)
    assert _close(row["mrr@100"], 0.0)
    assert row["first_relevant_rank"] is None
    assert row["n_results"] == 2


def test_metrics_row_empty_ranking() -> None:
    row = metrics_row("C", "q3", [], {"g"})
    assert (row["hit@1"], row["hit@5"], row["hit@100"]) == (0, 0, 0)
    assert _close(row["mrr@100"], 0.0)
    assert row["first_relevant_rank"] is None
    assert row["n_results"] == 0


def test_ranking_given_as_a_string_raises_type_error() -> None:
    with pytest.raises(TypeError, match="not a string"):
        first_relevant_rank("abc", {"a"})
    with pytest.raises(TypeError, match=r"variant 'A', query 'q1'.*not a string"):
        metrics_row("A", "q1", "abc", {"a"})


def test_metrics_row_error_names_variant_and_query() -> None:
    with pytest.raises(ValueError, match=r"variant 'A\+R', query 'q9'.*relevant set is empty"):
        metrics_row("A+R", "q9", ["a"], set())
    with pytest.raises(ValueError, match=r"variant 'B', query 'q8'.*duplicate"):
        metrics_row("B", "q8", ["a", "a"], {"g"})


def test_ranking_depth_is_the_config_constant() -> None:
    assert RANKING_DEPTH == 100


def test_metrics_row_relevant_at_rank_50_pins_the_100_depth() -> None:
    row = metrics_row("A", "q1", [*_filler(49), "g", "h"], {"g"})
    assert (row["hit@1"], row["hit@5"], row["hit@100"]) == (0, 0, 1)
    assert _close(row["mrr@100"], 1 / 50)
    assert row["first_relevant_rank"] == 50
