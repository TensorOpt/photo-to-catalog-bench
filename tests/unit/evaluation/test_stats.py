"""Unit tests for the house ``Comparator`` and its five extensions (DESIGN.md §6, §9.4, §10.2).

Adapted from the house suite: seeded determinism, degenerate rows that never call scipy or the
RNG, the shared common subset, arbitrary contrasts, the sign-flip and Wilcoxon paths and the
estimand consistency of ``comparison_{ts}.csv``; plus the latency estimand, pinned Wilcoxon method,
Holm and the two pre-registered families.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import binomtest

from benchmark.config import StatsConfig, load_config
from benchmark.evaluation import stats as stats_mod
from benchmark.evaluation.stats import (
    Comparator,
    ComparisonResult,
    Contrast,
    DegenerateFamilyMemberError,
    LatencyComparisonResult,
    QuantileCI,
    _common_qids,
    _fdr_adjust,
    apply_holm_families,
    comparison_row,
    latency_comparison_row,
)
from benchmark.io_csv import COMPARISON_HEADER, LATENCY_COMPARISON_HEADER
from tests.fixture_files import FIXTURE_CONFIG

REPO_ROOT = Path(__file__).resolve().parents[3]
BASE_CFG: StatsConfig = load_config(FIXTURE_CONFIG).stats
FAMILIES = BASE_CFG.families

METRICS = ("hit@1", "hit@5", "mrr@100")
LATENCY_METRIC = "total_ms"
SEED = 1234
ALPHA = 0.05
PERM_B = 10_000
MCNEMAR_TOL = 0.015  # DESIGN.md §9.4
VALUE_ABS_TOL = 1e-9


def _bits(value: float | None) -> str:
    """Bit-exact identity of a float (hex form), without float equality."""
    assert value is not None
    return float(value).hex()


def _ci_bits(ci: QuantileCI) -> tuple[str, str, str]:
    return _bits(ci.estimate), _bits(ci.ci_lo), _bits(ci.ci_high)


def _cfg(**overrides: Any) -> StatsConfig:
    return replace(BASE_CFG, **overrides)


def _comparator(seed: int = SEED, **overrides: Any) -> Comparator:
    return Comparator(_cfg(**overrides), seed)


def _all_metrics(value: float) -> dict[str, float]:
    return {m: value for m in METRICS}


def _qmap(values: dict[str, float]) -> dict[str, dict[str, float]]:
    """query_id -> {metric: value}, the same value for every accuracy metric."""
    return {qid: _all_metrics(v) for qid, v in values.items()}


def _compare(
    cfg_overrides: dict[str, Any],
    base: dict[str, dict[str, float]],
    variants: dict[str, dict[str, dict[str, float]]],
    seed: int = SEED,
) -> list[ComparisonResult]:
    systems = {"A": base, **variants}
    contrasts = [Contrast(a=vid, b="A") for vid in variants]
    return _comparator(seed, **cfg_overrides).compare(systems, contrasts, METRICS)


def _row(rows: list[ComparisonResult], system_a: str, metric: str) -> ComparisonResult:
    (r,) = [x for x in rows if x.system_a == system_a and x.metric == metric]
    return r


def _latency_systems(
    ms_a: list[float], ms_b: list[float], metric: str = LATENCY_METRIC
) -> dict[str, dict[str, dict[str, float]]]:
    """Zero-padded query IDs, so the sorted common subset keeps the list order."""
    return {
        "A": {f"q{i:04d}": {metric: v} for i, v in enumerate(ms_a)},
        "B": {f"q{i:04d}": {metric: v} for i, v in enumerate(ms_b)},
    }


# --- seeded determinism, B honoured ----------------------------------------------------------


def test_seeded_ci_is_deterministic_across_repeated_compare() -> None:
    base = _qmap({f"q{i}": float(i % 3) for i in range(30)})
    var = _qmap({f"q{i}": float(i % 3) + 0.3 for i in range(30)})
    rows1 = _compare({"bootstrap_B": 2000}, base, {"B": var})
    rows2 = _compare({"bootstrap_B": 2000}, base, {"B": var})
    for m in METRICS:
        r1, r2 = _row(rows1, "B", m), _row(rows2, "B", m)
        assert _bits(r1.delta_ci_lo) == _bits(r2.delta_ci_lo)
        assert _bits(r1.delta_ci_high) == _bits(r2.delta_ci_high)
        assert _bits(r1.p_value) == _bits(r2.p_value)


def test_different_seed_generally_changes_ci() -> None:
    base = _qmap({f"q{i}": float(i % 4) for i in range(40)})
    var = _qmap({f"q{i}": float(i % 4) + (0.5 if i % 2 else -0.2) for i in range(40)})
    r_a = _row(_compare({"bootstrap_B": 2000}, base, {"B": var}, seed=1), "B", "mrr@100")
    r_b = _row(_compare({"bootstrap_B": 2000}, base, {"B": var}, seed=999), "B", "mrr@100")
    assert r_a.delta is not None and r_b.delta is not None
    assert math.isclose(r_a.delta, r_b.delta, abs_tol=VALUE_ABS_TOL)
    assert (_bits(r_a.delta_ci_lo), _bits(r_a.delta_ci_high)) != (
        _bits(r_b.delta_ci_lo),
        _bits(r_b.delta_ci_high),
    )


def test_bootstrap_B_is_honored(monkeypatch: pytest.MonkeyPatch) -> None:
    base = _qmap({f"q{i}": float(i % 3) for i in range(20)})
    var = _qmap({f"q{i}": float(i % 3) + 0.4 for i in range(20)})
    seen_sizes: list[tuple[int, ...]] = []
    real_default_rng = np.random.default_rng

    class _SpyRng:
        def __init__(self, inner: np.random.Generator) -> None:
            self._inner = inner

        def integers(self, low: int, high: int, size: tuple[int, ...]) -> np.ndarray:
            seen_sizes.append(size)
            return self._inner.integers(low, high, size=size)

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    monkeypatch.setattr(np.random, "default_rng", lambda seed: _SpyRng(real_default_rng(seed)))
    _compare({"bootstrap_B": 1234}, base, {"B": var}, seed=7)
    assert seen_sizes, "bootstrap RNG.integers was never called"
    assert all(size[0] == 1234 for size in seen_sizes)


def test_contrast_order_does_not_change_rows() -> None:
    """Fresh generator per (contrast, metric): iteration order never reaches a CI or p-value."""
    systems = {
        "A": _qmap({f"q{i:03d}": float(i % 3) for i in range(30)}),
        "B": _qmap({f"q{i:03d}": float(i % 3) + (0.4 if i % 2 else -0.1) for i in range(30)}),
        "C": _qmap({f"q{i:03d}": float((i * 7) % 4) for i in range(30)}),
    }
    comparator = _comparator(bootstrap_B=500)
    forward = comparator.compare(systems, [Contrast("B", "A"), Contrast("C", "A")], METRICS)
    backward = comparator.compare(systems, [Contrast("C", "A"), Contrast("B", "A")], METRICS)
    by_key = {(r.system_a, r.metric): r for r in backward}
    for r in forward:
        other = by_key[(r.system_a, r.metric)]
        assert _bits(r.delta_ci_lo) == _bits(other.delta_ci_lo)
        assert _bits(r.delta_ci_high) == _bits(other.delta_ci_high)
        assert _bits(r.p_value) == _bits(other.p_value)


def test_second_contrast_ci_comes_from_a_fresh_default_rng_seed() -> None:
    n, boot_b = 30, 500
    systems = {
        "A": _qmap({f"q{i:03d}": float(i % 3) for i in range(n)}),
        "B": _qmap({f"q{i:03d}": float(i % 3) + 0.2 for i in range(n)}),
        "C": _qmap({f"q{i:03d}": float((i * 7) % 4) for i in range(n)}),
    }
    rows = _comparator(SEED, bootstrap_B=boot_b).compare(
        systems, [Contrast("B", "A"), Contrast("C", "A")], ("mrr@100",)
    )
    second = rows[1]
    deltas = np.array([systems["C"][q]["mrr@100"] - systems["A"][q]["mrr@100"] for q in sorted(systems["A"])])
    idx = np.random.default_rng(SEED).integers(0, n, size=(boot_b, n))
    expected = np.percentile(deltas[idx].mean(axis=1), [2.5, 97.5])
    assert second.delta_ci_lo is not None and second.delta_ci_high is not None
    assert np.array_equal([second.delta_ci_lo, second.delta_ci_high], expected)


def test_monte_carlo_permutation_p_matches_direct_default_rng_draw() -> None:
    """Pins the house draw API: substituting ``derive_rng`` in the permutation path fails."""
    deltas = np.random.default_rng(4).normal(0.2, 1.0, size=40)
    p = _perm_p(deltas, SEED)
    signs = np.random.default_rng(SEED).choice(np.array([-1.0, 1.0]), size=(PERM_B, deltas.size))
    perm_stats = np.abs((signs * deltas).mean(axis=1))
    count = int(np.sum(perm_stats >= abs(float(np.mean(deltas)))))
    assert _bits(p) == _bits((1 + count) / (PERM_B + 1))


def test_constant_difference_has_zero_width_ci() -> None:
    base = _qmap({f"q{i}": float(i % 2) for i in range(25)})
    var = _qmap({f"q{i}": float(i % 2) + 0.25 for i in range(25)})
    r = _row(_compare({"bootstrap_B": 500}, base, {"B": var}), "B", "mrr@100")
    assert r.delta_ci_lo is not None and r.delta_ci_high is not None and r.delta is not None
    assert math.isclose(r.delta_ci_lo, r.delta_ci_high, abs_tol=1e-9)
    assert math.isclose(r.delta_ci_lo, 0.25, abs_tol=1e-9)


# --- degenerate rows -------------------------------------------------------------------------


def _forbid_scipy_and_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom_wilcoxon(*_a: object, **_k: object) -> object:
        raise AssertionError("scipy.stats.wilcoxon must NOT be called for degenerate rows")

    def _boom_rng(*_a: object, **_k: object) -> object:
        raise AssertionError("bootstrap RNG (default_rng) must NOT be called for degenerate rows")

    monkeypatch.setattr(stats_mod.scipy_stats, "wilcoxon", _boom_wilcoxon)
    monkeypatch.setattr(np.random, "default_rng", _boom_rng)


def test_empty_paired_set_row_and_no_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_scipy_and_rng(monkeypatch)
    nan_maps = {"q1": _all_metrics(math.nan), "q2": _all_metrics(math.nan)}
    rows = _compare({}, nan_maps, {"B": nan_maps})
    for m in METRICS:
        r = _row(rows, "B", m)
        assert r.value_a is None and r.value_b is None and r.delta is None
        assert r.delta_ci_lo is None and r.delta_ci_high is None
        assert math.isclose(r.p_value, 1.0, abs_tol=VALUE_ABS_TOL)
        assert r.significant_raw is False
        assert r.in_family is False
        assert r.p_value_adjusted is None and r.significant is None
        assert r.n_common == 0
        assert r.note == "empty_paired_set"


def test_all_zero_delta_row_and_no_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_scipy_and_rng(monkeypatch)
    base = _qmap({f"q{i}": float(i % 2) for i in range(10)})
    var = _qmap({f"q{i}": float(i % 2) for i in range(10)})
    rows = _compare({}, base, {"B": var})
    for m in METRICS:
        r = _row(rows, "B", m)
        assert r.value_a is not None and r.value_b is not None and r.delta is not None
        assert math.isclose(r.value_a, 0.5, abs_tol=1e-6)
        assert math.isclose(r.value_b, 0.5, abs_tol=1e-6)
        assert math.isclose(r.delta, 0.0, abs_tol=1e-6)
        assert r.delta_ci_lo is not None and r.delta_ci_high is not None
        assert math.isclose(r.delta_ci_lo, 0.0, abs_tol=1e-6)
        assert math.isclose(r.delta_ci_high, 0.0, abs_tol=1e-6)
        assert math.isclose(r.p_value, 1.0, abs_tol=VALUE_ABS_TOL)
        assert r.significant_raw is False
        assert r.in_family is False
        assert r.p_value_adjusted is None and r.significant is None
        assert r.n_common == 10
        assert r.note == "all_zero_delta"


# --- common subset ---------------------------------------------------------------------------


def test_per_metric_nan_exclusion_uses_shared_common_subset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _qmap({f"q{i}": 0.1 for i in range(6)})
    var = {f"q{i}": _all_metrics(0.5) for i in range(6)}
    var["q5"]["mrr@100"] = math.nan
    var["q3"]["hit@5"] = math.nan
    sizes: dict[str, int] = {}
    orig = stats_mod._paired_values

    def _spy(
        map_a: Any, map_b: Any, metric: str, common_qids: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        a_arr, b_arr = orig(map_a, map_b, metric, common_qids)
        assert a_arr.size == b_arr.size
        sizes[metric] = a_arr.size
        return a_arr, b_arr

    monkeypatch.setattr(stats_mod, "_paired_values", _spy)
    _compare({"bootstrap_B": 200}, base, {"B": var}, seed=3)
    assert sizes == {"hit@1": 6, "hit@5": 5, "mrr@100": 5}


def test_common_subset_gives_baseline_one_value_across_contrasts() -> None:
    base = _qmap({"q0": 0.1, "q1": 0.2, "q2": 0.3, "q3": 0.4, "q4": 0.5})
    v1 = _qmap({"q0": 0.6, "q1": 0.7, "q2": 0.8, "q3": 0.9, "q4": 1.0})
    v2 = _qmap({"q0": 0.2, "q1": 0.3, "q2": 0.4, "q3": 0.5, "q4": 0.6})
    v1["q2"]["mrr@100"] = math.nan
    v2["q3"]["mrr@100"] = math.nan
    systems = {"A": base, "B": v1, "C": v2}
    contrasts = [Contrast("B", "A"), Contrast("C", "A")]
    rows = _comparator(bootstrap_B=100).compare(systems, contrasts, METRICS)
    r1, r2 = _row(rows, "B", "mrr@100"), _row(rows, "C", "mrr@100")
    assert r1.n_common == 3 and r2.n_common == 3
    assert r1.value_b is not None
    assert math.isclose(r1.value_b, (0.1 + 0.2 + 0.5) / 3, abs_tol=VALUE_ABS_TOL)
    assert r1.value_b is not None and r2.value_b is not None
    assert math.isclose(r1.value_b, r2.value_b, abs_tol=VALUE_ABS_TOL)


def test_common_qids_scoped_to_referenced_systems() -> None:
    base = _qmap({"q0": 0.1, "q1": 0.2})
    var = _qmap({"q0": 0.5, "q1": 0.6})
    spoiler = {"q0": _all_metrics(math.nan), "q1": _all_metrics(math.nan)}
    systems = {"A": base, "B": var, "spoiler": spoiler}
    contrasts = [Contrast("B", "A")]
    assert _common_qids(systems, contrasts, "hit@1") == ["q0", "q1"]
    rows = _comparator(bootstrap_B=50).compare(systems, contrasts, METRICS)
    assert _row(rows, "B", "hit@1").n_common == 2


def test_empty_common_subset_is_empty_paired_set() -> None:
    base = {"q0": {**_all_metrics(0.4), "hit@5": math.nan}}
    var = {"q0": {**_all_metrics(0.6), "hit@5": 0.6}}
    rows = _compare({"bootstrap_B": 100}, base, {"B": var})
    empty = _row(rows, "B", "hit@5")
    assert empty.note == "empty_paired_set"
    assert empty.n_common == 0
    assert empty.in_family is False and empty.p_value_adjusted is None and empty.significant is None
    assert _row(rows, "B", "hit@1").note is None


# --- contrasts, order, direction ---------------------------------------------------------------


def test_variant_vs_variant_contrast() -> None:
    systems = {
        "A": _qmap({f"q{i}": 0.0 for i in range(10)}),
        "A+R": _qmap({f"q{i}": 0.7 for i in range(10)}),
        "C": _qmap({f"q{i}": 0.2 for i in range(10)}),
    }
    rows = _comparator(bootstrap_B=100).compare(systems, [Contrast("A+R", "C")], METRICS)
    r = _row(rows, "A+R", "hit@1")
    assert (r.system_a, r.system_b) == ("A+R", "C")
    assert r.value_a is not None and r.value_b is not None and r.delta is not None
    assert math.isclose(r.value_a, 0.7, abs_tol=VALUE_ABS_TOL)
    assert math.isclose(r.value_b, 0.2, abs_tol=VALUE_ABS_TOL)
    assert math.isclose(r.delta, 0.5, abs_tol=VALUE_ABS_TOL)


def test_rows_ordered_by_contrast_then_given_metric_order() -> None:
    systems = {
        "A": _qmap({f"q{i}": 0.0 for i in range(5)}),
        "B": _qmap({f"q{i}": 0.2 for i in range(5)}),
        "C": _qmap({f"q{i}": 0.4 for i in range(5)}),
    }
    contrasts = [Contrast("C", "A"), Contrast("B", "A")]
    metrics = ("mrr@100", "hit@1")
    rows = _comparator(bootstrap_B=50).compare(systems, contrasts, metrics)
    assert [(r.system_a, r.metric) for r in rows] == [
        ("C", "mrr@100"),
        ("C", "hit@1"),
        ("B", "mrr@100"),
        ("B", "hit@1"),
    ]


def test_positive_delta_means_the_alternative_beats_a() -> None:
    """Contrasts are (alternative, A): the pre-registered pairs of the config give delta > 0."""
    base = _qmap({f"q{i}": 0.0 for i in range(10)})
    alt = _qmap({f"q{i}": 1.0 for i in range(10)})
    contrast = Contrast(*FAMILIES.primary.contrasts[0])
    assert contrast.b == "A"
    rows = _comparator(bootstrap_B=50).compare({"A": base, contrast.a: alt}, [contrast], METRICS)
    delta = _row(rows, contrast.a, "hit@1").delta
    assert delta is not None and delta > 0.0


def test_comparator_rows_are_never_in_a_family() -> None:
    base = _qmap({f"q{i}": 0.0 for i in range(20)})
    var = _qmap({f"q{i}": 0.4 for i in range(20)})
    for r in _compare({"bootstrap_B": 100}, base, {"B": var}):
        assert r.in_family is False
        assert r.p_value_adjusted is None and r.significant is None
        assert r.significant_raw is True  # raw per-test decision is still populated


# --- point estimate, row shape ---------------------------------------------------------------


def test_delta_and_values_are_paired_means() -> None:
    base = _qmap({"q0": 0.1, "q1": 0.2, "q2": 0.3})
    var = _qmap({"q0": 0.4, "q1": 0.5, "q2": 0.6})
    r = _row(_compare({"bootstrap_B": 100}, base, {"B": var}), "B", "mrr@100")
    assert r.value_a is not None and r.value_b is not None and r.delta is not None
    assert math.isclose(r.value_b, 0.2, abs_tol=1e-6)
    assert math.isclose(r.value_a, 0.5, abs_tol=1e-6)
    assert math.isclose(r.delta, r.value_a - r.value_b, abs_tol=1e-6)


def test_value_a_and_value_b_use_the_same_nan_mask() -> None:
    base = _qmap({"q0": 0.2, "q1": 0.4, "q2": 1.0})
    var = _qmap({"q0": 0.5, "q1": 0.7, "q2": 0.9})
    var["q2"]["mrr@100"] = math.nan
    r = _row(_compare({"bootstrap_B": 100}, base, {"B": var}), "B", "mrr@100")
    assert r.value_a is not None and r.value_b is not None
    assert math.isclose(r.value_b, 0.3, abs_tol=1e-6)
    assert math.isclose(r.value_a, 0.6, abs_tol=1e-6)
    assert r.n_common == 2


def test_estimand_consistency() -> None:
    """Per row, the bootstrap CI brackets 0 iff the raw p >= alpha (away from the boundary)."""
    rng = np.random.default_rng(0)
    n, boot_b = 80, 2000
    systems: dict[str, dict[str, dict[str, float]]] = {"A": _qmap({f"q{i}": 0.0 for i in range(n)})}
    contrasts = []
    for name, shift in [("B", 0.6), ("C", 0.0)]:
        draws = rng.normal(shift, 1.0, size=n)
        systems[name] = _qmap({f"q{i}": float(draws[i]) for i in range(n)})
        contrasts.append(Contrast(name, "A"))
    rows = _comparator(7, bootstrap_B=boot_b, alpha=ALPHA).compare(systems, contrasts, METRICS)
    eps = 2.0 / (boot_b + 1)
    checked = 0
    for r in rows:
        if r.note is not None or abs(r.p_value - ALPHA) < eps:
            continue
        assert r.delta_ci_lo is not None and r.delta_ci_high is not None
        assert (r.delta_ci_lo <= 0.0 <= r.delta_ci_high) == (r.p_value >= ALPHA)
        checked += 1
    assert checked


# --- sign-flip permutation test --------------------------------------------------------------


def _perm_p(deltas: np.ndarray, seed: int = SEED) -> float:
    return _comparator(seed, bootstrap_B=PERM_B)._permutation_p_value(deltas)


def test_sign_flip_symmetric_example_p_is_about_one() -> None:
    deltas = np.array([1.0, -1.0] * 20)
    assert _perm_p(deltas) > 0.95


def test_sign_flip_shifted_example_is_significant() -> None:
    deltas = np.random.default_rng(3).normal(1.0, 0.5, size=40)
    assert _perm_p(deltas) < 0.01


def test_sign_flip_same_seed_identical_and_other_seed_may_differ() -> None:
    deltas = np.random.default_rng(11).normal(0.1, 0.5, size=40)
    first, second = _perm_p(deltas, 42), _perm_p(deltas, 42)
    assert _bits(first) == _bits(second)
    assert 0.0 < first <= 1.0


def test_sign_flip_exact_enumeration_for_small_n() -> None:
    # n = 3: 2**3 = 8 <= B -> exact; only all-plus and all-minus reach |mean| = 1: p = 3 / 9.
    base = {f"q{i}": _all_metrics(0.0) for i in range(3)}
    var = {f"q{i}": _all_metrics(1.0) for i in range(3)}
    p = _row(_compare({"bootstrap_B": 1000}, base, {"B": var}), "B", "hit@1").p_value
    assert math.isclose(p, 3.0 / 9.0, abs_tol=VALUE_ABS_TOL)


def _zero_one_deltas(n: int, n_10: int, n_01: int) -> np.ndarray:
    """Per-query 0/1 differences: ``n_10`` alternative-only hits, ``n_01`` A-only hits."""
    return np.concatenate([np.ones(n_10), -np.ones(n_01), np.zeros(n - n_10 - n_01)])


@pytest.mark.parametrize(
    ("n", "n_10", "n_01"),
    [
        (300, 30, 10),
        (300, 20, 18),
        (300, 12, 3),
        (1000, 60, 40),
        (1000, 45, 50),
        (1000, 25, 5),
    ],
)
def test_permutation_matches_exact_mcnemar(n: int, n_10: int, n_01: int) -> None:
    exact = float(binomtest(n_10, n_10 + n_01, 0.5).pvalue)
    permutation = _perm_p(_zero_one_deltas(n, n_10, n_01))
    assert abs(permutation - exact) <= MCNEMAR_TOL


def test_compare_hit_at_1_matches_exact_mcnemar_end_to_end() -> None:
    n, n_10, n_01 = 300, 30, 10
    deltas = _zero_one_deltas(n, n_10, n_01)
    base_hits = (deltas < 0).astype(float)
    alt_hits = (deltas > 0).astype(float)
    base = _qmap({f"q{i:04d}": float(base_hits[i]) for i in range(n)})
    var = _qmap({f"q{i:04d}": float(alt_hits[i]) for i in range(n)})
    r = _row(_compare({"bootstrap_B": PERM_B}, base, {"B": var}), "B", "hit@1")
    exact = float(binomtest(n_10, n_10 + n_01, 0.5).pvalue)
    assert abs(r.p_value - exact) <= MCNEMAR_TOL
    assert r.delta is not None and math.isclose(r.delta, (n_10 - n_01) / n, abs_tol=1e-9)


# --- Wilcoxon, latency -----------------------------------------------------------------------


def _spy_wilcoxon(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    real = stats_mod.scipy_stats.wilcoxon

    def _spy(deltas: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return real(deltas, **kwargs)

    monkeypatch.setattr(stats_mod.scipy_stats, "wilcoxon", _spy)
    return calls


@pytest.mark.parametrize("n", [30, 400])
def test_wilcoxon_uses_pinned_asymptotic_method(n: int, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _spy_wilcoxon(monkeypatch)
    rng = np.random.default_rng(5)
    ms_b = rng.gamma(4.0, 100.0, size=n)
    ms_a = ms_b + rng.normal(20.0, 40.0, size=n)
    rows = _comparator(bootstrap_B=100).compare_latency(
        _latency_systems(list(ms_a), list(ms_b)), [Contrast("A", "B")], LATENCY_METRIC
    )
    assert len(calls) == 1
    assert calls[0]["method"] == "asymptotic"
    assert calls[0]["zero_method"] == BASE_CFG.wilcoxon_zero_method
    assert calls[0]["correction"] is BASE_CFG.wilcoxon_correction
    assert calls[0]["alternative"] == "two-sided"
    assert 0.0 < rows[0].p_value <= 1.0


def test_wilcoxon_parameters_come_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _spy_wilcoxon(monkeypatch)
    rng = np.random.default_rng(6)
    ms_b = rng.gamma(4.0, 100.0, size=30)
    ms_a = ms_b + rng.normal(20.0, 40.0, size=30)
    _comparator(
        bootstrap_B=50, wilcoxon_zero_method="pratt", wilcoxon_correction=False
    ).compare_latency(
        _latency_systems(list(ms_a), list(ms_b)), [Contrast("A", "B")], LATENCY_METRIC
    )
    assert calls[0]["zero_method"] == "pratt"
    assert calls[0]["correction"] is False


def test_unpinned_wilcoxon_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="wilcoxon_method"):
        _comparator(wilcoxon_method="auto")


def test_latency_all_zero_deltas_give_p_one_without_scipy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_scipy_and_rng(monkeypatch)
    ms = [100.0, 250.0, 80.0, 400.0]
    (r,) = _comparator().compare_latency(
        _latency_systems(ms, ms), [Contrast("A", "B")], LATENCY_METRIC
    )
    assert math.isclose(r.p_value, 1.0, abs_tol=VALUE_ABS_TOL)
    assert r.note == "all_zero_delta"
    assert r.delta is not None and math.isclose(r.delta, 0.0, abs_tol=1e-6)
    assert r.delta_ci_lo is not None and math.isclose(r.delta_ci_lo, 0.0, abs_tol=1e-6)
    assert r.delta_ci_high is not None and math.isclose(r.delta_ci_high, 0.0, abs_tol=1e-6)
    assert r.share_first_faster is not None
    assert math.isclose(r.share_first_faster, 0.0, abs_tol=1e-6)
    assert r.median_a is not None and math.isclose(r.median_a, 175.0, abs_tol=1e-6)
    assert r.in_family is False and r.p_value_adjusted is None and r.significant is None


def test_latency_empty_paired_set() -> None:
    systems = {"A": {}, "B": {}}
    (r,) = _comparator().compare_latency(systems, [Contrast("A", "B")], LATENCY_METRIC)
    assert r.note == "empty_paired_set"
    assert r.n_common == 0
    assert r.median_a is None and r.median_b is None and r.delta is None
    assert r.share_first_faster is None
    assert math.isclose(r.p_value, 1.0, abs_tol=VALUE_ABS_TOL)


def test_latency_delta_is_median_of_differences_not_difference_of_medians() -> None:
    ms_a = [1.0, 5.0, 9.0]
    ms_b = [2.0, 3.0, 100.0]
    diffs = np.array(ms_a) - np.array(ms_b)
    assert not math.isclose(
        float(np.median(ms_a) - np.median(ms_b)), float(np.median(diffs)), abs_tol=1e-6
    )
    (r,) = _comparator(bootstrap_B=200).compare_latency(
        _latency_systems(ms_a, ms_b), [Contrast("A", "B")], LATENCY_METRIC
    )
    assert r.delta is not None
    assert math.isclose(r.delta, float(np.median(diffs)), abs_tol=1e-9)
    assert not math.isclose(r.delta, float(np.median(ms_a) - np.median(ms_b)), abs_tol=1e-6)
    assert r.median_a is not None and math.isclose(r.median_a, 5.0, abs_tol=1e-9)
    assert r.median_b is not None and math.isclose(r.median_b, 3.0, abs_tol=1e-9)


def test_latency_ci_comes_from_median_of_resampled_differences() -> None:
    rng = np.random.default_rng(21)
    ms_a = list(rng.gamma(3.0, 200.0, size=25))
    ms_b = list(rng.gamma(3.0, 150.0, size=25))
    boot_b = 400
    (r,) = _comparator(SEED, bootstrap_B=boot_b).compare_latency(
        _latency_systems(ms_a, ms_b), [Contrast("A", "B")], LATENCY_METRIC
    )
    deltas = np.array(ms_a) - np.array(ms_b)
    idx = np.random.default_rng(SEED).integers(0, deltas.size, size=(boot_b, deltas.size))
    expected = np.percentile(np.median(deltas[idx], axis=1), [2.5, 97.5])
    assert r.delta_ci_lo is not None and r.delta_ci_high is not None
    assert math.isclose(r.delta_ci_lo, float(expected[0]), abs_tol=1e-9)
    assert math.isclose(r.delta_ci_high, float(expected[1]), abs_tol=1e-9)
    wrong = np.percentile(  # difference of per-system medians: the estimand that must not be used
        np.median(np.array(ms_a)[idx], axis=1) - np.median(np.array(ms_b)[idx], axis=1),
        [2.5, 97.5],
    )
    assert not math.isclose(r.delta_ci_lo, float(wrong[0]), abs_tol=1e-6)


def test_latency_share_first_faster_is_share_a_below_b() -> None:
    ms_a = [10.0, 20.0, 30.0, 40.0]
    ms_b = [20.0, 10.0, 60.0, 40.0]  # a < b on 2 of 4 queries; one tie does not count
    (r,) = _comparator(bootstrap_B=100).compare_latency(
        _latency_systems(ms_a, ms_b), [Contrast("A", "B")], LATENCY_METRIC
    )
    assert r.share_first_faster is not None
    assert math.isclose(r.share_first_faster, 0.5, abs_tol=1e-9)


def test_latency_negative_delta_means_faster_and_row_carries_metric() -> None:
    ms_b = [200.0 + 10.0 * i for i in range(30)]
    ms_a = [v - 50.0 - (i % 5) for i, v in enumerate(ms_b)]
    (r,) = _comparator(bootstrap_B=100).compare_latency(
        _latency_systems(ms_a, ms_b, "search_ms"), [Contrast("A", "B")], "search_ms"
    )
    assert r.metric == "search_ms"
    assert r.delta is not None and r.delta < 0.0


def test_latency_nan_excluded_from_common_subset() -> None:
    systems = _latency_systems([1.0, 2.0, math.nan, 4.0], [2.0, 3.0, 4.0, 6.0])
    (r,) = _comparator(bootstrap_B=100).compare_latency(
        systems, [Contrast("A", "B")], LATENCY_METRIC
    )
    assert r.n_common == 3


# --- quantile bootstrap helper ---------------------------------------------------------------


def test_quantile_ci_p95_estimate_and_determinism() -> None:
    values = list(np.random.default_rng(8).gamma(2.0, 300.0, size=200))
    comparator = _comparator(bootstrap_B=500)
    first, second = comparator.quantile_ci(values, 0.95), comparator.quantile_ci(values, 0.95)
    assert _ci_bits(first) == _ci_bits(second)
    assert math.isclose(first.estimate, float(np.quantile(values, 0.95)), abs_tol=1e-9)
    assert first.ci_lo <= first.estimate <= first.ci_high


def test_quantile_ci_median_matches_np_median_and_constant_has_zero_width() -> None:
    comparator = _comparator(bootstrap_B=300)
    values = [5.0, 1.0, 9.0, 3.0, 7.0]
    assert math.isclose(comparator.quantile_ci(values, 0.5).estimate, 5.0, abs_tol=1e-9)
    constant = comparator.quantile_ci([42.0] * 20, 0.95)
    assert math.isclose(constant.ci_lo, constant.ci_high, abs_tol=1e-9)
    assert math.isclose(constant.ci_lo, 42.0, abs_tol=1e-9)


def test_quantile_ci_rejects_empty_input_and_bad_quantile() -> None:
    comparator = _comparator(bootstrap_B=50)
    with pytest.raises(ValueError, match="empty"):
        comparator.quantile_ci([], 0.5)
    with pytest.raises(ValueError, match="quantile"):
        comparator.quantile_ci([1.0, 2.0], 1.5)


def test_mean_ci_matches_direct_default_rng_computation() -> None:
    values = list(np.random.default_rng(9).uniform(0.0, 1.0, size=50))
    boot_b = 500
    ci = _comparator(SEED, bootstrap_B=boot_b).mean_ci(values)
    array = np.array(values)
    idx = np.random.default_rng(SEED).integers(0, array.size, size=(boot_b, array.size))
    expected = np.percentile(array[idx].mean(axis=1), [2.5, 97.5])
    assert math.isclose(ci.estimate, float(array.mean()), abs_tol=VALUE_ABS_TOL)
    # tail = (1 - 0.95) / 2 * 100 is not exactly 2.5, so compare to a tolerance, not bits
    assert np.allclose([ci.ci_lo, ci.ci_high], expected, rtol=0.0, atol=VALUE_ABS_TOL)


def test_mean_ci_is_deterministic_and_constant_input_has_zero_width() -> None:
    comparator = _comparator(bootstrap_B=300)
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    assert _ci_bits(comparator.mean_ci(values)) == _ci_bits(comparator.mean_ci(values))
    constant = comparator.mean_ci([1.0] * 12)
    assert math.isclose(constant.ci_lo, constant.ci_high, abs_tol=VALUE_ABS_TOL)
    assert math.isclose(constant.estimate, 1.0, abs_tol=VALUE_ABS_TOL)


def test_mean_ci_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        _comparator(bootstrap_B=50).mean_ci([])


# --- adjustment methods ----------------------------------------------------------------------


def _bh_reject_set(ps: list[float], alpha: float) -> set[int]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    k_star = 0
    for rank in range(1, m + 1):
        if ps[order[rank - 1]] <= (rank / m) * alpha:
            k_star = rank
    return {order[r - 1] for r in range(1, k_star + 1)}


def test_bh_step_up_rejection_set_and_qvalues() -> None:
    ps = [0.02, 0.7, 0.001, 0.04, 0.008]
    q = _fdr_adjust(ps, "bh")
    assert _bh_reject_set(ps, ALPHA) == {0, 2, 3, 4}
    assert {i for i, qi in enumerate(q) if qi <= ALPHA} == {0, 2, 3, 4}


def test_bh_qvalues_match_hand_computed() -> None:
    ps = [0.001, 0.008, 0.02, 0.04, 0.7, 0.5]
    assert _fdr_adjust(ps, "bh") == pytest.approx([0.006, 0.024, 0.04, 0.06, 0.7, 0.6])


def test_by_is_more_conservative_than_bh() -> None:
    ps = [0.001, 0.008, 0.02, 0.04, 0.7, 0.5]
    bh_q, by_q = _fdr_adjust(ps, "bh"), _fdr_adjust(ps, "by")
    bh_reject = {i for i, q in enumerate(bh_q) if q <= ALPHA}
    by_reject = {i for i, q in enumerate(by_q) if q <= ALPHA}
    assert by_reject < bh_reject


def test_holm_matches_hand_computed_primary_family() -> None:
    # m = 2, sorted p: 0.01 -> 2 * 0.01 = 0.02; 0.03 -> max(0.02, 1 * 0.03) = 0.03.
    assert _fdr_adjust([0.03, 0.01], "holm") == pytest.approx([0.03, 0.02])


def test_holm_matches_hand_computed_secondary_family() -> None:
    # m = 6; sorted p: .001 .008 .02 .03 .04 .5 -> x6 x5 x4 x3 x2 x1 = .006 .04 .08 .09 .08 .5,
    # the running maximum makes the fifth .09; input order is restored.
    ps = [0.001, 0.04, 0.02, 0.5, 0.008, 0.03]
    expected = [0.006, 0.09, 0.08, 0.5, 0.04, 0.09]
    assert _fdr_adjust(ps, "holm") == pytest.approx(expected)


def test_holm_caps_at_one_and_handles_ties_and_empty() -> None:
    assert _fdr_adjust([0.6, 0.9], "holm") == pytest.approx([1.0, 1.0])
    assert _fdr_adjust([0.02, 0.02], "holm") == pytest.approx([0.04, 0.04])
    assert _fdr_adjust([], "holm") == []


def test_unknown_adjustment_method_raises() -> None:
    with pytest.raises(ValueError, match="adjustment"):
        _fdr_adjust([0.01], "bonferroni")


# --- two families ----------------------------------------------------------------------------


def _acc(a: str, metric: str, p: float, n_common: int = 100, note: str | None = None) -> Any:
    return ComparisonResult(
        system_a=a,
        system_b="A",
        metric=metric,
        value_a=None if n_common == 0 else 0.5,
        value_b=None if n_common == 0 else 0.4,
        delta=None if n_common == 0 else 0.1,
        delta_ci_lo=None if n_common == 0 else 0.0,
        delta_ci_high=None if n_common == 0 else 0.2,
        p_value=p,
        significant_raw=p <= ALPHA,
        in_family=False,
        p_value_adjusted=None,
        significant=None,
        n_common=n_common,
        note=note,
    )


def _lat(a: str, p: float, metric: str = "total_ms", n_common: int = 100) -> Any:
    return LatencyComparisonResult(
        system_a=a,
        system_b="A",
        metric=metric,
        median_a=None if n_common == 0 else 900.0,
        median_b=None if n_common == 0 else 1000.0,
        delta=None if n_common == 0 else -100.0,
        delta_ci_lo=None if n_common == 0 else -150.0,
        delta_ci_high=None if n_common == 0 else -50.0,
        share_first_faster=None if n_common == 0 else 0.7,
        p_value=p,
        significant_raw=p <= ALPHA,
        in_family=False,
        p_value_adjusted=None,
        significant=None,
        n_common=n_common,
        note=None if n_common else "empty_paired_set",
    )


def _family_rows(
    primary: tuple[float, float],
    secondary: dict[tuple[str, str], float],
) -> tuple[list[ComparisonResult], list[LatencyComparisonResult]]:
    accuracy = [
        _acc("B", "hit@1", primary[0]),
        _acc("C", "hit@1", primary[1]),
        _acc("B", "hit@5", secondary[("B", "hit@5")]),
        _acc("C", "hit@5", secondary[("C", "hit@5")]),
        _acc("B", "mrr@100", secondary[("B", "mrr@100")]),
        _acc("C", "mrr@100", secondary[("C", "mrr@100")]),
        _acc("A+R", "hit@1", 0.0001),  # exploratory: never in a family
    ]
    latency = [
        _lat("B", secondary[("B", "total_ms")]),
        _lat("C", secondary[("C", "total_ms")]),
        _lat("B", 0.0001, metric="total_ms_incl_retries"),
        _lat("C", 0.0001, metric="search_ms"),
    ]
    return accuracy, latency


SECONDARY_P = {
    ("B", "hit@5"): 0.001,
    ("C", "hit@5"): 0.04,
    ("B", "mrr@100"): 0.02,
    ("C", "mrr@100"): 0.5,
    ("B", "total_ms"): 0.008,
    ("C", "total_ms"): 0.03,
}


def test_both_families_match_hand_computed_holm() -> None:
    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    result = apply_holm_families(accuracy, latency, FAMILIES, ALPHA, allow_degenerate=False)
    assert result.families["primary"].m == 2
    assert result.families["secondary"].m == 6
    adjusted = {
        (r.system_a, r.metric): r.p_value_adjusted for r in [*result.accuracy, *result.latency]
    }
    assert adjusted[("B", "hit@1")] == pytest.approx(0.02)
    assert adjusted[("C", "hit@1")] == pytest.approx(0.03)
    assert adjusted[("B", "hit@5")] == pytest.approx(0.006)
    assert adjusted[("C", "hit@5")] == pytest.approx(0.09)
    assert adjusted[("B", "mrr@100")] == pytest.approx(0.08)
    assert adjusted[("C", "mrr@100")] == pytest.approx(0.5)
    assert adjusted[("B", "total_ms")] == pytest.approx(0.04)
    assert adjusted[("C", "total_ms")] == pytest.approx(0.09)
    significant = {
        (r.system_a, r.metric): r.significant for r in [*result.accuracy, *result.latency]
    }
    assert significant[("B", "hit@1")] is True and significant[("C", "hit@1")] is True
    assert significant[("B", "hit@5")] is True and significant[("B", "total_ms")] is True
    assert significant[("C", "hit@5")] is False and significant[("C", "mrr@100")] is False


def test_family_records_list_members_with_adjusted_values() -> None:
    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    result = apply_holm_families(accuracy, latency, FAMILIES, ALPHA, allow_degenerate=False)
    primary = result.families["primary"]
    assert [(r.system_a, r.system_b, r.metric) for r in primary.rows] == [
        ("B", "A", "hit@1"),
        ("C", "A", "hit@1"),
    ]
    assert primary.rows[0].p_value_adjusted == pytest.approx(0.02)
    assert len(result.families["secondary"].rows) == 6


def test_rows_outside_a_family_stay_exploratory() -> None:
    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    result = apply_holm_families(accuracy, latency, FAMILIES, ALPHA, allow_degenerate=False)
    outside = [
        r
        for r in [*result.accuracy, *result.latency]
        if (r.system_a, r.metric)
        in {("A+R", "hit@1"), ("B", "total_ms_incl_retries"), ("C", "search_ms")}
    ]
    assert len(outside) == 3
    for r in outside:
        assert r.in_family is False
        assert r.p_value_adjusted is None and r.significant is None
    members = [r for r in [*result.accuracy, *result.latency] if r.in_family]
    assert len(members) == 8
    assert all(r.p_value_adjusted is not None and r.significant is not None for r in members)


def test_apply_families_keeps_row_order_and_does_not_mutate_inputs() -> None:
    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    before = [r.in_family for r in accuracy]
    result = apply_holm_families(accuracy, latency, FAMILIES, ALPHA, allow_degenerate=False)
    assert [r.in_family for r in accuracy] == before
    assert [(r.system_a, r.metric) for r in result.accuracy] == [
        (r.system_a, r.metric) for r in accuracy
    ]
    assert [(r.system_a, r.metric) for r in result.latency] == [
        (r.system_a, r.metric) for r in latency
    ]


def test_primary_member_without_pairs_fails_without_allow_degenerate() -> None:
    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    accuracy[1] = _acc("C", "hit@1", 1.0, n_common=0, note="empty_paired_set")
    with pytest.raises(DegenerateFamilyMemberError, match=r"hit@1.*C.*A|C.*A.*hit@1"):
        apply_holm_families(accuracy, latency, FAMILIES, ALPHA, allow_degenerate=False)


def test_secondary_latency_member_without_pairs_fails_too() -> None:
    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    latency[0] = _lat("B", 1.0, n_common=0)
    with pytest.raises(DegenerateFamilyMemberError, match="total_ms"):
        apply_holm_families(accuracy, latency, FAMILIES, ALPHA, allow_degenerate=False)


def test_allow_degenerate_gives_p_one_and_keeps_m() -> None:
    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    accuracy[1] = _acc("C", "hit@1", 1.0, n_common=0, note="empty_paired_set")
    result = apply_holm_families(accuracy, latency, FAMILIES, ALPHA, allow_degenerate=True)
    primary = result.families["primary"]
    assert primary.m == 2
    member = primary.rows[1]
    assert math.isclose(member.p_value, 1.0, abs_tol=VALUE_ABS_TOL)
    # m = 2 stays: p = (0.01, 1.0) -> adjusted (0.02, 1.0).
    assert primary.rows[0].p_value_adjusted == pytest.approx(0.02)
    assert math.isclose(member.p_value_adjusted, 1.0, abs_tol=VALUE_ABS_TOL)
    assert member.significant is False
    row = next(r for r in result.accuracy if (r.system_a, r.metric) == ("C", "hit@1"))
    assert row.in_family is True and row.n_common == 0


def test_all_zero_delta_member_keeps_m_and_needs_no_flag() -> None:
    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    accuracy[1] = _acc("C", "hit@1", 1.0, note="all_zero_delta")
    result = apply_holm_families(accuracy, latency, FAMILIES, ALPHA, allow_degenerate=False)
    assert result.families["primary"].m == 2
    assert result.families["primary"].rows[1].significant is False


def test_nan_p_value_never_reaches_holm() -> None:
    accuracy, latency = _family_rows((math.nan, 0.03), SECONDARY_P)
    with pytest.raises(ValueError, match="NaN"):
        apply_holm_families(accuracy, latency, FAMILIES, ALPHA, allow_degenerate=True)


def test_missing_or_duplicate_member_row_is_an_error() -> None:
    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    with pytest.raises(ValueError, match="no row"):
        apply_holm_families(accuracy[1:], latency, FAMILIES, ALPHA, allow_degenerate=False)
    with pytest.raises(ValueError, match="more than one"):
        apply_holm_families(
            [*accuracy, accuracy[0]], latency, FAMILIES, ALPHA, allow_degenerate=False
        )


def test_unknown_family_correction_raises() -> None:
    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    bad = replace(FAMILIES, primary=replace(FAMILIES.primary, correction="bonferroni"))
    with pytest.raises(ValueError, match="adjustment"):
        apply_holm_families(accuracy, latency, bad, ALPHA, allow_degenerate=False)


def test_empty_paired_set_from_comparator_end_to_end() -> None:
    """A real empty row from the Comparator fails, and passes with the flag (m stays 2)."""
    nan_maps = {"q1": _all_metrics(math.nan)}
    full = {f"q{i}": _all_metrics(float(i % 2)) for i in range(20)}
    comparator = _comparator(bootstrap_B=100)
    ok = comparator.compare({"A": full, "B": _qmap({f"q{i}": 1.0 for i in range(20)})},
                            [Contrast("B", "A")], METRICS)
    empty = comparator.compare({"A": nan_maps, "C": nan_maps}, [Contrast("C", "A")], METRICS)
    latency = [_lat("B", 0.01), _lat("C", 0.02)]
    rows = [*ok, *empty]
    with pytest.raises(DegenerateFamilyMemberError):
        apply_holm_families(rows, latency, FAMILIES, ALPHA, allow_degenerate=False)
    result = apply_holm_families(rows, latency, FAMILIES, ALPHA, allow_degenerate=True)
    assert result.families["primary"].m == 2


# --- rows fit the CSV schemas ----------------------------------------------------------------


def test_comparison_rows_have_exactly_the_header_columns() -> None:
    row = comparison_row(_acc("B", "hit@1", 0.2))
    assert tuple(row) == COMPARISON_HEADER
    assert row["delta"] is not None


def test_latency_rows_have_exactly_the_header_columns() -> None:
    row = latency_comparison_row(_lat("B", 0.2))
    assert tuple(row) == LATENCY_COMPARISON_HEADER
    assert row["share_first_faster"] is not None


def test_rows_round_trip_through_the_csv_writers(tmp_path: Path) -> None:
    from benchmark.io_csv import write_comparison_csv, write_latency_comparison_csv

    accuracy, latency = _family_rows((0.01, 0.03), SECONDARY_P)
    result = apply_holm_families(accuracy, latency, FAMILIES, ALPHA, allow_degenerate=False)
    path = write_comparison_csv([comparison_row(r) for r in result.accuracy], "ts", tmp_path)
    lat_path = write_latency_comparison_csv(
        [latency_comparison_row(r) for r in result.latency], "ts", tmp_path
    )
    assert path.read_text().splitlines()[0] == ",".join(COMPARISON_HEADER)
    assert lat_path.read_text().splitlines()[0] == ",".join(LATENCY_COMPARISON_HEADER)
