"""Statistics (DESIGN.md §6, §10.2): the house ``Comparator``, Holm families and the power check.

The ``Comparator`` is copied from ``TensorOpt/search-rag-evaluation`` at ``af05a46`` and adapted
(DESIGN.md §10.2):

- It scores explicit ``Contrast`` pairs, ``delta = value(a) - value(b)``, so a contrast built as
  (alternative, A) has a positive delta when the alternative beats A (for latency, negative means
  faster). The metric list is a parameter of ``compare``.
- Per (contrast, metric) it computes the paired percentile bootstrap CI over query indices with a
  fresh ``np.random.default_rng(seed)`` (the seeding exception of DESIGN.md §3, so every contrast
  uses the same indices whatever the iteration order), and the raw p-value: a seeded sign-flip
  permutation test on the mean difference (exact enumeration when ``2**n <= B``, else Monte Carlo
  with an add-one p-value) for accuracy metrics, and the two-sided Wilcoxon signed-rank test with
  ``zero_method``, ``correction`` and ``method`` pinned from the config for latency (DESIGN.md §6.3).
- One shared common subset per metric: the queries whose value is finite in every system the
  contrasts reference. An empty paired set and an all-zero difference vector are degenerate rows
  with ``p = 1.0`` that never call scipy or the RNG.
- ``compare_latency`` estimates the median of the per-query differences (CI from
  ``np.median(deltas[idx])``), never the difference of the per-system medians (DESIGN.md §6.2).
- Rows from ``Comparator`` are never in a family. ``apply_holm_families`` applies Holm over the two
  pre-registered families of the config across the rows of both comparison files (DESIGN.md §6.5).

Imports only the standard library, numpy, scipy and ``benchmark.config``/``benchmark.io_csv``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy import stats as scipy_stats
from scipy.stats import binom

from benchmark.config import (
    Families,
    Family,
    PowerConfig,
    StatsConfig,
    grid_step_basis_points,
)
from benchmark.io_csv import COMPARISON_HEADER, LATENCY_COMPARISON_HEADER

_BASIS_POINTS = 10_000  # 1 percentage point = 100 basis points
_HALF_BASIS_POINT = 0.5 / _BASIS_POINTS  # round(d * 10000) can lie this far above d
_DELTA_ABS_TOL = 1e-9  # float slack on the |delta| <= d + half a basis point guard
_NO_REJECTION = -1  # sentinel c_m: no rejection region for this number of discordant pairs


@dataclass(frozen=True)
class MdeEntry:
    """Minimum detectable Hit@1 difference for one discordance rate (DESIGN.md §6.7).

    ``mde`` is None when the target power is not reached on the grid (``reachable`` is False): the
    one recorded form of "unreachable" in ``prepare_meta.json`` and ``analysis_{ts}.json``.
    """

    d: float
    mde: float | None
    reachable: bool


def rejection_bounds(n_groups: int, alpha: float) -> npt.NDArray[np.int64]:
    """Return ``c_m`` for ``m = 0..n_groups`` (DESIGN.md §6.7).

    ``c_m`` is the largest ``c`` in ``0 .. (m - 1) // 2`` with ``2 * BinomCDF(c; m, 0.5) <= alpha``,
    or -1 where none qualifies. The exact two-sided test rejects when ``n10 <= c_m`` or
    ``n10 >= m - c_m``.
    """
    if n_groups < 0:
        raise ValueError(f"n_groups must be non-negative, got {n_groups}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}")
    bounds = np.full(n_groups + 1, _NO_REJECTION, dtype=np.int64)
    for m in range(1, n_groups + 1):
        # 2 * BinomCDF(c; m, 0.5) is non-decreasing in c: the qualifying c form a prefix.
        candidates = np.arange((m - 1) // 2 + 1)
        qualifying = 2.0 * binom.cdf(candidates, m, 0.5) <= alpha
        bounds[m] = int(np.count_nonzero(qualifying)) - 1
    return bounds


def exact_power(n_groups: int, d: float, delta: float, bounds: npt.NDArray[np.int64]) -> float:
    """Exact power of the McNemar test at discordance ``d`` and difference ``delta`` (DESIGN.md §6.7).

    ``bounds`` is ``rejection_bounds(n_groups, alpha)``. A ``|delta|`` beyond ``d`` plus half a
    basis point (the rounding of the last grid point) is impossible and raises ``ValueError``.
    ``theta`` is clamped to [0, 1], because scipy returns NaN outside it.
    """
    if not 0.0 < d < 1.0:
        raise ValueError(f"d must lie strictly between 0 and 1, got {d}")
    if abs(delta) > d + _HALF_BASIS_POINT + _DELTA_ABS_TOL:
        raise ValueError(f"|delta| {abs(delta)} exceeds the discordance rate d {d}")
    if len(bounds) != n_groups + 1:
        raise ValueError(f"bounds has {len(bounds)} entries, expected {n_groups + 1}")
    theta = max(0.0, min(1.0, (1.0 + delta / d) / 2.0))
    m = np.arange(n_groups + 1)
    p_reject = binom.cdf(bounds, m, theta) + binom.sf(m - bounds - 1, m, theta)
    return float(np.dot(binom.pmf(m, n_groups, d), p_reject))


def delta_grid_bp(d: float, grid_step_pp: float) -> range:
    """Integer basis-point grid ``step, 2 * step, ..., round(d * 10000)`` (DESIGN.md §6.7).

    ``grid_step_pp * 100`` must be a whole number of basis points. The last point can lie up to
    half a basis point above ``d``.
    """
    step_bp = grid_step_basis_points(grid_step_pp)
    return range(step_bp, round(d * _BASIS_POINTS) + 1, step_bp)


def _minimum_detectable_delta(
    n_groups: int,
    d: float,
    power: float,
    grid_step_pp: float,
    bounds: npt.NDArray[np.int64],
) -> float | None:
    for delta_bp in delta_grid_bp(d, grid_step_pp):
        delta = delta_bp / _BASIS_POINTS
        if exact_power(n_groups, d, delta, bounds) >= power:
            return delta
    return None


def mde_by_discordance(n_groups: int, cfg: PowerConfig) -> list[MdeEntry]:
    """One ``MdeEntry`` per ``cfg.discordance_rates``: smallest grid delta with power (DESIGN.md §6.7)."""
    bounds = rejection_bounds(n_groups, cfg.alpha)
    entries: list[MdeEntry] = []
    for d in cfg.discordance_rates:
        mde = _minimum_detectable_delta(n_groups, d, cfg.power, cfg.grid_step_pp, bounds)
        entries.append(MdeEntry(d=d, mde=mde, reachable=mde is not None))
    return entries


# --- Comparator (DESIGN.md §6.2, §6.3, §10.2) -------------------------------------------------

#: Absolute tolerance for treating a computed float as zero (never use `== 0.0` on floats).
ZERO_ABS_TOL = 1e-6

NOTE_EMPTY_PAIRED_SET = "empty_paired_set"
NOTE_ALL_ZERO_DELTA = "all_zero_delta"


@dataclass(frozen=True)
class Contrast:
    """One contrast: ``delta = value(a) - value(b)``, ``a`` the alternative, ``b`` the reference."""

    a: str
    b: str


@dataclass(frozen=True)
class ComparisonResult:
    """One (contrast, accuracy metric) row of ``comparison_{ts}.csv`` (DESIGN.md §10.4)."""

    system_a: str
    system_b: str
    metric: str
    value_a: float | None
    value_b: float | None
    delta: float | None
    delta_ci_lo: float | None
    delta_ci_high: float | None
    p_value: float
    significant_raw: bool
    in_family: bool
    p_value_adjusted: float | None
    significant: bool | None
    n_common: int
    note: str | None = None
    statistic: float | None = None


@dataclass(frozen=True)
class LatencyComparisonResult:
    """One (contrast, latency metric) row of ``latency_comparison_{ts}.csv`` (DESIGN.md §10.4)."""

    system_a: str
    system_b: str
    metric: str
    median_a: float | None
    median_b: float | None
    delta: float | None
    delta_ci_lo: float | None
    delta_ci_high: float | None
    share_first_faster: float | None
    p_value: float
    significant_raw: bool
    in_family: bool
    p_value_adjusted: float | None
    significant: bool | None
    n_common: int
    note: str | None = None
    statistic: float | None = None


@dataclass(frozen=True)
class QuantileCI:
    """A per-system statistic (quantile or mean) and its percentile bootstrap interval (DESIGN.md §6.2)."""

    estimate: float
    ci_lo: float
    ci_high: float


class DegenerateFamilyMemberError(ValueError):
    """A pre-registered family member has no paired queries (DESIGN.md §6.5)."""


_Float: TypeAlias = npt.NDArray[np.float64]
_Statistic: TypeAlias = Callable[[_Float], _Float]  # (B, n) resampled matrix -> B statistics


def _resampled_mean(matrix: _Float) -> _Float:
    return np.asarray(matrix.mean(axis=1), dtype=np.float64)


def _resampled_median(matrix: _Float) -> _Float:
    return np.asarray(np.median(matrix, axis=1), dtype=np.float64)


class Comparator:
    """Paired bootstrap CIs and raw p-values for explicit contrasts (DESIGN.md §10.2)."""

    def __init__(self, cfg: StatsConfig, seed: int) -> None:
        if cfg.wilcoxon_method != "asymptotic":
            raise ValueError(
                f"wilcoxon_method must be 'asymptotic' (DESIGN.md §6.3), got {cfg.wilcoxon_method!r}"
            )
        self._cfg = cfg
        self._seed = seed

    def compare(
        self,
        systems: Mapping[str, Mapping[str, Mapping[str, float]]],
        contrasts: Sequence[Contrast],
        metrics: Sequence[str],
    ) -> list[ComparisonResult]:
        """Score every contrast per metric: mean delta, bootstrap CI, sign-flip p (DESIGN.md §6.3).

        ``systems`` maps ``system_id -> query_id -> {metric: value}``. Rows come in the order of
        ``contrasts`` and, within a contrast, of ``metrics``. All rows have ``in_family = False``.
        """
        common_by_metric = {m: _common_qids(systems, contrasts, m) for m in metrics}
        rows: list[ComparisonResult] = []
        for contrast in contrasts:
            for metric in metrics:
                rows.append(
                    self._compare_one(systems, contrast, metric, common_by_metric[metric])
                )
        return rows

    def compare_latency(
        self,
        systems: Mapping[str, Mapping[str, Mapping[str, float]]],
        contrasts: Sequence[Contrast],
        metric: str,
    ) -> list[LatencyComparisonResult]:
        """Score every contrast on ``metric`` in ms: median of differences, Wilcoxon (DESIGN.md §6.3).

        ``delta`` is the median of the per-query ``ms_a - ms_b``, the CI is the percentile interval
        of ``np.median(deltas[idx])`` per replicate, ``share_first_faster`` is ``mean(ms_a < ms_b)``.
        """
        common = _common_qids(systems, contrasts, metric)
        return [
            self._compare_latency_one(systems, contrast, metric, common) for contrast in contrasts
        ]

    def quantile_ci(self, values: Sequence[float], quantile: float) -> QuantileCI:
        """Percentile bootstrap CI of a per-system quantile, e.g. 0.5 or 0.95 (DESIGN.md §6.2).

        The p95 interval is approximate on skewed latencies and never the sole basis of a
        conclusion (DESIGN.md §6.2).
        """
        if not 0.0 <= quantile <= 1.0:
            raise ValueError(f"quantile must lie in [0, 1], got {quantile}")
        array = np.asarray(values, dtype=np.float64)
        if array.size == 0:
            raise ValueError("cannot bootstrap an empty sample")

        def statistic(matrix: _Float) -> _Float:
            return np.asarray(np.quantile(matrix, quantile, axis=1), dtype=np.float64)

        ci_lo, ci_high = self._bootstrap_ci(array, statistic)
        return QuantileCI(float(np.quantile(array, quantile)), ci_lo, ci_high)

    def mean_ci(self, values: Sequence[float]) -> QuantileCI:
        """Percentile bootstrap CI of a per-system mean (``estimate`` is the mean), DESIGN.md §6.2."""
        array = np.asarray(values, dtype=np.float64)
        if array.size == 0:
            raise ValueError("cannot bootstrap an empty sample")
        ci_lo, ci_high = self._bootstrap_ci(array, _resampled_mean)
        return QuantileCI(float(np.mean(array)), ci_lo, ci_high)

    # --- rows --------------------------------------------------------------------------------

    def _compare_one(
        self,
        systems: Mapping[str, Mapping[str, Mapping[str, float]]],
        contrast: Contrast,
        metric: str,
        common_qids: Sequence[str],
    ) -> ComparisonResult:
        a_arr, b_arr = _paired_values(systems[contrast.a], systems[contrast.b], metric, common_qids)
        deltas = a_arr - b_arr
        n_common = len(common_qids)

        def row(**fields: Any) -> ComparisonResult:
            return ComparisonResult(
                system_a=contrast.a,
                system_b=contrast.b,
                metric=metric,
                in_family=False,
                p_value_adjusted=None,
                significant=None,
                n_common=n_common,
                **fields,
            )

        if deltas.size == 0:
            return row(
                value_a=None,
                value_b=None,
                delta=None,
                delta_ci_lo=None,
                delta_ci_high=None,
                p_value=1.0,
                significant_raw=False,
                note=NOTE_EMPTY_PAIRED_SET,
                statistic=None,
            )
        if _all_zero(deltas):
            equal_value = float(np.mean(a_arr))  # every delta is 0, so the means are equal
            return row(
                value_a=equal_value,
                value_b=equal_value,
                delta=0.0,
                delta_ci_lo=0.0,
                delta_ci_high=0.0,
                p_value=1.0,
                significant_raw=False,
                note=NOTE_ALL_ZERO_DELTA,
                statistic=0.0,  # a sentinel (DESIGN.md §10.4)
            )
        ci_lo, ci_high = self._bootstrap_ci(deltas, _resampled_mean)
        p_value = self._permutation_p_value(deltas)
        return row(
            value_a=float(np.mean(a_arr)),
            value_b=float(np.mean(b_arr)),
            delta=float(np.mean(deltas)),
            delta_ci_lo=ci_lo,
            delta_ci_high=ci_high,
            p_value=p_value,
            significant_raw=p_value <= self._cfg.alpha,
            note=None,
            statistic=float(np.mean(deltas)),
        )

    def _compare_latency_one(
        self,
        systems: Mapping[str, Mapping[str, Mapping[str, float]]],
        contrast: Contrast,
        metric: str,
        common_qids: Sequence[str],
    ) -> LatencyComparisonResult:
        ms_a, ms_b = _paired_values(systems[contrast.a], systems[contrast.b], metric, common_qids)
        deltas = ms_a - ms_b
        n_common = len(common_qids)

        def row(**fields: Any) -> LatencyComparisonResult:
            return LatencyComparisonResult(
                system_a=contrast.a,
                system_b=contrast.b,
                metric=metric,
                in_family=False,
                p_value_adjusted=None,
                significant=None,
                n_common=n_common,
                **fields,
            )

        if deltas.size == 0:
            return row(
                median_a=None,
                median_b=None,
                delta=None,
                delta_ci_lo=None,
                delta_ci_high=None,
                share_first_faster=None,
                p_value=1.0,
                significant_raw=False,
                note=NOTE_EMPTY_PAIRED_SET,
                statistic=None,
            )
        median_a, median_b = float(np.median(ms_a)), float(np.median(ms_b))
        share_first_faster = float(np.mean(ms_a < ms_b))
        if _all_zero(deltas):
            return row(
                median_a=median_a,
                median_b=median_b,
                delta=0.0,
                delta_ci_lo=0.0,
                delta_ci_high=0.0,
                share_first_faster=share_first_faster,
                p_value=1.0,
                significant_raw=False,
                note=NOTE_ALL_ZERO_DELTA,
                statistic=0.0,  # a sentinel, not a Wilcoxon W (DESIGN.md §10.4)
            )
        ci_lo, ci_high = self._bootstrap_ci(deltas, _resampled_median)
        statistic, p_value = self._wilcoxon(deltas)
        return row(
            median_a=median_a,
            median_b=median_b,
            delta=float(np.median(deltas)),
            delta_ci_lo=ci_lo,
            delta_ci_high=ci_high,
            share_first_faster=share_first_faster,
            p_value=p_value,
            significant_raw=p_value <= self._cfg.alpha,
            note=None,
            statistic=statistic,
        )

    # --- intervals and tests -----------------------------------------------------------------

    def _bootstrap_ci(self, sample: _Float, statistic: _Statistic) -> tuple[float, float]:
        """Percentile CI of ``statistic`` over resampled indices, with a fresh seeded generator.

        One (B, n) index matrix, so paired arrays resampled by the same indices keep their pairing
        (callers pass the per-query differences).
        """
        cfg = self._cfg
        rng = np.random.default_rng(self._seed)
        idx = rng.integers(0, sample.size, size=(cfg.bootstrap_B, sample.size))
        resampled = statistic(sample[idx])
        tail = (1.0 - cfg.ci_level) / 2.0 * 100.0
        ci_lo, ci_high = np.percentile(resampled, [tail, 100.0 - tail])
        return float(ci_lo), float(ci_high)

    def _wilcoxon(self, deltas: _Float) -> tuple[float, float]:
        """``(statistic, p-value)`` of the pinned two-sided Wilcoxon signed-rank test."""
        cfg = self._cfg
        result = scipy_stats.wilcoxon(
            deltas,
            zero_method=cfg.wilcoxon_zero_method,
            correction=cfg.wilcoxon_correction,
            alternative="two-sided",
            method=cfg.wilcoxon_method,
        )
        return float(result.statistic), float(result.pvalue)

    def _permutation_p_value(self, deltas: _Float) -> float:
        """Two-sided sign-flip permutation p-value on ``mean(delta)``, add-one (DESIGN.md §6.3).

        Exact enumeration when ``2**n <= B``, else ``B`` seeded random sign flips. For 0/1 outcomes
        this is the exact McNemar test up to Monte-Carlo error.
        """
        n = deltas.size
        observed = abs(float(np.mean(deltas)))
        if 2**n <= self._cfg.bootstrap_B:
            signs = _sign_vectors(n)
        else:
            rng = np.random.default_rng(self._seed)
            signs = rng.choice(np.array([-1.0, 1.0]), size=(self._cfg.bootstrap_B, n))
        perm_stats = np.abs((signs * deltas).mean(axis=1))
        count = int(np.sum(perm_stats >= observed))
        return (1 + count) / (perm_stats.size + 1)


def _all_zero(deltas: _Float) -> bool:
    return bool(np.all(np.isclose(deltas, 0.0, rtol=0.0, atol=ZERO_ABS_TOL)))


def _common_qids(
    systems: Mapping[str, Mapping[str, Mapping[str, float]]],
    contrasts: Sequence[Contrast],
    metric: str,
) -> list[str]:
    """Sorted query ids with a finite ``metric`` in every system the contrasts reference.

    Scoped to referenced systems, so a system in no contrast cannot shrink the subset and every
    referenced system has one mean per metric across all contrasts. A query missing from a system
    reads as NaN and is excluded.
    """
    used = {s for c in contrasts for s in (c.a, c.b)}
    all_qids: set[str] = set()
    for system in used:
        all_qids.update(systems[system])
    return [
        qid
        for qid in sorted(all_qids)
        if all(not math.isnan(systems[s].get(qid, {}).get(metric, math.nan)) for s in used)
    ]


def _paired_values(
    map_a: Mapping[str, Mapping[str, float]],
    map_b: Mapping[str, Mapping[str, float]],
    metric: str,
    common_qids: Sequence[str],
) -> tuple[_Float, _Float]:
    """Aligned ``a`` and ``b`` arrays over the common subset (sorted, so deterministic)."""
    a_vals = [map_a[qid][metric] for qid in common_qids]
    b_vals = [map_b[qid][metric] for qid in common_qids]
    return np.asarray(a_vals, dtype=np.float64), np.asarray(b_vals, dtype=np.float64)


def _sign_vectors(n: int) -> _Float:
    """All ``2**n`` sign vectors in {-1, +1} as a ``(2**n, n)`` array."""
    bits = ((np.arange(2**n)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
    return np.asarray(1.0 - 2.0 * bits, dtype=np.float64)


def _fdr_adjust(ps: Sequence[float], method: str) -> list[float]:
    """Adjusted p-values over one family, in input order.

    ``bh`` (Benjamini-Hochberg) and ``by`` (Benjamini-Yekutieli) come from scipy; ``holm`` is
    ``p(i) = max over j <= i of min(1, (m - j + 1) * p(j))`` on the ascending p-values with 1-based
    ranks (a factor ``m - j`` for a 0-based index), mapped back to input order (DESIGN.md §10.2).
    """
    if method == "holm":
        values = np.asarray(ps, dtype=np.float64)
        m = values.size
        order = np.argsort(values, kind="stable")
        stepped = np.minimum(1.0, (m - np.arange(m)) * values[order])
        adjusted = np.empty(m, dtype=np.float64)
        adjusted[order] = np.maximum.accumulate(stepped)
        return [float(p) for p in adjusted]
    if method in ("bh", "by"):
        if not ps:
            return []
        q_values = scipy_stats.false_discovery_control(np.asarray(ps, dtype=np.float64), method=method)
        return [float(min(q, 1.0)) for q in q_values]
    raise ValueError(f"unknown adjustment method {method!r}; expected 'bh', 'by' or 'holm'")


@dataclass(frozen=True)
class FamilyMember:
    """One tested member of a family, as recorded in ``analysis_{ts}.json`` (DESIGN.md §10.4)."""

    system_a: str
    system_b: str
    metric: str
    p_value: float
    p_value_adjusted: float
    significant: bool


@dataclass(frozen=True)
class FamilyRecord:
    """A family's size ``m`` and its members."""

    m: int
    rows: tuple[FamilyMember, ...]


@dataclass(frozen=True)
class FamiliesResult:
    """Rows with family fields filled in, and the record of each family."""

    accuracy: list[ComparisonResult]
    latency: list[LatencyComparisonResult]
    families: dict[str, FamilyRecord]


_Row = ComparisonResult | LatencyComparisonResult


def _locate_member(rows: Sequence[_Row], a: str, b: str, metric: str, family: str) -> int:
    found = [
        i
        for i, r in enumerate(rows)
        if (r.system_a, r.system_b, r.metric) == (a, b, metric)
    ]
    where = f"{family} family member {metric}, {a} vs {b}"
    if not found:
        raise ValueError(f"{where}: no row among the comparisons")
    if len(found) > 1:
        raise ValueError(f"{where}: more than one row among the comparisons")
    return found[0]


def _holm_family(
    rows: list[_Row], name: str, family: Family, alpha: float, *, allow_degenerate: bool
) -> FamilyRecord:
    """Adjust one family in place in ``rows`` (a combined list of both files' rows)."""
    members = [(a, b, metric) for (a, b) in family.contrasts for metric in family.metrics]
    positions = [_locate_member(rows, a, b, metric, name) for (a, b, metric) in members]
    for position, (a, b, metric) in zip(positions, members, strict=True):
        row = rows[position]
        if row.n_common == 0:
            if not allow_degenerate:
                raise DegenerateFamilyMemberError(
                    f"{name} family test {metric}, {a} vs {b} has no paired queries "
                    "(n_common = 0); allow_degenerate gives it p = 1.0 with the family size unchanged"
                )
            rows[position] = replace(row, p_value=1.0)  # Comparator already says 1.0; make it so
        if math.isnan(rows[position].p_value):
            raise ValueError(f"{name} family test {metric}, {a} vs {b} has a NaN p-value")
    adjusted = _fdr_adjust([rows[i].p_value for i in positions], family.correction)
    records: list[FamilyMember] = []
    for position, (a, b, metric), p_adjusted in zip(positions, members, adjusted, strict=True):
        row = rows[position]
        rows[position] = replace(
            row, in_family=True, p_value_adjusted=p_adjusted, significant=p_adjusted <= alpha
        )
        records.append(FamilyMember(a, b, metric, row.p_value, p_adjusted, p_adjusted <= alpha))
    return FamilyRecord(m=len(members), rows=tuple(records))


def apply_holm_families(
    accuracy: Sequence[ComparisonResult],
    latency: Sequence[LatencyComparisonResult],
    families: Families,
    alpha: float,
    *,
    allow_degenerate: bool,
) -> FamiliesResult:
    """Holm-adjust both pre-registered families across rows of both files (DESIGN.md §6.5, §10.2).

    Each family is adjusted independently at ``alpha``. Members are the (contrast, metric) pairs of
    ``families``; each must match exactly one row. A member with ``n_common == 0`` raises
    ``DegenerateFamilyMemberError`` unless ``allow_degenerate``, which gives it ``p = 1.0`` and keeps
    the family size. Rows outside both families are returned unchanged. Inputs are not modified.
    """
    rows: list[_Row] = [*accuracy, *latency]
    records = {
        "primary": _holm_family(
            rows, "primary", families.primary, alpha, allow_degenerate=allow_degenerate
        ),
        "secondary": _holm_family(
            rows, "secondary", families.secondary, alpha, allow_degenerate=allow_degenerate
        ),
    }
    accuracy_rows = [r for r in rows[: len(accuracy)] if isinstance(r, ComparisonResult)]
    latency_rows = [r for r in rows[len(accuracy) :] if isinstance(r, LatencyComparisonResult)]
    return FamiliesResult(accuracy=accuracy_rows, latency=latency_rows, families=records)


def comparison_row(result: ComparisonResult) -> dict[str, Any]:
    """The ``COMPARISON_HEADER`` columns of ``result``, in schema order."""
    return {column: getattr(result, column) for column in COMPARISON_HEADER}


def latency_comparison_row(result: LatencyComparisonResult) -> dict[str, Any]:
    """The ``LATENCY_COMPARISON_HEADER`` columns of ``result``, in schema order."""
    return {column: getattr(result, column) for column in LATENCY_COMPARISON_HEADER}
