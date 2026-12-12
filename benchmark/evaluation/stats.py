"""Statistics (DESIGN.md §6): the exact binomial sample size check (§6.7).

Further statistics (the house ``Comparator``, Holm, median CIs; DESIGN.md §10.2) join this module
in later tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.stats import binom

from benchmark.config import PowerConfig

UNREACHABLE: Literal["unreachable"] = "unreachable"
_BASIS_POINTS = 10_000  # 1 percentage point = 100 basis points
_CLAMP_ABS_TOL = 1e-9  # float slack on delta == d from basis-point division
_NO_REJECTION = -1  # sentinel c_m: no rejection region for this number of discordant pairs


@dataclass(frozen=True)
class MdeEntry:
    """Minimum detectable Hit@1 difference for one discordance rate (DESIGN.md §6.7).

    ``mde`` is None when 80% power is not reached (``reachable`` is False), the JSON form of
    ``"unreachable"`` in ``prepare_meta.json`` and ``analysis_{ts}.json``.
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
    for m in range(n_groups + 1):
        # 2 * BinomCDF(c; m, 0.5) is non-decreasing in c, so bisect for the largest qualifying c.
        lo, hi = _NO_REJECTION, (m - 1) // 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if 2.0 * binom.cdf(mid, m, 0.5) <= alpha:
                lo = mid
            else:
                hi = mid - 1
        bounds[m] = lo
    return bounds


def exact_power(
    n_groups: int, d: float, delta: float, bounds: npt.NDArray[np.int64]
) -> float:
    """Exact power of the McNemar test at discordance ``d`` and difference ``delta`` (§6.7).

    ``bounds`` is ``rejection_bounds(n_groups, alpha)``. ``|delta|`` above ``d`` is impossible
    and raises ``ValueError``. ``theta`` is clamped to 1 (scipy returns NaN above 1).
    """
    if not 0.0 < d < 1.0:
        raise ValueError(f"d must lie strictly between 0 and 1, got {d}")
    if abs(delta) > d + _CLAMP_ABS_TOL:
        raise ValueError(f"|delta| {abs(delta)} exceeds the discordance rate d {d}")
    if len(bounds) != n_groups + 1:
        raise ValueError(f"bounds has {len(bounds)} entries, expected {n_groups + 1}")
    theta = min(1.0, (1.0 + delta / d) / 2.0)
    m = np.arange(n_groups + 1)
    p_reject = binom.cdf(bounds, m, theta) + binom.sf(m - bounds - 1, m, theta)
    return float(np.dot(binom.pmf(m, n_groups, d), p_reject))


def delta_grid_bp(d: float, grid_step_pp: float) -> range:
    """Integer basis-point grid ``step, 2 * step, ..., round(d * 10000)`` (DESIGN.md §6.7)."""
    step_bp = round(grid_step_pp * 100)
    if step_bp < 1:
        raise ValueError(f"grid_step_pp {grid_step_pp} is below one basis point")
    return range(step_bp, round(d * _BASIS_POINTS) + 1, step_bp)


def minimum_detectable_delta(
    n_groups: int,
    d: float,
    alpha: float,
    power: float,
    grid_step_pp: float,
) -> float | Literal["unreachable"]:
    """Smallest grid ``delta`` with exact power >= ``power``, or ``"unreachable"`` (§6.7)."""
    bounds = rejection_bounds(n_groups, alpha)
    return _mde_from_bounds(n_groups, d, power, grid_step_pp, bounds)


def _mde_from_bounds(
    n_groups: int,
    d: float,
    power: float,
    grid_step_pp: float,
    bounds: npt.NDArray[np.int64],
) -> float | Literal["unreachable"]:
    for delta_bp in delta_grid_bp(d, grid_step_pp):
        delta = delta_bp / _BASIS_POINTS
        if exact_power(n_groups, d, delta, bounds) >= power:
            return delta
    return UNREACHABLE


def mde_by_discordance(n_groups: int, cfg: PowerConfig) -> list[MdeEntry]:
    """One ``MdeEntry`` per ``cfg.discordance_rates`` (the ``mde_by_discordance`` JSON, §6.7)."""
    bounds = rejection_bounds(n_groups, cfg.alpha)
    entries: list[MdeEntry] = []
    for d in cfg.discordance_rates:
        mde = _mde_from_bounds(n_groups, d, cfg.power, cfg.grid_step_pp, bounds)
        if mde == UNREACHABLE:
            entries.append(MdeEntry(d=d, mde=None, reachable=False))
        else:
            entries.append(MdeEntry(d=d, mde=mde, reachable=True))
    return entries
