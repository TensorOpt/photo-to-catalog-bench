"""Exact binomial sample size check (DESIGN.md §6.7, §9.4)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.stats import binom

from benchmark.common.determinism import derive_rng
from benchmark.config import PowerConfig
from benchmark.evaluation import stats
from benchmark.evaluation.stats import (
    MdeEntry,
    delta_grid_bp,
    exact_power,
    mde_by_discordance,
    rejection_bounds,
)

ALPHA = 0.025
POWER = 0.80
STEP_PP = 0.5
PROB_ABS_TOL = 1e-9
SIM_ABS_TOL = 0.01
DELTA_ABS_TOL = 1e-12
EXACT_ABS_TOL = 1e-12
HALF_BP = 0.00005  # DESIGN.md §6.7: the last grid point may lie half a basis point above d


def _cfg(*rates: float, step_pp: float = STEP_PP) -> PowerConfig:
    return PowerConfig(
        alpha=ALPHA,
        power=POWER,
        discordance_rates=tuple(rates),
        grid_step_pp=step_pp,
        mde_warn_pp=8.0,
    )


def _mde(n: int, d: float) -> MdeEntry:
    (entry,) = mde_by_discordance(n, _cfg(d))
    return entry


def _brute_force_power(n: int, d: float, delta: float, alpha: float) -> float:
    # DESIGN.md §6.7 rule applied per (m, x), without the precomputed bounds.
    theta = (1.0 + delta / d) / 2.0
    total = 0.0
    for m in range(n + 1):
        p_m = float(binom.pmf(m, n, d))
        for x in range(m + 1):
            p_value = min(1.0, 2.0 * float(binom.cdf(min(x, m - x), m, 0.5)))
            if p_value <= alpha:
                total += p_m * float(binom.pmf(x, m, theta))
    return total


def _simulated_power(n: int, d: float, delta: float, draws: int) -> float:
    rng = derive_rng(0, "test_power", "simulation")
    theta = (1.0 + delta / d) / 2.0
    discordant = rng.binomial(n, d, size=draws)
    n10 = rng.binomial(discordant, theta)
    # Direct two-sided exact binomial test, independent of the precomputed bounds.
    tail = np.minimum(n10, discordant - n10)
    p_value = np.minimum(1.0, 2.0 * binom.cdf(tail, discordant, 0.5))
    return float(np.mean(p_value <= ALPHA))


def test_bounds_sentinel_up_to_six_and_c7_is_zero() -> None:
    bounds = rejection_bounds(20, ALPHA)
    assert [int(b) for b in bounds[:7]] == [-1] * 7
    assert int(bounds[7]) == 0


def test_bounds_are_largest_qualifying_and_tails_disjoint() -> None:
    bounds = rejection_bounds(60, ALPHA)
    for m, c in enumerate(bounds):
        c = int(c)
        assert c <= max(-1, (m - 1) // 2)
        if c >= 0:
            assert 2.0 * binom.cdf(c, m, 0.5) <= ALPHA
        if c + 1 <= (m - 1) // 2:
            assert 2.0 * binom.cdf(c + 1, m, 0.5) > ALPHA


def test_bounds_zero_groups() -> None:
    assert [int(b) for b in rejection_bounds(0, ALPHA)] == [-1]


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
def test_bounds_reject_bad_alpha(alpha: float) -> None:
    with pytest.raises(ValueError):
        rejection_bounds(10, alpha)


def test_bounds_reject_negative_n() -> None:
    with pytest.raises(ValueError):
        rejection_bounds(-1, ALPHA)


def test_exact_power_matches_simulation() -> None:
    n, d, delta = 500, 0.2, 0.06
    exact = exact_power(n, d, delta, rejection_bounds(n, ALPHA))
    simulated = _simulated_power(n, d, delta, draws=20_000)
    assert math.isclose(exact, simulated, abs_tol=SIM_ABS_TOL)


def test_power_is_monotonic_in_delta() -> None:
    n, d = 500, 0.2
    bounds = rejection_bounds(n, ALPHA)
    powers = [exact_power(n, d, bp / 10_000, bounds) for bp in delta_grid_bp(d, STEP_PP)]
    assert all(b >= a - PROB_ABS_TOL for a, b in itertools.pairwise(powers))


def test_power_is_a_probability_and_zero_for_tiny_n() -> None:
    bounds = rejection_bounds(5, ALPHA)
    assert math.isclose(exact_power(5, 0.2, 0.2, bounds), 0.0, abs_tol=PROB_ABS_TOL)
    big = rejection_bounds(2000, ALPHA)
    assert 0.0 <= exact_power(2000, 0.2, 0.2, big) <= 1.0 + PROB_ABS_TOL


def test_power_matches_brute_force_including_lower_tail() -> None:
    n, d = 40, 0.5
    bounds = rejection_bounds(n, ALPHA)
    for delta in (-0.5, -0.3, -0.1, 0.0, 0.1, 0.3, 0.5):
        assert math.isclose(
            exact_power(n, d, delta, bounds),
            _brute_force_power(n, d, delta, ALPHA),
            abs_tol=EXACT_ABS_TOL,
        )


def test_power_is_symmetric_in_delta() -> None:
    n, d = 200, 0.2
    bounds = rejection_bounds(n, ALPHA)
    for delta in (0.02, 0.06, 0.15):
        assert math.isclose(
            exact_power(n, d, delta, bounds),
            exact_power(n, d, -delta, bounds),
            abs_tol=EXACT_ABS_TOL,
        )


def test_exact_power_rejects_delta_beyond_d_plus_half_bp() -> None:
    bounds = rejection_bounds(100, ALPHA)
    with pytest.raises(ValueError):
        exact_power(100, 0.10, 0.10 + 2 * HALF_BP, bounds)
    with pytest.raises(ValueError):
        exact_power(100, 0.10, -0.11, bounds)


def test_theta_lower_clamp_at_negative_d_plus_half_bp() -> None:
    # delta = -(d + half a basis point) gives theta < 0: NaN without the lower clamp.
    bounds = rejection_bounds(100, 0.025)
    lower = exact_power(100, 0.10, -0.10 - HALF_BP, bounds)
    upper = exact_power(100, 0.10, 0.10 + HALF_BP, bounds)
    assert not math.isnan(lower)
    assert math.isclose(lower, upper, abs_tol=EXACT_ABS_TOL)


def test_exact_power_rejects_bad_d_and_bounds_length() -> None:
    bounds = rejection_bounds(100, ALPHA)
    with pytest.raises(ValueError):
        exact_power(100, 0.0, 0.01, bounds)
    with pytest.raises(ValueError):
        exact_power(99, 0.2, 0.05, bounds)


@pytest.mark.parametrize("d", [0.29999, 0.149996])
def test_d_whose_rounding_goes_up_is_evaluated_with_clamped_theta(
    d: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    # round(d * 10000) / 10000 lies above d: theta would exceed 1 without the clamp (NaN).
    last_bp = round(d * 10_000)
    assert last_bp / 10_000 > d
    powers: list[float] = []
    real = stats.exact_power

    def spy(n: int, d_: float, delta: float, bounds: np.ndarray) -> float:  # type: ignore[type-arg]
        value = real(n, d_, delta, bounds)
        powers.append(value)
        return value

    monkeypatch.setattr(stats, "exact_power", spy)
    entry = _mde(5, d)  # unreachable, so the whole grid is evaluated
    assert entry.mde is None and not entry.reachable
    assert len(powers) == len(delta_grid_bp(d, STEP_PP))
    assert all(not math.isnan(p) and 0.0 <= p <= 1.0 + PROB_ABS_TOL for p in powers)
    grid = delta_grid_bp(d, STEP_PP)
    assert abs(grid[-1] / 10_000 - d) <= HALF_BP + DELTA_ABS_TOL


def test_grid_ends_exactly_at_d_for_030() -> None:
    grid = delta_grid_bp(0.30, STEP_PP)
    assert grid[0] == 50
    assert grid[-1] == 3000
    assert len(grid) == 60
    assert math.isclose(grid[-1] / 10_000, 0.30, abs_tol=DELTA_ABS_TOL)


@pytest.mark.parametrize("d", [0.10, 0.20, 0.30, 0.07, 0.29999, 0.149996])
def test_grid_stays_within_half_bp_of_d(d: float) -> None:
    grid = delta_grid_bp(d, STEP_PP)
    assert grid[-1] / 10_000 <= d + HALF_BP + DELTA_ABS_TOL
    assert grid[-1] / 10_000 > d - 0.01  # the grid reaches up to the last step below d


def test_no_delta_above_d_is_evaluated(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []
    real = stats.exact_power

    def spy(n: int, d: float, delta: float, bounds: np.ndarray) -> float:  # type: ignore[type-arg]
        seen.append(delta)
        return real(n, d, delta, bounds)

    monkeypatch.setattr(stats, "exact_power", spy)
    assert _mde(10, 0.10).mde is None
    assert len(seen) == 20
    assert max(seen) <= 0.10 + HALF_BP + DELTA_ABS_TOL


@pytest.mark.parametrize("step_pp", [0.001, 0.5001, 0.0])
def test_grid_rejects_non_whole_basis_point_step(step_pp: float) -> None:
    with pytest.raises(ValueError):
        delta_grid_bp(0.2, step_pp)
    with pytest.raises(ValueError):
        mde_by_discordance(100, _cfg(0.2, step_pp=step_pp))


def test_tiny_n_is_unreachable() -> None:
    entry = _mde(20, 0.20)
    assert entry.mde is None
    assert not entry.reachable


def test_mde_is_smallest_grid_delta_reaching_power() -> None:
    n, d = 1000, 0.20
    entry = _mde(n, d)
    assert entry.reachable and entry.mde is not None
    bounds = rejection_bounds(n, ALPHA)
    assert exact_power(n, d, entry.mde, bounds) >= POWER
    below = entry.mde - 0.005
    if below > DELTA_ABS_TOL:
        assert exact_power(n, d, below, bounds) < POWER


def test_mde_shrinks_with_more_groups() -> None:
    small, large = _mde(600, 0.20).mde, _mde(2000, 0.20).mde
    assert small is not None and large is not None
    assert large < small


def test_mde_by_discordance_follows_config_rates() -> None:
    entries = mde_by_discordance(1000, _cfg(0.10, 0.20, 0.30))
    assert len(entries) == 3
    assert all(
        math.isclose(e.d, d, abs_tol=DELTA_ABS_TOL)
        for e, d in zip(entries, (0.10, 0.20, 0.30), strict=True)
    )
    assert all(e.reachable and e.mde is not None for e in entries)
    tiny = mde_by_discordance(20, _cfg(0.10, 0.20, 0.30))
    assert all(e.mde is None and not e.reachable for e in tiny)


def test_no_second_public_form_of_unreachable() -> None:
    assert not hasattr(stats, "UNREACHABLE")
    assert not hasattr(stats, "minimum_detectable_delta")
