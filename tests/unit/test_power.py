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
    UNREACHABLE,
    MdeEntry,
    delta_grid_bp,
    exact_power,
    mde_by_discordance,
    minimum_detectable_delta,
    rejection_bounds,
)

ALPHA = 0.025
POWER = 0.80
STEP_PP = 0.5
PROB_ABS_TOL = 1e-9
SIM_ABS_TOL = 0.01
DELTA_ABS_TOL = 1e-12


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


def test_exact_power_rejects_delta_above_d() -> None:
    bounds = rejection_bounds(100, ALPHA)
    with pytest.raises(ValueError):
        exact_power(100, 0.10, 0.11, bounds)


def test_exact_power_rejects_bad_d_and_bounds_length() -> None:
    bounds = rejection_bounds(100, ALPHA)
    with pytest.raises(ValueError):
        exact_power(100, 0.0, 0.01, bounds)
    with pytest.raises(ValueError):
        exact_power(99, 0.2, 0.05, bounds)


def test_theta_clamped_at_delta_equals_d() -> None:
    # delta = d gives theta = 1 exactly, possibly 1 + epsilon without the clamp: no NaN.
    n = 300
    bounds = rejection_bounds(n, ALPHA)
    for d in (0.10, 0.20, 0.30):
        value = exact_power(n, d, round(d * 10_000) / 10_000, bounds)
        assert not math.isnan(value)
        assert 0.0 <= value <= 1.0 + PROB_ABS_TOL


def test_grid_ends_exactly_at_d_for_030() -> None:
    grid = delta_grid_bp(0.30, STEP_PP)
    assert grid[0] == 50
    assert grid[-1] == 3000
    assert len(grid) == 60
    assert math.isclose(grid[-1] / 10_000, 0.30, abs_tol=DELTA_ABS_TOL)


def test_grid_never_exceeds_d() -> None:
    for d in (0.10, 0.20, 0.30, 0.07):
        assert max(delta_grid_bp(d, STEP_PP)) <= round(d * 10_000)


def test_no_delta_above_d_is_evaluated(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []
    real = stats.exact_power

    def spy(n: int, d: float, delta: float, bounds: np.ndarray) -> float:  # type: ignore[type-arg]
        seen.append(delta)
        return real(n, d, delta, bounds)

    monkeypatch.setattr(stats, "exact_power", spy)
    result = minimum_detectable_delta(10, 0.10, ALPHA, POWER, STEP_PP)
    assert result == UNREACHABLE
    assert seen
    assert max(seen) <= 0.10 + DELTA_ABS_TOL
    assert len(seen) == 20


def test_grid_rejects_sub_basis_point_step() -> None:
    with pytest.raises(ValueError):
        delta_grid_bp(0.2, 0.001)


def test_tiny_n_is_unreachable() -> None:
    assert minimum_detectable_delta(20, 0.20, ALPHA, POWER, STEP_PP) == UNREACHABLE


def test_mde_is_smallest_grid_delta_reaching_power() -> None:
    n, d = 1000, 0.20
    mde = minimum_detectable_delta(n, d, ALPHA, POWER, STEP_PP)
    assert mde != UNREACHABLE
    assert isinstance(mde, float)
    bounds = rejection_bounds(n, ALPHA)
    assert exact_power(n, d, mde, bounds) >= POWER
    below = mde - 0.005
    if below > DELTA_ABS_TOL:
        assert exact_power(n, d, below, bounds) < POWER


def test_mde_shrinks_with_more_groups() -> None:
    small = minimum_detectable_delta(600, 0.20, ALPHA, POWER, STEP_PP)
    large = minimum_detectable_delta(2000, 0.20, ALPHA, POWER, STEP_PP)
    assert isinstance(small, float) and isinstance(large, float)
    assert large < small


def test_mde_by_discordance_follows_config_rates() -> None:
    cfg = PowerConfig(
        alpha=ALPHA,
        power=POWER,
        discordance_rates=(0.10, 0.20, 0.30),
        grid_step_pp=STEP_PP,
        mde_warn_pp=8.0,
    )
    entries = mde_by_discordance(1000, cfg)
    assert all(math.isclose(e.d, d, abs_tol=DELTA_ABS_TOL) for e, d in zip(entries, (0.10, 0.20, 0.30)))
    assert len(entries) == 3
    assert all(e.reachable and e.mde is not None for e in entries)
    tiny = mde_by_discordance(20, cfg)
    assert len(tiny) == 3
    assert all(isinstance(e, MdeEntry) and e.mde is None and not e.reachable for e in tiny)
