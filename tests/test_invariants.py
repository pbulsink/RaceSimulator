"""Engine invariants checked over a batch of seeded races (issue #9).

These are the properties any replacement engine (the second-by-second
rewrite in #8) must reproduce. They are *value-free*: they assert
structural and arithmetic properties, never specific numbers, so they
survive an engine rewrite that changes every simulated value.

The fixture races (``tests/fixtures/``) are included in the batch, so
every captured race is invariant-checked too.
"""

from dataclasses import replace

import numpy as np
import pytest

from race_simulator.simulate import RaceConfig, simulate_many, simulate_race
from tests.fixtures import BATCH_SEEDS

CFG = RaceConfig()


def _stints(pit_laps_array: np.ndarray, n_laps: int) -> np.ndarray:
    """Stint lengths implied by a car's pit-lap array."""
    return np.diff(np.concatenate([[0], pit_laps_array, [n_laps]]))


@pytest.mark.parametrize("seed", BATCH_SEEDS)
def test_lap_times_sum_to_total_time(seed: int):
    res = simulate_race(np.random.default_rng(seed), CFG)
    np.testing.assert_allclose(res["total_time"], res["lap_times"].sum(axis=1))


@pytest.mark.parametrize("seed", BATCH_SEEDS)
def test_positions_are_a_permutation_winner_first(seed: int):
    res = simulate_race(np.random.default_rng(seed), CFG)
    pos = res["positions"]
    assert sorted(int(p) for p in pos) == list(range(CFG.n_cars))
    winner = int(np.argmin(res["total_time"]))
    assert int(pos[winner]) == 0


@pytest.mark.parametrize("seed", BATCH_SEEDS)
def test_no_nan_in_lap_times(seed: int):
    res = simulate_race(np.random.default_rng(seed), CFG)
    assert np.all(np.isfinite(res["lap_times"]))
    assert res["lap_times"].shape == (CFG.n_cars, CFG.n_laps)


@pytest.mark.parametrize("seed", BATCH_SEEDS)
def test_stint_lengths_sum_to_n_laps(seed: int):
    res = simulate_race(np.random.default_rng(seed), CFG)
    for car in range(CFG.n_cars):
        stints = _stints(res["pit_strategies"][car], CFG.n_laps)
        assert stints.sum() == CFG.n_laps
        assert np.all(stints >= 1)
        assert np.all(stints <= CFG.max_tire_laps)
        # Pit laps are strictly increasing and strictly inside the race.
        laps = res["pit_strategies"][car]
        assert np.all(np.diff(laps) > 0)
        assert np.all(laps > 0) and np.all(laps < CFG.n_laps)


@pytest.mark.parametrize("seed", BATCH_SEEDS)
def test_pit_cost_applied_exactly_once_per_stop(seed: int):
    """Exact accounting: re-run the same seed with a zero pit cost and the
    difference must be *exactly* ``pit_cost_seconds`` on each pit lap and
    *exactly* zero everywhere else. This is stricter than the legacy
    inequality in ``test_simulate.py``: it fails if the cost is applied
    twice on one pit lap, missed on one, or leaked onto a non-pit lap.
    """
    res = simulate_race(np.random.default_rng(seed), CFG)
    free = simulate_race(
        np.random.default_rng(seed), replace(CFG, pit_cost_seconds=0.0)
    )
    delta = res["lap_times"] - free["lap_times"]
    for car in range(CFG.n_cars):
        expected = np.zeros(CFG.n_laps)
        for lap in res["pit_strategies"][car]:
            expected[lap - 1] = CFG.pit_cost_seconds
        # Times are differences of interpolated crossing timestamps.
        np.testing.assert_allclose(delta[car], expected, rtol=0, atol=1e-9)
    # Total-time delta is stops * cost per car. The running sums are
    # accumulated independently in each run, so allow float-rounding slack
    # (~1e-12 in practice).
    np.testing.assert_allclose(
        res["total_time"] - free["total_time"],
        np.array([len(s) * CFG.pit_cost_seconds for s in res["pit_strategies"]]),
        atol=1e-8,
    )


@pytest.mark.parametrize("seed", BATCH_SEEDS)
def test_avg_lap_equals_total_over_laps(seed: int):
    """The ``avg_lap == total_time / n_laps`` identity must hold for every
    race, not just for the ``simulate_many`` aggregate."""
    out = simulate_many(1, seed=seed, config=CFG)
    np.testing.assert_allclose(out["avg_lap"], out["totals"] / CFG.n_laps)


@pytest.mark.parametrize("seed", BATCH_SEEDS)
def test_pit_strategy_length_matches_stint_count(seed: int):
    res = simulate_race(np.random.default_rng(seed), CFG)
    expected_stops = int(np.ceil(CFG.n_laps / CFG.max_tire_laps)) - 1
    for car in range(CFG.n_cars):
        assert len(res["pit_strategies"][car]) == expected_stops
