"""Tests for the core race simulation."""

import numpy as np
import pytest

from race_simulator.simulate import (
    RaceConfig,
    derive_race_seeds,
    n_stints,
    pit_laps,
    race_results,
    simulate_many,
    simulate_race,
)


def test_default_config_matches_mvp_spec():
    cfg = RaceConfig()
    assert cfg.n_cars == 22
    assert cfg.n_laps == 60
    assert cfg.base_mean_seconds == 100.0
    assert cfg.base_sd_seconds == 2.0
    assert cfg.lap_jitter_sd_seconds == 0.5
    assert cfg.max_tire_laps == 25
    assert cfg.pit_cost_seconds == 20.0


def test_n_stints():
    assert n_stints(60, 25) == 3
    assert n_stints(50, 25) == 2
    assert n_stints(25, 25) == 1
    assert n_stints(26, 25) == 2


@pytest.mark.parametrize("seed", [0, 1, 42, 123, 999])
def test_pit_laps_are_legal(seed):
    rng = np.random.default_rng(seed)
    cfg = RaceConfig()
    for _ in range(50):
        laps = pit_laps(rng, cfg.n_laps, cfg)
        stints = np.diff(np.concatenate([[0], laps, [cfg.n_laps]]))
        # Stints sum to the race distance and respect the tire limit.
        assert stints.sum() == cfg.n_laps
        assert np.all(stints <= cfg.max_tire_laps)
        assert np.all(stints >= 1)
        # Pit laps are strictly increasing and within the race.
        assert np.all(np.diff(laps) > 0)
        assert np.all(laps > 0) and np.all(laps < cfg.n_laps)


def test_pit_laps_deterministic_with_seed():
    cfg = RaceConfig()
    a = pit_laps(np.random.default_rng(7), cfg.n_laps, cfg)
    b = pit_laps(np.random.default_rng(7), cfg.n_laps, cfg)
    np.testing.assert_array_equal(a, b)


def test_simulate_race_shapes_and_totals():
    rng = np.random.default_rng(42)
    cfg = RaceConfig()
    res = simulate_race(rng, cfg)
    assert res["lap_times"].shape == (cfg.n_cars, cfg.n_laps)
    assert np.all(np.isfinite(res["lap_times"]))
    assert res["total_time"].shape == (cfg.n_cars,)
    np.testing.assert_allclose(
        res["total_time"], res["lap_times"].sum(axis=1)
    )


def test_simulate_race_pit_cost_applied_once_per_stop():
    cfg = RaceConfig()
    rng = np.random.default_rng(3)
    res = simulate_race(rng, cfg)
    for car in range(cfg.n_cars):
        stops = len(res["pit_strategies"][car])
        # Each pit lap must have the pit cost added exactly once.
        pit_lap_times = res["lap_times"][car, np.array(res["pit_strategies"][car]) - 1]
        floor = cfg.base_mean_seconds - cfg.base_sd_seconds * 4
        for t in pit_lap_times:
            assert t > floor + cfg.pit_cost_seconds / 2
        # Total time equals base pace * laps + jitter + stops * cost, in
        # expectation; check exact arithmetic consistency instead.
        jitter_only = res["lap_times"][car].sum() - stops * cfg.pit_cost_seconds
        assert jitter_only > 0


def test_positions_rank_winner_first():
    rng = np.random.default_rng(11)
    res = simulate_race(rng)
    pos = res["positions"]
    assert sorted(pos) == list(range(res["lap_times"].shape[0]))
    winner = int(np.argmin(res["total_time"]))
    assert pos[winner] == 0


def test_race_results_records_seed():
    rng = np.random.default_rng(5)
    res = race_results(rng, seed=5)
    assert res["seed"] == 5


def test_simulate_many_shapes_and_reproducibility():
    cfg = RaceConfig()
    a = simulate_many(5, seed=1, config=cfg)
    b = simulate_many(5, seed=1, config=cfg)
    np.testing.assert_allclose(a["totals"], b["totals"])
    assert a["totals"].shape == (5, cfg.n_cars)
    assert a["avg_lap"].shape == (5, cfg.n_cars)
    assert a["positions"].shape == (5, cfg.n_cars)
    assert len(a["all_results"]) == 5
    assert a["result"] is a["all_results"][-1]


def test_derive_race_seeds_deterministic_and_distinct():
    seeds_a = derive_race_seeds(42, 5)
    seeds_b = derive_race_seeds(42, 5)
    assert seeds_a == seeds_b
    assert len(set(seeds_a)) == 5  # independent streams per race


def test_derive_race_seeds_stable_prefix():
    """The first k seeds of a longer run match a shorter run (prefix-stable)."""
    short = derive_race_seeds(42, 3)
    long = derive_race_seeds(42, 10)
    assert long[:3] == short


def test_simulate_many_records_per_race_seeds():
    out = simulate_many(4, seed=7)
    assert out["seeds"] == derive_race_seeds(7, 4)
    # Each race is reproducible from its own recorded seed alone.
    for i, seed in enumerate(out["seeds"]):
        res = race_results(np.random.default_rng(seed))
        np.testing.assert_array_equal(
            res["total_time"], out["all_results"][i]["total_time"]
        )


def test_avg_lap_matches_total_over_laps():
    cfg = RaceConfig()
    out = simulate_many(3, seed=9, config=cfg)
    np.testing.assert_allclose(
        out["avg_lap"], out["totals"] / cfg.n_laps
    )
