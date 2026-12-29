"""Tests for visualization outputs."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from race_simulator.simulate import RaceConfig, simulate_many, simulate_race
from race_simulator.viz import (
    plot_avg_lap_times,
    plot_pit_stops,
    race_lap_times_table,
)


@pytest.fixture(scope="module")
def ensemble():
    return simulate_many(4, seed=7, config=RaceConfig())


def test_plot_avg_lap_times_writes_png(tmp_path, ensemble):
    out = plot_avg_lap_times(ensemble, tmp_path / "avg.png")
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_pit_stops_writes_png(tmp_path, ensemble):
    out = plot_pit_stops(ensemble, tmp_path / "pit.png")
    assert out.exists()
    assert out.stat().st_size > 0


def test_results_table_structure(ensemble):
    single = simulate_race(np.random.default_rng(1))
    table = race_lap_times_table(single)
    assert list(table.columns) == [
        "car", "base_pace_s", "total_time_s", "avg_lap_s",
        "n_pit_stops", "pit_laps", "position",
    ]
    assert len(table) == 22
    assert sorted(table["position"]) == list(range(1, 23))
    # Winner has position 1 and the lowest total time.
    winner = table.iloc[0]
    assert winner["position"] == 1
    assert winner["total_time_s"] == table["total_time_s"].min()


def test_plot_outputs_are_png(tmp_path, ensemble):
    p1 = plot_avg_lap_times(ensemble, tmp_path / "a.png")
    p2 = plot_pit_stops(ensemble, tmp_path / "b.png")
    assert p1.read_bytes()[:4] == b"\x89PNG"
    assert p2.read_bytes()[:4] == b"\x89PNG"
