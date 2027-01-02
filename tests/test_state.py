import numpy as np
import pytest

from race_simulator.simulate import RaceConfig, simulate_race
from race_simulator.state import RaceState


@pytest.mark.parametrize("dt", [0.5, 1.0, 100.0])
def test_trace_explains_race(dt):
    cfg = RaceConfig(n_laps=4, n_cars=3, max_tire_laps=2, dt=dt)
    result = simulate_race(np.random.default_rng(42), cfg)
    trace = result["trace"]
    assert trace.t[0] == 0
    assert np.all(np.diff(trace.t) > 0)
    assert np.diff(trace.t).max() <= dt + 1e-10
    assert np.all(np.diff(trace.progress, axis=0) >= 0)
    np.testing.assert_array_equal(trace.progress[-1], np.full(cfg.n_cars, cfg.n_laps))
    np.testing.assert_allclose(
        trace.speed[:-1] * np.diff(trace.t)[:, None],
        np.diff(trace.progress, axis=0),
        atol=1e-10,
    )
    events = result["events"]
    assert [e.time for e in events] == sorted(e.time for e in events)
    for car in range(cfg.n_cars):
        crossings = trace.t[np.searchsorted(trace.progress[:, car], [1, 2, 3, 4])]
        np.testing.assert_allclose(
            np.diff(crossings, prepend=0), result["lap_times"][car]
        )
        np.testing.assert_allclose(
            crossings,
            [e.time for e in events if e.kind == "LapCompleted" and e.car == car],
        )
        entry, exit_ = [e for e in events if e.car == car and e.kind.startswith("Pit")]
        assert exit_.time - entry.time == pytest.approx(cfg.pit_cost_seconds)
        assert trace.speed[np.searchsorted(trace.t, entry.time), car] == 0

    ranks = np.arange(cfg.n_cars)
    for e in events:
        if e.kind == "Pass":
            ranks[e.car] -= 1
            ranks[e.other] += 1
    np.testing.assert_array_equal(ranks, result["positions"])


@pytest.mark.parametrize("dt", [0, -1, np.inf, np.nan])
def test_invalid_dt(dt):
    with pytest.raises(ValueError, match="dt"):
        RaceConfig(dt=dt)


def test_slower_follower_only_passes_when_leader_stops():
    state = RaceState(
        np.array([[8.0, 10.0], [8.0, 10.0]]),
        [np.array([1]), np.array([], dtype=int)],
        pit_cost=5.0,
    )
    assert not state.tick(4.0)
    np.testing.assert_array_equal(state.cars.position, [0, 1])
    assert state.cars.gap_ahead[1] == pytest.approx(1.0)
    events = state.tick(6.0)
    (passed,) = [e for e in events if e.kind == "Pass"]
    assert (passed.car, passed.other, passed.time) == (1, 0, pytest.approx(9.9))
    assert state.cars.in_pit[0]
    np.testing.assert_array_equal(state.cars.position, [1, 0])
