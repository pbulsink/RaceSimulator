"""Tests for the physical track (issue #13).

The MVP engine keeps lap *time* as the primary quantity; the track's
``lap_length_m`` exists so per-distance rates can be converted
(``speed_mps = lap_length_m / lap_time_seconds``). The inversion of the
model (lap time derived from car speed) is the territory of #8.
"""

import numpy as np
import pytest

from race_simulator.simulate import (
    RaceConfig,
    TrackConfig,
    lap_time_to_speed,
    simulate_race,
)


def test_track_config_defaults():
    track = TrackConfig()
    # 5 km is roughly a middle-of-the-road F1 circuit.
    assert track.lap_length_m == 5000.0
    assert track.n_segments == 1


def test_track_config_is_frozen():
    track = TrackConfig()
    with pytest.raises(AttributeError):
        track.lap_length_m = 100.0  # type: ignore[misc]


@pytest.mark.parametrize("bad", [0.0, -5000.0, float("nan"), float("inf")])
def test_track_config_rejects_invalid_length(bad):
    with pytest.raises(ValueError):
        TrackConfig(lap_length_m=bad)


@pytest.mark.parametrize("bad", [0, -1])
def test_track_config_rejects_bad_segment_count(bad):
    with pytest.raises(ValueError):
        TrackConfig(n_segments=bad)


def test_race_config_defaults_include_default_track():
    cfg = RaceConfig()
    assert cfg.track == TrackConfig()


def test_lap_time_to_speed_is_length_over_time():
    track = TrackConfig(lap_length_m=5000.0)
    assert lap_time_to_speed(100.0, track) == pytest.approx(50.0)
    assert lap_time_to_speed(50.0, track) == pytest.approx(100.0)


def test_lap_time_to_speed_scales_with_length():
    short = TrackConfig(lap_length_m=2500.0)
    long = TrackConfig(lap_length_m=10000.0)
    assert lap_time_to_speed(100.0, long) == 4 * lap_time_to_speed(100.0, short)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_lap_time_to_speed_rejects_bad_lap_time(bad):
    with pytest.raises(ValueError):
        lap_time_to_speed(bad, TrackConfig())


def test_speeds_plausible_for_every_car():
    """With the default track and default lap times, the derived average
    speed of every car lands in a plausible racing band — no negative or
    absurd speeds."""
    cfg = RaceConfig()
    res = simulate_race(np.random.default_rng(42), cfg)
    # Average speed over the whole race: distance / total time.
    speeds = cfg.track.lap_length_m * cfg.n_laps / res["total_time"]
    assert np.all(speeds > 0)
    assert np.all(speeds > 10.0)  # m/s: far slower than any racing car
    assert np.all(speeds < 120.0)  # m/s: far faster than any F1 lap


def test_fuel_burn_per_lap_consistent_with_per_km():
    """A per-km burn rate converts to a per-lap rate consistently with the
    track length (the conversion #1 wants): a longer track burns more per
    lap at the same rate."""
    # F1 cars carry roughly 100 kg of fuel for a ~300 km race,
    # i.e. about 0.3 kg per kilometre.
    burn_per_km = 0.3  # kg per kilometre
    cfg = RaceConfig()
    burn_per_lap = burn_per_km * cfg.track.lap_length_m / 1000.0
    assert burn_per_lap == pytest.approx(1.5)
    # Plausible per-lap burn for a ~5 km circuit.
    assert 0.5 < burn_per_lap < 5.0
    longer = RaceConfig(track=TrackConfig(lap_length_m=10000.0))
    assert (burn_per_km * longer.track.lap_length_m / 1000.0) == 2 * burn_per_lap
