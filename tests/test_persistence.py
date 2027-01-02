"""Tests for race persistence (save/load/lookup)."""

import numpy as np
import pytest

from race_simulator.persistence import (
    find_races,
    latest_race,
    load_race,
    resolve_race_choice,
    save_race,
)
from race_simulator.simulate import RaceConfig, TrackConfig, simulate_race


@pytest.fixture
def two_races(tmp_path):
    rng = np.random.default_rng(42)
    cfg = RaceConfig()
    results = [simulate_race(rng, cfg) for _ in range(2)]
    for i, res in enumerate(results):
        save_race(tmp_path, seed=42, index=i, results=res, config=cfg)
    return tmp_path, results


def test_save_creates_npz_and_index(two_races):
    directory, _ = two_races
    races = find_races(directory)
    assert len(races) == 2
    assert (directory / "index.json").exists()


def test_round_trip_preserves_data(two_races):
    directory, results = two_races
    for i, res in enumerate(results):
        loaded = load_race(find_races(directory)[i])
        np.testing.assert_allclose(loaded["lap_times"], res["lap_times"])
        np.testing.assert_allclose(loaded["total_time"], res["total_time"])
        np.testing.assert_allclose(loaded["base_pace"], res["base_pace"])
        np.testing.assert_array_equal(loaded["positions"], res["positions"])
        for field in ("t", "progress", "speed", "gap_ahead"):
            np.testing.assert_array_equal(
                getattr(loaded["trace"], field), getattr(res["trace"], field)
            )
        assert loaded["events"] == res["events"]
        for car in range(len(res["pit_strategies"])):
            np.testing.assert_array_equal(
                loaded["pit_strategies"][car], res["pit_strategies"][car]
            )


def test_round_trip_preserves_config(two_races):
    directory, _ = two_races
    loaded = load_race(find_races(directory)[0])
    assert loaded["config"] == RaceConfig()


def test_legacy_archive_movie(tmp_path):
    from race_simulator.movie import render_movie

    path = tmp_path / "legacy.npz"
    np.savez(path, config='{"n_cars":1,"n_laps":1}', base_pace=[10.],
             lap_times=[[10.]], total_time=[10.], positions=[0], pit_strategy=[[]],
             seed=1, race_index=0)
    race = load_race(path)
    assert "trace" not in race
    assert render_movie(race, tmp_path / "legacy.gif", speed=1000).is_file()


def test_load_race_exposes_team_state(two_races):
    """Loaded races carry the same team state as ``simulate_race`` (issue
    #11), so consumers of ``state["team_of"]``/``state["teams"]`` work on
    saved races too — the state shape must not depend on the load path."""
    directory, _ = two_races
    cfg = RaceConfig()
    loaded = load_race(find_races(directory)[0])
    np.testing.assert_array_equal(loaded["team_of"], cfg.team_of)
    assert loaded["teams"] == cfg.teams


def test_round_trip_preserves_custom_track(tmp_path):
    """The nested TrackConfig must survive a save/load round trip as a
    TrackConfig, not a plain dict."""
    cfg = RaceConfig(track=TrackConfig(lap_length_m=7000.0, n_segments=2))
    res = simulate_race(np.random.default_rng(1), cfg)
    path = save_race(tmp_path, seed=1, index=0, results=res, config=cfg)
    loaded = load_race(path)
    assert loaded["config"] == cfg
    assert isinstance(loaded["config"].track, TrackConfig)


def test_round_trip_with_custom_track_and_n_teams(tmp_path):
    """A config with *both* a custom track and a non-default n_teams must
    survive the round trip with the full state shape: the nested
    TrackConfig is reconstructed AND the team state is derived from the same
    config object (issue #11 + #13 interaction)."""
    cfg = RaceConfig(
        n_cars=6,
        n_teams=3,
        track=TrackConfig(lap_length_m=7000.0, n_segments=2),
    )
    res = simulate_race(np.random.default_rng(1), cfg)
    path = save_race(tmp_path, seed=1, index=0, results=res, config=cfg)
    loaded = load_race(path)
    # The config round-trips with the track as a TrackConfig.
    assert loaded["config"] == cfg
    assert isinstance(loaded["config"].track, TrackConfig)
    # The team state is derived from the loaded config and matches.
    np.testing.assert_array_equal(loaded["team_of"], cfg.team_of)
    assert loaded["teams"] == cfg.teams
    # Contiguous blocks: team t owns cars 2t, 2t+1.
    assert [t.cars for t in loaded["teams"]] == [(0, 1), (2, 3), (4, 5)]


def test_find_races_sorted(two_races):
    directory, _ = two_races
    races = find_races(directory)
    assert races[0].name < races[1].name


def test_latest_race(two_races):
    directory, _ = two_races
    latest = latest_race(directory)
    assert latest is not None
    assert latest.name == "race_0001.npz"


def test_latest_race_empty_dir(tmp_path):
    assert latest_race(tmp_path) is None
    assert find_races(tmp_path) == []


def test_resolve_none_picks_latest(two_races):
    directory, _ = two_races
    assert resolve_race_choice(directory, None).name == "race_0001.npz"


def test_resolve_none_raises_when_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_race_choice(tmp_path, None)


def test_resolve_by_index(two_races):
    directory, _ = two_races
    assert resolve_race_choice(directory, 0).name == "race_0000.npz"
    assert resolve_race_choice(directory, 1).name == "race_0001.npz"


def test_resolve_by_index_missing(tmp_path):
    with pytest.raises(KeyError):
        resolve_race_choice(tmp_path, 5)


def test_resolve_by_filename(two_races):
    directory, _ = two_races
    assert resolve_race_choice(directory, "race_0000.npz").name == ("race_0000.npz")


def test_resolve_by_absolute_path(two_races):
    directory, _ = two_races
    path = directory / "race_0001.npz"
    assert resolve_race_choice(directory, str(path)) == path


def test_resolve_missing_filename(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_race_choice(tmp_path, "nope.npz")
