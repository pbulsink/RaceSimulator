"""Smoke tests for the command-line entry point."""

import sys

import numpy as np
import pytest

from race_simulator.__main__ import main


@pytest.fixture
def cli_args(monkeypatch, tmp_path):
    args = [
        "race-simulate",
        "--n-races", "3",
        "--no-movie",
        "--output-dir", str(tmp_path / "out"),
        "--seed", "1",
    ]
    monkeypatch.setattr(sys, "argv", args)
    return args


def test_cli_runs_without_movie(cli_args, tmp_path):
    main()
    out = tmp_path / "out"
    assert (out / "race_results.csv").exists()
    assert (out / "avg_lap_times.png").exists()
    assert (out / "pit_stops.png").exists()
    # Races are saved by default.
    assert len(list((out / "races").glob("race_*.npz"))) == 3


def test_cli_no_save(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "race-simulate", "--n-races", "2", "--no-movie",
            "--no-save", "--output-dir", str(tmp_path / "out2"),
        ],
    )
    main()
    assert not (tmp_path / "out2" / "races").exists()
    assert (tmp_path / "out2" / "race_results.csv").exists()


def _race_totals_from_csv(csv_path):
    import pandas as pd

    df = pd.read_csv(csv_path)
    return df.sort_values("position")["total_time_s"].to_numpy()


def _totals_by_car(results):
    """Per-car total times ordered by finishing position (car index 0..n-1),
    comparable against the position-sorted CSV."""
    order = np.argsort(results["positions"])
    return results["total_time"][order]


def test_cli_csv_race_matches_last_ensemble_race(cli_args, tmp_path):
    """The CSV describes the last ensemble race exactly; the race is no
    longer simulated a second time from a duplicate RNG stream."""
    from race_simulator.simulate import simulate_many

    main()
    out = tmp_path / "out"

    ensemble = simulate_many(3, seed=1)
    csv_totals = _race_totals_from_csv(out / "race_results.csv")
    np.testing.assert_array_equal(csv_totals, _totals_by_car(ensemble["result"]))


def test_cli_saved_races_reproducible_from_recorded_seed(cli_args, tmp_path):
    """Each saved .npz records the true per-race seed, and re-simulating
    from that seed reproduces the saved race exactly."""
    from race_simulator.persistence import find_races, load_race
    from race_simulator.simulate import race_results

    main()
    out = tmp_path / "out"

    races = find_races(out / "races")
    assert len(races) == 3
    for path in races:
        loaded = load_race(path)
        reproduced = race_results(np.random.default_rng(loaded["seed"]))
        np.testing.assert_array_equal(
            reproduced["total_time"], loaded["total_time"],
            err_msg=f"{path.name} is not reproducible from its recorded seed",
        )


def test_cli_race_seed_decoupled_from_ensemble_seed(monkeypatch, tmp_path):
    """With --race-seed different from --seed, the CSV race differs from
    every ensemble race, and is reproducible from --race-seed alone."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "race-simulate", "--n-races", "3", "--no-movie", "--no-save",
            "--output-dir", str(tmp_path / "out4"),
            "--seed", "1", "--race-seed", "2",
        ],
    )
    main()
    out = tmp_path / "out4"

    from race_simulator.simulate import race_results, simulate_many

    ensemble = simulate_many(3, seed=1)
    csv_totals = _race_totals_from_csv(out / "race_results.csv")
    assert not any(
        np.array_equal(csv_totals, _totals_by_car(r)) for r in ensemble["all_results"]
    )

    reproduced = race_results(np.random.default_rng(2))
    np.testing.assert_array_equal(csv_totals, _totals_by_car(reproduced))


def test_cli_saved_race_filenames_use_index(monkeypatch, tmp_path):
    """Filenames no longer claim the ensemble seed; the true seed is
    recorded inside the file."""
    from race_simulator.persistence import find_races, load_race

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "race-simulate", "--n-races", "2", "--no-movie",
            "--output-dir", str(tmp_path / "out5"),
            "--seed", "42",
        ],
    )
    main()
    races = find_races(tmp_path / "out5" / "races")
    assert [p.name for p in races] == ["race_0000.npz", "race_0001.npz"]
    seeds = [load_race(p)["seed"] for p in races]
    assert len(set(seeds)) == 2  # distinct per-race seeds, not all 42


@pytest.mark.parametrize("movie_name", ["race.mp4", "race.gif"])
def test_cli_movie_from_saved_race(monkeypatch, tmp_path, movie_name):
    """Full run with a movie rendered from the most recently saved race.

    The renderer picks MP4 when ffmpeg is available and falls back to GIF
    otherwise; either output is acceptable.
    """
    import race_simulator.__main__ as cli_mod
    import race_simulator.movie as movie_mod

    use_mp4 = movie_name == "race.mp4"
    monkeypatch.setattr(movie_mod, "_has_ffmpeg", lambda: use_mp4)
    monkeypatch.setattr(cli_mod, "_has_ffmpeg", lambda: use_mp4)

    if use_mp4:
        # Fake ffmpeg so no real encoder is required.
        from pathlib import Path

        def fake_run(args, **kwargs):
            Path(args[-1]).write_bytes(b"fake mp4")

        monkeypatch.setattr(movie_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "race-simulate", "--n-races", "2",
            "--output-dir", str(tmp_path / "out3"),
            "--speed", "5000",  # keep the movie tiny
        ],
    )
    main()
    assert (tmp_path / "out3" / movie_name).exists()
