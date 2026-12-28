"""Smoke tests for the command-line entry point."""

import sys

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


@pytest.mark.parametrize("movie_name", ["race.mp4", "race.gif"])
def test_cli_movie_from_saved_race(monkeypatch, tmp_path, movie_name):
    """Full run with a movie rendered from the most recently saved race.

    The renderer picks MP4 when ffmpeg is available and falls back to GIF
    otherwise; either output is acceptable.
    """
    import race_simulator.movie as movie_mod
    import race_simulator.__main__ as cli_mod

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