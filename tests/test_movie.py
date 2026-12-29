"""Tests for the movie renderer (frame generation; encoding is exercised
with a fake ffmpeg so the suite does not require ffmpeg to be installed)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from race_simulator.movie import render_movie
from race_simulator.simulate import RaceConfig, simulate_race


@pytest.fixture(scope="module")
def small_race():
    """A tiny race (3 cars, 5 laps) to keep frame rendering fast."""
    cfg = RaceConfig(n_cars=3, n_laps=5)
    return simulate_race(np.random.default_rng(0), cfg)


def test_render_movie_produces_gif(tmp_path, small_race):
    """Without ffmpeg (or when forced), the renderer produces a GIF."""
    out = render_movie(
        small_race,
        tmp_path / "race.gif",
        speed=500.0,  # fast playback -> few frames
        fps=5,
        force_format="gif",
    )
    assert out.exists()
    assert out.stat().st_size > 0
    assert out.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    # Frames directory is cleaned up.
    assert not (tmp_path / "_frames_race").exists()


def test_render_movie_mp4_requires_ffmpeg(tmp_path, small_race, monkeypatch):
    """An .mp4 target with ffmpeg available produces an MP4."""
    monkeypatch.setattr("race_simulator.movie._has_ffmpeg", lambda: True)

    calls = []

    class FakeRun:
        @staticmethod
        def run(*args, **kwargs):
            calls.append(args[0])
            # Simulate ffmpeg producing the output file.
            Path(args[0][-1]).write_bytes(b"fake mp4")

    monkeypatch.setattr("race_simulator.movie.subprocess.run", FakeRun.run)
    out = render_movie(
        small_race,
        tmp_path / "race.mp4",
        speed=500.0,
        fps=5,
    )
    assert out.exists()
    assert calls and calls[0][0] == "ffmpeg"
    assert (tmp_path / "race.mp4").read_bytes() == b"fake mp4"


def test_render_movie_mp4_falls_back_to_gif(tmp_path, small_race, monkeypatch):
    """An .mp4 target without ffmpeg falls back to an animated GIF."""
    monkeypatch.setattr("race_simulator.movie._has_ffmpeg", lambda: False)
    out = render_movie(
        small_race,
        tmp_path / "race.mp4",
        speed=500.0,
        fps=5,
    )
    assert out.exists()
    assert out.name == "race.gif"
    assert out.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    assert not (tmp_path / "race.mp4").exists()


def test_car_positions_stay_on_track():
    """Spot-check the lap-boundary lookup logic used for car positions."""
    cfg = RaceConfig(n_cars=3, n_laps=5)
    race = simulate_race(np.random.default_rng(0), cfg)
    lap_times = race["lap_times"]
    cumulative = np.cumsum(lap_times, axis=1)
    boundaries = np.hstack([np.zeros((lap_times.shape[0], 1)), cumulative])
    t_end = float(cumulative[:, -1].max())  # end of race
    for car in range(lap_times.shape[0]):
        laps_done = int(np.searchsorted(boundaries[car], t_end, side="right")) - 1
        # At the exact end of the race the lookup may report the final (or
        # one-past-final) boundary; the renderer clamps it.
        assert 0 <= laps_done <= lap_times.shape[1]
