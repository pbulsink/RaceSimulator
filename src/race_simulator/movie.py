"""Render a movie of cars moving around the circular track."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def render_movie(
    results: dict,
    out_path: str | Path,
    speed: float = 50.0,
    fps: int = 25,
    track_radius: float = 1.0,
    force_format: str | None = None,
) -> Path:
    """Movie of the race: cars around a circle at `speed` x real time.

    Each frame advances race time by ``speed / fps`` seconds. Cars travel
    clockwise starting at the top; the start line is at 12 o'clock.

    The output format follows the ``out_path`` extension (``.mp4`` via
    ffmpeg when available, otherwise ``.gif`` via Pillow). ``force_format``
    overrides this for testing.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lap_times = results["lap_times"]
    n_cars, n_laps = lap_times.shape

    trace = results.get("trace")
    if trace is None:  # Archives from the lap-based engine.
        boundaries = np.column_stack((np.zeros(n_cars), np.cumsum(lap_times, axis=1)))
        lap_numbers = np.arange(n_laps + 1)

    # Playback rate: `speed` simulated seconds per wall-clock second.
    race_seconds_per_frame = speed / fps

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)

    # Track: circle + start/finish line.
    circle = plt.Circle((0, 0), track_radius, fill=False, lw=12, color="#333333")
    ax.add_patch(circle)
    ax.plot([0, 0], [track_radius - 0.18, track_radius + 0.18], lw=4, color="white")
    ax.text(0, 1.15, "START / FINISH", ha="center", fontsize=10)

    race_length = float(trace.t[-1] if trace is not None else boundaries[:, -1].max())
    n_frames = int(np.ceil(race_length / race_seconds_per_frame)) + 1

    car_colors = [plt.cm.tab20(i % 20) for i in range(n_cars)]
    car_artists = [
        ax.scatter([], [], s=60, color=car_colors[i], edgecolors="black",
                   linewidths=0.5, zorder=3)
        for i in range(n_cars)
    ]
    leader_text = ax.text(0, -1.15, "", ha="center", fontsize=10)

    frames_dir = out_path.parent / f"_frames_{out_path.stem}"
    frames_dir.mkdir(parents=True, exist_ok=True)

    for frame in range(n_frames):
        t = min(frame * race_seconds_per_frame, race_length)
        if trace is None:
            progress = np.array([np.interp(t, row, lap_numbers) for row in boundaries])
        else:
            i = trace.t.searchsorted(t, side="right") - 1
            progress = trace.progress[i] + trace.speed[i] * (t - trace.t[i])
        angle = np.pi / 2 - 2 * np.pi * progress
        for car in range(n_cars):
            x, y = track_radius * np.cos(angle[car]), track_radius * np.sin(angle[car])
            car_artists[car].set_offsets(np.array([[x, y]]))

        leader = int(np.argmax(progress))
        if progress[leader] >= n_laps:
            leader = int(np.argmin(results["total_time"]))
        leader_text.set_text(
            f"Race time: {t / 60:.1f} min   Leader: Car {leader + 1:02d}"
        )

        fig.canvas.draw()
        fig.savefig(frames_dir / f"frame_{frame:05d}.png", dpi=100)
        plt.close(fig)

    written = _encode(frames_dir, out_path, fps, force_format=force_format)
    shutil.rmtree(frames_dir, ignore_errors=True)
    return written


def _encode(frames_dir: Path, out_path: Path, fps: int,
            force_format: str | None = None) -> Path:
    """Encode rendered frames into the output file. Returns the path
    actually written (may differ from ``out_path`` on format fallback)."""
    fmt = force_format or out_path.suffix.lower().lstrip(".")
    use_ffmpeg = fmt == "mp4" and _has_ffmpeg()
    if fmt == "mp4" and not use_ffmpeg:
        # PIL cannot write MP4; fall back to an animated GIF next to it.
        out_path = out_path.with_suffix(".gif")
        fmt = "gif"
    if use_ffmpeg:
        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", str(fps),
                "-i", str(frames_dir / "frame_%05d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(out_path),
            ],
            check=True, capture_output=True,
        )
        return out_path
    else:
        from PIL import Image

        frames = sorted(frames_dir.glob("frame_*.png"))
        if not frames:
            raise RuntimeError("No frames were rendered")
        images = [Image.open(f).convert("RGB") for f in frames]
        images[0].save(
            out_path,
            save_all=True,
            append_images=images[1:],
            duration=int(1000 / fps),
            loop=0,
        )
        return out_path
