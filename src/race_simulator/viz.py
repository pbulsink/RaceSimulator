"""Visualizations for the race simulation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_avg_lap_times(results: dict, out_path: str | Path, top: int = 10) -> Path:
    """Average lap time per car, averaged across all simulated races."""
    avg = np.nanmean(results["avg_lap"], axis=0)
    order = np.argsort(avg)
    cars = np.arange(avg.size)[order]
    values = avg[order]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(cars)))
    ax.barh([f"Car {c + 1:02d}" for c in cars], values, color=colors)
    ax.set_xlabel("Average lap time (s)")
    ax.set_title("Average lap time per car (mean across races)")
    ax.axvline(np.nanmean(avg), color="black", linestyle="--", linewidth=1,
               label=f"Overall mean = {np.nanmean(avg):.1f} s")
    ax.legend(loc="lower right")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return Path(out_path)


def plot_pit_stops(results: dict, out_path: str | Path) -> Path:
    """Distribution of pit laps across all simulated races, per car."""
    # stops[r, car] is the number of stops; recover lap numbers from the
    # per-race strategies recorded during the run.
    strategies = results["all_pit_strategies"]  # list of length n_races
    fig, ax = plt.subplots(figsize=(10, 6))
    bins: list[float] = list(np.arange(0, 61, 1))
    for car_idx in range(results["avg_lap"].shape[1]):
        all_laps = [s[car_idx] for s in strategies]
        flat = [lap for laps in all_laps for lap in laps]
        ax.hist(flat, bins=bins, histtype="step", lw=1.2,
                label=f"Car {car_idx + 1:02d}")
    ax.set_xlabel("Lap number of pit stop")
    ax.set_ylabel("Count")
    ax.set_title("Pit stop strategy distribution (all simulated races)")
    ax.legend(fontsize=7, ncol=6)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return Path(out_path)


def race_lap_times_table(results: dict) -> pd.DataFrame:
    """Per-car summary of a single race: base pace, stops, total time."""
    n = results["total_time"].size
    trace = results.get("trace")
    distance = (
        trace.progress[-1] if trace is not None else results["lap_times"].shape[1]
    )
    df = pd.DataFrame(
        {
            "car": [f"Car {i + 1:02d}" for i in range(n)],
            "base_pace_s": results["base_pace"],
            "total_time_s": results["total_time"],
            "avg_lap_s": results["total_time"] / distance,
            "n_pit_stops": [len(s) for s in results["pit_strategies"]],
            "pit_laps": [", ".join(map(str, s)) for s in results["pit_strategies"]],
            "position": results["positions"] + 1,
        }
    )
    return df.sort_values("position").reset_index(drop=True)
