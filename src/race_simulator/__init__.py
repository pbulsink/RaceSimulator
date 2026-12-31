"""Minimal viable product: simulate an F1-style race on a circular track."""

from race_simulator.simulate import (
    RaceConfig,
    Rng,
    TrackConfig,
    derive_race_seeds,
    lap_time_to_speed,
    race_results,
    simulate_many,
    simulate_race,
)

__all__ = [
    "RaceConfig",
    "Rng",
    "TrackConfig",
    "derive_race_seeds",
    "lap_time_to_speed",
    "race_results",
    "simulate_many",
    "simulate_race",
]
