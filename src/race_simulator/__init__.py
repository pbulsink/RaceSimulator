"""Minimal viable product: simulate an F1-style race on a circular track."""

from race_simulator.simulate import (
    RaceConfig,
    Rng,
    derive_race_seeds,
    race_results,
    simulate_many,
    simulate_race,
)

__all__ = [
    "RaceConfig",
    "Rng",
    "derive_race_seeds",
    "race_results",
    "simulate_many",
    "simulate_race",
]
