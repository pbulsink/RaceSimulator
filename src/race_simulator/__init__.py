"""Minimal viable product: simulate an F1-style race on a circular track."""

from race_simulator.simulate import (
    RaceConfig,
    Rng,
    derive_race_seeds,
    race_results,
    simulate_many,
    simulate_race,
)
from race_simulator.teams import Team, make_teams, team_of

__all__ = [
    "RaceConfig",
    "Rng",
    "Team",
    "derive_race_seeds",
    "make_teams",
    "race_results",
    "simulate_many",
    "simulate_race",
    "team_of",
]
