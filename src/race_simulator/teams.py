"""Team grouping for the simulation (issue #11).

A :class:`Team` owns a set of car indices. Teams are the foundation for the
double-stack pit rule (#6) and team-based tyre strategy (#2, #7).

The car<->team link is bidirectional and O(1):

- ``Team.cars`` maps a team to its car indices (team -> cars).
- :func:`team_of` maps a car index to its team id (car -> team).

Team facts (per-team state added in later issues) will hang off the
:class:`Team` object, so the car partition is the stable identity a team
carries: cars are assigned in contiguous blocks, ``car -> car // cars_per_team``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Team:
    """One team and the car indices it owns.

    ``cars`` is a tuple of *distinct* car indices. Team facts (e.g. a shared
    tyre allocation, an aggressive-strategy flag) will be added to this object
    in later work, so the car assignment is the stable identity a team carries.
    """

    name: str
    cars: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(set(self.cars)) != len(self.cars):
            raise ValueError(
                f"team {self.name!r} lists a car more than once: {self.cars}"
            )
        if any(car < 0 for car in self.cars):
            raise ValueError(
                f"team {self.name!r} has a negative car index: {self.cars}"
            )


def make_teams(n_cars: int, n_teams: int) -> list[Team]:
    """Partition ``n_cars`` cars into ``n_teams`` teams in contiguous blocks.

    Car ``i`` joins team ``i // cars_per_team`` (the same grouping as the
    #6 double-stack stopgap). When ``n_cars`` is not divisible by ``n_teams``
    the first ``n_cars % n_teams`` teams get one extra car, so team sizes
    differ by at most one. With the default 22 cars and 11 teams every team
    gets exactly 2 (team ``t`` owns cars ``2t`` and ``2t + 1``).
    """
    if n_teams < 1:
        raise ValueError(f"n_teams must be >= 1, got {n_teams}")
    if n_cars < 0:
        raise ValueError(f"n_cars must be >= 0, got {n_cars}")
    base = n_cars // n_teams
    remainder = n_cars % n_teams
    teams: list[Team] = []
    next_car = 0
    for team_id in range(n_teams):
        count = base + (1 if team_id < remainder else 0)
        cars = tuple(range(next_car, next_car + count))
        next_car += count
        teams.append(Team(name=f"Team {team_id}", cars=cars))
    return teams


def team_of(teams: list[Team]) -> np.ndarray:
    """Derived car-index -> team-id mapping.

    Returns an integer array ``team_of`` of length ``n_cars`` such that
    ``team_of[car]`` is the id of the team owning ``car``. This is the fast
    lookup the double-stack rule (#6) and any per-team strategy uses, and it
    is the exact inverse of ``Team.cars``.

    Raises
    -----
    ValueError
        If a car index is owned by more than one team, or a car index in
        ``[0, n_cars)`` is owned by no team (a gap in the partition).
    """
    all_cars = [car for team in teams for car in team.cars]
    if not all_cars:
        return np.zeros(0, dtype=np.int64)
    n_cars = max(all_cars) + 1
    team_of_arr = np.full(n_cars, -1, dtype=np.int64)
    for team_id, team in enumerate(teams):
        for car in team.cars:
            if car < 0 or car >= n_cars:
                raise ValueError(f"car {car} outside [0, {n_cars})")
            if team_of_arr[car] != -1:
                raise ValueError(f"car {car} is assigned to more than one team")
            team_of_arr[car] = team_id
    missing = np.where(team_of_arr == -1)[0]
    if missing.size:
        raise ValueError(f"cars {missing.tolist()} are not assigned to any team")
    return team_of_arr
