"""Core race simulation.

MVP model (see docs/simulation-model.md for the full description):

- Each car draws a fixed base pace ~ Normal(100 s, 2 s) once per race.
- Every lap adds a small timing jitter ~ Normal(0, 0.5 s).
- Tires last at most ``max_tire_laps``; a pit stop adds ``pit_cost_seconds``
  to that lap's time. With 60 laps and a 25-lap limit every car makes
  exactly 2 stops (3 stints), with stint lengths in [10, 25].
- Pit laps per stint are drawn uniformly within the legal windows.
- Cars pass each other freely (no overtaking/following delays yet).

All randomness comes from a single RNG stream consumed in a fixed, documented
order (see the ``Rng`` class and docs/simulation-model.md). The order is part
of the reproducibility contract: a given seed always produces the same race,
and changing the order of draws must be a deliberate, visible diff.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from race_simulator.teams import Team, make_teams, team_of


@dataclass(frozen=True)
class TrackConfig:
    """Physical description of the track (issue #13).

    ``lap_length_m`` is the distance of one lap; ``n_segments`` is the
    number of segments the track is divided into (one for the MVP;
    segments exist so that DRS zones (#5) and blocking (#3) can later be
    segment-local).

    In the MVP, lap *time* remains the primary quantity: the engine does
    not invert the model so that lap time is derived from car speed
    (that inversion is the territory of the #8 engine rewrite). The track
    length exists so per-distance rates can be converted, e.g.
    ``speed_mps = lap_length_m / lap_time_seconds``.
    """

    lap_length_m: float = 5000.0  # ~5 km: a middle-of-the-road circuit
    n_segments: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(self.lap_length_m) or self.lap_length_m <= 0:
            raise ValueError(
                f"lap_length_m must be a positive finite number, "
                f"got {self.lap_length_m}"
            )
        if not math.isfinite(self.n_segments) or self.n_segments < 1:
            raise ValueError(f"n_segments must be at least 1, got {self.n_segments}")


@dataclass(frozen=True)
class RaceConfig:
    n_cars: int = 22
    n_laps: int = 60
    base_mean_seconds: float = 100.0
    base_sd_seconds: float = 2.0
    lap_jitter_sd_seconds: float = 0.5
    max_tire_laps: int = 25
    pit_cost_seconds: float = 20.0
    n_teams: int = 11
    track: TrackConfig = field(default_factory=TrackConfig)

    # Cached partition (see __post_init__): the config is frozen, so the
    # team grouping is fixed for its lifetime and must not be rebuilt on
    # every access of .teams / .team_of (the "quick link", issue #11).
    # Set via object.__setattr__ below (a frozen dataclass blocks plain
    # assignment); not dataclass fields.

    def __post_init__(self) -> None:
        if self.n_teams < 1:
            raise ValueError(f"n_teams must be >= 1, got {self.n_teams}")
        if self.n_cars < 0:
            raise ValueError(f"n_cars must be >= 0, got {self.n_cars}")
        # Cache the partition once: the config is frozen, so the grouping is
        # fixed for its lifetime, and the "quick link" (issue #11) must not
        # rebuild it on every access.
        teams = make_teams(self.n_cars, self.n_teams)
        object.__setattr__(self, "_teams", teams)
        object.__setattr__(self, "_team_of", team_of(teams))

    @property
    def teams(self) -> list[Team]:
        """The teams of this config: ``n_teams`` teams partitioning all cars."""
        return self._teams  # type: ignore[attr-defined]

    @property
    def team_of(self) -> np.ndarray:
        """Derived car-index -> team-id array (see
        :func:`race_simulator.teams.team_of`)."""
        return self._team_of  # type: ignore[attr-defined]


def lap_time_to_speed(lap_time_seconds: float, track: TrackConfig) -> float:
    """Average speed over one lap, in metres per second.

    ``speed_mps = lap_length_m / lap_time_seconds`` — the conversion that
    lets per-distance rates (fuel burn per km, #1; DRS zones as track
    segments, #5) be expressed physically.
    """
    if not math.isfinite(lap_time_seconds) or lap_time_seconds <= 0:
        raise ValueError(
            f"lap_time_seconds must be a positive finite number, "
            f"got {lap_time_seconds}"
        )
    return track.lap_length_m / lap_time_seconds


def n_stints(n_laps: int, max_tire_laps: int) -> int:
    """Minimum number of stints needed to cover the race distance."""
    return int(np.ceil(n_laps / max_tire_laps))


class Rng:
    """Thin wrapper naming each RNG draw stream of the simulation.

    All randomness in the simulation flows through a single
    :class:`numpy.random.Generator`, and each method below owns exactly one
    draw site. The *order* in which these methods are called during
    :func:`simulate_race` is the documented draw-order contract:

    1. :meth:`base_pace` — once per race, one draw for all cars.
    2. :func:`pit_laps` — once per car, in car order (rejection sampling, so
       the number of draws varies with the seed).
    3. :meth:`jitter` — once per lap, in lap order.

    The wrapper is deliberately thin: it does not abstract strategies or
    cache anything, it just makes the contract reviewable in the diff instead
    of inferred from reading the simulation code.
    """

    def __init__(self, generator: np.random.Generator) -> None:
        self._rng = generator

    def base_pace(self, config: RaceConfig) -> np.ndarray:
        """One draw of the base pace for all cars: Normal(mean, sd, size=n)."""
        return self._rng.normal(
            config.base_mean_seconds, config.base_sd_seconds, size=config.n_cars
        )

    def jitter(self, config: RaceConfig) -> np.ndarray:
        """Per-lap timing jitter for all cars: Normal(0, jitter_sd, size=n)."""
        return self._rng.normal(0.0, config.lap_jitter_sd_seconds, size=config.n_cars)


def pit_laps(rng: Rng, n_laps: int, config: RaceConfig) -> np.ndarray:
    """Random pit strategy for one car: the lap on which it pits each stint.

    Stint lengths must each be at most `max_tire_laps` and sum exactly to
    `n_laps`. With 60 laps and a 25-lap limit, that means 3 stints (2 stops),
    with every stint in [n_laps - 2*max, max] = [10, 25]. We sample stint 1
    uniformly, then stint 2 within the window that keeps stint 3 legal.

    This uses rejection sampling, so the number of draws consumed depends on
    the seed, not on anything structural — see the draw-order contract on
    :class:`Rng`.
    """
    max_laps = config.max_tire_laps
    stints_wanted = n_stints(n_laps, max_laps)
    lo_stint = max(1, n_laps - (stints_wanted - 1) * max_laps)  # 10

    while True:
        stints = []
        remaining = n_laps
        feasible = True
        for i in range(stints_wanted - 1):
            left = stints_wanted - i - 1
            lo = max(lo_stint, remaining - left * max_laps)
            hi = min(max_laps, remaining - left * lo_stint)
            if lo > hi:
                feasible = False
                break
            s = int(rng._rng.integers(lo, hi + 1))
            stints.append(s)
            remaining -= s
        if feasible:
            stints.append(remaining)
            return np.cumsum(stints[:-1])  # pit laps only, final stint excluded


def race_results(
    rng: Rng | np.random.Generator,
    config: RaceConfig = RaceConfig(),
    seed: int | None = None,
) -> dict:
    """Simulate a single race.

    Thin wrapper around :func:`simulate_race` that records the ``seed`` used,
    so callers (e.g. the persistence layer) can tag saved races.
    """
    results = simulate_race(rng, config)
    if seed is not None:
        results["seed"] = seed
    return results


def simulate_race(
    rng: Rng | np.random.Generator, config: RaceConfig = RaceConfig()
) -> dict:
    """Simulate a single race. Returns a dict of arrays indexed by car,
    plus the per-lap lap-time matrix.

    Draws from the RNG in the fixed order documented on :class:`Rng`:
    base paces for all cars, then per-car pit strategies, then per-lap
    jitter. A bare :class:`numpy.random.Generator` is accepted for
    convenience and wrapped automatically.
    """
    if not isinstance(rng, Rng):
        rng = Rng(rng)
    n = config.n_cars
    laps = config.n_laps

    base_pace = rng.base_pace(config)
    total_time = np.zeros(n)
    lap_times = np.full((n, laps), np.nan)

    # Per-car random pit strategies.
    pit_strategies = [pit_laps(rng, laps, config) for _ in range(n)]

    for lap_index in range(laps):
        lap = lap_index + 1
        jitter = rng.jitter(config)
        lap_time = base_pace + jitter

        for car in range(n):
            if lap in pit_strategies[car]:
                lap_time[car] += config.pit_cost_seconds

        total_time += lap_time
        lap_times[:, lap_index] = lap_time

    return {
        "base_pace": base_pace,
        "total_time": total_time,
        "lap_times": lap_times,
        "pit_strategies": pit_strategies,
        "positions": np.argsort(np.argsort(total_time)),  # 0 = winner
        # Team grouping (issue #11): the derived car->team array and the team
        # objects live on the state so #6/#2/#7 don't recompute them per call.
        "team_of": config.team_of,
        "teams": config.teams,
    }


def derive_race_seeds(seed: int, n_races: int) -> list[int]:
    """Deterministically derive the per-race seeds of an ensemble of
    ``n_races`` races started from ``seed``.

    Every race gets its own independent RNG stream, so any single race is
    reproducible from its recorded seed alone.
    """
    children = np.random.SeedSequence(seed).spawn(n_races)
    return [int(c.generate_state(1, dtype=np.uint64)[0]) for c in children]


def simulate_many(
    n_races: int, seed: int = 42, config: RaceConfig = RaceConfig()
) -> dict:
    """Simulate `n_races` races. Returns aggregate arrays across races.

    Each race is drawn from its own RNG stream seeded via
    :func:`derive_race_seeds`, and the per-race seeds are recorded under the
    ``"seeds"`` key. The last simulated race is included under the ``"result"``
    key, and all pit strategies under ``"all_pit_strategies"``, so callers can
    plot details of the ensemble (e.g. the movie source race or pit histograms).
    """
    totals = np.full((n_races, config.n_cars), np.nan)
    avg_lap = np.full((n_races, config.n_cars), np.nan)
    stops = np.full((n_races, config.n_cars), np.nan)
    positions = np.full((n_races, config.n_cars), np.nan)
    all_results: list[dict] = []
    all_pit_strategies: list[list[np.ndarray]] = []
    seeds = derive_race_seeds(seed, n_races)

    for r in range(n_races):
        rng = np.random.default_rng(seeds[r])
        res = simulate_race(rng, config)
        all_results.append(res)
        all_pit_strategies.append(res["pit_strategies"])
        totals[r] = res["total_time"]
        avg_lap[r] = res["total_time"] / config.n_laps
        positions[r] = res["positions"]
        stops[r] = [len(s) for s in res["pit_strategies"]]

    return {
        "totals": totals,
        "avg_lap": avg_lap,
        "stops": stops,
        "positions": positions,
        "all_results": all_results,  # every simulated race, for saving/movie
        "result": all_results[-1],  # the last simulated race, for detailed plots
        "all_pit_strategies": all_pit_strategies,
        "seeds": seeds,  # per-race RNG seeds, for reproducible saves
    }
