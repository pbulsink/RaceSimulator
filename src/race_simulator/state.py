"""Live race state, ordered events, and time-major telemetry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class RaceEvent:
    kind: Literal["LapCompleted", "Pass", "PitEntry", "PitExit", "AidGranted"]
    time: float
    car: int
    lap: int
    other: int | None = None  # passed car


@dataclass(frozen=True)
class RaceTrace:
    """Samples at tick and phase boundaries; speed is outgoing laps/second."""

    t: np.ndarray
    progress: np.ndarray
    speed: np.ndarray
    gap_ahead: np.ndarray


class CarState:
    """Arrays indexed by car; positions are zero-based and gaps are seconds."""

    def __init__(self, n: int):
        self.progress = np.zeros(n)
        self.speed = np.zeros(n)
        self.position = np.arange(n)
        self.lap = np.zeros(n, dtype=int)  # completed laps
        self.lap_start_time = np.zeros(n)
        self.gap_ahead = np.zeros(n)
        self.gap_behind = np.zeros(n)
        self.in_pit = np.zeros(n, dtype=bool)
        self.tyre_laps = np.zeros(n, dtype=int)
        self.tyre_compound = np.full(n, "standard")
        self.fuel = np.zeros(n)
        self.blocked = np.zeros(n, dtype=bool)
        self.aid_active = np.zeros(n, dtype=bool)
        self.penalty_pending = np.zeros(n)


class RaceState:
    """Integrate all cars together, splitting a tick at changes of speed.

    ``pace[lap, car]`` is seconds per flying lap, exclusive of pit service.
    Pit service is stationary just before the line so its cost belongs to
    the scheduled lap. No pit-lane geometry or traffic penalties yet.
    """

    PIT_MARK = 0.99

    def __init__(self, pace: np.ndarray, strategies: list[np.ndarray], pit_cost: float):
        self.n_laps, n = pace.shape
        if not self.n_laps or not np.all(np.isfinite(pace) & (pace > 0)):
            raise ValueError("a race requires positive finite lap paces")
        if not math.isfinite(pit_cost) or pit_cost < 0:
            raise ValueError("pit_cost_seconds must be finite and nonnegative")
        self.pace = pace
        self.pit_cost = pit_cost
        self.stops = np.zeros(pace.shape, dtype=bool)
        for car, laps in enumerate(strategies):
            self.stops[laps.astype(int) - 1, car] = True
        self.cars = CarState(n)
        self.order = np.arange(n)
        self.time = 0.0
        self.events: list[RaceEvent] = []
        self.crossings = np.zeros((n, self.n_laps + 1))
        self.cars.speed[:] = 1 / pace[0]
        self.target = np.where(self.stops[0], self.PIT_MARK, 1.0)
        self.pit_exit_time = np.full(n, np.inf)
        if n:
            self.cars.gap_ahead[0] = self.cars.gap_behind[-1] = np.inf
        self._times: list[float] = []
        self._progress: list[np.ndarray] = []
        self._speed: list[np.ndarray] = []
        self._gaps: list[np.ndarray] = []
        self._sample()

    def _sample(self) -> None:
        self._times.append(self.time)
        self._progress.append(self.cars.progress.copy())
        self._speed.append(self.cars.speed.copy())
        self._gaps.append(self.cars.gap_ahead.copy())

    def trace(self) -> RaceTrace:
        return RaceTrace(
            np.asarray(self._times),
            np.array(self._progress),
            np.array(self._speed),
            np.array(self._gaps),
        )

    @property
    def finished(self) -> bool:
        return bool(np.all(self.cars.lap == self.n_laps))

    def _transition(self, car: int, events: list[RaceEvent]) -> None:
        c = self.cars
        lap = int(c.lap[car])
        line = lap + 1
        if self.target[car] < line:
            if not c.in_pit[car]:
                events.append(RaceEvent("PitEntry", self.time, car, line))
                if self.pit_cost:
                    c.in_pit[car] = True
                    c.speed[car] = 0
                    self.pit_exit_time[car] = self.time + self.pit_cost
                    return
            events.append(RaceEvent("PitExit", self.time, car, line))
            c.in_pit[car] = False
            self.pit_exit_time[car] = np.inf
            c.speed[car] = 1 / self.pace[lap, car]
            self.target[car] = line
        else:
            events.append(RaceEvent("LapCompleted", self.time, car, line))
            self.crossings[car, line] = c.lap_start_time[car] = self.time
            c.lap[car] = line
            c.tyre_laps[car] = 0 if self.stops[lap, car] else c.tyre_laps[car] + 1
            if line == self.n_laps:
                c.speed[car] = 0
                return
            c.speed[car] = 1 / self.pace[line, car]
            self.target[car] = line + (self.PIT_MARK if self.stops[line, car] else 1)

    def _rank(self, before: np.ndarray, start: float, events: list[RaceEvent]) -> None:
        c = self.cars
        # Preserve the previous order on a tie, including cars already finished.
        order = self.order[np.argsort(-c.progress[self.order], kind="stable")]
        if not np.array_equal(order, self.order):
            for rank, car in enumerate(order):
                for other in order[rank + 1 :]:
                    if c.position[other] < c.position[car]:
                        gap = before[other] - before[car]
                        gain = gap + (c.progress[car] - c.progress[other])
                        t = start + (self.time - start) * gap / gain
                        events.append(
                            RaceEvent(
                                "Pass",
                                float(t),
                                int(car),
                                int(c.lap[car]) + 1,
                                int(other),
                            )
                        )
            c.position[order] = np.arange(len(order))
            self.order = order

    def _update_gaps(self) -> None:
        c = self.cars
        order = self.order
        # Estimate time gaps using the trailing car's unobstructed pace.
        followers = order[1:]
        laps = np.minimum(c.lap[followers], self.n_laps - 1)
        gaps = -np.diff(c.progress[order]) * self.pace[laps, followers]
        c.gap_ahead[order[0]] = c.gap_behind[order[-1]] = np.inf
        c.gap_ahead[followers] = c.gap_behind[order[:-1]] = gaps

    def tick(self, dt: float) -> list[RaceEvent]:
        """Advance at most ``dt`` seconds and return the new events in time order."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        end = self.time + dt
        events: list[RaceEvent] = []
        c = self.cars
        while self.time < end and not self.finished:
            start = self.time
            # Use live speed, not a scheduled lap time: future traffic rules
            # can slow a car without separately rescheduling its crossing.
            travel = np.divide(
                self.target - c.progress,
                c.speed,
                out=np.full_like(c.speed, np.inf),
                where=c.speed > 0,
            )
            boundary = np.minimum(start + travel, self.pit_exit_time)
            self.time = min(end, float(boundary.min()))
            before = c.progress.copy()
            c.progress[:] = np.minimum(
                self.target, before + c.speed * (self.time - start)
            )
            changed = boundary == self.time
            c.progress[changed] = self.target[changed]
            self._rank(before, start, events)
            for car in np.flatnonzero(changed):
                self._transition(int(car), events)
            self._update_gaps()
            self._sample()
        events.sort(key=lambda e: e.time)
        self.events.extend(events)
        return events
