# Simulation model

This document describes the race model implemented in the MVP, and the
plan for extending it.

## Current model (MVP)

The simulation models a 60-lap race with 22 cars on a circular track.
Each car is fully characterized by two random quantities drawn at the
start of the race, plus a per-lap timing noise term:

| Quantity | Distribution | Notes |
|---|---|---|
| Base pace | Normal(100 s, 2 s) | Drawn once per car per race; the car's "skill" |
| Lap jitter | Normal(0, 0.5 s) | Drawn independently every lap |

A car's lap time is `base_pace + jitter`, plus 20 s on any lap where it
pits.

### Tire rules

- A set of tires may be used for **at most 25 laps**.
- A pit stop adds **20 seconds** to the lap on which it occurs.
- With 60 laps and a 25-lap limit, every car must make exactly **2 stops**
  (3 stints). Stint lengths are therefore in `[10, 25]` and sum to 60.

### Pit strategy

Each car's pit strategy is drawn randomly: stint lengths are sampled
uniformly from the legal windows (the first stint uniformly in `[10, 25]`,
the second within the range that keeps the third stint legal). Pit laps
are the cumulative stint lengths. No strategy is "optimal" yet because
pitting has no performance benefit in the MVP beyond avoiding a tire
violation — it only costs time.

### Simplifications

- Cars pass each other freely; there are no overtaking delays, no
  following/drafting effects, and no position blocking.
- All cars are identical apart from base pace; cars belong to teams (11
  teams of 2), but teams have no behavioural differences yet — no team
  strategy, car, or driver differences.
- No fuel load effects, no tire degradation curves, no weather, no
  safety cars / yellow / blue flags.
- The track is a circle; lap times are independent of track position.

## Track length (issue #13)

The track has a physical length, `TrackConfig.lap_length_m` (default
5000 m, roughly a middle-of-the-road F1 circuit), so per-distance rates
can be converted to per-lap rates and vice versa:

```
speed_mps = lap_length_m / lap_time_seconds
```

`TrackConfig` also carries `n_segments` (default 1); once it exceeds 1,
DRS zones (#5) and blocking (#3) can be segment-local.

## Timestep engine and telemetry

`RaceState.tick(dt)` advances all cars together (default: one second).
Each car moves at `1 / (base_pace + lap_jitter)` laps per second. The
integrator splits a tick at lap crossings and pit transitions, so a finish
or a 20-second stop is not rounded to the nearest tick. Until a pit lane is
modelled, a car stops at 99% of its scheduled pit lap, then drives the
remaining distance to the line. Lap times are differences between crossings.

`simulate_race()` returns `trace` and `events` alongside its lap summaries.
`trace.t` is elapsed seconds from the start, including tick and transition
boundaries. `progress`, `speed`, and `gap_ahead` are indexed by sample, then
car. Progress is total laps travelled; speed applies from that sample until
the next. Gaps are distance to the preceding car in classification order,
converted to seconds using the follower's unobstructed pace (infinity for
the leader). Finished cars remain at race distance, in finish order.

Events have a kind, time, zero-based car index, and one-based lap. `Pass`
also identifies the car passed (`other`). `LapCompleted`, `PitEntry`, and
`PitExit` record transitions even between ticks. Cars can still pass freely;
blocking, penalties, and overtaking aids are separate rules.

## RNG draw order

All randomness comes from a **single** `numpy.random.Generator`, consumed in
a fixed, documented order. The contract: a given seed always produces the
same race, and changes to the draw order are a visible, deliberate diff —
results are *not* guaranteed to be stable across versions, only reproducible
for a given seed.

`simulate_race()` draws in this order:

1. **Base pace** — one `rng.normal(base_mean, base_sd, size=n_cars)` call for
   all cars at once.
2. **Pit strategies** — one `pit_laps()` call per car, in car order. Each
   uses rejection sampling with an unbounded number of `rng.integers()`
   draws, so the number of draws consumed depends on the seed, not on
   anything structural.
3. **Per-lap jitter** — one `rng.normal(0, jitter_sd, size=n_cars)` call per
   lap, in lap order.

Each draw site is owned by a named method on `race_simulator.simulate.Rng`
(`Rng.base_pace()`, `Rng.jitter()`, `pit_laps()`), so the contract is
reviewable in the diff rather than inferred from reading the simulation code.

## Planned extensions

In rough order of implementation:

1. **Tire compounds**: different tires with different pace penalties,
   degradation rates, and optimal stint lengths — giving pit strategy a
   real optimization problem.
2. **Overtaking and following**: delay when following closely, drafting,
   DRS-like overtaking aid.
3. **Fuel load**: lap time improves as fuel burns off.
4. **Race control**: yellow flags, safety cars (field bunching, reduced
   speed), blue flags for lapped cars.
5. **Data-driven inputs**: per-track, per-driver, per-car, and per-tire
   performance characteristics estimated from practice and recent races.

## Key parameters

All parameters live in `race_simulator.simulate.RaceConfig`:

| Parameter | Default | Meaning |
|---|---|---|
| `n_cars` | 22 | Grid size |
| `n_laps` | 60 | Race distance |
| `dt` | 1.0 | Simulation timestep (seconds) |
| `base_mean_seconds` | 100.0 | Mean base lap time |
| `base_sd_seconds` | 2.0 | Spread of car skill |
| `lap_jitter_sd_seconds` | 0.5 | Per-lap timing noise |
| `max_tire_laps` | 25 | Tire life limit |
| `pit_cost_seconds` | 20.0 | Time lost per pit stop |
| `track` | `TrackConfig()` | Physical track (see below) |

`RaceConfig.track` is a `TrackConfig` dataclass:

| Parameter | Default | Meaning |
|---|---|---|
| `lap_length_m` | 5000.0 | Distance of one lap (metres) |
| `n_segments` | 1 | Number of track segments (for DRS zones, #5) |