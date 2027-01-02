# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `simulate_race()` advances cars on a configurable timestep (`--dt`, default
  one second) and returns a speed/position trace and an event log. Saved races
  include telemetry for movie playback; older lap-only files remain readable.
  RNG draw order is unchanged, but lap times derived from crossings can differ
  from the lap-based engine by floating-point roundoff (#8).
- Each race in an ensemble is now drawn from its own RNG stream derived
  deterministically from `--seed`; the RNG draw order across the ensemble is
  therefore different from 0.1.0, and aggregate results are not comparable
  across this boundary.
- `race_results.csv` now describes the last simulated race of the ensemble
  instead of a duplicate draw of the first race.
- Saved race files are named `race_<index>.npz` and record the true per-race
  seed inside the file, so every saved race is exactly reproducible.

### Added

- `--race-seed` CLI option to vary the detailed race independently of the
  ensemble (defaults to `--seed`).
- `derive_race_seeds()` in `race_simulator.simulate`.
- ruff and mypy checks in CI.
- Team grouping (#11): `Team`, `make_teams()`, and `team_of()` in
  `race_simulator.teams`; `RaceConfig.n_teams` (default 11) with
  `.teams`/`.team_of` properties, and `team_of`/`teams` on the race state.
- `Rng` wrapper in `race_simulator.simulate` naming each draw stream, and a
  documented RNG draw-order contract in `docs/simulation-model.md` with
  reproducibility tests.
- Golden-trace regression harness (#9): committed seeded races in
  `tests/fixtures/` (regenerated via `scripts/regenerate_fixtures.py`), an
  invariant test suite (`tests/test_invariants.py`) checked over a batch of
  seeds, and exact-value parity tests (`tests/test_parity.py`) that are
  expected to fail when the second-by-second engine rewrite (#8) lands and
  are deliberately retired in its favour.
- `TrackConfig` (#13): the track now has a physical length
  (`lap_length_m`, default 5000 m) and a segment count (`n_segments`,
  default 1), carried by `RaceConfig.track`, so per-distance rates can be
  converted to per-lap rates. Lap time remains the primary quantity;
  deriving lap time from car speed is the territory of the #8 engine
  rewrite.
- `lap_time_to_speed()` in `race_simulator.simulate`, converting lap time
  to average speed in m/s (`lap_length_m / lap_time_seconds`).

## [0.1.0]

### Added

- Initial MVP: simulate 22-car F1-style races on a circular track with base
  pace, per-lap jitter, and tire/pit-stop strategies.
- CLI (`race-simulate`) with ensemble statistics, results table, average
  lap-time and pit-stop plots, and an animated race movie (MP4 via ffmpeg,
  GIF fallback).
- Persistence of races as `.npz` files with an index, so the movie can be
  rendered from any previously saved race.

[Unreleased]: https://github.com/pbulsink/RaceSimulator/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/pbulsink/RaceSimulator/releases/tag/v0.1.0