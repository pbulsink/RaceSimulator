# Development

## Setup

```bash
uv sync --group dev
```

## Running

```bash
uv run race-simulate                 # full run: stats + plots + movie
uv run race-simulate --no-movie      # skip the movie (fast)
uv run race-simulate --n-races 500   # more races for aggregate stats
uv run race-simulate --movie-from 7  # render the movie from saved race #7
```

Races are saved to `output/races/race_<index>.npz` by default (the true
per-race RNG seed is recorded inside the file), so
any previously simulated race can be used as the movie source
(`--movie-from` accepts a race index or a filename; the default is the
most recently saved race).

## Testing

```bash
uv run pytest
uv run ruff check .   # linter
uv run mypy src       # type checker
```

Both `ruff` and `mypy` also run in CI (a dedicated `lint` job, since they
are not version-sensitive).

## Changelog

User-visible changes go in the `Unreleased` section of
[`CHANGELOG.md`](../CHANGELOG.md); add a line there in the same PR as the
change. When a change makes simulated results incomparable across versions
(e.g. a change to the RNG draw order), call that out explicitly in the
entry.

Tests cover the simulation core, pit-strategy legality, persistence
round-trips, visualizations, the movie renderer (including a fake-ffmpeg
path so the suite runs without ffmpeg installed), and the CLI.

## Project layout

```
src/race_simulator/
  simulate.py     # core race simulation (RaceConfig, simulate_race, ...)
  persistence.py  # save/load races as .npz files
  viz.py          # lap-time and pit-strategy plots
  movie.py        # animated track visualization
  __main__.py     # CLI entry point
scripts/          # maintenance helpers (fixture regeneration)
tests/            # pytest suite
  fixtures/       # committed golden traces (seeded races, .npz)
docs/             # simulation model documentation
```

## Golden traces and fixtures

`tests/fixtures/` holds two seeded races captured from the current engine
(`race_seed_42.npz`, `race_seed_1337.npz`). Three layers of tests build on
them (see issue #9):

- `tests/test_invariants.py` asserts engine properties (totals,
  permutations, stint arithmetic, exact pit-cost accounting) over a batch
  of seeds. These are value-free and must survive the engine rewrite (#8).
- `tests/test_parity.py` compares the engine *exactly* against the
  committed fixture values. These are expected to fail when #8 lands;
  that failure is deliberate, so the first engine change is reviewed as a
  diff rather than absorbed into a green run.

To regenerate the fixtures after an intentional engine change:

```bash
uv run python scripts/regenerate_fixtures.py
```

then commit the rewritten files. Do not hand-edit the `.npz` files.