# RaceSimulator

A Python simulator for Formula 1-style races, starting from a minimal
viable product and growing toward rich, data-driven race simulation
(track characteristics, driver/car/tire performance from practice and
recent races, etc.).

[![CI](https://github.com/pbulsink/RaceSimulator/actions/workflows/ci.yml/badge.svg)](https://github.com/pbulsink/RaceSimulator/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20--%203.15-blue)

## What the MVP simulates

A 60-lap race with 22 cars on a circular track:

- Each car has a fixed **base pace** drawn from N(100 s, 2 s), plus
  per-lap **timing jitter** of N(0, 0.5 s).
- Tires last **at most 25 laps**; a pit stop costs **+20 s** on that
  lap. With 60 laps, every car makes exactly 2 stops, with random
  stint lengths.
- The engine advances all cars together every second, recording progress,
  speed, gaps, passes, and pit stops. Cars still pass freely; there are
  no overtaking or following delays yet.

Outputs:

- `output/race_results.csv` — finishing order, base pace, pit strategy
- `output/avg_lap_times.png` — average lap time per car across races
- `output/pit_stops.png` — pit stop strategy distribution
- `output/race.mp4` (or `.gif` without ffmpeg) — movie of the cars
  moving around the track at 50x speed

Every simulated race is saved to `output/races/*.npz`, so the movie can
be rendered from **any** previously simulated race, not just the last.
Movies use the recorded trace when available and fall back to lap times for
older saves.

## Quick start

```bash
uv sync --group dev

uv run race-simulate              # simulate, plot, and render the movie
uv run race-simulate --no-movie   # skip the movie (fast)
uv run race-simulate --n-races 500
uv run race-simulate --movie-from 7   # movie from saved race #7
```

The movie renderer uses ffmpeg when available (MP4) and falls back to
an animated GIF via Pillow otherwise.

### CLI options

| Option | Default | Description |
|---|---|---|
| `--seed` | 42 | RNG seed for the ensemble of races |
| `--race-seed` | `--seed` | RNG seed for the detailed race in `race_results.csv` |
| `--n-races` | 200 | Races for aggregate statistics |
| `--dt` | 1.0 | Simulation timestep in seconds (independent of movie speed) |
| `--speed` | 50.0 | Movie speed (simulated seconds per second) |
| `--movie-from` | latest saved race | Race index or filename for the movie source |
| `--no-movie` | off | Skip movie rendering |
| `--no-save` | off | Don't save individual races |
| `--output-dir` | `output` | Output directory |

## Development

```bash
uv run pytest    # run the test suite
```

See [docs/simulation-model.md](docs/simulation-model.md) for the full
model description and planned extensions (tire compounds, overtaking,
fuel load, flags, data-driven inputs), and
[docs/development.md](docs/development.md) for setup details.

## Project layout

```
src/race_simulator/
  simulate.py     # core race simulation
  state.py        # tick engine, events, and trace
  persistence.py  # save/load races as .npz
  viz.py          # lap-time and pit-strategy plots
  movie.py        # animated track visualization
  __main__.py     # CLI
tests/            # pytest suite (simulation, persistence, viz, movie, CLI)
docs/             # model documentation
```

## License

MIT (see LICENSE).