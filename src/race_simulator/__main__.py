"""CLI entry point: simulate races, save them, render visualizations and the movie."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from race_simulator.movie import _has_ffmpeg, render_movie
from race_simulator.persistence import load_race, resolve_race_choice, save_race
from race_simulator.simulate import RaceConfig, race_results, simulate_many
from race_simulator.viz import plot_avg_lap_times, plot_pit_stops, race_lap_times_table


def main() -> None:
    parser = argparse.ArgumentParser(description="F1 race simulator (MVP)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--n-races", type=int, default=200,
                        help="Number of races for aggregate statistics")
    parser.add_argument("--speed", type=float, default=50.0,
                        help="Movie speed multiplier (simulated seconds per second)")
    parser.add_argument("--no-movie", action="store_true",
                        help="Skip rendering the race movie")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save individual races to disk")
    parser.add_argument("--movie-from", type=str, default=None, metavar="SELECTOR",
                        help="Movie source: a saved race index or filename. "
                             "Defaults to the most recently saved race.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"),
                        help="Directory for generated files")
    args = parser.parse_args()

    config = RaceConfig()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # Single race (drives the results table).
    rng = np.random.default_rng(args.seed)
    single = race_results(rng, config, seed=args.seed)

    # Ensemble for aggregate statistics. Each race is also saved to disk so
    # that the movie (or anything else) can be rendered from any of them.
    print(f"Simulating {args.n_races} races...")
    ensemble = simulate_many(args.n_races, seed=args.seed, config=config)
    if not args.no_save:
        races_dir = out / "races"
        for i, race in enumerate(ensemble["all_results"]):
            save_race(races_dir, args.seed, i, race, config)

    table = race_lap_times_table(single)
    table.to_csv(out / "race_results.csv", index=False)
    print(table.to_string(index=False))

    print("Rendering visualizations...")
    p1 = plot_avg_lap_times(ensemble, out / "avg_lap_times.png")
    p2 = plot_pit_stops(ensemble, out / "pit_stops.png")
    print(f"  wrote {p1}")
    print(f"  wrote {p2}")

    if not args.no_movie:
        races_dir = out / "races"
        if args.movie_from is None:
            race_path = resolve_race_choice(races_dir, None)
            source = "most recently saved race"
        elif args.movie_from.isdigit():
            race_path = resolve_race_choice(races_dir, int(args.movie_from))
            source = f"saved race #{args.movie_from}"
        else:
            race_path = resolve_race_choice(races_dir, args.movie_from)
            source = args.movie_from
        print(f"Rendering movie from {source} at {args.speed}x speed...")
        suffix = ".mp4" if _has_ffmpeg() else ".gif"
        movie_path = out / f"race{suffix}"
        movie = render_movie(load_race(race_path), movie_path, speed=args.speed)
        print(f"  wrote {movie}")


if __name__ == "__main__":
    main()