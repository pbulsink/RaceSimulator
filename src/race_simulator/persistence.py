"""Persistence of simulated races.

Each simulated race is stored as a ``.npz`` file so that heavy artifacts
(most notably the race movie) can be rendered from *any* previously
simulated race, not only the one produced by the current run. Files are
named ``race_<index>.npz`` and sorted lexicographically; when no explicit
choice is made, the most recently modified file is used.

The seed recorded inside each file is the true RNG seed that produced that
race, so a saved race can be reproduced exactly by re-simulating it with
:func:`race_simulator.simulate.race_results` and that seed. An ``index``
file (``index.json``) maps every race file to its seed, car count, and
simulation parameters.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from race_simulator.simulate import RaceConfig, TrackConfig
from race_simulator.state import RaceEvent, RaceTrace

RACE_FILE_TEMPLATE = "race_{index:04d}.npz"
INDEX_FILENAME = "index.json"


def save_race(
    directory: str | Path,
    seed: int,
    index: int,
    results: dict,
    config: RaceConfig,
    created_at: float | None = None,
) -> Path:
    """Save one race's full results to ``directory`` as a ``.npz`` file.

    Parameters
    ----------
    directory:
        Output directory; created if it does not exist.
    seed:
        RNG seed used for this race.
    index:
        Race index within the run (used in the filename for sorting).
        The ``seed`` is stored inside the file, not in the filename,
        because ensemble races carry individually derived seeds.
    results:
        Dict as returned by :func:`race_simulator.simulate.simulate_race`.
    config:
        The :class:`RaceConfig` used (stored alongside the race data).
    created_at:
        Timestamp; defaults to the current time.

    Returns
    -------
    Path
        Path of the written ``.npz`` file.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    payload = {
        "base_pace": results["base_pace"],
        "total_time": results["total_time"],
        "lap_times": results["lap_times"],
        "positions": results["positions"],
        "pit_strategy": np.array(
            [np.asarray(s, dtype=int) for s in results["pit_strategies"]]
        ),
        "config": json.dumps(asdict(config)),
        "seed": seed,
        "race_index": index,
        "created_at": time.time() if created_at is None else created_at,
    }
    if trace := results.get("trace"):
        payload.update(trace_t=trace.t, trace_progress=trace.progress,
                       trace_speed=trace.speed, trace_gap_ahead=trace.gap_ahead,
                       events=json.dumps([asdict(e) for e in results["events"]]))
    path = directory / RACE_FILE_TEMPLATE.format(seed=seed, index=index)
    np.savez_compressed(path, **payload)

    _append_index_entry(directory, path, seed, index, config)
    return path


def _dict_to_config(data: dict) -> RaceConfig:
    """Inverse of ``asdict`` for a ``RaceConfig``: reconstruct the nested
    ``TrackConfig`` from its JSON-ready dict (``RaceConfig`` does not
    validate field types, so a raw dict would silently stay a dict)."""
    if "track" in data:
        data["track"] = TrackConfig(**data["track"])
    return RaceConfig(**data)


def _append_index_entry(
    directory: Path, path: Path, seed: int, index: int, config: RaceConfig
) -> None:
    index_path = directory / INDEX_FILENAME
    entries: list[dict] = []
    if index_path.exists():
        try:
            entries = json.loads(index_path.read_text())
        except (json.JSONDecodeError, OSError):
            entries = []
    entries = [e for e in entries if e.get("file") != path.name]
    entries.append(
        {
            "file": path.name,
            "seed": seed,
            "race_index": index,
            "n_cars": config.n_cars,
            "n_laps": config.n_laps,
            "saved_at": time.time(),
        }
    )
    index_path.write_text(json.dumps(entries, indent=2))


def load_race(path: str | Path) -> dict:
    """Load a race saved by :func:`save_race`.

    Returns a dict with the same keys as ``simulate_race`` (including
    ``team_of`` and ``teams``, derived from the config) plus ``seed``,
    ``race_index``, and ``config`` (a :class:`RaceConfig`).
    """
    with np.load(path, allow_pickle=False) as data:
        # Reconstruct the nested TrackConfig (main) and derive the team
        # grouping (issue #11) from the same config object, so loaded races
        # have the same state shape as simulate_race.
        config_obj = _dict_to_config(json.loads(str(data["config"])))
        telemetry: dict[str, RaceTrace | list[RaceEvent]] = {}
        if "trace_t" in data:
            telemetry["trace"] = RaceTrace(
                data["trace_t"], data["trace_progress"], data["trace_speed"],
                data["trace_gap_ahead"],
            )
            telemetry["events"] = [
                RaceEvent(**e) for e in json.loads(str(data["events"]))
            ]
        return {
            **telemetry,
            "base_pace": data["base_pace"],
            "total_time": data["total_time"],
            "lap_times": data["lap_times"],
            "positions": data["positions"],
            "pit_strategies": [
                data["pit_strategy"][i] for i in range(len(data["pit_strategy"]))
            ],
            "seed": int(data["seed"]),
            "race_index": int(data["race_index"]),
            "config": config_obj,
            # Same state shape as simulate_race (issue #11): team grouping is
            # derived from the config, so loaded races support #6/#2/#7 too.
            "team_of": config_obj.team_of,
            "teams": config_obj.teams,
        }


def find_races(directory: str | Path) -> list[Path]:
    """All saved race files in ``directory``, oldest first."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(directory.glob("race_*.npz"))


def latest_race(directory: str | Path) -> Path | None:
    """The most recently saved race file, or ``None`` if there are none."""
    races = find_races(directory)
    if not races:
        return None
    return max(races, key=lambda p: p.stat().st_mtime)


def resolve_race_choice(directory: str | Path, choice: str | int | None) -> Path:
    """Resolve a ``--movie-from`` choice to a race file path.

    ``None`` selects the most recently saved race; an int selects by
    race index; a string is treated as a filename (absolute or relative
    to ``directory``).
    """
    directory = Path(directory)
    if choice is None:
        latest = latest_race(directory)
        if latest is None:
            raise FileNotFoundError(f"No saved races found in {directory}")
        return latest
    if isinstance(choice, int):
        races = find_races(directory)
        for path in races:
            with np.load(path, allow_pickle=False) as data:
                if int(data["race_index"]) == choice:
                    return path
        raise KeyError(f"No saved race with index {choice} in {directory}")
    path = Path(choice)
    if not path.is_absolute():
        path = directory / path
    if not path.exists():
        raise FileNotFoundError(f"Race file not found: {path}")
    return path
