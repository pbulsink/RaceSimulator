"""Regenerate the golden-trace fixtures in ``tests/fixtures/``.

The fixtures are *not* hand-maintained. To refresh them after an
intentional engine change (e.g. the second-by-second rewrite in #8),
run::

    uv run python scripts/regenerate_fixtures.py

and commit the rewritten files. The parity tests (``tests/test_parity.py``)
compare the current engine against the committed values, so an accidental
engine change shows up as a diff in this directory, not as a silently
green test run.

Do *not* add a hidden ``--update-fixtures`` pytest flag: a flag that
rewrites committed fixtures during a normal test run is how fixtures
quietly stop testing anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from race_simulator.simulate import RaceConfig, simulate_race  # noqa: E402
from tests.fixtures import FIXTURE_SEEDS, fixture_path  # noqa: E402


def main() -> None:
    cfg = RaceConfig()
    for seed in FIXTURE_SEEDS:
        rng = np.random.default_rng(seed)
        res = simulate_race(rng, cfg)
        out = fixture_path(seed)
        np.savez_compressed(
            out,
            seed=seed,
            config_n_cars=cfg.n_cars,
            config_n_laps=cfg.n_laps,
            base_pace=res["base_pace"],
            # Every car has the same number of stops (n_stints - 1), so the
            # per-car pit-lap arrays stack into a plain 2-D int array —
            # lossless and indexable by car without object-array gymnastics.
            pit_strategies=np.array(res["pit_strategies"], dtype=np.int64),
            lap_times=res["lap_times"],
            total_time=res["total_time"],
            positions=res["positions"],
        )
        print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
