"""Shared constants for the golden-trace fixtures (issue #9).

The fixtures capture races from the lap-based engine *before* the
second-by-second rewrite (#8), so the parity tests can diff the new
engine against known-good values.

Regenerate with::

    uv run python scripts/regenerate_fixtures.py
"""

from __future__ import annotations

from pathlib import Path

# The seeds of the committed golden races.
FIXTURE_SEEDS = (42, 1337)

# The seeds of the invariant batch: a spread of independent streams,
# including the fixture seeds so every captured race is invariant-checked.
BATCH_SEEDS = (
    42,
    1337,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
)

FIXTURES_DIR = Path(__file__).parent


def fixture_path(seed: int) -> Path:
    """Path of the ``.npz`` fixture for ``seed``."""
    return FIXTURES_DIR / f"race_seed_{seed}.npz"
