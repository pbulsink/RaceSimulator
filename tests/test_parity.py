"""Golden-trace parity tests (issue #9).

These compare the current engine *exactly* against the committed fixture
values in ``tests/fixtures/``. They are deliberately stricter than the
invariant tests: where the invariants say "the engine must be
structurally sound", the parity tests say "the engine must still be
*this* engine".

**Intentional retirement:** the second-by-second rewrite in #8 changes
every simulated value, so these tests are *expected to fail at #8 Stage
1*. That failure is the point — the first engine change must be visible
as a deliberate, reviewed decision (updating the fixtures and retiring
these tests), not absorbed silently into a green test run. When that
happens, retire this module and keep :mod:`tests.test_invariants`.
"""

import numpy as np
import pytest

from race_simulator.simulate import RaceConfig, simulate_race
from tests.fixtures import FIXTURE_SEEDS, fixture_path

CFG = RaceConfig()

# The fixture values were captured from the current engine with a fixed
# seed, so an unchanged engine reproduces them exactly.
TOLERANCE = 0.0


@pytest.mark.parametrize("seed", FIXTURE_SEEDS)
def test_parity_against_committed_fixture(seed: int):
    """The engine must reproduce the committed fixture exactly.

    Expected to fail after #8 Stage 1: retire this module (and refresh
    ``tests/fixtures/`` via ``scripts/regenerate_fixtures.py``) as part
    of the rewrite, not before.
    """
    fixture = np.load(fixture_path(seed))
    assert int(fixture["seed"]) == seed
    assert int(fixture["config_n_cars"]) == CFG.n_cars
    assert int(fixture["config_n_laps"]) == CFG.n_laps

    res = simulate_race(np.random.default_rng(seed), CFG)

    np.testing.assert_allclose(
        res["base_pace"], fixture["base_pace"], rtol=TOLERANCE, atol=TOLERANCE
    )
    np.testing.assert_allclose(
        res["lap_times"], fixture["lap_times"], rtol=TOLERANCE, atol=TOLERANCE
    )
    np.testing.assert_allclose(
        res["total_time"], fixture["total_time"], rtol=TOLERANCE, atol=TOLERANCE
    )
    np.testing.assert_array_equal(res["positions"], fixture["positions"])
    for car in range(CFG.n_cars):
        stored = fixture["pit_strategies"][car]
        np.testing.assert_array_equal(res["pit_strategies"][car], stored)


def test_fixture_files_exist_and_are_nonempty():
    """A sanity guard: the committed fixtures must exist. If someone
    deletes them, the parity tests above fail for the wrong reason —
    this test names the real problem and points at the regeneration
    script.
    """
    for seed in FIXTURE_SEEDS:
        path = fixture_path(seed)
        assert path.is_file(), (
            f"missing fixture {path}; regenerate with "
            "`uv run python scripts/regenerate_fixtures.py`"
        )
        assert path.stat().st_size > 0
