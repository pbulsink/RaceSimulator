"""Migration guard against the lap-based engine's original golden races."""

import numpy as np
import pytest

from race_simulator.simulate import RaceConfig, simulate_race
from tests.fixtures import FIXTURE_SEEDS, fixture_path

CFG = RaceConfig()

@pytest.mark.parametrize("seed", FIXTURE_SEEDS)
def test_parity_against_committed_fixture(seed: int):
    """Draws stay exact; differencing crossing times introduces roundoff."""
    fixture = np.load(fixture_path(seed))
    assert int(fixture["seed"]) == seed
    assert int(fixture["config_n_cars"]) == CFG.n_cars
    assert int(fixture["config_n_laps"]) == CFG.n_laps

    res = simulate_race(np.random.default_rng(seed), CFG)

    np.testing.assert_array_equal(res["base_pace"], fixture["base_pace"])
    np.testing.assert_allclose(
        res["lap_times"], fixture["lap_times"], rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(
        res["total_time"], fixture["total_time"], rtol=0, atol=1e-9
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
