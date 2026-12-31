"""Tests for team grouping (issue #11).

Teams are the foundation for the double-stack rule (#6) and team-based tyre
strategy (#2, #7). The contract under test:

- the default config defines 11 teams with exactly 2 cars each;
- teams partition all cars (no overlaps, no gaps);
- the car<->team link is bidirectional and O(1): ``team_of[car]`` gives the
  team id and ``teams[team_id].cars`` gives back the cars;
- the remainder policy (``n_cars`` not divisible by ``n_teams``) is defined.
"""

import numpy as np
import pytest

from race_simulator.simulate import RaceConfig, simulate_race
from race_simulator.teams import Team, make_teams, team_of


def test_default_config_defines_eleven_teams():
    cfg = RaceConfig()
    assert cfg.n_teams == 11
    assert len(cfg.teams) == 11


def test_default_config_gives_exactly_two_cars_per_team():
    cfg = RaceConfig()
    for team in cfg.teams:
        assert len(team.cars) == 2


def test_teams_partition_all_cars():
    """Every car belongs to exactly one team; no car is shared or dropped."""
    cfg = RaceConfig()
    seen: list[int] = []
    for team in cfg.teams:
        seen.extend(team.cars)
    assert sorted(seen) == list(range(cfg.n_cars))  # no gaps, no overlaps


def test_team_of_is_the_inverse_of_teams():
    """``team_of[car] -> team id`` and ``teams[i].cars`` recover exactly the
    cars that map to ``i``. This is the bidirectional quick link #6 relies on."""
    cfg = RaceConfig()
    teams = cfg.teams
    team_of_arr = cfg.team_of
    assert team_of_arr.shape == (cfg.n_cars,)
    for team_id, team in enumerate(teams):
        for car in team.cars:
            assert int(team_of_arr[car]) == team_id
    # And the other direction: the cars mapping to team_id are team.cars.
    for team_id, team in enumerate(teams):
        recovered = tuple(int(c) for c in np.where(team_of_arr == team_id)[0])
        assert recovered == team.cars


def test_team_of_function_matches_config_property():
    cfg = RaceConfig()
    np.testing.assert_array_equal(team_of(cfg.teams), cfg.team_of)


def test_config_team_properties_are_cached():
    """The "quick link" must not rebuild the partition on every access: the
    config is frozen, so repeated access returns the same objects."""
    cfg = RaceConfig()
    assert cfg.teams is cfg.teams
    assert cfg.team_of is cfg.team_of
    # And a fresh config builds an equal (not identical) partition.
    other = RaceConfig()
    assert other.teams == cfg.teams
    np.testing.assert_array_equal(other.team_of, cfg.team_of)


def test_zero_cars_gives_empty_teams():
    cfg = RaceConfig(n_cars=0)
    assert len(cfg.teams) == cfg.n_teams
    assert all(t.cars == () for t in cfg.teams)
    assert cfg.team_of.shape == (0,)


def test_make_teams_with_remainder():
    """``n_cars`` not divisible by ``n_teams``: the first ``n_cars % n_teams``
    teams get one extra car. (This is the ``n_cars=3, n_teams=11`` case the
    movie tests use — it must construct cleanly.)"""
    teams = make_teams(3, 11)
    assert len(teams) == 11
    assert sorted(len(t.cars) for t in teams) == [0] * 8 + [1] * 3
    # The first three teams (0, 1, 2) each get one car; the rest are empty.
    assert teams[0].cars == (0,)
    assert teams[1].cars == (1,)
    assert teams[2].cars == (2,)
    assert teams[3].cars == ()


def test_make_teams_one_car_per_team():
    """With ``n_cars == n_teams`` each team has exactly one car, so no two
    cars share a team — the double-stack rule (#6) can never fire."""
    teams = make_teams(11, 11)
    assert all(len(t.cars) == 1 for t in teams)
    assert np.unique(team_of(teams)).size == 11  # every team id is distinct


def test_make_teams_exact_division():
    """Contiguous blocks: team ``t`` owns cars ``2t`` and ``2t + 1``."""
    teams = make_teams(22, 11)
    assert all(len(t.cars) == 2 for t in teams)
    assert teams[0].cars == (0, 1)
    assert teams[10].cars == (20, 21)
    team_of_arr = team_of(teams)
    for car in range(22):
        assert int(team_of_arr[car]) == car // 2


def test_team_is_frozen():
    team = Team(name="Team 0", cars=(0, 1))
    with pytest.raises(AttributeError):
        team.name = "Other"  # type: ignore[misc]


def test_team_rejects_duplicate_cars():
    with pytest.raises(ValueError, match="more than once"):
        Team(name="Team 0", cars=(0, 0))


def test_team_rejects_negative_car():
    with pytest.raises(ValueError, match="negative"):
        Team(name="Team 0", cars=(-1, 1))


def test_config_validation_rejects_bad_n_teams():
    with pytest.raises(ValueError, match="n_teams"):
        RaceConfig(n_teams=0)


def test_config_validation_rejects_negative_n_cars():
    with pytest.raises(ValueError, match="n_cars"):
        RaceConfig(n_cars=-1)


def test_make_teams_rejects_zero_teams():
    with pytest.raises(ValueError, match="n_teams"):
        make_teams(5, 0)


def test_team_of_rejects_missing_car():
    """A gap in the partition (a car no team owns) must fail loudly."""
    teams = [Team(name="A", cars=(0,)), Team(name="B", cars=(2,))]  # car 1 missing
    with pytest.raises(ValueError, match="not assigned"):
        team_of(teams)


def test_team_of_rejects_shared_car():
    """A car owned by two teams must fail loudly."""
    teams = [Team(name="A", cars=(0, 1)), Team(name="B", cars=(1, 2))]
    with pytest.raises(ValueError, match="more than one team"):
        team_of(teams)


def test_simulate_race_exposes_team_state():
    """The derived ``team_of`` array lives on the race state, not recomputed
    at each call site (issue #11)."""
    cfg = RaceConfig()
    res = simulate_race(np.random.default_rng(0), cfg)
    assert res["team_of"].shape == (cfg.n_cars,)
    np.testing.assert_array_equal(res["team_of"], cfg.team_of)
    assert res["teams"] is cfg.teams  # cached, not rebuilt per call
