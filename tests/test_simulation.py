"""Scenario simulation frames must be real, deterministic solver outputs."""

import pytest

from hydraq.data_pipeline.loader import load_hydraq_bundle
from hydraq.models.allocation_model import solve_hydraq_cpsat
from hydraq.models.scenario_engine import build_hydraq_problem
from hydraq.simulation import SimulationConfig, diff_snapshots, run_simulation, trajectory_frame

BUNDLE = load_hydraq_bundle()


def _solve(scenario, scope, lpcd, res, desal, dem, ext, ttro, policy, hard, seed):
    problem = build_hydraq_problem(bundle=BUNDLE, scenario_id=scenario, scope=scope, residential_lpcd=lpcd, reservoir_scale=res,
                                   desal_scale=desal, demand_scale=dem, planned_external_supply_enabled=ext,
                                   planned_ttro_expansion_enabled=ttro, fairness_policy=policy, seed=seed)
    return problem, solve_hydraq_cpsat(problem, enforce_hard_critical_floors=hard)


def test_frames_sweep_only_the_driver_and_match_direct_solves() -> None:
    config = SimulationConfig(driver="reservoir", start=1.0, end=0.4, steps=4)
    snaps = run_simulation(config, _solve)
    assert [s["driver_value"] for s in snaps] == pytest.approx([1.0, 0.8, 0.6, 0.4])
    assert all(s["args"][4:] == snaps[0]["args"][4:] for s in snaps)
    direct = _solve(*snaps[-1]["args"])[1].fairness
    assert snaps[-1]["shortage_mld"] == pytest.approx(direct.total_shortage_mld)
    # Less reservoir water can never increase usable supply.
    supplies = [s["supply_mld"] for s in snaps]
    assert supplies == sorted(supplies, reverse=True)


def test_simulation_is_deterministic_for_same_inputs() -> None:
    config = SimulationConfig(driver="demand", start=1.0, end=1.3, steps=3)
    a, b = run_simulation(config, _solve), run_simulation(config, _solve)
    strip = lambda snaps: [{k: v for k, v in s.items() if k != "solved_at"} for s in snaps]  # noqa: E731
    assert strip(a) == strip(b)


def test_diff_lists_changed_elements_largest_first() -> None:
    snaps = run_simulation(SimulationConfig(driver="reservoir", start=1.0, end=0.5, steps=2), _solve)
    diff = diff_snapshots(snaps[0], snaps[1])
    assert not diff.empty
    assert list(diff["Change"].abs()) == sorted(diff["Change"].abs(), reverse=True)
    assert "Source used (MLD)" in set(diff["Type"])
    traj = trajectory_frame(snaps)
    assert list(traj["frame"]) == [0, 1]


def test_invalid_config_is_rejected() -> None:
    with pytest.raises(ValueError):
        SimulationConfig(driver="rainfall")
    with pytest.raises(ValueError):
        SimulationConfig(steps=1)
