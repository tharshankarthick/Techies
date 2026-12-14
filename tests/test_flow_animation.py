"""The flow animation must encode only real solver values; display parameters stay separate."""

import json

import pandas as pd
import pytest

from hydraq.flow_animation import AT_CAPACITY_PCT, build_flow_scene, link_state, particle_count
from hydraq.models.allocation_model import solve_hydraq_cpsat
from hydraq.models.scenario_engine import build_hydraq_problem


@pytest.fixture(scope="module")
def solved():
    problem = build_hydraq_problem(scope="B")
    baseline = solve_hydraq_cpsat(problem)
    stressed_problem = build_hydraq_problem(scope="B", reservoir_scale=0.6)
    return problem, baseline, stressed_problem, solve_hydraq_cpsat(stressed_problem)


def test_scene_links_carry_exact_solver_flows_and_capacities(solved) -> None:
    problem, result, _, _ = solved
    scene = build_flow_scene(problem, result)
    model_links = {l.link_id: l for l in problem.active_links()}
    assert {l["id"] for l in scene["links"]} <= set(model_links)
    for link in scene["links"]:
        assert link["flow_mld"] == pytest.approx(result.link_flows_mld.get(link["id"], 0.0), abs=0.005)
        assert link["capacity_mld"] == pytest.approx(model_links[link["id"]].capacity_mld)
        assert link["quality"] == model_links[link["id"]].quality_class
    # Zone totals in the scene equal the solver's delivered totals.
    delivered = sum(n["delivered_mld"] for n in scene["nodes"] if n["kind"] == "zone")
    assert delivered == pytest.approx(result.fairness.total_delivered_mld, abs=0.5)
    json.dumps(scene)  # must be embeddable in the browser component


def test_particles_follow_flow_and_unused_links_have_none() -> None:
    assert particle_count(0.0) == 0
    assert particle_count(1.0) == 2
    assert particle_count(60.0) <= particle_count(300.0) <= 16
    assert link_state(0.0, 50) == "inactive"
    assert link_state(50 * AT_CAPACITY_PCT / 100, 50) == "constrained"
    assert link_state(10, 50) == "active"


def test_baseline_values_are_attached_for_comparison(solved) -> None:
    _, baseline, problem, stressed = solved
    scene = build_flow_scene(problem, stressed, baseline_result=baseline)
    for link in scene["links"]:
        assert link["baseline_flow_mld"] == pytest.approx(baseline.link_flows_mld.get(link["id"], 0.0), abs=0.005)
    assert scene["totals"]["shortage_mld"] > 0


def test_infeasible_result_is_refused() -> None:
    problem = build_hydraq_problem(reservoir_scale=0.2, desal_scale=0.0)
    result = solve_hydraq_cpsat(problem, enforce_hard_critical_floors=True)
    assert not result.is_feasible
    with pytest.raises(ValueError, match="No feasible allocation"):
        build_flow_scene(problem, result)


def test_context_glyphs_never_carry_flow(solved) -> None:
    problem, result, _, _ = solved
    context = {"reservoirs": pd.read_csv("data/hydraq/reservoirs.csv"), "treatment": pd.read_csv("data/hydraq/treatment_facilities.csv")}
    scene = build_flow_scene(problem, result, context=context)
    assert scene["context"]
    assert all("flow_mld" not in item for item in scene["context"])
    assert {item["kind"] for item in scene["context"]} == {"reservoir", "treatment"}
