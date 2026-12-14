"""Tests for OR-Tools CP-SAT classical solver and exhaustive reference."""

from dataclasses import replace
import math

from aquaq.classical_solver import (
    solve_classical_cpsat,
    solve_exhaustive_reference,
    solve_simple_greedy_baseline,
)
from aquaq.data.chennai_data import get_builtin_scenarios
from aquaq.models import DeliveryEdge, DemandZone, ProvenanceRecord, ScenarioConfig, WaterSource


def test_essential_priority_beats_non_essential_and_fairness_improves_equity() -> None:
    sc = get_builtin_scenarios()["chennai_small_demo"]

    eff = solve_classical_cpsat(replace(sc, fairness_policy="efficiency_first"))
    fair = solve_classical_cpsat(replace(sc, fairness_policy="fairness_aware"))

    assert eff.is_feasible and eff.is_optimal
    assert fair.is_feasible and fair.is_optimal
    assert eff.fairness_metrics is not None and fair.fairness_metrics is not None

    # Both protect Stage-1 essential demand (40 MLD delivered out of 50 MLD; 10 MLD unavoidable deficit)
    assert math.isclose(eff.fairness_metrics.total_essential_unmet_mld, 10.0)
    assert math.isclose(fair.fairness_metrics.total_essential_unmet_mld, 10.0)
    # Neither allocates to Z1's non-essential demand while essential demand is unmet
    assert eff.zone_delivered_mld["Z1"]["other"] == 0.0
    assert fair.zone_delivered_mld["Z1"]["other"] == 0.0

    # Fairness-aware policy raises minimum service ratio and Jain's index
    assert fair.fairness_metrics.min_essential_ratio > eff.fairness_metrics.min_essential_ratio
    assert fair.fairness_metrics.jains_fairness_index > eff.fairness_metrics.jains_fairness_index


def test_intermediate_conservation_no_double_counting() -> None:
    sc = get_builtin_scenarios()["chennai_intermediate_agri"]
    res = solve_classical_cpsat(sc)
    assert res.is_feasible and res.is_optimal
    assert not res.violations

    # Verify WTP_1 incoming == outgoing per category
    for cat in ("essential", "other", "agricultural"):
        in_flow = res.edge_flows_mld["E_S1_WTP"][cat]
        out_flow = (
            res.edge_flows_mld["E_WTP_Core"][cat]
            + res.edge_flows_mld["E_WTP_South"][cat]
            + res.edge_flows_mld["E_WTP_Agri"][cat]
        )
        assert math.isclose(in_flow, out_flow, abs_tol=1e-6)


def test_disabled_edge_carries_zero_flow() -> None:
    sc = get_builtin_scenarios()["chennai_route_disruption"]
    res = solve_classical_cpsat(sc)
    assert res.is_feasible
    assert sum(res.edge_flows_mld["E1"].values()) == 0.0


def test_infeasible_hard_floor_reported_honestly() -> None:
    sc = get_builtin_scenarios()["chennai_small_demo"]
    # Require 100% essential service everywhere even though supply (40) < essential demand (50)
    hard_zones = [replace(z, min_essential_service_ratio=1.0) for z in sc.zones]
    hard_sc = replace(sc, zones=hard_zones)
    res = solve_classical_cpsat(hard_sc)
    assert res.status == "INFEASIBLE"
    assert not res.is_feasible
    assert "exceeds total available supply" in res.error_message


def test_surplus_supply_does_not_overallocate() -> None:
    prov = ProvenanceRecord(status="synthetic", source_name="test")
    sc = ScenarioConfig(
        id="surplus",
        name="Surplus",
        description="Supply exceeds demand",
        sources=[WaterSource("S1", "Src", 100.0, prov)],
        zones=[DemandZone("Z1", "Zone", prov, essential_demand_mld=30.0, other_demand_mld=10.0)],
        edges=[DeliveryEdge("E1", "S1", "Z1", 100.0, prov)],
        flow_quantum_mld=10.0,
    )
    res = solve_classical_cpsat(sc)
    assert res.is_feasible and res.is_optimal
    assert res.zone_delivered_mld["Z1"]["essential"] == 30.0
    assert res.zone_delivered_mld["Z1"]["other"] == 10.0
    assert res.fairness_metrics is not None
    assert math.isclose(res.fairness_metrics.supply_utilization_ratio, 0.4)


def test_cpsat_matches_exhaustive_reference() -> None:
    sc = get_builtin_scenarios()["chennai_small_demo"]
    cp_res = solve_classical_cpsat(sc)
    ex_res = solve_exhaustive_reference(sc)
    assert ex_res.status == "OPTIMAL"
    assert cp_res.fairness_metrics is not None and ex_res.fairness_metrics is not None
    assert math.isclose(
        cp_res.fairness_metrics.total_essential_unmet_mld,
        ex_res.fairness_metrics.total_essential_unmet_mld,
    )
    assert math.isclose(
        cp_res.fairness_metrics.jains_fairness_index,
        ex_res.fairness_metrics.jains_fairness_index,
        rel_tol=1e-6,
    )


def test_simple_greedy_baseline_is_feasible_and_less_fair_than_cpsat() -> None:
    sc = get_builtin_scenarios()["chennai_small_demo"]
    greedy = solve_simple_greedy_baseline(sc)
    cp = solve_classical_cpsat(sc)
    assert greedy.is_feasible
    assert greedy.fairness_metrics is not None and cp.fairness_metrics is not None
    assert cp.fairness_metrics.jains_fairness_index >= greedy.fairness_metrics.jains_fairness_index
