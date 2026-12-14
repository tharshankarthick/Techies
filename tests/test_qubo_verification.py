"""Tests for QUBO formulation, exact 2^n verification, and classical equivalence."""

from dataclasses import replace
import math

from aquaq.classical_solver import solve_classical_cpsat
from aquaq.data.chennai_data import get_builtin_scenarios
from aquaq.models import DeliveryEdge, DemandZone, IntermediateNode, ProvenanceRecord, ScenarioConfig, WaterSource
from aquaq.qubo_formulation import build_water_allocation_qubo, enumerate_qubo_exact


def test_qubo_exact_ground_state_matches_cpsat_both_policies() -> None:
    sc = get_builtin_scenarios()["chennai_small_demo"]
    for policy in ("fairness_aware", "efficiency_first"):
        mod = replace(sc, fairness_policy=policy)
        cp_res = solve_classical_cpsat(mod)
        qubo = build_water_allocation_qubo(mod, encoding="binary")
        exact = enumerate_qubo_exact(qubo, max_qubits=18)

        assert exact["status"] == "OK"
        q_res = exact["result"]
        assert q_res.is_feasible, f"QUBO ground state infeasible under {policy}: {q_res.violations}"
        assert not q_res.violations
        assert cp_res.fairness_metrics is not None and q_res.fairness_metrics is not None
        assert math.isclose(
            q_res.fairness_metrics.total_essential_unmet_mld,
            cp_res.fairness_metrics.total_essential_unmet_mld,
        )
        assert math.isclose(
            q_res.fairness_metrics.total_other_unmet_mld,
            cp_res.fairness_metrics.total_other_unmet_mld,
        )
        assert math.isclose(
            q_res.fairness_metrics.jains_fairness_index,
            cp_res.fairness_metrics.jains_fairness_index,
            rel_tol=1e-6,
        )


def test_onehot_encoding_qubo_exact_verification() -> None:
    prov = ProvenanceRecord(status="synthetic", source_name="test")
    sc = ScenarioConfig(
        id="tiny_onehot",
        name="Tiny One-Hot",
        description="Small network for one-hot QUBO verification",
        sources=[WaterSource("S1", "Src", 20.0, prov)],
        zones=[
            DemandZone("Z1", "Zone 1", prov, essential_demand_mld=20.0, other_demand_mld=10.0),
            DemandZone("Z2", "Zone 2", prov, essential_demand_mld=10.0),
        ],
        edges=[
            DeliveryEdge("E1", "S1", "Z1", 20.0, prov, cost_per_mld=1.0),
            DeliveryEdge("E2", "S1", "Z2", 10.0, prov, cost_per_mld=1.0),
        ],
        flow_quantum_mld=10.0,
        fairness_policy="fairness_aware",
    )
    qubo = build_water_allocation_qubo(sc, encoding="onehot")
    exact = enumerate_qubo_exact(qubo, max_qubits=18)
    assert exact["status"] == "OK"
    q_res = exact["result"]
    assert q_res.is_feasible
    assert q_res.zone_delivered_mld["Z1"]["essential"] == 10.0
    assert q_res.zone_delivered_mld["Z2"]["essential"] == 10.0
    assert q_res.zone_delivered_mld["Z1"]["other"] == 0.0


def test_qubo_intermediate_node_conservation() -> None:
    prov = ProvenanceRecord(status="synthetic", source_name="test")
    sc = ScenarioConfig(
        id="tiny_mid",
        name="Tiny Intermediate",
        description="Verify QUBO flow conservation across intermediate node",
        sources=[WaterSource("S1", "Src", 20.0, prov)],
        intermediate_nodes=[IntermediateNode("M1", "WTP", prov, capacity_mld=20.0)],
        zones=[
            DemandZone("Z1", "Zone 1", prov, essential_demand_mld=20.0),
            DemandZone("Z2", "Zone 2", prov, essential_demand_mld=10.0),
        ],
        edges=[
            DeliveryEdge("E_in", "S1", "M1", 20.0, prov, cost_per_mld=0.5),
            DeliveryEdge("E_1", "M1", "Z1", 20.0, prov, cost_per_mld=1.0),
            DeliveryEdge("E_2", "M1", "Z2", 10.0, prov, cost_per_mld=1.0),
        ],
        flow_quantum_mld=10.0,
        enable_other_demand=False,
    )
    qubo = build_water_allocation_qubo(sc)
    exact = enumerate_qubo_exact(qubo, max_qubits=18)
    assert exact["status"] == "OK"
    q_res = exact["result"]
    assert q_res.is_feasible
    assert math.isclose(
        q_res.edge_flows_mld["E_in"]["essential"],
        q_res.edge_flows_mld["E_1"]["essential"] + q_res.edge_flows_mld["E_2"]["essential"],
    )
