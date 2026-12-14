"""Tests for HydraQ QUBO subproblem, exact 2^n verification, CP-SAT match, and QAOA."""

import math

from hydraq.data_pipeline.loader import load_hydraq_bundle
from hydraq.models.allocation_model import solve_hydraq_cpsat
from hydraq.models.scenario_engine import build_hydraq_problem
from hydraq.quantum.exact_solver import (
    solve_subproblem_classical_cpsat,
    solve_subproblem_exact_enumeration,
)
from hydraq.quantum.qaoa_solver import solve_subproblem_qaoa
from hydraq.quantum.qubo_builder import build_hydraq_qubo
from hydraq.quantum.subproblem import build_quantum_subproblem


def test_hydraq_qubo_exact_matches_classical_subproblem() -> None:
    b = load_hydraq_bundle()
    prob = build_hydraq_problem(b, "baseline_reported", scope="A")
    cp = solve_hydraq_cpsat(prob)
    sub = build_quantum_subproblem(prob, cp, potable_budget_mld=25)
    qubo = build_hydraq_qubo(sub)

    exact = solve_subproblem_exact_enumeration(qubo)
    cp_sub = solve_subproblem_classical_cpsat(qubo)

    assert exact["feasible"] and cp_sub["feasible"]
    assert math.isclose(exact["true_objective"], cp_sub["true_objective"], rel_tol=1e-9)
    assert exact["total_volume_mld"] <= 25


def test_hydraq_qaoa_runs_and_audits_constraints() -> None:
    b = load_hydraq_bundle()
    prob = build_hydraq_problem(b, "baseline_reported", scope="A")
    sub = build_quantum_subproblem(prob, None, potable_budget_mld=25)
    qubo = build_hydraq_qubo(sub)

    q1 = solve_subproblem_qaoa(qubo, reps=1, shots=512, maxiter=35, seed=42)
    q2 = solve_subproblem_qaoa(qubo, reps=1, shots=512, maxiter=35, seed=42)

    assert q1["status"] == "FEASIBLE_SAMPLED"
    assert q1["feasible"]
    assert q1["best_feasible"]["total_volume_mld"] <= 25
    assert "NOT real quantum hardware" in q1["execution_disclosure"] or "NOT quantum hardware" in q1["execution_disclosure"]
    assert math.isclose(q1["best_feasible"]["qubo_energy"], q2["best_feasible"]["qubo_energy"])
