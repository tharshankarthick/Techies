"""Tests for real Qiskit QAOA execution, reproducibility, guards, and fallbacks."""

import math
import pytest

from aquaq.data.chennai_data import get_builtin_scenarios
from aquaq.quantum_solver import (
    check_quantum_dependencies,
    solve_quantum_qaoa,
    solve_qubo_simulated_annealing,
)


def test_quantum_dependencies_available() -> None:
    deps = check_quantum_dependencies()
    assert deps.available, f"Expected Qiskit stack installed, got: {deps.error_message}"


def test_qaoa_executes_and_is_reproducible_with_seed() -> None:
    sc = get_builtin_scenarios()["chennai_small_demo"]
    r1 = solve_quantum_qaoa(sc, reps=1, shots=512, maxiter=35, n_trials=1, seed=123)
    r2 = solve_quantum_qaoa(sc, reps=1, shots=512, maxiter=35, n_trials=1, seed=123)

    assert r1.status == "FEASIBLE_SAMPLED"
    assert r1.is_feasible
    assert not r1.violations
    assert r1.stage_details["circuit_depth"] > 0
    assert r1.stage_details["feasible_sample_fraction"] > 0.0
    assert r1.objective_value is not None and r2.objective_value is not None
    assert math.isclose(r1.objective_value, r2.objective_value, rel_tol=1e-9)
    assert r1.edge_flows_mld == r2.edge_flows_mld


def test_qaoa_qubit_cap_guard() -> None:
    sc = get_builtin_scenarios()["chennai_small_demo"]
    res = solve_quantum_qaoa(sc, max_qubits=6)
    assert res.status == "TOO_MANY_QUBITS"
    assert not res.is_feasible
    assert "exceeding the local simulator cap" in res.error_message


def test_simulated_annealing_fallback_labeled_not_quantum() -> None:
    sc = get_builtin_scenarios()["chennai_small_demo"]
    res = solve_qubo_simulated_annealing(sc, num_sweeps=200, num_reads=8, seed=42)
    assert "NOT Quantum" in res.solver_name
    assert res.stage_details["is_quantum_execution"] is False
    assert res.is_feasible
