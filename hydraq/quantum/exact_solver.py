"""Exact 2^n enumeration and matching OR-Tools classical reference for the HydraQ QUBO subproblem."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from ortools.sat.python import cp_model

from hydraq.quantum.qubo_builder import HydraQQuboModel


def solve_subproblem_exact_enumeration(qubo: HydraQQuboModel) -> dict[str, Any]:
    """Enumerate all 2^n binary states of the QUBO and verify the global optimum."""
    t0 = time.perf_counter()
    n = qubo.num_qubits
    num_states = 1 << n
    ints = np.arange(num_states, dtype=np.uint32)
    bits = ((ints[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(float)
    energies = np.einsum("si,ij,sj->s", bits, qubo.q_matrix, bits) + qubo.offset

    best_idx = int(np.argmin(energies))
    best_vec = bits[best_idx].astype(int)
    decoded = qubo.decode_and_verify(best_vec)
    decoded["bitstring"] = "".join(str(b) for b in reversed(best_vec.tolist()))
    decoded["num_states_evaluated"] = num_states
    decoded["runtime_sec"] = time.perf_counter() - t0
    return decoded


def solve_subproblem_classical_cpsat(qubo: HydraQQuboModel) -> dict[str, Any]:
    """Solve the exact same subproblem directly via OR-Tools CP-SAT for baseline verification."""
    t0 = time.perf_counter()
    sub = qubo.subproblem
    model = cp_model.CpModel()
    b_vars = [model.NewBoolVar(o.var_name) for o in sub.options]

    model.Add(sum(o.volume_mld * b_vars[i] for i, o in enumerate(sub.options)) <= sub.potable_budget_mld)

    # Linearize (b2 - b3)^2 == b2 != b3 via diff bool var
    scale = 100
    obj_terms = [-int(round(o.priority_value * scale)) * b_vars[i] for i, o in enumerate(sub.options)]
    if sub.fairness_coupling_weight > 0.0:
        neq = model.NewBoolVar("b2_neq_b3")
        model.Add(neq >= b_vars[2] - b_vars[3])
        model.Add(neq >= b_vars[3] - b_vars[2])
        model.Add(neq <= b_vars[2] + b_vars[3])
        model.Add(neq <= 2 - b_vars[2] - b_vars[3])
        obj_terms.append(int(round(sub.fairness_coupling_weight * scale)) * neq)

    model.Minimize(sum(obj_terms))
    solver = cp_model.CpSolver()
    st = solver.Solve(model)
    runtime = time.perf_counter() - t0

    vec = np.array([int(solver.Value(bv)) for bv in b_vars] + [0] * len(qubo.slack_weights_units), dtype=int)
    decoded = qubo.decode_and_verify(vec)
    decoded["status"] = solver.StatusName(st)
    decoded["runtime_sec"] = runtime
    return decoded
