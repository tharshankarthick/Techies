"""QUBO matrix construction, analytical penalty bounds, and constraint validation for HydraQ subproblem."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from qiskit_optimization import QuadraticProgram

from hydraq.quantum.subproblem import HydraQQuantumSubproblem


@dataclass
class HydraQQuboModel:
    subproblem: HydraQQuantumSubproblem
    var_names: list[str]
    slack_weights_units: list[int]
    q_matrix: np.ndarray
    offset: float
    penalty_coeff: float
    quadratic_program: QuadraticProgram

    @property
    def num_qubits(self) -> int:
        return len(self.var_names)

    def evaluate(self, vec: np.ndarray) -> float:
        v = np.asarray(vec, dtype=float)
        return float(v @ self.q_matrix @ v + self.offset)

    def decode_and_verify(self, vec: np.ndarray) -> dict[str, Any]:
        """Decode binary vector and independently validate against original subproblem constraints."""
        opts = self.subproblem.options
        selected = [opts[i] for i in range(len(opts)) if int(round(vec[i])) == 1]
        total_vol_mld = sum(o.volume_mld for o in selected)
        total_priority = sum(o.priority_value for o in selected)

        # Fairness penalty between North & South household reserve blocks (b2, b3)
        b2 = int(round(vec[2]))
        b3 = int(round(vec[3]))
        fair_penalty = self.subproblem.fairness_coupling_weight * ((b2 - b3) ** 2)

        violations: list[str] = []
        if total_vol_mld > self.subproblem.potable_budget_mld:
            violations.append(
                f"Selected volume {total_vol_mld} MLD exceeds potable budget {self.subproblem.potable_budget_mld} MLD."
            )
        for ia, ib in self.subproblem.incompatibility_pairs:
            if int(round(vec[ia])) == 1 and int(round(vec[ib])) == 1:
                violations.append(f"Incompatible options {opts[ia].var_name} and {opts[ib].var_name} both selected.")

        # True subproblem objective (minimize: -priority + fair_penalty)
        true_objective = -total_priority + fair_penalty
        qubo_energy = self.evaluate(vec)

        return {
            "feasible": len(violations) == 0,
            "violations": violations,
            "selected_names": [o.var_name for o in selected],
            "selected_labels": [o.label for o in selected],
            "total_volume_mld": total_vol_mld,
            "total_priority_value": total_priority,
            "fairness_penalty": fair_penalty,
            "true_objective": true_objective,
            "qubo_energy": qubo_energy,
        }


def _bounded_weights(ub: int) -> list[int]:
    weights: list[int] = []
    rem = ub
    p = 1
    while rem >= p:
        weights.append(p)
        rem -= p
        p *= 2
    if rem > 0:
        weights.append(rem)
    return weights


def build_hydraq_qubo(subproblem: HydraQQuantumSubproblem) -> HydraQQuboModel:
    """Build exact QUBO E(b) = b^T Q b + offset with analytically derived constraint penalty."""
    opts = subproblem.options
    unit = subproblem.unit_mld
    budget_u = subproblem.potable_budget_mld // unit
    slack_w = _bounded_weights(budget_u)

    var_names = [o.var_name for o in opts] + [f"slk_budget_b{k}" for k in range(len(slack_w))]
    n = len(var_names)
    q_mat = np.zeros((n, n), dtype=float)
    offset = 0.0

    # Max priority value per 1 unit (5 MLD) of budget violation
    max_val_per_unit = max(o.priority_value / (o.volume_mld // unit) for o in opts)
    penalty_coeff = math.ceil(max_val_per_unit + subproblem.fairness_coupling_weight) + 4.0

    def _add_lin(idx: int, val: float) -> None:
        q_mat[idx, idx] += val

    def _add_quad(i: int, j: int, val: float) -> None:
        if i == j:
            q_mat[i, i] += val
        elif i < j:
            q_mat[i, j] += val
        else:
            q_mat[j, i] += val

    # 1. Maximize priority value -> minimize -sum priority_value * b_i
    for i, o in enumerate(opts):
        _add_lin(i, -o.priority_value)

    # 2. Quadratic equity coupling: fair_w * (b2 - b3)^2 = fair_w * (b2 + b3 - 2*b2*b3)
    if subproblem.fairness_coupling_weight > 0.0:
        fw = subproblem.fairness_coupling_weight
        _add_lin(2, fw)
        _add_lin(3, fw)
        _add_quad(2, 3, -2.0 * fw)

    # 3. Budget penalty: P * (sum (v_i/unit)*b_i + sum slack_w*s_k - budget_u)^2
    terms: list[tuple[int, float]] = [
        (i, float(o.volume_mld // unit)) for i, o in enumerate(opts)
    ] + [
        (len(opts) + k, float(w)) for k, w in enumerate(slack_w)
    ]
    offset += penalty_coeff * (budget_u ** 2)
    for idx, c in terms:
        _add_lin(idx, penalty_coeff * (c ** 2 - 2.0 * budget_u * c))
    for a in range(len(terms)):
        ia, ca = terms[a]
        for b in range(a + 1, len(terms)):
            ib, cb = terms[b]
            _add_quad(ia, ib, penalty_coeff * 2.0 * ca * cb)

    # Mirror into Qiskit QuadraticProgram
    qp = QuadraticProgram(name=f"HydraQ_{subproblem.scenario_id}")
    for vn in var_names:
        qp.binary_var(name=vn)
    lin_d = {var_names[i]: float(q_mat[i, i]) for i in range(n) if abs(q_mat[i, i]) > 1e-12}
    quad_d = {
        (var_names[i], var_names[j]): float(q_mat[i, j])
        for i in range(n)
        for j in range(i + 1, n)
        if abs(q_mat[i, j]) > 1e-12
    }
    qp.minimize(constant=float(offset), linear=lin_d, quadratic=quad_d)

    return HydraQQuboModel(
        subproblem=subproblem,
        var_names=var_names,
        slack_weights_units=slack_w,
        q_matrix=q_mat,
        offset=float(offset),
        penalty_coeff=penalty_coeff,
        quadratic_program=qp,
    )
