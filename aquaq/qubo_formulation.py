"""Genuine QUBO formulation, analytical penalty bounds, decoding, and exact verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np
from qiskit_optimization import QuadraticProgram

from aquaq.metrics import compute_fairness_metrics, verify_allocation
from aquaq.models import (
    AllocationResult,
    CATEGORIES,
    DemandCategory,
    DiscretizedScenario,
    ScenarioConfig,
)

QuboEncoding = Literal["binary", "onehot"]


@dataclass
class EncodedIntVar:
    """Mapping from binary QUBO variables to a bounded integer variable."""

    name: str
    upper_bound: int
    encoding: QuboEncoding
    bit_indices: list[int]
    weights: list[int]


@dataclass
class WaterAllocationQUBO:
    """Complete, self-contained QUBO representation of a discretized water allocation scenario."""

    discretized: DiscretizedScenario
    encoding: QuboEncoding
    var_names: list[str]
    encoded_flows: dict[tuple[str, DemandCategory], EncodedIntVar]
    encoded_slacks: dict[str, EncodedIntVar]
    quadratic_program: QuadraticProgram
    q_matrix: np.ndarray
    offset: float
    penalty_weights: dict[str, float]
    omitted_features: list[str] = field(default_factory=list)
    reduction_notes: list[str] = field(default_factory=list)

    @property
    def num_qubits(self) -> int:
        return len(self.var_names)

    @property
    def num_decision_qubits(self) -> int:
        return sum(len(ev.bit_indices) for ev in self.encoded_flows.values())

    @property
    def num_slack_qubits(self) -> int:
        return sum(len(ev.bit_indices) for ev in self.encoded_slacks.values())

    def evaluate_binary_vector(self, vec: np.ndarray) -> float:
        """Evaluate exact QUBO objective x^T Q x + offset for binary vector x in {0, 1}^n."""
        v = np.asarray(vec, dtype=float)
        return float(v @ self.q_matrix @ v + self.offset)

    def decode_binary_vector(self, vec: np.ndarray) -> tuple[dict[str, dict[DemandCategory, float]], list[str]]:
        """Decode binary vector into edge flows (MLD) and flag encoding-level violations (e.g. one-hot)."""
        sc = self.discretized.scenario
        q_mld = self.discretized.quantum_mld
        encoding_issues: list[str] = []

        flows: dict[str, dict[DemandCategory, float]] = {
            e.id: {c: 0.0 for c in CATEGORIES} for e in sc.edges
        }
        for (eid, cat), ev in self.encoded_flows.items():
            if ev.encoding == "onehot":
                active_bits = sum(int(round(vec[idx])) for idx in ev.bit_indices)
                if active_bits != 1:
                    encoding_issues.append(
                        f"One-hot variable {ev.name} has {active_bits} active bits (expected 1)."
                    )
            val_units = sum(int(round(vec[idx])) * w for idx, w in zip(ev.bit_indices, ev.weights))
            flows[eid][cat] = float(val_units * q_mld)

        return flows, encoding_issues

    @staticmethod
    def qiskit_bitstring_to_vector(bitstring: str, num_vars: int) -> np.ndarray:
        """Convert Qiskit little-endian bitstring ('q_{n-1}...q_0') to vector [x_0, ..., x_{n-1}]."""
        clean = bitstring.replace(" ", "").strip()
        if len(clean) != num_vars:
            raise ValueError(f"Expected bitstring length {num_vars}, got {len(clean)} ('{bitstring}').")
        # Qiskit orders qubit 0 at the rightmost character of bitstring
        return np.array([int(clean[-1 - i]) for i in range(num_vars)], dtype=int)


def _bounded_binary_weights(upper_bound: int) -> list[int]:
    """Return binary-power weights summing to exactly upper_bound (covers every integer in [0, upper_bound])."""
    if upper_bound <= 0:
        return []
    weights: list[int] = []
    remaining = upper_bound
    power = 1
    while remaining >= power:
        weights.append(power)
        remaining -= power
        power *= 2
    if remaining > 0:
        weights.append(remaining)
    return weights


def build_water_allocation_qubo(
    scenario: ScenarioConfig,
    encoding: QuboEncoding = "binary",
    onehot_max_ub: int = 4,
) -> WaterAllocationQUBO:
    """Build a genuine QUBO for the discretized water allocation model with derived penalty bounds.

    Every linear, quadratic, and constraint penalty coefficient is computed explicitly from
    the scenario parameters so that:
      1. Essential household priority strictly dominates secondary objectives; and
      2. Constraint penalties strictly exceed the maximum per-unit objective improvement.
    """
    disc = DiscretizedScenario.from_scenario(scenario)
    sc = disc.scenario
    cats = disc.categories

    omitted_features: list[str] = []
    reduction_notes: list[str] = []

    if sc.allow_losses and any(m.loss_fraction > 0 for m in sc.intermediate_nodes):
        raise ValueError(
            "Fractional intermediate-node losses are not supported in the exact integer QUBO "
            "formulation; disable allow_losses or set loss_fraction=0."
        )
    if sc.max_operating_budget is not None:
        omitted_features.append(
            "max_operating_budget inequality is omitted from the QUBO (verified post-hoc instead)."
        )
    if any(z.min_essential_service_ratio > 0 for z in sc.zones):
        omitted_features.append(
            "Hard min_essential_service_ratio floor is checked post-hoc in verification rather than "
            "as a separate QUBO slack constraint."
        )

    # Pre-compute tight upper bound U_{e, cat} on every active edge & category
    # For direct source->zone edges, U <= min(edge_cap, source_supply, zone_cat_demand).
    # For edges touching intermediate nodes, U <= min(edge_cap, total_supply).
    total_supply_u = sum(disc.supply_units.values())
    source_ids = {s.id for s in sc.sources}
    zone_ids = {z.id for z in sc.zones}

    flow_ubs: dict[tuple[str, DemandCategory], int] = {}
    for edge in sc.edges:
        if not edge.active or disc.edge_cap_units[edge.id] == 0:
            continue
        src_cap = disc.supply_units[edge.source_id] if edge.source_id in source_ids else total_supply_u
        for cat in cats:
            tgt_cap = disc.demand_units[edge.target_id][cat] if edge.target_id in zone_ids else total_supply_u
            ub = min(disc.edge_cap_units[edge.id], src_cap, tgt_cap)
            if ub > 0:
                flow_ubs[(edge.id, cat)] = ub

    var_names: list[str] = []
    encoded_flows: dict[tuple[str, DemandCategory], EncodedIntVar] = {}
    encoded_slacks: dict[str, EncodedIntVar] = {}

    def _alloc_var(name: str, ub: int, use_encoding: QuboEncoding) -> EncodedIntVar:
        if use_encoding == "onehot":
            if ub > onehot_max_ub:
                raise ValueError(
                    f"One-hot encoding requested for '{name}' with upper bound {ub} > {onehot_max_ub}. "
                    "Increase flow_quantum_mld or use 'binary' encoding."
                )
            indices: list[int] = []
            weights: list[int] = []
            for v in range(ub + 1):
                bname = f"{name}_oh_{v}"
                indices.append(len(var_names))
                var_names.append(bname)
                weights.append(v)
            return EncodedIntVar(name=name, upper_bound=ub, encoding="onehot", bit_indices=indices, weights=weights)
        weights = _bounded_binary_weights(ub)
        indices = []
        for k in range(len(weights)):
            bname = f"{name}_b{k}"
            indices.append(len(var_names))
            var_names.append(bname)
        return EncodedIntVar(name=name, upper_bound=ub, encoding="binary", bit_indices=indices, weights=weights)

    for (eid, cat), ub in flow_ubs.items():
        encoded_flows[(eid, cat)] = _alloc_var(f"x_{eid}_{cat}", ub, encoding)

    # Identify active constraints and allocate slack variables only where needed
    # 1. Source supply constraints: sum_{e in out(s), cat} x_{e,cat} <= S_s
    source_constraints: list[tuple[str, list[EncodedIntVar], int]] = []
    for src in sc.sources:
        s_cap = disc.supply_units[src.id]
        evs = [
            encoded_flows[(e.id, cat)]
            for e in sc.edges
            if e.source_id == src.id
            for cat in cats
            if (e.id, cat) in encoded_flows
        ]
        max_lhs = sum(ev.upper_bound for ev in evs)
        if evs and max_lhs > s_cap:
            slack = _alloc_var(f"slk_src_{src.id}", s_cap, "binary")
            encoded_slacks[slack.name] = slack
            source_constraints.append((src.id, evs + [slack], s_cap))
        elif evs:
            reduction_notes.append(f"Source {src.id} constraint redundant (max flow {max_lhs} <= {s_cap}).")

    # 2. Edge capacity constraints: sum_cat x_{e,cat} <= C_e
    # Note: if an edge originates at a source s whose supply S_s <= C_e and source constraint is enforced,
    # the edge capacity constraint is mathematically implied by the source supply constraint!
    edge_constraints: list[tuple[str, list[EncodedIntVar], int]] = []
    for edge in sc.edges:
        c_cap = disc.edge_cap_units[edge.id]
        evs = [encoded_flows[(edge.id, cat)] for cat in cats if (edge.id, cat) in encoded_flows]
        max_lhs = sum(ev.upper_bound for ev in evs)
        dominated_by_source = (
            edge.source_id in source_ids and disc.supply_units[edge.source_id] <= c_cap
        )
        if dominated_by_source:
            reduction_notes.append(
                f"Edge {edge.id} capacity ({c_cap}) implied by source {edge.source_id} supply ({disc.supply_units[edge.source_id]})."
            )
            continue
        if len(evs) > 1 and max_lhs > c_cap:
            slack = _alloc_var(f"slk_edge_{edge.id}", c_cap, "binary")
            encoded_slacks[slack.name] = slack
            edge_constraints.append((edge.id, evs + [slack], c_cap))

    # 3. Zone demand upper bounds: sum_{e in in(z)} x_{e,cat} <= D_{z,cat}
    demand_constraints: list[tuple[str, list[EncodedIntVar], int]] = []
    for zone in sc.zones:
        for cat in cats:
            d_cap = disc.demand_units[zone.id][cat]
            evs = [
                encoded_flows[(e.id, cat)]
                for e in sc.edges
                if e.target_id == zone.id and (e.id, cat) in encoded_flows
            ]
            max_lhs = sum(ev.upper_bound for ev in evs)
            if len(evs) > 1 and max_lhs > d_cap:
                slack = _alloc_var(f"slk_dem_{zone.id}_{cat}", d_cap, "binary")
                encoded_slacks[slack.name] = slack
                demand_constraints.append((f"{zone.id}_{cat}", evs + [slack], d_cap))

    # 4. Intermediate node flow conservation (equality -> no slack needed!)
    conservation_constraints: list[tuple[str, list[EncodedIntVar], list[EncodedIntVar]]] = []
    mid_cap_constraints: list[tuple[str, list[EncodedIntVar], int]] = []
    for mid in sc.intermediate_nodes:
        in_edges = [e for e in sc.edges if e.target_id == mid.id]
        out_edges = [e for e in sc.edges if e.source_id == mid.id]
        for cat in cats:
            in_evs = [encoded_flows[(e.id, cat)] for e in in_edges if (e.id, cat) in encoded_flows]
            out_evs = [encoded_flows[(e.id, cat)] for e in out_edges if (e.id, cat) in encoded_flows]
            if in_evs or out_evs:
                conservation_constraints.append((f"{mid.id}_{cat}", in_evs, out_evs))
        m_cap = disc.intermediate_cap_units[mid.id]
        if m_cap is not None:
            all_in = [
                encoded_flows[(e.id, cat)]
                for e in in_edges
                for cat in cats
                if (e.id, cat) in encoded_flows
            ]
            if sum(ev.upper_bound for ev in all_in) > m_cap:
                slack = _alloc_var(f"slk_mid_{mid.id}", m_cap, "binary")
                encoded_slacks[slack.name] = slack
                mid_cap_constraints.append((mid.id, all_in + [slack], m_cap))

    # --- Analytical Penalty & Priority Weights ---
    # Cost term per unit flow: c_e * quantum * cost_scale
    cost_scale = 0.05
    max_unit_cost = max((e.cost_per_mld * disc.quantum_mld * cost_scale for e in sc.edges), default=0.0)
    w_o = float(sc.other_weight)
    w_a = float(sc.agri_weight)

    pos_ess_zones = [z for z in sc.zones if disc.demand_units[z.id]["essential"] > 0]
    n_pos = len(pos_ess_zones)
    # Pairwise squared ratio fairness: sum_{a<b} (d_a/D_a - d_b/D_b)^2
    # Maximum possible total fairness term is n_pos*(n_pos-1)/2 (when ratios alternate 0 and 1).
    fair_coeff = float(sc.fairness_lambda) if (sc.fairness_policy == "fairness_aware" and n_pos >= 2) else 0.0
    max_fair_total = fair_coeff * (n_pos * (n_pos - 1) / 2.0)

    # Guarantee 1 unit of essential demand strictly beats ANY combination of:
    # - 1 unit of other/agri demand,
    # - full fairness swing, and
    # - delivery cost difference across all flow.
    max_total_other_gain = w_o * sum(disc.demand_units[z.id].get("other", 0) for z in sc.zones)
    max_total_agri_gain = w_a * sum(disc.demand_units[z.id].get("agricultural", 0) for z in sc.zones)
    max_cost_swing = max_unit_cost * total_supply_u
    # Per-unit essential priority weight strictly greater than max possible secondary gain per unit sacrificed
    w_e = math.ceil(max(w_o, w_a) + max_fair_total + max_cost_swing) + 5.0

    # Constraint penalty P_const must exceed the max objective reduction from violating a constraint by 1 unit
    # Violating a constraint by 1 unit can at most save w_e (essential) + max_unit_cost + max_fair_step
    max_fair_step = fair_coeff * max(0, n_pos - 1)
    p_constraint = math.ceil(w_e + max_unit_cost + max_fair_step) + 10.0

    # One-hot penalty must exceed max objective gain of turning on extra bits inside one encoded integer
    max_oh_ub = max((ev.upper_bound for ev in encoded_flows.values() if ev.encoding == "onehot"), default=1)
    p_onehot = math.ceil(max_oh_ub * (w_e + p_constraint)) + 10.0

    penalty_weights = {
        "w_essential_per_unit": w_e,
        "w_other_per_unit": w_o,
        "w_agri_per_unit": w_a,
        "fairness_quadratic_coeff": fair_coeff,
        "cost_scale": cost_scale,
        "p_constraint": p_constraint,
        "p_onehot": p_onehot,
        "max_total_other_gain": max_total_other_gain,
        "max_total_agri_gain": max_total_agri_gain,
    }

    # --- Assemble Q matrix (n x n) and constant offset ---
    n = len(var_names)
    q_mat = np.zeros((n, n), dtype=float)
    offset = 0.0

    def _add_linear(idx: int, coeff: float) -> None:
        q_mat[idx, idx] += coeff

    def _add_quad(i: int, j: int, coeff: float) -> None:
        if i == j:
            q_mat[i, i] += coeff
        elif i < j:
            q_mat[i, j] += coeff
        else:
            q_mat[j, i] += coeff

    def _add_squared_linear(terms: list[tuple[int, float]], rhs: float, weight: float) -> None:
        """Add weight * (sum_{(idx, c)} c * b_idx - rhs)^2 to (q_mat, offset)."""
        nonlocal offset
        offset += weight * (rhs ** 2)
        for idx, c in terms:
            _add_linear(idx, weight * (c ** 2 - 2.0 * rhs * c))
        for a in range(len(terms)):
            ia, ca = terms[a]
            for b in range(a + 1, len(terms)):
                ib, cb = terms[b]
                _add_quad(ia, ib, weight * 2.0 * ca * cb)

    # 1. Shortage & delivery cost terms
    for zone in sc.zones:
        in_edges = [e for e in sc.edges if e.target_id == zone.id]
        for cat in cats:
            dem_u = disc.demand_units[zone.id][cat]
            if dem_u == 0:
                continue
            w_cat = w_e if cat == "essential" else (w_o if cat == "other" else w_a)
            offset += w_cat * dem_u
            for edge in in_edges:
                ev = encoded_flows.get((edge.id, cat))
                if ev is not None:
                    for idx, wt in zip(ev.bit_indices, ev.weights):
                        _add_linear(idx, -w_cat * wt)

    for (eid, cat), ev in encoded_flows.items():
        edge_obj = next(e for e in sc.edges if e.id == eid)
        unit_cost = edge_obj.cost_per_mld * disc.quantum_mld * cost_scale
        if unit_cost != 0.0:
            for idx, wt in zip(ev.bit_indices, ev.weights):
                _add_linear(idx, unit_cost * wt)

    # 2. Quadratic fairness term: fair_coeff * sum_{a < b} (d_a/D_a - d_b/D_b)^2
    if fair_coeff > 0.0:
        zone_terms: dict[str, list[tuple[int, float]]] = {}
        for zone in pos_ess_zones:
            dem_u = float(disc.demand_units[zone.id]["essential"])
            terms: list[tuple[int, float]] = []
            for edge in sc.edges:
                if edge.target_id == zone.id and (edge.id, "essential") in encoded_flows:
                    ev = encoded_flows[(edge.id, "essential")]
                    for idx, wt in zip(ev.bit_indices, ev.weights):
                        terms.append((idx, float(wt) / dem_u))
            zone_terms[zone.id] = terms

        for ia in range(len(pos_ess_zones)):
            for ib in range(ia + 1, len(pos_ess_zones)):
                za, zb = pos_ess_zones[ia].id, pos_ess_zones[ib].id
                diff_terms = list(zone_terms[za]) + [(idx, -c) for idx, c in zone_terms[zb]]
                _add_squared_linear(diff_terms, rhs=0.0, weight=fair_coeff)

    # 3. Constraint penalties
    def _evs_to_terms(evs: list[EncodedIntVar]) -> list[tuple[int, float]]:
        out: list[tuple[int, float]] = []
        for ev in evs:
            for idx, wt in zip(ev.bit_indices, ev.weights):
                out.append((idx, float(wt)))
        return out

    for _, evs, rhs in source_constraints:
        _add_squared_linear(_evs_to_terms(evs), rhs=float(rhs), weight=p_constraint)

    for _, evs, rhs in edge_constraints:
        _add_squared_linear(_evs_to_terms(evs), rhs=float(rhs), weight=p_constraint)

    for _, evs, rhs in demand_constraints:
        _add_squared_linear(_evs_to_terms(evs), rhs=float(rhs), weight=p_constraint)

    for _, evs, rhs in mid_cap_constraints:
        _add_squared_linear(_evs_to_terms(evs), rhs=float(rhs), weight=p_constraint)

    for _, in_evs, out_evs in conservation_constraints:
        terms = _evs_to_terms(in_evs) + [(idx, -wt) for idx, wt in _evs_to_terms(out_evs)]
        _add_squared_linear(terms, rhs=0.0, weight=p_constraint)

    # 4. One-hot exclusivity penalties (sum_v y_v - 1)^2
    for ev in encoded_flows.values():
        if ev.encoding == "onehot":
            terms = [(idx, 1.0) for idx in ev.bit_indices]
            _add_squared_linear(terms, rhs=1.0, weight=p_onehot)

    # --- Mirror exact QUBO into Qiskit QuadraticProgram ---
    qp = QuadraticProgram(name=f"AquaQ_{sc.id}")
    for vname in var_names:
        qp.binary_var(name=vname)

    linear_dict: dict[str, float] = {}
    quad_dict: dict[tuple[str, str], float] = {}
    for i in range(n):
        if abs(q_mat[i, i]) > 1e-12:
            linear_dict[var_names[i]] = float(q_mat[i, i])
        for j in range(i + 1, n):
            if abs(q_mat[i, j]) > 1e-12:
                quad_dict[(var_names[i], var_names[j])] = float(q_mat[i, j])

    qp.minimize(constant=float(offset), linear=linear_dict, quadratic=quad_dict)

    return WaterAllocationQUBO(
        discretized=disc,
        encoding=encoding,
        var_names=var_names,
        encoded_flows=encoded_flows,
        encoded_slacks=encoded_slacks,
        quadratic_program=qp,
        q_matrix=q_mat,
        offset=float(offset),
        penalty_weights=penalty_weights,
        omitted_features=omitted_features,
        reduction_notes=reduction_notes,
    )


def enumerate_qubo_exact(
    qubo_spec: WaterAllocationQUBO,
    max_qubits: int = 18,
) -> dict[str, Any]:
    """Exhaustively evaluate all 2^n binary vectors in vectorized NumPy to verify QUBO exactness."""
    n = qubo_spec.num_qubits
    if n > max_qubits:
        return {
            "status": "SKIPPED_TOO_LARGE",
            "num_qubits": n,
            "max_qubits": max_qubits,
            "message": f"QUBO has {n} qubits (> {max_qubits} exact enumeration cap).",
        }

    num_states = 1 << n
    ints = np.arange(num_states, dtype=np.uint32)
    # Bit matrix shape: (num_states, n), bit j corresponds to variable j
    bits = ((ints[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(float)

    # Evaluate x^T Q x + offset for all 2^n states in vectorized form
    energies = np.einsum("si,ij,sj->s", bits, qubo_spec.q_matrix, bits) + qubo_spec.offset
    best_idx = int(np.argmin(energies))
    best_energy = float(energies[best_idx])
    best_vec = bits[best_idx].astype(int)

    sc = qubo_spec.discretized.scenario
    flows_mld, enc_issues = qubo_spec.decode_binary_vector(best_vec)
    is_feasible, violations, z_del, z_unm, z_rat = verify_allocation(sc, flows_mld)
    fm = compute_fairness_metrics(sc, z_del, z_unm, z_rat)

    # Also find top 5 distinct energies for landscape diagnostics
    order = np.argsort(energies)[:5]
    top_candidates = []
    for idx in order:
        vec = bits[int(idx)].astype(int)
        f_mld, e_iss = qubo_spec.decode_binary_vector(vec)
        ok, viols, _, _, _ = verify_allocation(sc, f_mld)
        top_candidates.append(
            {
                "energy": float(energies[int(idx)]),
                "feasible": bool(ok and not e_iss),
                "violations": len(viols) + len(e_iss),
                "bitstring": "".join(str(b) for b in reversed(vec.tolist())),
            }
        )

    result = AllocationResult(
        solver_name="Exact QUBO Ground State",
        status="OPTIMAL" if (is_feasible and not enc_issues) else "INFEASIBLE_GROUND_STATE",
        is_feasible=bool(is_feasible and not enc_issues),
        is_optimal=bool(is_feasible and not enc_issues),
        objective_value=best_energy,
        edge_flows_mld=flows_mld,
        zone_delivered_mld=z_del,
        zone_unmet_mld=z_unm,
        zone_service_ratios=z_rat,
        fairness_metrics=fm,
        violations=violations,
        runtime_sec=0.0,
        stage_details={
            "num_states_evaluated": num_states,
            "encoding_issues": enc_issues,
            "top_candidates": top_candidates,
        },
        solver_params={"encoding": qubo_spec.encoding, "num_qubits": n},
    )
    return {
        "status": "OK",
        "num_qubits": n,
        "num_states": num_states,
        "best_energy": best_energy,
        "result": result,
    }
