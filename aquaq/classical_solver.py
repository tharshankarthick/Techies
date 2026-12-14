"""Classical OR-Tools CP-SAT multi-stage optimizer and exhaustive reference verifier."""

from __future__ import annotations

import time
from typing import Any

from ortools.sat.python import cp_model

from aquaq.metrics import compute_fairness_metrics, verify_allocation
from aquaq.models import (
    AllocationResult,
    CATEGORIES,
    DemandCategory,
    DiscretizedScenario,
    ScenarioConfig,
)


def _diagnose_infeasibility(disc: DiscretizedScenario) -> str:
    """Explain why hard constraints made the scenario infeasible without relaxing them."""
    sc = disc.scenario
    reasons: list[str] = []
    total_supply_u = sum(disc.supply_units.values())
    total_min_ess_u = sum(disc.min_essential_units.values())
    if total_min_ess_u > total_supply_u:
        reasons.append(
            f"Minimum required essential demand ({total_min_ess_u * disc.quantum_mld:.1f} MLD) "
            f"exceeds total available supply ({total_supply_u * disc.quantum_mld:.1f} MLD)."
        )
    for z in sc.zones:
        min_u = disc.min_essential_units[z.id]
        if min_u > 0:
            in_cap_u = sum(disc.edge_cap_units[e.id] for e in sc.edges if e.target_id == z.id and e.active)
            if in_cap_u < min_u:
                reasons.append(
                    f"Zone '{z.id}' requires at least {min_u * disc.quantum_mld:.1f} MLD, "
                    f"but active incoming edge capacity is only {in_cap_u * disc.quantum_mld:.1f} MLD."
                )
    if sc.max_operating_budget is not None:
        reasons.append(
            f"Operating budget cap ({sc.max_operating_budget:.2f}) may prevent meeting minimum "
            "essential requirements."
        )
    if not reasons:
        reasons.append(
            "Combined network capacity, intermediate flow conservation, and minimum service floors "
            "have no feasible integer flow."
        )
    return " ".join(reasons)


def _build_base_cpsat(disc: DiscretizedScenario) -> tuple[
    cp_model.CpModel,
    dict[tuple[str, DemandCategory], cp_model.IntVar],
    dict[tuple[str, DemandCategory], cp_model.IntVar],
    dict[tuple[str, DemandCategory], cp_model.IntVar],
]:
    sc = disc.scenario
    model = cp_model.CpModel()
    cats = disc.categories

    x: dict[tuple[str, DemandCategory], cp_model.IntVar] = {}
    d: dict[tuple[str, DemandCategory], cp_model.IntVar] = {}
    u: dict[tuple[str, DemandCategory], cp_model.IntVar] = {}

    max_supply = max(disc.supply_units.values(), default=0)
    for edge in sc.edges:
        cap = disc.edge_cap_units[edge.id]
        for cat in cats:
            ub = min(cap, max_supply) if edge.active else 0
            var = model.NewIntVar(0, ub, f"x_{edge.id}_{cat}")
            x[(edge.id, cat)] = var
            if not edge.active:
                model.Add(var == 0)

    # Edge capacity
    for edge in sc.edges:
        model.Add(sum(x[(edge.id, cat)] for cat in cats) <= disc.edge_cap_units[edge.id])

    # Source supply limits
    for src in sc.sources:
        out_vars = [x[(e.id, cat)] for e in sc.edges if e.source_id == src.id for cat in cats]
        if out_vars:
            model.Add(sum(out_vars) <= disc.supply_units[src.id])

    # Intermediate flow conservation (no double-counting)
    for mid in sc.intermediate_nodes:
        in_edges = [e for e in sc.edges if e.target_id == mid.id]
        out_edges = [e for e in sc.edges if e.source_id == mid.id]
        for cat in cats:
            in_expr = sum(x[(e.id, cat)] for e in in_edges) if in_edges else 0
            out_expr = sum(x[(e.id, cat)] for e in out_edges) if out_edges else 0
            if sc.allow_losses and mid.loss_fraction > 0:
                retention_pm = int(round((1.0 - mid.loss_fraction) * 1000))
                model.Add(out_expr * 1000 == in_expr * retention_pm)
            else:
                model.Add(in_expr == out_expr)
        mid_cap = disc.intermediate_cap_units[mid.id]
        if mid_cap is not None and in_edges:
            model.Add(sum(x[(e.id, cat)] for e in in_edges for cat in cats) <= mid_cap)

    # Demand zone balance & min essential service floor
    for zone in sc.zones:
        in_edges = [e for e in sc.edges if e.target_id == zone.id]
        for cat in cats:
            dem = disc.demand_units[zone.id][cat]
            d_var = model.NewIntVar(0, dem, f"d_{zone.id}_{cat}")
            u_var = model.NewIntVar(0, dem, f"u_{zone.id}_{cat}")
            in_expr = sum(x[(e.id, cat)] for e in in_edges) if in_edges else 0
            model.Add(d_var == in_expr)
            model.Add(d_var + u_var == dem)
            d[(zone.id, cat)] = d_var
            u[(zone.id, cat)] = u_var

        min_ess = disc.min_essential_units[zone.id]
        if min_ess > 0:
            model.Add(d[(zone.id, "essential")] >= min_ess)

    # Optional operating budget
    if sc.max_operating_budget is not None:
        budget_scaled = int(round(sc.max_operating_budget * 100))
        model.Add(
            sum(disc.edge_cost_scaled[e.id] * x[(e.id, cat)] for e in sc.edges for cat in cats)
            <= budget_scaled
        )

    return model, x, d, u


def solve_classical_cpsat(
    scenario: ScenarioConfig,
    time_limit_sec: float = 10.0,
    num_workers: int = 1,
) -> AllocationResult:
    """Solve the multi-stage water allocation problem using OR-Tools CP-SAT.

    Stage 1: Minimize total unmet essential household demand.
    Stage 2: Preserve Stage 1 optimum, minimize weighted unmet other & agri demand.
    Stage 3: Preserve Stages 1 & 2, optimize selected policy (efficiency_first or fairness_aware).
    """
    t0 = time.perf_counter()
    try:
        disc = DiscretizedScenario.from_scenario(scenario)
    except Exception as exc:
        return AllocationResult(
            solver_name="OR-Tools CP-SAT",
            status="MODEL_INVALID",
            is_feasible=False,
            is_optimal=False,
            objective_value=None,
            edge_flows_mld={},
            zone_delivered_mld={},
            zone_unmet_mld={},
            zone_service_ratios={},
            fairness_metrics=None,
            violations=[],
            runtime_sec=time.perf_counter() - t0,
            error_message=str(exc),
        )

    sc = disc.scenario
    cats = disc.categories
    model, x, d, u = _build_base_cpsat(disc)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.5, float(time_limit_sec) / 3.0)
    solver.parameters.num_search_workers = max(1, int(num_workers))
    solver.parameters.random_seed = int(sc.seed)

    # --- STAGE 1: Minimize unmet essential demand ---
    ess_unmet_expr = sum(u[(z.id, "essential")] for z in sc.zones)
    model.Minimize(ess_unmet_expr)
    status1 = solver.Solve(model)

    if status1 == cp_model.INFEASIBLE:
        return AllocationResult(
            solver_name="OR-Tools CP-SAT",
            status="INFEASIBLE",
            is_feasible=False,
            is_optimal=False,
            objective_value=None,
            edge_flows_mld={e.id: {c: 0.0 for c in CATEGORIES} for e in sc.edges},
            zone_delivered_mld={z.id: {c: 0.0 for c in CATEGORIES} for z in sc.zones},
            zone_unmet_mld={z.id: {c: z.demand_for_category(c) for c in CATEGORIES} for z in sc.zones},
            zone_service_ratios={z.id: {c: None for c in CATEGORIES} for z in sc.zones},
            fairness_metrics=None,
            violations=[],
            runtime_sec=time.perf_counter() - t0,
            solver_params={"time_limit_sec": time_limit_sec, "flow_quantum_mld": disc.quantum_mld},
            error_message=_diagnose_infeasibility(disc),
        )

    if status1 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        status_name = solver.StatusName(status1)
        return AllocationResult(
            solver_name="OR-Tools CP-SAT",
            status=status_name,
            is_feasible=False,
            is_optimal=False,
            objective_value=None,
            edge_flows_mld={},
            zone_delivered_mld={},
            zone_unmet_mld={},
            zone_service_ratios={},
            fairness_metrics=None,
            violations=[],
            runtime_sec=time.perf_counter() - t0,
            solver_params={"time_limit_sec": time_limit_sec, "flow_quantum_mld": disc.quantum_mld},
            error_message=f"Stage 1 solver terminated with status {status_name}.",
        )

    stage1_val = int(round(solver.ObjectiveValue()))
    model.Add(ess_unmet_expr <= stage1_val)

    # --- STAGE 2: Minimize weighted unmet other & agricultural demand ---
    w_o = int(round(sc.other_weight * 100))
    w_a = int(round(sc.agri_weight * 100))
    sec_terms = []
    if "other" in cats:
        sec_terms.extend(w_o * u[(z.id, "other")] for z in sc.zones)
    if "agricultural" in cats:
        sec_terms.extend(w_a * u[(z.id, "agricultural")] for z in sc.zones)

    status2 = cp_model.OPTIMAL
    stage2_val = 0
    if sec_terms:
        sec_expr = sum(sec_terms)
        model.Minimize(sec_expr)
        status2 = solver.Solve(model)
        if status2 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            status2 = cp_model.UNKNOWN
        else:
            stage2_val = int(round(solver.ObjectiveValue()))
            model.Add(sec_expr <= stage2_val)

    # --- STAGE 3: Fairness vs Efficiency + Delivery Cost ---
    total_cost_expr = sum(
        disc.edge_cost_scaled[e.id] * x[(e.id, cat)] for e in sc.edges for cat in cats
    )

    if sc.fairness_policy == "fairness_aware":
        pos_zones = [z for z in sc.zones if disc.demand_units[z.id]["essential"] > 0]
        if len(pos_zones) >= 2:
            ratios: dict[str, cp_model.IntVar] = {}
            for z in pos_zones:
                dem_u = disc.demand_units[z.id]["essential"]
                r_var = model.NewIntVar(0, 1000, f"r_{z.id}")
                model.Add(r_var * dem_u <= 1000 * d[(z.id, "essential")])
                model.Add(r_var * dem_u >= 1000 * d[(z.id, "essential")] - (dem_u - 1))
                ratios[z.id] = r_var

            r_min = model.NewIntVar(0, 1000, "r_min")
            r_max = model.NewIntVar(0, 1000, "r_max")
            for z in pos_zones:
                model.Add(r_min <= ratios[z.id])
                model.Add(r_max >= ratios[z.id])

            pair_diffs = []
            for idx_a in range(len(pos_zones)):
                for idx_b in range(idx_a + 1, len(pos_zones)):
                    za, zb = pos_zones[idx_a], pos_zones[idx_b]
                    diff = model.NewIntVar(0, 1000, f"diff_{za.id}_{zb.id}")
                    model.Add(diff >= ratios[za.id] - ratios[zb.id])
                    model.Add(diff >= ratios[zb.id] - ratios[za.id])
                    pair_diffs.append(diff)

            fair_weight = max(1, int(round(sc.fairness_lambda * 100)))
            stage3_expr = fair_weight * ((r_max - r_min) + sum(pair_diffs)) + total_cost_expr
        else:
            stage3_expr = total_cost_expr
    else:
        stage3_expr = total_cost_expr

    model.Minimize(stage3_expr)
    status3 = solver.Solve(model)
    runtime_sec = time.perf_counter() - t0

    all_optimal = (
        status1 == cp_model.OPTIMAL
        and status2 == cp_model.OPTIMAL
        and status3 == cp_model.OPTIMAL
    )
    if status3 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        status_label = solver.StatusName(status3)
        return AllocationResult(
            solver_name="OR-Tools CP-SAT",
            status=status_label,
            is_feasible=False,
            is_optimal=False,
            objective_value=None,
            edge_flows_mld={},
            zone_delivered_mld={},
            zone_unmet_mld={},
            zone_service_ratios={},
            fairness_metrics=None,
            violations=[],
            runtime_sec=runtime_sec,
            error_message=f"Stage 3 failed with status {status_label}.",
        )

    edge_flows_mld: dict[str, dict[DemandCategory, float]] = {}
    for edge in sc.edges:
        edge_flows_mld[edge.id] = {
            cat: (solver.Value(x[(edge.id, cat)]) * disc.quantum_mld if cat in cats else 0.0)
            for cat in CATEGORIES
        }

    is_feasible, violations, z_del, z_unm, z_rat = verify_allocation(sc, edge_flows_mld)
    fairness = compute_fairness_metrics(sc, z_del, z_unm, z_rat)

    total_cost_real = sum(
        edge.cost_per_mld * edge_flows_mld[edge.id][cat] for edge in sc.edges for cat in cats
    )

    return AllocationResult(
        solver_name="OR-Tools CP-SAT",
        status="OPTIMAL" if all_optimal else "FEASIBLE",
        is_feasible=is_feasible,
        is_optimal=all_optimal,
        objective_value=float(solver.ObjectiveValue()),
        edge_flows_mld=edge_flows_mld,
        zone_delivered_mld=z_del,
        zone_unmet_mld=z_unm,
        zone_service_ratios=z_rat,
        fairness_metrics=fairness,
        violations=violations,
        runtime_sec=runtime_sec,
        stage_details={
            "stage1_unmet_essential_units": stage1_val,
            "stage1_unmet_essential_mld": stage1_val * disc.quantum_mld,
            "stage2_weighted_other_agri_scaled": stage2_val,
            "stage3_objective": float(solver.ObjectiveValue()),
            "total_delivery_cost": total_cost_real,
            "discretization_notes": disc.discretization_notes,
        },
        solver_params={
            "time_limit_sec": time_limit_sec,
            "num_workers": num_workers,
            "seed": sc.seed,
            "flow_quantum_mld": disc.quantum_mld,
            "fairness_policy": sc.fairness_policy,
        },
    )


def solve_exhaustive_reference(
    scenario: ScenarioConfig,
    max_states: int = 250_000,
) -> AllocationResult:
    """Exhaustively enumerate all discretized edge flows for small instances to verify CP-SAT."""
    t0 = time.perf_counter()
    disc = DiscretizedScenario.from_scenario(scenario)
    sc = disc.scenario
    cats = disc.categories

    active_vars: list[tuple[str, DemandCategory, int]] = []
    est_states = 1
    for edge in sc.edges:
        if not edge.active or disc.edge_cap_units[edge.id] == 0:
            continue
        for cat in cats:
            ub = disc.edge_cap_units[edge.id]
            active_vars.append((edge.id, cat, ub))
            est_states *= ub + 1
            if est_states > max_states:
                return AllocationResult(
                    solver_name="Exhaustive Discrete Search",
                    status="SKIPPED_TOO_LARGE",
                    is_feasible=False,
                    is_optimal=False,
                    objective_value=None,
                    edge_flows_mld={},
                    zone_delivered_mld={},
                    zone_unmet_mld={},
                    zone_service_ratios={},
                    fairness_metrics=None,
                    violations=[],
                    runtime_sec=time.perf_counter() - t0,
                    error_message=f"Search space exceeds {max_states:,} states.",
                )

    best_key: tuple[int, float, float, float] | None = None
    best_flows: dict[str, dict[DemandCategory, float]] | None = None
    feasible_count = 0

    current: dict[tuple[str, DemandCategory], int] = {}

    def _recurse(idx: int) -> None:
        nonlocal best_key, best_flows, feasible_count
        if idx == len(active_vars):
            flows_mld = {
                e.id: {c: current.get((e.id, c), 0) * disc.quantum_mld for c in CATEGORIES}
                for e in sc.edges
            }
            ok, _, z_del, z_unm, z_rat = verify_allocation(sc, flows_mld)
            if not ok:
                return
            feasible_count += 1
            fm = compute_fairness_metrics(sc, z_del, z_unm, z_rat)
            ess_u = sum(
                disc.demand_units[z.id]["essential"] - int(round(z_del[z.id]["essential"] / disc.quantum_mld))
                for z in sc.zones
            )
            sec_u = (
                sc.other_weight * fm.total_other_unmet_mld / disc.quantum_mld
                + sc.agri_weight * fm.total_agri_unmet_mld / disc.quantum_mld
            )
            if sc.fairness_policy == "fairness_aware":
                pos = [z_rat[z.id]["essential"] for z in sc.zones if z_rat[z.id]["essential"] is not None]
                r_int = [int(round(r * 1000)) for r in pos]
                spread = (max(r_int) - min(r_int)) if len(r_int) >= 2 else 0
                pair_sum = sum(
                    abs(r_int[a] - r_int[b])
                    for a in range(len(r_int))
                    for b in range(a + 1, len(r_int))
                )
                fair_score = float(spread + pair_sum)
            else:
                fair_score = 0.0
            cost = sum(e.cost_per_mld * flows_mld[e.id][c] for e in sc.edges for c in cats)
            key = (ess_u, round(sec_u, 6), fair_score, round(cost, 6))
            if best_key is None or key < best_key:
                best_key = key
                best_flows = flows_mld
            return

        eid, cat, ub = active_vars[idx]
        for val in range(ub + 1):
            current[(eid, cat)] = val
            _recurse(idx + 1)

    _recurse(0)
    runtime_sec = time.perf_counter() - t0
    if best_flows is None:
        return AllocationResult(
            solver_name="Exhaustive Discrete Search",
            status="INFEASIBLE",
            is_feasible=False,
            is_optimal=False,
            objective_value=None,
            edge_flows_mld={},
            zone_delivered_mld={},
            zone_unmet_mld={},
            zone_service_ratios={},
            fairness_metrics=None,
            violations=[],
            runtime_sec=runtime_sec,
            error_message="No feasible discrete allocation found in exhaustive search.",
        )

    ok, violations, z_del, z_unm, z_rat = verify_allocation(sc, best_flows)
    fm = compute_fairness_metrics(sc, z_del, z_unm, z_rat)
    return AllocationResult(
        solver_name="Exhaustive Discrete Search",
        status="OPTIMAL",
        is_feasible=ok,
        is_optimal=True,
        objective_value=float(best_key[0]) if best_key else None,
        edge_flows_mld=best_flows,
        zone_delivered_mld=z_del,
        zone_unmet_mld=z_unm,
        zone_service_ratios=z_rat,
        fairness_metrics=fm,
        violations=violations,
        runtime_sec=runtime_sec,
        stage_details={"feasible_configurations_checked": feasible_count},
    )


def solve_simple_greedy_baseline(scenario: ScenarioConfig) -> AllocationResult:
    """Baseline A: Simple transparent greedy heuristic (cheapest active paths, essential-first).

    Routes water greedily along lowest-cost active direct source->zone (or 2-hop via intermediate)
    paths in discrete flow-quantum steps without global optimization or fairness balancing.
    """
    t0 = time.perf_counter()
    disc = DiscretizedScenario.from_scenario(scenario)
    sc = disc.scenario
    cats = disc.categories

    rem_src = dict(disc.supply_units)
    rem_edge = dict(disc.edge_cap_units)
    rem_mid = {m.id: disc.intermediate_cap_units[m.id] for m in sc.intermediate_nodes}
    rem_dem = {z.id: dict(disc.demand_units[z.id]) for z in sc.zones}
    flows_u: dict[str, dict[DemandCategory, int]] = {
        e.id: {c: 0 for c in CATEGORIES} for e in sc.edges
    }

    src_ids = {s.id for s in sc.sources}
    zone_ids = {z.id for z in sc.zones}
    mid_ids = {m.id for m in sc.intermediate_nodes}

    # Build candidate paths: 1-hop (e,) and 2-hop (e_in, e_out) through intermediate nodes
    paths: list[tuple[float, tuple[str, ...], str, str]] = []
    for e in sc.edges:
        if not e.active:
            continue
        if e.source_id in src_ids and e.target_id in zone_ids:
            paths.append((e.cost_per_mld, (e.id,), e.source_id, e.target_id))
        elif e.source_id in src_ids and e.target_id in mid_ids:
            for e2 in sc.edges:
                if e2.active and e2.source_id == e.target_id and e2.target_id in zone_ids:
                    paths.append((e.cost_per_mld + e2.cost_per_mld, (e.id, e2.id), e.source_id, e2.target_id))

    paths.sort(key=lambda item: item[0])

    for cat in cats:
        for _, edge_ids, sid, zid in paths:
            avail_src = rem_src[sid]
            avail_dem = rem_dem[zid][cat]
            avail_edges = min(rem_edge[eid] for eid in edge_ids)
            avail_mid = avail_src
            if len(edge_ids) == 2:
                mid_id = next(e.target_id for e in sc.edges if e.id == edge_ids[0])
                mcap = rem_mid[mid_id]
                if mcap is not None:
                    avail_mid = mcap
            take = min(avail_src, avail_dem, avail_edges, avail_mid)
            if take <= 0:
                continue
            rem_src[sid] -= take
            rem_dem[zid][cat] -= take
            for eid in edge_ids:
                rem_edge[eid] -= take
                flows_u[eid][cat] += take
            if len(edge_ids) == 2:
                mid_id = next(e.target_id for e in sc.edges if e.id == edge_ids[0])
                if rem_mid[mid_id] is not None:
                    rem_mid[mid_id] -= take  # type: ignore[operator]

    flows_mld = {
        eid: {c: flows_u[eid][c] * disc.quantum_mld for c in CATEGORIES} for eid in flows_u
    }
    ok, violations, z_del, z_unm, z_rat = verify_allocation(sc, flows_mld)
    fm = compute_fairness_metrics(sc, z_del, z_unm, z_rat)
    return AllocationResult(
        solver_name="Simple Greedy Baseline",
        status="FEASIBLE_HEURISTIC" if ok else "INFEASIBLE_HEURISTIC",
        is_feasible=ok,
        is_optimal=False,
        objective_value=None,
        edge_flows_mld=flows_mld,
        zone_delivered_mld=z_del,
        zone_unmet_mld=z_unm,
        zone_service_ratios=z_rat,
        fairness_metrics=fm,
        violations=violations,
        runtime_sec=time.perf_counter() - t0,
        stage_details={"policy": "Lowest-cost active path greedy essential-first (no fairness balancing)"},
        solver_params={"flow_quantum_mld": disc.quantum_mld},
    )
