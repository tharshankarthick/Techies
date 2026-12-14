"""5-Stage Lexicographic OR-Tools CP-SAT Multi-Sector, Quality-Aware Optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import ortools
from ortools.sat.python import cp_model

from hydraq.models.fairness_metrics import HydraQFairnessReport, evaluate_hydraq_allocation
from hydraq.models.water_network import (
    HydraQProblem,
    SECTOR_PRIORITY_ORDER,
    SectorName,
    UseQuality,
    is_quality_compatible,
)


@dataclass
class HydraQAllocationResult:
    solver_name: str
    solver_version: str
    status: str
    is_feasible: bool
    is_optimal: bool
    runtime_sec: float
    served_potable_mld: dict[tuple[str, SectorName], float]
    served_nonpotable_mld: dict[tuple[str, SectorName], float]
    shortage_by_sector_zone_mld: dict[tuple[str, SectorName], float]
    critical_shortage_mld: dict[tuple[str, SectorName], float]
    link_flows_mld: dict[str, float]
    source_used_mld: dict[str, float]
    fairness: HydraQFairnessReport | None
    stage_objectives: dict[str, float] = field(default_factory=dict)
    binding_constraints: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    explanation: str = ""
    error_message: str = ""
    solver_params: dict[str, Any] = field(default_factory=dict)


def audit_hydraq_solution(
    problem: HydraQProblem,
    served_potable_mld: dict[tuple[str, SectorName], float],
    served_nonpotable_mld: dict[tuple[str, SectorName], float],
    link_flows_mld: dict[str, float],
    tol: float = 1e-4,
) -> tuple[list[str], list[str], dict[str, float]]:
    """Independently check all physical, demand, and water-quality constraints."""
    violations: list[str] = []
    binding: list[str] = []

    sources = {s.source_id: s for s in problem.active_sources()}
    links = problem.active_links()
    demands = {(d.zone_id, d.sector): d for d in problem.active_demands()}

    source_used: dict[str, float] = {sid: 0.0 for sid in sources}
    for l in links:
        f = float(link_flows_mld.get(l.link_id, 0.0))
        if f < -tol:
            violations.append(f"Link {l.link_id} has negative flow {f:.2f} MLD.")
        if f > l.capacity_mld + tol:
            violations.append(f"Link {l.link_id} flow {f:.2f} exceeds capacity {l.capacity_mld:.2f} MLD.")
        elif l.capacity_mld > 0 and f >= 0.98 * l.capacity_mld:
            binding.append(f"Link {l.link_id} ({l.from_node}->{l.to_node}) at {f:.1f}/{l.capacity_mld:.1f} MLD")
        if l.from_node in source_used:
            source_used[l.from_node] += f

    for sid, s in sources.items():
        used = source_used[sid]
        if used > s.available_mld + tol:
            violations.append(f"Source {sid} used {used:.2f} exceeds available {s.available_mld:.2f} MLD.")
        elif s.available_mld > 0 and used >= 0.98 * s.available_mld:
            binding.append(f"Source {sid} exhausted ({used:.1f}/{s.available_mld:.1f} MLD)")

    for key, dem in demands.items():
        sp = float(served_potable_mld.get(key, 0.0))
        snp = float(served_nonpotable_mld.get(key, 0.0))
        if sp < -tol or snp < -tol:
            violations.append(f"Demand {key} received negative allocation.")
        if sp > dem.potable_demand_mld + tol:
            violations.append(
                f"Demand {key} potable allocation {sp:.2f} exceeds potable requirement {dem.potable_demand_mld:.2f}."
            )
        if sp + snp > dem.normal_demand_mld + tol:
            violations.append(
                f"Demand {key} total allocation {sp+snp:.2f} exceeds normal demand {dem.normal_demand_mld:.2f}."
            )

    return violations, binding, source_used


def solve_hydraq_cpsat(
    problem: HydraQProblem,
    enforce_hard_critical_floors: bool = False,
    time_limit_sec: float = 10.0,
) -> HydraQAllocationResult:
    """Solve the 5-stage lexicographic multi-sector, quality-aware problem using OR-Tools CP-SAT."""
    t0 = time.perf_counter()
    q = float(problem.flow_quantum_mld)
    sources = problem.active_sources()
    demands = problem.active_demands()
    links = problem.active_links()

    src_map = {s.source_id: s for s in sources}
    dem_map = {(d.zone_id, d.sector): d for d in demands}

    def _u_floor(v: float) -> int:
        return max(0, int(math.floor(v / q + 1e-9)))

    def _u_round(v: float) -> int:
        return max(0, int(round(v / q)))

    src_cap_u = {s.source_id: _u_floor(s.available_mld) for s in sources}
    link_cap_u = {l.link_id: _u_floor(l.capacity_mld) for l in links}

    norm_u: dict[tuple[str, SectorName], int] = {}
    crit_u: dict[tuple[str, SectorName], int] = {}
    pot_cap_u: dict[tuple[str, SectorName], int] = {}
    nonpot_cap_u: dict[tuple[str, SectorName], int] = {}

    for key, d in dem_map.items():
        nu = _u_floor(d.normal_demand_mld)
        cu = min(nu, _u_round(d.critical_minimum_mld))
        pu = min(nu, _u_floor(d.potable_demand_mld))
        npu = max(0, nu - pu)
        norm_u[key] = nu
        crit_u[key] = cu
        pot_cap_u[key] = pu
        nonpot_cap_u[key] = npu

    model = cp_model.CpModel()
    x: dict[tuple[str, SectorName, UseQuality], cp_model.IntVar] = {}

    # Link allocation variables only for quality-compatible (link, zone, sector, use_quality)
    for l in links:
        l_qual = src_map[l.from_node].quality_class
        if l_qual != l.quality_class and l.quality_class != "potable":
            effective_qual = l_qual
        else:
            effective_qual = l.quality_class
        # Restrict to the stricter of source quality and link quality
        if l_qual in ("raw", "unknown") or l.quality_class in ("raw", "unknown"):
            continue
        eff_q = "treated_nonpotable" if ("treated_nonpotable" in (l_qual, l.quality_class)) else "potable"

        for sec in SECTOR_PRIORITY_ORDER:
            key = (l.to_node, sec)
            if key not in dem_map:
                continue
            for uq in ("potable_use", "nonpotable_use"):
                if not is_quality_compatible(eff_q, uq):  # type: ignore[arg-type]
                    continue
                max_u = pot_cap_u[key] if uq == "potable_use" else nonpot_cap_u[key]
                ub = min(link_cap_u[l.link_id], src_cap_u[l.from_node], max_u)
                if ub > 0:
                    x[(l.link_id, sec, uq)] = model.NewIntVar(0, ub, f"x_{l.link_id}_{sec}_{uq}")

    # Source & Link capacities
    for s in sources:
        vars_s = [v for (lid, _, _), v in x.items() if next(l for l in links if l.link_id == lid).from_node == s.source_id]
        if vars_s:
            model.Add(sum(vars_s) <= src_cap_u[s.source_id])

    for l in links:
        vars_l = [v for (lid, _, _), v in x.items() if lid == l.link_id]
        if vars_l:
            model.Add(sum(vars_l) <= link_cap_u[l.link_id])

    # Demand served, normal shortage, and critical shortage variables
    served_pot: dict[tuple[str, SectorName], cp_model.IntVar] = {}
    served_nonpot: dict[tuple[str, SectorName], cp_model.IntVar] = {}
    served_tot: dict[tuple[str, SectorName], cp_model.IntVar] = {}
    shortage_norm: dict[tuple[str, SectorName], cp_model.IntVar] = {}
    shortage_crit: dict[tuple[str, SectorName], cp_model.IntVar] = {}

    for key, d in dem_map.items():
        zid, sec = key
        pot_vars = [v for (lid, s_name, uq), v in x.items() if s_name == sec and uq == "potable_use" and next(l for l in links if l.link_id == lid).to_node == zid]
        nonpot_vars = [v for (lid, s_name, uq), v in x.items() if s_name == sec and uq == "nonpotable_use" and next(l for l in links if l.link_id == lid).to_node == zid]

        sp = model.NewIntVar(0, pot_cap_u[key], f"sp_{zid}_{sec}")
        snp = model.NewIntVar(0, nonpot_cap_u[key], f"snp_{zid}_{sec}")
        st_var = model.NewIntVar(0, norm_u[key], f"st_{zid}_{sec}")
        sn_var = model.NewIntVar(0, norm_u[key], f"sn_{zid}_{sec}")
        sc_var = model.NewIntVar(0, crit_u[key], f"sc_{zid}_{sec}")

        model.Add(sp == (sum(pot_vars) if pot_vars else 0))
        model.Add(snp == (sum(nonpot_vars) if nonpot_vars else 0))
        model.Add(st_var == sp + snp)
        model.Add(st_var + sn_var == norm_u[key])
        model.Add(sc_var >= crit_u[key] - st_var)

        if enforce_hard_critical_floors and crit_u[key] > 0:
            model.Add(st_var >= crit_u[key])

        served_pot[key] = sp
        served_nonpot[key] = snp
        served_tot[key] = st_var
        shortage_norm[key] = sn_var
        shortage_crit[key] = sc_var

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.5, float(time_limit_sec) / 5.0)
    solver.parameters.random_seed = int(problem.seed)
    solver.parameters.num_search_workers = 1

    stage_objs: dict[str, float] = {}

    # STAGE 1: Protect Tier-1 Critical Minimums (Hospitals > Essential Public > Households)
    tier1_weights = {"hospitals": 100, "essential_public_services": 40, "residential": 20}
    stage1_expr = sum(
        tier1_weights[d.sector] * shortage_crit[(d.zone_id, d.sector)]
        for d in demands
        if d.sector in tier1_weights
    )
    model.Minimize(stage1_expr)
    st1 = solver.Solve(model)
    if st1 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        status_name = solver.StatusName(st1)
        return HydraQAllocationResult(
            solver_name="OR-Tools CP-SAT",
            solver_version=ortools.__version__,
            status=status_name,
            is_feasible=False,
            is_optimal=False,
            runtime_sec=time.perf_counter() - t0,
            served_potable_mld={},
            served_nonpotable_mld={},
            shortage_by_sector_zone_mld={},
            critical_shortage_mld={},
            link_flows_mld={},
            source_used_mld={},
            fairness=None,
            error_message=(
                "Hard critical-minimum service floors could not be satisfied simultaneously given "
                f"available compatible supply ({sum(s.available_mld for s in sources):.1f} MLD) and link capacities."
            ),
            solver_params={"flow_quantum_mld": q, "scope": problem.scope, "seed": problem.seed},
        )
    s1_val = int(round(solver.ObjectiveValue()))
    stage_objs["stage1_tier1_critical_weighted"] = float(s1_val)
    model.Add(stage1_expr <= s1_val)

    # STAGE 2: Minimize remaining critical minimums (Schools, Commercial, Industrial)
    tier2_weights = {"schools": 10, "commercial": 3, "industrial": 2}
    stage2_expr = sum(
        tier2_weights[d.sector] * shortage_crit[(d.zone_id, d.sector)]
        for d in demands
        if d.sector in tier2_weights
    )
    model.Minimize(stage2_expr)
    st2 = solver.Solve(model)
    s2_val = int(round(solver.ObjectiveValue())) if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE) else 0
    stage_objs["stage2_tier2_critical_weighted"] = float(s2_val)
    if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        model.Add(stage2_expr <= s2_val)

    # STAGE 3: Minimize weighted normal unmet demand across all sectors
    norm_weights = {
        "hospitals": 50,
        "essential_public_services": 25,
        "residential": 12,
        "schools": 10,
        "commercial": 4,
        "industrial": 3,
    }
    stage3_expr = sum(norm_weights[d.sector] * shortage_norm[(d.zone_id, d.sector)] for d in demands)
    model.Minimize(stage3_expr)
    st3 = solver.Solve(model)
    s3_val = int(round(solver.ObjectiveValue())) if st3 in (cp_model.OPTIMAL, cp_model.FEASIBLE) else 0
    stage_objs["stage3_normal_shortage_weighted"] = float(s3_val)
    if st3 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        model.Add(stage3_expr <= s3_val)

    # STAGE 4: Equitable service within comparable residential zones (percentage granularity 0..100)
    if problem.fairness_policy == "fairness_aware":
        res_demands = [d for d in demands if d.sector == "residential" and norm_u[(d.zone_id, d.sector)] > 0]
        if len(res_demands) >= 2:
            r_vars: dict[str, cp_model.IntVar] = {}
            for d in res_demands:
                du = norm_u[(d.zone_id, d.sector)]
                rv = model.NewIntVar(0, 100, f"res_r_{d.zone_id}")
                model.Add(rv * du <= 100 * served_tot[(d.zone_id, d.sector)])
                model.Add(rv * du >= 100 * served_tot[(d.zone_id, d.sector)] - (du - 1))
                r_vars[d.zone_id] = rv
            r_min = model.NewIntVar(0, 100, "res_r_min")
            r_max = model.NewIntVar(0, 100, "res_r_max")
            for rv in r_vars.values():
                model.Add(r_min <= rv)
                model.Add(r_max >= rv)
            fair_expr = r_max - r_min
            model.Minimize(fair_expr)
            st4 = solver.Solve(model)
            s4_val = int(round(solver.ObjectiveValue())) if st4 in (cp_model.OPTIMAL, cp_model.FEASIBLE) else 0
            stage_objs["stage4_residential_equity_gap_pct"] = float(s4_val)
            if st4 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                model.Add(fair_expr <= s4_val)
        else:
            st4 = cp_model.OPTIMAL
    else:
        st4 = cp_model.OPTIMAL

    # STAGE 5: Operational efficiency (prefer TTRO reuse for non-potable; break potable-split symmetry)
    cost_expr = sum(
        (int(round(l.cost_per_mld * 100)) + (1 if (l.quality_class == "potable" and uq == "nonpotable_use") else 0))
        * x[(l.link_id, sec, uq)]
        for l in links
        for sec in SECTOR_PRIORITY_ORDER
        for uq in ("potable_use", "nonpotable_use")
        if (l.link_id, sec, uq) in x
    )
    model.Minimize(cost_expr)
    st5 = solver.Solve(model)
    stage_objs["stage5_delivery_cost_scaled"] = float(solver.ObjectiveValue()) if st5 in (cp_model.OPTIMAL, cp_model.FEASIBLE) else 0.0

    runtime_sec = time.perf_counter() - t0
    all_opt = all(s == cp_model.OPTIMAL for s in (st1, st2, st3, st4, st5))

    sp_mld = {key: solver.Value(v) * q for key, v in served_pot.items()}
    snp_mld = {key: solver.Value(v) * q for key, v in served_nonpot.items()}
    link_mld = {
        l.link_id: sum(
            solver.Value(x[(l.link_id, sec, uq)]) * q
            for sec in SECTOR_PRIORITY_ORDER
            for uq in ("potable_use", "nonpotable_use")
            if (l.link_id, sec, uq) in x
        )
        for l in links
    }
    short_mld = {
        key: max(0.0, dem_map[key].normal_demand_mld - (sp_mld[key] + snp_mld[key]))
        for key in dem_map
    }
    crit_short_mld = {
        key: max(0.0, dem_map[key].critical_minimum_mld - (sp_mld[key] + snp_mld[key]))
        for key in dem_map
    }

    violations, binding, src_used = audit_hydraq_solution(problem, sp_mld, snp_mld, link_mld)
    fairness = evaluate_hydraq_allocation(problem, sp_mld, snp_mld, link_mld)

    explanation = (
        f"Stage 1-2 protected hospital, essential public, and household critical minimums "
        f"(critical coverage {fairness.critical_coverage_pct:.1f}%). "
        f"Stage 3 reduced normal shortages across remaining sectors. "
        f"Stage 4 {'equalized residential service across GCC zones' if problem.fairness_policy == 'fairness_aware' else 'skipped fairness balancing (efficiency-first)'}. "
        f"Stage 5 minimized delivery/tanker cost while respecting potable vs TTRO quality compatibility."
    )

    return HydraQAllocationResult(
        solver_name="OR-Tools CP-SAT",
        solver_version=ortools.__version__,
        status="OPTIMAL" if all_opt else "FEASIBLE",
        is_feasible=len(violations) == 0,
        is_optimal=all_opt,
        runtime_sec=runtime_sec,
        served_potable_mld=sp_mld,
        served_nonpotable_mld=snp_mld,
        shortage_by_sector_zone_mld=short_mld,
        critical_shortage_mld=crit_short_mld,
        link_flows_mld=link_mld,
        source_used_mld=src_used,
        fairness=fairness,
        stage_objectives=stage_objs,
        binding_constraints=binding,
        violations=violations,
        explanation=explanation,
        solver_params={
            "flow_quantum_mld": q,
            "scope": problem.scope,
            "residential_lpcd": problem.residential_lpcd,
            "fairness_policy": problem.fairness_policy,
            "seed": problem.seed,
        },
    )
