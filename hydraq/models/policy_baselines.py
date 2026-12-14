"""Transparent non-optimization policy baselines for fair comparison (Section 11)."""

from __future__ import annotations

import time

from hydraq.models.allocation_model import HydraQAllocationResult, audit_hydraq_solution
from hydraq.models.fairness_metrics import evaluate_hydraq_allocation
from hydraq.models.water_network import HydraQProblem, SECTOR_PRIORITY_ORDER, SectorName, is_quality_compatible


def solve_proportional_baseline(problem: HydraQProblem) -> HydraQAllocationResult:
    """Baseline 1: Proportional allocation respecting quality compatibility and link/source limits.

    Allocates compatible supply proportionally to sector/zone demand without priority tiers.
    """
    t0 = time.perf_counter()
    sources = {s.source_id: s for s in problem.active_sources()}
    demands = {(d.zone_id, d.sector): d for d in problem.active_demands()}
    links = problem.active_links()

    rem_src = {sid: s.available_mld for sid, s in sources.items()}
    rem_link = {l.link_id: l.capacity_mld for l in links}
    rem_pot = {k: d.potable_demand_mld for k, d in demands.items()}
    rem_nonpot = {k: d.nonpotable_demand_mld for k, d in demands.items()}

    sp_mld: dict[tuple[str, SectorName], float] = {k: 0.0 for k in demands}
    snp_mld: dict[tuple[str, SectorName], float] = {k: 0.0 for k in demands}
    link_flows: dict[str, float] = {l.link_id: 0.0 for l in links}

    # Pass 1: Allocate treated_nonpotable links proportionally to non-potable demands in target zone
    # Pass 2: Allocate potable links proportionally to total remaining demands in target zone
    for pass_qual in ("treated_nonpotable", "potable"):
        for sid, src in sources.items():
            if src.quality_class != pass_qual or rem_src[sid] <= 1e-9:
                continue
            out_links = [l for l in links if l.from_node == sid and l.quality_class == pass_qual]
            # Compute proportional weights for every compatible (zone, sector, use)
            candidates: list[tuple[str, tuple[str, SectorName], str, float]] = []
            for l in out_links:
                zid = l.to_node
                for sec in SECTOR_PRIORITY_ORDER:
                    k = (zid, sec)
                    if k not in demands:
                        continue
                    if is_quality_compatible(pass_qual, "nonpotable_use") and rem_nonpot[k] > 1e-9:
                        candidates.append((l.link_id, k, "nonpotable_use", rem_nonpot[k]))
                    if is_quality_compatible(pass_qual, "potable_use") and rem_pot[k] > 1e-9:
                        candidates.append((l.link_id, k, "potable_use", rem_pot[k]))
            tot_req = sum(c[3] for c in candidates)
            if tot_req <= 1e-9:
                continue
            avail = rem_src[sid]
            scale = min(1.0, avail / tot_req)
            for lid, k, uq, req in candidates:
                want = req * scale
                take = min(want, rem_src[sid], rem_link[lid], rem_pot[k] if uq == "potable_use" else rem_nonpot[k])
                if take <= 1e-9:
                    continue
                rem_src[sid] -= take
                rem_link[lid] -= take
                link_flows[lid] += take
                if uq == "potable_use":
                    rem_pot[k] -= take
                    sp_mld[k] += take
                else:
                    rem_nonpot[k] -= take
                    snp_mld[k] += take

    short_mld = {k: max(0.0, demands[k].normal_demand_mld - (sp_mld[k] + snp_mld[k])) for k in demands}
    crit_short = {k: max(0.0, demands[k].critical_minimum_mld - (sp_mld[k] + snp_mld[k])) for k in demands}
    violations, binding, src_used = audit_hydraq_solution(problem, sp_mld, snp_mld, link_flows)
    fairness = evaluate_hydraq_allocation(problem, sp_mld, snp_mld, link_flows)

    return HydraQAllocationResult(
        solver_name="Proportional Baseline",
        solver_version="1.0",
        status="FEASIBLE_HEURISTIC" if not violations else "INFEASIBLE_HEURISTIC",
        is_feasible=len(violations) == 0,
        is_optimal=False,
        runtime_sec=time.perf_counter() - t0,
        served_potable_mld=sp_mld,
        served_nonpotable_mld=snp_mld,
        shortage_by_sector_zone_mld=short_mld,
        critical_shortage_mld=crit_short,
        link_flows_mld=link_flows,
        source_used_mld=src_used,
        fairness=fairness,
        binding_constraints=binding,
        violations=violations,
        explanation="Allocates compatible supply proportionally to demand without critical-sector priority tiers.",
    )


def solve_priority_first_baseline(problem: HydraQProblem) -> HydraQAllocationResult:
    """Baseline 2: Priority-first greedy rule (critical minimums in sector order, then remaining demand)."""
    t0 = time.perf_counter()
    sources = {s.source_id: s for s in problem.active_sources()}
    demands = {(d.zone_id, d.sector): d for d in problem.active_demands()}
    links = sorted(problem.active_links(), key=lambda l: l.cost_per_mld)

    rem_src = {sid: s.available_mld for sid, s in sources.items()}
    rem_link = {l.link_id: l.capacity_mld for l in links}
    rem_pot = {k: d.potable_demand_mld for k, d in demands.items()}
    rem_nonpot = {k: d.nonpotable_demand_mld for k, d in demands.items()}

    sp_mld: dict[tuple[str, SectorName], float] = {k: 0.0 for k in demands}
    snp_mld: dict[tuple[str, SectorName], float] = {k: 0.0 for k in demands}
    link_flows: dict[str, float] = {l.link_id: 0.0 for l in links}

    def _serve_key(k: tuple[str, SectorName], target_total: float) -> None:
        current = sp_mld[k] + snp_mld[k]
        need = max(0.0, target_total - current)
        if need <= 1e-9:
            return
        # First use treated_nonpotable for nonpotable_use, then potable
        for pass_q in ("treated_nonpotable", "potable"):
            for l in links:
                if l.to_node != k[0] or need <= 1e-9:
                    continue
                s_qual = sources[l.from_node].quality_class
                if s_qual != pass_q or not is_quality_compatible(s_qual, "nonpotable_use"):
                    continue
                cap = min(need, rem_src[l.from_node], rem_link[l.link_id], rem_nonpot[k])
                if cap > 1e-9:
                    rem_src[l.from_node] -= cap
                    rem_link[l.link_id] -= cap
                    rem_nonpot[k] -= cap
                    snp_mld[k] += cap
                    link_flows[l.link_id] += cap
                    need -= cap
            if pass_q == "potable":
                for l in links:
                    if l.to_node != k[0] or need <= 1e-9:
                        continue
                    s_qual = sources[l.from_node].quality_class
                    if s_qual != "potable":
                        continue
                    cap = min(need, rem_src[l.from_node], rem_link[l.link_id], rem_pot[k])
                    if cap > 1e-9:
                        rem_src[l.from_node] -= cap
                        rem_link[l.link_id] -= cap
                        rem_pot[k] -= cap
                        sp_mld[k] += cap
                        link_flows[l.link_id] += cap
                        need -= cap

    # Pass 1: Critical minimums in strict sector priority order
    for sec in SECTOR_PRIORITY_ORDER:
        for k, d in demands.items():
            if k[1] == sec:
                _serve_key(k, d.critical_minimum_mld)

    # Pass 2: Normal remaining demands in sector order
    for sec in SECTOR_PRIORITY_ORDER:
        for k, d in demands.items():
            if k[1] == sec:
                _serve_key(k, d.normal_demand_mld)

    short_mld = {k: max(0.0, demands[k].normal_demand_mld - (sp_mld[k] + snp_mld[k])) for k in demands}
    crit_short = {k: max(0.0, demands[k].critical_minimum_mld - (sp_mld[k] + snp_mld[k])) for k in demands}
    violations, binding, src_used = audit_hydraq_solution(problem, sp_mld, snp_mld, link_flows)
    fairness = evaluate_hydraq_allocation(problem, sp_mld, snp_mld, link_flows)

    return HydraQAllocationResult(
        solver_name="Priority-First Heuristic",
        solver_version="1.0",
        status="FEASIBLE_HEURISTIC" if not violations else "INFEASIBLE_HEURISTIC",
        is_feasible=len(violations) == 0,
        is_optimal=False,
        runtime_sec=time.perf_counter() - t0,
        served_potable_mld=sp_mld,
        served_nonpotable_mld=snp_mld,
        shortage_by_sector_zone_mld=short_mld,
        critical_shortage_mld=crit_short,
        link_flows_mld=link_flows,
        source_used_mld=src_used,
        fairness=fairness,
        binding_constraints=binding,
        violations=violations,
        explanation="Satisfies critical minimums sequentially by sector priority, then greedily fills normal demands by cost.",
    )
