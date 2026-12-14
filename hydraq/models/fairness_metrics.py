"""Multi-sector fairness, critical-coverage, and shortage evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from hydraq.models.water_network import HydraQProblem, SECTOR_PRIORITY_ORDER, SectorName


@dataclass
class HydraQFairnessReport:
    total_demand_mld: float
    total_critical_minimum_mld: float
    total_available_supply_mld: float
    total_delivered_mld: float
    total_shortage_mld: float
    total_critical_shortage_mld: float
    critical_coverage_pct: float
    overall_satisfaction_pct: float
    sector_service_ratios: dict[SectorName, float | None]
    sector_critical_coverage: dict[SectorName, float | None]
    zone_service_ratios: dict[str, float | None]
    residential_zone_min_ratio: float
    residential_zone_max_ratio: float
    residential_zone_range: float
    residential_jains_index: float
    potable_used_mld: float
    nonpotable_ttro_used_mld: float
    source_utilization_pct: float
    fairness_note: str = (
        "Sector service ratios compare served/demand within sectors. Equal percentage across "
        "unlike sectors (e.g., hospitals vs industry) is not equitable; residential equity is "
        "measured across comparable GCC residential zones."
    )


def evaluate_hydraq_allocation(
    problem: HydraQProblem,
    served_potable_mld: Mapping[tuple[str, SectorName], float],
    served_nonpotable_mld: Mapping[tuple[str, SectorName], float],
    link_flows_mld: Mapping[str, float],
) -> HydraQFairnessReport:
    """Compute sector, zone, critical-coverage, quality-mix, and fairness metrics."""
    demands = problem.active_demands()
    sources = problem.active_sources()
    links = problem.active_links()
    src_quality = {s.source_id: s.quality_class for s in sources}

    total_dem = sum(d.normal_demand_mld for d in demands)
    total_crit = sum(d.critical_minimum_mld for d in demands)
    total_sup = sum(s.available_mld for s in sources)

    total_del = 0.0
    total_crit_short = 0.0

    sec_dem: dict[SectorName, float] = {s: 0.0 for s in SECTOR_PRIORITY_ORDER}
    sec_del: dict[SectorName, float] = {s: 0.0 for s in SECTOR_PRIORITY_ORDER}
    sec_crit: dict[SectorName, float] = {s: 0.0 for s in SECTOR_PRIORITY_ORDER}
    sec_crit_cov: dict[SectorName, float] = {s: 0.0 for s in SECTOR_PRIORITY_ORDER}

    zone_dem: dict[str, float] = {}
    zone_del: dict[str, float] = {}
    res_zone_ratios: list[float] = []

    for d in demands:
        key = (d.zone_id, d.sector)
        del_total = served_potable_mld.get(key, 0.0) + served_nonpotable_mld.get(key, 0.0)
        total_del += del_total
        crit_met = min(d.critical_minimum_mld, del_total)
        crit_short = max(0.0, d.critical_minimum_mld - del_total)
        total_crit_short += crit_short

        sec_dem[d.sector] += d.normal_demand_mld
        sec_del[d.sector] += del_total
        sec_crit[d.sector] += d.critical_minimum_mld
        sec_crit_cov[d.sector] += crit_met

        zone_dem[d.zone_id] = zone_dem.get(d.zone_id, 0.0) + d.normal_demand_mld
        zone_del[d.zone_id] = zone_del.get(d.zone_id, 0.0) + del_total

        if d.sector == "residential" and d.normal_demand_mld > 1e-9:
            res_zone_ratios.append(min(1.0, del_total / d.normal_demand_mld))

    sector_ratios: dict[SectorName, float | None] = {
        s: (sec_del[s] / sec_dem[s] if sec_dem[s] > 1e-9 else None) for s in SECTOR_PRIORITY_ORDER
    }
    sector_crit_cov_ratio: dict[SectorName, float | None] = {
        s: (sec_crit_cov[s] / sec_crit[s] if sec_crit[s] > 1e-9 else None) for s in SECTOR_PRIORITY_ORDER
    }
    zone_ratios: dict[str, float | None] = {
        zid: (zone_del[zid] / zone_dem[zid] if zone_dem[zid] > 1e-9 else None) for zid in zone_dem
    }

    if res_zone_ratios:
        r_min = min(res_zone_ratios)
        r_max = max(res_zone_ratios)
        r_rng = r_max - r_min
        sq = sum(r * r for r in res_zone_ratios)
        jains = 1.0 if sq <= 1e-12 else (sum(res_zone_ratios) ** 2) / (len(res_zone_ratios) * sq)
    else:
        r_min = r_max = 1.0
        r_rng = 0.0
        jains = 1.0

    pot_used = sum(
        link_flows_mld.get(l.link_id, 0.0)
        for l in links
        if src_quality.get(l.from_node) == "potable"
    )
    nonpot_used = sum(
        link_flows_mld.get(l.link_id, 0.0)
        for l in links
        if src_quality.get(l.from_node) == "treated_nonpotable"
    )

    return HydraQFairnessReport(
        total_demand_mld=total_dem,
        total_critical_minimum_mld=total_crit,
        total_available_supply_mld=total_sup,
        total_delivered_mld=total_del,
        total_shortage_mld=max(0.0, total_dem - total_del),
        total_critical_shortage_mld=total_crit_short,
        critical_coverage_pct=(100.0 * max(0.0, total_crit - total_crit_short) / total_crit) if total_crit > 1e-9 else 100.0,
        overall_satisfaction_pct=(100.0 * total_del / total_dem) if total_dem > 1e-9 else 100.0,
        sector_service_ratios=sector_ratios,
        sector_critical_coverage=sector_crit_cov_ratio,
        zone_service_ratios=zone_ratios,
        residential_zone_min_ratio=r_min,
        residential_zone_max_ratio=r_max,
        residential_zone_range=r_rng,
        residential_jains_index=jains,
        potable_used_mld=pot_used,
        nonpotable_ttro_used_mld=nonpot_used,
        source_utilization_pct=(100.0 * total_del / total_sup) if total_sup > 1e-9 else 0.0,
    )
