"""Scene data for the illustrative 3D allocation-flow animation.

What is real and what is not:
- Every flow, capacity, utilisation, quality class, service and shortage value comes from the
  solved HydraQ problem (CP-SAT result plus model inputs). Nothing is interpolated or invented.
- Route shapes are schematic model corridors (source -> demand zone). The model's links are
  synthetic corridors with no key to the supplied KML pipe segments, so they are never drawn
  on real pipe geometry; the KML is shown separately as geographic context.
- Particle count is derived from allocated MLD (visual emphasis only). Particle speed, jitter
  ("turbulence") and arc height are display settings, not velocity, pressure or travel time.
  They live under `display` and are never labelled as physical quantities.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from hydraq.ui_charts import node_label, sector_breakdown_df, zone_breakdown_df

AT_CAPACITY_PCT = 99.5  # a link counts as constrained when the solver fills it to this share of capacity
MLD_PER_PARTICLE = 15.0
MIN_PARTICLES, MAX_PARTICLES = 2, 16


def particle_count(flow_mld: float) -> int:
    """Visual density only: more particles for more allocated MLD; none for an unused link."""
    if flow_mld <= 1e-3:
        return 0
    return int(min(MAX_PARTICLES, max(MIN_PARTICLES, round(flow_mld / MLD_PER_PARTICLE))))


def link_state(flow_mld: float, capacity_mld: float) -> str:
    if flow_mld <= 1e-3:
        return "inactive"
    if capacity_mld and 100 * flow_mld / capacity_mld >= AT_CAPACITY_PCT:
        return "constrained"
    return "active"


def _spread(count: int, half: float) -> list[float]:
    return [0.0] if count == 1 else [half - 2 * half * i / (count - 1) for i in range(count)]


def build_flow_scene(problem, result, baseline_result=None, context: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    """JSON-ready scene: nodes, model links and sectors with their solved values, plus labelled context."""
    if not (result.is_feasible and result.fairness is not None):
        raise ValueError(f"No feasible allocation to animate (solver status {result.status}).")
    sources, zones = problem.active_sources(), problem.active_zones()
    nodes: list[dict[str, Any]] = []
    for source, y in zip(sources, _spread(len(sources), 1.0)):
        reuse = source.quality_class == "treated_nonpotable"
        used = float(result.source_used_mld.get(source.source_id, 0.0))
        nodes.append({
            "id": source.source_id, "kind": "source", "label": node_label(source.source_id), "name": source.source_name,
            "pos": [-1.25, round(y, 4), 0.18 if reuse else 0.0], "quality": source.quality_class, "data_status": source.data_status,
            "used_mld": round(used, 2), "available_mld": round(float(source.available_mld), 2),
            "baseline_used_mld": None if baseline_result is None else round(float(baseline_result.source_used_mld.get(source.source_id, 0.0)), 2),
        })
    zone_rows = {row["Zone ID"]: row for row in zone_breakdown_df(problem, result).to_dict("records")}
    base_zone_rows = {} if baseline_result is None else {row["Zone ID"]: row for row in zone_breakdown_df(problem, baseline_result).to_dict("records")}
    for zone, y in zip(zones, _spread(len(zones), 0.9)):
        row = zone_rows[zone.zone_id]
        base = base_zone_rows.get(zone.zone_id)
        nodes.append({
            "id": zone.zone_id, "kind": "zone", "label": node_label(zone.zone_id), "name": zone.zone_name,
            "pos": [1.25, round(y, 4), 0.0], "data_status": zone.data_status, "geography": zone.geography_type,
            "demand_mld": row["Normal Demand (MLD)"], "delivered_mld": row["Delivered (MLD)"], "shortage_mld": row["Shortage (MLD)"],
            "critical_min_mld": row["Critical Min (MLD)"], "service_pct": row["Overall Service (%)"],
            "baseline_service_pct": None if base is None else base["Overall Service (%)"],
        })
    positions = {n["id"]: n["pos"] for n in nodes}
    links = []
    for index, link in enumerate(problem.active_links()):
        if link.from_node not in positions or link.to_node not in positions:
            continue
        flow = float(result.link_flows_mld.get(link.link_id, 0.0))
        capacity = float(link.capacity_mld)
        links.append({
            "id": link.link_id, "from": link.from_node, "to": link.to_node,
            "from_label": node_label(link.from_node), "to_label": node_label(link.to_node),
            "flow_mld": round(flow, 2), "capacity_mld": round(capacity, 2),
            "utilization_pct": round(100 * flow / capacity, 1) if capacity else None,
            "quality": link.quality_class, "data_status": link.data_status, "state": link_state(flow, capacity),
            "baseline_flow_mld": None if baseline_result is None else round(float(baseline_result.link_flows_mld.get(link.link_id, 0.0)), 2),
            # display-only encodings
            "particles": particle_count(flow),
            "arc": round(0.22 + 0.11 * (index % 4), 3),
        })
    sectors = sector_breakdown_df(problem, result)
    base_sectors = None if baseline_result is None else sector_breakdown_df(problem, baseline_result).set_index("Sector")
    sector_rows = []
    for row in sectors.to_dict("records"):
        sector_rows.append({
            "name": row["Sector"], "demand_mld": row["Normal Demand (MLD)"], "served_mld": row["Total Served (MLD)"],
            "potable_mld": row["Potable Served (MLD)"], "reuse_mld": row["Non-Potable TTRO Served (MLD)"],
            "shortage_mld": row["Shortage (MLD)"], "service_pct": row["Service (%)"], "critical_coverage_pct": row["Critical Coverage (%)"],
            "baseline_service_pct": None if base_sectors is None else float(base_sectors.loc[row["Sector"], "Service (%)"]),
        })
    fm = result.fairness
    scene = {
        "nodes": nodes, "links": links, "sectors": sector_rows,
        "totals": {"supply_mld": round(fm.total_available_supply_mld, 1), "demand_mld": round(fm.total_demand_mld, 1),
                   "delivered_mld": round(fm.total_delivered_mld, 1), "shortage_mld": round(fm.total_shortage_mld, 1),
                   "critical_coverage_pct": round(fm.critical_coverage_pct, 1), "jain": round(fm.residential_jains_index, 3)},
        "status": result.status, "solve_seconds": round(float(result.runtime_sec or 0.0), 3),
        "scenario": problem.scenario_name, "scope": problem.scope,
        "context": _context_nodes(context or {}, positions),
        "display": {"note": "Particle count follows allocated MLD; speed, jitter and arc height are display settings only.",
                    "mld_per_particle": MLD_PER_PARTICLE},
    }
    return scene


def _context_nodes(context: dict[str, pd.DataFrame], positions: dict[str, list[float]]) -> list[dict[str, Any]]:
    """Reservoirs and treatment plants as labelled context glyphs. No flow is modelled through them.

    City lakes sit beside the reservoir source, whose model record is "Surface Reservoirs via WTPs
    (City Lakes)". Combined totals and Veeranam (a separate source) are left out of that group.
    Treatment plants are not nodes of the solved network, so they stand apart in their own row.
    """
    items: list[dict[str, Any]] = []
    anchor = positions.get("WS_RESERVOIRS")
    reservoirs = context.get("reservoirs")
    if anchor is not None and reservoirs is not None and not reservoirs.empty:
        lakes = reservoirs[~reservoirs["reservoir_name"].str.contains("Combined|Veeranam", case=False)]
        lakes = lakes.sort_values("observation_date").groupby("reservoir_name", sort=False).tail(1).to_dict("records")
        for i, row in enumerate(lakes):
            angle = math.pi * (0.2 + 0.6 * i / max(1, len(lakes) - 1))
            items.append({"kind": "reservoir", "label": str(row["reservoir_name"]),
                          "detail": f"Storage {row['storage_mcft']:,.0f} of {row['capacity_mcft']:,.0f} MCFT on {row['observation_date']} ({row['data_status']} snapshot, not live)",
                          "pos": [round(anchor[0] - 0.5 * math.sin(angle), 4), round(anchor[1] + 0.45 * math.cos(angle), 4), 0.05]})
    plants = context.get("treatment")
    if plants is not None and not plants.empty:
        rows = plants.to_dict("records")
        for i, row in enumerate(rows):
            x = -1.1 + 2.2 * i / max(1, len(rows) - 1)
            items.append({"kind": "treatment", "label": str(row["facility_name"]),
                          "detail": f"Installed capacity {row['capacity_mld']:,.0f} MLD ({row['data_status']}, {row['observation_date']})",
                          "pos": [round(x, 4), 1.55, 0.0]})
    return items
