"""Independent constraint verification and interpretable fairness metrics."""

from __future__ import annotations

import math
from typing import Mapping

from aquaq.models import (
    CATEGORIES,
    ConstraintViolation,
    DemandCategory,
    FairnessMetrics,
    ScenarioConfig,
)


def verify_allocation(
    scenario: ScenarioConfig,
    edge_flows_mld: Mapping[str, Mapping[DemandCategory, float]],
    tol: float = 1e-6,
) -> tuple[
    bool,
    list[ConstraintViolation],
    dict[str, dict[DemandCategory, float]],
    dict[str, dict[DemandCategory, float]],
    dict[str, dict[DemandCategory, float | None]],
]:
    """Independently verify any candidate edge-flow allocation against scenario constraints.

    Computes zone deliveries solely from incoming edges to demand zones (preventing
    double-counting through intermediate nodes) and reports every physical or policy
    constraint violation without silently repairing anything.
    """
    scenario.validate()
    violations: list[ConstraintViolation] = []
    enabled_cats = scenario.enabled_categories()

    # 1. Non-negativity, active status, and edge capacity
    for edge in scenario.edges:
        flows = edge_flows_mld.get(edge.id, {})
        edge_total = 0.0
        for cat in CATEGORIES:
            val = float(flows.get(cat, 0.0))
            if val < -tol:
                violations.append(
                    ConstraintViolation(
                        constraint_type="non_negativity",
                        entity_id=edge.id,
                        message=f"Edge '{edge.id}' category '{cat}' has negative flow {val:.4f} MLD.",
                        excess_mld=abs(val),
                    )
                )
            if cat not in enabled_cats and val > tol:
                violations.append(
                    ConstraintViolation(
                        constraint_type="disabled_category",
                        entity_id=edge.id,
                        message=f"Edge '{edge.id}' carries disabled category '{cat}' ({val:.4f} MLD).",
                        excess_mld=val,
                    )
                )
            edge_total += max(0.0, val)

        effective_cap = edge.capacity_mld if edge.active else 0.0
        if not edge.active and edge_total > tol:
            violations.append(
                ConstraintViolation(
                    constraint_type="disabled_edge",
                    entity_id=edge.id,
                    message=f"Disabled edge '{edge.id}' carries {edge_total:.4f} MLD.",
                    excess_mld=edge_total,
                )
            )
        elif edge_total > effective_cap + tol:
            excess = edge_total - effective_cap
            violations.append(
                ConstraintViolation(
                    constraint_type="edge_capacity",
                    entity_id=edge.id,
                    message=(
                        f"Edge '{edge.id}' total flow {edge_total:.4f} MLD exceeds capacity "
                        f"{effective_cap:.4f} MLD."
                    ),
                    excess_mld=excess,
                )
            )

    # 2. Source supply limits
    for src in scenario.sources:
        outflow = sum(
            max(0.0, float(edge_flows_mld.get(e.id, {}).get(cat, 0.0)))
            for e in scenario.edges
            if e.source_id == src.id
            for cat in CATEGORIES
        )
        if outflow > src.supply_mld + tol:
            excess = outflow - src.supply_mld
            violations.append(
                ConstraintViolation(
                    constraint_type="source_supply",
                    entity_id=src.id,
                    message=(
                        f"Source '{src.id}' outflow {outflow:.4f} MLD exceeds available supply "
                        f"{src.supply_mld:.4f} MLD."
                    ),
                    excess_mld=excess,
                )
            )

    # 3. Intermediate node flow conservation and throughput limits
    for mid in scenario.intermediate_nodes:
        total_in = 0.0
        total_out = 0.0
        retention = (1.0 - mid.loss_fraction) if scenario.allow_losses else 1.0
        for cat in enabled_cats:
            in_cat = sum(
                max(0.0, float(edge_flows_mld.get(e.id, {}).get(cat, 0.0)))
                for e in scenario.edges
                if e.target_id == mid.id
            )
            out_cat = sum(
                max(0.0, float(edge_flows_mld.get(e.id, {}).get(cat, 0.0)))
                for e in scenario.edges
                if e.source_id == mid.id
            )
            total_in += in_cat
            total_out += out_cat
            expected_out = retention * in_cat
            if abs(out_cat - expected_out) > tol:
                violations.append(
                    ConstraintViolation(
                        constraint_type="flow_conservation",
                        entity_id=mid.id,
                        message=(
                            f"Intermediate node '{mid.id}' ({cat}) conservation violated: "
                            f"expected out {expected_out:.4f} MLD, got {out_cat:.4f} MLD."
                        ),
                        excess_mld=abs(out_cat - expected_out),
                    )
                )
        if mid.capacity_mld is not None and total_in > mid.capacity_mld + tol:
            violations.append(
                ConstraintViolation(
                    constraint_type="intermediate_capacity",
                    entity_id=mid.id,
                    message=(
                        f"Intermediate node '{mid.id}' throughput {total_in:.4f} MLD exceeds "
                        f"capacity {mid.capacity_mld:.4f} MLD."
                    ),
                    excess_mld=total_in - mid.capacity_mld,
                )
            )

    # 4. Demand zone balance, no over-allocation, and minimum essential service floor
    zone_delivered: dict[str, dict[DemandCategory, float]] = {}
    zone_unmet: dict[str, dict[DemandCategory, float]] = {}
    zone_ratios: dict[str, dict[DemandCategory, float | None]] = {}

    for zone in scenario.zones:
        z_del: dict[DemandCategory, float] = {}
        z_unm: dict[DemandCategory, float] = {}
        z_rat: dict[DemandCategory, float | None] = {}

        for cat in CATEGORIES:
            demand = zone.demand_for_category(cat) if cat in enabled_cats else 0.0
            delivered = sum(
                max(0.0, float(edge_flows_mld.get(e.id, {}).get(cat, 0.0)))
                for e in scenario.edges
                if e.target_id == zone.id
            )
            if delivered > demand + tol:
                violations.append(
                    ConstraintViolation(
                        constraint_type="demand_overallocation",
                        entity_id=zone.id,
                        message=(
                            f"Zone '{zone.id}' ({cat}) delivered {delivered:.4f} MLD exceeds "
                            f"demand {demand:.4f} MLD."
                        ),
                        excess_mld=delivered - demand,
                    )
                )
            unmet = max(0.0, demand - delivered)
            z_del[cat] = delivered
            z_unm[cat] = unmet
            z_rat[cat] = (min(1.0, delivered / demand) if demand > tol else None)

        ess_dem = zone.essential_demand_mld
        if ess_dem > tol and zone.min_essential_service_ratio > 0.0:
            ratio = z_del["essential"] / ess_dem
            if ratio + 1e-6 < zone.min_essential_service_ratio:
                req_mld = zone.min_essential_service_ratio * ess_dem
                violations.append(
                    ConstraintViolation(
                        constraint_type="min_essential_service_ratio",
                        entity_id=zone.id,
                        message=(
                            f"Zone '{zone.id}' essential ratio {ratio:.3f} is below required "
                            f"minimum {zone.min_essential_service_ratio:.3f} ({req_mld:.2f} MLD)."
                        ),
                        excess_mld=max(0.0, req_mld - z_del["essential"]),
                    )
                )

        zone_delivered[zone.id] = z_del
        zone_unmet[zone.id] = z_unm
        zone_ratios[zone.id] = z_rat

    # 5. Optional operating cost budget
    if scenario.max_operating_budget is not None:
        total_cost = sum(
            e.cost_per_mld * max(0.0, float(edge_flows_mld.get(e.id, {}).get(cat, 0.0)))
            for e in scenario.edges
            for cat in CATEGORIES
        )
        if total_cost > scenario.max_operating_budget + tol:
            violations.append(
                ConstraintViolation(
                    constraint_type="operating_budget",
                    entity_id="network",
                    message=(
                        f"Total delivery cost {total_cost:.2f} exceeds budget "
                        f"{scenario.max_operating_budget:.2f}."
                    ),
                    excess_mld=total_cost - scenario.max_operating_budget,
                )
            )

    return len(violations) == 0, violations, zone_delivered, zone_unmet, zone_ratios


def compute_fairness_metrics(
    scenario: ScenarioConfig,
    zone_delivered_mld: Mapping[str, Mapping[DemandCategory, float]],
    zone_unmet_mld: Mapping[str, Mapping[DemandCategory, float]],
    zone_service_ratios: Mapping[str, Mapping[DemandCategory, float | None]],
) -> FairnessMetrics:
    """Compute interpretable fairness and deficit metrics across demand zones."""
    ess_ratios: list[float] = []
    zero_ess = 0
    total_ess_dem = 0.0
    total_ess_del = 0.0
    total_ess_unmet = 0.0
    total_other_unmet = 0.0
    total_agri_unmet = 0.0
    total_delivered = 0.0

    enabled = set(scenario.enabled_categories())

    for z in scenario.zones:
        d_map = zone_delivered_mld[z.id]
        u_map = zone_unmet_mld[z.id]
        r_map = zone_service_ratios[z.id]

        total_ess_dem += z.essential_demand_mld
        total_ess_del += d_map.get("essential", 0.0)
        total_ess_unmet += u_map.get("essential", 0.0)
        if "other" in enabled:
            total_other_unmet += u_map.get("other", 0.0)
        if "agricultural" in enabled:
            total_agri_unmet += u_map.get("agricultural", 0.0)
        total_delivered += sum(d_map.get(c, 0.0) for c in enabled)

        r_ess = r_map.get("essential")
        if r_ess is None:
            zero_ess += 1
        else:
            ess_ratios.append(float(r_ess))

    n = len(ess_ratios)
    if n == 0:
        mean_r = 1.0
        min_r = 1.0
        max_r = 1.0
        range_r = 0.0
        std_r = 0.0
        jains = 1.0
    else:
        mean_r = sum(ess_ratios) / n
        min_r = min(ess_ratios)
        max_r = max(ess_ratios)
        range_r = max_r - min_r
        var_r = sum((r - mean_r) ** 2 for r in ess_ratios) / n
        std_r = math.sqrt(var_r)
        sum_sq = sum(r * r for r in ess_ratios)
        if sum_sq <= 1e-12:
            # All active zones received 0 essential water: equal but zero service
            jains = 1.0
        else:
            jains = (sum(ess_ratios) ** 2) / (n * sum_sq)

    total_supply = sum(s.supply_mld for s in scenario.sources)
    util = (total_delivered / total_supply) if total_supply > 1e-9 else 0.0

    return FairnessMetrics(
        active_essential_zones=n,
        zero_demand_essential_zones=zero_ess,
        mean_essential_ratio=mean_r,
        min_essential_ratio=min_r,
        max_essential_ratio=max_r,
        range_essential_ratio=range_r,
        std_essential_ratio=std_r,
        jains_fairness_index=jains,
        total_essential_demand_mld=total_ess_dem,
        total_essential_delivered_mld=total_ess_del,
        total_essential_unmet_mld=total_ess_unmet,
        total_other_unmet_mld=total_other_unmet,
        total_agri_unmet_mld=total_agri_unmet,
        total_delivered_mld=total_delivered,
        total_available_supply_mld=total_supply,
        supply_utilization_ratio=util,
    )
