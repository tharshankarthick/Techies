"""Transparent multi-sector demand estimation (CMDA LPCD norms, UDISE+ schools, beds, industrial)."""

from __future__ import annotations

from dataclasses import replace

from hydraq.models.water_network import HydraQSectorDemand, HydraQZone


def apply_demand_assumptions(
    demands: list[HydraQSectorDemand],
    zones: list[HydraQZone],
    residential_lpcd: int = 100,
    critical_lpcd: int = 50,
    population_mult: float = 1.0,
    industrial_mult: float = 1.0,
) -> list[HydraQSectorDemand]:
    """Recompute residential LPCD-based demand and apply transparent multipliers.

    Never presents planning norms (75/100/125 LPCD) as metered residential consumption.
    """
    pop_map = {z.zone_id: z.population for z in zones}
    updated: list[HydraQSectorDemand] = []

    for d in demands:
        if d.sector == "residential":
            pop = pop_map.get(d.zone_id, 0) * population_mult
            norm_mld = round(pop * float(residential_lpcd) / 1_000_000.0, 2)
            crit_mld = round(pop * float(min(critical_lpcd, residential_lpcd)) / 1_000_000.0, 2)
            max_mld = round(norm_mld * 1.25, 2)
            updated.append(
                replace(
                    d,
                    population_or_activity_basis=f"{int(round(pop)):,} people",
                    normal_demand_mld=norm_mld,
                    critical_minimum_mld=crit_mld,
                    maximum_serviceable_mld=max_mld,
                    demand_method=f"population * {residential_lpcd} LPCD / 1,000,000 (critical {critical_lpcd} LPCD)",
                )
            )
        elif d.sector == "industrial":
            norm_mld = round(d.normal_demand_mld * industrial_mult, 2)
            crit_mld = round(min(norm_mld, d.critical_minimum_mld * industrial_mult), 2)
            max_mld = round(d.maximum_serviceable_mld * industrial_mult, 2)
            updated.append(
                replace(
                    d,
                    normal_demand_mld=norm_mld,
                    critical_minimum_mld=crit_mld,
                    maximum_serviceable_mld=max_mld,
                )
            )
        elif d.sector in ("schools", "commercial", "hospitals", "essential_public_services"):
            # Population growth slightly scales non-industrial municipal demand if population_mult != 1.0
            scale = population_mult if d.sector in ("schools", "commercial") else 1.0
            norm_mld = round(d.normal_demand_mld * scale, 2)
            crit_mld = round(min(norm_mld, d.critical_minimum_mld * scale), 2)
            max_mld = round(d.maximum_serviceable_mld * scale, 2)
            updated.append(
                replace(
                    d,
                    normal_demand_mld=norm_mld,
                    critical_minimum_mld=crit_mld,
                    maximum_serviceable_mld=max_mld,
                )
            )
        else:
            updated.append(d)
    return updated
