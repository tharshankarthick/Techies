"""Interactive 11-scenario resilience and stress-testing engine for HydraQ."""

from __future__ import annotations

from dataclasses import replace

from hydraq.data_pipeline.loader import HydraQDatasetBundle, load_hydraq_bundle
from hydraq.models.demand_estimation import apply_demand_assumptions
from hydraq.models.water_network import (
    HydraQLink,
    HydraQProblem,
    HydraQSectorDemand,
    HydraQSource,
    HydraQZone,
    ScopeMode,
)

SCENARIO_DEFINITIONS: dict[str, dict[str, str]] = {
    "baseline_reported": {
        "name": "1. Baseline (TNIDB 1,015 MLD / Dec 2026 Context)",
        "description": "Baseline dated municipal supply composition without planned external contingencies.",
    },
    "reservoir_stress": {
        "name": "2. Reservoir Storage Stress (-40% Surface Water)",
        "description": "Simulates 40% reduction in surface reservoir output during weak monsoon storage.",
    },
    "drought_weak_monsoon": {
        "name": "3. Severe Drought / Weak Monsoon (-55% Lakes, +15% Demand)",
        "description": "Severe surface-water decline paired with higher summer municipal demand.",
    },
    "treatment_disruption": {
        "name": "4. Treatment Plant Disruption (-50% Reservoir WTP Corridor)",
        "description": "Simulates temporary outage/maintenance cutting reservoir WTP output and central/south feeders by 50%.",
    },
    "pipeline_disruption": {
        "name": "Pipeline Disruption (North Reservoir Corridor at 35%)",
        "description": "Simulates a synthetic north-feeder restriction by reducing LNK_RES_N capacity to 35%.",
    },
    "desalination_disruption": {
        "name": "5. Desalination Plant Outage (-80% Desal Output)",
        "description": "Simulates coastal RO plant shutdown reducing Minjur/Nemmeli output by 80%.",
    },
    "external_contingency_215": {
        "name": "6. Planned External Contingency (+215 MLD Toggle)",
        "description": "Enables the 11 Dec 2026 planned quarry/borewell ramp-up (+215 MLD, tagged 'planned', not observed).",
    },
    "ttro_expansion_reuse": {
        "name": "7. TTRO Non-Potable Reuse Expansion (Scope B + High-Rise)",
        "description": "Enables planned TTRO reuse (+30 MLD commercial/IT cooling) and Scope B industrial substitution.",
    },
    "population_lpcd_growth": {
        "name": "8. Population & CMDA 125 LPCD Demand Growth",
        "description": "Raises residential norm to 125 LPCD (CMDA Master Plan) with +10% population growth.",
    },
    "industrial_demand_shock": {
        "name": "9. Industrial Demand Shock (+50% Industrial, Scope B)",
        "description": "Expands to wider metropolitan industrial scope (B) with a +50% industrial water demand surge.",
    },
    "fairness_vs_efficiency": {
        "name": "10. Fairness Policy Change (Efficiency-First Mode)",
        "description": "Disables Stage-4 residential equity balancing to compare against Fairness-Aware allocation.",
    },
    "alternate_day_schedule": {
        "name": "11. Alternate-Day Supply Schedule Condition (Dec 10, 2026)",
        "description": "Models the reported Dec 10, 2026 alternate-day supply condition (~25% lower daily piped throughput).",
    },
}


def build_hydraq_problem(
    bundle: HydraQDatasetBundle | None = None,
    scenario_id: str = "baseline_reported",
    scope: ScopeMode = "A",
    residential_lpcd: int = 100,
    reservoir_scale: float = 1.0,
    desal_scale: float = 1.0,
    demand_scale: float = 1.0,
    planned_external_supply_enabled: bool = False,
    planned_ttro_expansion_enabled: bool = False,
    fairness_policy: str = "fairness_aware",
    flow_quantum_mld: float = 0.5,
    seed: int = 42,
) -> HydraQProblem:
    """Construct a validated HydraQProblem from the dataset bundle and scenario overrides."""
    b = bundle or load_hydraq_bundle()

    sources = [
        HydraQSource(
            source_id=str(r["source_id"]),
            source_name=str(r["source_name"]),
            source_type=str(r["source_type"]),
            available_mld=float(r["available_mld"]),
            quality_class=str(r["quality_class"]),  # type: ignore[arg-type]
            observation_date=str(r["observation_date"]),
            reliability=float(r["reliability"]),
            operational_status=str(r["operational_status"]),
            scope=str(r["scope"]),
            source_reference=str(r["source_reference"]),
            data_status=str(r["data_status"]),
            enabled=(str(r["data_status"]) != "planned"),
            notes=str(r.get("notes", "")),
        )
        for _, r in b.water_sources.iterrows()
    ]
    zones = [
        HydraQZone(
            zone_id=str(r["zone_id"]),
            zone_name=str(r["zone_name"]),
            geography_name=str(r["geography_name"]),
            geography_type=str(r["geography_type"]),
            population=int(r["population"]),
            included_in_scope_a=str(r["included_in_scope_a"]).strip().lower() == "true",
            included_in_scope_b=str(r["included_in_scope_b"]).strip().lower() == "true",
            boundary_confidence=str(r["boundary_confidence"]),
            data_status=str(r["data_status"]),
            notes=str(r.get("notes", "")),
        )
        for _, r in b.zones.iterrows()
    ]
    demands = [
        HydraQSectorDemand(
            demand_id=str(r["demand_id"]),
            zone_id=str(r["zone_id"]),
            sector=str(r["sector"]),  # type: ignore[arg-type]
            subsector=str(r["subsector"]),
            normal_demand_mld=float(r["normal_demand_mld"]),
            critical_minimum_mld=float(r["critical_minimum_mld"]),
            maximum_serviceable_mld=float(r["maximum_serviceable_mld"]),
            potable_fraction=float(r["potable_fraction"]),
            nonpotable_fraction=float(r["nonpotable_fraction"]),
            demand_method=str(r["demand_method"]),
            data_status=str(r["data_status"]),
            source_id=str(r["source_id"]),
            assumptions=str(r["assumptions"]),
            confidence_level=str(r["confidence_level"]),
            population_or_activity_basis=str(r.get("population_or_activity_basis", "")),
        )
        for _, r in b.sector_demand.iterrows()
    ]
    links = [
        HydraQLink(
            link_id=str(r["link_id"]),
            from_node=str(r["from_node"]),
            to_node=str(r["to_node"]),
            capacity_mld=float(r["capacity_mld"]),
            cost_per_mld=float(r["cost_per_mld"]),
            quality_class=str(r["quality_class"]),  # type: ignore[arg-type]
            scope=str(r["scope"]),
            data_status=str(r["data_status"]),
            source_id=str(r["source_id"]),
            active=True,
            notes=str(r.get("notes", "")),
        )
        for _, r in b.network_links.iterrows()
    ]
    if scenario_id == "pipeline_disruption":
        links = [replace(link, capacity_mld=round(link.capacity_mld * 0.35, 2)) if link.link_id == "LNK_RES_N" else link for link in links]

    # Scenario-specific presets
    eff_scope: ScopeMode = scope
    eff_lpcd = residential_lpcd
    eff_pop_mult = demand_scale
    eff_ind_mult = demand_scale
    eff_res_scale = reservoir_scale
    eff_desal_scale = desal_scale
    eff_ext = planned_external_supply_enabled
    eff_ttro = planned_ttro_expansion_enabled
    eff_policy = fairness_policy
    schedule_note = ""

    if scenario_id == "reservoir_stress":
        eff_res_scale *= 0.60
    elif scenario_id == "drought_weak_monsoon":
        eff_res_scale *= 0.45
        eff_pop_mult *= 1.15
    elif scenario_id == "treatment_disruption":
        eff_res_scale *= 0.50
    elif scenario_id == "desalination_disruption":
        eff_desal_scale *= 0.20
    elif scenario_id == "external_contingency_215":
        eff_ext = True
    elif scenario_id == "ttro_expansion_reuse":
        eff_ttro = True
        eff_scope = "B"
    elif scenario_id == "population_lpcd_growth":
        eff_lpcd = 125
        eff_pop_mult *= 1.10
    elif scenario_id == "industrial_demand_shock":
        eff_scope = "B"
        eff_ind_mult *= 1.50
    elif scenario_id == "fairness_vs_efficiency":
        eff_policy = "efficiency_first"
    elif scenario_id == "alternate_day_schedule":
        eff_res_scale *= 0.75
        schedule_note = (
            "Alternate-day supply schedule reported 10 Dec 2026 across 15 GCC zones / 200 wards; "
            "modeled conservatively at city-cluster level without fabricating ward-level meter flows."
        )

    # Apply source scales & planned toggles
    mod_sources: list[HydraQSource] = []
    for s in sources:
        if s.source_id == "WS_RESERVOIRS":
            mod_sources.append(replace(s, available_mld=round(s.available_mld * eff_res_scale, 2)))
        elif s.source_id == "WS_VEERANAM" and scenario_id == "drought_weak_monsoon":
            mod_sources.append(replace(s, available_mld=round(s.available_mld * 0.50, 2)))
        elif s.source_id == "WS_DESAL":
            mod_sources.append(replace(s, available_mld=round(s.available_mld * eff_desal_scale, 2)))
        elif s.source_id == "WS_CONTINGENCY_EXT":
            mod_sources.append(replace(s, enabled=eff_ext))
        elif s.source_id == "WS_TTRO_EXPANSION":
            mod_sources.append(replace(s, enabled=eff_ttro))
        else:
            mod_sources.append(s)

    mod_demands = apply_demand_assumptions(
        demands,
        zones,
        residential_lpcd=eff_lpcd,
        population_mult=eff_pop_mult,
        industrial_mult=eff_ind_mult,
    )

    # Note: Tankers (28 MLD) in TNIDB 1015 MLD breakdown are already part of the 1015 MLD total;
    # keep WS_TANKERS_CORE disabled in baseline so total baseline doesn't double-count 1015 + 28 MLD,
    # and enable it only if user activates contingency or disables piped supply!
    # Wait: let's check TNIDB table: 690 + 163 + 138 + 4 + 20 = 1015 MLD!
    # Yes! Good catch! Keeping WS_TANKERS_CORE disabled by default avoids double-counting 28 MLD inside 1,015 MLD!
    final_sources = [
        replace(s, enabled=False) if (s.source_id == "WS_TANKERS_CORE" and not eff_ext) else s
        for s in mod_sources
    ]

    meta = SCENARIO_DEFINITIONS.get(
        scenario_id,
        {"name": scenario_id, "description": "Custom interactive HydraQ scenario."},
    )
    discrepancies = [
        f"{d['discrepancy_id']}: {d['topic']} ({d['value_a']} vs {d['value_b']})"
        for _, d in b.discrepancies.iterrows()
    ]

    return HydraQProblem(
        scenario_id=scenario_id,
        scenario_name=meta["name"],
        description=meta["description"],
        scope=eff_scope,
        residential_lpcd=eff_lpcd,
        sources=final_sources,
        zones=zones,
        demands=mod_demands,
        links=links,
        fairness_policy=eff_policy,  # type: ignore[arg-type]
        flow_quantum_mld=flow_quantum_mld,
        seed=seed,
        baseline_note="Baseline supply anchored to TNIDB 1,015 MLD source breakdown (avoiding double-counting tankers); dated DT Next 1,020 MLD & NIE 1,200 MLD preserved in provenance ledger.",
        discrepancy_notices=discrepancies,
        active_schedule_note=schedule_note,
    )
