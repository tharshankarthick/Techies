"""Chennai CMWSSB reservoir data, unit conversions, CSV I/O, and benchmark scenarios."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from aquaq.models import (
    DeliveryEdge,
    DemandZone,
    IntermediateNode,
    ProvenanceRecord,
    ProvenanceType,
    ScenarioConfig,
    WaterSource,
)

# Exact hydraulic unit conversion factors:
# 1 million cubic feet (mcft) = 1e6 * 28.316846592 litres = 28.316846592 million litres (ML)
MCFT_TO_ML: float = 28.316846592
# 1 cusec = 1 ft^3/s * 86,400 s/day = 0.0864 mcft/day = 2.4465755455488 MLD
CUSEC_TO_MLD: float = 0.0864 * MCFT_TO_ML

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
SAMPLE_DIR = DATA_DIR / "sample"
DEFAULT_CMWSSB_CSV = DATA_DIR / "cmwssb_lake_levels_2025_02_18.csv"
DEFAULT_TEMPLATE_CSV = DATA_DIR / "scenario_template.csv"
CMWSSB_LAKE_URL = "https://cmwssb-dev.interlaceindia.com/cmwssb_cms_gigw/lake-level"


def compute_reservoir_water_balance(
    storage_mcft: float,
    inflow_cusecs: float,
    outflow_cusecs: float,
    dt_days: float = 1.0,
    evap_loss_mld: float = 0.0,
) -> dict[str, float]:
    """Compute explicit daily reservoir water balance without conflating volume (ML) and flow (MLD).

    Water balance over interval dt_days:
        S_{t + dt} = max(0, S_t + (Q_in - Q_out - Q_evap) * dt)
    """
    if dt_days <= 0:
        raise ValueError(f"dt_days must be positive, got {dt_days}")
    storage_ml = max(0.0, storage_mcft) * MCFT_TO_ML
    inflow_mld = max(0.0, inflow_cusecs) * CUSEC_TO_MLD
    outflow_mld = max(0.0, outflow_cusecs) * CUSEC_TO_MLD
    net_flow_mld = inflow_mld - outflow_mld - max(0.0, evap_loss_mld)
    next_storage_ml = max(0.0, storage_ml + net_flow_mld * dt_days)
    buffer_days = (storage_ml / abs(net_flow_mld)) if net_flow_mld < -1e-9 else float("inf")
    return {
        "storage_ml": storage_ml,
        "inflow_mld": inflow_mld,
        "outflow_mld": outflow_mld,
        "net_flow_mld": net_flow_mld,
        "next_storage_ml": next_storage_ml,
        "next_storage_mcft": next_storage_ml / MCFT_TO_ML,
        "buffer_days_at_current_draw": buffer_days,
    }


def load_cmwssb_snapshot_df(csv_path: Path | None = None) -> pd.DataFrame:
    """Load documented CMWSSB reservoir observations and add converted ML / MLD columns."""
    path = csv_path or DEFAULT_CMWSSB_CSV
    if not path.exists():
        raise FileNotFoundError(f"CMWSSB snapshot CSV not found at {path}")
    df = pd.read_csv(path)
    df["storage_ml"] = df["storage_mcft"] * MCFT_TO_ML
    df["full_capacity_ml"] = df["full_capacity_mcft"] * MCFT_TO_ML
    df["inflow_mld"] = df["inflow_cusecs"] * CUSEC_TO_MLD
    df["outflow_mld"] = df["outflow_cusecs"] * CUSEC_TO_MLD
    df["net_flow_mld"] = df["inflow_mld"] - df["outflow_mld"]
    df["next_day_storage_ml"] = (df["storage_ml"] + df["net_flow_mld"]).clip(lower=0.0)
    return df


def fetch_cmwssb_live_table(timeout: float = 10.0) -> tuple[pd.DataFrame | None, str, str]:
    """Optionally fetch and parse the CMWSSB lake-level HTML table safely.

    Returns (dataframe_or_None, observation_date_str, status_or_error_message).
    Never raises on network/parsing failures so the core app stays operational offline.
    """
    try:
        import re
        import requests
        from bs4 import BeautifulSoup
    except ImportError as exc:
        return None, "", f"Optional web-fetch dependency missing: {exc}"

    try:
        resp = requests.get(CMWSSB_LAKE_URL, timeout=timeout)
        resp.raise_for_status()
    except Exception as exc:
        return None, "", f"Could not reach CMWSSB portal ({exc}). Using local documented snapshot."

    try:
        soup = BeautifulSoup(resp.text, "html.parser")
        text = soup.get_text(" ", strip=True)
        date_match = re.search(r"Lake Storage As On\s*-\s*(\d{2}/\d{2}/\d{4})", text)
        obs_date = date_match.group(1) if date_match else "unknown"

        tables = soup.find_all("table")
        if len(tables) < 2:
            return None, obs_date, "Unexpected HTML table layout on CMWSSB page; fallback to snapshot."

        rows: list[dict[str, Any]] = []
        for tr in tables[1].find_all("tr")[1:]:
            cells = [c.get_text(" ", strip=True).replace(",", "") for c in tr.find_all(["td", "th"])]
            if len(cells) < 10 or cells[0].upper() == "TOTAL":
                continue

            def _num(val: str) -> float:
                return 0.0 if val in {"-", "", "NA"} else float(val)

            inflow_cusecs = _num(cells[6])
            outflow_cusecs = _num(cells[7])
            storage_mcft = _num(cells[4])
            wb = compute_reservoir_water_balance(storage_mcft, inflow_cusecs, outflow_cusecs)
            rows.append(
                {
                    "reservoir_name": cells[0].title(),
                    "full_tank_level_ft": _num(cells[1]),
                    "full_capacity_mcft": _num(cells[2]),
                    "current_level_ft": _num(cells[3]),
                    "storage_mcft": storage_mcft,
                    "storage_pct": _num(cells[5]),
                    "inflow_cusecs": inflow_cusecs,
                    "outflow_cusecs": outflow_cusecs,
                    "rainfall_mm": _num(cells[8]),
                    "last_year_storage_mcft": _num(cells[9]),
                    "storage_ml": wb["storage_ml"],
                    "inflow_mld": wb["inflow_mld"],
                    "outflow_mld": wb["outflow_mld"],
                    "net_flow_mld": wb["net_flow_mld"],
                    "observation_date": obs_date,
                    "source_name": "CMWSSB Lake Level Portal (Live Fetch)",
                    "source_url": CMWSSB_LAKE_URL,
                    "provenance": "observed",
                }
            )
        if not rows:
            return None, obs_date, "No reservoir rows parsed from CMWSSB HTML table."
        return pd.DataFrame(rows), obs_date, f"Fetched live CMWSSB table (As on {obs_date})."
    except Exception as exc:
        return None, "", f"Failed to parse CMWSSB HTML ({exc}). Using local documented snapshot."


def _prov(
    status: ProvenanceType,
    source_name: str,
    category: str,
    obs_date: str = "2026-12-13",
    url: str = "",
    unit: str = "MLD",
    transformation: str = "none",
    notes: str = "",
) -> ProvenanceRecord:
    return ProvenanceRecord(
        status=status,
        source_name=source_name,
        source_url=url,
        observation_date=obs_date,
        unit=unit,
        data_category=category,
        transformation=transformation,
        notes=notes,
    )


def get_builtin_scenarios() -> dict[str, ScenarioConfig]:
    """Return curated, provenance-tagged Chennai case-study scenarios."""
    demo_prov_src = _prov(
        "synthetic",
        "AquaQ Chennai Demonstration Network",
        "source_supply",
        notes="Scaled demonstration supply (not actual CMWSSB allocation).",
    )
    demo_prov_zone = _prov(
        "synthetic",
        "AquaQ Chennai Demonstration Network",
        "zone_demand",
        notes="Illustrative representative service-zone demand.",
    )
    demo_prov_edge = _prov(
        "synthetic",
        "AquaQ Chennai Demonstration Network",
        "pipeline_capacity",
        notes="Illustrative delivery capacity (real CMWSSB pipe specs are not public here).",
    )

    # 1. Small manually-verifiable benchmark (2 sources, 3 zones, 5 edges -> 16 qubits)
    # Total supply = 40 MLD; Total essential demand = 50 MLD (unavoidable 10 MLD essential deficit).
    # Z1 also has 10 MLD non-essential demand to verify essential-first prioritization.
    # Z3 has higher delivery cost -> efficiency_first cuts Z3 to 0, whereas fairness_aware
    # protects Z3 and balances essential service ratios across all 3 zones.
    small_demo = ScenarioConfig(
        id="chennai_small_demo",
        name="1. Chennai Quantum Benchmark (2 Sources, 3 Zones)",
        description=(
            "Compact, manually verifiable scarcity network (40 MLD supply vs 50 MLD essential + "
            "10 MLD other demand across 5 edges, 16 qubits) designed to compare CP-SAT, exact QUBO "
            "enumeration, and QAOA on an equivalent mathematical formulation."
        ),
        sources=[
            WaterSource("S1", "Chembarambakkam Feeder", supply_mld=20.0, provenance=demo_prov_src),
            WaterSource("S2", "Puzhal (Red Hills) Feeder", supply_mld=20.0, provenance=demo_prov_src),
        ],
        zones=[
            DemandZone(
                "Z1",
                "North Chennai Residential-Industrial",
                essential_demand_mld=20.0,
                other_demand_mld=10.0,
                provenance=demo_prov_zone,
            ),
            DemandZone(
                "Z2",
                "Central Chennai Core",
                essential_demand_mld=20.0,
                other_demand_mld=0.0,
                provenance=demo_prov_zone,
            ),
            DemandZone(
                "Z3",
                "South Chennai Urban",
                essential_demand_mld=10.0,
                other_demand_mld=0.0,
                provenance=demo_prov_zone,
            ),
        ],
        edges=[
            DeliveryEdge("E1", "S1", "Z1", capacity_mld=20.0, cost_per_mld=1.0, provenance=demo_prov_edge),
            DeliveryEdge("E2", "S1", "Z2", capacity_mld=20.0, cost_per_mld=1.2, provenance=demo_prov_edge),
            DeliveryEdge("E3", "S2", "Z2", capacity_mld=20.0, cost_per_mld=1.0, provenance=demo_prov_edge),
            DeliveryEdge("E4", "S2", "Z3", capacity_mld=10.0, cost_per_mld=1.6, provenance=demo_prov_edge),
            DeliveryEdge("E5", "S1", "Z3", capacity_mld=10.0, cost_per_mld=1.9, provenance=demo_prov_edge),
        ],
        flow_quantum_mld=10.0,
        fairness_policy="fairness_aware",
        fairness_lambda=8.0,
        other_weight=2.0,
        enable_other_demand=True,
        enable_agriculture=False,
        seed=42,
    )

    # 2. Intermediate Treatment Node + Peri-Urban Agriculture
    intermediate_agri = ScenarioConfig(
        id="chennai_intermediate_agri",
        name="2. Treatment Plant & Peri-Urban Agriculture",
        description=(
            "Tests strict flow conservation at an intermediate Water Treatment Plant (no double-counting) "
            "plus optional peri-urban agricultural demand with lower priority than essential households."
        ),
        sources=[
            WaterSource("S_Chem", "Chembarambakkam Reservoir Feeder", supply_mld=40.0, provenance=demo_prov_src),
            WaterSource("S_Puz", "Puzhal Reservoir Feeder", supply_mld=30.0, provenance=demo_prov_src),
        ],
        intermediate_nodes=[
            IntermediateNode(
                "WTP_1",
                "Chembarambakkam WTP",
                capacity_mld=40.0,
                loss_fraction=0.0,
                provenance=_prov("synthetic", "AquaQ Demo", "treatment_plant"),
            )
        ],
        zones=[
            DemandZone("Z_Core", "Chennai Metro Core", essential_demand_mld=30.0, other_demand_mld=15.0, provenance=demo_prov_zone),
            DemandZone("Z_South", "South IT Corridor", essential_demand_mld=25.0, other_demand_mld=10.0, provenance=demo_prov_zone),
            DemandZone(
                "Z_Agri",
                "Kancheepuram Peri-Urban Agri",
                zone_type="agricultural",
                essential_demand_mld=0.0,
                other_demand_mld=0.0,
                agri_demand_mld=20.0,
                provenance=demo_prov_zone,
            ),
        ],
        edges=[
            DeliveryEdge("E_S1_WTP", "S_Chem", "WTP_1", capacity_mld=40.0, cost_per_mld=0.5, provenance=demo_prov_edge),
            DeliveryEdge("E_WTP_Core", "WTP_1", "Z_Core", capacity_mld=30.0, cost_per_mld=0.8, provenance=demo_prov_edge),
            DeliveryEdge("E_WTP_South", "WTP_1", "Z_South", capacity_mld=25.0, cost_per_mld=1.0, provenance=demo_prov_edge),
            DeliveryEdge("E_WTP_Agri", "WTP_1", "Z_Agri", capacity_mld=20.0, cost_per_mld=1.2, provenance=demo_prov_edge),
            DeliveryEdge("E_Puz_Core", "S_Puz", "Z_Core", capacity_mld=25.0, cost_per_mld=1.1, provenance=demo_prov_edge),
            DeliveryEdge("E_Puz_South", "S_Puz", "Z_South", capacity_mld=20.0, cost_per_mld=1.4, provenance=demo_prov_edge),
        ],
        flow_quantum_mld=5.0,
        fairness_policy="fairness_aware",
        fairness_lambda=6.0,
        other_weight=2.0,
        agri_weight=1.0,
        enable_other_demand=True,
        enable_agriculture=True,
        seed=42,
    )

    # 3. Route Disruption / Severe Scarcity Stress Test
    route_disruption = ScenarioConfig(
        id="chennai_route_disruption",
        name="3. Pipeline Outage & Severe Scarcity Shock",
        description=(
            "Simulates a disabled primary trunk line (E1 offline) and reduced Poondi-Chembarambakkam "
            "supply, illustrating unavoidable essential deficits and rerouting bottlenecks."
        ),
        sources=[
            WaterSource("S1", "Chembarambakkam Feeder (Reduced)", supply_mld=20.0, provenance=demo_prov_src),
            WaterSource("S2", "Puzhal Feeder (Reduced)", supply_mld=15.0, provenance=demo_prov_src),
        ],
        zones=[
            DemandZone("Z1", "North Chennai", essential_demand_mld=20.0, other_demand_mld=10.0, provenance=demo_prov_zone),
            DemandZone("Z2", "Central Chennai", essential_demand_mld=20.0, other_demand_mld=5.0, provenance=demo_prov_zone),
            DemandZone("Z3", "South Chennai", essential_demand_mld=15.0, other_demand_mld=5.0, provenance=demo_prov_zone),
        ],
        edges=[
            DeliveryEdge("E1", "S1", "Z1", capacity_mld=25.0, cost_per_mld=1.0, active=False, provenance=demo_prov_edge),
            DeliveryEdge("E2", "S1", "Z2", capacity_mld=20.0, cost_per_mld=1.1, active=True, provenance=demo_prov_edge),
            DeliveryEdge("E3", "S2", "Z1", capacity_mld=15.0, cost_per_mld=1.4, active=True, provenance=demo_prov_edge),
            DeliveryEdge("E4", "S2", "Z2", capacity_mld=15.0, cost_per_mld=1.0, active=True, provenance=demo_prov_edge),
            DeliveryEdge("E5", "S1", "Z3", capacity_mld=15.0, cost_per_mld=1.5, active=True, provenance=demo_prov_edge),
        ],
        flow_quantum_mld=5.0,
        fairness_policy="fairness_aware",
        fairness_lambda=8.0,
        other_weight=2.0,
        enable_other_demand=True,
        enable_agriculture=False,
        seed=42,
    )

    # 4. CMWSSB Observed-Outflow-Anchored Macro Scenario (Mixed Provenance)
    obs_sources: list[WaterSource] = []
    try:
        df = load_cmwssb_snapshot_df()
        # Use Poondi, Puzhal, Chembarambakkam, Veeranam (4 main feeders) with exact observed outflows -> MLD
        target_rows = ["Poondi", "Puzhal (Red Hills)", "Chembarambakkam", "Veeranam"]
        id_map = {
            "Poondi": "SRC_POONDI",
            "Puzhal (Red Hills)": "SRC_PUZHAL",
            "Chembarambakkam": "SRC_CHEM",
            "Veeranam": "SRC_VEER",
        }
        for _, row in df[df["reservoir_name"].isin(target_rows)].iterrows():
            rname = str(row["reservoir_name"])
            obs_sources.append(
                WaterSource(
                    id=id_map[rname],
                    name=f"{rname} (Obs. Outflow)",
                    supply_mld=round(float(row["outflow_mld"]), 2),
                    storage_ml=round(float(row["storage_ml"]), 2),
                    full_capacity_ml=round(float(row["full_capacity_ml"]), 2),
                    inflow_mld=round(float(row["inflow_mld"]), 2),
                    outflow_mld=round(float(row["outflow_mld"]), 2),
                    provenance=_prov(
                        "observed",
                        "CMWSSB Lake Level Portal",
                        "reservoir_outflow",
                        obs_date=str(row["observation_date"]),
                        url=CMWSSB_LAKE_URL,
                        unit="MLD",
                        transformation="cusecs * 2.44657555 -> MLD",
                        notes=f"Observed outflow={row['outflow_cusecs']} cusecs, storage={row['storage_mcft']} mcft",
                    ),
                )
            )
    except Exception:
        # Safe fallback if CSV deleted externally
        obs_sources = [
            WaterSource("SRC_POONDI", "Poondi", supply_mld=726.63, provenance=demo_prov_src),
            WaterSource("SRC_PUZHAL", "Puzhal", supply_mld=511.33, provenance=demo_prov_src),
            WaterSource("SRC_CHEM", "Chembarambakkam", supply_mld=325.39, provenance=demo_prov_src),
            WaterSource("SRC_VEER", "Veeranam", supply_mld=181.05, provenance=demo_prov_src),
        ]

    est_zone_prov = _prov(
        "estimated",
        "AquaQ Illustrative Urban Stress Demand",
        "zone_demand",
        obs_date="2026-12-13",
        notes="Estimated hypothetical drought-stress demand exceeding observed 18/02/2025 outflow.",
    )
    est_edge_prov = _prov(
        "synthetic",
        "AquaQ Illustrative Feeder Network",
        "pipeline_capacity",
        obs_date="2026-12-13",
        notes="Synthetic corridor capacities (actual CMWSSB trunk capacities not publicly itemized).",
    )
    cmwssb_macro = ScenarioConfig(
        id="chennai_cmwssb_macro",
        name="4. CMWSSB Observed Outflows -> City Sectors (Mixed Provenance)",
        description=(
            "Anchors source supplies to observed 18/02/2025 CMWSSB daily reservoir outflows "
            "(Poondi, Puzhal, Chembarambakkam, Veeranam converted from cusecs to MLD) paired with "
            "explicitly tagged estimated/synthetic city-sector demands and feeder capacities."
        ),
        sources=obs_sources,
        zones=[
            DemandZone("Z_N", "North Chennai Sector", essential_demand_mld=450.0, other_demand_mld=150.0, provenance=est_zone_prov),
            DemandZone("Z_C", "Central Chennai Sector", essential_demand_mld=500.0, other_demand_mld=200.0, provenance=est_zone_prov),
            DemandZone("Z_S", "South Chennai Sector", essential_demand_mld=550.0, other_demand_mld=200.0, provenance=est_zone_prov),
            DemandZone("Z_W", "West & Peri-Urban Sector", essential_demand_mld=400.0, other_demand_mld=100.0, provenance=est_zone_prov),
        ],
        edges=[
            DeliveryEdge("E_P1", "SRC_POONDI", "Z_N", capacity_mld=500.0, cost_per_mld=1.0, provenance=est_edge_prov),
            DeliveryEdge("E_P2", "SRC_POONDI", "Z_W", capacity_mld=400.0, cost_per_mld=1.1, provenance=est_edge_prov),
            DeliveryEdge("E_R1", "SRC_PUZHAL", "Z_N", capacity_mld=350.0, cost_per_mld=0.9, provenance=est_edge_prov),
            DeliveryEdge("E_R2", "SRC_PUZHAL", "Z_C", capacity_mld=400.0, cost_per_mld=0.9, provenance=est_edge_prov),
            DeliveryEdge("E_C1", "SRC_CHEM", "Z_C", capacity_mld=250.0, cost_per_mld=1.0, provenance=est_edge_prov),
            DeliveryEdge("E_C2", "SRC_CHEM", "Z_S", capacity_mld=300.0, cost_per_mld=1.0, provenance=est_edge_prov),
            DeliveryEdge("E_C3", "SRC_CHEM", "Z_W", capacity_mld=200.0, cost_per_mld=1.2, provenance=est_edge_prov),
            DeliveryEdge("E_V1", "SRC_VEER", "Z_S", capacity_mld=200.0, cost_per_mld=1.4, provenance=est_edge_prov),
        ],
        flow_quantum_mld=50.0,
        fairness_policy="fairness_aware",
        fairness_lambda=8.0,
        other_weight=2.0,
        enable_other_demand=True,
        enable_agriculture=False,
        seed=42,
    )

    return {
        small_demo.id: small_demo,
        intermediate_agri.id: intermediate_agri,
        route_disruption.id: route_disruption,
        cmwssb_macro.id: cmwssb_macro,
    }


def export_scenario_csv(scenario: ScenarioConfig) -> str:
    """Serialize a ScenarioConfig into a documented CSV matching scenario_template.csv."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "record_type",
            "id",
            "name",
            "source_id",
            "target_id",
            "value_mld",
            "secondary_value_mld",
            "tertiary_value_mld",
            "cost_per_mld",
            "active",
            "unit",
            "provenance",
            "source_name",
            "observation_date",
            "notes",
        ]
    )
    for s in scenario.sources:
        writer.writerow(
            [
                "source",
                s.id,
                s.name,
                "",
                "",
                s.supply_mld,
                0.0,
                0.0,
                0.0,
                "true",
                s.provenance.unit,
                s.provenance.status,
                s.provenance.source_name,
                s.provenance.observation_date,
                s.provenance.notes,
            ]
        )
    for m in scenario.intermediate_nodes:
        writer.writerow(
            [
                "intermediate",
                m.id,
                m.name,
                "",
                "",
                m.capacity_mld if m.capacity_mld is not None else -1.0,
                m.loss_fraction,
                0.0,
                0.0,
                "true",
                m.provenance.unit,
                m.provenance.status,
                m.provenance.source_name,
                m.provenance.observation_date,
                m.provenance.notes,
            ]
        )
    for z in scenario.zones:
        writer.writerow(
            [
                "zone",
                z.id,
                z.name,
                "",
                "",
                z.essential_demand_mld,
                z.other_demand_mld,
                z.agri_demand_mld,
                z.min_essential_service_ratio,
                "true",
                z.provenance.unit,
                z.provenance.status,
                z.provenance.source_name,
                z.provenance.observation_date,
                z.provenance.notes,
            ]
        )
    for e in scenario.edges:
        writer.writerow(
            [
                "edge",
                e.id,
                e.name,
                e.source_id,
                e.target_id,
                e.capacity_mld,
                0.0,
                0.0,
                e.cost_per_mld,
                "true" if e.active else "false",
                e.provenance.unit,
                e.provenance.status,
                e.provenance.source_name,
                e.provenance.observation_date,
                e.provenance.notes,
            ]
        )
    return buf.getvalue()


def parse_scenario_csv(
    csv_content: str,
    scenario_id: str = "custom_csv_scenario",
    scenario_name: str = "Custom Imported CSV Scenario",
    flow_quantum_mld: float = 10.0,
) -> ScenarioConfig:
    """Parse a user-uploaded CSV into a validated ScenarioConfig with provenance records."""
    df = pd.read_csv(io.StringIO(csv_content))
    required_cols = {"record_type", "id", "name", "value_mld"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    sources: list[WaterSource] = []
    intermediates: list[IntermediateNode] = []
    zones: list[DemandZone] = []
    edges: list[DeliveryEdge] = []

    for _, row in df.iterrows():
        rtype = str(row["record_type"]).strip().lower()
        rid = str(row["id"]).strip()
        rname = str(row["name"]).strip()
        prov_raw = str(row.get("provenance", "synthetic")).strip().lower()
        prov_status: ProvenanceType = (
            prov_raw if prov_raw in ("observed", "estimated", "synthetic") else "synthetic"
        )  # type: ignore[assignment]
        prov = ProvenanceRecord(
            status=prov_status,
            source_name=str(row.get("source_name", "User CSV Import")),
            observation_date=str(row.get("observation_date", "")),
            unit=str(row.get("unit", "MLD")),
            data_category=rtype,
            notes=str(row.get("notes", "")),
        )
        val = float(row["value_mld"])
        sec = float(row.get("secondary_value_mld", 0.0) if pd.notna(row.get("secondary_value_mld", 0.0)) else 0.0)
        ter = float(row.get("tertiary_value_mld", 0.0) if pd.notna(row.get("tertiary_value_mld", 0.0)) else 0.0)
        cost = float(row.get("cost_per_mld", 1.0) if pd.notna(row.get("cost_per_mld", 1.0)) else 1.0)
        active_str = str(row.get("active", "true")).strip().lower()
        active = active_str not in {"false", "0", "no"}

        if rtype == "source":
            sources.append(WaterSource(rid, rname, supply_mld=val, provenance=prov))
        elif rtype == "intermediate":
            cap = None if val < 0 else val
            intermediates.append(IntermediateNode(rid, rname, provenance=prov, capacity_mld=cap, loss_fraction=sec))
        elif rtype == "zone":
            ztype = "agricultural" if (val == 0 and sec == 0 and ter > 0) else "urban"
            min_ratio = cost if (0.0 <= cost <= 1.0 and str(row.get("cost_per_mld", "")) != "") else 0.0
            # Only treat cost_per_mld as min_ratio if <= 1.0 and explicitly small; default 0.0 in template is 1.0
            if "min_essential_service_ratio" in df.columns and pd.notna(row.get("min_essential_service_ratio")):
                min_ratio = float(row["min_essential_service_ratio"])
            else:
                min_ratio = 0.0
            zones.append(
                DemandZone(
                    rid,
                    rname,
                    provenance=prov,
                    zone_type=ztype,
                    essential_demand_mld=val,
                    other_demand_mld=sec,
                    agri_demand_mld=ter,
                    min_essential_service_ratio=min_ratio,
                )
            )
        elif rtype == "edge":
            src_id = str(row.get("source_id", "")).strip()
            tgt_id = str(row.get("target_id", "")).strip()
            edges.append(
                DeliveryEdge(
                    rid,
                    src_id,
                    tgt_id,
                    capacity_mld=val,
                    provenance=prov,
                    name=rname,
                    cost_per_mld=cost,
                    active=active,
                )
            )
        else:
            raise ValueError(f"Unsupported record_type '{rtype}' in CSV row '{rid}'.")

    cfg = ScenarioConfig(
        id=scenario_id,
        name=scenario_name,
        description="Imported from user CSV.",
        sources=sources,
        intermediate_nodes=intermediates,
        zones=zones,
        edges=edges,
        flow_quantum_mld=flow_quantum_mld,
        enable_other_demand=any(z.other_demand_mld > 0 for z in zones),
        enable_agriculture=any(z.agri_demand_mld > 0 for z in zones),
    )
    cfg.validate()
    return cfg


def _validate_iso_date(val: Any, file_label: str, record_id: str) -> str:
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    try:
        date.fromisoformat(s)
    except ValueError as exc:
        raise ValueError(
            f"[{file_label}] Record '{record_id}' has invalid observation_date '{s}' (expected YYYY-MM-DD)."
        ) from exc
    return s


def _validate_unit(val: Any, file_label: str, record_id: str) -> str:
    unit = str(val).strip()
    if unit not in {"MLD"}:
        raise ValueError(
            f"[{file_label}] Record '{record_id}' has unsupported unit '{unit}' (expected 'MLD')."
        )
    return unit


def load_sample_network_files(sample_dir: Path | None = None) -> ScenarioConfig:
    """Load and strictly validate separated sample CSV files (sources, demand_zones, connections)."""
    sdir = sample_dir or SAMPLE_DIR
    src_path = sdir / "sources.csv"
    zone_path = sdir / "demand_zones.csv"
    conn_path = sdir / "connections.csv"

    for p in (src_path, zone_path, conn_path):
        if not p.exists():
            raise FileNotFoundError(f"Required sample data file missing: {p}")

    src_df = pd.read_csv(src_path)
    req_src = {"id", "name", "supply_mld", "unit", "provenance"}
    if req_src - set(src_df.columns):
        raise ValueError(f"[sources.csv] Missing required columns: {sorted(req_src - set(src_df.columns))}")

    sources: list[WaterSource] = []
    seen_ids: set[str] = set()
    for _, row in src_df.iterrows():
        sid = str(row["id"]).strip()
        if not sid or sid.lower() == "nan":
            raise ValueError("[sources.csv] Empty source id encountered.")
        if sid in seen_ids:
            raise ValueError(f"[sources.csv] Duplicate source id '{sid}'.")
        seen_ids.add(sid)
        supply = float(row["supply_mld"])
        if supply < 0 or pd.isna(supply):
            raise ValueError(f"[sources.csv] Source '{sid}' has invalid supply_mld={row['supply_mld']}.")
        unit = _validate_unit(row["unit"], "sources.csv", sid)
        obs_d = _validate_iso_date(row.get("observation_date", ""), "sources.csv", sid)
        prov_st = str(row["provenance"]).strip().lower()
        if prov_st not in {"observed", "estimated", "synthetic"}:
            raise ValueError(f"[sources.csv] Source '{sid}' invalid provenance '{prov_st}'.")
        sources.append(
            WaterSource(
                id=sid,
                name=str(row["name"]).strip(),
                supply_mld=supply,
                provenance=ProvenanceRecord(
                    status=prov_st,  # type: ignore[arg-type]
                    source_name=str(row.get("source_name", "Sample CSV")),
                    observation_date=obs_d,
                    unit=unit,
                    data_category="source_supply",
                    notes=str(row.get("notes", "")),
                ),
            )
        )

    zone_df = pd.read_csv(zone_path)
    req_zone = {"id", "name", "zone_type", "essential_demand_mld", "other_demand_mld", "agri_demand_mld", "unit", "provenance"}
    if req_zone - set(zone_df.columns):
        raise ValueError(f"[demand_zones.csv] Missing required columns: {sorted(req_zone - set(zone_df.columns))}")

    zones: list[DemandZone] = []
    for _, row in zone_df.iterrows():
        zid = str(row["id"]).strip()
        if not zid or zid.lower() == "nan":
            raise ValueError("[demand_zones.csv] Empty zone id encountered.")
        if zid in seen_ids:
            raise ValueError(f"[demand_zones.csv] Duplicate node id '{zid}'.")
        seen_ids.add(zid)
        ztype = str(row["zone_type"]).strip().lower()
        if ztype not in {"urban", "agricultural"}:
            raise ValueError(f"[demand_zones.csv] Zone '{zid}' invalid zone_type '{ztype}'.")
        ess = float(row["essential_demand_mld"])
        oth = float(row["other_demand_mld"])
        agr = float(row["agri_demand_mld"])
        if any(pd.isna(v) or v < 0 for v in (ess, oth, agr)):
            raise ValueError(f"[demand_zones.csv] Zone '{zid}' has negative or NaN demand.")
        min_r = float(row.get("min_essential_service_ratio", 0.0) if pd.notna(row.get("min_essential_service_ratio", 0.0)) else 0.0)
        unit = _validate_unit(row["unit"], "demand_zones.csv", zid)
        obs_d = _validate_iso_date(row.get("observation_date", ""), "demand_zones.csv", zid)
        prov_st = str(row["provenance"]).strip().lower()
        if prov_st not in {"observed", "estimated", "synthetic"}:
            raise ValueError(f"[demand_zones.csv] Zone '{zid}' invalid provenance '{prov_st}'.")
        zones.append(
            DemandZone(
                id=zid,
                name=str(row["name"]).strip(),
                zone_type=ztype,  # type: ignore[arg-type]
                essential_demand_mld=ess,
                other_demand_mld=oth,
                agri_demand_mld=agr,
                min_essential_service_ratio=min_r,
                provenance=ProvenanceRecord(
                    status=prov_st,  # type: ignore[arg-type]
                    source_name=str(row.get("source_name", "Sample CSV")),
                    observation_date=obs_d,
                    unit=unit,
                    data_category="zone_demand",
                    notes=str(row.get("notes", "")),
                ),
            )
        )

    conn_df = pd.read_csv(conn_path)
    req_conn = {"id", "name", "source_id", "target_id", "capacity_mld", "cost_per_mld", "active", "unit", "provenance"}
    if req_conn - set(conn_df.columns):
        raise ValueError(f"[connections.csv] Missing required columns: {sorted(req_conn - set(conn_df.columns))}")

    edges: list[DeliveryEdge] = []
    seen_eids: set[str] = set()
    for _, row in conn_df.iterrows():
        eid = str(row["id"]).strip()
        if not eid or eid.lower() == "nan":
            raise ValueError("[connections.csv] Empty edge id encountered.")
        if eid in seen_eids:
            raise ValueError(f"[connections.csv] Duplicate edge id '{eid}'.")
        seen_eids.add(eid)
        src_id = str(row["source_id"]).strip()
        tgt_id = str(row["target_id"]).strip()
        if src_id not in seen_ids or tgt_id not in seen_ids:
            raise ValueError(
                f"[connections.csv] Edge '{eid}' references unknown node(s): source='{src_id}', target='{tgt_id}'."
            )
        cap = float(row["capacity_mld"])
        cost = float(row["cost_per_mld"])
        if pd.isna(cap) or cap < 0 or pd.isna(cost) or cost < 0:
            raise ValueError(f"[connections.csv] Edge '{eid}' has negative or NaN capacity/cost.")
        active = str(row["active"]).strip().lower() not in {"false", "0", "no"}
        unit = _validate_unit(row["unit"], "connections.csv", eid)
        obs_d = _validate_iso_date(row.get("observation_date", ""), "connections.csv", eid)
        prov_st = str(row["provenance"]).strip().lower()
        if prov_st not in {"observed", "estimated", "synthetic"}:
            raise ValueError(f"[connections.csv] Edge '{eid}' invalid provenance '{prov_st}'.")
        edges.append(
            DeliveryEdge(
                id=eid,
                name=str(row["name"]).strip(),
                source_id=src_id,
                target_id=tgt_id,
                capacity_mld=cap,
                cost_per_mld=cost,
                active=active,
                provenance=ProvenanceRecord(
                    status=prov_st,  # type: ignore[arg-type]
                    source_name=str(row.get("source_name", "Sample CSV")),
                    observation_date=obs_d,
                    unit=unit,
                    data_category="pipeline_capacity",
                    notes=str(row.get("notes", "")),
                ),
            )
        )

    cfg = ScenarioConfig(
        id="sample_chennai_network",
        name="Sample Chennai Network (Multi-File CSV)",
        description="Loaded from separated data/sample/sources.csv, demand_zones.csv, and connections.csv.",
        sources=sources,
        zones=zones,
        edges=edges,
        flow_quantum_mld=10.0,
        fairness_policy="fairness_aware",
        fairness_lambda=8.0,
        other_weight=2.0,
        enable_other_demand=any(z.other_demand_mld > 0 for z in zones),
        enable_agriculture=any(z.agri_demand_mld > 0 for z in zones),
    )
    cfg.validate()
    return cfg


def get_experiment_scenario_suite(sample_dir: Path | None = None) -> dict[str, ScenarioConfig]:
    """Build the 10 reproducible evaluation scenarios defined in data/sample/scenarios.json."""
    sdir = sample_dir or SAMPLE_DIR
    base = load_sample_network_files(sdir)
    spec_path = sdir / "scenarios.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"Scenario suite definition missing: {spec_path}")

    data = json.loads(spec_path.read_text(encoding="utf-8"))
    suite: dict[str, ScenarioConfig] = {}
    for entry in data.get("scenarios", []):
        sid = entry["id"]
        sname = entry["name"]
        s_mult = float(entry.get("supply_mult", 1.0))
        s_ov = entry.get("source_overrides", {})
        e_mult = float(entry.get("essential_mult", 1.0))
        o_mult = float(entry.get("other_mult", 1.0))
        c_mult = float(entry.get("edge_cap_mult", 1.0))
        disabled = set(entry.get("disabled_edges", []))
        min_ratio = entry.get("min_essential_service_ratio", None)
        policy = entry.get("fairness_policy", "fairness_aware")

        new_sources = [
            replace(
                s,
                supply_mld=float(s_ov[s.id]) if s.id in s_ov else round(s.supply_mld * s_mult, 2),
            )
            for s in base.sources
        ]
        new_zones = [
            replace(
                z,
                essential_demand_mld=round(z.essential_demand_mld * e_mult, 2),
                other_demand_mld=round(z.other_demand_mld * o_mult, 2),
                min_essential_service_ratio=float(min_ratio) if min_ratio is not None else z.min_essential_service_ratio,
            )
            for z in base.zones
        ]
        new_edges = [
            replace(
                e,
                capacity_mld=round(e.capacity_mld * c_mult, 2),
                active=(e.id not in disabled),
            )
            for e in base.edges
        ]
        suite[sid] = replace(
            base,
            id=sid,
            name=sname,
            description=f"Evaluation suite preset: {sname} (provenance: synthetic).",
            sources=new_sources,
            zones=new_zones,
            edges=new_edges,
            fairness_policy=policy,
        )
    return suite
