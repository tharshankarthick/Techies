"""Integration layer for Chennai historical (2004-2020) and 2026 climatological forecast datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from aquaq.data.chennai_data import MCFT_TO_ML
from aquaq.models import (
    DeliveryEdge,
    DemandZone,
    ProvenanceRecord,
    ProvenanceType,
    ScenarioConfig,
    WaterSource,
)

FORECAST_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "forecasting"

RESERVOIR_CAPACITY_MCFT: dict[str, float] = {
    "POONDI": 3231.0,
    "CHOLAVARAM": 1081.0,
    "REDHILLS": 3300.0,
    "CHEMBARAMBAKKAM": 3645.0,
}

RESERVOIR_DISPLAY_NAMES: dict[str, str] = {
    "POONDI": "Poondi Reservoir",
    "CHOLAVARAM": "Cholavaram Lake",
    "REDHILLS": "Red Hills (Puzhal)",
    "CHEMBARAMBAKKAM": "Chembarambakkam Lake",
}


def load_forecast_2026_df() -> pd.DataFrame:
    path = FORECAST_DIR / "chennai_reservoir_levels_2026_estimated.csv"
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Total_MCFT"] = df[["POONDI", "CHOLAVARAM", "REDHILLS", "CHEMBARAMBAKKAM"]].sum(axis=1)
    df["Total_ML"] = df["Total_MCFT"] * MCFT_TO_ML
    return df


def load_combined_levels_df() -> pd.DataFrame:
    path = FORECAST_DIR / "chennai_reservoir_levels_2004_2026_combined.csv"
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Total_MCFT"] = df[["POONDI", "CHOLAVARAM", "REDHILLS", "CHEMBARAMBAKKAM"]].sum(axis=1)
    return df


def load_rainfall_df() -> pd.DataFrame:
    path = FORECAST_DIR / "chennai_reservoir_rainfall_2004_2020_raw.csv"
    df = pd.read_csv(path, dayfirst=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    return df


def load_forecast_eval_df() -> pd.DataFrame:
    return pd.read_csv(FORECAST_DIR / "forecast_model_evaluation.csv")


def load_external_spot_checks_df() -> pd.DataFrame:
    return pd.read_csv(FORECAST_DIR / "external_spot_checks.csv")


def load_forecast_metadata() -> dict[str, Any]:
    return json.loads((FORECAST_DIR / "forecast_metadata.json").read_text(encoding="utf-8"))


def get_reservoir_row_for_date(target_date: str) -> dict[str, Any]:
    """Retrieve observed (2004-2020) or estimated (2021-2026) reservoir storage for an ISO date."""
    df = load_combined_levels_df()
    ts = pd.Timestamp(target_date)
    match = df[df["Date"] == ts]
    if match.empty:
        raise ValueError(
            f"Date '{target_date}' not found in combined dataset ({df['Date'].min().date()} to {df['Date'].max().date()})."
        )
    row = match.iloc[0]
    return row.to_dict()


def build_scenario_from_forecast_date(
    target_date: str = "2026-06-15",
    horizon_days: int = 120,
    use_lower_bound: bool = False,
    quantum_compact: bool = False,
    fairness_policy: str = "fairness_aware",
    flow_quantum_mld: float = 50.0,
) -> ScenarioConfig:
    """Convert reservoir storage (MCFT) on a specific date into a daily allocation scenario (MLD).

    Explicitly separates storage volume (ML) from daily supply rate (MLD) by dividing available
    storage over `horizon_days`:
        daily_supply_mld = (storage_mcft * 28.316846592) / horizon_days
    """
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive.")

    row = get_reservoir_row_for_date(target_date)
    data_status = str(row.get("Data_Status", "ESTIMATED")).upper()
    model_name = str(row.get("Model_Name", "") or "historical_record")
    prov_status: ProvenanceType = "observed" if data_status == "OBSERVED" else "estimated"

    bound_label = "10th-percentile lower bound" if use_lower_bound else "point estimate"
    res_supplies: dict[str, float] = {}
    res_storage_ml: dict[str, float] = {}

    for rkey in ("POONDI", "CHOLAVARAM", "REDHILLS", "CHEMBARAMBAKKAM"):
        col = f"{rkey}_uncertainty_lower" if (use_lower_bound and pd.notna(row.get(f"{rkey}_uncertainty_lower"))) else rkey
        mcft_val = max(0.0, float(row[col]))
        s_ml = mcft_val * MCFT_TO_ML
        res_storage_ml[rkey] = s_ml
        res_supplies[rkey] = round(s_ml / float(horizon_days), 2)

    src_prov = ProvenanceRecord(
        status=prov_status,
        source_name="AquaQ Chennai Reservoir Forecasting Dataset",
        observation_date=str(pd.Timestamp(target_date).date()),
        unit="MLD",
        data_category="reservoir_daily_release_budget",
        transformation=f"storage_mcft ({bound_label}) * 28.316846592 / {horizon_days} days -> MLD",
        notes=f"Data_Status={data_status}; Model={model_name}. Storage volume converted transparently to daily budget.",
    )
    zone_prov = ProvenanceRecord(
        status="estimated",
        source_name="AquaQ Chennai City-Sector Illustrative Demand",
        observation_date=str(pd.Timestamp(target_date).date()),
        unit="MLD",
        data_category="zone_demand",
        notes="Illustrative sector demand scaled to Chennai city water stress (~1,150 MLD essential + 250 MLD other).",
    )
    edge_prov = ProvenanceRecord(
        status="synthetic",
        source_name="AquaQ Schematic Feeder Topology",
        observation_date=str(pd.Timestamp(target_date).date()),
        unit="MLD",
        data_category="pipeline_capacity",
        notes="Synthetic corridor capacities connecting reservoirs to representative city sectors.",
    )

    if quantum_compact:
        # Compact 2-feeder, 3-zone, 4-edge formulation (~14-16 qubits) for QAOA experimentation
        north_feed = round(res_supplies["POONDI"] + res_supplies["REDHILLS"] + res_supplies["CHOLAVARAM"], 2)
        south_feed = round(res_supplies["CHEMBARAMBAKKAM"], 2)
        q_step = max(100.0, flow_quantum_mld * 2.0)
        sources = [
            WaterSource("F_NORTH", "Northern System (Poondi+RedHills+Chola)", supply_mld=north_feed, provenance=src_prov),
            WaterSource("F_SOUTH", "Southern System (Chembarambakkam)", supply_mld=south_feed, provenance=src_prov),
        ]
        zones = [
            DemandZone("Z_N", "North Chennai", zone_type="urban", essential_demand_mld=500.0, other_demand_mld=100.0, provenance=zone_prov),
            DemandZone("Z_C", "Central Chennai", zone_type="urban", essential_demand_mld=400.0, other_demand_mld=0.0, provenance=zone_prov),
            DemandZone("Z_S", "South Chennai", zone_type="urban", essential_demand_mld=300.0, other_demand_mld=0.0, provenance=zone_prov),
        ]
        edges = [
            DeliveryEdge("E1", "F_NORTH", "Z_N", capacity_mld=700.0, cost_per_mld=1.0, provenance=edge_prov),
            DeliveryEdge("E2", "F_NORTH", "Z_C", capacity_mld=500.0, cost_per_mld=1.2, provenance=edge_prov),
            DeliveryEdge("E3", "F_SOUTH", "Z_C", capacity_mld=400.0, cost_per_mld=1.0, provenance=edge_prov),
            DeliveryEdge("E4", "F_SOUTH", "Z_S", capacity_mld=400.0, cost_per_mld=1.4, provenance=edge_prov),
        ]
        return ScenarioConfig(
            id=f"forecast_{target_date}_compact",
            name=f"Forecast Date {target_date} (Quantum-Ready Aggregate)",
            description=(
                f"Aggregated 2-feeder system derived from {data_status} reservoir storage on {target_date} "
                f"over a {horizon_days}-day buffer horizon ({bound_label})."
            ),
            sources=sources,
            zones=zones,
            edges=edges,
            flow_quantum_mld=q_step,
            fairness_policy=fairness_policy,  # type: ignore[arg-type]
            fairness_lambda=8.0,
            other_weight=2.0,
            enable_other_demand=True,
            enable_agriculture=False,
        )

    sources = [
        WaterSource(
            id=rkey,
            name=RESERVOIR_DISPLAY_NAMES[rkey],
            supply_mld=res_supplies[rkey],
            storage_ml=res_storage_ml[rkey],
            full_capacity_ml=RESERVOIR_CAPACITY_MCFT[rkey] * MCFT_TO_ML,
            provenance=src_prov,
        )
        for rkey in ("POONDI", "CHOLAVARAM", "REDHILLS", "CHEMBARAMBAKKAM")
    ]
    zones = [
        DemandZone("Z_NORTH", "North Chennai (Manali-Tondiarpet)", essential_demand_mld=350.0, other_demand_mld=80.0, provenance=zone_prov),
        DemandZone("Z_CENTRAL", "Central Chennai (Anna Nagar-Egmore)", essential_demand_mld=400.0, other_demand_mld=100.0, provenance=zone_prov),
        DemandZone("Z_SOUTH", "South Chennai (Adyar-OMR-Velachery)", essential_demand_mld=400.0, other_demand_mld=70.0, provenance=zone_prov),
        DemandZone("Z_WEST", "West Chennai (Ambattur-Porur)", essential_demand_mld=250.0, other_demand_mld=50.0, provenance=zone_prov),
    ]
    edges = [
        DeliveryEdge("E_PN_N", "POONDI", "Z_NORTH", capacity_mld=450.0, cost_per_mld=1.0, provenance=edge_prov),
        DeliveryEdge("E_PN_W", "POONDI", "Z_WEST", capacity_mld=350.0, cost_per_mld=1.1, provenance=edge_prov),
        DeliveryEdge("E_CH_N", "CHOLAVARAM", "Z_NORTH", capacity_mld=200.0, cost_per_mld=0.9, provenance=edge_prov),
        DeliveryEdge("E_RH_N", "REDHILLS", "Z_NORTH", capacity_mld=350.0, cost_per_mld=0.8, provenance=edge_prov),
        DeliveryEdge("E_RH_C", "REDHILLS", "Z_CENTRAL", capacity_mld=450.0, cost_per_mld=0.9, provenance=edge_prov),
        DeliveryEdge("E_CB_C", "CHEMBARAMBAKKAM", "Z_CENTRAL", capacity_mld=350.0, cost_per_mld=1.0, provenance=edge_prov),
        DeliveryEdge("E_CB_S", "CHEMBARAMBAKKAM", "Z_SOUTH", capacity_mld=450.0, cost_per_mld=1.0, provenance=edge_prov),
        DeliveryEdge("E_CB_W", "CHEMBARAMBAKKAM", "Z_WEST", capacity_mld=250.0, cost_per_mld=1.2, provenance=edge_prov),
    ]
    return ScenarioConfig(
        id=f"forecast_{target_date}",
        name=f"Chennai 4-Reservoir Allocation ({target_date} — {data_status})",
        description=(
            f"Daily withdrawal budget over {horizon_days} days from {data_status} storage on {target_date} "
            f"({bound_label}). Storage volume (MCFT/ML) is explicitly separated from daily flow (MLD)."
        ),
        sources=sources,
        zones=zones,
        edges=edges,
        flow_quantum_mld=flow_quantum_mld,
        fairness_policy=fairness_policy,  # type: ignore[arg-type]
        fairness_lambda=8.0,
        other_weight=2.0,
        enable_other_demand=True,
        enable_agriculture=False,
    )
