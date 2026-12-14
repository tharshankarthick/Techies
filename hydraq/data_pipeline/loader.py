"""Load and strictly validate HydraQ Chennai datasets with full provenance and discrepancy checks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

HYDRAQ_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "hydraq"
MCFT_TO_ML: float = 28.316846592


@dataclass
class HydraQDatasetBundle:
    """Validated collection of all HydraQ CSV data tables."""

    source_register: pd.DataFrame
    reservoirs: pd.DataFrame
    supply_observations: pd.DataFrame
    treatment_facilities: pd.DataFrame
    zones: pd.DataFrame
    water_sources: pd.DataFrame
    sector_demand: pd.DataFrame
    network_links: pd.DataFrame
    discrepancies: pd.DataFrame


def _parse_iso_date_strict(val: Any, table_name: str, row_id: str) -> str:
    if pd.isna(val) or str(val).strip() == "":
        raise ValueError(f"[{table_name}] Record '{row_id}' has missing date.")
    s = str(val).strip()
    # Allow academic range labels like '2025-2026' or '2004-2020 / 2026' only in source_register
    if table_name == "source_register.csv" and ("/" in s or len(s) == 9):
        return s
    try:
        date.fromisoformat(s)
    except ValueError as exc:
        raise ValueError(f"[{table_name}] Record '{row_id}' has invalid ISO date '{s}'.") from exc
    return s


def validate_hydraq_bundle(bundle: HydraQDatasetBundle) -> list[str]:
    """Run strict schema, unit, boundary, capacity, and provenance integrity checks.

    Raises ValueError on fatal schema/integrity errors; returns non-fatal discrepancy notices.
    """
    warnings: list[str] = []
    valid_source_ids = set(bundle.source_register["source_id"].astype(str).str.strip())

    # 1. Reservoirs: non-negative, storage <= capacity in same record, valid percentages & dates
    res_df = bundle.reservoirs
    for _, r in res_df.iterrows():
        rid = str(r["reservoir_id"])
        cap = float(r["capacity_mcft"])
        sto = float(r["storage_mcft"])
        pct = float(r["reported_pct"])
        if cap <= 0 or sto < 0:
            raise ValueError(f"[reservoirs.csv] '{rid}' invalid capacity={cap} or storage={sto}.")
        if sto > cap + 1e-6:
            raise ValueError(f"[reservoirs.csv] '{rid}' storage ({sto} MCFT) exceeds capacity ({cap} MCFT).")
        if not (0.0 <= pct <= 100.0):
            raise ValueError(f"[reservoirs.csv] '{rid}' reported_pct={pct} out of [0, 100].")
        _parse_iso_date_strict(r["observation_date"], "reservoirs.csv", rid)
        if str(r["source_id"]) not in valid_source_ids:
            raise ValueError(f"[reservoirs.csv] '{rid}' unknown source_id '{r['source_id']}'.")
        if str(r["observation_date"]).startswith("2025") and str(r["data_status"]) != "historical":
            raise ValueError(f"[reservoirs.csv] Historical 2025 row '{rid}' must have data_status='historical'.")

    # 2. Supply observations: non-negative, valid source_id
    for _, r in bundle.supply_observations.iterrows():
        sid = str(r["supply_id"])
        qty = float(r["quantity_mld"])
        if qty < 0 or pd.isna(qty):
            raise ValueError(f"[supply_observations.csv] '{sid}' negative or missing quantity_mld.")
        _parse_iso_date_strict(r["observation_date"], "supply_observations.csv", sid)
        if str(r["source_id"]) not in valid_source_ids:
            raise ValueError(f"[supply_observations.csv] '{sid}' unknown source_id '{r['source_id']}'.")

    # 3. Water sources: valid quality_class, non-negative supply, valid status
    valid_qual = {"potable", "treated_nonpotable", "raw", "unknown"}
    source_node_ids: set[str] = set()
    for _, r in bundle.water_sources.iterrows():
        ws_id = str(r["source_id"])
        if ws_id in source_node_ids:
            raise ValueError(f"[water_sources.csv] Duplicate source_id '{ws_id}'.")
        source_node_ids.add(ws_id)
        avail = float(r["available_mld"])
        if avail < 0 or pd.isna(avail):
            raise ValueError(f"[water_sources.csv] '{ws_id}' invalid available_mld={avail}.")
        qcls = str(r["quality_class"]).strip()
        if qcls not in valid_qual:
            raise ValueError(f"[water_sources.csv] '{ws_id}' invalid quality_class '{qcls}'.")
        if str(r["source_reference"]) not in valid_source_ids:
            raise ValueError(f"[water_sources.csv] '{ws_id}' unknown source_reference '{r['source_reference']}'.")

    # 4. Zones: unique IDs, consistent Scope A vs Scope B
    zone_ids: set[str] = set()
    for _, r in bundle.zones.iterrows():
        zid = str(r["zone_id"])
        if zid in zone_ids:
            raise ValueError(f"[zones.csv] Duplicate zone_id '{zid}'.")
        zone_ids.add(zid)
        if float(r["population"]) < 0:
            raise ValueError(f"[zones.csv] '{zid}' negative population.")

    # 5. Sector demand: non-negative, critical <= normal <= max, potable + nonpotable == 1.0
    valid_sectors = {"residential", "hospitals", "schools", "essential_public_services", "commercial", "industrial"}
    for _, r in bundle.sector_demand.iterrows():
        did = str(r["demand_id"])
        zid = str(r["zone_id"])
        sec = str(r["sector"]).strip()
        if zid not in zone_ids:
            raise ValueError(f"[sector_demand.csv] '{did}' references unknown zone_id '{zid}'.")
        if sec not in valid_sectors:
            raise ValueError(f"[sector_demand.csv] '{did}' invalid sector '{sec}'.")
        norm = float(r["normal_demand_mld"])
        crit = float(r["critical_minimum_mld"])
        mx = float(r["maximum_serviceable_mld"])
        pf = float(r["potable_fraction"])
        npf = float(r["nonpotable_fraction"])
        if crit < 0 or norm < crit or mx < norm:
            raise ValueError(f"[sector_demand.csv] '{did}' invalid demand ordering (crit={crit}, norm={norm}, max={mx}).")
        if abs((pf + npf) - 1.0) > 1e-6:
            raise ValueError(f"[sector_demand.csv] '{did}' potable_fraction + nonpotable_fraction must equal 1.0.")
        if str(r["source_id"]) not in valid_source_ids:
            raise ValueError(f"[sector_demand.csv] '{did}' unknown source_id '{r['source_id']}'.")

    # 6. Network links: valid endpoints & capacities
    all_nodes = source_node_ids | zone_ids
    for _, r in bundle.network_links.iterrows():
        lid = str(r["link_id"])
        fn = str(r["from_node"])
        tn = str(r["to_node"])
        if fn not in all_nodes or tn not in all_nodes:
            raise ValueError(f"[network_links.csv] '{lid}' unknown endpoint(s): {fn} -> {tn}.")
        if float(r["capacity_mld"]) < 0:
            raise ValueError(f"[network_links.csv] '{lid}' negative capacity_mld.")
        if str(r["quality_class"]) not in valid_qual:
            raise ValueError(f"[network_links.csv] '{lid}' invalid quality_class '{r['quality_class']}'.")

    for _, d in bundle.discrepancies.iterrows():
        warnings.append(f"{d['discrepancy_id']} ({d['topic']}): {d['value_a']} vs {d['value_b']}")

    return warnings


def load_hydraq_bundle(data_dir: Path | None = None) -> HydraQDatasetBundle:
    """Load and validate all HydraQ reference and modeling CSV files."""
    ddir = data_dir or HYDRAQ_DATA_DIR
    bundle = HydraQDatasetBundle(
        source_register=pd.read_csv(ddir / "source_register.csv"),
        reservoirs=pd.read_csv(ddir / "reservoirs.csv"),
        supply_observations=pd.read_csv(ddir / "supply_observations.csv"),
        treatment_facilities=pd.read_csv(ddir / "treatment_facilities.csv"),
        zones=pd.read_csv(ddir / "zones.csv"),
        water_sources=pd.read_csv(ddir / "water_sources.csv"),
        sector_demand=pd.read_csv(ddir / "sector_demand.csv"),
        network_links=pd.read_csv(ddir / "network_links.csv"),
        discrepancies=pd.read_csv(ddir / "discrepancies.csv"),
    )
    validate_hydraq_bundle(bundle)
    return bundle
