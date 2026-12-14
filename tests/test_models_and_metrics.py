"""Tests for data models, provenance, CMWSSB water balance, multi-file CSV validation, verifier, and fairness."""

import math
from pathlib import Path
import shutil
import tempfile
import pytest

from aquaq.data.chennai_data import (
    CUSEC_TO_MLD,
    MCFT_TO_ML,
    compute_reservoir_water_balance,
    export_scenario_csv,
    get_builtin_scenarios,
    get_experiment_scenario_suite,
    load_cmwssb_snapshot_df,
    load_sample_network_files,
    parse_scenario_csv,
)
from aquaq.metrics import compute_fairness_metrics, verify_allocation
from aquaq.models import DeliveryEdge, DemandZone, ProvenanceRecord, ScenarioConfig, WaterSource


def test_cmwssb_snapshot_and_water_balance() -> None:
    df = load_cmwssb_snapshot_df()
    assert len(df) == 6
    assert set(df["provenance"]) == {"observed"}
    assert df["observation_date"].iloc[0] == "2025-02-18"

    wb = compute_reservoir_water_balance(
        storage_mcft=100.0,
        inflow_cusecs=10.0,
        outflow_cusecs=20.0,
        dt_days=2.0,
        evap_loss_mld=0.0,
    )
    expected_s0 = 100.0 * MCFT_TO_ML
    expected_net_mld = (10.0 - 20.0) * CUSEC_TO_MLD
    assert math.isclose(wb["storage_ml"], expected_s0, rel_tol=1e-9)
    assert math.isclose(wb["next_storage_ml"], expected_s0 + 2.0 * expected_net_mld, rel_tol=1e-9)
    assert wb["buffer_days_at_current_draw"] > 0


def test_sample_multifile_loader_and_10_scenario_suite() -> None:
    sample_sc = load_sample_network_files()
    assert len(sample_sc.sources) == 2
    assert len(sample_sc.zones) == 3
    assert len(sample_sc.edges) == 5

    suite = get_experiment_scenario_suite()
    assert len(suite) == 10
    assert "07_disabled_connection" in suite
    assert not suite["07_disabled_connection"].edges[0].active


def test_sample_multifile_validation_rejects_bad_inputs(tmp_path: Path) -> None:
    src_dir = Path("data/sample")
    for fname in ("sources.csv", "demand_zones.csv", "connections.csv"):
        shutil.copy(src_dir / fname, tmp_path / fname)

    # Inject unknown target node into connections.csv
    bad_conn = (tmp_path / "connections.csv").read_text(encoding="utf-8").replace("S1,Z1", "S1,Z_MISSING")
    (tmp_path / "connections.csv").write_text(bad_conn, encoding="utf-8")
    with pytest.raises(ValueError, match="unknown node"):
        load_sample_network_files(tmp_path)


def test_constraint_verifier_catches_all_violation_types() -> None:
    sc = get_builtin_scenarios()["chennai_small_demo"]
    bad_flows = {
        "E1": {"essential": 25.0, "other": 0.0, "agricultural": 0.0},
        "E2": {"essential": 0.0, "other": 0.0, "agricultural": 0.0},
        "E3": {"essential": 0.0, "other": 0.0, "agricultural": 0.0},
        "E4": {"essential": 0.0, "other": 0.0, "agricultural": 0.0},
        "E5": {"essential": 0.0, "other": 0.0, "agricultural": 0.0},
    }
    ok, viols, _, _, _ = verify_allocation(sc, bad_flows)
    assert not ok
    vtypes = {v.constraint_type for v in viols}
    assert "source_supply" in vtypes
    assert "edge_capacity" in vtypes
    assert "demand_overallocation" in vtypes


def test_fairness_zero_demand_zone_convention() -> None:
    prov = ProvenanceRecord(status="synthetic", source_name="test")
    sc = ScenarioConfig(
        id="zero_dem_test",
        name="Zero Demand Test",
        description="Checks zero essential demand exclusion",
        sources=[WaterSource("S1", "Src", 30.0, prov)],
        zones=[
            DemandZone("Z1", "Urban 1", prov, essential_demand_mld=20.0),
            DemandZone("Z2", "Agri Only", prov, zone_type="agricultural", essential_demand_mld=0.0, agri_demand_mld=10.0),
        ],
        edges=[
            DeliveryEdge("E1", "S1", "Z1", 20.0, prov),
            DeliveryEdge("E2", "S1", "Z2", 10.0, prov),
        ],
        enable_agriculture=True,
    )
    flows = {
        "E1": {"essential": 10.0, "other": 0.0, "agricultural": 0.0},
        "E2": {"essential": 0.0, "other": 0.0, "agricultural": 10.0},
    }
    ok, viols, z_del, z_unm, z_rat = verify_allocation(sc, flows)
    assert ok and not viols
    fm = compute_fairness_metrics(sc, z_del, z_unm, z_rat)
    assert fm.active_essential_zones == 1
    assert fm.zero_demand_essential_zones == 1
    assert math.isclose(fm.mean_essential_ratio, 0.5)
    assert math.isclose(fm.jains_fairness_index, 1.0)


def test_csv_export_and_import_roundtrip() -> None:
    sc = get_builtin_scenarios()["chennai_small_demo"]
    csv_text = export_scenario_csv(sc)
    parsed = parse_scenario_csv(csv_text, flow_quantum_mld=sc.flow_quantum_mld)
    assert len(parsed.sources) == len(sc.sources)
    assert len(parsed.zones) == len(sc.zones)
    assert len(parsed.edges) == len(sc.edges)
    assert parsed.zones[0].essential_demand_mld == sc.zones[0].essential_demand_mld
