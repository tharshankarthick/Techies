"""Tests for HydraQ data validation, unit rules, discrepancies, and scope boundaries."""

from pathlib import Path
import shutil
import pytest

from hydraq.data_pipeline.loader import load_hydraq_bundle


def test_hydraq_bundle_loads_and_preserves_provenance() -> None:
    bundle = load_hydraq_bundle()
    assert len(bundle.source_register) >= 12
    assert len(bundle.discrepancies) == 9

    # Historical 2025 portal snapshot must not be marked current/reported
    hist = bundle.reservoirs[bundle.reservoirs["observation_date"].str.startswith("2025")]
    assert not hist.empty
    assert set(hist["data_status"]) == {"historical"}

    # Planned sources must not be active in baseline
    planned = bundle.water_sources[bundle.water_sources["data_status"] == "planned"]
    assert not planned.empty

    # Unreported WTP actual output stays NaN (never silently replaced with 0)
    assert bundle.treatment_facilities["reported_output_mld"].isna().any()


def test_hydraq_validator_rejects_storage_exceeding_capacity(tmp_path: Path) -> None:
    src = Path("data/hydraq")
    for p in src.glob("*.csv"):
        shutil.copy(p, tmp_path / p.name)

    bad_res = (tmp_path / "reservoirs.csv").read_text(encoding="utf-8").replace("2976.0", "9999.0")
    (tmp_path / "reservoirs.csv").write_text(bad_res, encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds capacity"):
        load_hydraq_bundle(tmp_path)


def test_hydraq_validator_rejects_bad_potable_fraction_sum(tmp_path: Path) -> None:
    src = Path("data/hydraq")
    for p in src.glob("*.csv"):
        shutil.copy(p, tmp_path / p.name)

    bad_dem = (tmp_path / "sector_demand.csv").read_text(encoding="utf-8").replace("0.85,0.15", "0.85,0.50")
    (tmp_path / "sector_demand.csv").write_text(bad_dem, encoding="utf-8")
    with pytest.raises(ValueError, match="must equal 1.0"):
        load_hydraq_bundle(tmp_path)
