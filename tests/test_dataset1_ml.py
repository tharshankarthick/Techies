"""Tests for dataset1/ deduplication, KML/CSV parsing, and ML model training."""

from hydraq.ml.dataset1_loader import load_all_dataset1
from hydraq.ml.train_models import (
    train_reservoir_forecast_models,
    train_ward_models,
)


def test_dataset1_loader_deduplicates_and_parses_all_sources() -> None:
    bundle = load_all_dataset1()
    dups = bundle.file_manifest[bundle.file_manifest["duplicate_of"] != ""]
    assert len(dups) == 2  # chnwardwise & chennaiwatertransmissionline byte-identical to UUID copies

    assert len(bundle.reservoir_daily) == 6182
    assert len(bundle.ward_clean) == 194
    assert len(bundle.ward_non_numeric) == 4
    assert len(bundle.admin_boundaries) == 199
    assert len(bundle.transmission_lines) == 5700
    assert len(bundle.zone_gis_summary) == 15


def test_reservoir_and_ward_ml_models_beat_baselines() -> None:
    bundle = load_all_dataset1()
    res_out = train_reservoir_forecast_models(bundle, horizon_days=30)
    ev_res = res_out["eval_df"]
    best_test = ev_res[(ev_res["split"] == "test") & (ev_res["selected"] == True)].iloc[0]
    naive_test = ev_res[(ev_res["split"] == "test") & (ev_res["model"] == "Baseline_SeasonalNaive")].iloc[0]
    assert best_test["r2"] > 0.85
    assert best_test["rmse"] < naive_test["rmse"]

    ward_out = train_ward_models(bundle)
    ev_w = ward_out["eval_df"]
    best_w = ev_w[ev_w["selected"] == True].iloc[0]
    pers_w = ev_w[ev_w["model"] == "Baseline_FebPersistence"].iloc[0]
    assert best_w["r2"] > 0.75
    assert best_w["rmse"] < pers_w["rmse"]
    assert ward_out["best_k"] >= 2
    assert ward_out["best_silhouette"] > 0.2
