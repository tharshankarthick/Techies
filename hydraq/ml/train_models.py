"""Train and evaluate ML forecasting, ward regression, and clustering models on dataset1/."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hydraq.ml.dataset1_loader import Dataset1Bundle, load_all_dataset1

ML_RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "ml_training"
MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "trained_models"
SEED = 42


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric_fn: Any, n_boot: int = 300, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(metric_fn(y_true[idx], y_pred[idx])))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    ci_low, ci_high = _bootstrap_ci(y_true, y_pred, mean_absolute_error)
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mae_ci95_low": ci_low,
        "mae_ci95_high": ci_high,
    }


def _build_reservoir_supervised_df(res_daily: pd.DataFrame, horizon_days: int = 30) -> pd.DataFrame:
    """Create strictly causal lag/rolling features from reservoir storage + rainfall."""
    df = res_daily.copy().sort_values("Date").reset_index(drop=True)
    doy = df["Date"].dt.day_of_year.astype(float)
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    for col in ("POONDI_mcft", "CHOLAVARAM_mcft", "REDHILLS_mcft", "CHEMBARAMBAKKAM_mcft", "TOTAL_mcft"):
        df[f"{col}_lag7"] = df[col].shift(7)
        df[f"{col}_lag30"] = df[col].shift(30)
        df[f"{col}_lag365"] = df[col].shift(365)
        df[f"{col}_delta30"] = df[col] - df[f"{col}_lag30"]

    df["rain_7d_sum"] = df["TOTAL_rain"].rolling(7).sum()
    df["rain_30d_sum"] = df["TOTAL_rain"].rolling(30).sum()
    df["rain_90d_sum"] = df["TOTAL_rain"].rolling(90).sum()

    # Seasonal naive reference for horizon_days ahead: value 365 days before target date
    df["seasonal_naive_target"] = df["TOTAL_mcft"].shift(365 - horizon_days)
    df["target_total_mcft"] = df["TOTAL_mcft"].shift(-horizon_days)
    df["target_date"] = df["Date"].shift(-horizon_days)

    for r in ("POONDI", "CHOLAVARAM", "REDHILLS", "CHEMBARAMBAKKAM"):
        df[f"target_{r}_mcft"] = df[f"{r}_mcft"].shift(-horizon_days)

    return df.dropna(subset=["TOTAL_mcft_lag365", "rain_90d_sum", "target_total_mcft"]).reset_index(drop=True)


def train_reservoir_forecast_models(bundle: Dataset1Bundle, horizon_days: int = 30) -> dict[str, Any]:
    """Train and evaluate 30-day-ahead reservoir storage models with chronological train/val/test splits."""
    sup = _build_reservoir_supervised_df(bundle.reservoir_daily, horizon_days=horizon_days)
    feature_cols = [
        "POONDI_mcft", "CHOLAVARAM_mcft", "REDHILLS_mcft", "CHEMBARAMBAKKAM_mcft", "TOTAL_mcft",
        "POONDI_mcft_lag7", "CHOLAVARAM_mcft_lag7", "REDHILLS_mcft_lag7", "CHEMBARAMBAKKAM_mcft_lag7", "TOTAL_mcft_lag7",
        "TOTAL_mcft_lag30", "TOTAL_mcft_lag365", "TOTAL_mcft_delta30",
        "rain_7d_sum", "rain_30d_sum", "rain_90d_sum", "sin_doy", "cos_doy",
    ]

    train_df = sup[sup["Date"] <= pd.Timestamp("2016-12-31")]
    val_df = sup[(sup["Date"] >= pd.Timestamp("2017-01-01")) & (sup["Date"] <= pd.Timestamp("2018-12-31"))]
    test_df = sup[sup["Date"] >= pd.Timestamp("2019-01-01")]

    X_train, y_train = train_df[feature_cols], train_df["target_total_mcft"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["target_total_mcft"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["target_total_mcft"].to_numpy()

    candidates: dict[str, Pipeline] = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=25.0))]),
        "RandomForest": Pipeline([("model", RandomForestRegressor(n_estimators=120, max_depth=10, random_state=SEED, n_jobs=1))]),
        "HistGradientBoosting": Pipeline([("model", HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=200, random_state=SEED))]),
    }

    eval_rows: list[dict[str, Any]] = []
    # Baselines
    for bname, val_pred, test_pred in [
        ("Baseline_Persistence", val_df["TOTAL_mcft"].to_numpy(), test_df["TOTAL_mcft"].to_numpy()),
        ("Baseline_SeasonalNaive", val_df["seasonal_naive_target"].to_numpy(), test_df["seasonal_naive_target"].to_numpy()),
    ]:
        vm = _eval_metrics(y_val, val_pred)
        tm = _eval_metrics(y_test, test_pred)
        eval_rows.append({"dataset": "reservoir_30d", "model": bname, "split": "validation", **vm})
        eval_rows.append({"dataset": "reservoir_30d", "model": bname, "split": "test", **tm})

    best_name = ""
    best_val_rmse = float("inf")
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        val_pred = np.clip(pipe.predict(X_val), 0.0, 11257.0)
        vm = _eval_metrics(y_val, val_pred)
        eval_rows.append({"dataset": "reservoir_30d", "model": name, "split": "validation", **vm})
        if vm["rmse"] < best_val_rmse:
            best_val_rmse = vm["rmse"]
            best_name = name

    # Retrain all candidates on Train + Val and evaluate on held-out Test
    tv_df = pd.concat([train_df, val_df], axis=0)
    X_tv, y_tv = tv_df[feature_cols], tv_df["target_total_mcft"].to_numpy()
    best_model_obj = None
    test_preds_best = None
    for name, pipe in candidates.items():
        pipe.fit(X_tv, y_tv)
        tp = np.clip(pipe.predict(X_test), 0.0, 11257.0)
        tm = _eval_metrics(y_test, tp)
        eval_rows.append({"dataset": "reservoir_30d", "model": name, "split": "test", **tm, "selected": name == best_name})
        if name == best_name:
            best_model_obj = pipe
            test_preds_best = tp

    # Train per-reservoir models using the selected architecture for downstream allocation integration
    per_res_models: dict[str, Any] = {}
    for r in ("POONDI", "CHOLAVARAM", "REDHILLS", "CHEMBARAMBAKKAM"):
        m = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=25.0))]) if best_name == "Ridge" else (
            Pipeline([("model", RandomForestRegressor(n_estimators=120, max_depth=10, random_state=SEED, n_jobs=1))]) if best_name == "RandomForest"
            else Pipeline([("model", HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=200, random_state=SEED))])
        )
        m.fit(X_tv, tv_df[f"target_{r}_mcft"].to_numpy())
        per_res_models[r] = m

    pred_df = pd.DataFrame(
        {
            "Origin_Date": test_df["Date"].dt.strftime("%Y-%m-%d"),
            "Target_Date": test_df["target_date"].dt.strftime("%Y-%m-%d"),
            "Actual_Total_MCFT": y_test,
            "Predicted_Total_MCFT": test_preds_best,
            "Persistence_Baseline_MCFT": test_df["TOTAL_mcft"].to_numpy(),
            "Selected_Model": best_name,
        }
    )

    return {
        "eval_df": pd.DataFrame(eval_rows),
        "pred_df": pred_df,
        "best_model_name": best_name,
        "best_model": best_model_obj,
        "per_reservoir_models": per_res_models,
        "feature_cols": feature_cols,
        "split_counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
    }


def train_ward_models(bundle: Dataset1Bundle) -> dict[str, Any]:
    """Train ward-level regression (predicting Mar reading) and KMeans clustering on joined ward+GIS data."""
    ward = bundle.ward_clean.copy()
    admin_small = bundle.admin_boundaries[["depot", "area_in_sqkm", "centroid_lat", "centroid_lon"]].drop_duplicates("depot")
    zone_small = bundle.zone_gis_summary[["area_num", "pipe_segments", "total_pipe_km", "mean_pipe_mm"]]

    df = ward.merge(admin_small, left_on="dept_no", right_on="depot", how="left")
    df = df.merge(zone_small, on="area_num", how="left")

    num_features = [
        "Jan", "Feb", "feb_jan_delta", "area_num",
        "area_in_sqkm", "centroid_lat", "centroid_lon",
        "pipe_segments", "total_pipe_km", "mean_pipe_mm",
    ]
    X = df[num_features]
    y = df["Mar"].to_numpy()

    # Strict train/test split BEFORE fitting imputer/scaler
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)

    pre = ColumnTransformer(
        [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_features)]
    )

    models = {
        "Baseline_FebPersistence": None,
        "Ridge": Pipeline([("pre", pre), ("model", Ridge(alpha=5.0))]),
        "RandomForest": Pipeline([("pre", pre), ("model", RandomForestRegressor(n_estimators=150, max_depth=8, random_state=SEED, n_jobs=1))]),
        "GradientBoosting": Pipeline([("pre", pre), ("model", GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=SEED))]),
    }

    eval_rows = []
    best_reg_name = ""
    best_reg_rmse = float("inf")
    best_reg_pipe = None
    best_test_pred = None

    for name, pipe in models.items():
        if pipe is None:
            pred = X_test["Feb"].to_numpy()
        else:
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
        m = _eval_metrics(y_test, pred)
        eval_rows.append({"dataset": "ward_mar_regression", "model": name, "split": "test", **m})
        if name != "Baseline_FebPersistence" and m["rmse"] < best_reg_rmse:
            best_reg_rmse = m["rmse"]
            best_reg_name = name
            best_reg_pipe = pipe
            best_test_pred = pred

    # Mark selected model
    for row in eval_rows:
        row["selected"] = row["model"] == best_reg_name

    # Clustering (KMeans across k=2..6 with silhouette score + PCA 2D projection)
    cluster_cols = ["Jan", "Feb", "Mar", "mar_jan_delta", "area_in_sqkm", "total_pipe_km", "mean_pipe_mm"]
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    Xc = sc.fit_transform(imp.fit_transform(df[cluster_cols]))

    sil_rows = []
    best_k = 2
    best_sil = -1.0
    best_labels = None
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
        labels = km.fit_predict(Xc)
        sil = float(silhouette_score(Xc, labels))
        sil_rows.append({"k": k, "silhouette_score": sil})
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = labels

    pca = PCA(n_components=2, random_state=SEED)
    pcs = pca.fit_transform(Xc)
    df["cluster_id"] = best_labels
    df["pca_1"] = pcs[:, 0]
    df["pca_2"] = pcs[:, 1]
    df["predicted_mar_best_model"] = best_reg_pipe.predict(X) if best_reg_pipe is not None else df["Feb"]

    cluster_summary = (
        df.groupby("cluster_id", as_index=False)
        .agg(
            wards=("dept_no", "count"),
            mean_jan=("Jan", "mean"),
            mean_mar=("Mar", "mean"),
            mean_mar_jan_delta=("mar_jan_delta", "mean"),
            mean_area_sqkm=("area_in_sqkm", "mean"),
            mean_zone_pipe_km=("total_pipe_km", "mean"),
        )
    )

    return {
        "eval_df": pd.DataFrame(eval_rows),
        "ward_enriched_df": df,
        "silhouette_df": pd.DataFrame(sil_rows),
        "cluster_summary_df": cluster_summary,
        "best_k": best_k,
        "best_silhouette": best_sil,
        "best_regressor_name": best_reg_name,
        "best_regressor": best_reg_pipe,
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
    }


def run_full_dataset1_training(save_outputs: bool = True) -> dict[str, Any]:
    """Execute end-to-end training across all dataset1/ CSV and KML files."""
    bundle = load_all_dataset1()
    res_out = train_reservoir_forecast_models(bundle, horizon_days=30)
    ward_out = train_ward_models(bundle)

    if save_outputs:
        ML_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        bundle.file_manifest.to_csv(ML_RESULTS_DIR / "dataset1_file_manifest.csv", index=False)
        bundle.zone_gis_summary.to_csv(ML_RESULTS_DIR / "chennai_15zone_gis_summary.csv", index=False)
        bundle.ward_non_numeric.to_csv(ML_RESULTS_DIR / "ward_non_numeric_sensors.csv", index=False)

        res_out["eval_df"].to_csv(ML_RESULTS_DIR / "reservoir_30d_model_eval.csv", index=False)
        res_out["pred_df"].to_csv(ML_RESULTS_DIR / "reservoir_30d_test_predictions.csv", index=False)

        ward_out["eval_df"].to_csv(ML_RESULTS_DIR / "ward_regression_eval.csv", index=False)
        ward_out["ward_enriched_df"].to_csv(ML_RESULTS_DIR / "ward_clustered_predictions.csv", index=False)
        ward_out["silhouette_df"].to_csv(ML_RESULTS_DIR / "ward_clustering_silhouette.csv", index=False)
        ward_out["cluster_summary_df"].to_csv(ML_RESULTS_DIR / "ward_cluster_profiles.csv", index=False)

        joblib.dump(res_out["best_model"], MODELS_DIR / "reservoir_30d_best.joblib")
        joblib.dump(res_out["per_reservoir_models"], MODELS_DIR / "reservoir_per_lake_30d.joblib")
        joblib.dump(ward_out["best_regressor"], MODELS_DIR / "ward_mar_regressor.joblib")

        summary_meta = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "reservoir_30d": {
                "best_model": res_out["best_model_name"],
                "split_counts": res_out["split_counts"],
            },
            "ward_ml": {
                "numeric_wards": int(len(bundle.ward_clean)),
                "non_numeric_sensors": int(len(bundle.ward_non_numeric)),
                "best_regressor": ward_out["best_regressor_name"],
                "best_cluster_k": ward_out["best_k"],
                "best_silhouette": ward_out["best_silhouette"],
                "pca_explained_variance": ward_out["pca_explained_variance"],
            },
            "kml_gis": {
                "admin_polygons": int(len(bundle.admin_boundaries)),
                "transmission_segments": int(len(bundle.transmission_lines)),
                "total_transmission_km": float(bundle.transmission_lines["length_of_main_m"].sum() / 1000.0),
            },
        }
        (ML_RESULTS_DIR / "training_summary.json").write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")

    return {"bundle": bundle, "reservoir": res_out, "ward": ward_out}


if __name__ == "__main__":
    out = run_full_dataset1_training(save_outputs=True)
    print("=== DATASET1 MANIFEST ===")
    print(out["bundle"].file_manifest.to_string(index=False))
    print("\n=== RESERVOIR 30D FORECAST EVAL ===")
    print(out["reservoir"]["eval_df"].to_string(index=False))
    print("\n=== WARD MAR REGRESSION EVAL ===")
    print(out["ward"]["eval_df"].to_string(index=False))
    print("\n=== WARD CLUSTERING PROFILES (k =", out["ward"]["best_k"], ", sil =", round(out["ward"]["best_silhouette"], 4), ") ===")
    print(out["ward"]["cluster_summary_df"].to_string(index=False))
