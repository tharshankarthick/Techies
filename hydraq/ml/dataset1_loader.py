"""Load, deduplicate, clean, and extract features from all datasets in dataset1/."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

DATASET1_DIR = Path(__file__).resolve().parent.parent.parent / "dataset1"
KML_NS = {"kml": "http://www.opengis.net/kml/2.2"}

ROMAN_TO_INT: dict[str, int] = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5,
    "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10,
    "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15,
}


@dataclass
class Dataset1Bundle:
    file_manifest: pd.DataFrame
    reservoir_daily: pd.DataFrame
    ward_clean: pd.DataFrame
    ward_non_numeric: pd.DataFrame
    admin_boundaries: pd.DataFrame
    transmission_lines: pd.DataFrame
    zone_gis_summary: pd.DataFrame


def inspect_dataset1_manifest(data_dir: Path | None = None) -> pd.DataFrame:
    """Compute SHA-256 manifest and detect byte-identical duplicates in dataset1/."""
    ddir = data_dir or DATASET1_DIR
    seen_hashes: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for p in sorted(ddir.iterdir()):
        if not p.is_file():
            continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        dup_of = seen_hashes.get(digest)
        if dup_of is None:
            seen_hashes[digest] = p.name
        rows.append(
            {
                "filename": p.name,
                "size_bytes": p.stat().st_size,
                "sha256_prefix": digest[:16],
                "duplicate_of": dup_of or "",
            }
        )
    return pd.DataFrame(rows)


def load_wardwise_clean(csv_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse chnwardwise.csv, filtering out embedded Sub Total/Average rows and flagging non-numeric sensors."""
    path = csv_path or (DATASET1_DIR / "chnwardwise.csv")
    raw = pd.read_csv(path)
    # Valid ward records have numeric S.No. (embedded Sub Total / Average / Total rows have NaN S.No.)
    ward_df = raw[raw["S.No."].notna()].copy()
    ward_df.columns = [c.strip() for c in ward_df.columns]
    ward_df["area_num"] = ward_df["Area No."].astype(str).str.strip().map(ROMAN_TO_INT)
    ward_df["dept_no"] = pd.to_numeric(ward_df["Dept No."], errors="coerce").astype("Int64")
    ward_df["Location"] = ward_df["Location"].astype(str).str.strip()

    for mcol in ("Jan", "Feb", "Mar"):
        ward_df[f"{mcol}_raw"] = ward_df[mcol].astype(str).str.strip()
        ward_df[mcol] = pd.to_numeric(ward_df[mcol], errors="coerce")

    non_numeric = ward_df[ward_df[["Jan", "Feb", "Mar"]].isna().any(axis=1)].copy()
    clean_numeric = ward_df[ward_df[["Jan", "Feb", "Mar"]].notna().all(axis=1)].copy()
    clean_numeric["feb_jan_delta"] = clean_numeric["Feb"] - clean_numeric["Jan"]
    clean_numeric["mar_jan_delta"] = clean_numeric["Mar"] - clean_numeric["Jan"]
    return clean_numeric.reset_index(drop=True), non_numeric.reset_index(drop=True)


def _centroid_from_coords_text(coords_text: str | None) -> tuple[float | None, float | None]:
    if not coords_text:
        return None, None
    lons: list[float] = []
    lats: list[float] = []
    for tok in coords_text.strip().split():
        parts = tok.split(",")
        if len(parts) >= 2:
            try:
                lons.append(float(parts[0]))
                lats.append(float(parts[1]))
            except ValueError:
                continue
    if not lons:
        return None, None
    return float(np.mean(lats)), float(np.mean(lons))


def parse_admin_boundaries_kml(kml_path: Path | None = None) -> pd.DataFrame:
    """Parse chnadminboundaries.kml into ward/depot polygons with centroids and areas."""
    path = kml_path or (DATASET1_DIR / "chnadminboundaries.kml")
    root = ET.parse(path).getroot()
    rows: list[dict[str, Any]] = []
    for pm in root.findall(".//kml:Placemark", KML_NS):
        sd = {d.attrib.get("name"): d.text for d in pm.findall(".//kml:SimpleData", KML_NS)}
        coords_el = pm.find(".//kml:Polygon//kml:coordinates", KML_NS)
        lat, lon = _centroid_from_coords_text(coords_el.text if coords_el is not None else None)
        rows.append(
            {
                "objectid": pd.to_numeric(sd.get("objectid"), errors="coerce"),
                "area_num": pd.to_numeric(sd.get("area_field"), errors="coerce"),
                "depot": pd.to_numeric(sd.get("depot"), errors="coerce"),
                "se_territory": pd.to_numeric(sd.get("se_territory"), errors="coerce"),
                "area_in_sqkm": pd.to_numeric(sd.get("area_in_sqkm"), errors="coerce"),
                "centroid_lat": lat,
                "centroid_lon": lon,
            }
        )
    return pd.DataFrame(rows)


def parse_transmission_lines_kml(kml_path: Path | None = None) -> pd.DataFrame:
    """Parse chennaiwatertransmissionline.kml (5,700 real pipe segments) into a clean DataFrame."""
    path = kml_path or (DATASET1_DIR / "chennaiwatertransmissionline.kml")
    root = ET.parse(path).getroot()
    rows: list[dict[str, Any]] = []
    for pm in root.findall(".//kml:Placemark", KML_NS):
        sd = {d.attrib.get("name"): d.text for d in pm.findall(".//kml:SimpleData", KML_NS)}
        coords_el = pm.find(".//kml:LineString//kml:coordinates", KML_NS)
        lat, lon = _centroid_from_coords_text(coords_el.text if coords_el is not None else None)
        area_raw = str(sd.get("area_field") or "").strip()
        area_num = pd.to_numeric(area_raw, errors="coerce")
        rows.append(
            {
                "objectid": pd.to_numeric(sd.get("objectid"), errors="coerce"),
                "wmt_id": sd.get("wmt_id") or "",
                "area_raw": area_raw,
                "area_num": area_num,
                "se_territory": pd.to_numeric(sd.get("se_territory"), errors="coerce"),
                "length_of_main_m": pd.to_numeric(sd.get("length_of_main_m"), errors="coerce"),
                "size_of_pipe_mm": pd.to_numeric(sd.get("size_of_pipe_mm"), errors="coerce"),
                "material_of_pipe": pd.to_numeric(sd.get("material_of_pipe"), errors="coerce"),
                "nature_of_water": pd.to_numeric(sd.get("nature_of_water"), errors="coerce"),
                "enabled": pd.to_numeric(sd.get("enabled"), errors="coerce"),
                "road_name": sd.get("road_name") or "",
                "mid_lat": lat,
                "mid_lon": lon,
            }
        )
    return pd.DataFrame(rows)


def parse_transmission_line_coordinates_kml(kml_path: Path | None = None) -> pd.DataFrame:
    """Return every real KML pipe vertex, separated by nulls so map lines never bridge segments."""
    path = kml_path or (DATASET1_DIR / "chennaiwatertransmissionline.kml")
    root = ET.parse(path).getroot()
    rows: list[dict[str, Any]] = []
    for index, pm in enumerate(root.findall(".//kml:Placemark", KML_NS), start=1):
        coords_el = pm.find(".//kml:LineString//kml:coordinates", KML_NS)
        if coords_el is None or not coords_el.text:
            continue
        sd = {d.attrib.get("name"): d.text for d in pm.findall(".//kml:SimpleData", KML_NS)}
        segment_id = sd.get("objectid") or str(index)
        road = sd.get("road_name") or "Road name not supplied"
        pipe_size = pd.to_numeric(sd.get("size_of_pipe_mm"), errors="coerce")
        for token in coords_el.text.split():
            parts = token.split(",")
            try:
                lon, lat = float(parts[0]), float(parts[1])
            except (IndexError, ValueError):
                continue
            rows.append({"longitude": lon, "latitude": lat, "segment_id": segment_id, "road": road, "pipe_size_mm": pipe_size})
        rows.append({"longitude": None, "latitude": None, "segment_id": None, "road": None, "pipe_size_mm": None})
    return pd.DataFrame(rows)


def load_reservoir_levels_and_rainfall(data_dir: Path | None = None) -> pd.DataFrame:
    """Load and merge chennai_reservoir_levels.csv and chennai_reservoir_rainfall.csv."""
    ddir = data_dir or DATASET1_DIR
    lvl = pd.read_csv(ddir / "chennai_reservoir_levels.csv")
    rain = pd.read_csv(ddir / "chennai_reservoir_rainfall.csv")
    lvl["Date"] = pd.to_datetime(lvl["Date"], dayfirst=True)
    rain["Date"] = pd.to_datetime(rain["Date"], dayfirst=True)
    lvl = lvl.sort_values("Date").reset_index(drop=True)
    rain = rain.sort_values("Date").reset_index(drop=True)

    merged = lvl.merge(rain, on="Date", suffixes=("_mcft", "_rain"))
    merged["TOTAL_mcft"] = merged[["POONDI_mcft", "CHOLAVARAM_mcft", "REDHILLS_mcft", "CHEMBARAMBAKKAM_mcft"]].sum(axis=1)
    merged["TOTAL_rain"] = merged[["POONDI_rain", "CHOLAVARAM_rain", "REDHILLS_rain", "CHEMBARAMBAKKAM_rain"]].mean(axis=1)
    return merged


def load_all_dataset1(data_dir: Path | None = None) -> Dataset1Bundle:
    """Load, deduplicate, and aggregate all datasets in dataset1/."""
    ddir = data_dir or DATASET1_DIR
    manifest = inspect_dataset1_manifest(ddir)
    res_daily = load_reservoir_levels_and_rainfall(ddir)
    ward_clean, ward_non_num = load_wardwise_clean(ddir / "chnwardwise.csv")
    admin = parse_admin_boundaries_kml(ddir / "chnadminboundaries.kml")
    pipes = parse_transmission_lines_kml(ddir / "chennaiwatertransmissionline.kml")

    # Aggregate zone-level (Areas 1..15) GIS & transmission statistics
    admin_agg = (
        admin.groupby("area_num", as_index=False)
        .agg(
            ward_polygons=("depot", "count"),
            zone_area_sqkm=("area_in_sqkm", "sum"),
            zone_lat=("centroid_lat", "mean"),
            zone_lon=("centroid_lon", "mean"),
        )
    )
    pipes_valid = pipes[pipes["area_num"].between(1, 15, inclusive="both")].copy()
    pipes_agg = (
        pipes_valid.groupby("area_num", as_index=False)
        .agg(
            pipe_segments=("objectid", "count"),
            total_pipe_km=("length_of_main_m", lambda s: float(s.sum() / 1000.0)),
            mean_pipe_mm=("size_of_pipe_mm", "mean"),
            max_pipe_mm=("size_of_pipe_mm", "max"),
        )
    )
    ward_agg = (
        ward_clean.groupby("area_num", as_index=False)
        .agg(
            ward_readings=("dept_no", "count"),
            mean_jan=("Jan", "mean"),
            mean_feb=("Feb", "mean"),
            mean_mar=("Mar", "mean"),
            mean_mar_jan_delta=("mar_jan_delta", "mean"),
        )
    )
    zone_summary = admin_agg.merge(pipes_agg, on="area_num", how="left").merge(ward_agg, on="area_num", how="left")
    zone_summary["area_num"] = zone_summary["area_num"].astype(int)
    zone_summary = zone_summary.sort_values("area_num").reset_index(drop=True)

    return Dataset1Bundle(
        file_manifest=manifest,
        reservoir_daily=res_daily,
        ward_clean=ward_clean,
        ward_non_numeric=ward_non_num,
        admin_boundaries=admin,
        transmission_lines=pipes,
        zone_gis_summary=zone_summary,
    )
