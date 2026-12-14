"""Public Chennai datasets: parsing, validation, crosswalks and offline loaders.

Raw downloads live in data/raw/ and are never edited. Everything the app reads is rebuilt into
data/processed/ by `build_processed()` (run by scripts/fetch_public_datasets.py). No function here
touches the network, so the app keeps working offline from the checked-in snapshot.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MANIFEST = ROOT / "data" / "public_datasets_manifest.json"
KML_PATH = ROOT / "dataset1" / "chennaiwatertransmissionline.kml"
WARD_POINTS = ROOT / "results" / "ml_training" / "ward_clustered_predictions.csv"
KML_NS = {"kml": "http://www.opengis.net/kml/2.2"}

# Chennai study area used for coordinate checks (covers Poondi to Nemmeli; Veeranam is outside on purpose).
CHENNAI_BBOX = (79.70, 12.60, 80.40, 13.45)  # min_lon, min_lat, max_lon, max_lat

OVERPASS_QUERY = """[out:json][timeout:90];
(
 nwr["man_made"~"^(water_works|pumping_station)$"](12.75,79.85,13.40,80.40);
 nwr["water"="reservoir"]["name"](11.20,79.40,13.45,80.40);
);
out tags center;"""

CMWSSB_COLUMNS = ["reservoir", "full_tank_level_ft", "capacity_mcft", "level_ft", "storage_mcft", "storage_pct",
                  "inflow_cusecs", "outflow_cusecs", "rainfall_mm", "storage_same_day_last_year_mcft"]
# Portal names -> names used by dataset1 / the forecasting tables. Explicit; nothing is matched fuzzily.
CMWSSB_TO_DATASET1 = {"POONDI": "POONDI", "CHOLAVARAM": "CHOLAVARAM", "PUZHAL": "REDHILLS", "CHEMBARAMBAKKAM": "CHEMBARAMBAKKAM",
                      "KANNANKOTTAI THERVOY KANDIGAI": "KANNANKOTTAI", "VEERANAM": "VEERANAM", "TOTAL": "TOTAL"}

# Explicit facility crosswalk: HydraQ record -> OpenStreetMap element, matched by name AND feature type, checked by hand.
# Records with no unambiguous OSM feature stay unmatched (lat/lon left empty) instead of being guessed.
FACILITY_CROSSWALK = [
    # hydraq_id, hydraq_name, osm_type, osm_id, osm_name, basis, confidence
    ("RES_POONDI", "Poondi", "way", 164799202, "Poondi Lake", "name + water=reservoir (alt_name Sathyamoorthy Sagar)", "high"),
    ("RES_CHOLA", "Cholavaram", "way", 25394523, "Sholavaram Lake", "alternate spelling Sholavaram/Cholavaram + water=reservoir", "high"),
    ("RES_REDHILLS", "Puzhal / Red Hills", "way", 25394157, "Puzhal Lake", "name + water=reservoir", "high"),
    ("RES_CHEM", "Chembarambakkam", "way", 25453624, "Chembarambakkam Lake", "name + water=reservoir", "high"),
    ("RES_KANNAN", "Kannankottai-Thervoy Kandigai", None, None, None, "no named reservoir feature in the OSM snapshot", "unmatched"),
    ("RES_VEER", "Veeranam", None, None, None, "no named reservoir feature in the OSM snapshot", "unmatched"),
    ("WTP_KILPAUK", "Kilpauk WTP", "way", 30973300, "Kilpauk Water Works", "name + man_made=water_works", "high"),
    ("WTP_REDHILLS", "Red Hills (Puzhal) WTP", None, None, None, "not tagged as water works in OSM", "unmatched"),
    ("WTP_CHEM", "Chembarambakkam WTP", None, None, None, "not tagged as water works in OSM", "unmatched"),
    ("WTP_VADAKUTHU", "Vadakuthu WTP (Veeranam)", None, None, None, "outside the queried area / not tagged", "unmatched"),
    ("WTP_SURAPATTU", "Surapattu WTP", None, None, None, "OSM 'Metrowater Plant Surapet' is tagged wastewater_plant; type conflict, left unmatched", "unmatched"),
    ("DESAL_COMBINED", "Minjur & Nemmeli Desalination Plants", None, None, None, "not tagged in OSM", "unmatched"),
]


# ---------------------------------------------------------------- validation helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_feature_collection(doc: dict) -> int:
    """Raise unless `doc` is a GeoJSON FeatureCollection of (Multi)Polygons; return the feature count."""
    if doc.get("type") != "FeatureCollection" or not doc.get("features"):
        raise ValueError("not a non-empty GeoJSON FeatureCollection")
    for feat in doc["features"]:
        geom = feat.get("geometry") or {}
        if geom.get("type") not in ("Polygon", "MultiPolygon"):
            raise ValueError(f"unexpected geometry {geom.get('type')}")
    return len(doc["features"])


def in_bbox(lon: float, lat: float, bbox: tuple[float, float, float, float] = CHENNAI_BBOX) -> bool:
    return bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]


def _num(text: str) -> float | None:
    """Portal cells: '1,138.00' -> 1138.0; '-' or '' -> None (published as no value, kept as missing)."""
    text = (text or "").replace(",", "").strip()
    if text in ("", "-"):
        return None
    return float(text)


# ---------------------------------------------------------------- CMWSSB lake-level table
def parse_cmwssb_lake_html(html: str) -> dict[str, Any]:
    """Extract the published table exactly as text plus parsed numbers. Raises if the layout changed."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    banner = soup.find(string=re.compile(r"Lake Storage As On"))
    m = re.search(r"(\d{2})/(\d{2})/(\d{4})", banner or "")
    if not m:
        raise ValueError("date banner not found")
    published = date(int(m.group(3)), int(m.group(2)), int(m.group(1))).isoformat()
    table = next((t for t in soup.find_all("table") if "RESERVOIR" in t.get_text()), None)
    if table is None:
        raise ValueError("lake table not found")
    cells = [[c.get_text(strip=True) for c in tr.find_all(["td", "th"])] for tr in table.find_all("tr")]
    header, body = cells[0], [r for r in cells[1:] if r]
    if len(header) != len(CMWSSB_COLUMNS) or not header[0].upper().startswith("RESERVOIR"):
        raise ValueError(f"unexpected header {header}")
    if any(len(r) != len(CMWSSB_COLUMNS) for r in body):
        raise ValueError("ragged table rows")
    names = {r[0].upper() for r in body}
    if not {"POONDI", "CHEMBARAMBAKKAM", "TOTAL"} <= names:
        raise ValueError(f"unexpected reservoirs {sorted(names)}")
    return {"published_date": published, "header": header, "rows": body}


def cmwssb_frame(raw_dir: Path | None = None) -> pd.DataFrame:
    """Long table, one row per date x reservoir, from the saved raw JSON tables."""
    rows = []
    for path in sorted((raw_dir or RAW / "cmwssb_lake_level").glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        for cells in rec["rows"]:
            row = {"date": rec["published_date"], "reservoir_portal": cells[0].upper()}
            row.update({col: _num(val) for col, val in zip(CMWSSB_COLUMNS[1:], cells[1:])})
            row["reservoir"] = CMWSSB_TO_DATASET1.get(row["reservoir_portal"], row["reservoir_portal"])
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(["date", "reservoir"]).sort_values(["date", "reservoir"]).reset_index(drop=True)
        df["data_status"] = "observed"
        df["source"] = "CMWSSB lake-level web table"
        # Kept exactly as published; implausible values are flagged, never corrected or dropped.
        over = (df["reservoir"] != "TOTAL") & (df["storage_mcft"] > df["capacity_mcft"] * 1.001)
        df["quality_flag"] = over.map({True: "storage above capacity as published (likely publication error)", False: ""})
    return df


def check_cmwssb(df: pd.DataFrame) -> list[str]:
    """Quality findings (strings). Empty list = no problems found."""
    issues = []
    lakes = df[df["reservoir"] != "TOTAL"]
    over = lakes[lakes["storage_mcft"] > lakes["capacity_mcft"] * 1.001]
    if not over.empty:
        issues.append(f"{len(over)} rows report storage above capacity")
    neg = lakes[lakes["storage_mcft"] < 0]
    if not neg.empty:
        issues.append(f"{len(neg)} rows report negative storage")
    for day, grp in df.groupby("date"):
        total = grp.loc[grp["reservoir"] == "TOTAL", "storage_mcft"]
        parts = grp.loc[grp["reservoir"] != "TOTAL", "storage_mcft"].sum()
        if len(total) and abs(float(total.iloc[0]) - parts) > 1.0:
            issues.append(f"{day}: TOTAL {float(total.iloc[0]):.0f} differs from sum of lakes {parts:.0f}")
    return issues


# ---------------------------------------------------------------- geometry (no extra dependency)
def _ring_contains(ring: list[list[float]], x: float, y: float) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def polygon_contains(geometry: dict, lon: float, lat: float) -> bool:
    """Even-odd point-in-polygon for GeoJSON Polygon / MultiPolygon (holes respected)."""
    polys = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    for poly in polys:
        if _ring_contains([p[:2] for p in poly[0]], lon, lat) and not any(_ring_contains([p[:2] for p in hole], lon, lat) for hole in poly[1:]):
            return True
    return False


ROMAN = {r: i for i, r in enumerate("I II III IV V VI VII VIII IX X XI XII XIII XIV XV".split(), start=1)}


def zone_number(props: dict) -> int | None:
    """datameet stores GCC zones as Roman numerals in Zone_No ('-' for the St. Thomas Mount cantonment, not a GCC zone)."""
    return ROMAN.get(str(props.get("Zone_No", "")).strip().upper())


def ward_zone_crosswalk(zones: dict, ward_points: pd.DataFrame) -> pd.DataFrame:
    """Put each depot centroid (dataset1) inside the GCC zone polygon that contains it, then compare with its CMWSSB area number."""
    shapes = [(zone_number(f["properties"]), f["properties"], f["geometry"]) for f in zones["features"]]
    out = []
    for row in ward_points.itertuples(index=False):
        lon, lat = float(row.centroid_lon), float(row.centroid_lat)
        hit = next(((num, props) for num, props, geom in shapes if polygon_contains(geom, lon, lat)), (None, {}))
        out.append({"area_num": int(row.area_num), "depot": int(row.dept_no), "location": row.Location,
                    "centroid_lat": lat, "centroid_lon": lon, "gcc_zone": hit[0], "gcc_zone_name": hit[1].get("Zone Name")})
    df = pd.DataFrame(out)
    df["area_equals_zone"] = df["gcc_zone"].notna() & (df["gcc_zone"] == df["area_num"])
    df["match_basis"] = "point-in-polygon of depot centroid in datameet GCC zone polygon"
    return df


# ---------------------------------------------------------------- KML transmission lines
def kml_segments(path: Path = KML_PATH) -> pd.DataFrame:
    """One row per KML placemark: IDs, published attributes as text, end coordinates, vertex count."""
    root = ET.parse(path).getroot()
    rows = []
    for pm in root.findall(".//kml:Placemark", KML_NS):
        coords = pm.find(".//kml:LineString//kml:coordinates", KML_NS)
        sd = {d.attrib.get("name"): (d.text or "").strip() for d in pm.findall(".//kml:SimpleData", KML_NS)}
        pts = [tuple(map(float, t.split(",")[:2])) for t in (coords.text or "").split()] if coords is not None else []
        if not pts:
            continue
        rows.append({"objectid": sd.get("objectid"), "wmt_id": sd.get("wmt_id"), "from_node": sd.get("from_id_tapping_point") or None,
                     "to_node": sd.get("to_id_inclusion_point") or None, "length_m": pd.to_numeric(sd.get("length_of_main_m"), errors="coerce"),
                     "size_code": sd.get("size_of_pipe_mm") or None, "material_code": sd.get("material_of_pipe") or None,
                     "start_lon": pts[0][0], "start_lat": pts[0][1], "end_lon": pts[-1][0], "end_lat": pts[-1][1], "vertices": len(pts)})
    return pd.DataFrame(rows)


def kml_topology(segments: pd.DataFrame) -> dict[str, Any]:
    """Graph built only from the published from/to node IDs (no geometric snapping)."""
    parent: dict[str, str] = {}

    def find(a: str) -> str:
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    linked = segments.dropna(subset=["from_node", "to_node"])
    for a, b in zip(linked["from_node"], linked["to_node"]):
        parent[find(a)] = find(b)
    comps = defaultdict(int)
    for node in list(parent):
        comps[find(node)] += 1
    sizes = sorted(comps.values(), reverse=True)
    return {"segments": int(len(segments)), "segments_with_both_node_ids": int(len(linked)), "nodes": int(len(parent)),
            "connected_components": int(len(sizes)), "largest_component_nodes": int(sizes[0]) if sizes else 0,
            "basis": "union of published from_id_tapping_point -> to_id_inclusion_point pairs; no proximity snapping"}


# ---------------------------------------------------------------- elevation cache
def _key(lat: float, lon: float) -> tuple[float, float]:
    """0.001 deg (~110 m) grid: about the 90 m DEM cell, and halves the number of API calls."""
    return (round(lat, 3), round(lon, 3))


def elevation_query_points() -> list[tuple[float, float]]:
    pts: set[tuple[float, float]] = set()
    seg = kml_segments()
    for lat, lon in zip(seg["start_lat"], seg["start_lon"]):
        pts.add(_key(lat, lon))
    for lat, lon in zip(seg["end_lat"], seg["end_lon"]):
        pts.add(_key(lat, lon))
    if WARD_POINTS.exists():
        w = pd.read_csv(WARD_POINTS).dropna(subset=["centroid_lat", "centroid_lon"])
        pts |= {_key(a, b) for a, b in zip(w["centroid_lat"], w["centroid_lon"])}
    return sorted(pts)


def read_elevation_cache(path: Path) -> dict[tuple[float, float], float]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {(float(a), float(b)): float(z) for a, b, z in zip(df["lat"], df["lon"], df["elevation_m"])}


def append_elevation_cache(path: Path, rows: Iterable[tuple[float, float, float]], retrieved: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["lat", "lon", "elevation_m", "retrieved"])
        for lat, lon, z in rows:
            w.writerow([lat, lon, z, retrieved])


# ---------------------------------------------------------------- build processed + manifest
def build_processed() -> dict[str, Any]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    obs = cmwssb_frame()
    if not obs.empty:
        obs.to_csv(PROCESSED / "cmwssb_lake_levels_observed.csv", index=False)
        report["cmwssb_issues"] = check_cmwssb(obs)

    zones_path = RAW / "datameet_chennai" / "Zones.geojson"
    if zones_path.exists() and WARD_POINTS.exists():
        zones = json.loads(zones_path.read_text(encoding="utf-8"))
        wards = pd.read_csv(WARD_POINTS).dropna(subset=["centroid_lat", "centroid_lon"])
        ward_zone_crosswalk(zones, wards).to_csv(PROCESSED / "depot_gcc_zone_crosswalk.csv", index=False)

    seg = kml_segments()
    cache = read_elevation_cache(RAW / "open_meteo_elevation" / "elevation_points.csv")
    if cache:
        seg["start_elevation_m"] = [cache.get(_key(a, b)) for a, b in zip(seg["start_lat"], seg["start_lon"])]
        seg["end_elevation_m"] = [cache.get(_key(a, b)) for a, b in zip(seg["end_lat"], seg["end_lon"])]
        seg["elevation_source"] = "Copernicus DEM GLO-90 via Open-Meteo (ground surface, not pipe invert)"
    seg.to_csv(PROCESSED / "kml_transmission_segments.csv", index=False)
    (PROCESSED / "kml_topology_summary.json").write_text(json.dumps(kml_topology(seg), indent=1), encoding="utf-8")

    osm_path = RAW / "osm" / "overpass_water_features.json"
    if osm_path.exists():
        osm = json.loads(osm_path.read_text(encoding="utf-8"))
        by_id = {(e["type"], e["id"]): e for e in osm["elements"]}
        rows = []
        for hid, hname, otype, oid, oname, basis, conf in FACILITY_CROSSWALK:
            el = by_id.get((otype, oid)) if otype else None
            if otype and el is None:
                raise ValueError(f"crosswalk target {otype}/{oid} missing from OSM snapshot")
            lat = el.get("lat") if el else None
            lon = el.get("lon") if el else None
            if el and lat is None:
                lat, lon = el["center"]["lat"], el["center"]["lon"]
            if el and el["tags"].get("name") != oname:
                raise ValueError(f"OSM {otype}/{oid} is now named {el['tags'].get('name')!r}, expected {oname!r}")
            rows.append({"hydraq_id": hid, "hydraq_name": hname, "osm_ref": f"{otype}/{oid}" if otype else None, "osm_name": oname,
                         "lat": lat, "lon": lon, "match_basis": basis, "confidence": conf, "location_source": "OpenStreetMap (ODbL)" if el else None})
        pd.DataFrame(rows).to_csv(PROCESSED / "facility_locations.csv", index=False)

    write_manifest()
    return report


DATASETS = [
    {"name": "CMWSSB daily lake storage (sampled dates + overlap checks)", "files": "data/raw/cmwssb_lake_level/*.json", "processed": "data/processed/cmwssb_lake_levels_observed.csv",
     "source_url": "https://cmwssb.tn.gov.in/lake-level?date=DD-MM-YYYY", "publisher": "Chennai Metropolitan Water Supply and Sewerage Board (official)",
     "license": "No reuse licence stated on the site (Terms of Use page covers privacy only). Factual figures stored with attribution; raw HTML not redistributed, only the published table cells and the page hash.",
     "coverage": "6 CMWSSB reservoirs + total", "units": "ft, MCFT, %, cusecs, mm", "crs": "n/a", "data_status": "observed",
     "transform": "table cells kept verbatim in raw JSON; '-' -> missing; numbers parsed; PUZHAL mapped to REDHILLS, as in dataset1"},
    {"name": "GCC zones and wards (Transparent Chennai via DataMeet)", "files": "data/raw/datameet_chennai/*.geojson", "processed": "data/processed/depot_gcc_zone_crosswalk.csv",
     "source_url": "https://github.com/datameet/Municipal_Spatial_Data/tree/master/Chennai", "publisher": "DataMeet community (data from Transparent Chennai)",
     "license": "CC BY-SA 2.5 India (stated in Chennai/Readme.md)", "coverage": "Greater Chennai Corporation, 15 zones / 200 wards (2011 delimitation, pre-2022 ward redraw)",
     "units": "degrees", "crs": "WGS84 (urn:ogc:def:crs:OGC:1.3:CRS84)", "data_status": "boundary reference (secondary source)",
     "transform": "point-in-polygon of dataset1 depot centroids in zone polygons; derived crosswalk shared under CC BY-SA 2.5 IN"},
    {"name": "OpenStreetMap water features (reservoirs, water works, pumping stations)", "files": "data/raw/osm/overpass_water_features.json", "processed": "data/processed/facility_locations.csv",
     "source_url": "https://www.openstreetmap.org (Overpass query in hydraq/data_pipeline/public_data.py)", "publisher": "OpenStreetMap contributors",
     "license": "ODbL 1.0 (© OpenStreetMap contributors)", "coverage": "Chennai region bbox; reservoirs to Veeranam latitude", "units": "degrees", "crs": "WGS84",
     "data_status": "volunteered geographic information (secondary)", "transform": "explicit name+type crosswalk to HydraQ facilities; unmatched records left empty"},
    {"name": "Ground elevation at KML segment ends and depot centroids", "files": "data/raw/open_meteo_elevation/elevation_points.csv", "processed": "data/processed/kml_transmission_segments.csv",
     "source_url": "https://api.open-meteo.com/v1/elevation", "publisher": "Open-Meteo (Copernicus DEM GLO-90, © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the EU and ESA)",
     "license": "Open-Meteo data CC BY 4.0; Copernicus DEM free licence with attribution", "coverage": "points only", "units": "metres above sea level (EGM2008 geoid)", "crs": "WGS84",
     "data_status": "modelled terrain (90 m DEM), not surveyed pipe invert levels", "transform": "coordinates rounded to 0.001 deg (~110 m, close to the 90 m DEM cell); joined to segment ends by rounded coordinate"},
    {"name": "Chennai water transmission lines (existing, re-profiled)", "files": "dataset1/chennaiwatertransmissionline.kml", "processed": "data/processed/kml_transmission_segments.csv, data/processed/kml_topology_summary.json",
     "source_url": "Supplied with the project (OpenCity / CMWSSB KML); data.opencity.in returned a Cloudflare challenge to scripted requests, so the licence could not be re-checked", "publisher": "CMWSSB via OpenCity (as supplied)",
     "license": "as supplied with the project; not re-verified", "coverage": "CMWSSB transmission mains", "units": "length m; size and material are numeric codes with no code table", "crs": "WGS84",
     "data_status": "observed geometry", "transform": "one row per placemark; topology from published node IDs only"},
]


# What a calibrated hydraulic model (e.g. EPANET) needs, and what the project actually has.
HYDRAULIC_INPUTS = [
    ("Pipe geometry", "Partial", "KML transmission mains (5,700 segments, WGS84). Distribution network not available."),
    ("Pipe connectivity", "Partial", "Published from/to node IDs give 291 separate components (largest 575 nodes); not one connected network."),
    ("Pipe diameter", "Unclear", "size_of_pipe_mm holds values such as 14, 16, 44 with no code table; cannot be read as millimetres."),
    ("Pipe material / roughness", "Unavailable", "material_of_pipe is a numeric code with no code table; no Hazen-Williams C or roughness data."),
    ("Pipe length", "Available", "length_of_main_m per segment (53 missing)."),
    ("Ground elevation", "Modelled", "Copernicus DEM 90 m at segment ends and depot centroids; ground surface, not pipe invert."),
    ("Node demands", "Unavailable", "Only zone/sector MLD estimates; no metered node demand."),
    ("Pressures / heads (boundary conditions)", "Unavailable", "No reservoir outlet heads, service-reservoir levels or pressure logs published."),
    ("Pumps (curves, schedules)", "Unavailable", "A few pumping stations located in OSM; no curves or schedules."),
    ("Valves (type, setting, status)", "Unavailable", "Not published."),
    ("Reservoir storage", "Available", "CMWSSB lake table (observed), dataset1 history 2004-2020."),
    ("Treatment / source capacities", "Available", "Installed capacities from project reports (data/hydraq)."),
]


def write_manifest() -> None:
    entries = []
    for ds in DATASETS:
        files = []
        for pattern in [p.strip() for p in (ds["files"] + ", " + ds["processed"]).split(",")]:
            for path in sorted(ROOT.glob(pattern)):
                if path.is_file():
                    files.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        entry = dict(ds, files_detail=files[:12], file_count=len(files))
        if ds["processed"].endswith("cmwssb_lake_levels_observed.csv") and (PROCESSED / "cmwssb_lake_levels_observed.csv").exists():
            dates = pd.read_csv(PROCESSED / "cmwssb_lake_levels_observed.csv", usecols=["date"])["date"]
            entry["observation_dates"] = f"{dates.min()} to {dates.max()} ({dates.nunique()} dates)"
        entries.append(entry)
    MANIFEST.write_text(json.dumps({"generated": date.today().isoformat(), "datasets": entries}, indent=1), encoding="utf-8")


def compare_with_series(series: pd.DataFrame, official: pd.DataFrame, lakes: Iterable[str]) -> pd.DataFrame:
    """Official readings vs the project's daily series on the same dates, split by the series' data status.
    Reports differences only; neither source is overwritten."""
    if official.empty:
        return pd.DataFrame()
    s = series.copy()
    s["Date"] = pd.to_datetime(s["Date"])
    o = official.copy()
    o["date"] = pd.to_datetime(o["date"])
    rows = []
    for lake in lakes:
        merged = o[o["reservoir"] == lake][["date", "storage_mcft"]].merge(s[["Date", lake, "Data_Status"]], left_on="date", right_on="Date").dropna(subset=["storage_mcft", lake])
        for status, grp in merged.groupby("Data_Status"):
            diff = grp[lake] - grp["storage_mcft"]
            rows.append({"Reservoir": lake, "Series status": status, "Dates compared": len(grp), "Mean abs. difference (MCFT)": round(float(diff.abs().mean()), 1),
                         "Mean bias, series minus official (MCFT)": round(float(diff.mean()), 1), "First": grp["date"].min().date(), "Last": grp["date"].max().date()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- app loaders (offline)
def load_cmwssb_observed() -> pd.DataFrame:
    path = PROCESSED / "cmwssb_lake_levels_observed.csv"
    return pd.read_csv(path, parse_dates=["date"]) if path.exists() else pd.DataFrame()


def load_gcc_zones() -> dict | None:
    path = RAW / "datameet_chennai" / "Zones.geojson"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_csv(name: str) -> pd.DataFrame:
    path = PROCESSED / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {"datasets": []}
