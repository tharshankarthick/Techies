"""Download HydraQ's public Chennai datasets into data/raw/ (idempotent), then rebuild data/processed/.

Usage:
    python scripts/fetch_public_datasets.py              # fetch whatever is missing, then rebuild processed files
    python scripts/fetch_public_datasets.py --only cmwssb --start 2020-11-05 --end 2026-12-14 --step-days 7
    python scripts/fetch_public_datasets.py --process-only   # no network; rebuild processed files + manifest

The app never calls this script: it reads the checked-in snapshot in data/processed/ and works offline.
Sources, licences and limitations are documented in docs/DATASETS.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydraq.data_pipeline import public_data as pdp  # noqa: E402

# Generic client name: no personal or project contact details are sent to third parties.
HEADERS = {"User-Agent": "HydraQ-open-data-fetcher/1.0 (python-requests; low-rate research client)"}
TIMEOUT_S = 40
RETRIES = 3
CMWSSB_URL = "https://cmwssb.tn.gov.in/lake-level"
DATAMEET_BASE = "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Chennai/"
OPEN_METEO_ELEVATION = "https://api.open-meteo.com/v1/elevation"
OVERPASS_ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]


def _get(url: str, *, params: dict | None = None, method: str = "GET", data: dict | None = None) -> requests.Response:
    """HTTP with timeout and exponential back-off. Raises after the last attempt; never bypasses access controls."""
    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            resp = requests.request(method, url, params=params, data=data, headers=HEADERS, timeout=TIMEOUT_S)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last = exc
            time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"{url}: {last}")


def _write_atomic(path: Path, payload: bytes) -> None:
    """Replace a file only after the new content is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(path)


# ---------------------------------------------------------------- datameet (CC BY-SA 2.5 India)
def fetch_datameet(refresh: bool = False) -> None:
    out = pdp.RAW / "datameet_chennai"
    for name, check in (("Wards.geojson", pdp.validate_feature_collection), ("Zones.geojson", pdp.validate_feature_collection), ("Readme.md", None)):
        target = out / name
        if target.exists() and not refresh:
            print(f"datameet {name}: present, skipped")
            continue
        body = _get(DATAMEET_BASE + name).content
        if check:
            check(json.loads(body))  # validate before replacing anything
        _write_atomic(target, body)
        print(f"datameet {name}: {len(body):,} bytes")


# ---------------------------------------------------------------- CMWSSB lake level (official web table)
def fetch_cmwssb(start: date, end: date, step_days: int, extra: list[date], refresh: bool = False, pause_s: float = 1.5) -> None:
    out = pdp.RAW / "cmwssb_lake_level"
    days = sorted({start + timedelta(days=i) for i in range(0, (end - start).days + 1, step_days)} | set(extra) | {end})
    todo = [d for d in days if refresh or not (out / f"{d.isoformat()}.json").exists()]
    print(f"CMWSSB: {len(days)} dates requested, {len(todo)} to fetch")
    for i, day in enumerate(todo, start=1):
        try:
            resp = _get(CMWSSB_URL, params={"date": day.strftime("%d-%m-%Y")})
            record = pdp.parse_cmwssb_lake_html(resp.text)
            if record["published_date"] != day.isoformat():
                raise ValueError(f"page shows {record['published_date']}, asked for {day}")
            record.update({"requested_date": day.isoformat(), "url": resp.url, "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "html_sha256": hashlib.sha256(resp.content).hexdigest()})
            _write_atomic(out / f"{day.isoformat()}.json", json.dumps(record, indent=1).encode("utf-8"))
        except Exception as exc:  # keep going; a missing day is reported, never filled in
            print(f"  {day}: FAILED ({exc})")
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}")
        time.sleep(pause_s)


# ---------------------------------------------------------------- Open-Meteo elevation (Copernicus DEM GLO-90)
def fetch_elevation(batch_size: int = 100, pause_s: float = 12.0) -> None:
    """Open-Meteo counts every coordinate against its per-minute quota, so batches are paced and saved one by one (resumable)."""
    cache = pdp.RAW / "open_meteo_elevation" / "elevation_points.csv"
    known = pdp.read_elevation_cache(cache)
    needed = [p for p in pdp.elevation_query_points() if p not in known]
    print(f"Elevation: {len(known)} cached, {len(needed)} to fetch")
    for i in range(0, len(needed), batch_size):
        batch = needed[i:i + batch_size]
        params = {"latitude": ",".join(f"{lat:.3f}" for lat, _ in batch), "longitude": ",".join(f"{lon:.3f}" for _, lon in batch)}
        for attempt in range(4):
            try:
                values = _get(OPEN_METEO_ELEVATION, params=params).json().get("elevation", [])
                break
            except RuntimeError as exc:
                if attempt == 3:
                    raise
                print(f"  quota/HTTP problem ({exc}); waiting 70 s")
                time.sleep(70)
        if len(values) != len(batch):
            raise ValueError("elevation response length does not match request")
        pdp.append_elevation_cache(cache, [(lat, lon, z) for (lat, lon), z in zip(batch, values)], retrieved=date.today().isoformat())
        print(f"  {min(i + batch_size, len(needed))}/{len(needed)}")
        time.sleep(pause_s)


# ---------------------------------------------------------------- OpenStreetMap (ODbL) via Overpass
def fetch_osm(refresh: bool = False) -> None:
    target = pdp.RAW / "osm" / "overpass_water_features.json"
    if target.exists() and not refresh:
        print("OSM: snapshot present, skipped")
        return
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            body = _get(endpoint, method="POST", data={"data": pdp.OVERPASS_QUERY}).json()
            if not isinstance(body.get("elements"), list):
                raise ValueError("no elements")
            body["endpoint"], body["retrieved_at"] = endpoint, datetime.now(timezone.utc).isoformat(timespec="seconds")
            _write_atomic(target, json.dumps(body, indent=1).encode("utf-8"))
            print(f"OSM: {len(body['elements'])} elements from {endpoint}")
            return
        except Exception as exc:
            print(f"OSM: {endpoint} unavailable ({str(exc)[:120]})")
    print("OSM: no Overpass endpoint answered; the existing snapshot (if any) is kept.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["datameet", "cmwssb", "elevation", "osm"], action="append")
    ap.add_argument("--start", default="2020-11-05", help="first CMWSSB date (ISO)")
    ap.add_argument("--end", default=date.today().isoformat(), help="last CMWSSB date (ISO)")
    ap.add_argument("--step-days", type=int, default=7)
    ap.add_argument("--refresh", action="store_true", help="re-download files that already exist")
    ap.add_argument("--process-only", action="store_true")
    args = ap.parse_args()
    if not args.process_only:
        steps = args.only or ["datameet", "osm", "cmwssb", "elevation"]
        if "datameet" in steps:
            fetch_datameet(args.refresh)
        if "osm" in steps:
            fetch_osm(args.refresh)
        if "cmwssb" in steps:
            overlap = [date(2020, 11, 1), date(2020, 11, 15), date(2020, 12, 1), date(2020, 12, 3)]  # dates also in dataset1, for a consistency check
            fetch_cmwssb(date.fromisoformat(args.start), date.fromisoformat(args.end), args.step_days, overlap, args.refresh)
        if "elevation" in steps:
            fetch_elevation()
    pdp.build_processed()
    print("Processed files and manifest rebuilt.")


if __name__ == "__main__":
    main()
