# HydraQ public datasets

This register covers the public datasets added under `data/raw/` and `data/processed/`. The machine-readable manifest is `data/public_datasets_manifest.json`. It lists file sizes, SHA-256 hashes, licences and transformation steps.

**Reproduce:** run `python scripts/fetch_public_datasets.py`.
- Downloads are idempotent: existing files are skipped unless you pass `--refresh`.
- Every request has a timeout and retries with back-off.
- Content is validated before a file is replaced.

**Rebuild without network:** run `python scripts/fetch_public_datasets.py --process-only`.

**The app never downloads anything.** It reads the checked-in snapshot and works offline.

## 1. What the project already had

| Input | File | Status |
|---|---|---|
| Daily storage, 4 lakes, 2004 to 3 Dec 2020 (MCFT) | `dataset1/chennai_reservoir_levels.csv` | observed |
| Daily rainfall at the same lakes (mm) | `dataset1/chennai_reservoir_rainfall.csv` | observed |
| Transmission mains (5,700 KML placemarks) | `dataset1/chennaiwatertransmissionline.kml` | observed geometry |
| Depot boundaries and ward readings (unit not stated) | `dataset1/*.kml`, `dataset1/chnwardwise.csv` | observed |
| Sources, zones, links, sector demand | `data/hydraq/*.csv` | reported / estimated / synthetic, as labelled per row |

## 2. Datasets added

### 2.1 CMWSSB lake-level table (official, observed)

| Field | Value |
|---|---|
| Source | `https://cmwssb.tn.gov.in/lake-level?date=DD-MM-YYYY`, the public date form on the CMWSSB website |
| Licence | **No reuse licence is stated.** The site's Terms of Use page covers privacy only. |
| What is stored | The published table cells verbatim (`data/raw/cmwssb_lake_level/YYYY-MM-DD.json`) and the SHA-256 hash of each page. The site's HTML pages are not redistributed. Cite CMWSSB when reusing. |
| Coverage | Poondi, Cholavaram, Puzhal (Red Hills), Kannankottai-Thervoy Kandigai, Chembarambakkam, Veeranam, and Total |
| Dates | Weekly from 5 Nov 2020 to 2 Jun 2022, then every 28 days to 14 Dec 2026, plus 4 overlap dates in Nov–Dec 2020 (exact list in manifest). Not every day was fetched, to keep the request rate low. |
| Units | Level in ft; capacity and storage in MCFT; storage %; inflow and outflow in cusecs; rainfall in mm |
| Processed | `data/processed/cmwssb_lake_levels_observed.csv`, one row per date × reservoir, `data_status = observed` |

Transformations:
- A `-` cell becomes missing, never 0.
- Thousands separators are removed.
- `PUZHAL` is mapped to `REDHILLS`, the name dataset1 uses.

Validation:
- Every page must show the date that was asked for.
- Header and row layout are checked.
- Storage is checked against capacity and for negative values; exceptions are flagged, not changed.
- Total must equal the sum of the lakes.

**Quality flag.** On 15 Sep 2022 the portal lists Veeranam at 7,205 MCFT against a 1,465 MCFT capacity, and the level cell is blank. The value is kept exactly as published, and the row's `quality_flag` marks it as a likely publication error. It is not corrected or dropped. Veeranam is not used in the four-lake charts.

**Consistency with dataset1.** On the overlap dates (1 Nov, 15 Nov, 1 Dec and 3 Dec 2020), the official storage equals `dataset1/chennai_reservoir_levels.csv` exactly. dataset1 is therefore the same CMWSSB series. `tests/test_public_data.py` asserts this.

**What the comparison shows.** On 138 dates from Dec 2020 to Dec 2025, the project's estimated gap series is below the official storage. The mean bias, series minus official, is:

| Reservoir | Mean bias (MCFT) |
|---|---|
| Poondi | −830 |
| Cholavaram | −298 |
| Red Hills | −1,266 |
| Chembarambakkam | −1,534 |

The 2026 outlook is also low on 13 dates (−40 to −1,021 MCFT). The app reports these numbers; the estimates themselves are not changed.

**How the app uses it:**
- The Water situation timeline shows the readings as dark squares.
- An expander compares them with the project's estimates and 2026 outlook.
- The forecast model and its saved outputs are unchanged.

### 2.2 GCC zones and wards (DataMeet / Transparent Chennai)

| Field | Value |
|---|---|
| Source | `https://github.com/datameet/Municipal_Spatial_Data/tree/master/Chennai` (`Zones.geojson`, `Wards.geojson`, `Readme.md`) |
| Licence | **CC BY-SA 2.5 India**, as stated in `Chennai/Readme.md`. Derived files (the crosswalk) carry the same licence. |
| Coverage | 15 GCC zones plus the St. Thomas Mount cantonment (`Zone_No = '-'`), and 200 wards |
| Vintage | 2011 delimitation. The 2022 ward redraw is not reflected. |
| CRS | WGS84 (`urn:ogc:def:crs:OGC:1.3:CRS84`) |

Validation:
- Each file must be a FeatureCollection of Polygons.
- `Zone_No` is read as a Roman numeral.

**Crosswalk** (`data/processed/depot_gcc_zone_crosswalk.csv`):
- **Method.** Each dataset1 depot centroid is placed in the zone polygon that contains it (point-in-polygon), not matched by proximity. Each match is then compared with the depot's CMWSSB area number.
- **Result.** 180 of 193 depots (93%) fall in the GCC zone with the same number as their area. One depot (Karambakkam, area XI) is outside every polygon. The other 12 are near zone edges; area I has 7 depots inside zone 2.
- **Effect on the app.** Only 2 depots cross a North/Central/South model cluster. This supports the app's assumption that CMWSSB areas I–XV follow GCC zones 1–15, and the Spatial page now states the measured agreement.

### 2.3 OpenStreetMap water features

| Field | Value |
|---|---|
| Source | OpenStreetMap; the Overpass queries are in the snapshot file. `overpass-api.de` refused this network, and the public mirrors returned a server error, so the data came through the OpenStreetMap query-features service. |
| Licence | **ODbL 1.0**, © OpenStreetMap contributors |
| Data date | `timestamp_osm_base` 2026-12-14T08:36:21Z |
| Stored | `data/raw/osm/overpass_water_features.json`: all `water_works` and `pumping_station` elements in the Chennai bbox, plus the reservoirs used by the crosswalk. Unused wastewater plants and temple tanks are omitted. |
| Processed | `data/processed/facility_locations.csv` |

**Crosswalk.** Each match is explicit, by name and feature type, and checked by hand (`FACILITY_CROSSWALK` in `hydraq/data_pipeline/public_data.py`).
- Matched: Poondi, Sholavaram/Cholavaram, Puzhal and Chembarambakkam lakes, and Kilpauk Water Works.
- Left unmatched, with empty coordinates:
  - Kannankottai, Veeranam
  - Red Hills WTP, Chembarambakkam WTP, Vadakuthu WTP
  - Minjur/Nemmeli desalination
  - Surapattu: OSM tags it as a wastewater plant, which conflicts with the WTP record.
- If an OSM element is renamed, the processing step fails loudly.

### 2.4 Ground elevation (Copernicus DEM via Open-Meteo)

| Field | Value |
|---|---|
| Source | `https://api.open-meteo.com/v1/elevation` |
| Licence | Open-Meteo data CC BY 4.0. Copernicus DEM GLO-90: © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA. |
| Points | Ends of every KML segment and the depot centroids, rounded to 0.001° (about 110 m, close to the 90 m DEM cell): 3,174 points |
| Units | metres above the EGM2008 geoid |
| Stored | `data/raw/open_meteo_elevation/elevation_points.csv`, appended batch by batch so a stopped run resumes |
| Processed | `start_elevation_m` and `end_elevation_m` in `data/processed/kml_transmission_segments.csv` |

**Meaning.** This is modelled ground-surface height. It is **not** a surveyed pipe invert or hydraulic head.

**How the app uses it.** The KML map hover shows the ground elevation at each end of a segment.

### 2.5 KML transmission lines (existing file, re-profiled)

- `data/processed/kml_transmission_segments.csv` has one row per placemark.
- `data/processed/kml_topology_summary.json` holds the topology figures.

Findings:
- 5,487 of 5,700 segments publish both a `from_id_tapping_point` and a `to_id_inclusion_point`.
- Joining segments **only through those IDs** gives 5,627 nodes in **291 separate components**; the largest has 575 nodes. No geometric snapping was done.
- `size_of_pipe_mm` holds values such as 14, 16 and 44, and `material_of_pipe` holds codes 1–9. No code table is published, so neither can be read as diameter or material.
- 153 `wmt_id` values are duplicated, and 53 lengths are missing.
- 589 segment starts lie outside the Chennai bounding box; these are the Veeranam and Nemmeli corridors.

## 3. Hydraulic inputs: what is still missing

| Input | Availability |
|---|---|
| Pipe geometry | Partial: transmission mains only |
| Connectivity | Partial: 291 components from published IDs |
| Diameter | Unclear: coded field, no code table |
| Material / roughness | Unavailable |
| Length | Available (53 missing) |
| Elevation | Modelled ground surface (90 m DEM) |
| Node demands | Unavailable: zone/sector estimates only |
| Heads / pressures / boundary conditions | Unavailable |
| Pumps (curves, schedules) | Unavailable: a few locations from OSM |
| Valves | Unavailable |

**Consequence.** HydraQ cannot run a calibrated hydraulic simulation. The model cannot calculate pressure, velocity, head loss or travel time, and the app does not claim to. The 3D view on the Spatial network page remains an **allocation-flow visualisation** of CP-SAT results along schematic model links. The real KML pipes are drawn as geographic context only, with no flow assigned to them.

## 4. Sources that could not be used

| Source | Reason |
|---|---|
| `data.opencity.in` (OpenCity CKAN: CMWSSB KMLs, lake-level CSV) | HTTP 403 with a Cloudflare "Just a moment..." browser challenge to scripted requests. It was not bypassed. |
| `overpass-api.de` | The server replied that queries from this network are banned |
| `overpass.kumi.systems`, `overpass.private.coffee` | HTTP 200 with a server-side database error page |
| National Water Data Portal (`nwdp.nwic.gov.in`) | Reachable, but returned no Chennai reservoir or network datasets. Its Tamil Nadu hydromet sets are state-wide, and several are licensed non-commercial only. Not added. |
| Kaggle "Chennai Water Management" | Requires a login. Its content is the same CMWSSB series as dataset1. |
