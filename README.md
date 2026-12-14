# HydraQ — Chennai Water Allocation Studio

**Simulation-first decision support for allocating scarce water fairly across Chennai, with a classical optimiser and a small, honest quantum (QAOA) experiment.**

**Competition:** Quantum Learn-a-thon 2026 · **Study region:** Chennai, Tamil Nadu, India

> **Scope & safety disclaimer.** HydraQ is a research prototype. It does **not** connect to, read live telemetry from, or control any reservoir, pump, valve, pipeline or municipal system, and it is **not** an official Chennai Metropolitan Water Supply and Sewerage Board (CMWSSB) or Greater Chennai Corporation (GCC) tool. Quantum results come from a **local CPU simulator**, not quantum hardware, and no quantum advantage is claimed.

---

## What it does

HydraQ solves a one-day allocation problem: given the water that is available today (reservoirs, desalination, Veeranam, groundwater, reused TTRO water) and estimated demand by zone and sector, how should it be shared so that hospitals and household minimums are protected first and shortages are spread evenly?

- **Allocation model.** A five-stage lexicographic OR-Tools CP-SAT model (critical minimums → other floors → weighted shortage → equal residential service → cost and reuse). Each stage may only improve its own goal without worsening an earlier one.
- **Policy baselines.** The same supply divided by a proportional split and by a priority-first greedy rule, for comparison.
- **Scenario simulation.** One input (reservoir output, desalination output or demand level) is swept over 3–15 frames. **Every frame is a separate, real CP-SAT solve**; playback only moves between frames that are already solved. Frames are not calendar days and no reservoir physics is modelled.
- **Quantum lab.** A small reserve-dispatch subproblem becomes a QUBO (9 qubits by default) and is solved by exact 2ⁿ enumeration, CP-SAT and two-seed QAOA. A six-node Max-Cut walkthrough shows the classical/quantum loop and replays each recorded round.
- **ML & GIS atlas.** Reservoir 30-day forecast and ward-reading models trained on the supplied `dataset1/` files, with held-out scores next to simple baselines, and the real KML transmission-line geometry.

Fairness is reported with the **Jain index** for residential zones: **1.00 means every zone receives the same share of its household demand**; lower values mean some zones are served less than others.

## The ten sections

| Section | What you can do |
|---|---|
| **Overview** | Plain-language summary of the solved day, five KPIs, sector mix (2D) or city network (3D), and a policy benchmark. |
| **Water situation** | Reservoir timeline with exact daily values, data-status line styles, uncertainty band, capacity line and dated spot checks; or all reservoirs in 3D (date × reservoir × storage). Backtest of the 2026 outlook. |
| **Allocation model** | Sankey flow diagram, source × zone × flow 3D stems, or the 3D network; the solver's stage-by-stage priorities and binding constraints as tables. |
| **Spatial network** | Inspectable 3D network, a highlight-a-feeder control, and **real geography**: KML lines with wards coloured by the solved service of their model zone. |
| **Scenario studio** | Presets, reset, supply/demand sliders, baseline comparison, and the **scenario simulation** player (play, pause, step, reset, speed, timeline scrubber, save runs, overlay a saved run, deltas vs first frame or reported baseline, "what changed" table). |
| **Policy comparison** | Service, critical coverage, hospitals, residential fairness and worst-served zone for each approach; grouped bars (2D) or sector × policy × service (3D). |
| **Quantum lab** | Max-Cut hybrid loop with round replay; the exact + CP-SAT + multi-seed QAOA benchmark with stage-by-stage progress and Cancel. |
| **Compute intelligence** | Measured cold vs cached solve time and which solver handles which job. |
| **ML & GIS atlas** | Model scores, KML layer controls (pipelines, ward clusters, minimum pipe size, ward search, box/lasso selection), wards in 3D (lon × lat × reading), forecast vs observed, cluster profiles, retraining. |
| **Data & methods** | Sources, units, data-status definitions, equations and limitations. |

A **Presentation tour** (sidebar toggle) walks through seven steps of a demo using the real data and solver.

Every 3D chart has a 2D alternative on the same page, exact values on hover, and a one-line control hint (drag to rotate, scroll to zoom, double-click to reset).

## Data and honesty rules

- **Observed, estimated, planned, simulated and synthetic data are labelled separately** throughout the app.
- Reservoir history in `dataset1/` is **observed** from 2004 to **3 Dec 2020**. Values after that date are **estimates**, and the 2026 line is a **climatology outlook**. None of it is live telemetry.
- Storage is in **MCFT** (million cubic feet; 1 MCFT ≈ 28.3 million litres). Flows are in **MLD** (million litres per day).
- Map geometry comes only from the supplied KML files: `dataset1/chennaiwatertransmissionline.kml` (5,700 line segments) and the depot boundary KML (ward centroids). No map tiles are needed, so maps work offline.
- The ward CSV readings have **no stated unit**; the app says so wherever they appear.
- Model zones (North, Central, South) are synthetic clusters of GCC zones 1–5, 6–10 and 11–15. The real-geography view assumes CMWSSB areas I–XV follow GCC zone numbers 1–15, and it says so on the page.
- Planned supply (the +215 MLD external contingency and TTRO expansion) is off by default and labelled *planned* when enabled.

## Public datasets

`scripts/fetch_public_datasets.py` downloads public Chennai data into `data/raw/` and rebuilds `data/processed/`. Each source's licence, dates, units, hashes and transformation steps are in `data/public_datasets_manifest.json` and [docs/DATASETS.md](docs/DATASETS.md). The app reads only the saved snapshot and needs no internet.

| Dataset | Source and licence | How HydraQ uses it |
|---|---|---|
| Lake storage, Nov 2020 to 14 Dec 2026 (weekly to mid-2022, then every 28 days) | CMWSSB lake-level table (official; no reuse licence stated, attributed) | Official readings on the reservoir timeline; check of the estimates and the 2026 outlook |
| GCC zones and wards | DataMeet / Transparent Chennai, CC BY-SA 2.5 IN | Zone outlines on the map; point-in-polygon test of the area-to-zone assumption (180 of 193 depots agree) |
| Reservoir and treatment-works locations | OpenStreetMap, ODbL | Located facilities on the real-geography map, by explicit name-and-type match |
| Ground elevation at KML segment ends | Copernicus DEM GLO-90 via Open-Meteo, CC BY 4.0 | Elevation in the map hover (ground surface, not pipe level) |

**Hydraulic inputs that are still missing:**
- pipe roughness and decoded diameters;
- a connected network (the published node IDs give 291 separate pieces);
- node demands, pressures, pumps and valves.

Because of these gaps, the flow view remains an allocation-flow visualisation. It is not a hydraulic simulation.

## Performance

Measured on the development machine (Windows, Python 3.14.6, Streamlit 1.68, Plotly 7.2) with the same scripts before and after this upgrade.

| Measurement | Before | After |
|---|---|---|
| App import (incl. scikit-learn, Qiskit) | 3.43 s | 1.77 s (Qiskit and scikit-learn load only on the pages that use them) |
| First script run (AppTest, cold) | 4.07 s | 1.82–1.99 s |
| Water situation chart payload | 2,390 KB | 807 KB (one view sent at a time; 3D history at weekly samples) |
| ML & GIS atlas chart payload | 1,546 KB | 638 KB (one hover point per KML segment instead of per vertex) |
| Overview `main()` warm rerun (bare mode) | 0.043 s | 0.004 s (solved figures cached by solver inputs) |
| CP-SAT allocation solve | 0.06–0.08 s | unchanged (model not modified) |
| QAOA trial, 9 qubits, 512 shots | 0.4–0.7 s | unchanged |
| Simulation, 7 frames | — | ≈ 0.9–1.0 s first time; repeated frames come from the solve cache |

Full AppTest page reruns measured 0.30–0.54 s after the change (0.19–0.35 s before). That harness time is dominated by re-executing a larger `app.py` module and AppTest overhead, not by the app's own work, which the bare-mode figure above isolates.

The QUBO benchmark now runs in a **separate worker process**. On Python 3.14 the Qiskit statevector path occasionally faulted natively inside its helper threads, which previously took the whole server down; it is now reported as a failed run and the app keeps working.

## Install and run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Tests (50 tests: models, simulation, charts, app smoke tests)
python -m pytest -q

# Launch the app
python -m streamlit run app.py
```

## Desktop app (Windows)

`release/HydraQ-Desktop.zip` (95 MB) is a portable Windows 10/11 build. It contains its own Python 3.14 and every package in `requirements.txt`, plus the checked-in datasets. It does not need an installer, an internet connection or administrator rights.

1. Unzip it.
2. Double-click `HydraQ.exe`.
3. HydraQ opens in its own Edge (or Chrome) app window. Closing the window stops the local server.

The first start unpacks and prepares the runtime in `%LOCALAPPDATA%\HydraQ`, which takes about two minutes. Later starts take a few seconds.

To rebuild the zip: `python desktop/build_desktop.py`. The script trims tests, headers, caches and notebook-only assets, packs everything with xz, and compiles the launcher with the .NET compiler that ships with Windows.

## Project layout

```text
app.py                         Streamlit app: ten sections, simulation player, benchmark orchestration
hydraq/
  data_pipeline/               Loader and validation for data/hydraq/*.csv
  models/                      Network model, scenario engine, CP-SAT allocation, policy baselines, fairness
  simulation.py                Deterministic scenario sweeps; snapshot, trajectory and diff helpers
  quantum/                     Subproblem, QUBO builder, exact/CP-SAT solvers, QAOA, Max-Cut demo,
                               benchmark.py (runs in a worker process)
  ml/                          dataset1 loaders (CSV, KML) and model training
  ui_charts.py                 Plotly figures (2D and 3D), shared palette
  ui_components.py             Theme CSS, KPI cards, badges, tables
data/hydraq/                   Sources, zones, links, sector demand, observations, source register
dataset1/                      Supplied reservoir, rainfall, ward and KML files
results/ml_training/           Saved model evaluations used by the atlas
tests/                         pytest suite
aquaq/, docs/                  Earlier AquaQ prototype and its documentation (kept for reference)
```

## Limitations

- One-day planning horizon. The simulation is a sweep of assumptions, not a hydrological time simulation.
- Most feeder capacities and zone boundaries are synthetic or estimated; see Data & methods in the app.
- The QUBO covers a small reserve-dispatch subproblem only. CP-SAT solves the full allocation; QAOA is included to study the method, not because it is faster or better here.
- Sector demand is estimated from population norms and reported figures, not metered consumption.

## Earlier prototype (AquaQ)

`aquaq/`, `diagnose.py`, `scripts/run_experiments.py` and `docs/` hold the earlier AquaQ prototype (a 3-stage CP-SAT model on a smaller sample network, with QUBO/QAOA experiments). Its documentation describes that model, not HydraQ's five-stage model. It is kept for reproducibility and is not used by the HydraQ app.
