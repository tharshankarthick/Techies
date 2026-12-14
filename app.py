"""HydraQ Studio — Hybrid Quantum-Classical Multi-Sector Water Allocation Platform."""

from __future__ import annotations

import json
import hashlib
import re
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from queue import Empty

from aquaq.data.forecasting_data import (
    RESERVOIR_CAPACITY_MCFT,
    load_combined_levels_df,
    load_external_spot_checks_df,
    load_forecast_2026_df,
    load_forecast_eval_df,
)
from hydraq.data_pipeline.loader import load_hydraq_bundle
from hydraq.ml.dataset1_loader import parse_transmission_line_coordinates_kml
from hydraq.models.allocation_model import solve_hydraq_cpsat
from hydraq.models.policy_baselines import (
    solve_priority_first_baseline,
    solve_proportional_baseline,
)
from hydraq.models.scenario_engine import SCENARIO_DEFINITIONS, build_hydraq_problem
from hydraq.models.water_network import QUALITY_COMPATIBILITY_MATRIX, SECTOR_LABELS, ScopeMode
from hydraq.quantum.benchmark import BenchmarkCancelled, run_dispatch_benchmark
from hydraq.quantum.maxcut_demo import EDGES as MAXCUT_EDGES, NODES as MAXCUT_NODES, run_maxcut_qaoa
from hydraq.flow_animation import build_flow_scene
from hydraq.data_pipeline import public_data as pdp
from hydraq.simulation import DRIVERS, SimulationConfig, config_dict, diff_snapshots, run_simulation, snapshot_from_result, trajectory_frame
from hydraq.ui_charts import (
    AREA_TO_MODEL_ZONE,
    COLORS,
    kml_segment_midpoints,
    node_label,
    plot_3d_network,
    plot_flow_matrix_3d,
    plot_flow_sankey,
    plot_geo_service_map,
    plot_grouped_bars,
    plot_maxcut_replay,
    plot_service_bars_3d,
    plot_trajectory,
    plot_wards_3d,
    plot_reservoir_storage_3d,
    plot_reservoir_timeline,
    plot_sector_allocation_bars,
    plot_transmission_kml_map,
    sector_breakdown_df,
    style_figure,
    zone_breakdown_df,
)
from hydraq.ui_components import (
    inject_studio_css,
    render_kpi_cards,
    render_notice_strip,
    render_page_header,
    render_register_card,
    render_sidebar_brand,
    render_sidebar_footer,
    render_topbar,
)

st.set_page_config(
    page_title="HydraQ — Water Allocation Studio",
    page_icon="H",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Heavy optional stacks (scikit-learn, Qiskit) are imported only on the pages that use them.
ML_RESULTS_DIR = Path(__file__).resolve().parent / "results" / "ml_training"

NAV_PAGES = [
    "Overview",
    "Water situation",
    "Allocation model",
    "Spatial network",
    "Scenario studio",
    "Policy comparison",
    "Quantum lab",
    "Compute intelligence",
    "ML & GIS atlas",
    "Data & methods",
]


@st.cache_resource(show_spinner=False)
def _load_bundle():
    return load_hydraq_bundle()


@st.cache_data(show_spinner=False)
def _load_forecast_tables():
    return (
        load_forecast_2026_df(),
        load_combined_levels_df(),
        load_forecast_eval_df(),
        load_external_spot_checks_df(),
    )


@st.cache_data(show_spinner=False)
def _load_pipe_map():
    """KML vertices (real line geometry) and one hover anchor per segment; parsed once per process."""
    vertices = parse_transmission_line_coordinates_kml()
    midpoints = kml_segment_midpoints(vertices)
    seg = pdp.load_csv("kml_transmission_segments.csv")
    if "start_elevation_m" in seg:  # ground elevation at each segment's ends (public DEM snapshot), joined on the KML objectid
        elev = seg[["objectid", "start_elevation_m", "end_elevation_m"]].astype({"objectid": str}).drop_duplicates("objectid")
        midpoints = midpoints.merge(elev, left_on="segment_id", right_on="objectid", how="left").drop(columns="objectid")
    return vertices, midpoints


def _crosswalk_note() -> str:
    cw = _public_data()["crosswalk"]
    if cw.empty:
        return ""
    return (f"Check: {int(cw['area_equals_zone'].sum())} of {len(cw)} depot centroids fall inside the GCC zone polygon with the same number as their CMWSSB area; "
            "the rest sit near zone edges.")


@st.cache_data(show_spinner=False)
def _public_data():
    """Checked-in public datasets (data/processed); no network access at runtime."""
    return {
        "official": pdp.load_cmwssb_observed(), "zones": pdp.load_gcc_zones(), "facilities": pdp.load_csv("facility_locations.csv"),
        "crosswalk": pdp.load_csv("depot_gcc_zone_crosswalk.csv"), "manifest": pdp.load_manifest(),
        "topology": json.loads((pdp.PROCESSED / "kml_topology_summary.json").read_text(encoding="utf-8")) if (pdp.PROCESSED / "kml_topology_summary.json").exists() else {},
    }


@st.cache_data(show_spinner=False)
def _load_ml_tables(stamp: float):
    """Saved ML evaluation tables; `stamp` (summary file mtime) invalidates the cache after retraining."""
    names = ["reservoir_30d_model_eval", "reservoir_30d_test_predictions", "ward_regression_eval", "ward_clustered_predictions",
             "chennai_15zone_gis_summary", "dataset1_file_manifest", "ward_cluster_profiles"]
    return {n: pd.read_csv(ML_RESULTS_DIR / f"{n}.csv") for n in names if (ML_RESULTS_DIR / f"{n}.csv").exists()}


@st.cache_resource(show_spinner=False, max_entries=24)
def _reservoir_figure(view: str, pick: str, today: str):
    """Reservoir charts depend only on the static tables, the reservoir picked and today's date."""
    fc_2026, comb_df, _, spot_df = _load_forecast_tables()
    if view == "timeline":
        return plot_reservoir_timeline(comb_df, pick, RESERVOIR_CAPACITY_MCFT, spot_df, pd.Timestamp(today), official=_public_data()["official"])
    return plot_reservoir_storage_3d(comb_df, fc_2026, "TOTAL (4 Reservoirs)" if pick == "TOTAL" else pick, RESERVOIR_CAPACITY_MCFT)


def _view_hint(kind: str = "3d") -> None:
    """One consistent control hint under every interactive chart."""
    text = {
        "3d": "🖱 Drag to rotate · scroll or pinch to zoom · right-drag to pan · double-click to reset · hover for exact values.",
        "map": "🖱 Opens on the city wards · Autoscale (toolbar) shows the full KML corridors · drag to zoom, double-click to return · hover a line or ward for details · box/lasso-select wards to list them.",
        "2d": "Hover for exact values · drag to zoom · double-click to reset.",
    }[kind]
    st.caption(text)


def _view_choice(label: str, options: list[str], key: str) -> str:
    """Segmented view switch: only the chosen chart is sent to the browser (fewer WebGL contexts, smaller payload)."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    return st.segmented_control(label, options, key=key, selection_mode="single", label_visibility="collapsed") or options[0]


def _binding_constraint_table(constraints: list[str]) -> pd.DataFrame:
    """Turn solver audit strings into readable resource, flow, and capacity rows."""
    def pretty_node(value: str) -> str:
        return value.replace("WS_", "").replace("Z_", "").replace("_", " ").title()

    rows = []
    for item in constraints:
        link = re.fullmatch(r"Link (\S+) \((.*?)\) at ([\d.]+)/([\d.]+) MLD", item)
        source = re.fullmatch(r"Source (\S+) exhausted \(([\d.]+)/([\d.]+) MLD\)", item)
        if link:
            start, end = link.group(2).split("->", maxsplit=1)
            resource = f"{link.group(1).replace('LNK_', '').replace('_', ' ').title()} · {pretty_node(start)} → {pretty_node(end)}"
            kind, used, capacity = "Pipeline", float(link.group(3)), float(link.group(4))
        elif source:
            resource = source.group(1).replace("WS_", "").replace("_", " ").title()
            kind, used, capacity = "Water source", float(source.group(2)), float(source.group(3))
        else:
            rows.append({"Type": "Constraint", "Resource": item, "Used (MLD)": "—", "Capacity (MLD)": "—", "Utilization": "—"})
            continue
        rows.append({"Type": kind, "Resource": resource, "Used (MLD)": used, "Capacity (MLD)": capacity, "Utilization": f"{100 * used / capacity:.1f}%" if capacity else "—"})
    return pd.DataFrame(rows, columns=["Type", "Resource", "Used (MLD)", "Capacity (MLD)", "Utilization"])


@st.cache_data(show_spinner=False)
def _load_supplied_zone_dataset():
    path = Path(__file__).resolve().parent / "data" / "hydraqdataset.csv"
    if not path.exists():
        return pd.DataFrame()
    zones = pd.read_csv(path, skiprows=22, nrows=15)
    zones.columns = [str(col).strip() for col in zones.columns]
    zones["Supply (MLD, derived)"] = pd.to_numeric(zones["Water supply capacity (litres/day)"], errors="coerce") / 1_000_000
    zones["Usage (MLD, derived)"] = pd.to_numeric(zones["Water usage or Domestic Water Consumption (litres/day)"], errors="coerce") / 1_000_000
    zones["Usage / supply (%)"] = 100 * zones["Usage (MLD, derived)"] / zones["Supply (MLD, derived)"].replace(0, np.nan)
    return zones


def _solve_uncached(
    scenario_id: str,
    scope: ScopeMode,
    lpcd: int,
    res_scale: float,
    desal_scale: float,
    dem_scale: float,
    ext_plan: bool,
    ttro_plan: bool,
    policy: str,
    hard_crit: bool,
    seed: int,
):
    started = time.perf_counter()
    b = _load_bundle()
    prob = build_hydraq_problem(
        bundle=b,
        scenario_id=scenario_id,
        scope=scope,
        residential_lpcd=lpcd,
        reservoir_scale=res_scale,
        desal_scale=desal_scale,
        demand_scale=dem_scale,
        planned_external_supply_enabled=ext_plan,
        planned_ttro_expansion_enabled=ttro_plan,
        fairness_policy=policy,
        seed=seed,
    )
    cp = solve_hydraq_cpsat(prob, enforce_hard_critical_floors=hard_crit)
    prop = solve_proportional_baseline(prob)
    pri = solve_priority_first_baseline(prob)
    _COMPUTE_METRICS["solve_calls"] += 1
    _COMPUTE_METRICS["solve_seconds"] += time.perf_counter() - started
    return prob, cp, prop, pri


_solve_cached = st.cache_data(show_spinner=False)(_solve_uncached)


@st.cache_resource(show_spinner=False, max_entries=128)
def _solved_figure(name: str, args: tuple, extra: tuple = ()):
    """Charts of a solved allocation depend only on the solver inputs, so each is built once per input set.
    Plotly figure construction dominated warm reruns (~0.1 s per chart); camera, hover and page switches now reuse it."""
    problem, cp, _, _ = _solve_cached(*args)
    if name == "sector":
        return plot_sector_allocation_bars(sector_breakdown_df(problem, cp))
    return {"network": plot_3d_network, "sankey": plot_flow_sankey, "matrix": plot_flow_matrix_3d}[name](problem, cp, *extra)


FLOW_TEMPLATE = Path(__file__).resolve().parent / "hydraq" / "assets" / "flow3d.html"
BASELINE_ARGS_TAIL = (100, 1.0, 1.0, 1.0, False, False, "fairness_aware", False, 42)


@st.cache_data(show_spinner=False, max_entries=64)
def _flow_animation_html(args: tuple) -> str:
    """Self-contained page for the client-side flow animation, built once per solver-input set.
    Playback runs in the browser; Python and CP-SAT are not called per frame."""
    problem, cp, _, _ = _solve_cached(*args)
    base_args = ("baseline_reported", args[1], *BASELINE_ARGS_TAIL)
    baseline = None if args == base_args else _solve_cached(*base_args)[1]
    data_dir = Path(__file__).resolve().parent / "data" / "hydraq"
    context = {"reservoirs": pd.read_csv(data_dir / "reservoirs.csv"), "treatment": pd.read_csv(data_dir / "treatment_facilities.csv")}
    scene = build_flow_scene(problem, cp, baseline_result=baseline if baseline is not None and baseline.is_feasible else None, context=context)
    payload = json.dumps(scene).replace("</", "<\\/")  # keep the JSON from closing the <script> tag
    return FLOW_TEMPLATE.read_text(encoding="utf-8").replace("/*__SCENE__*/null", payload)
_COMPUTE_METRICS = {"solve_calls": 0, "solve_seconds": 0.0}

SCOPE_LABELS = {"A": "Scope A · GCC city core", "B": "Scope B · metro + SIPCOT industry"}
POLICY_LABELS = {"fairness_aware": "Fairness-aware · balance residential zones", "efficiency_first": "Efficiency-first · no balancing stage"}
RESERVOIR_OPTIONS = {"TOTAL": "Four-lake total", "POONDI": "Poondi", "CHOLAVARAM": "Cholavaram", "REDHILLS": "Red Hills (Puzhal)", "CHEMBARAMBAKKAM": "Chembarambakkam"}
JAIN_PLAIN = "Equal-service index for residential zones: 1.00 means every zone receives the same share of its household demand; lower values mean some zones are served less than others."


def _scenario_args() -> tuple:
    """Every input that changes the solved allocation, read from session state in solver order."""
    ss = st.session_state
    return (
        ss["hq_scenario"], ss["hq_scope"], int(ss["hq_lpcd"]), float(ss["hq_res_scale"]), float(ss["hq_desal_scale"]),
        float(ss["hq_dem_scale"]), bool(ss["hq_ext_plan"]), bool(ss["hq_ttro_plan"]), ss["hq_policy"], bool(ss["hq_hard_crit"]), int(ss["hq_seed"]),
    )


def _is_unmodified_baseline() -> bool:
    return _scenario_args()[:9] == ("baseline_reported", "A", 100, 1.0, 1.0, 1.0, False, False, "fairness_aware")


def _operating_summary(fm, sec_df: pd.DataFrame) -> str:
    """Plain-language sentence built only from the solved allocation."""
    text = (
        f"{fm.total_available_supply_mld:,.0f} MLD of usable supply meets {fm.overall_satisfaction_pct:.1f}% of an estimated "
        f"{fm.total_demand_mld:,.0f} MLD demand. "
    )
    if fm.total_critical_shortage_mld < 0.05:
        text += "Every critical minimum (hospitals, essential services, household minimums and other sector floors) is covered. "
    else:
        text += f"{fm.total_critical_shortage_mld:,.1f} MLD of critical minimum need is not covered ({fm.critical_coverage_pct:.1f}% coverage). "
    if fm.total_shortage_mld < 0.05:
        return text + "There is no remaining shortage."
    worst = sec_df.sort_values("Shortage (MLD)", ascending=False).iloc[0]
    return text + f"The remaining {fm.total_shortage_mld:,.1f} MLD shortfall falls mostly on {worst['Sector'].lower()} ({worst['Shortage (MLD)']:,.1f} MLD)."

# ---------------- SCENARIO SIMULATION ----------------
SIM_SPEEDS = {"Slow · 2 s": 2.0, "Normal · 1 s": 1.0, "Fast · 0.5 s": 0.5}
SIM_RANGES = {"reservoir": (0.2, 1.5, (0.4, 1.0), 0.05), "desal": (0.0, 1.5, (0.0, 1.0), 0.1), "demand": (0.7, 1.5, (1.0, 1.3), 0.05)}
SIM_METRICS = [("supply_mld", "Usable supply (MLD)", "{:,.0f}", "normal"), ("delivered_mld", "Delivered (MLD)", "{:,.0f}", "normal"),
               ("shortage_mld", "Shortage (MLD)", "{:,.1f}", "inverse"), ("critical_coverage_pct", "Critical coverage (%)", "{:.1f}", "normal"),
               ("jain", "Residential fairness", "{:.2f}", "normal")]
TOUR = [
    ("Overview", "One solved day of Chennai supply against estimated demand, from reported data (Scope A, 100 LPCD). Every KPI is a CP-SAT solver output."),
    ("Water situation", "Reservoir storage is observed to 3 Dec 2020; later values are estimates and the 2026 line is a climatology outlook, not telemetry."),
    ("Scenario studio", "Press ‘Load drought sweep’: reservoir output falls from 1.00× to 0.40× of reported supply. Each frame is a real solve; press ▶ Play to step through them."),
    ("Spatial network", "Which feeders carry water, and how the solved zone service maps onto the real KML pipe network and ward positions."),
    ("Policy comparison", "Same supply, three rules. Compare hospitals, critical minimums and how evenly households are served."),
    ("Quantum lab", "A small reserve-dispatch QUBO solved by exact enumeration, CP-SAT and QAOA. QAOA runs on a CPU simulator, not quantum hardware."),
    ("Data & methods", "Sources, units, data status, equations and limitations behind every number in the demo."),
]


def _tour_go(delta: int) -> None:
    pages = [p for p, _ in TOUR]
    current = st.session_state["hq_nav"]
    index = pages.index(current) if current in pages else -1
    st.session_state["hq_nav"] = pages[max(0, min(len(pages) - 1, index + delta))]


def _load_drought_sweep() -> None:
    st.session_state.update({"hq_sim_driver": "reservoir", "hq_sim_range_reservoir": (0.4, 1.0), "hq_sim_steps": 7, "hq_sim_autorun": True})


def _sim_config() -> SimulationConfig:
    ss = st.session_state
    driver = ss["hq_sim_driver"]
    lo, hi = ss[f"hq_sim_range_{driver}"]
    start, end = (lo, hi) if driver == "demand" else (hi, lo)  # sweep towards stress
    return SimulationConfig(*_scenario_args(), driver=driver, start=start, end=end, steps=int(ss["hq_sim_steps"]))


def _run_sim(config: SimulationConfig) -> None:
    progress = st.progress(0.0, text="Solving frame 1…")
    label = DRIVERS[config.driver][0]

    def on_frame(done: int, total: int, snap: dict) -> None:
        progress.progress(done / total, text=f"Solved frame {done}/{total} · {label} {snap['driver_value']:.2f}× · solver status {snap['status']}")

    started = time.perf_counter()
    try:
        snaps = run_simulation(config, _solve_cached, on_frame)
    except Exception as exc:  # keep the previous run intact
        progress.empty()
        st.session_state["hq_sim_error"] = f"{type(exc).__name__}: {exc}"
        return
    progress.empty()
    st.session_state.update({
        "hq_sim_run": {"config": config_dict(config), "snapshots": snaps, "elapsed_s": time.perf_counter() - started, "created": time.strftime("%H:%M:%S")},
        "hq_sim_frame": 0, "hq_sim_playing": False, "hq_sim_error": None,
    })


def _sim_step(delta: int) -> None:
    run = st.session_state.get("hq_sim_run")
    if run:
        st.session_state["hq_sim_playing"] = False
        st.session_state["hq_sim_frame"] = max(0, min(len(run["snapshots"]) - 1, st.session_state.get("hq_sim_frame", 0) + delta))


def _sim_player_body() -> None:
    ss = st.session_state
    run = ss.get("hq_sim_run")
    if not run:
        return
    snaps, cfg = run["snapshots"], run["config"]
    n, label = len(snaps), DRIVERS[cfg["driver"]][0]
    if ss.get("hq_sim_frame") not in range(n):
        ss["hq_sim_frame"] = 0
    if ss.get("hq_sim_playing"):
        if time.monotonic() - ss.get("hq_sim_last_tick", 0.0) >= 0.9 * SIM_SPEEDS[ss["hq_sim_speed"]] and ss["hq_sim_frame"] < n - 1:
            ss["hq_sim_frame"] += 1
            ss["hq_sim_last_tick"] = time.monotonic()
        if ss["hq_sim_frame"] >= n - 1:
            ss["hq_sim_playing"] = False
            st.rerun()  # full rerun switches back to the non-polling player

    b1, b2, b3, b4, b5 = st.columns([0.8, 0.8, 1.1, 0.8, 1.9], vertical_alignment="center")
    b1.button("Reset", key="sim_reset", icon=":material/first_page:", width="stretch", on_click=_sim_step, args=(-n,), help="Back to the first frame")
    b2.button("Back", key="sim_back", icon=":material/chevron_left:", width="stretch", on_click=_sim_step, args=(-1,), disabled=ss["hq_sim_frame"] == 0)
    if ss.get("hq_sim_playing"):
        if b3.button("Pause", key="sim_pause", icon=":material/pause:", width="stretch", type="primary"):
            ss["hq_sim_playing"] = False
            st.rerun()
    elif b3.button("Play", key="sim_play", icon=":material/play_arrow:", width="stretch", type="primary"):
        if ss["hq_sim_frame"] >= n - 1:
            ss["hq_sim_frame"] = 0
        ss["hq_sim_playing"], ss["hq_sim_last_tick"] = True, time.monotonic()
        st.rerun()
    b4.button("Step", key="sim_fwd", icon=":material/chevron_right:", width="stretch", on_click=_sim_step, args=(1,), disabled=ss["hq_sim_frame"] >= n - 1)
    with b5:
        st.segmented_control("Speed", list(SIM_SPEEDS), key="hq_sim_speed", label_visibility="collapsed")
    st.select_slider("Timeline · solved frames", options=list(range(n)), key="hq_sim_frame",
                     format_func=lambda i: f"{i + 1}/{n} · {snaps[i]['driver_value']:.2f}×", on_change=lambda: ss.update(hq_sim_playing=False))

    snap = snaps[ss["hq_sim_frame"]]
    ref_name = ss.get("hq_sim_ref") or "First frame"
    ref = snaps[0] if ref_name == "First frame" else ss.get("hq_sim_baseline_snap", snaps[0])
    st.markdown(
        f'<span class="hq-badge hq-badge-estimated">SCENARIO SIMULATION</span> <span class="hq-badge hq-badge-optimal">SOLVER OUTPUT</span> '
        f"&nbsp;Frame <b>{snap['frame'] + 1}/{n}</b> · {label} <b>{snap['driver_value']:.2f}×</b> reported · CP-SAT status <b>{snap['status']}</b>",
        unsafe_allow_html=True,
    )
    if not snap["feasible"]:
        st.error(f"No feasible allocation at this frame (status {snap['status']}). {snap.get('error') or 'Untick ‘Require every critical minimum’ to see the smallest possible shortage.'}", icon=":material/error:")
        return
    cols = st.columns(len(SIM_METRICS))
    for col, (key, name, fmt, colour) in zip(cols, SIM_METRICS):
        delta = snap[key] - ref[key] if ref.get("feasible") else None
        col.metric(name, fmt.format(snap[key]), None if delta is None or abs(delta) < 0.005 else f"{delta:+,.2f}", delta_color=colour, help=JAIN_PLAIN if key == "jain" else None)
    st.caption(f"Deltas compare with the {ref_name.lower()}" + (f" ({label} {ref['driver_value']:.2f}×)." if ref_name == "First frame" else " (reported supply, this scope, 100 LPCD)."))

    left, right = st.columns([1.15, 1.0], gap="medium")
    with left:
        # Cached: the same deterministic solve that produced this frame.
        st.plotly_chart(_solved_figure("network", snap["args"]), width="stretch", key="sim_network", alt="3D network for the current simulation frame")
        _view_hint("3d")
    with right:
        compare = None
        saved = ss.get("hq_sim_saved", {})
        pick = ss.get("hq_sim_compare")
        if pick and pick in saved:
            compare = pd.DataFrame(saved[pick])
        st.plotly_chart(plot_trajectory(trajectory_frame(snaps), snap["frame"], label, compare, pick or "Saved run"), width="stretch", config={"displayModeBar": False}, key="sim_traj")
        prob_f = _solve_cached(*snap["args"])[0]
        link_names = {l.link_id: f"{node_label(l.from_node)} → {node_label(l.to_node)}" for l in prob_f.active_links()}
        changes = diff_snapshots(ref, snap, labels=node_label, link_labels=link_names)
        st.markdown(f"**What changed vs {ref_name.lower()}**")
        if changes.empty:
            st.caption("No source, feeder, zone or sector changed by 0.05 or more.")
        else:
            st.dataframe(changes.head(8), width="stretch", hide_index=True, height=250)


_sim_player = st.fragment(_sim_player_body)
_sim_player_live = st.fragment(run_every=0.5)(_sim_player_body)


def _init_state() -> None:
    defaults = {
        "hq_nav": "Overview",
        "hq_scope": "A",
        "hq_scenario": "baseline_reported",
        "hq_lpcd": 100,
        "hq_res_scale": 1.0,
        "hq_desal_scale": 1.0,
        "hq_dem_scale": 1.0,
        "hq_ext_plan": False,
        "hq_ttro_plan": False,
        "hq_policy": "fairness_aware",
        "hq_hard_crit": False,
        "hq_seed": 42,
        "hq_q_reps": 2,
        "hq_q_shots": 512,
        "hq_q_budget": 25,
        "hq_expert_mode": False,
        "hq_network_link": "None",
        "hq_res_pick": "TOTAL",
        "maxcut_shots": 512,
        "maxcut_rounds": 12,
        "maxcut_seed": 17,
        "hq_sim_driver": "reservoir",
        "hq_sim_range_reservoir": (0.4, 1.0),
        "hq_sim_range_desal": (0.0, 1.0),
        "hq_sim_range_demand": (1.0, 1.3),
        "hq_sim_steps": 7,
        "hq_sim_speed": "Normal · 1 s",
        "hq_sim_ref": "First frame",
        "hq_tour": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
        # Re-assigning keeps widget values when their page is not rendered; Streamlit
        # otherwise drops the state of widgets that are absent from a run.
        st.session_state[k] = st.session_state[k]


def _reset_scenario_state() -> None:
    st.session_state["hq_scope"] = "A"
    st.session_state["hq_scenario"] = "baseline_reported"
    st.session_state["hq_lpcd"] = 100
    st.session_state["hq_res_scale"] = 1.0
    st.session_state["hq_desal_scale"] = 1.0
    st.session_state["hq_dem_scale"] = 1.0
    st.session_state["hq_ext_plan"] = False
    st.session_state["hq_ttro_plan"] = False
    st.session_state["hq_policy"] = "fairness_aware"
    st.session_state["hq_hard_crit"] = False


def _maxcut_graph_figure(bit_index: int):
    bits = [(bit_index >> i) & 1 for i in range(len(MAXCUT_NODES))]
    fig = go.Figure()
    for a, b in MAXCUT_EDGES:
        xa, ya, za = MAXCUT_NODES[a]
        xb, yb, zb = MAXCUT_NODES[b]
        cut = bits[a] != bits[b]
        fig.add_trace(go.Scatter3d(
            x=[xa, xb], y=[ya, yb], z=[za, zb], mode="lines",
            line={"color": COLORS["highlight"] if cut else "#C9D4DF", "width": 7 if cut else 3},
            hoverinfo="skip", showlegend=False,
        ))
    fig.add_trace(go.Scatter3d(
        x=MAXCUT_NODES[:, 0], y=MAXCUT_NODES[:, 1], z=MAXCUT_NODES[:, 2],
        mode="markers+text", text=[f"v{i}" for i in range(len(bits))], textposition="top center",
        marker={"size": 12, "color": [COLORS["deep"] if bit == 0 else COLORS["accent"] for bit in bits], "symbol": ["circle" if bit == 0 else "diamond" for bit in bits], "line": {"color": "white", "width": 2}},
        customdata=[[f"Partition {'A (●)' if bit == 0 else 'B (◆)'}"] for bit in bits], hovertemplate="%{text} · %{customdata[0]}<extra></extra>",
        showlegend=False,
    ))
    style_figure(fig, height=390)
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 8, "b": 0}, uirevision="maxcut",
        scene={"xaxis": {"visible": False}, "yaxis": {"visible": False}, "zaxis": {"visible": False}, "aspectmode": "data", "camera": {"eye": {"x": 1.55, "y": 1.55, "z": 1.15}}},
    )
    return fig


@st.cache_resource(show_spinner=False)
def _benchmark_executor():
    """One persistent worker process (Qiskit stays imported between runs) plus a manager for progress/cancel."""
    context = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(max_workers=1, mp_context=context), context.Manager()


def _benchmark_signature(qubo, reps: int, shots: int, seed: int) -> str:
    """Identify one benchmark configuration: the exact QUBO plus QAOA depth, shots and seed."""
    digest = hashlib.sha1(np.ascontiguousarray(qubo.q_matrix).tobytes())
    digest.update(repr((qubo.var_names, round(qubo.offset, 9), reps, shots, seed)).encode())
    return digest.hexdigest()


def _collect_benchmark_result() -> bool:
    """Move a finished background benchmark into session state. Returns True when it finished."""
    future = st.session_state.get("hq_benchmark_future")
    if future is None or not future.done():
        return False
    try:
        st.session_state["hq_quantum_cmp"] = future.result()
        st.session_state["hq_quantum_cmp_sig"] = st.session_state.get("hq_benchmark_pending_sig")
        st.session_state["hq_benchmark_error"] = None
    except BenchmarkCancelled:
        st.session_state["hq_benchmark_error"] = "Cancelled by user. Earlier results (if any) are unchanged."
    except BrokenProcessPool:
        _benchmark_executor.clear()  # the worker died (e.g. a native fault); start a fresh one next time
        st.session_state["hq_benchmark_error"] = "The solver worker process stopped unexpectedly. The app is unaffected; run the benchmark again."
    except Exception as exc:  # surface solver failures instead of leaving a frozen progress bar
        st.session_state["hq_benchmark_error"] = f"{type(exc).__name__}: {exc}"
    st.session_state.pop("hq_benchmark_future", None)
    return True


@st.fragment(run_every="1s")
def _render_dispatch_benchmark_progress():
    events = st.session_state.get("hq_benchmark_events")
    while events is not None:
        try:
            label, value = events.get_nowait()
            st.session_state["hq_benchmark_label"] = label
            st.session_state["hq_benchmark_progress"] = value
        except Empty:
            break
    if _collect_benchmark_result():
        st.rerun()  # full-app rerun so the results table renders without another click
    cancel = st.session_state.get("hq_benchmark_cancel")
    p_col, c_col = st.columns([0.82, 0.18], vertical_alignment="center")
    p_col.progress(st.session_state.get("hq_benchmark_progress", 0.0), text=st.session_state.get("hq_benchmark_label", "Starting benchmark…"))
    if cancel is not None and cancel.is_set():
        c_col.caption("Stopping after the current step…")
    elif c_col.button("Cancel", key="bench_cancel", icon=":material/stop:", width="stretch") and cancel is not None:
        cancel.set()


def main() -> None:
    _init_state()
    inject_studio_css()
    bundle = _load_bundle()

    # ---------------- DEEP-NAVY SIDEBAR (BUTTON NAV) ----------------
    with st.sidebar:
        render_sidebar_brand()
        current_page = st.session_state["hq_nav"]
        for nav_item in NAV_PAGES:
            is_active = nav_item == current_page
            if st.button(
                nav_item,
                key=f"nav_btn_{nav_item}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["hq_nav"] = nav_item
                st.rerun()

        st.toggle("Technical detail", key="hq_expert_mode", help="Show solver terminology and model diagnostics.")
        st.toggle("Presentation tour", key="hq_tour", help="A guided seven-step walkthrough for demos, using the real data and solver.")
        scope_val: ScopeMode = st.session_state["hq_scope"]
        render_sidebar_footer(
            f"Chennai · Scope {scope_val}",
            ("GCC / CMWSSB-oriented city demo" if scope_val == "A" else "Wider metro + SIPCOT industrial belt")
            + ("" if _is_unmodified_baseline() else " · scenario active"),
        )

    page = st.session_state["hq_nav"]
    problem, cp_res, prop_res, pri_res = _solve_cached(*_scenario_args())
    render_topbar(page)
    if st.session_state["hq_tour"]:
        tour_pages = [p for p, _ in TOUR]
        step = tour_pages.index(page) if page in tour_pages else None
        t1, t2, t3 = st.columns([6, 1, 1], vertical_alignment="center")
        with t1:
            if step is None:
                render_notice_strip("Presentation tour:", "This page is not part of the tour. Press Next to continue from the start.")
            else:
                render_notice_strip(f"Tour {step + 1}/{len(TOUR)} · {page}:", TOUR[step][1])
        t2.button("Back", key="tour_back", on_click=_tour_go, args=(-1,), width="stretch", disabled=step in (None, 0), icon=":material/arrow_back:")
        t3.button("Next", key="tour_next", on_click=_tour_go, args=(1,), width="stretch", type="primary", disabled=step == len(TOUR) - 1, icon=":material/arrow_forward:")
    expert = bool(st.session_state["hq_expert_mode"])

    # ================================================================
    # OVERVIEW
    # ================================================================
    if page == "Overview":
        render_page_header(
            "DECISION-SUPPORT SUMMARY",
            "Chennai water allocation · operating picture",
            f"{problem.scenario_name} · {SCOPE_LABELS[problem.scope]} · residential norm {problem.residential_lpcd} litres per person per day. One-day planning horizon; figures in MLD (million litres per day).",
        )
        fm = cp_res.fairness
        if cp_res.is_feasible and fm is not None:
            sec_df = sector_breakdown_df(problem, cp_res)
            render_notice_strip("In short:", _operating_summary(fm, sec_df))
            render_kpi_cards(
                [
                    {"label": "USABLE SUPPLY", "value": f"{fm.total_available_supply_mld:,.0f}", "unit": "MLD",
                     "sub": "Sources compatible with this scope", "dot_color": COLORS["potable"],
                     "badge": "REPORTED" if _is_unmodified_baseline() else "SCENARIO"},
                    {"label": "ESTIMATED DEMAND", "value": f"{fm.total_demand_mld:,.0f}", "unit": "MLD",
                     "sub": f"6 sectors · {problem.residential_lpcd} LPCD household norm", "dot_color": COLORS["deep"], "badge": "ESTIMATED"},
                    {"label": "SHORTAGE", "value": f"{fm.total_shortage_mld:,.1f}", "unit": "MLD",
                     "sub": f"{100 - fm.overall_satisfaction_pct:.1f}% of demand unmet", "dot_color": COLORS["shortage"] if fm.total_shortage_mld >= 0.05 else COLORS["reuse"],
                     "badge": "MODELLED"},
                    {"label": "CRITICAL COVERAGE", "value": f"{fm.critical_coverage_pct:.1f}", "unit": "%",
                     "sub": "Minimum needs met (hospitals first)", "dot_color": COLORS["reuse"] if fm.critical_coverage_pct >= 99.95 else COLORS["highlight"],
                     "badge": "OPTIMAL" if cp_res.is_optimal else "FEASIBLE"},
                    {"label": "RESIDENTIAL FAIRNESS", "value": f"{fm.residential_jains_index:.2f}", "unit": "of 1.00",
                     "sub": f"1.00 = equal service · lowest zone {fm.residential_zone_min_ratio * 100:.1f}% served", "dot_color": COLORS["deep"], "badge": "VERIFIED"},
                ]
            )
            st.caption(f"Residential fairness — {JAIN_PLAIN}")

            col_l, col_r = st.columns([1.35, 1.0], gap="medium")
            with col_l:
                view = _view_choice("Overview chart", ["Sector mix · 2D", "City network · 3D"], "hq_view_overview")
                if view.startswith("Sector"):
                    st.plotly_chart(_solved_figure("sector", _scenario_args()), width="stretch", config={"displayModeBar": False}, key="overview_sector",
                                    alt="Stacked bars of potable supply, reused water and unmet demand for each sector, in MLD")
                    _view_hint("2d")
                else:
                    st.plotly_chart(_solved_figure("network", _scenario_args()), width="stretch", key="overview_network",
                                    alt="3D schematic of sources, feeders and demand zones with solved flows")
                    _view_hint("3d")
            with col_r:
                rows = []
                for lbl, r_obj in [("Proportional split", prop_res), ("Priority-first rule", pri_res), ("HydraQ optimiser", cp_res)]:
                    rf = r_obj.fairness
                    if rf is None:
                        continue
                    rows.append([
                        {"type": "strong", "value": lbl},
                        {"type": "num", "value": f"{rf.total_delivered_mld:,.1f}"},
                        {"type": "num", "value": f"{(rf.sector_service_ratios['hospitals'] or 0.0) * 100:.1f}%"},
                        {"type": "num", "value": f"{rf.critical_coverage_pct:.1f}%"},
                    ])
                render_register_card(
                    "POLICY BENCHMARK · SAME SUPPLY",
                    "How the optimiser compares with simple rules",
                    ["Approach", "Delivered MLD", "Hospitals", "Critical cover"],
                    rows,
                )
                st.caption("All three approaches share the same sources, links and demand. See Policy comparison for every sector.")
        else:
            st.error(
                f"The optimiser returned `{cp_res.status}`. {cp_res.error_message} "
                "Turn off ‘Require every critical minimum’ on the Allocation model page to see the smallest possible shortage instead.",
                icon=":material/error:",
            )

    # ================================================================
    # WATER SITUATION
    # ================================================================
    elif page == "Water situation":
        render_page_header(
            "OBSERVATIONS & CONTEXT",
            "Chennai water situation",
            "Dated public reports and the reservoir record, kept separate from model estimates. Nothing here is live telemetry.",
        )
        render_kpi_cards(
            [
                {"label": "COMBINED STORAGE", "value": "4,829", "unit": "MCFT", "sub": "Reported 5 Dec 2026", "dot_color": COLORS["potable"], "badge": "REPORTED"},
                {"label": "CAPACITY BASIS", "value": "13,222", "unit": "MCFT", "sub": "Denominator used in that report", "dot_color": COLORS["muted"], "badge": "REPORTED"},
                {"label": "CITY SUPPLY REPORT", "value": "1,020", "unit": "MLD", "sub": "Reported 5 Dec 2026", "dot_color": COLORS["reuse"], "badge": "REPORTED"},
            ]
        )

        fc_2026, comb_df, eval_df, spot_df = _load_forecast_tables()
        st.markdown("### Reservoir storage, 2004 – 2026")
        pick = st.segmented_control(
            "Reservoir", list(RESERVOIR_OPTIONS), key="hq_res_pick", format_func=RESERVOIR_OPTIONS.get,
            selection_mode="single", label_visibility="collapsed",
        ) or "TOTAL"
        water_view = _view_choice("Reservoir view", ["Timeline · exact daily values", "All reservoirs · 3D"], "hq_view_water")
        if water_view.startswith("Timeline"):
            st.plotly_chart(
                _reservoir_figure("timeline", pick, f"{pd.Timestamp.today():%Y-%m-%d}"),
                width="stretch", key="reservoir_timeline",
                alt=f"Storage timeline for {RESERVOIR_OPTIONS[pick]}: observed to Dec 2020, estimated gap to 2025, 2026 outlook with uncertainty band, capacity line and reported spot checks",
            )
            value_col = "Total_MCFT" if pick == "TOTAL" else pick
            capacity = sum(RESERVOIR_CAPACITY_MCFT.values()) if pick == "TOTAL" else RESERVOIR_CAPACITY_MCFT[pick]
            observed = comb_df[comb_df["Data_Status"] == "OBSERVED"].iloc[-1]
            year_end = comb_df.iloc[-1]
            m1, m2, m3 = st.columns(3)
            m1.metric(f"Last observed · {pd.Timestamp(observed['Date']):%d %b %Y}", f"{observed[value_col]:,.0f} MCFT", help="Final day of the supplied daily reservoir record.")
            m2.metric("Capacity", f"{capacity:,.0f} MCFT", help="Full reservoir level used by the forecasting pipeline.")
            m3.metric(f"2026 outlook · {pd.Timestamp(year_end['Date']):%d %b %Y}", f"{year_end[value_col]:,.0f} MCFT", help="Model estimate, not a measurement.")
            st.caption(
                "MCFT = million cubic feet (1 MCFT ≈ 28.3 million litres). Solid line: observed daily levels. Dashed: estimated, because the supplied record ends on "
                "3 Dec 2020. Dotted: 2026 outlook from a climatological baseline (seasonal average across training years) — an estimate, not a measurement. "
                "Diamonds are dated levels from bulletins or news, kept for cross-checking. Small dark squares are official CMWSSB lake-table readings "
                "(weekly to mid-2022, then every 28 days; fetched into data/processed; observed, not live)."
            )
            official = _public_data()["official"]
            if not official.empty:
                with st.expander("Check the estimates against official CMWSSB readings"):
                    cmp_df = pdp.compare_with_series(comb_df, official, list(RESERVOIR_CAPACITY_MCFT))
                    st.dataframe(cmp_df, width="stretch", hide_index=True)
                    st.caption(
                        f"{official['date'].nunique()} official dates, {official['date'].min():%d %b %Y} to {official['date'].max():%d %b %Y}. "
                        "OBSERVED rows test that the supplied history is the same series (difference should be ~0). Other rows show how far the project's "
                        "estimates and outlook are from what CMWSSB later published. The forecast model and its outputs are unchanged; this is a report, not a correction."
                    )
        else:
            st.plotly_chart(
                _reservoir_figure("3d", pick, f"{pd.Timestamp.today():%Y-%m-%d}"),
                width="stretch", key="reservoir_3d",
                alt="Interactive 3D history and 2026 outlook for Chennai's four reservoirs and their total; shaded bands show forecast uncertainty",
            )
            _view_hint("3d")
            st.caption("X = date, each lane = one reservoir, height = storage in MCFT. History is drawn at weekly samples (exact values on those dates); the timeline view has every day. Shaded ribbons are the estimate band; dotted lines mark capacity.")

        with st.expander("How reliable is the 2026 outlook? · backtest results"):
            selected = eval_df[eval_df["Selected"] == True] if "Selected" in eval_df.columns else eval_df.head(0)  # noqa: E712
            if selected.empty:
                st.info("No selected model is recorded in the forecast evaluation file.")
            else:
                table = selected[["Reservoir", "Model_Name", "Backtest_Period", "MAE", "Seasonal_Naive_MAE", "PI_Nominal", "PI_Coverage"]].rename(columns={
                    "Model_Name": "Model", "Backtest_Period": "Backtest period", "MAE": "Mean abs. error (MCFT)",
                    "Seasonal_Naive_MAE": "Seasonal-naive error (MCFT)", "PI_Nominal": "Band target", "PI_Coverage": "Band coverage achieved",
                })
                st.dataframe(table, width="stretch", hide_index=True, column_config={
                    "Mean abs. error (MCFT)": st.column_config.NumberColumn(format="%.0f"),
                    "Seasonal-naive error (MCFT)": st.column_config.NumberColumn(format="%.0f"),
                    "Band target": st.column_config.NumberColumn(format="percent"),
                    "Band coverage achieved": st.column_config.NumberColumn(format="percent"),
                })
                st.caption("Errors come from multi-year backtests on the observed record. Lower than the seasonal-naive error means the outlook beats ‘same as last year’.")

        obs_rows = [
            [{"type": "strong", "value": "Combined reservoir storage"}, {"type": "num", "value": "4,829.48 MCFT"}, {"type": "text", "value": "5 Dec 2026"}, {"type": "badge", "value": "REPORTED"},
             {"type": "link", "value": "DT Next", "url": "https://www.dtnext.in/news/tamilnadu/current-storage-sufficient-for-city-only-until-march-cmwssb"}],
            [{"type": "strong", "value": "Reported citywide supply"}, {"type": "num", "value": "1,020 MLD"}, {"type": "text", "value": "5 Dec 2026"}, {"type": "badge", "value": "REPORTED"},
             {"type": "link", "value": "DT Next", "url": "https://www.dtnext.in/news/tamilnadu/current-storage-sufficient-for-city-only-until-march-cmwssb"}],
            [{"type": "strong", "value": "City supply (separate report)"}, {"type": "num", "value": "~1,200 MLD"}, {"type": "text", "value": "30 Nov 2026"}, {"type": "badge", "value": "REPORTED"},
             {"type": "link", "value": "The New Indian Express", "url": "https://www.newindianexpress.com/cities/chennai/2026/Nov/30/chennai-metro-water-preps-backup-sources-to-add-65-mld-as-veeranam-levels-dip"}],
            [{"type": "strong", "value": "Alternate-day supply schedule"}, {"type": "num", "value": "15 zones · reported schedule"}, {"type": "text", "value": "10 Dec 2026"}, {"type": "badge", "value": "REPORTED"},
             {"type": "link", "value": "DT Next", "url": "https://www.dtnext.in/news/chennai/chennai-metro-water-shifts-to-alternate-day-drinking-water-supply-across-15-zones-from-today"}],
            [{"type": "strong", "value": "External source mobilization"}, {"type": "num", "value": "+215 MLD planned"}, {"type": "text", "value": "11 Dec 2026"}, {"type": "badge", "value": "PLANNED"},
             {"type": "link", "value": "Deccan Chronicle", "url": "https://www.deccanchronicle.com/southern-states/tamil-nadu/cmwssb-to-ramp-up-water-supply-by-215-mld-from-external-sources-2012780"}],
            [{"type": "strong", "value": "CMWSSB portal 6-lake snapshot"}, {"type": "num", "value": "11,062.20 MCFT (83.67%)"}, {"type": "text", "value": "18 Feb 2025"}, {"type": "badge", "value": "HISTORICAL"},
             {"type": "link", "value": "CMWSSB Portal", "url": "https://cmwssb-dev.interlaceindia.com/cmwssb_cms_gigw/lake-level"}],
            [{"type": "strong", "value": "TNIDB baseline source breakdown"}, {"type": "num", "value": "1,015 MLD (1,494 MLD WTP cap)"}, {"type": "text", "value": "1 Dec 2024"}, {"type": "badge", "value": "REPORTED"},
             {"type": "link", "value": "TNIDB Corrigendum", "url": "https://tnidb.tn.gov.in/media/tender_documents/cntwssncbamrutgotn400mldcp40122024-25-Corrigendum_I_012.pdf"}],
        ]
        render_register_card("OBSERVATION REGISTER", "Keep the reporting context attached", ["Observation", "Value", "Observation date", "Status", "Source"], obs_rows)

        supplied_zones = _load_supplied_zone_dataset()
        if not supplied_zones.empty:
            with st.expander("Supplied dataset · 15 Chennai zone water records"):
                st.caption("User-provided CSV. Litres/day are converted to MLD (÷ 1,000,000). The file section does not establish a measurement date or full methodology; these figures are contextual and are not used as current optimizer inputs.")
                st.dataframe(supplied_zones[["Zone Name", "Ward No.", "Supply (MLD, derived)", "Usage (MLD, derived)", "Usage / supply (%)", "%age of Area with water supply network"]], width="stretch", hide_index=True,
                             column_config={"Supply (MLD, derived)": st.column_config.NumberColumn(format="%.1f"), "Usage (MLD, derived)": st.column_config.NumberColumn(format="%.1f"), "Usage / supply (%)": st.column_config.NumberColumn(format="%.1f")})

        with st.expander("Installed treatment capacity (1,494 MLD), open data discrepancies and spot checks"):
            st.markdown("**Treatment facilities**")
            st.dataframe(bundle.treatment_facilities, width="stretch", hide_index=True)
            st.markdown("**Unresolved discrepancies between sources**")
            st.dataframe(bundle.discrepancies, width="stretch", hide_index=True)
            st.markdown("**Reported reservoir spot checks**")
            st.dataframe(spot_df, width="stretch", hide_index=True)

    # ================================================================
    # ALLOCATION MODEL
    # ================================================================
    elif page == "Allocation model":
        render_page_header(
            "OPTIMISATION ENGINE",
            "How the water is allocated",
            "OR-Tools CP-SAT solves five priorities in order: each stage locks in its best result before the next one runs. Sources, pipelines and water quality (potable vs reused TTRO) are hard limits.",
        )
        ctl1, ctl2, ctl3, ctl4 = st.columns([1, 1, 1.25, 1.1])
        with ctl1:
            st.selectbox("Geographic scope", ["A", "B"], key="hq_scope", format_func=SCOPE_LABELS.get)
        with ctl2:
            st.selectbox("Household demand norm", [75, 100, 125], key="hq_lpcd", format_func=lambda v: f"{v} litres / person / day",
                         help="LPCD planning norm used to estimate residential demand.")
        with ctl3:
            st.selectbox("Equity policy", ["fairness_aware", "efficiency_first"], key="hq_policy", format_func=POLICY_LABELS.get)
        with ctl4:
            st.write("")
            st.checkbox("Require every critical minimum", key="hq_hard_crit",
                        help="Hard floor: if supply cannot cover every critical minimum, the solver reports ‘infeasible’ instead of the smallest possible critical shortage.")

        if cp_res.is_feasible and cp_res.fairness is not None:
            fm = cp_res.fairness
            render_kpi_cards(
                [
                    {"label": "POTABLE DELIVERED", "value": f"{fm.potable_used_mld:,.1f}", "unit": "MLD", "sub": f"Solved in {cp_res.runtime_sec:.2f} s", "dot_color": COLORS["potable"], "badge": "OPTIMAL" if cp_res.is_optimal else "FEASIBLE"},
                    {"label": "REUSED WATER (TTRO)", "value": f"{fm.nonpotable_ttro_used_mld:,.1f}", "unit": "MLD", "sub": "Treated wastewater for industry/cooling", "dot_color": COLORS["reuse"], "badge": "ESTIMATED"},
                    {"label": "CRITICAL SHORTAGE", "value": f"{fm.total_critical_shortage_mld:,.1f}", "unit": "MLD", "sub": f"Critical coverage {fm.critical_coverage_pct:.1f}%", "dot_color": COLORS["reuse"] if fm.total_critical_shortage_mld < 0.05 else COLORS["shortage"], "badge": "VERIFIED"},
                    {"label": "SUPPLY USED", "value": f"{fm.source_utilization_pct:.1f}", "unit": "%", "sub": f"{fm.total_delivered_mld:,.1f} of {fm.total_available_supply_mld:,.1f} MLD", "dot_color": COLORS["deep"], "badge": "VERIFIED"},
                ]
            )
            alloc_view = _view_choice("Allocation view", ["Flow diagram · 2D", "Source × zone × flow · 3D", "Network · 3D"], "hq_view_alloc")
            if alloc_view.startswith("Flow"):
                st.plotly_chart(_solved_figure("sankey", _scenario_args()), width="stretch", key="alloc_sankey",
                                alt="Sankey diagram of solved flows from each water source to each demand zone in MLD")
                st.caption("Band width is solved flow in MLD. Blue = potable, green = reused TTRO water. Hover a band or node for exact flow, capacity and data basis. Sources with no flow are omitted.")
            elif alloc_view.startswith("Source"):
                st.plotly_chart(_solved_figure("matrix", _scenario_args()), width="stretch", key="alloc_matrix",
                                alt="3D stems of solved flow for every source and demand-zone pair")
                _view_hint("3d")
                st.caption("Each stem is one feeder link; its height is the solved flow (MLD). Grey dots at zero are links that carry no water in this solution; ◆ = reused TTRO water.")
            else:
                st.plotly_chart(_solved_figure("network", _scenario_args()), width="stretch", key="alloc_3d",
                                alt="Interactive 3D allocation network showing active source flows and zone service")
                _view_hint("3d")

            st.markdown("### What the solver prioritised")
            objective_labels = {
                "stage1_tier1_critical_weighted": ("1", "Critical minimums: hospitals, essential public services, household floor", "Weighted critical shortage (0 = all met)"),
                "stage2_tier2_critical_weighted": ("2", "Critical minimums: schools, commercial, industrial", "Weighted critical shortage (0 = all met)"),
                "stage3_normal_shortage_weighted": ("3", "Reduce remaining shortages, most essential sectors first", "Weighted shortage score"),
                "stage4_residential_equity_gap_pct": ("4", "Equalise household service across residential zones", "Gap between best- and worst-served zone (pct points)"),
                "stage5_delivery_cost_scaled": ("5", "Lowest delivery cost; prefer reused water where quality allows", "Relative cost score"),
            }
            objective_rows = [
                {"Stage": stage, "Priority": label, "Result": f"{cp_res.stage_objectives[key]:,.0f}", "Measured as": measure}
                for key, (stage, label, measure) in objective_labels.items() if key in cp_res.stage_objectives
            ]
            if "stage4_residential_equity_gap_pct" not in cp_res.stage_objectives:
                objective_rows.insert(3, {"Stage": "4", "Priority": "Equalise household service across residential zones", "Result": "Skipped", "Measured as": "Efficiency-first policy"})
            st.dataframe(pd.DataFrame(objective_rows), width="stretch", hide_index=True,
                         column_config={"Stage": st.column_config.TextColumn(width="small"), "Priority": st.column_config.TextColumn(width="large")})
            st.caption("Each stage can only improve its own goal without making an earlier stage worse. " + (cp_res.explanation if expert else ""))

            c1, c2 = st.columns(2, gap="medium")
            pct = st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)
            with c1:
                st.markdown("**By sector**")
                st.dataframe(sector_breakdown_df(problem, cp_res)[["Sector", "Normal Demand (MLD)", "Critical Min (MLD)", "Total Served (MLD)", "Shortage (MLD)", "Service (%)", "Critical Coverage (%)"]],
                             width="stretch", hide_index=True, column_config={"Service (%)": pct, "Critical Coverage (%)": pct})
            with c2:
                st.markdown("**By zone**")
                st.dataframe(zone_breakdown_df(problem, cp_res)[["Zone Name", "Normal Demand (MLD)", "Delivered (MLD)", "Shortage (MLD)", "Overall Service (%)", "Residential Service (%)"]],
                             width="stretch", hide_index=True, column_config={"Overall Service (%)": pct, "Residential Service (%)": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100, help="Blank for industrial zones (no households).")})

            with st.expander(f"Pipelines and sources at capacity ({len(cp_res.binding_constraints)})"):
                binding_df = _binding_constraint_table(cp_res.binding_constraints)
                if binding_df.empty:
                    st.success("No pipeline or source reached the 98% utilisation threshold.")
                else:
                    st.dataframe(binding_df, width="stretch", hide_index=True)
                    st.caption("These limits are what stop the solver from delivering more. Relaxing one (more supply or pipe capacity) is where extra water would help most.")
        else:
            st.error(
                f"No allocation satisfies every hard rule (`{cp_res.status}`). {cp_res.error_message} "
                "Untick ‘Require every critical minimum’ to see the smallest possible critical shortage.",
                icon=":material/error:",
            )

    # ================================================================
    # SPATIAL NETWORK
    # ================================================================
    elif page == "Spatial network":
        render_page_header(
            "MODEL-LINKED NETWORK",
            "Trace water through the system",
            "Sources, feeder corridors and demand zones of the active scope with this scenario's solved flows. Positions are schematic, not surveyed geography; most feeder capacities are synthetic.",
        )
        all_links = problem.active_links()
        link_ids = ["None"] + [link.link_id for link in all_links]
        if st.session_state["hq_network_link"] not in link_ids:
            st.session_state["hq_network_link"] = "None"
        link_by_id = {link.link_id: link for link in all_links}
        selected_link = st.selectbox(
            "Highlight a feeder", link_ids, key="hq_network_link",
            format_func=lambda lid: "No highlight" if lid == "None" else f"{lid} · {node_label(link_by_id[lid].from_node)} → {node_label(link_by_id[lid].to_node)}",
            help="Highlights one link in amber in both views. To stress a feeder, use the Pipeline Disruption preset in Scenario studio.",
        )
        highlight = None if selected_link == "None" else selected_link
        if highlight:
            link = link_by_id[highlight]
            flow = cp_res.link_flows_mld.get(link.link_id, 0.0)
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Solved flow", f"{flow:,.1f} MLD")
            f2.metric("Capacity", f"{link.capacity_mld:,.1f} MLD")
            f3.metric("Utilisation", f"{100 * flow / link.capacity_mld if link.capacity_mld else 0:.0f}%")
            f4.metric("Data basis", link.data_status.title())
        spatial_view = _view_choice("Network view", ["Flow animation · 3D", "Network · 3D", "Real geography · KML", "Flow diagram · 2D"], "hq_view_spatial")
        if spatial_view.startswith("Flow animation"):
            sc1, sc2 = st.columns(2)
            sc1.selectbox("Scenario", list(SCENARIO_DEFINITIONS.keys()), key="hq_scenario", format_func=lambda k: SCENARIO_DEFINITIONS[k]["name"],
                          help="Re-solves with CP-SAT (cached per input set). Supply and demand sliders are in Scenario studio.")
            sc2.selectbox("Geographic scope", ["A", "B"], key="hq_scope", format_func=SCOPE_LABELS.get)
            if not (cp_res.is_feasible and cp_res.fairness is not None):
                st.error(
                    f"**Infeasible · nothing to animate.** CP-SAT status {cp_res.status}: no allocation meets every hard floor with this supply. "
                    "Untick 'Require every critical minimum', add supply, or reset the scenario in Scenario studio.",
                    icon=":material/block:",
                )
            else:
                st.iframe(_flow_animation_html(_scenario_args()), height="content",
                          alt="Illustrative 3D animation of solved source-to-zone allocation flows, with exact solver values on hover")
                st.caption(
                    "Real model data: allocated MLD per route, capacity, utilisation, quality class, zone and sector service, shortage (CP-SAT output and model inputs). "
                    "Illustrative only: particle motion, speed, jitter and arc height. Routes are schematic model corridors; the real KML pipes are in **Real geography · KML** "
                    "and carry no animated flow because no verified link-to-pipe mapping exists. Changing the scenario or scope above (or the sliders in Scenario studio) re-solves once and restarts the animation; playback itself never re-solves."
                )
        elif spatial_view.startswith("Network"):
            st.plotly_chart(_solved_figure("network", _scenario_args(), (highlight,)), width="stretch", config={"displayModeBar": True}, key="spatial_3d",
                            alt="Interactive schematic 3D water network with active source flows and zone service levels")
            _view_hint("3d")
            st.caption("◆ sources (blue potable, green reused TTRO) · ● zones coloured and labelled by % of demand served · line width = solved flow · dotted = link carries no flow in this solution.")
        elif spatial_view.startswith("Real"):
            vertices, midpoints = _load_pipe_map()
            ml = _load_ml_tables((ML_RESULTS_DIR / "training_summary.json").stat().st_mtime) if (ML_RESULTS_DIR / "training_summary.json").exists() else {}
            wards = ml.get("ward_clustered_predictions", pd.DataFrame()).dropna(subset=["centroid_lat", "centroid_lon"]) if ml else pd.DataFrame()
            zone_service = {zid: (None if v is None else 100 * v) for zid, v in (cp_res.fairness.zone_service_ratios.items() if cp_res.fairness else [])}
            if wards.empty:
                st.info("Ward centroids need the saved ML/GIS results (results/ml_training). The KML lines alone are shown on the ML & GIS atlas page.", icon=":material/info:")
            else:
                highlight_zone = link_by_id[highlight].to_node if highlight else None
                pub = _public_data()
                st.plotly_chart(plot_geo_service_map(vertices, midpoints, wards, zone_service, highlight_zone, zones=pub["zones"], facilities=pub["facilities"]), width="stretch", key="spatial_geo",
                                alt="Real KML transmission lines with wards coloured by the solved service of their model zone cluster")
                _view_hint("map")
                st.caption(
                    "Lines and ward positions are real supplied geometry (dataset1 KML). Colour is the solver's service % for the whole model zone cluster, not a ward measurement. "
                    "Assumption: CMWSSB areas I–XV follow GCC zone numbers 1–15 (North 1–5, Central 6–10, South 11–15). "
                    + _crosswalk_note()
                    + " Dotted outlines: GCC zones (DataMeet, CC BY-SA 2.5 IN). Stars: reservoirs and treatment works located in OpenStreetMap (ODbL); unmatched facilities are not drawn. "
                    "Peri-urban and industrial zones have no ward points in the file."
                )
        else:
            st.plotly_chart(_solved_figure("sankey", _scenario_args(), (highlight,)), width="stretch", key="spatial_sankey",
                            alt="Sankey diagram of solved source-to-zone flows in MLD")
            st.caption("Readable fallback without 3D/WebGL. Band width is solved flow in MLD.")
        net_a, net_b = st.columns([0.9, 1.1], gap="medium")
        pct = st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)
        with net_a:
            st.markdown("**Sources**")
            st.dataframe(pd.DataFrame([{
                "Source": s.source_name, "Quality": "Reused (TTRO)" if s.quality_class == "treated_nonpotable" else s.quality_class.title(),
                "Available (MLD)": s.available_mld, "Used (MLD)": round(cp_res.source_used_mld.get(s.source_id, 0.0), 1),
                "Used (%)": round(100 * cp_res.source_used_mld.get(s.source_id, 0.0) / s.available_mld, 1) if s.available_mld else 0.0,
                "Basis": s.data_status.title(),
            } for s in problem.active_sources()]), width="stretch", hide_index=True, column_config={"Used (%)": pct})
        with net_b:
            st.markdown("**Feeders**")
            st.dataframe(pd.DataFrame([{
                "Link": l.link_id, "Route": f"{node_label(l.from_node)} → {node_label(l.to_node)}",
                "Capacity (MLD)": l.capacity_mld, "Flow (MLD)": round(cp_res.link_flows_mld.get(l.link_id, 0.0), 1),
                "Used (%)": round(100 * cp_res.link_flows_mld.get(l.link_id, 0.0) / l.capacity_mld, 1) if l.capacity_mld else 0.0,
                "Basis": l.data_status.title(),
            } for l in all_links]), width="stretch", hide_index=True, column_config={"Used (%)": pct})

    # ================================================================
    # COMPUTE INTELLIGENCE
    # ================================================================
    elif page == "Compute intelligence":
        render_page_header("MEASURED COMPUTE", "See when HydraQ recalculates", "Scenario results are cached by their complete solver inputs. Everything on this page is measured in this process; it does not estimate cloud savings or GPU usage.")
        st.caption(f"Active model: {problem.scenario_name} · Scope {problem.scope} · seed {problem.seed}.")
        k1, k2, k3 = st.columns(3)
        k1.metric("Solver executions this session", f"{_COMPUTE_METRICS['solve_calls']:,}", help="CP-SAT + two baselines per execution. Cached repeats are not counted.")
        k2.metric("Total solver time", f"{_COMPUTE_METRICS['solve_seconds']:.2f} s")
        k3.metric("Active model size", f"{len(problem.active_zones())} zones · {len(problem.active_sources())} sources")
        st.markdown("### Measure caching on the current scenario")
        st.caption("Runs the full solve once without the cache, then makes the same call through the cache. Both timings are wall-clock on this machine.")
        if st.button("Run cache check", type="primary", icon=":material/timer:"):
            args = _scenario_args()
            with st.spinner("Solving without cache…"):
                start = time.perf_counter(); _solve_uncached(*args); cold = time.perf_counter() - start
            start = time.perf_counter(); _solve_cached(*args); warm = time.perf_counter() - start
            st.session_state["hq_cache_check"] = {"cold": cold, "warm": warm}
        check = st.session_state.get("hq_cache_check")
        if check:
            a, b, c = st.columns(3)
            a.metric("Fresh solve (no cache)", f"{check['cold'] * 1000:,.1f} ms")
            b.metric("Cached call", f"{check['warm'] * 1000:,.2f} ms")
            c.metric("Speed-up", f"{check['cold'] / check['warm']:,.0f}×" if check["warm"] > 0 else "—")
        st.markdown("### Which solver handles what")
        st.dataframe(pd.DataFrame([
            {"Task": "Full city allocation (all sources, links, sectors)", "Method": "OR-Tools CP-SAT, 5 lexicographic stages", "Why": "Exact integer optimisation in well under a second at this size"},
            {"Task": "Small reserve-dispatch choice (≈10 binary variables)", "Method": "QUBO → QAOA on a local simulator", "Why": "Teaching/benchmark experiment; checked against exact answers"},
            {"Task": "Validation of the QUBO", "Method": "Exhaustive 2ⁿ enumeration", "Why": "Only possible because the subproblem is bounded"},
        ]), width="stretch", hide_index=True)

    # ================================================================
    # SCENARIO STUDIO
    # ================================================================
    elif page == "Scenario studio":
        render_page_header(
            "RESILIENCE & STRESS TESTING",
            "Scenario studio",
            "Pick a preset, then fine-tune supply and demand. Every change re-solves the allocation and is compared with the reported baseline (1,015 MLD, Scope A, 100 LPCD).",
        )
        s1, s2, s3 = st.columns([1.8, 1.0, 0.7], vertical_alignment="bottom")
        with s1:
            st.selectbox("Preset scenario", list(SCENARIO_DEFINITIONS.keys()), key="hq_scenario", format_func=lambda k: SCENARIO_DEFINITIONS[k]["name"])
        with s2:
            st.selectbox("Geographic scope", ["A", "B"], key="hq_scope", format_func=SCOPE_LABELS.get)
        with s3:
            st.button("Reset to baseline", width="stretch", on_click=_reset_scenario_state, icon=":material/restart_alt:")
        st.caption(SCENARIO_DEFINITIONS[st.session_state["hq_scenario"]]["description"] + " Preset changes multiply with the sliders below.")

        sl1, sl2, sl3, sl4 = st.columns([1, 1, 1, 1.15])
        with sl1:
            st.slider("Reservoir output", 0.2, 1.5, key="hq_res_scale", step=0.05, format="%.2f×", help="Multiplier on reported surface-reservoir supply (1.00× = 690 MLD).")
        with sl2:
            st.slider("Desalination output", 0.0, 1.5, key="hq_desal_scale", step=0.1, format="%.1f×", help="Multiplier on Minjur + Nemmeli output (1.0× = 138 MLD).")
        with sl3:
            st.slider("Demand level", 0.7, 1.5, key="hq_dem_scale", step=0.05, format="%.2f×", help="Multiplier on population-driven and industrial demand.")
        with sl4:
            st.checkbox("Add planned +215 MLD external supply", key="hq_ext_plan", help="Announced 11 Dec 2026 — planned, not yet observed.")
            st.checkbox("Add planned TTRO reuse expansion", key="hq_ttro_plan", help="+30 MLD planned reuse capacity — planned, not observed.")

        base_prob, base_cp, _, _ = _solve_cached("baseline_reported", problem.scope, 100, 1.0, 1.0, 1.0, False, False, "fairness_aware", False, 42)
        if base_cp.fairness and cp_res.fairness:
            bf, cf = base_cp.fairness, cp_res.fairness
            st.markdown("### Impact against baseline")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Usable supply", f"{cf.total_available_supply_mld:,.0f} MLD", f"{cf.total_available_supply_mld - bf.total_available_supply_mld:+,.0f} MLD")
            m2.metric("Shortage", f"{cf.total_shortage_mld:,.1f} MLD", f"{cf.total_shortage_mld - bf.total_shortage_mld:+,.1f} MLD", delta_color="inverse")
            m3.metric("Critical coverage", f"{cf.critical_coverage_pct:.1f}%", f"{cf.critical_coverage_pct - bf.critical_coverage_pct:+.1f} pts")
            m4.metric("Residential fairness", f"{cf.residential_jains_index:.2f}", f"{cf.residential_jains_index - bf.residential_jains_index:+.2f}", help=JAIN_PLAIN)
            st.caption(f"Baseline: Scope {base_prob.scope}, 100 LPCD, reported supply, fairness-aware policy. Basis of this run: {'includes PLANNED supply' if (st.session_state['hq_ext_plan'] or st.session_state['hq_ttro_plan'] or problem.scenario_id in ('external_contingency_215', 'ttro_expansion_reuse')) else 'reported supply with modelled adjustments'}.")

            b_sec = sector_breakdown_df(base_prob, base_cp)[["Sector", "Service (%)"]].assign(Case="Baseline")
            a_sec = sector_breakdown_df(problem, cp_res)[["Sector", "Service (%)"]].assign(Case="This scenario")
            st.plotly_chart(
                plot_grouped_bars(pd.concat([b_sec, a_sec], ignore_index=True), "Sector", "Service (%)", "Case",
                                  "Share of each sector's demand served · baseline vs this scenario",
                                  colors={"Baseline": COLORS["baseline"], "This scenario": COLORS["deep"]}, value_label="Demand served (%)"),
                width="stretch", config={"displayModeBar": False}, key="scenario_bars",
                alt="Baseline and active scenario service coverage by sector",
            )
        else:
            st.error(
                "This scenario has no allocation that meets every hard critical floor. Untick ‘Require every critical minimum’ on the Allocation model page to see the smallest possible shortage.",
                icon=":material/error:",
            )

        st.divider()
        st.markdown("### Scenario simulation")
        render_notice_strip(
            "What this is:",
            "HydraQ allocates one day at a time, so a simulation here is a sweep: one input moves step by step and every frame is a separate CP-SAT solve with all other settings held as above. "
            "Frames are not calendar days and no reservoir physics is modelled.",
        )
        driver = st.session_state["hq_sim_driver"]
        lo_, hi_, _, step_ = SIM_RANGES[driver]
        c1, c2, c3, c4 = st.columns([1.1, 1.6, 0.9, 1.1], vertical_alignment="bottom")
        c1.selectbox("Input to sweep", list(DRIVERS), key="hq_sim_driver", format_func=lambda k: DRIVERS[k][0])
        c2.slider("Range (× reported)", lo_, hi_, key=f"hq_sim_range_{driver}", step=step_, format="%.2f×",
                  help="Supply inputs sweep from high to low and demand from low to high, i.e. towards stress. This replaces the matching slider above during the sweep.")
        c3.slider("Frames", 3, 15, key="hq_sim_steps")
        c4.button("Load drought sweep", key="sim_drought", on_click=_load_drought_sweep, width="stretch", icon=":material/water_drop:",
                  help="Reservoir output 1.00× → 0.40× over 7 frames, then solves it.")
        config = _sim_config()
        run = st.session_state.get("hq_sim_run")
        current = run is not None and run["config"] == config_dict(config)
        r1, r2, r3 = st.columns([1.2, 1.2, 2.0], vertical_alignment="center")
        solve_now = r1.button("Solve frames", key="sim_solve", type="primary", width="stretch", icon=":material/play_circle:", disabled=current,
                              help="Already solved for these settings." if current else None)
        if solve_now or st.session_state.pop("hq_sim_autorun", False):
            _run_sim(config)
            if not st.session_state.get("hq_sim_error"):
                st.rerun()  # redraw controls (e.g. disable 'Solve frames') against the new run
        if st.session_state.get("hq_sim_error"):
            st.error(f"Simulation failed: {st.session_state['hq_sim_error']}. The previous run (if any) is unchanged.", icon=":material/error:")
        if run:
            if r2.button("Save run to compare", key="sim_save", width="stretch", icon=":material/bookmark_add:"):
                saved = st.session_state.setdefault("hq_sim_saved", {})
                name = f"{DRIVERS[run['config']['driver']][0]} {run['config']['start']:.2f}→{run['config']['end']:.2f}× · {run['created']}"
                saved[name] = trajectory_frame(run["snapshots"]).to_dict("records")
                while len(saved) > 4:
                    saved.pop(next(iter(saved)))
            with r3:
                st.caption(f"{len(run['snapshots'])} frames solved in {run['elapsed_s']:.2f} s at {run['created']} (repeat frames come from the solve cache).")
            if not current:
                st.warning("The frames below were solved with earlier settings. Press ‘Solve frames’ to refresh them.", icon=":material/history:")
            g1, g2 = st.columns(2)
            g1.segmented_control("Compare deltas with", ["First frame", "Reported baseline"], key="hq_sim_ref")
            saved = st.session_state.get("hq_sim_saved", {})
            g2.selectbox("Overlay a saved run", [None] + list(saved), key="hq_sim_compare", format_func=lambda k: "None" if k is None else k)
            st.session_state["hq_sim_baseline_snap"] = snapshot_from_result(-1, (), 1.0, base_prob, base_cp)
            (_sim_player_live if st.session_state.get("hq_sim_playing") else _sim_player)()
            st.caption("Playback only moves between frames that are already solved; nothing is computed while it plays. Prefer no motion? Use Back / Step or drag the timeline.")
        else:
            st.info("Choose an input and range, then press ‘Solve frames’. Each frame takes well under a second.", icon=":material/info:")

    # ================================================================
    # POLICY COMPARISON
    # ================================================================
    elif page == "Policy comparison":
        render_page_header(
            "EQUITY & TRADE-OFFS",
            "Compare allocation policies",
            "Two simple rules and the HydraQ optimiser divide the same supply. Look for who is protected first, and how evenly households are served.",
        )
        render_notice_strip("How to read this:", "Critical coverage is the share of minimum needs met (hospitals, essential services, household floors). " + JAIN_PLAIN)
        pol_rows, sec_cmp_rows = [], []
        for lbl, r_obj, bdg in [
            ("Proportional split", prop_res, "BASELINE"),
            ("Priority-first rule", pri_res, "BASELINE"),
            ("HydraQ optimiser (CP-SAT)", cp_res, "OPTIMAL" if cp_res.is_optimal else "FEASIBLE"),
        ]:
            rf = r_obj.fairness
            if rf is None:
                continue
            pol_rows.append([
                {"type": "strong", "value": lbl},
                {"type": "num", "value": f"{rf.total_delivered_mld:,.1f} MLD"},
                {"type": "num", "value": f"{rf.critical_coverage_pct:.1f}%"},
                {"type": "num", "value": f"{(rf.sector_service_ratios['hospitals'] or 0.0) * 100:.1f}%"},
                {"type": "num", "value": f"{rf.residential_jains_index:.3f}"},
                {"type": "num", "value": f"{rf.residential_zone_min_ratio * 100:.1f}%"},
                {"type": "badge", "value": bdg},
            ])
            for sec, rat in rf.sector_service_ratios.items():
                if rat is not None:
                    sec_cmp_rows.append({"Policy": lbl, "Sector": SECTOR_LABELS.get(sec, sec.replace("_", " ").title()), "Service (%)": round(rat * 100, 1)})
        render_register_card(
            "POLICY MATRIX",
            "Protection and equity under each approach",
            ["Approach", "Delivered", "Critical coverage", "Hospitals served", "Residential fairness (1 = equal)", "Worst-served zone", "Status"],
            pol_rows,
        )
        if sec_cmp_rows:
            policy_colors = {"Proportional split": COLORS["baseline"], "Priority-first rule": "#7DB9D8", "HydraQ optimiser (CP-SAT)": COLORS["deep"]}
            if _view_choice("Policy view", ["Grouped bars · 2D", "Sector × policy × service · 3D"], "hq_view_policy").startswith("Grouped"):
                st.plotly_chart(
                    plot_grouped_bars(pd.DataFrame(sec_cmp_rows), "Sector", "Service (%)", "Policy", "Share of each sector's demand served, by approach",
                                      colors=policy_colors, value_label="Demand served (%)"),
                    width="stretch", config={"displayModeBar": False}, key="policy_bars",
                    alt="Service coverage by sector for proportional, priority-first, and optimised policies",
                )
            else:
                st.plotly_chart(
                    plot_service_bars_3d(pd.DataFrame(sec_cmp_rows), "Sector", "Service (%)", "Policy", "Demand served by sector (x) and approach (depth)", policy_colors),
                    width="stretch", key="policy_bars_3d", alt="3D columns of demand served for each sector and policy",
                )
                _view_hint("3d")
        st.caption("Proportional split: compatible supply is shared in proportion to demand, with no priority tiers. Priority-first: a greedy rule that fills critical minimums in sector order, then remaining demand. HydraQ: five-stage optimisation (see Allocation model).")

    # ================================================================
    # QUANTUM LAB
    # ================================================================
    elif page == "Quantum lab":
        render_page_header(
            "HYBRID QUANTUM–CLASSICAL WALKTHROUGH",
            "From graph to measured solution",
            "A six-qubit Max-Cut loop shows how QAOA works, then a small Chennai reserve-dispatch problem is solved by QAOA and checked against exact enumeration and CP-SAT.",
        )
        render_notice_strip(
            "Simulated, not quantum hardware.",
            "Every circuit on this page runs on a classical simulator on this computer (NumPy for Max-Cut, Qiskit samplers for the dispatch QUBO). No quantum hardware is accessed and no quantum speed-up is claimed.",
        )

        st.markdown("### 1 · A graph cut, solved in the loop")
        st.caption("p = 1 QAOA: the circuit returns sampled bitstrings (shots), and a classical optimiser turns their cut scores into new angles γ and β.")
        flow_a, arrow_1, flow_b, arrow_2, flow_c = st.columns([1, 0.12, 1, 0.12, 1], vertical_alignment="center")
        with flow_a, st.container(border=True):
            st.markdown("**① CPU · propose angles**")
            st.caption("Classical SPSA optimiser picks γ (cost) and β (mixer).")
        arrow_1.markdown("<div style='text-align:center;font-size:1.4rem;color:#22A7C0' aria-hidden='true'>→</div>", unsafe_allow_html=True)
        with flow_b, st.container(border=True):
            st.markdown("**② QPU simulator · 6 qubits**")
            st.caption("Applies cost + mixer rotations, measures N shots.")
        arrow_2.markdown("<div style='text-align:center;font-size:1.4rem;color:#22A7C0' aria-hidden='true'>→</div>", unsafe_allow_html=True)
        with flow_c, st.container(border=True):
            st.markdown("**③ CPU · score shots ↺**")
            st.caption("Counts cut edges per shot, estimates the gradient, loops to ①.")

        mc1, mc2, mc3 = st.columns([1, 1, 1.2], gap="large")
        with mc1:
            st.slider("Measurement shots per round", 128, 1024, step=128, key="maxcut_shots")
        with mc2:
            st.slider("Optimizer rounds", 4, 24, key="maxcut_rounds")
        with mc3:
            st.number_input("Simulation seed", min_value=0, max_value=99999, key="maxcut_seed")

        run_col, note_col = st.columns([0.3, 0.7], vertical_alignment="center")
        with run_col:
            run_maxcut = st.button("Run the hybrid loop", type="primary", width="stretch", icon=":material/play_arrow:")
        with note_col:
            st.caption("Each round samples two SPSA probes plus the updated circuit. Shot counts, not exact statevectors, guide the optimiser.")

        if run_maxcut:
            progress = st.progress(0, text="Preparing the circuit…")
            status = st.status("Classical optimizer is preparing γ and β", expanded=False)

            def update_maxcut_progress(step, total, record):
                progress.progress(step / total, text=f"Round {step}/{total} · {step * int(st.session_state['maxcut_shots']):,} measured shots aggregated")
                status.update(label=f"CPU → QPU sim → CPU · round {step}/{total} · mean cut {record['mean_cut']:.2f}/{len(MAXCUT_EDGES)} · γ {record['gamma']:.2f} · β {record['beta']:.2f}")

            st.session_state["maxcut_result"] = run_maxcut_qaoa(
                int(st.session_state["maxcut_shots"]), int(st.session_state["maxcut_rounds"]),
                int(st.session_state["maxcut_seed"]), update_maxcut_progress,
            )
            progress.progress(1.0, text="Loop complete · shot statistics aggregated")
            status.update(label="Hybrid loop complete · final angles returned to the classical optimizer", state="complete")

        result = st.session_state.get("maxcut_result")
        best_index = result["best_index"] if result else 9
        graph_col, stats_col = st.columns([1.1, 0.9], gap="large")
        with graph_col, st.container(border=True):
            st.markdown("**3D Max-Cut graph**")
            st.caption("Drag to rotate · amber edges cross the best measured partition (● group A, ◆ group B)" if result else "Illustrative partition before any run · drag to rotate")
            st.plotly_chart(_maxcut_graph_figure(best_index), width="stretch", config={"displayModeBar": False}, key="maxcut_graph", alt="Rotatable 3D six-node graph with cut edges highlighted in amber")
        with stats_col, st.container(border=True):
            st.markdown("**Measurement histogram**")
            if result:
                counts_by_cut = np.bincount(
                    [sum(((i >> a) & 1) != ((i >> b) & 1) for a, b in MAXCUT_EDGES) for i in range(len(result["counts"]))],
                    weights=result["counts"], minlength=len(MAXCUT_EDGES) + 1,
                )
                best_cut = int(sum(((best_index >> a) & 1) != ((best_index >> b) & 1) for a, b in MAXCUT_EDGES))
                histogram = go.Figure(go.Bar(
                    x=list(range(len(counts_by_cut))), y=counts_by_cut,
                    marker={"color": [COLORS["deep"] if k == best_cut else "#C9D4DF" for k in range(len(counts_by_cut))]},
                    hovertemplate="Cut size %{x} · %{y:,.0f} shots<extra></extra>",
                ))
                style_figure(histogram, height=260)
                histogram.update_layout(margin={"l": 8, "r": 8, "t": 12, "b": 8}, xaxis_title="Edges cut", yaxis_title="Aggregated shots", showlegend=False)
                st.plotly_chart(histogram, width="stretch", config={"displayModeBar": False}, key="maxcut_histogram", alt="Aggregated measurement shots by cut size")
                st.metric("Best measured cut", f"{best_cut} / {len(MAXCUT_EDGES)} edges")
            else:
                st.info("Run the loop to aggregate shot counts into the measured cut distribution.", icon=":material/analytics:")

        if result:
            left, right = st.columns([1.2, 0.8], gap="large")
            with left:
                st.markdown("**Classical optimizer convergence**")
                trace = pd.DataFrame(result["trace"])
                convergence = go.Figure()
                convergence.add_trace(go.Scatter(x=trace["iteration"], y=trace["mean_cut"], mode="lines+markers", name="Mean cut of sampled shots", line={"color": COLORS["deep"], "width": 3}))
                convergence.add_trace(go.Scatter(x=trace["iteration"], y=trace["best_cut"], mode="lines", name="Best shot so far", line={"color": COLORS["highlight"], "dash": "dot", "width": 2}))
                style_figure(convergence, height=260)
                convergence.update_layout(margin={"l": 10, "r": 10, "t": 12, "b": 8}, xaxis_title="Optimizer round", yaxis_title="Cut edges", legend={"orientation": "h", "y": 1.12})
                st.plotly_chart(convergence, width="stretch", config={"displayModeBar": False}, key="maxcut_convergence", alt="Sampled mean and best observed Max-Cut score as the classical optimizer updates angles")
            with right:
                st.markdown("**Angles sent to the next circuit**")
                angle1, angle2 = st.columns(2)
                angle1.metric("γ · cost", f"{result['angles'][0]:.3f}")
                angle2.metric("β · mixer", f"{result['angles'][1]:.3f}")
                st.caption(f"{result['shots']:,} simulated circuit shots aggregated · 6 qubits · p = 1")
            if result.get("round_cut_counts"):
                st.markdown("**Replay the recorded rounds**")
                st.plotly_chart(plot_maxcut_replay(result["trace"], result["round_cut_counts"], len(MAXCUT_EDGES)), width="stretch", key="maxcut_replay",
                                alt="Animated per-round histogram of measured cut sizes with the angles used in each round")
                st.caption("Each frame is one recorded round of the run above: the shots measured with that round's γ and β. Replay runs in your browser only; nothing is recomputed. Use the slider to step through rounds without animation.")

        st.divider()
        st.markdown("### 2 · Chennai reserve-dispatch benchmark")
        st.caption("Choose which small relief packages (5–10 MLD) to release under a potable reserve budget. The same QUBO is solved three ways: exact enumeration of every state, CP-SAT, and QAOA with two seeds.")

        qc1, qc2, qc3, qc4 = st.columns(4)
        with qc1:
            st.slider("QAOA depth (p)", 1, 3, key="hq_q_reps", help="Number of cost + mixer layers.")
        with qc2:
            st.select_slider("Measurement shots", [256, 512, 1024, 2048], key="hq_q_shots")
        with qc3:
            st.slider("Reserve budget (MLD)", 10, 35, step=5, key="hq_q_budget")
        with qc4:
            st.number_input("Base seed", min_value=0, max_value=99999, key="hq_seed", help="QAOA uses this seed and seed + 1. It is also the CP-SAT solver seed.")

        from hydraq.quantum.qubo_builder import build_hydraq_qubo
        from hydraq.quantum.subproblem import build_quantum_subproblem

        sub = build_quantum_subproblem(problem, cp_res if cp_res.is_feasible else None, potable_budget_mld=int(st.session_state["hq_q_budget"]))
        qubo = build_hydraq_qubo(sub)
        reps, shots, seed = int(st.session_state["hq_q_reps"]), int(st.session_state["hq_q_shots"]), int(st.session_state["hq_seed"])
        signature = _benchmark_signature(qubo, reps, shots, seed)

        render_kpi_cards(
            [
                {"label": "TOTAL QUBITS", "value": str(qubo.num_qubits), "unit": "qubits", "sub": f"{len(sub.options)} decisions + {len(qubo.slack_weights_units)} slack", "dot_color": COLORS["accent"], "badge": "SIMULATED"},
                {"label": "STATE SPACE", "value": f"{1 << qubo.num_qubits:,}", "unit": "states", "sub": "Small enough to check every state", "dot_color": COLORS["deep"], "badge": "VERIFIED"},
                {"label": "PENALTY WEIGHT P", "value": f"{qubo.penalty_coeff:.1f}", "unit": "coeff", "sub": "Derived so rule-breaking states never win", "dot_color": COLORS["potable"], "badge": "ESTIMATED"},
            ]
        )

        _collect_benchmark_result()
        benchmark_running = st.session_state.get("hq_benchmark_future") is not None
        is_current = st.session_state.get("hq_quantum_cmp_sig") == signature and "hq_quantum_cmp" in st.session_state
        b_col, b_note = st.columns([0.42, 0.58], vertical_alignment="center")
        with b_col:
            start_benchmark = st.button(
                "Run Exact 2^n + CP-SAT + Multi-Seed QAOA Benchmark", type="primary", width="stretch",
                disabled=benchmark_running or is_current, icon=":material/science:",
            )
        with b_note:
            if benchmark_running:
                st.caption("Running in the background — you can keep exploring other pages.")
            elif is_current:
                st.caption("Results below are current for these settings; change depth, shots, budget or seed to run again.")
            else:
                st.caption(f"Runs exact enumeration, CP-SAT and 2 QAOA seeds ({seed}, {seed + 1}) at p = {reps}, {shots:,} shots. Usually a few seconds to a minute.")
        if start_benchmark:
            st.session_state["hq_benchmark_error"] = None
            st.session_state["hq_benchmark_label"] = "Starting benchmark…"
            st.session_state["hq_benchmark_progress"] = 0.0
            st.session_state["hq_benchmark_pending_sig"] = signature
            executor, manager = _benchmark_executor()
            events, cancel = manager.Queue(), manager.Event()
            st.session_state["hq_benchmark_events"] = events
            st.session_state["hq_benchmark_cancel"] = cancel
            st.session_state["hq_benchmark_future"] = executor.submit(run_dispatch_benchmark, qubo, reps, shots, seed, events, cancel)
            benchmark_running = True

        if benchmark_running:
            _render_dispatch_benchmark_progress()
        if st.session_state.get("hq_benchmark_error"):
            st.error(f"Benchmark did not complete. {st.session_state['hq_benchmark_error']}", icon=":material/error:")

        qcmp = st.session_state.get("hq_quantum_cmp")
        if qcmp is not None:
            if not is_current and not benchmark_running:
                st.warning("These results were computed for earlier settings. Run the benchmark again to update them.", icon=":material/history:")
            ex, cp_sub, q_runs = qcmp["exact"], qcmp["cpsat"], qcmp["qaoa_runs"]
            n_qubits = qcmp.get("num_qubits") or len(str(ex.get("bitstring", "")))
            q_rows = [
                [{"type": "strong", "value": "Exact 2^n enumeration"}, {"type": "num", "value": f"{ex['true_objective']:.2f}"}, {"type": "num", "value": f"{ex['total_volume_mld']} MLD"},
                 {"type": "num", "value": "—"}, {"type": "num", "value": f"{ex['runtime_sec']:.4f} s"}, {"type": "badge", "value": "OPTIMAL"}],
                [{"type": "strong", "value": "OR-Tools CP-SAT"}, {"type": "num", "value": f"{cp_sub['true_objective']:.2f}"}, {"type": "num", "value": f"{cp_sub['total_volume_mld']} MLD"},
                 {"type": "num", "value": "—"}, {"type": "num", "value": f"{cp_sub['runtime_sec']:.4f} s"}, {"type": "badge", "value": "OPTIMAL"}],
            ]
            for qr in q_runs:
                bf = qr.get("best_feasible")
                q_rows.append([
                    {"type": "strong", "value": f"QAOA simulator · seed {qr.get('seed', '—')}, p = {qr.get('reps', reps)}"},
                    {"type": "num", "value": f"{bf['true_objective']:.2f}" if bf else "N/A"},
                    {"type": "num", "value": f"{bf['total_volume_mld']} MLD" if bf else "N/A"},
                    {"type": "num", "value": f"{qr.get('feasible_sample_fraction', 0.0) * 100:.1f}%"},
                    {"type": "num", "value": f"{qr.get('runtime_sec', 0.0):.2f} s"},
                    {"type": "badge", "value": "FEASIBLE" if qr.get("feasible") else "WARNING"},
                ])
            render_register_card(
                "QUANTUM VS CLASSICAL · LOCAL SIMULATOR",
                f"Same {n_qubits}-qubit reserve-dispatch QUBO, three solvers",
                ["Solver", "Objective", "Volume", "Feasible shots", "Runtime", "Status"],
                q_rows,
            )
            st.caption("Objective: minus the priority value of the chosen packages plus an equity penalty — lower is better, and it is scored the same way for every solver. Feasible shots: share of measured bitstrings that respect the budget and rules.")
            for qr in q_runs:
                if qr.get("error_message"):
                    st.warning(f"QAOA seed {qr.get('seed', '—')}: {qr['error_message']}", icon=":material/warning:")

            best_q = qcmp.get("best_qaoa") or (q_runs[0] if q_runs else {})
            if best_q.get("feasible") and best_q.get("best_feasible"):
                bf = best_q["best_feasible"]
                gap = abs(bf["true_objective"] - ex["true_objective"])
                (st.success if gap < 1e-9 else st.info)(
                    f"Best QAOA answer (seed {best_q['seed']}, bitstring `{bf['bitstring']}`) "
                    + ("matches the exact optimum. " if gap < 1e-9 else f"differs from the exact optimum by {gap:.2f}. ")
                    + f"Selected: {', '.join(bf['selected_labels']) or 'no packages'}."
                )
            c_q1, c_q2 = st.columns(2, gap="medium")
            if best_q.get("convergence_trace"):
                conv = pd.DataFrame(best_q["convergence_trace"])
                fig_c = go.Figure(go.Scatter(x=conv["eval"], y=conv["ising_energy"], mode="lines+markers", line={"color": COLORS["deep"], "width": 2}, marker={"size": 4},
                                             hovertemplate="Evaluation %{x}<br>Energy %{y:,.3f}<extra></extra>"))
                style_figure(fig_c, title="QAOA energy per optimiser evaluation (lower is better)", height=320)
                fig_c.update_layout(xaxis_title="Optimiser evaluation", yaxis_title="Expected Ising energy", margin={"l": 8, "r": 8, "t": 48, "b": 8})
                c_q1.plotly_chart(fig_c, width="stretch", config={"displayModeBar": False}, key="qaoa_convergence")
            if best_q.get("top_samples"):
                sdf = pd.DataFrame(best_q["top_samples"])
                fig_s = go.Figure()
                for feasible, name, color in ((True, "Feasible", COLORS["deep"]), (False, "Infeasible (breaks a rule)", COLORS["shortage"])):
                    part = sdf[sdf["feasible"] == feasible]
                    fig_s.add_trace(go.Bar(x=part["bitstring"], y=part["probability"], name=name, marker={"color": color, "pattern": {"shape": "" if feasible else "/"}},
                                           customdata=part[["qubo_energy", "volume_mld"]], hovertemplate="%{x}<br>Probability %{y:.3f}<br>QUBO energy %{customdata[0]:,.2f} · volume %{customdata[1]} MLD<extra></extra>"))
                style_figure(fig_s, title="Most frequent measured bitstrings", height=320)
                fig_s.update_layout(xaxis_title="Bitstring", yaxis_title="Share of shots", margin={"l": 8, "r": 8, "t": 78, "b": 8}, legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 1, "xanchor": "right"})
                c_q2.plotly_chart(fig_s, width="stretch", config={"displayModeBar": False}, key="qaoa_samples")

        with st.expander("Reserve package options & QUBO matrix"):
            st.dataframe(pd.DataFrame([{"Variable": o.var_name, "Option": o.label, "Volume (MLD)": o.volume_mld, "Priority value": o.priority_value} for o in sub.options]), width="stretch", hide_index=True)
            heat = px.imshow(qubo.q_matrix, x=qubo.var_names, y=qubo.var_names, color_continuous_scale="RdBu_r", color_continuous_midpoint=0.0, aspect="equal")
            style_figure(heat, title="QUBO coupling matrix Q (diagonal = single-variable terms)", height=520)
            st.plotly_chart(heat, width="stretch", key="qubo_heatmap")

    # ================================================================
    # ML & GIS ATLAS
    # ================================================================
    elif page == "ML & GIS atlas":
        render_page_header(
            "EMPIRICAL ML & SPATIAL DATA",
            "Trained models & Chennai GIS atlas",
            "Models trained on the supplied dataset1/ files: daily reservoir–rainfall history, ward readings, depot boundaries and the water transmission KML. Scores are held-out test results.",
        )
        if not (ML_RESULTS_DIR / "training_summary.json").exists():
            st.info("No saved training results found in results/ml_training/. Open ‘Retrain models’ below to train them from dataset1/.", icon=":material/info:")
        else:
            ml = _load_ml_tables((ML_RESULTS_DIR / "training_summary.json").stat().st_mtime)
            res_eval_df, res_pred_df = ml["reservoir_30d_model_eval"], ml["reservoir_30d_test_predictions"]
            ward_eval_df, ward_df = ml["ward_regression_eval"], ml["ward_clustered_predictions"]
            zone_gis_df, manifest_df = ml["chennai_15zone_gis_summary"], ml["dataset1_file_manifest"]

            best_res = res_eval_df[(res_eval_df["split"] == "test") & (res_eval_df["selected"] == True)].iloc[0]  # noqa: E712
            best_ward = ward_eval_df[ward_eval_df["selected"] == True].iloc[0]  # noqa: E712
            res_base = res_eval_df[(res_eval_df["split"] == "test") & (res_eval_df["model"] == "Baseline_Persistence")]
            ward_base = ward_eval_df[ward_eval_df["model"].astype(str).str.startswith("Baseline")]
            pipe_vertices, pipe_midpoints = _load_pipe_map()
            n_segments = int(pipe_vertices["segment_id"].nunique())

            render_kpi_cards(
                [
                    {"label": "30-DAY RESERVOIR FORECAST", "value": f"{best_res['r2']:.3f}", "unit": "R²",
                     "sub": f"{best_res['model']} · MAE {best_res['mae']:,.0f} MCFT" + (f" · persistence baseline R² {res_base.iloc[0]['r2']:.3f}" if not res_base.empty else ""), "dot_color": COLORS["potable"], "badge": "EVALUATED"},
                    {"label": "WARD MARCH READING MODEL", "value": f"{best_ward['r2']:.3f}", "unit": "R²",
                     "sub": f"{best_ward['model']} · MAE {best_ward['mae']:.2f}" + (f" · Feb-persistence baseline R² {ward_base.iloc[0]['r2']:.3f}" if not ward_base.empty else ""), "dot_color": COLORS["reuse"], "badge": "EVALUATED"},
                    {"label": "TRANSMISSION LINES", "value": f"{zone_gis_df['total_pipe_km'].sum():,.0f}", "unit": "km",
                     "sub": f"{n_segments:,} KML line segments · lengths computed from coordinates", "dot_color": COLORS["deep"], "badge": "SUPPLIED KML"},
                ]
            )
            st.caption("R² = share of variation the model explains on data it never saw (1.0 = perfect). Each card also shows a simple baseline for comparison.")

            ward_pts = ward_df.dropna(subset=["centroid_lat", "centroid_lon"]).assign(Cluster=lambda d: d["cluster_id"].astype(str))
            st.markdown("#### Chennai GIS layers")
            lc1, lc2, lc3, lc4 = st.columns([0.9, 1.1, 1.6, 1.0], vertical_alignment="bottom")
            with lc1:
                gis_view = _view_choice("GIS view", ["Map · 2D", "Wards · 3D"], "hq_view_gis")
            with lc2:
                sizes = sorted(pipe_vertices["pipe_size_mm"].dropna().unique())
                min_mm = st.select_slider("Minimum pipe size (mm)", options=[0.0] + [float(v) for v in sizes], value=0.0, key="hq_gis_min_mm", format_func=lambda v: "All" if v == 0 else f"{v:g}")
            with lc3:
                found = st.multiselect("Find wards", sorted(ward_pts["Location"].astype(str).unique()), key="hq_gis_find", placeholder="Type a ward or area name")
            with lc4:
                show_pipes = st.checkbox("Pipelines", value=True, key="hq_gis_pipes")
                show_wards = st.checkbox("Ward clusters", value=True, key="hq_gis_wards")
            if gis_view.startswith("Map"):
                fig_map = plot_transmission_kml_map(pipe_vertices, ward_pts, show_pipes=show_pipes, show_wards=show_wards, min_pipe_mm=min_mm, highlight=found, midpoints=pipe_midpoints)
                event = st.plotly_chart(fig_map, width="stretch", key="kml_map", on_select="rerun", selection_mode=("box", "lasso"),
                                        alt=f"Chennai's {n_segments:,} KML water transmission line segments overlaid with clustered ward locations")
                _view_hint("map")
                picked = [pt.get("customdata", [None])[0] for pt in (event.selection.points if event and event.selection else []) if pt.get("customdata") and len(pt["customdata"]) == 6]
                selected = ward_pts[ward_pts["Location"].isin(set(picked) | set(found))]
                if not selected.empty:
                    st.markdown(f"**{len(selected)} selected ward(s)** · readings as supplied (unit not stated)")
                    st.dataframe(selected[["Location", "area_num", "Cluster", "Jan", "Feb", "Mar", "total_pipe_km"]].rename(columns={"area_num": "Area", "total_pipe_km": "Area pipe km"}),
                                 width="stretch", hide_index=True)
            else:
                st.plotly_chart(plot_wards_3d(pipe_vertices, ward_pts), width="stretch", key="wards_3d", alt="3D view of wards raised to their March reading above the KML pipe network")
                _view_hint("3d")
            st.caption(
                f"Lines: dataset1/chennaiwatertransmissionline.kml ({n_segments:,} segments drawn from their own coordinates; no map tiles are needed, so the map works offline). "
                "Points: ward centroids from the depot boundary KML, coloured and shaped by KMeans cluster of their Jan–Mar readings. The source CSV does not state the readings' unit."
            )

            m_l, m_r = st.columns([1.25, 1], gap="medium")
            with m_l:
                fig_pred = go.Figure()
                fig_pred.add_trace(go.Scatter(x=res_pred_df["Target_Date"], y=res_pred_df["Actual_Total_MCFT"], name="Observed (held-out test)", line={"color": COLORS["ink"], "width": 2}))
                fig_pred.add_trace(go.Scatter(x=res_pred_df["Target_Date"], y=res_pred_df["Predicted_Total_MCFT"], name=f"Predicted 30 days ahead ({best_res['model']})", line={"color": COLORS["accent"], "width": 2, "dash": "dash"}))
                style_figure(fig_pred, title="Four-lake storage: 30-day-ahead forecast vs observed", height=360)
                fig_pred.update_layout(yaxis_title="Total storage (MCFT)", hovermode="x unified", margin={"l": 8, "r": 8, "t": 70, "b": 8},
                                       legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0})
                st.plotly_chart(fig_pred, width="stretch", key="ml_forecast", alt="Observed vs predicted total reservoir storage on the held-out test period")
            with m_r:
                profiles_path = ML_RESULTS_DIR / "ward_cluster_profiles.csv"
                st.markdown("**Ward clusters**")
                if profiles_path.exists():
                    profiles = pd.read_csv(profiles_path).rename(columns={
                        "cluster_id": "Cluster", "wards": "Wards", "mean_jan": "Mean Jan", "mean_mar": "Mean Mar",
                        "mean_mar_jan_delta": "Mean Mar−Jan", "mean_area_sqkm": "Mean area (km²)", "mean_zone_pipe_km": "Area pipe km"})
                    st.dataframe(profiles, width="stretch", hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f") for c in profiles.columns if c not in ("Cluster", "Wards")})
                st.caption("Clusters group wards with similar reading levels and trends; they are descriptive, not a forecast.")

            with st.expander("All model scores, ward data and dataset1 file manifest (SHA-256)"):
                st.dataframe(res_eval_df, width="stretch", hide_index=True)
                st.dataframe(ward_eval_df, width="stretch", hide_index=True)
                st.dataframe(manifest_df, width="stretch", hide_index=True)

        with st.expander("Retrain models"):
            st.caption("Retrains the reservoir forecast, ward regression and KMeans clustering from dataset1/, then overwrites results/ml_training/ and results/trained_models/.")
            if st.button("Retrain all dataset1 models", icon=":material/model_training:"):
                try:
                    from hydraq.ml.train_models import run_full_dataset1_training

                    with st.spinner("Retraining reservoir forecast, ward regression, and KMeans clustering…"):
                        run_full_dataset1_training(save_outputs=True)
                    _load_ml_tables.clear()
                    st.success("Saved trained models to results/trained_models/ and evaluations to results/ml_training/.")
                except Exception as exc:
                    st.error(f"Training failed: {type(exc).__name__}: {exc}", icon=":material/error:")

    # ================================================================
    # DATA & METHODS
    # ================================================================
    elif page == "Data & methods":
        render_page_header(
            "GOVERNANCE & EQUATIONS",
            "Data provenance & methodology",
            "Where every number comes from, the units used, the optimisation model, and what this prototype cannot tell you.",
        )
        t_src, t_pub, t_units, t_model, t_limits = st.tabs(["Sources", "Public datasets", "Units & data status", "Model & equations", "Assumptions & limits"])
        with t_pub:
            pub = _public_data()
            st.markdown("**Datasets fetched by `scripts/fetch_public_datasets.py`** · stored in `data/raw` (unchanged) and `data/processed`; the app reads the saved snapshot and needs no internet.")
            st.dataframe(pd.DataFrame([{
                "Dataset": d["name"], "Publisher": d["publisher"], "Licence / reuse terms": d["license"], "Status": d["data_status"],
                "Dates": d.get("observation_dates", "—"), "Files": d.get("file_count", 0),
            } for d in pub["manifest"].get("datasets", [])]), width="stretch", hide_index=True)
            st.markdown("**Can HydraQ run a calibrated hydraulic simulation?** No. What a hydraulic model needs, and what is available:")
            st.dataframe(pd.DataFrame(pdp.HYDRAULIC_INPUTS, columns=["Input", "Availability", "Detail"]), width="stretch", hide_index=True)
            st.caption("So the Spatial network animation stays an allocation-flow visualisation: no pressure, velocity or travel time is calculated. "
                       "Could not be fetched: data.opencity.in (Cloudflare browser challenge to scripted requests); overpass-api.de (refused this network), "
                       "so OSM came through the OpenStreetMap query-features service. Full register: docs/DATASETS.md.")
        with t_src:
            src_rows = [
                [
                    {"type": "strong", "value": str(r["source_name"])},
                    {"type": "text", "value": str(r["geography_name"])},
                    {"type": "text", "value": str(r["observation_date"])},
                    {"type": "badge", "value": str(r["source_type"]).upper()},
                    {"type": "link", "value": "Open", "url": str(r["source_url"])} if str(r["source_url"]).startswith("http") else {"type": "text", "value": "Internal"},
                ]
                for _, r in bundle.source_register.iterrows()
            ]
            render_register_card("SOURCE REGISTER", "Traceable public records and synthetic model boundaries", ["Source", "Geography", "Obs. date", "Type", "Link"], src_rows)
            st.markdown("**Water-quality rules** — which source quality may serve which use")
            st.dataframe(
                pd.DataFrame([{"Source quality": q, "Permitted uses": ", ".join(u) if u else "Blocked"} for q, u in QUALITY_COMPATIBILITY_MATRIX.items()]),
                width="stretch", hide_index=True,
            )
        with t_units:
            st.dataframe(pd.DataFrame([
                {"Unit": "MLD", "Meaning": "Million litres per day", "Used for": "Supply, demand, flows, shortages", "Conversion": "1 MLD = 1,000,000 litres/day"},
                {"Unit": "MCFT", "Meaning": "Million cubic feet", "Used for": "Reservoir storage", "Conversion": "1 MCFT ≈ 28.3 million litres (ML)"},
                {"Unit": "TMC", "Meaning": "Thousand million cubic feet", "Used for": "News reports of storage", "Conversion": "1 TMC = 1,000 MCFT"},
                {"Unit": "LPCD", "Meaning": "Litres per capita per day", "Used for": "Household demand norm", "Conversion": "Residential MLD = population × LPCD ÷ 1,000,000"},
            ]), width="stretch", hide_index=True)
            st.markdown("**Data status labels** — shown as text badges throughout the app")
            st.dataframe(pd.DataFrame([
                {"Label": "OBSERVED", "Meaning": "Measured record in a supplied file (e.g. daily reservoir levels to 3 Dec 2020)."},
                {"Label": "REPORTED", "Meaning": "Figure stated by a dated public source; not independently measured here."},
                {"Label": "ESTIMATED", "Meaning": "Derived by a model or a stated assumption (demand norms, the Dec 2020–2026 reservoir series)."},
                {"Label": "PLANNED", "Meaning": "Announced capacity that is not yet observed; off unless you switch it on."},
                {"Label": "SYNTHETIC", "Meaning": "Placeholder value chosen for the model, e.g. most feeder-link capacities."},
                {"Label": "SIMULATED", "Meaning": "Output of a classical simulation of a quantum circuit; not quantum hardware."},
            ]), width="stretch", hide_index=True)
        with t_model:
            st.markdown("**Decision variables.** For each link $\\ell$, sector $k$ and use quality $u$ (potable or non-potable), $x_{\\ell k u} \\ge 0$ is the flow, in steps of $\\Delta q = 0.5$ MLD. Served water $s_{zk}$ is the sum of flows into zone $z$ for sector $k$.")
            st.markdown("**Hard limits**")
            st.latex(r"\sum_{\ell \in \mathrm{out}(i)} \sum_{k,u} x_{\ell k u} \le S_i \;\;\text{(source supply)} \qquad \sum_{k,u} x_{\ell k u} \le C_\ell \;\;\text{(link capacity)}")
            st.latex(r"s_{zk} + r_{zk} = D_{zk}, \qquad r^{\mathrm{crit}}_{zk} \ge m_{zk} - s_{zk}, \qquad x_{\ell k u} = 0 \text{ if the link's quality is not allowed for use } u")
            st.markdown("$D$ = normal demand, $m$ = critical minimum, $r$ = shortage, $S$ = source supply, $C$ = link capacity. With *Require every critical minimum* on, $s_{zk} \\ge m_{zk}$ is also enforced.")
            st.markdown("**Five priorities, solved in order** (each stage keeps the earlier stages' optimum as a constraint)")
            st.dataframe(pd.DataFrame([
                {"Stage": 1, "Minimise": "Weighted critical shortage — hospitals ×100, essential services ×40, households ×20"},
                {"Stage": 2, "Minimise": "Weighted critical shortage — schools ×10, commercial ×3, industrial ×2"},
                {"Stage": 3, "Minimise": "Weighted normal shortage — hospitals 50, essential 25, residential 12, schools 10, commercial 4, industrial 3"},
                {"Stage": 4, "Minimise": "Gap between best- and worst-served residential zone, in % points (fairness-aware policy only)"},
                {"Stage": 5, "Minimise": "Delivery cost Σ cost × flow, with a tie-break that prefers reused water for non-potable use"},
            ]), width="stretch", hide_index=True)
            st.markdown("**Residential fairness (Jain index).** With $r_z$ the share of household demand served in zone $z$, over $n$ residential zones:")
            st.latex(r"J = \frac{\left(\sum_z r_z\right)^2}{n \sum_z r_z^2}, \qquad J = 1 \text{ when every zone gets the same share}")
            st.markdown("**Quantum subproblem.** A bounded reserve-dispatch choice is written as a QUBO, $\\min_{b \\in \\{0,1\\}^n} b^\\top Q b$, with budget slack bits and a penalty weight large enough that rule-breaking states never score best. It is checked by enumerating all $2^n$ states.")
        with t_limits:
            st.markdown(
                "- **Decision support only.** HydraQ never connects to CMWSSB telemetry, SCADA, pumps or valves, and is not endorsed by CMWSSB.\n"
                "- **Schematic network.** Most feeder-link capacities are synthetic placeholders; node positions are schematic, not surveyed.\n"
                "- **One-day horizon.** Allocation is for a single day in MLD; reservoir depletion over time is not optimised.\n"
                "- **Reservoir record ends 3 Dec 2020.** Values from Dec 2020 to Dec 2026 are model estimates (climatological baseline), cross-checked against a few reported spot values.\n"
                "- **Demand is estimated** from population and LPCD norms plus sector assumptions; it is not metered.\n"
                "- **No quantum advantage is claimed.** QAOA runs on a local simulator for a small problem that CP-SAT and exhaustive enumeration solve exactly and faster.\n"
                "- **Discretisation.** Flows move in 0.5 MLD steps, so differences under 0.5 MLD are rounding, not policy."
            )
            st.caption("Longer notes from the original AquaQ prototype are kept in docs/ (some describe the earlier three-stage model).")


if __name__ == "__main__":
    main()
