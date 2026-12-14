"""HydraQ Studio — Hybrid Quantum-Classical Multi-Sector Water Allocation Platform."""

from __future__ import annotations

import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue

from aquaq.data.forecasting_data import (
    RESERVOIR_CAPACITY_MCFT,
    load_combined_levels_df,
    load_external_spot_checks_df,
    load_forecast_2026_df,
    load_forecast_eval_df,
)
from hydraq.data_pipeline.loader import load_hydraq_bundle
from hydraq.ml.train_models import ML_RESULTS_DIR, run_full_dataset1_training
from hydraq.ml.dataset1_loader import parse_transmission_line_coordinates_kml
from hydraq.models.allocation_model import solve_hydraq_cpsat
from hydraq.models.policy_baselines import (
    solve_priority_first_baseline,
    solve_proportional_baseline,
)
from hydraq.models.scenario_engine import SCENARIO_DEFINITIONS, build_hydraq_problem
from hydraq.models.water_network import QUALITY_COMPATIBILITY_MATRIX, SECTOR_LABELS, ScopeMode
from hydraq.quantum.exact_solver import (
    solve_subproblem_classical_cpsat,
    solve_subproblem_exact_enumeration,
)
from hydraq.quantum.maxcut_demo import EDGES as MAXCUT_EDGES, NODES as MAXCUT_NODES, run_maxcut_qaoa
from hydraq.quantum.qaoa_solver import solve_subproblem_qaoa
from hydraq.quantum.qubo_builder import build_hydraq_qubo
from hydraq.quantum.subproblem import build_quantum_subproblem
from hydraq.ui_charts import (
    plot_3d_grouped_bars,
    plot_3d_network,
    plot_reservoir_storage_3d,
    plot_sector_allocation_bars,
    plot_transmission_kml_map,
    sector_breakdown_df,
    zone_breakdown_df,
)
from hydraq.ui_components import (
    inject_studio_css,
    render_kpi_cards,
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
def _load_pipe_map_vertices():
    return parse_transmission_line_coordinates_kml()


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


@st.cache_data(show_spinner=False)
def _solve_cached(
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
    started = __import__("time").perf_counter()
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
    _COMPUTE_METRICS["solve_seconds"] += __import__("time").perf_counter() - started
    return prob, cp, prop, pri


_COMPUTE_METRICS = {"solve_calls": 0, "solve_seconds": 0.0}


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
        "hq_network_link": "All links",
        "hq_network_capacity": 1.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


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
            line={"color": "#E08349" if cut else "#C9D7D5", "width": 7 if cut else 3},
            hoverinfo="skip", showlegend=False,
        ))
    fig.add_trace(go.Scatter3d(
        x=MAXCUT_NODES[:, 0], y=MAXCUT_NODES[:, 1], z=MAXCUT_NODES[:, 2],
        mode="markers+text", text=[f"v{i}" for i in range(len(bits))], textposition="top center",
        marker={"size": 12, "color": ["#087E78" if bit == 0 else "#7456B8" for bit in bits], "line": {"color": "white", "width": 2}},
        customdata=[[f"Partition {bit}"] for bit in bits], hovertemplate="%{text} · %{customdata[0]}<extra></extra>",
        showlegend=False,
    ))
    fig.update_layout(
        height=390, margin={"l": 0, "r": 0, "t": 8, "b": 0},
        paper_bgcolor="white", plot_bgcolor="white",
        scene={"xaxis": {"visible": False}, "yaxis": {"visible": False}, "zaxis": {"visible": False}, "aspectmode": "data", "camera": {"eye": {"x": 1.55, "y": 1.55, "z": 1.15}}},
    )
    return fig


@st.cache_resource
def _benchmark_executor():
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="hydraq-qaoa")


def _run_dispatch_benchmark(qubo, reps: int, shots: int, seed: int, events: Queue):
    events.put(("Enumerating all QUBO states", 0.05))
    exact = solve_subproblem_exact_enumeration(qubo)
    events.put(("Solving the CP-SAT reference", 0.15))
    cpsat = solve_subproblem_classical_cpsat(qubo)
    qaoa_runs = []
    maxiter = 25
    for index, run_seed in enumerate((seed, seed + 1), start=1):
        def report_evaluation(evaluation: int, trial: int = index):
            fraction = 0.15 + 0.425 * ((trial - 1) + min(evaluation, maxiter) / maxiter)
            events.put((f"QAOA trial {trial}/2 · optimizer evaluation {evaluation}/{maxiter} · seed {run_seed}", fraction))

        events.put((f"Starting QAOA trial {index}/2 · seed {run_seed}", 0.15 + 0.425 * (index - 1)))
        qaoa_runs.append(solve_subproblem_qaoa(qubo, reps=reps, shots=shots, maxiter=maxiter, seed=run_seed, progress_callback=report_evaluation))
    best = min((run for run in qaoa_runs if run.get("feasible")), key=lambda run: run["best_feasible"]["qubo_energy"], default=None)
    events.put(("Benchmark complete", 1.0))
    return {"exact": exact, "cpsat": cpsat, "qaoa_runs": qaoa_runs, "best_qaoa": best}


@st.fragment(run_every="1s")
def _render_dispatch_benchmark_progress():
    future = st.session_state.get("hq_benchmark_future")
    events = st.session_state.get("hq_benchmark_events")
    if future is None:
        return
    while events is not None:
        try:
            label, value = events.get_nowait()
            st.session_state["hq_benchmark_label"] = label
            st.session_state["hq_benchmark_progress"] = value
        except Empty:
            break
    if future.done() and "hq_quantum_cmp" not in st.session_state:
        try:
            st.session_state["hq_quantum_cmp"] = future.result()
            st.session_state["hq_benchmark_error"] = None
        except Exception as exc:
            st.session_state["hq_benchmark_error"] = f"Benchmark failed: {exc}"
        st.session_state.pop("hq_benchmark_future", None)
    if st.session_state.get("hq_benchmark_error"):
        st.error(st.session_state["hq_benchmark_error"], title="Benchmark did not complete")
    elif future.done():
        st.success("Exact, CP-SAT, and both QAOA trials finished.")
    else:
        st.progress(st.session_state.get("hq_benchmark_progress", 0.0), text=st.session_state.get("hq_benchmark_label", "Starting benchmark…"))


def main() -> None:
    _init_state()
    inject_studio_css()
    bundle = _load_bundle()

    # ---------------- CLEAN DARK-TEAL STUDIO SIDEBAR (BUTTON NAV) ----------------
    with st.sidebar:
        render_sidebar_brand()
        st.toggle("Technical detail", key="hq_expert_mode", help="Show solver terminology and model diagnostics.")
        current_page = st.session_state["hq_nav"]
        for nav_item in NAV_PAGES:
            is_active = nav_item == current_page
            if st.button(
                nav_item,
                key=f"nav_btn_{nav_item}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["hq_nav"] = nav_item
                st.rerun()

        scope_val: ScopeMode = st.session_state["hq_scope"]
        scope_title = f"Chennai · Scope {scope_val}"
        scope_sub = (
            "GCC / CMWSSB-oriented city demo"
            if scope_val == "A"
            else "Wider metro + SIPCOT industrial belt"
        )
        render_sidebar_footer(scope_title, scope_sub)

    page = st.session_state["hq_nav"]

    problem, cp_res, prop_res, pri_res = _solve_cached(
        st.session_state["hq_scenario"],
        st.session_state["hq_scope"],
        int(st.session_state["hq_lpcd"]),
        float(st.session_state["hq_res_scale"]),
        float(st.session_state["hq_desal_scale"]),
        float(st.session_state["hq_dem_scale"]),
        bool(st.session_state["hq_ext_plan"]),
        bool(st.session_state["hq_ttro_plan"]),
        st.session_state["hq_policy"],
        bool(st.session_state["hq_hard_crit"]),
        int(st.session_state["hq_seed"]),
    )

    render_topbar(page)

    # ================================================================
    # PAGE 1: OVERVIEW
    # ================================================================
    if page == "Overview":
        render_page_header(
            "DECISION-SUPPORT SUMMARY",
            "Chennai multi-sector water allocation",
            f"{problem.scenario_name} · Scope {problem.scope} ({problem.residential_lpcd} LPCD planning assumption).",
        )

        fm = cp_res.fairness
        if cp_res.is_feasible and fm is not None:
            render_kpi_cards(
                [
                    {
                        "label": "AVAILABLE SUPPLY",
                        "value": f"{fm.total_available_supply_mld:,.0f}",
                        "unit": "MLD",
                        "sub": f"Scope {problem.scope} compatible sources",
                        "dot_color": "#0369A1",
                        "badge": "REPORTED",
                    },
                    {
                        "label": "MULTI-SECTOR DEMAND",
                        "value": f"{fm.total_demand_mld:,.1f}",
                        "unit": "MLD",
                        "sub": f"6 sectors ({problem.residential_lpcd} LPCD norm)",
                        "dot_color": "#0F766E",
                        "badge": "ESTIMATED",
                    },
                    {
                        "label": "CRITICAL COVERAGE",
                        "value": f"{fm.critical_coverage_pct:.1f}",
                        "unit": "%",
                        "sub": f"Shortage: {fm.total_shortage_mld:.1f} MLD total",
                        "dot_color": "#10B981" if fm.critical_coverage_pct >= 99.0 else "#D97706",
                        "badge": "OPTIMAL" if cp_res.is_optimal else "FEASIBLE",
                    },
                    {
                        "label": "RESIDENTIAL FAIRNESS",
                        "value": f"{fm.residential_jains_index:.4f}",
                        "unit": "INDEX",
                        "sub": f"Jain fairness index · 1.00 = equal service · minimum zone {fm.residential_zone_min_ratio * 100:.1f}%",
                        "dot_color": "#0F766E",
                        "badge": "VERIFIED",
                    },
                ]
            )

            col_l, col_r = st.columns([1.3, 1.0])
            with col_l:
                sec_df = sector_breakdown_df(problem, cp_res)
                st.plotly_chart(plot_sector_allocation_bars(sec_df, "Allocation & Quality Split by Sector (MLD)"), width="stretch", alt="Potable supply, reused non-potable water, and shortage by sector")
            with col_r:
                rows = []
                for lbl, r_obj, st_badge in [
                    ("Proportional Baseline", prop_res, "ESTIMATED"),
                    ("Priority-First Heuristic", pri_res, "ESTIMATED"),
                    ("Optimised (OR-Tools CP-SAT)", cp_res, "OPTIMAL" if cp_res.is_optimal else "FEASIBLE"),
                ]:
                    rf = r_obj.fairness
                    if rf is None:
                        continue
                    rows.append(
                        [
                            {"type": "strong", "value": lbl},
                            {"type": "num", "value": f"{rf.total_delivered_mld:,.1f} MLD"},
                            {"type": "num", "value": f"{(rf.sector_service_ratios['hospitals'] or 0.0) * 100:.1f}%"},
                            {"type": "badge", "value": st_badge},
                        ]
                    )
                render_register_card(
                    "POLICY BENCHMARK",
                    "Protect critical needs before discretionary demand",
                    ["Policy", "Delivered", "Hospitals", "Status"],
                    rows,
                )
        else:
            st.error(f"Scenario `{cp_res.status}`: {cp_res.error_message}")

    # ================================================================
    # PAGE 2: WATER SITUATION
    # ================================================================
    elif page == "Water situation":
        render_page_header(
            "OBSERVATIONS & CONTEXT",
            "Chennai water situation",
            "Dated reports are preserved as separate observations. They are not live telemetry.",
        )

        render_kpi_cards(
            [
                {
                    "label": "COMBINED STORAGE",
                    "value": "4,829",
                    "unit": "MCFT",
                    "sub": "Observation: 5 Dec 2026",
                    "dot_color": "#0369A1",
                    "badge": "REPORTED",
                },
                {
                    "label": "CAPACITY BASIS",
                    "value": "13,222",
                    "unit": "MCFT",
                    "sub": "Source-specific denominator",
                    "dot_color": "#D97706",
                    "badge": "REPORTED",
                },
                {
                    "label": "CITY SUPPLY REPORT",
                    "value": "1,020",
                    "unit": "MLD",
                    "sub": "As reported, 5 Dec 2026",
                    "dot_color": "#10B981",
                    "badge": "REPORTED",
                },
            ]
        )

        obs_rows = [
            [
                {"type": "strong", "value": "Combined reservoir storage"},
                {"type": "num", "value": "4,829.48 MCFT"},
                {"type": "text", "value": "5 Dec 2026"},
                {"type": "badge", "value": "REPORTED"},
                {"type": "link", "value": "DT Next", "url": "https://www.dtnext.in/news/tamilnadu/current-storage-sufficient-for-city-only-until-march-cmwssb"},
            ],
            [
                {"type": "strong", "value": "Reported citywide supply"},
                {"type": "num", "value": "1,020 MLD"},
                {"type": "text", "value": "5 Dec 2026"},
                {"type": "badge", "value": "REPORTED"},
                {"type": "link", "value": "DT Next", "url": "https://www.dtnext.in/news/tamilnadu/current-storage-sufficient-for-city-only-until-march-cmwssb"},
            ],
            [
                {"type": "strong", "value": "City supply (separate report)"},
                {"type": "num", "value": "~1,200 MLD"},
                {"type": "text", "value": "30 Nov 2026"},
                {"type": "badge", "value": "REPORTED"},
                {"type": "link", "value": "The New Indian Express", "url": "https://www.newindianexpress.com/cities/chennai/2026/Nov/30/chennai-metro-water-preps-backup-sources-to-add-65-mld-as-veeranam-levels-dip"},
            ],
            [
                {"type": "strong", "value": "Alternate-day supply schedule"},
                {"type": "num", "value": "15 zones · reported schedule"},
                {"type": "text", "value": "10 Dec 2026"},
                {"type": "badge", "value": "REPORTED"},
                {"type": "link", "value": "DT Next", "url": "https://www.dtnext.in/news/chennai/chennai-metro-water-shifts-to-alternate-day-drinking-water-supply-across-15-zones-from-today"},
            ],
            [
                {"type": "strong", "value": "External source mobilization"},
                {"type": "num", "value": "+215 MLD planned"},
                {"type": "text", "value": "11 Dec 2026"},
                {"type": "badge", "value": "PLANNED"},
                {"type": "link", "value": "Deccan Chronicle", "url": "https://www.deccanchronicle.com/southern-states/tamil-nadu/cmwssb-to-ramp-up-water-supply-by-215-mld-from-external-sources-2012780"},
            ],
            [
                {"type": "strong", "value": "CMWSSB portal 6-lake snapshot"},
                {"type": "num", "value": "11,062.20 MCFT (83.67%)"},
                {"type": "text", "value": "18 Feb 2025"},
                {"type": "badge", "value": "HISTORICAL"},
                {"type": "link", "value": "CMWSSB Portal", "url": "https://cmwssb-dev.interlaceindia.com/cmwssb_cms_gigw/lake-level"},
            ],
            [
                {"type": "strong", "value": "TNIDB baseline source breakdown"},
                {"type": "num", "value": "1,015 MLD (1,494 MLD WTP cap)"},
                {"type": "text", "value": "1 Dec 2024"},
                {"type": "badge", "value": "REPORTED"},
                {"type": "link", "value": "TNIDB Corrigendum", "url": "https://tnidb.tn.gov.in/media/tender_documents/cntwssncbamrutgotn400mldcp40122024-25-Corrigendum_I_012.pdf"},
            ],
        ]
        render_register_card(
            "OBSERVATION REGISTER",
            "Keep the reporting context attached",
            ["Observation", "Value", "Observation Date", "Status", "Source"],
            obs_rows,
        )

        supplied_zones = _load_supplied_zone_dataset()
        if not supplied_zones.empty:
            with st.expander("Supplied dataset · 15 Chennai zone water records"):
                st.caption("User-provided CSV. Litres/day are converted to MLD (÷ 1,000,000). The file section does not establish a measurement date or full methodology; these figures are contextual and are not used as current optimizer inputs.")
                st.dataframe(supplied_zones[["Zone Name", "Ward No.", "Supply (MLD, derived)", "Usage (MLD, derived)", "Usage / supply (%)", "%age of Area with water supply network"]], width="stretch", hide_index=True)

        fc_2026, comb_df, eval_df, spot_df = _load_forecast_tables()
        with st.expander("2004–2026 Reservoir History & 2026 Outlook"):
            res_pick = st.selectbox("Highlight reservoir", ["TOTAL (4 Reservoirs)", "POONDI", "CHOLAVARAM", "REDHILLS", "CHEMBARAMBAKKAM"])
            st.plotly_chart(
                plot_reservoir_storage_3d(comb_df, fc_2026, res_pick, RESERVOIR_CAPACITY_MCFT),
                width="stretch",
                alt="Interactive 3D history and 2026 outlook for Chennai's four reservoirs and combined storage; shaded bands show forecast uncertainty",
            )
            st.caption("Drag to rotate · X is date, each Y lane is a reservoir, and Z is storage in MCFT. Shaded ribbons are forecast uncertainty; dotted lines mark capacity.")

        with st.expander("Installed Treatment Capacities (1,494 MLD) & Unresolved Data Discrepancies"):
            st.dataframe(bundle.treatment_facilities, width="stretch", hide_index=True)
            st.dataframe(bundle.discrepancies, width="stretch", hide_index=True)
            st.dataframe(spot_df, width="stretch", hide_index=True)

    # ================================================================
    # PAGE 3: ALLOCATION MODEL
    # ================================================================
    elif page == "Allocation model":
        render_page_header(
            "OPTIMISATION ENGINE",
            "Multi-sector quality-aware allocation",
            "5-stage lexicographic OR-Tools CP-SAT model enforcing source, link, critical-floor, and potable vs TTRO rules.",
        )

        ctl1, ctl2, ctl3, ctl4 = st.columns(4)
        with ctl1:
            st.selectbox("Geographic Scope", ["A", "B"], key="hq_scope", format_func=lambda s: "Scope A (GCC Core)" if s == "A" else "Scope B (Metro + Industrial)")
        with ctl2:
            st.selectbox("Residential LPCD", [75, 100, 125], key="hq_lpcd")
        with ctl3:
            st.selectbox("Equity Policy", ["fairness_aware", "efficiency_first"], key="hq_policy")
        with ctl4:
            st.checkbox("Strict Hard Critical Floors", key="hq_hard_crit")

        if cp_res.is_feasible and cp_res.fairness is not None:
            fm = cp_res.fairness
            render_kpi_cards(
                [
                    {"label": "POTABLE ALLOCATED", "value": f"{fm.potable_used_mld:,.1f}", "unit": "MLD", "sub": f"Solve time: {cp_res.runtime_sec:.3f}s", "dot_color": "#0369A1", "badge": "OPTIMAL" if cp_res.is_optimal else "FEASIBLE"},
                    {"label": "TTRO NON-POTABLE", "value": f"{fm.nonpotable_ttro_used_mld:,.1f}", "unit": "MLD", "sub": "Industrial/cooling reuse", "dot_color": "#0F766E", "badge": "ESTIMATED"},
                    {"label": "CRITICAL SHORTAGE", "value": f"{fm.total_critical_shortage_mld:,.1f}", "unit": "MLD", "sub": f"Coverage: {fm.critical_coverage_pct:.1f}%", "dot_color": "#10B981" if fm.total_critical_shortage_mld == 0 else "#DC2626", "badge": "VERIFIED"},
                ]
            )
            st.plotly_chart(plot_3d_network(problem, cp_res), width="stretch", alt="Interactive 3D allocation network showing active source flows and zone service")
            st.caption("Drag to rotate the network. Hover over a source, zone, or pipeline for its solved values.")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Sector Breakdown**")
                st.dataframe(sector_breakdown_df(problem, cp_res), width="stretch", hide_index=True)
            with c2:
                st.markdown("**Zone Breakdown**")
                st.dataframe(zone_breakdown_df(problem, cp_res), width="stretch", hide_index=True)

            with st.expander("Decision Rationale, Binding Constraints & Stage Objectives"):
                st.markdown("**What the optimizer prioritized**")
                st.write(cp_res.explanation)
                st.markdown("**Resources at or near capacity**")
                binding_df = _binding_constraint_table(cp_res.binding_constraints)
                if binding_df.empty:
                    st.success("No pipeline or source constraints reached the 98% utilization threshold.")
                else:
                    st.dataframe(binding_df, width="stretch", hide_index=True)
                objective_labels = {
                    "stage1_tier1_critical_weighted": ("Stage 1", "Protect critical hospital, essential service, and household needs", "Weighted score"),
                    "stage2_tier2_critical_weighted": ("Stage 2", "Protect critical school, commercial, and industrial needs", "Weighted score"),
                    "stage3_normal_shortage_weighted": ("Stage 3", "Reduce remaining normal-demand shortages", "Weighted score"),
                    "stage4_residential_equity_gap_pct": ("Stage 4", "Reduce residential service gaps across zones", "Percentage points"),
                    "stage5_delivery_cost_scaled": ("Stage 5", "Reduce delivery cost while respecting water quality", "Scaled cost"),
                }
                objective_rows = [
                    {"Stage": stage, "Priority": label, "Objective value": f"{cp_res.stage_objectives[key]:,.0f}", "Measure": measure}
                    for key, (stage, label, measure) in objective_labels.items()
                    if key in cp_res.stage_objectives
                ]
                if "stage4_residential_equity_gap_pct" not in cp_res.stage_objectives:
                    objective_rows.insert(3, {"Stage": "Stage 4", "Priority": "Residential fairness balancing", "Objective value": "Not applied", "Measure": "Efficiency-first policy"})
                st.markdown("**Five-stage solver objectives**")
                st.dataframe(pd.DataFrame(objective_rows), width="stretch", hide_index=True)
        else:
            st.error(f"Infeasible (`{cp_res.status}`): {cp_res.error_message}")

    elif page == "Spatial network":
        render_page_header("MODEL-LINKED NETWORK", "Trace water through the system", "Explore the active scope’s sources, synthetic feeder corridors, modelled flows, and zone service levels. Coordinates are schematic, not surveyed geography.")
        all_links = problem.active_links()
        selected_link = st.selectbox("Feeder to stress", ["All links"] + [link.link_id for link in all_links], key="hq_network_link")
        if selected_link != "All links":
            st.slider("Selected feeder capacity", 0.0, 1.0, step=0.05, key="hq_network_capacity", format="%.0f%%")
            st.caption("Capacity stress is represented through the Scenario studio’s Pipeline Disruption preset; this view shows the currently solved scenario.")
        st.plotly_chart(plot_3d_network(problem, cp_res), width="stretch", config={"displayModeBar": True}, alt="Interactive schematic 3D water network with active source flows and zone service levels")
        st.caption("Solid colored links carry optimiser flow. Dotted grey links are currently unused. Node and link hover details include data status and capacity.")
        net_a, net_b = st.columns(2)
        with net_a:
            st.markdown("**Active sources**")
            st.dataframe(pd.DataFrame([{"Source": s.source_name, "Status": s.data_status.upper(), "Available (MLD)": s.available_mld, "Used (MLD)": cp_res.source_used_mld.get(s.source_id, 0), "Quality": s.quality_class} for s in problem.active_sources()]), width="stretch", hide_index=True)
        with net_b:
            st.markdown("**Feeder capacity and flow**")
            st.dataframe(pd.DataFrame([{"Link": l.link_id, "From": l.from_node, "To": l.to_node, "Capacity (MLD)": l.capacity_mld, "Flow (MLD)": cp_res.link_flows_mld.get(l.link_id, 0), "Basis": l.data_status.upper()} for l in all_links]), width="stretch", hide_index=True)

    elif page == "Compute intelligence":
        render_page_header("MEASURED COMPUTE", "See when HydraQ recalculates", "Scenario results are cached by their complete solver inputs. This panel measures repeat calls locally; it does not estimate cloud savings or GPU usage.")
        st.caption(f"Active model: {problem.scenario_name} · Scope {problem.scope} · seed {problem.seed} · Streamlit reuses matching inputs.")
        k1, k2, k3 = st.columns(3)
        k1.metric("Actual solver executions", f"{_COMPUTE_METRICS['solve_calls']:,}")
        k2.metric("Solver time", f"{_COMPUTE_METRICS['solve_seconds']:.2f} s")
        k3.metric("Active dimensions", f"{len(problem.active_zones())} zones · {len(problem.active_sources())} sources")
        st.markdown("### Measure a repeated scenario")
        st.caption("The first run computes and stores the allocation. The second identical call should reuse that result; both timings are measured on this process.")
        if st.button("Run cache check", type="primary", disabled=st.session_state.get("hq_cache_check_running", False)):
            import time
            args = (st.session_state["hq_scenario"], st.session_state["hq_scope"], int(st.session_state["hq_lpcd"]), float(st.session_state["hq_res_scale"]), float(st.session_state["hq_desal_scale"]), float(st.session_state["hq_dem_scale"]), bool(st.session_state["hq_ext_plan"]), bool(st.session_state["hq_ttro_plan"]), st.session_state["hq_policy"], bool(st.session_state["hq_hard_crit"]), int(st.session_state["hq_seed"]))
            start = time.perf_counter(); _solve_cached(*args); cold = time.perf_counter() - start
            start = time.perf_counter(); _solve_cached(*args); warm = time.perf_counter() - start
            st.session_state["hq_cache_check"] = {"cold": cold, "warm": warm}
        check = st.session_state.get("hq_cache_check")
        if check:
            a, b = st.columns(2)
            a.metric("First call", f"{check['cold'] * 1000:.2f} ms")
            b.metric("Repeat call", f"{check['warm'] * 1000:.2f} ms")
            st.caption("The first and repeat timings are measured for identical inputs. A fast repeat indicates cached reuse.")
        if st.session_state["hq_expert_mode"]:
            st.code("Full allocation → OR-Tools CP-SAT\nSmall discrete subproblem → QUBO / QAOA\nExact validation → 2ⁿ enumeration only for bounded instances", language="text")

    # ================================================================
    # PAGE 4: SCENARIO STUDIO
    # ================================================================
    elif page == "Scenario studio":
        render_page_header(
            "RESILIENCE & STRESS TESTING",
            "Scenario studio",
            "Perturb reservoir supply, desalination, demand norms, or toggle planned contingencies against the 1,015 MLD baseline.",
        )

        s1, s2, s3 = st.columns([1.8, 1.0, 0.7])
        with s1:
            st.selectbox("Preset Scenario", list(SCENARIO_DEFINITIONS.keys()), key="hq_scenario", format_func=lambda k: SCENARIO_DEFINITIONS[k]["name"])
        with s2:
            st.selectbox("Geographic Scope", ["A", "B"], key="hq_scope", format_func=lambda s: "Scope A (GCC Core)" if s == "A" else "Scope B (Metro + Industrial)")
        with s3:
            st.write("")
            st.write("")
            st.button("Reset to Baseline", use_container_width=True, on_click=_reset_scenario_state)

        sl1, sl2, sl3, sl4, sl5 = st.columns(5)
        with sl1:
            st.slider("Reservoir Scale", 0.2, 1.5, key="hq_res_scale", step=0.05)
        with sl2:
            st.slider("Desalination Scale", 0.0, 1.5, key="hq_desal_scale", step=0.1)
        with sl3:
            st.slider("Demand Scale", 0.7, 1.5, key="hq_dem_scale", step=0.05)
        with sl4:
            st.checkbox("Planned +215 MLD Contingency", key="hq_ext_plan")
        with sl5:
            st.checkbox("Planned TTRO Expansion", key="hq_ttro_plan")

        base_prob, base_cp, _, _ = _solve_cached("baseline_reported", problem.scope, 100, 1.0, 1.0, 1.0, False, False, "fairness_aware", False, 42)

        if base_cp.fairness and cp_res.fairness:
            bf, cf = base_cp.fairness, cp_res.fairness
            reg_rows = [
                [
                    {"type": "strong", "value": f"Baseline (Scope {base_prob.scope}, 100 LPCD)"},
                    {"type": "num", "value": f"{bf.total_available_supply_mld:.1f} MLD"},
                    {"type": "num", "value": f"{bf.total_shortage_mld:.1f} MLD"},
                    {"type": "num", "value": f"{bf.critical_coverage_pct:.1f}%"},
                    {"type": "badge", "value": "REPORTED"},
                ],
                [
                    {"type": "strong", "value": problem.scenario_name},
                    {"type": "num", "value": f"{cf.total_available_supply_mld:.1f} MLD"},
                    {"type": "num", "value": f"{cf.total_shortage_mld:.1f} MLD"},
                    {"type": "num", "value": f"{cf.critical_coverage_pct:.1f}%"},
                    {"type": "badge", "value": "PLANNED" if (st.session_state["hq_ext_plan"] or st.session_state["hq_ttro_plan"]) else "ESTIMATED"},
                ],
            ]
            render_register_card(
                "BASELINE COMPARISON",
                "Compare stressed allocation against baseline",
                ["Configuration", "Supply", "Total Shortage", "Critical Coverage", "Basis"],
                reg_rows,
            )

            b_sec = sector_breakdown_df(base_prob, base_cp)[["Sector", "Service (%)"]].assign(Case="Baseline")
            a_sec = sector_breakdown_df(problem, cp_res)[["Sector", "Service (%)"]].assign(Case="Active Scenario")
            scenario_comparison = pd.concat([b_sec, a_sec], ignore_index=True)
            st.plotly_chart(
                plot_3d_grouped_bars(
                    scenario_comparison, "Sector", "Service (%)", "Case",
                    "Sector Service Coverage: Baseline vs Active Scenario",
                    colors={"Baseline": "#94A3B8", "Active Scenario": "#0F766E"},
                    value_label="Service (%)",
                ),
                width="stretch",
                alt="Baseline and active scenario service coverage by sector",
            )
            st.caption("Drag to rotate · Hover over a column to read its exact service percentage.")
        else:
            st.error("Scenario infeasible under strict hard floors; uncheck 'Strict Hard Critical Floors' on Allocation model to inspect deficit breakdown.")

    # ================================================================
    # PAGE 5: POLICY COMPARISON
    # ================================================================
    elif page == "Policy comparison":
        render_page_header(
            "EQUITY & TRADE-OFFS",
            "Fairness & policy comparison",
            "Compare Proportional and Priority-First baselines against 5-stage CP-SAT optimisation across all 6 user sectors.",
        )

        pol_rows = []
        sec_cmp_rows = []
        for lbl, r_obj, bdg in [
            ("Proportional Baseline", prop_res, "ESTIMATED"),
            ("Priority-First Heuristic", pri_res, "ESTIMATED"),
            ("OR-Tools CP-SAT Optimised", cp_res, "OPTIMAL" if cp_res.is_optimal else "FEASIBLE"),
        ]:
            rf = r_obj.fairness
            if rf is None:
                continue
            pol_rows.append(
                [
                    {"type": "strong", "value": lbl},
                    {"type": "num", "value": f"{rf.total_delivered_mld:.1f} MLD"},
                    {"type": "num", "value": f"{rf.critical_coverage_pct:.1f}%"},
                    {"type": "num", "value": f"{(rf.sector_service_ratios['hospitals'] or 0.0) * 100:.1f}%"},
                    {"type": "num", "value": f"{rf.residential_jains_index:.4f}"},
                    {"type": "badge", "value": bdg},
                ]
            )
            for sec, rat in rf.sector_service_ratios.items():
                if rat is not None:
                    sec_cmp_rows.append({"Policy": lbl, "Sector": SECTOR_LABELS.get(sec, sec.replace("_", " ").title()), "Service (%)": round(rat * 100, 1)})

        render_register_card(
            "POLICY MATRIX",
            "Sector protection and residential equity across policies",
            ["Policy", "Delivered", "Critical Coverage", "Hospitals", "Residential fairness", "Status"],
            pol_rows,
        )
        st.plotly_chart(
            plot_3d_grouped_bars(
                pd.DataFrame(sec_cmp_rows), "Sector", "Service (%)", "Policy",
                "Sector Service Coverage by Policy (%)",
                colors={
                    "Proportional Baseline": "#1675C1",
                    "Priority-First Heuristic": "#68B9E7",
                    "OR-Tools CP-SAT Optimised": "#0F766E",
                },
                value_label="Service (%)",
            ),
            width="stretch",
            alt="Service coverage by sector for proportional, priority-first, and optimized policies",
        )
        st.caption("Drag to rotate · Hover over a column to compare the exact sector service percentage.")

    # ================================================================
    # PAGE 6: QUANTUM LAB
    # ================================================================
    elif page == "Quantum lab":
        render_page_header(
            "HYBRID QUANTUM–CLASSICAL WALKTHROUGH",
            "From graph to measured solution",
            "Explore a shot-based six-qubit Max-Cut loop, then compare the city water dispatch QAOA experiment against exact enumeration and CP-SAT.",
        )

        st.markdown("### A graph cut, solved in the loop")
        st.caption("A small, reproducible p = 1 QAOA simulation makes the hybrid hand-off visible: the quantum circuit returns sampled bitstrings, and the classical optimizer turns their cut scores into new angles.")
        flow_cpu, flow_qpu, flow_data = st.columns([1, 0.16, 1.25])
        with flow_cpu, st.container(border=True):
            st.markdown("**CPU · classical optimizer**")
            st.caption("Receives cut counts → estimates the objective → updates γ and β")
        with flow_qpu:
            st.markdown("## ↔")
        with flow_data, st.container(border=True):
            st.markdown("**QPU simulator · 6 qubits**")
            st.caption("Encodes the graph → applies cost and mixer rotations → returns shot samples")

        mc1, mc2, mc3 = st.columns([1, 1, 1.2], gap="large")
        with mc1:
            st.slider("Measurement shots per round", 128, 1024, 512, step=128, key="maxcut_shots")
        with mc2:
            st.slider("Optimizer rounds", 4, 24, 12, key="maxcut_rounds")
        with mc3:
            st.number_input("Simulation seed", min_value=0, max_value=99999, value=17, key="maxcut_seed")

        run_col, note_col = st.columns([0.3, 0.7], vertical_alignment="center")
        with run_col:
            run_maxcut = st.button("Run the hybrid loop", type="primary", width="stretch", icon=":material/play_arrow:")
        with note_col:
            st.caption("Each round samples two SPSA probes and the updated circuit. Counts, not exact statevectors, guide the optimizer.")

        if run_maxcut:
            progress = st.progress(0, text="Preparing the QPU circuit…")
            status = st.status("Classical optimizer is preparing γ and β", expanded=False)

            def update_maxcut_progress(step, total, record):
                progress.progress(step / total, text=f"Round {step}/{total} · aggregated {step * int(st.session_state['maxcut_shots']):,} measured shots")
                status.update(label=f"CPU → QPU → CPU · round {step}/{total} · mean cut {record['mean_cut']:.2f}/{len(MAXCUT_EDGES)} · γ {record['gamma']:.2f} · β {record['beta']:.2f}")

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
            st.caption("Drag to rotate · orange edges cross the measured partition" if result else "Illustrative partition · drag to rotate")
            st.plotly_chart(_maxcut_graph_figure(best_index), width="stretch", config={"displayModeBar": False}, key="maxcut_graph", alt="Rotatable 3D six-node graph with cut edges highlighted in orange")
        with stats_col, st.container(border=True):
            st.markdown("**Measurement histogram**")
            if result:
                counts_by_cut = np.bincount(
                    [sum(((i >> a) & 1) != ((i >> b) & 1) for a, b in MAXCUT_EDGES) for i in range(len(result["counts"]))],
                    weights=result["counts"], minlength=len(MAXCUT_EDGES) + 1,
                )
                histogram = go.Figure(go.Bar(
                    x=list(range(len(counts_by_cut))), y=counts_by_cut,
                    marker={"color": ["#C9D7D5"] * (len(counts_by_cut) - 1) + ["#0F766E"]},
                    hovertemplate="Cut size %{x} · %{y:.0f} shots<extra></extra>",
                ))
                histogram.update_layout(height=260, margin={"l": 8, "r": 8, "t": 12, "b": 8}, paper_bgcolor="white", plot_bgcolor="white", xaxis_title="Edges cut", yaxis_title="Aggregated shots", showlegend=False)
                st.plotly_chart(histogram, width="stretch", config={"displayModeBar": False}, key="maxcut_histogram", alt="Aggregated measurement shots by cut size")
                st.metric("Best measured cut", f"{int(sum(((best_index >> a) & 1) != ((best_index >> b) & 1) for a, b in MAXCUT_EDGES))} / {len(MAXCUT_EDGES)} edges")
            else:
                st.info("Run the loop to aggregate shot counts into the measured cut distribution.", icon=":material/analytics:")

        if result:
            left, right = st.columns([1.2, 0.8], gap="large")
            with left:
                st.markdown("**Classical optimizer convergence**")
                trace = pd.DataFrame(result["trace"])
                convergence = go.Figure()
                convergence.add_trace(go.Scatter(x=trace["iteration"], y=trace["mean_cut"], mode="lines+markers", name="Sampled mean", line={"color": "#0F766E", "width": 3}))
                convergence.add_trace(go.Scatter(x=trace["iteration"], y=trace["best_cut"], mode="lines", name="Best observed", line={"color": "#D77B43", "dash": "dot", "width": 2}))
                convergence.update_layout(height=260, margin={"l": 10, "r": 10, "t": 12, "b": 8}, paper_bgcolor="white", plot_bgcolor="white", xaxis_title="Optimizer round", yaxis_title="Cut edges", legend={"orientation": "h", "y": 1.12})
                st.plotly_chart(convergence, width="stretch", config={"displayModeBar": False}, key="maxcut_convergence", alt="Sampled mean and best observed Max-Cut score as the classical optimizer updates angles")
            with right:
                st.markdown("**Angles sent to the next circuit**")
                angle1, angle2 = st.columns(2)
                angle1.metric("γ · cost", f"{result['angles'][0]:.3f}")
                angle2.metric("β · mixer", f"{result['angles'][1]:.3f}")
                st.caption(f"{result['shots']:,} circuit shots aggregated · 6 qubits · p = 1")

        st.divider()
        st.markdown("### Chennai water dispatch benchmark")
        st.caption("A separate bounded reserve-allocation QUBO, compared against exact enumeration and CP-SAT.")

        qc1, qc2, qc3, qc4 = st.columns(4)
        with qc1:
            st.slider("QAOA Depth (p)", 1, 3, key="hq_q_reps")
        with qc2:
            st.select_slider("Measurement Shots", [256, 512, 1024, 2048], key="hq_q_shots")
        with qc3:
            st.slider("Reserve Budget (MLD)", 10, 35, step=5, key="hq_q_budget")
        with qc4:
            st.number_input("Base Seed", min_value=0, max_value=99999, key="hq_seed")

        sub = build_quantum_subproblem(problem, cp_res if cp_res.is_feasible else None, potable_budget_mld=int(st.session_state["hq_q_budget"]))
        qubo = build_hydraq_qubo(sub)

        render_kpi_cards(
            [
                {"label": "TOTAL QUBITS", "value": str(qubo.num_qubits), "unit": "qubits", "sub": f"{len(sub.options)} decision + {len(qubo.slack_weights_units)} slack", "dot_color": "#6D28D9", "badge": "EXPERIMENTAL"},
                {"label": "HILBERT SPACE", "value": f"{1 << qubo.num_qubits:,}", "unit": "states", "sub": "Exhaustively verifiable", "dot_color": "#0F766E", "badge": "VERIFIED"},
                {"label": "PENALTY BOUND P", "value": f"{qubo.penalty_coeff:.1f}", "unit": "coeff", "sub": "Analytically derived", "dot_color": "#0369A1", "badge": "ESTIMATED"},
            ]
        )

        benchmark_running = st.session_state.get("hq_benchmark_future") is not None
        if st.button("Run Exact 2^n + CP-SAT + Multi-Seed QAOA Benchmark", type="primary", disabled=benchmark_running):
            st.session_state.pop("hq_quantum_cmp", None)
            st.session_state["hq_benchmark_error"] = None
            st.session_state["hq_benchmark_label"] = "Starting benchmark…"
            st.session_state["hq_benchmark_progress"] = 0.0
            events = Queue()
            st.session_state["hq_benchmark_events"] = events
            st.session_state["hq_benchmark_future"] = _benchmark_executor().submit(
                _run_dispatch_benchmark,
                qubo,
                int(st.session_state["hq_q_reps"]),
                int(st.session_state["hq_q_shots"]),
                int(st.session_state["hq_seed"]),
                events,
            )

        _render_dispatch_benchmark_progress()

        qcmp = st.session_state.get("hq_quantum_cmp")
        if qcmp is not None:
            ex, cp_sub, q_runs = qcmp["exact"], qcmp["cpsat"], qcmp["qaoa_runs"]
            q_rows = [
                [
                    {"type": "strong", "value": "Exact 2^n Enumeration"},
                    {"type": "num", "value": f"{ex['true_objective']:.2f}"},
                    {"type": "num", "value": f"{ex['total_volume_mld']} MLD"},
                    {"type": "num", "value": "100.0%"},
                    {"type": "num", "value": f"{ex['runtime_sec']:.4f}s"},
                    {"type": "badge", "value": "OPTIMAL"},
                ],
                [
                    {"type": "strong", "value": "OR-Tools CP-SAT (Subproblem)"},
                    {"type": "num", "value": f"{cp_sub['true_objective']:.2f}"},
                    {"type": "num", "value": f"{cp_sub['total_volume_mld']} MLD"},
                    {"type": "num", "value": "100.0%"},
                    {"type": "num", "value": f"{cp_sub['runtime_sec']:.4f}s"},
                    {"type": "badge", "value": "OPTIMAL"},
                ],
            ]
            for qr in q_runs:
                bf = qr.get("best_feasible")
                q_rows.append(
                    [
                        {"type": "strong", "value": f"Qiskit QAOA (seed={qr['seed']}, p={qr['reps']})"},
                        {"type": "num", "value": f"{bf['true_objective']:.2f}" if bf else "N/A"},
                        {"type": "num", "value": f"{bf['total_volume_mld']} MLD" if bf else "N/A"},
                        {"type": "num", "value": f"{qr.get('feasible_sample_fraction', 0.0) * 100:.1f}%"},
                        {"type": "num", "value": f"{qr['runtime_sec']:.2f}s"},
                        {"type": "badge", "value": "FEASIBLE" if qr["feasible"] else "WARNING"},
                    ]
                )
            render_register_card(
                "QUANTUM VS CLASSICAL BENCHMARK",
                "Equivalent 9-qubit reserve-dispatch comparison (local simulator)",
                ["Solver", "Objective", "Volume", "Feasible Mass", "Runtime", "Status"],
                q_rows,
            )

            best_q = qcmp.get("best_qaoa") or q_runs[0]
            if best_q.get("feasible") and best_q.get("best_feasible"):
                bf = best_q["best_feasible"]
                gap = abs(bf["true_objective"] - ex["true_objective"])
                st.success(
                    f"Best QAOA feasible solution (`seed={best_q['seed']}`, `bitstring={bf['bitstring']}`, "
                    f"gap to exact={gap:.2f}, feasible mass={best_q['feasible_sample_fraction']*100:.1f}%): "
                    + ", ".join(bf["selected_labels"])
                )
            c_q1, c_q2 = st.columns(2)
            if best_q.get("convergence_trace"):
                fig_c = px.line(pd.DataFrame(best_q["convergence_trace"]), x="eval", y="ising_energy", title="QAOA Variational Convergence")
                fig_c.update_layout(height=310, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
                c_q1.plotly_chart(fig_c, width="stretch")
            if best_q.get("top_samples"):
                sdf = pd.DataFrame(best_q["top_samples"])
                sdf["Feasible"] = sdf["feasible"].map({True: "Feasible", False: "Infeasible"})
                fig_s = px.bar(sdf, x="bitstring", y="probability", color="Feasible", hover_data=["qubo_energy", "volume_mld"], title="Measured Bitstring Distribution", color_discrete_map={"Feasible": "#0F766E", "Infeasible": "#DC2626"})
                fig_s.update_layout(height=310, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
                c_q2.plotly_chart(fig_s, width="stretch")

        with st.expander("Reserve Package Options & QUBO Matrix"):
            st.dataframe(pd.DataFrame([{"Var": o.var_name, "Option": o.label, "Vol (MLD)": o.volume_mld, "Priority": o.priority_value} for o in sub.options]), width="stretch", hide_index=True)
            st.plotly_chart(px.imshow(qubo.q_matrix, x=qubo.var_names, y=qubo.var_names, color_continuous_scale="RdBu_r", color_continuous_midpoint=0.0, title="QUBO Coupling Matrix Q"), width="stretch")

    # ================================================================
    # PAGE 7: ML & GIS ATLAS
    # ================================================================
    elif page == "ML & GIS atlas":
        render_page_header(
            "EMPIRICAL ML & SPATIAL DATA",
            "Trained models & Chennai GIS atlas",
            "Trained on dataset1/ (6,182 reservoir-rainfall days, 194 clean ward readings, 199 depot polygons, 5,700 real pipe segments).",
        )
        if st.button("Re-Train All dataset1 ML Models"):
            with st.spinner("Retraining reservoir forecast, ward regression, and KMeans clustering..."):
                run_full_dataset1_training(save_outputs=True)
            st.success("Saved trained models to results/trained_models/ and evaluations to results/ml_training/.")

        if (ML_RESULTS_DIR / "training_summary.json").exists():
            res_eval_df = pd.read_csv(ML_RESULTS_DIR / "reservoir_30d_model_eval.csv")
            res_pred_df = pd.read_csv(ML_RESULTS_DIR / "reservoir_30d_test_predictions.csv")
            ward_eval_df = pd.read_csv(ML_RESULTS_DIR / "ward_regression_eval.csv")
            ward_df = pd.read_csv(ML_RESULTS_DIR / "ward_clustered_predictions.csv")
            zone_gis_df = pd.read_csv(ML_RESULTS_DIR / "chennai_15zone_gis_summary.csv")
            manifest_df = pd.read_csv(ML_RESULTS_DIR / "dataset1_file_manifest.csv")

            best_res = res_eval_df[(res_eval_df["split"] == "test") & (res_eval_df["selected"] == True)].iloc[0]
            best_ward = ward_eval_df[ward_eval_df["selected"] == True].iloc[0]

            render_kpi_cards(
                [
                    {"label": "30D RESERVOIR FORECAST", "value": f"{best_res['r2']:.3f}", "unit": "R²", "sub": f"{best_res['model']} · MAE {best_res['mae']:.0f} MCFT", "dot_color": "#0369A1", "badge": "VERIFIED"},
                    {"label": "WARD MAR REGRESSION", "value": f"{best_ward['r2']:.3f}", "unit": "R²", "sub": f"{best_ward['model']} · MAE {best_ward['mae']:.2f}", "dot_color": "#0F766E", "badge": "VERIFIED"},
                    {"label": "TRANSMISSION NETWORK", "value": f"{zone_gis_df['total_pipe_km'].sum():,.0f}", "unit": "km", "sub": "5,700 KML segments (15 areas)", "dot_color": "#10B981", "badge": "OBSERVED"},
                ]
            )

            m_l, m_r = st.columns(2)
            with m_l:
                fig_pred = go.Figure()
                fig_pred.add_trace(go.Scatter(x=res_pred_df["Target_Date"], y=res_pred_df["Actual_Total_MCFT"], name="Actual Test (2019–2020)", line=dict(color="#0F172A", width=2)))
                fig_pred.add_trace(go.Scatter(x=res_pred_df["Target_Date"], y=res_pred_df["Predicted_Total_MCFT"], name=f"Predicted ({best_res['model']})", line=dict(color="#0F766E", width=2)))
                fig_pred.update_layout(title="30-Day Reservoir Forecast (Held-Out Test)", yaxis_title="Total MCFT", height=340, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
                st.plotly_chart(fig_pred, width="stretch")
            with m_r:
                ward_plot = ward_df.dropna(subset=["centroid_lat", "centroid_lon"]).copy()
                ward_plot["Cluster"] = ward_plot["cluster_id"].astype(str)
                pipe_vertices = _load_pipe_map_vertices()
                fig_map = plot_transmission_kml_map(pipe_vertices, ward_plot)
                st.plotly_chart(fig_map, width="stretch", alt="Chennai's 5,700 KML water-pipe segments overlaid with clustered ward locations")
                st.caption("The attached KML matches the transmission-network file already in this project: 5,700 pipe segments and 21,604 line vertices. The map uses those real coordinates and works without external map tiles.")

            with st.expander("ML Benchmarks, Ward Clusters & SHA-256 Deduplication Manifest"):
                st.dataframe(res_eval_df, width="stretch", hide_index=True)
                st.dataframe(ward_eval_df, width="stretch", hide_index=True)
                st.dataframe(manifest_df, width="stretch", hide_index=True)

    # ================================================================
    # PAGE 8: DATA & METHODS
    # ================================================================
    elif page == "Data & methods":
        render_page_header(
            "GOVERNANCE & EQUATIONS",
            "Data provenance & methodology",
            "Source register, water-quality compatibility rules, multi-stage CP-SAT priorities, and model limitations.",
        )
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
        render_register_card(
            "SOURCE REGISTER",
            "Traceable public records and synthetic model boundaries",
            ["Source", "Geography", "Obs Date", "Type", "Link"],
            src_rows,
        )

        st.markdown("**Water Quality Compatibility Matrix**")
        st.dataframe(
            pd.DataFrame([{"Source Quality": q, "Permitted Uses": ", ".join(u) if u else "Blocked"} for q, u in QUALITY_COMPATIBILITY_MATRIX.items()]),
            width="stretch",
            hide_index=True,
        )
        st.markdown(
            r"""
**5-Stage Lexicographic CP-SAT Formulation:**
1. Protect Tier-1 critical minimums (`hospitals`, `essential_public_services`, `residential` floor).
2. Protect Tier-2 critical minimums (`schools`, `commercial`, `industrial`).
3. Minimize normal unmet demand weighted by sector criticality.
4. Equalize residential service ratios across comparable GCC zones (`fairness_aware`).
5. Minimize delivery cost while prioritizing non-potable TTRO reuse over potable water for compatible demand.

**Quantum Honesty & Scope:** QAOA runs on a local Qiskit simulator for a bounded 9-qubit reserve-dispatch subproblem (no quantum hardware or quantum advantage claimed). HydraQ never connects to live CMWSSB telemetry or municipal infrastructure.
            """
        )


if __name__ == "__main__":
    main()
