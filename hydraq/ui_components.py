"""Reusable HydraQ Studio UI components: deep-navy sidebar, ocean-blue accents, and crisp data cards."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

STUDIO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --hq-navy-950: #061427;
    --hq-navy-900: #0A1F3A;
    --hq-navy-800: #12305A;
    --hq-ocean-700: #0B5E8E;
    --hq-ocean-600: #1572A8;
    --hq-aqua-500: #22A7C0;
    --hq-aqua-300: #7FD3E3;
    --hq-ink: #0B1B2E;
    --hq-muted: #52637A;
    --hq-line: #DCE4EC;
    --hq-bg: #F3F6F9;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: var(--hq-ink);
}

.stApp { background-color: var(--hq-bg); }

.block-container {
    padding-top: 1.1rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    max-width: 1380px;
}

header[data-testid="stHeader"] { background: transparent !important; height: 2.2rem !important; }
[data-testid="stAppDeployButton"] { display: none !important; }

h3 { color: var(--hq-ink); letter-spacing: -0.015em; font-weight: 650 !important; }

/* Deep-navy research sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--hq-navy-950) 0%, var(--hq-navy-900) 100%) !important;
    border-right: 1px solid #14294A !important;
}
section[data-testid="stSidebar"] > div:first-child { padding-top: 1.15rem; padding-left: 0.9rem; padding-right: 0.9rem; }
section[data-testid="stSidebar"] * { color: #C7D3E3; }

.hq-brand {
    display: flex; align-items: center; gap: 0.72rem;
    padding: 0.2rem 0.35rem 1.05rem 0.35rem;
    border-bottom: 1px solid #17305A; margin-bottom: 1rem;
}
.hq-brand-icon {
    width: 36px; height: 36px; border-radius: 10px;
    background: radial-gradient(circle at 30% 25%, #1B4E80 0%, #0E2C52 70%);
    border: 1px solid #23548A;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.hq-brand-name { font-size: 1.08rem; font-weight: 700; color: #F5F9FF !important; letter-spacing: -0.02em; line-height: 1.1; }
.hq-brand-sub { font-size: 0.62rem; font-weight: 600; letter-spacing: 0.08em; color: #7F9CC0 !important; text-transform: uppercase; margin-top: 2px; }
.hq-nav-label { font-size: 0.66rem; font-weight: 700; letter-spacing: 0.09em; color: #6F89AD !important; text-transform: uppercase; padding: 0 0.5rem; margin: 0.6rem 0 0.45rem 0; }

section[data-testid="stSidebar"] .stButton { margin-bottom: 0.1rem !important; }
/* Toggle tracks are dark-on-navy by default; give the off state a visible track. */
section[data-testid="stSidebar"] label:has(input[role="switch"]:not(:checked)) > span + div { background-color: rgba(199, 211, 227, 0.32) !important; }
section[data-testid="stSidebar"] button {
    width: 100% !important; justify-content: flex-start !important; text-align: left !important;
    border-radius: 8px !important; padding: 0.46rem 0.78rem !important; font-size: 0.86rem !important;
    box-shadow: none !important; min-height: 2.25rem !important;
    transition: background 140ms ease, border-color 140ms ease, color 140ms ease !important;
}
section[data-testid="stSidebar"] button > div,
section[data-testid="stSidebar"] button [data-testid="stMarkdownContainer"] { justify-content: flex-start !important; text-align: left !important; width: 100%; }
section[data-testid="stSidebar"] button[kind="secondary"] { background: transparent !important; border: 1px solid transparent !important; }
section[data-testid="stSidebar"] button[kind="secondary"]:hover { background: rgba(127, 211, 227, 0.07) !important; }
section[data-testid="stSidebar"] button[kind="secondary"]:hover p { color: #F5F9FF !important; }
section[data-testid="stSidebar"] button[kind="primary"] {
    background: rgba(34, 167, 192, 0.14) !important;
    border: 1px solid rgba(127, 211, 227, 0.32) !important;
    box-shadow: inset 3px 0 0 var(--hq-aqua-500) !important;
}
section[data-testid="stSidebar"] button[kind="primary"] p { color: #FFFFFF !important; font-weight: 600 !important; }
section[data-testid="stSidebar"] button[kind="secondary"] p { color: #B3C3D8 !important; font-weight: 500 !important; }
section[data-testid="stSidebar"] button:focus-visible { outline: 2px solid var(--hq-aqua-300) !important; outline-offset: 1px; }

.hq-env-card { background: rgba(18, 48, 90, 0.55); border: 1px solid #1D3D6A; border-radius: 10px; padding: 0.85rem 0.9rem; margin-top: 1.4rem; }
.hq-env-kicker { display: flex; align-items: center; gap: 0.4rem; font-size: 0.65rem; font-weight: 700; letter-spacing: 0.07em; color: var(--hq-aqua-300) !important; text-transform: uppercase; margin-bottom: 0.35rem; }
.hq-env-title { font-size: 0.88rem; font-weight: 600; color: #F5F9FF !important; margin-bottom: 0.15rem; }
.hq-env-sub { font-size: 0.74rem; color: #93A9C6 !important; }
.hq-sidebar-footer { display: flex; align-items: center; gap: 0.6rem; padding: 0.85rem 0.3rem 0.2rem 0.3rem; margin-top: 0.75rem; border-top: 1px solid #17305A; }
.hq-avatar { width: 28px; height: 28px; border-radius: 999px; background: #12305A; border: 1px solid #2A5A92; color: #E2ECF8 !important; font-size: 0.7rem; font-weight: 700; display: flex; align-items: center; justify-content: center; }

/* Top breadcrumb bar */
.hq-topbar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem; padding-bottom: 0.85rem; border-bottom: 1px solid var(--hq-line); margin-bottom: 1.25rem; }
.hq-crumb { font-size: 0.83rem; color: var(--hq-muted); }
.hq-crumb strong { color: var(--hq-ink); font-weight: 600; }
.hq-top-pills { display: flex; align-items: center; gap: 0.55rem; flex-wrap: wrap; }
.hq-dataset-pill { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.28rem 0.75rem; border-radius: 999px; background: #E9F5FA; border: 1px solid #BFE3EE; color: #0B4A6E; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.03em; }
.hq-help-pill { display: inline-flex; align-items: center; padding: 0.28rem 0.72rem; border-radius: 8px; background: #FFFFFF; border: 1px solid var(--hq-line); color: #33475E; font-size: 0.75rem; font-weight: 500; }

/* Page title block */
.hq-kicker { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--hq-ocean-600); margin-bottom: 0.25rem; }
.hq-h1 { font-size: 1.95rem; font-weight: 700; letter-spacing: -0.025em; color: var(--hq-ink); margin: 0 0 0.3rem 0; line-height: 1.15; }
.hq-lead { font-size: 0.94rem; color: #3E526B; margin: 0 0 1.1rem 0; max-width: 72ch; line-height: 1.5; }

.hq-notice-strip { display: flex; align-items: flex-start; gap: 0.6rem; background: #FFFFFF; border: 1px solid var(--hq-line); border-left: 3px solid var(--hq-aqua-500); border-radius: 10px; padding: 0.7rem 0.95rem; font-size: 0.85rem; color: #33475E; margin-bottom: 1.1rem; line-height: 1.5; }
.hq-notice-strip strong { color: var(--hq-ink); font-weight: 600; }

/* KPI cards */
.hq-kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.95rem; margin-bottom: 1.15rem; }
.hq-kpi-card { background: #FFFFFF; border: 1px solid var(--hq-line); border-radius: 12px; padding: 1.05rem 1.15rem; box-shadow: 0 1px 2px rgba(11, 27, 46, 0.04); position: relative; overflow: hidden; animation: hq-rise 360ms ease-out both; }
.hq-kpi-card::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: linear-gradient(90deg, var(--hq-ocean-700), var(--hq-aqua-500)); opacity: 0.85; }
.hq-kpi-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.4rem; margin-bottom: 0.55rem; }
.hq-kpi-label { font-size: 0.69rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; color: var(--hq-muted); line-height: 1.35; }
.hq-kpi-value-row { display: flex; align-items: baseline; gap: 0.35rem; margin-bottom: 0.7rem; }
.hq-kpi-value { font-size: 1.85rem; font-weight: 700; color: var(--hq-ink); font-variant-numeric: tabular-nums; letter-spacing: -0.02em; line-height: 1; }
.hq-kpi-unit { font-size: 0.82rem; font-weight: 600; color: var(--hq-muted); }
.hq-kpi-footer { display: flex; justify-content: space-between; align-items: flex-end; gap: 0.5rem; }
.hq-kpi-sub { font-size: 0.76rem; color: #3E526B; display: inline-flex; align-items: flex-start; gap: 0.35rem; line-height: 1.4; }

@keyframes hq-rise { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { .hq-kpi-card { animation: none; } }

/* Status badges (text always carries the meaning; colour only reinforces it) */
.hq-badge { display: inline-flex; align-items: center; padding: 0.15rem 0.5rem; border-radius: 6px; font-size: 0.66rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; white-space: nowrap; }
.hq-badge-reported { background: #EAF2FB; color: #1D4E89; border: 1px solid #CFE0F3; }
.hq-badge-observed { background: #E8F6EF; color: #146C43; border: 1px solid #BFE6D2; }
.hq-badge-estimated { background: #E7F6F9; color: #0B6477; border: 1px solid #BEE6EE; }
.hq-badge-planned { background: #FFF6E5; color: #8A5300; border: 1px solid #F6DCA8; }
.hq-badge-historical { background: #EEF2F6; color: #44556B; border: 1px solid #DCE3EA; }
.hq-badge-synthetic { background: #F1EEFA; color: #5B3FA8; border: 1px solid #DCD3F2; }
.hq-badge-simulated { background: #F1EEFA; color: #5B3FA8; border: 1px solid #DCD3F2; }
.hq-badge-optimal { background: #E8F6EF; color: #146C43; border: 1px solid #BFE6D2; }
.hq-badge-warning { background: #FDECEE; color: #A3192E; border: 1px solid #F5C6CD; }

/* Register / table card */
.hq-card { background: #FFFFFF; border: 1px solid var(--hq-line); border-radius: 12px; padding: 1.15rem 1.25rem; margin-bottom: 1.15rem; box-shadow: 0 1px 2px rgba(11, 27, 46, 0.04); }
.hq-card-heading { font-size: 1.05rem; font-weight: 600; color: var(--hq-ink); margin: 0.15rem 0 0.85rem 0; }
.hq-table-wrap { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }
.hq-table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
.hq-table th { text-align: left; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--hq-muted); padding: 0.6rem 0.75rem; border-bottom: 1px solid var(--hq-line); white-space: nowrap; }
.hq-table td { padding: 0.72rem 0.75rem; border-bottom: 1px solid #EEF2F6; color: #1B2B40; vertical-align: middle; }
.hq-table tr:last-child td { border-bottom: none; }
.hq-table tbody tr:hover td { background: #F7FAFC; }
.hq-table td.hq-cell-strong { font-weight: 600; color: var(--hq-ink); }
.hq-table td.hq-cell-num { font-variant-numeric: tabular-nums; font-weight: 500; white-space: nowrap; }
.hq-source-link { color: var(--hq-ocean-700) !important; text-decoration: none !important; font-weight: 500; }
.hq-source-link:hover { text-decoration: underline !important; }

/* Streamlit element polish */
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid var(--hq-line); border-radius: 12px; padding: 0.8rem 1rem; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; color: var(--hq-ink); }
[data-testid="stExpander"] details { background: #FFFFFF; border-radius: 10px; border-color: var(--hq-line) !important; }
[data-testid="stPlotlyChart"] { background: #FFFFFF; border: 1px solid var(--hq-line); border-radius: 12px; padding: 0.35rem 0.35rem 0.1rem 0.35rem; }
.stTabs [data-baseweb="tab-list"] { gap: 0.25rem; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }

code, pre { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }

/* Tablet and phone widths */
@media (max-width: 900px) {
    .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
    .hq-h1 { font-size: 1.55rem; }
    .hq-kpi-value { font-size: 1.55rem; }
    .hq-card { padding: 0.95rem 0.9rem; }
}
@media (max-width: 560px) {
    .hq-kpi-grid { grid-template-columns: 1fr 1fr; gap: 0.6rem; }
    .hq-kpi-card { padding: 0.8rem 0.85rem; }
    .hq-kpi-head { flex-direction: column; }
    .hq-top-pills .hq-help-pill { display: none; }
}
</style>
"""


def _clean_html(markup: str) -> str:
    """Collapse leading indentation and blank lines so CommonMark never turns HTML into code blocks."""
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


def inject_studio_css() -> None:
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    st.markdown(
        _clean_html(
            """
            <div class="hq-brand">
              <div class="hq-brand-icon">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#7FD3E3" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"/>
                </svg>
              </div>
              <div>
                <div class="hq-brand-name">hydraq</div>
                <div class="hq-brand-sub">WATER ALLOCATION STUDIO</div>
              </div>
            </div>
            <div class="hq-nav-label">WORKSPACE</div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_sidebar_footer(scope_label: str, scope_sub: str) -> None:
    st.markdown(
        _clean_html(
            f"""
            <div class="hq-env-card">
              <div class="hq-env-kicker"><span>●</span> DEMO ENVIRONMENT</div>
              <div class="hq-env-title">{html.escape(scope_label)}</div>
              <div class="hq-env-sub">{html.escape(scope_sub)}</div>
            </div>
            <div class="hq-sidebar-footer">
              <div class="hq-avatar">HQ</div>
              <div>
                <div style="font-size:0.8rem;font-weight:600;color:#F5F9FF;">HydraQ Studio</div>
                <div style="font-size:0.69rem;color:#7F9CC0;">Research prototype</div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_topbar(page_title: str, dataset_tag: str = "DEMO DATASET · 13 Dec 2026") -> None:
    st.markdown(
        _clean_html(
            f"""
            <div class="hq-topbar">
              <div class="hq-crumb">Workspace &nbsp;/&nbsp; <strong>{html.escape(page_title)}</strong></div>
              <div class="hq-top-pills">
                <span class="hq-dataset-pill"><span style="color:#22A7C0;">●</span> {html.escape(dataset_tag)}</span>
                <span class="hq-help-pill">? Research Prototype</span>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        _clean_html(
            f"""
            <div class="hq-kicker">{html.escape(kicker)}</div>
            <h1 class="hq-h1">{html.escape(title)}</h1>
            <p class="hq-lead">{html.escape(subtitle)}</p>
            """
        ),
        unsafe_allow_html=True,
    )


def render_notice_strip(lead: str, message: str) -> None:
    st.markdown(
        _clean_html(
            f"""
            <div class="hq-notice-strip">
              <span style="font-weight:700;color:#0B5E8E;">ⓘ</span>
              <span><strong>{html.escape(lead)}</strong> {html.escape(message)}</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _badge_class(status: str) -> str:
    s = status.strip().lower()
    if s in {"reported", "evaluated"}:
        return "hq-badge-reported"
    if s in {"observed", "optimal", "verified", "feasible", "supplied kml"}:
        return "hq-badge-optimal"
    if s in {"estimated", "experimental", "modelled", "scenario"}:
        return "hq-badge-estimated"
    if s in {"planned"}:
        return "hq-badge-planned"
    if s in {"historical"}:
        return "hq-badge-historical"
    if s in {"synthetic"}:
        return "hq-badge-synthetic"
    if s in {"simulated"}:
        return "hq-badge-simulated"
    if s in {"infeasible", "shortage", "warning"}:
        return "hq-badge-warning"
    return "hq-badge-historical"


def render_kpi_cards(cards: list[dict[str, str]]) -> None:
    """Render clean white KPI cards with value, unit, dot footer, and status badge."""
    parts = ['<div class="hq-kpi-grid">']
    for c in cards:
        dot_color = c.get("dot_color", "#1572A8")
        badge = c.get("badge", "")
        badge_html = f'<span class="hq-badge {_badge_class(badge)}">{html.escape(badge)}</span>' if badge else ""
        unit_html = f'<span class="hq-kpi-unit">{html.escape(c.get("unit", ""))}</span>' if c.get("unit") else ""
        parts.append(
            _clean_html(
                f"""
                <div class="hq-kpi-card">
                  <div class="hq-kpi-head">
                    <div class="hq-kpi-label">{html.escape(c["label"])}</div>
                    {badge_html}
                  </div>
                  <div class="hq-kpi-value-row">
                    <span class="hq-kpi-value">{html.escape(c["value"])}</span>
                    {unit_html}
                  </div>
                  <div class="hq-kpi-footer">
                    <span class="hq-kpi-sub"><span style="color:{dot_color};" aria-hidden="true">●</span> {html.escape(c.get("sub", ""))}</span>
                  </div>
                </div>
                """
            )
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_register_card(kicker: str, heading: str, headers: list[str], rows: list[list[dict[str, Any]]]) -> None:
    """Render a crisp white table card matching the Observation Register layout."""
    th_html = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tr_list: list[str] = []
    for row in rows:
        tds: list[str] = []
        for cell in row:
            ctype = cell.get("type", "text")
            val = str(cell.get("value", ""))
            if ctype == "strong":
                tds.append(f'<td class="hq-cell-strong">{html.escape(val)}</td>')
            elif ctype == "num":
                tds.append(f'<td class="hq-cell-num">{html.escape(val)}</td>')
            elif ctype == "badge":
                tds.append(f'<td><span class="hq-badge {_badge_class(val)}">{html.escape(val)}</span></td>')
            elif ctype == "link":
                url = html.escape(str(cell.get("url", "#")), quote=True)
                tds.append(f'<td><a class="hq-source-link" href="{url}" target="_blank" rel="noopener noreferrer">{html.escape(val)} ↗</a></td>')
            else:
                tds.append(f"<td>{html.escape(val)}</td>")
        tr_list.append(f"<tr>{''.join(tds)}</tr>")

    st.markdown(
        _clean_html(
            f"""
            <div class="hq-card">
              <div class="hq-kicker">{html.escape(kicker)}</div>
              <div class="hq-card-heading">{html.escape(heading)}</div>
              <div class="hq-table-wrap"><table class="hq-table">
                <thead><tr>{th_html}</tr></thead>
                <tbody>{''.join(tr_list)}</tbody>
              </table></div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
