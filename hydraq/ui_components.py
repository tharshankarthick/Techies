"""Reusable HydraQ Studio UI components matching the dark-teal sidebar + crisp card design system."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

STUDIO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #0F172A;
}

.stApp {
    background-color: #F7F9F8;
}

.block-container {
    padding-top: 1.1rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    max-width: 1380px;
}

/* Hide Deploy button chrome cleanly while keeping header height minimal */
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.2rem !important;
}

[data-testid="stAppDeployButton"] {
    display: none !important;
}

/* Dark Deep-Teal Studio Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0B2528 !important;
    border-right: 1px solid #15393D !important;
    width: 265px !important;
}

section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.15rem;
    padding-left: 0.9rem;
    padding-right: 0.9rem;
}

section[data-testid="stSidebar"] * {
    color: #CBD5E1;
}

/* Brand lockup */
.hq-brand {
    display: flex;
    align-items: center;
    gap: 0.72rem;
    padding: 0.2rem 0.35rem 1.05rem 0.35rem;
    border-bottom: 1px solid #163B3F;
    margin-bottom: 1rem;
}

.hq-brand-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: #133E42;
    border: 1px solid #1F5B60;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.hq-brand-name {
    font-size: 1.08rem;
    font-weight: 700;
    color: #F8FAFC !important;
    letter-spacing: -0.02em;
    line-height: 1.1;
}

.hq-brand-sub {
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #7FA3A6 !important;
    text-transform: uppercase;
    margin-top: 2px;
}

.hq-nav-label {
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    color: #6B8E91 !important;
    text-transform: uppercase;
    padding: 0 0.5rem;
    margin-bottom: 0.45rem;
}

/* Clean Studio Sidebar Nav Buttons (no radio circles) */
section[data-testid="stSidebar"] .stButton {
    margin-bottom: 0.12rem !important;
}

section[data-testid="stSidebar"] button {
    width: 100% !important;
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 8px !important;
    padding: 0.48rem 0.78rem !important;
    font-size: 0.86rem !important;
    box-shadow: none !important;
    transition: background 140ms ease, border-color 140ms ease !important;
}

section[data-testid="stSidebar"] button[kind="secondary"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #B4CBCD !important;
    font-weight: 500 !important;
}

section[data-testid="stSidebar"] button[kind="secondary"]:hover {
    background: rgba(255, 255, 255, 0.06) !important;
    color: #F8FAFC !important;
}

section[data-testid="stSidebar"] button[kind="primary"] {
    background: #144448 !important;
    border: 1px solid #1E5A5F !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] button[kind="primary"] p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] button[kind="secondary"] p {
    color: #B4CBCD !important;
    font-weight: 500 !important;
}

/* Sidebar environment card */
.hq-env-card {
    background: #0F3135;
    border: 1px solid #1C494E;
    border-radius: 10px;
    padding: 0.85rem 0.9rem;
    margin-top: 1.4rem;
}

.hq-env-kicker {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: #5EEAD4 !important;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}

.hq-env-title {
    font-size: 0.88rem;
    font-weight: 600;
    color: #F8FAFC !important;
    margin-bottom: 0.15rem;
}

.hq-env-sub {
    font-size: 0.74rem;
    color: #8FB1B4 !important;
}

.hq-sidebar-footer {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.85rem 0.3rem 0.2rem 0.3rem;
    margin-top: 0.75rem;
    border-top: 1px solid #163B3F;
}

.hq-avatar {
    width: 28px;
    height: 28px;
    border-radius: 999px;
    background: #144448;
    border: 1px solid #26696F;
    color: #E2E8F0 !important;
    font-size: 0.7rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
}

/* Main top breadcrumb bar */
.hq-topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 0.85rem;
    border-bottom: 1px solid #E5EAE8;
    margin-bottom: 1.25rem;
}

.hq-crumb {
    font-size: 0.83rem;
    color: #64748B;
}

.hq-crumb strong {
    color: #0F172A;
    font-weight: 600;
}

.hq-top-pills {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.hq-dataset-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    color: #065F46;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}

.hq-help-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.28rem 0.72rem;
    border-radius: 8px;
    background: #FFFFFF;
    border: 1px solid #DCE3E1;
    color: #334155;
    font-size: 0.75rem;
    font-weight: 500;
}

/* Page Title Block */
.hq-kicker {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 0.25rem;
}

.hq-h1 {
    font-size: 1.95rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #0F172A;
    margin: 0 0 0.25rem 0;
    line-height: 1.15;
}

.hq-lead {
    font-size: 0.92rem;
    color: #475569;
    margin: 0 0 1rem 0;
}

/* Soft ivory source-check strip */
.hq-notice-strip {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    background: #FFFDF5;
    border: 1px solid #EFE3BE;
    border-radius: 10px;
    padding: 0.65rem 0.95rem;
    font-size: 0.82rem;
    color: #475569;
    margin-bottom: 1.15rem;
}

.hq-notice-strip strong {
    color: #1E293B;
    font-weight: 600;
}

/* 3-col / 4-col Crisp KPI Cards */
.hq-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.95rem;
    margin-bottom: 1.15rem;
}

.hq-kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8E5;
    border-radius: 12px;
    padding: 1.05rem 1.15rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}

.hq-kpi-label {
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 0.55rem;
}

.hq-kpi-value-row {
    display: flex;
    align-items: baseline;
    gap: 0.35rem;
    margin-bottom: 0.7rem;
}

.hq-kpi-value {
    font-size: 1.85rem;
    font-weight: 700;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    line-height: 1;
}

.hq-kpi-unit {
    font-size: 0.82rem;
    font-weight: 600;
    color: #64748B;
}

.hq-kpi-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
}

.hq-kpi-sub {
    font-size: 0.76rem;
    color: #475569;
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
}

/* Status Pill Badges */
.hq-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.15rem 0.5rem;
    border-radius: 6px;
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    white-space: nowrap;
}

.hq-badge-reported { background: #EFF6FF; color: #1D4ED8; border: 1px solid #DBEAFE; }
.hq-badge-observed { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.hq-badge-estimated { background: #F0FDFA; color: #0F766E; border: 1px solid #CCFBF1; }
.hq-badge-planned { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.hq-badge-historical { background: #F1F5F9; color: #475569; border: 1px solid #E2E8F0; }
.hq-badge-synthetic { background: #F5F3FF; color: #6D28D9; border: 1px solid #DDD6FE; }
.hq-badge-optimal { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
.hq-badge-warning { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }

/* White Register / Table Card */
.hq-card {
    background: #FFFFFF;
    border: 1px solid #E2E8E5;
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}

.hq-card-heading {
    font-size: 1.05rem;
    font-weight: 600;
    color: #0F172A;
    margin: 0.15rem 0 0.85rem 0;
}

.hq-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
}

.hq-table th {
    text-align: left;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #64748B;
    padding: 0.6rem 0.75rem;
    border-bottom: 1px solid #E2E8E5;
}

.hq-table td {
    padding: 0.78rem 0.75rem;
    border-bottom: 1px solid #F1F5F9;
    color: #1E293B;
    vertical-align: middle;
}

.hq-table tr:last-child td {
    border-bottom: none;
}

.hq-table td.hq-cell-strong {
    font-weight: 600;
    color: #0F172A;
}

.hq-table td.hq-cell-num {
    font-variant-numeric: tabular-nums;
    font-weight: 500;
}

.hq-source-link {
    color: #334155 !important;
    text-decoration: none !important;
    font-weight: 500;
}

.hq-source-link:hover {
    color: #0F766E !important;
    text-decoration: underline !important;
}

code, pre { font-family: 'JetBrains Mono', monospace !important; }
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
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#5EEAD4" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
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
                <div style="font-size:0.8rem;font-weight:600;color:#F8FAFC;">HydraQ Studio</div>
                <div style="font-size:0.69rem;color:#7FA3A6;">Research prototype</div>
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
                <span class="hq-dataset-pill"><span style="color:#10B981;">●</span> {html.escape(dataset_tag)}</span>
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
              <span style="font-weight:700;color:#B45309;">ⓘ</span>
              <span><strong>{html.escape(lead)}</strong> {html.escape(message)}</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _badge_class(status: str) -> str:
    s = status.strip().lower()
    if s in {"reported"}:
        return "hq-badge-reported"
    if s in {"observed", "optimal", "verified", "feasible"}:
        return "hq-badge-optimal"
    if s in {"estimated", "experimental"}:
        return "hq-badge-estimated"
    if s in {"planned"}:
        return "hq-badge-planned"
    if s in {"historical"}:
        return "hq-badge-historical"
    if s in {"synthetic"}:
        return "hq-badge-synthetic"
    if s in {"infeasible", "shortage", "warning"}:
        return "hq-badge-warning"
    return "hq-badge-historical"


def render_kpi_cards(cards: list[dict[str, str]]) -> None:
    """Render clean white KPI cards with value, unit, dot footer, and status badge."""
    parts = ['<div class="hq-kpi-grid">']
    for c in cards:
        dot_color = c.get("dot_color", "#0F766E")
        badge = c.get("badge", "")
        badge_html = f'<span class="hq-badge {_badge_class(badge)}">{html.escape(badge)}</span>' if badge else ""
        unit_html = f'<span class="hq-kpi-unit">{html.escape(c.get("unit", ""))}</span>' if c.get("unit") else ""
        parts.append(
            _clean_html(
                f"""
                <div class="hq-kpi-card">
                  <div class="hq-kpi-label">{html.escape(c["label"])}</div>
                  <div class="hq-kpi-value-row">
                    <span class="hq-kpi-value">{html.escape(c["value"])}</span>
                    {unit_html}
                  </div>
                  <div class="hq-kpi-footer">
                    <span class="hq-kpi-sub"><span style="color:{dot_color};">●</span> {html.escape(c.get("sub", ""))}</span>
                    {badge_html}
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
                tds.append(f'<td><a class="hq-source-link" href="{url}" target="_blank">{html.escape(val)} ↗</a></td>')
            else:
                tds.append(f"<td>{html.escape(val)}</td>")
        tr_list.append(f"<tr>{''.join(tds)}</tr>")

    st.markdown(
        _clean_html(
            f"""
            <div class="hq-card">
              <div class="hq-kicker">{html.escape(kicker)}</div>
              <div class="hq-card-heading">{html.escape(heading)}</div>
              <table class="hq-table">
                <thead><tr>{th_html}</tr></thead>
                <tbody>{''.join(tr_list)}</tbody>
              </table>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
