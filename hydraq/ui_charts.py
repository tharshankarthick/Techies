"""Clean Plotly chart builders and table formatters for the HydraQ dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from hydraq.models.allocation_model import HydraQAllocationResult
from hydraq.models.water_network import HydraQProblem, SECTOR_LABELS, SECTOR_PRIORITY_ORDER


def sector_breakdown_df(problem: HydraQProblem, res: HydraQAllocationResult) -> pd.DataFrame:
    """Aggregate demand, delivered (potable + nonpotable), shortage, and critical coverage by sector."""
    rows = []
    demands = problem.active_demands()
    for sec in SECTOR_PRIORITY_ORDER:
        sec_dems = [d for d in demands if d.sector == sec]
        if not sec_dems:
            continue
        norm = sum(d.normal_demand_mld for d in sec_dems)
        crit = sum(d.critical_minimum_mld for d in sec_dems)
        pot_del = sum(res.served_potable_mld.get((d.zone_id, d.sector), 0.0) for d in sec_dems)
        npot_del = sum(res.served_nonpotable_mld.get((d.zone_id, d.sector), 0.0) for d in sec_dems)
        tot_del = pot_del + npot_del
        short = max(0.0, norm - tot_del)
        crit_cov = (100.0 * min(crit, tot_del) / crit) if crit > 1e-9 else 100.0
        rows.append(
            {
                "Sector": SECTOR_LABELS[sec],
                "Normal Demand (MLD)": round(norm, 2),
                "Critical Min (MLD)": round(crit, 2),
                "Potable Served (MLD)": round(pot_del, 2),
                "Non-Potable TTRO Served (MLD)": round(npot_del, 2),
                "Total Served (MLD)": round(tot_del, 2),
                "Shortage (MLD)": round(short, 2),
                "Service (%)": round((100.0 * tot_del / norm) if norm > 1e-9 else 100.0, 1),
                "Critical Coverage (%)": round(crit_cov, 1),
            }
        )
    return pd.DataFrame(rows)


def zone_breakdown_df(problem: HydraQProblem, res: HydraQAllocationResult) -> pd.DataFrame:
    rows = []
    demands = problem.active_demands()
    for z in problem.active_zones():
        zd = [d for d in demands if d.zone_id == z.zone_id]
        norm = sum(d.normal_demand_mld for d in zd)
        crit = sum(d.critical_minimum_mld for d in zd)
        deliv = sum(
            res.served_potable_mld.get((d.zone_id, d.sector), 0.0)
            + res.served_nonpotable_mld.get((d.zone_id, d.sector), 0.0)
            for d in zd
        )
        res_d = [d for d in zd if d.sector == "residential"]
        res_ratio = None
        if res_d and res_d[0].normal_demand_mld > 0:
            rk = (z.zone_id, "residential")
            res_ratio = 100.0 * (res.served_potable_mld.get(rk, 0.0) + res.served_nonpotable_mld.get(rk, 0.0)) / res_d[0].normal_demand_mld
        rows.append(
            {
                "Zone ID": z.zone_id,
                "Zone Name": z.zone_name,
                "Geography Type": z.geography_type,
                "Normal Demand (MLD)": round(norm, 2),
                "Critical Min (MLD)": round(crit, 2),
                "Delivered (MLD)": round(deliv, 2),
                "Shortage (MLD)": round(max(0.0, norm - deliv), 2),
                "Overall Service (%)": round((100.0 * deliv / norm) if norm > 1e-9 else 100.0, 1),
                "Residential Service (%)": f"{res_ratio:.1f}%" if res_ratio is not None else "N/A (Industrial)",
            }
        )
    return pd.DataFrame(rows)


def plot_schematic_network(problem: HydraQProblem, res: HydraQAllocationResult) -> go.Figure:
    """Schematic source-to-zone flow diagram coloring potable vs treated non-potable TTRO."""
    sources = problem.active_sources()
    zones = problem.active_zones()
    links = problem.active_links()

    pos: dict[str, tuple[float, float]] = {}
    for idx, s in enumerate(sources):
        pos[s.source_id] = (0.0, 1.0 - (idx + 0.5) / max(1, len(sources)))
    for idx, z in enumerate(zones):
        pos[z.zone_id] = (1.5, 1.0 - (idx + 0.5) / max(1, len(zones)))

    fig = go.Figure()
    for l in links:
        if l.from_node not in pos or l.to_node not in pos:
            continue
        x0, y0 = pos[l.from_node]
        x1, y1 = pos[l.to_node]
        flow = res.link_flows_mld.get(l.link_id, 0.0)
        is_ttro = l.quality_class == "treated_nonpotable"
        if flow > 1e-3:
            color = "#0D9488" if is_ttro else "#0369A1"
            width = max(2.2, min(8.5, 2.0 + 5.5 * (flow / max(1.0, l.capacity_mld))))
            dash = "solid"
        else:
            color, width, dash = "#CBD5E1", 1.2, "dot"

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hoverinfo="text",
                text=f"{l.link_id}: {l.from_node} -> {l.to_node} | Flow {flow:.1f}/{l.capacity_mld:.1f} MLD | Quality: {l.quality_class}",
                showlegend=False,
            )
        )

    pot_src = [s for s in sources if s.quality_class == "potable"]
    ttro_src = [s for s in sources if s.quality_class == "treated_nonpotable"]

    for grp_name, nodes, color, sym in [
        ("Potable Sources", pot_src, "#0369A1", "diamond"),
        ("Treated Non-Potable (TTRO)", ttro_src, "#0D9488", "diamond"),
    ]:
        if not nodes:
            continue
        fig.add_trace(
            go.Scatter(
                x=[pos[s.source_id][0] for s in nodes],
                y=[pos[s.source_id][1] for s in nodes],
                mode="markers+text",
                name=grp_name,
                marker=dict(size=18, color=color, symbol=sym, line=dict(width=2, color="white")),
                text=[f"<b>{s.source_id.replace('WS_', '')}</b> ({res.source_used_mld.get(s.source_id, 0.0):.0f}/{s.available_mld:.0f} MLD)" for s in nodes],
                textposition="middle left",
                textfont=dict(size=10, color="#0F172A"),
                hovertext=[f"<b>{s.source_name}</b><br>Available: {s.available_mld:.1f} MLD<br>Used: {res.source_used_mld.get(s.source_id, 0.0):.1f} MLD<br>Quality: {s.quality_class}<br>Status: {s.data_status}" for s in nodes],
                hoverinfo="text",
            )
        )

    z_dem_map = {z.zone_id: sum(d.normal_demand_mld for d in problem.active_demands() if d.zone_id == z.zone_id) for z in zones}
    z_del_map = {
        z.zone_id: sum(
            res.served_potable_mld.get((d.zone_id, d.sector), 0.0) + res.served_nonpotable_mld.get((d.zone_id, d.sector), 0.0)
            for d in problem.active_demands()
            if d.zone_id == z.zone_id
        )
        for z in zones
    }
    fig.add_trace(
        go.Scatter(
            x=[pos[z.zone_id][0] for z in zones],
            y=[pos[z.zone_id][1] for z in zones],
            mode="markers+text",
            name="Demand Zones",
            marker=dict(size=20, color="#1E293B", symbol="circle", line=dict(width=2, color="white")),
            text=[f"<b>{z.zone_id}</b> ({z_del_map[z.zone_id]:.0f}/{z_dem_map[z.zone_id]:.0f} MLD)" for z in zones],
            textposition="middle right",
            textfont=dict(size=10, color="#0F172A"),
            hovertext=[f"<b>{z.zone_name}</b><br>Delivered: {z_del_map[z.zone_id]:.1f} / {z_dem_map[z.zone_id]:.1f} MLD<br>Type: {z.geography_type}" for z in zones],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(text="Quality-Aware Supply-to-Zone Network (Schematic Topology)", font=dict(size=14, color="#0F172A")),
        height=390,
        margin=dict(l=140, r=140, t=44, b=16),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.6, 2.1]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.12, 1.12]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=11)),
    )
    return fig


def plot_sector_allocation_bars(sec_df: pd.DataFrame, title: str = "Sector Allocation vs Shortage (MLD)") -> go.Figure:
    melted = sec_df.melt(
        id_vars=["Sector"],
        value_vars=["Potable Served (MLD)", "Non-Potable TTRO Served (MLD)", "Shortage (MLD)"],
        var_name="Category",
        value_name="MLD",
    )
    fig = px.bar(
        melted,
        x="Sector",
        y="MLD",
        color="Category",
        barmode="stack",
        title=title,
        color_discrete_map={
            "Potable Served (MLD)": "#0369A1",
            "Non-Potable TTRO Served (MLD)": "#0D9488",
            "Shortage (MLD)": "#DC2626",
        },
    )
    fig.update_layout(height=340, margin=dict(l=12, r=12, t=42, b=12), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
    return fig
