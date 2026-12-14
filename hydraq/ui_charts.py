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


def plot_3d_network(problem: HydraQProblem, res: HydraQAllocationResult) -> go.Figure:
    """Show the active model topology and solved flows in schematic 3D coordinates."""
    sources, zones = problem.active_sources(), problem.active_zones()
    positions: dict[str, tuple[float, float, float]] = {}
    for index, source in enumerate(sources):
        positions[source.source_id] = (-1.3, (index - (len(sources) - 1) / 2) * 0.58, 0.55 if source.quality_class == "treated_nonpotable" else 0.0)
    for index, zone in enumerate(zones):
        positions[zone.zone_id] = (1.3, (index - (len(zones) - 1) / 2) * 0.58, (index % 2) * 0.45)

    fig = go.Figure()
    for link in problem.active_links():
        if link.from_node not in positions or link.to_node not in positions:
            continue
        start, end = positions[link.from_node], positions[link.to_node]
        flow = res.link_flows_mld.get(link.link_id, 0.0)
        active = flow > 1e-3
        fig.add_trace(go.Scatter3d(
            x=[start[0], end[0]], y=[start[1], end[1]], z=[start[2], end[2]],
            mode="lines", name=link.link_id, showlegend=False,
            line={"color": "#0F766E" if link.quality_class == "treated_nonpotable" else ("#2875A6" if active else "#CBD5D5"), "width": 5 if active else 2, "dash": "solid" if active else "dot"},
            text=f"{link.link_id} · {flow:.1f}/{link.capacity_mld:.1f} MLD · {link.quality_class} · {link.data_status}",
            hovertemplate="%{text}<extra></extra>",
        ))

    fig.add_trace(go.Scatter3d(
        x=[positions[source.source_id][0] for source in sources], y=[positions[source.source_id][1] for source in sources], z=[positions[source.source_id][2] for source in sources],
        mode="markers+text", name="Sources", text=[source.source_name for source in sources], textposition="middle left",
        customdata=[[source.source_id, source.data_status, res.source_used_mld.get(source.source_id, 0.0), source.available_mld, source.quality_class] for source in sources],
        marker={"size": 9, "color": ["#0F766E" if source.quality_class == "treated_nonpotable" else "#2875A6" for source in sources], "line": {"color": "white", "width": 1}},
        hovertemplate="%{text}<br>%{customdata[0]} · %{customdata[1]}<br>Used %{customdata[2]:.1f} / %{customdata[3]:.1f} MLD<br>%{customdata[4]}<extra></extra>",
    ))
    zone_service = {row["Zone ID"]: row["Overall Service (%)"] for row in zone_breakdown_df(problem, res).to_dict("records")}
    fig.add_trace(go.Scatter3d(
        x=[positions[zone.zone_id][0] for zone in zones], y=[positions[zone.zone_id][1] for zone in zones], z=[positions[zone.zone_id][2] for zone in zones],
        mode="markers+text", name="Demand zones", text=[zone.zone_name for zone in zones], textposition="middle right",
        customdata=[[zone.zone_id, zone.data_status, zone_service.get(zone.zone_id, 0.0)] for zone in zones],
        marker={"size": 10, "color": [zone_service.get(zone.zone_id, 0.0) for zone in zones], "colorscale": [[0, "#D87957"], [1, "#0F766E"]], "cmin": 0, "cmax": 100, "colorbar": {"title": "Service %", "len": 0.55}, "line": {"color": "white", "width": 1}},
        hovertemplate="%{text}<br>%{customdata[0]} · %{customdata[1]}<br>Service %{customdata[2]:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        height=560, margin={"l": 0, "r": 10, "t": 18, "b": 0}, paper_bgcolor="white",
        legend={"orientation": "h", "y": 1.04},
        scene={"xaxis": {"visible": False}, "yaxis": {"visible": False}, "zaxis": {"visible": False}, "aspectmode": "manual", "aspectratio": {"x": 1.4, "y": 1.35, "z": 0.72}, "camera": {"eye": {"x": 1.7, "y": 1.7, "z": 1.1}}},
    )
    return fig


def plot_3d_grouped_bars(
    df: pd.DataFrame,
    category_col: str,
    value_col: str,
    series_col: str,
    title: str,
    colors: dict[str, str] | None = None,
    value_label: str = "Value",
) -> go.Figure:
    """Render a compact, rotatable 3D comparison using values from a tidy dataframe."""
    colors = colors or {}
    categories = list(dict.fromkeys(df[category_col].dropna().astype(str)))
    series = list(dict.fromkeys(df[series_col].dropna().astype(str)))
    fig = go.Figure()
    if not categories or not series:
        fig.update_layout(title=title, height=460)
        return fig

    bar_width, bar_depth = 0.29, 0.24
    max_value = max(0.0, float(pd.to_numeric(df[value_col], errors="coerce").fillna(0).max()))
    for group_index, name in enumerate(series):
        color = colors.get(name, px.colors.qualitative.Safe[group_index % len(px.colors.qualitative.Safe)])
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode="markers", name=name,
            marker={"size": 8, "color": color}, hoverinfo="skip",
        ))
        rows = df[df[series_col].astype(str) == name]
        for row in rows.to_dict("records"):
            category = str(row[category_col])
            if category not in categories:
                continue
            try:
                value = max(0.0, float(row[value_col]))
            except (TypeError, ValueError):
                continue
            category_index = categories.index(category)
            group_offset = (group_index - (len(series) - 1) / 2) * 0.34
            x_center, y_center = category_index + group_offset, group_index * 0.38
            x0, x1 = x_center - bar_width / 2, x_center + bar_width / 2
            y0, y1 = y_center - bar_depth / 2, y_center + bar_depth / 2
            # A 12-triangle mesh gives each comparison a solid, shaded 3D column.
            vertices = [
                (x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0),
                (x0, y0, value), (x1, y0, value), (x1, y1, value), (x0, y1, value),
            ]
            faces = [(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
                     (3, 0, 4), (3, 4, 7), (4, 5, 6), (4, 6, 7), (0, 2, 1), (0, 3, 2)]
            fig.add_trace(go.Mesh3d(
                x=[v[0] for v in vertices], y=[v[1] for v in vertices], z=[v[2] for v in vertices],
                i=[f[0] for f in faces], j=[f[1] for f in faces], k=[f[2] for f in faces],
                color=color, opacity=0.92, flatshading=True, hoverinfo="skip", showlegend=False,
                lighting={"ambient": 0.62, "diffuse": 0.78, "specular": 0.24, "roughness": 0.55},
            ))
            fig.add_trace(go.Scatter3d(
                x=[x_center], y=[y_center], z=[value], mode="markers", showlegend=False,
                marker={"size": 4, "color": color, "line": {"color": "white", "width": 1}},
                customdata=[[category, name, value]],
                hovertemplate=f"%{{customdata[0]}}<br>%{{customdata[1]}}<br>{value_label}: %{{customdata[2]:,.1f}}<extra></extra>",
            ))

    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left", "font": {"size": 17}},
        height=470, margin={"l": 8, "r": 10, "t": 54, "b": 8},
        paper_bgcolor="white", plot_bgcolor="white",
        legend={"orientation": "h", "y": 1.03, "x": 1, "xanchor": "right"},
        scene={
            "xaxis": {"title": "", "tickmode": "array", "tickvals": list(range(len(categories))), "ticktext": categories,
                      "range": [-0.7, len(categories) - 0.3], "showbackground": False, "gridcolor": "#DCE5E8", "zerolinecolor": "#CBD5E1"},
            "yaxis": {"title": "", "showticklabels": False, "showbackground": False, "gridcolor": "#EDF2F4", "zeroline": False},
            "zaxis": {"title": value_label, "rangemode": "tozero", "range": [0, max_value * 1.18 if max_value else 1],
                      "showbackground": False, "gridcolor": "#DCE5E8", "zerolinecolor": "#CBD5E1"},
            "aspectmode": "manual", "aspectratio": {"x": 1.8, "y": 0.85, "z": 0.9},
            "camera": {"eye": {"x": 1.65, "y": 1.65, "z": 1.2}},
        },
    )
    return fig


def plot_sector_allocation_bars(sec_df: pd.DataFrame, title: str = "Sector Allocation vs Shortage (MLD)") -> go.Figure:
    melted = sec_df.melt(
        id_vars=["Sector"],
        value_vars=["Potable Served (MLD)", "Non-Potable TTRO Served (MLD)", "Shortage (MLD)"],
        var_name="Category",
        value_name="MLD",
    )
    return plot_3d_grouped_bars(
        melted, "Sector", "MLD", "Category", title,
        colors={
            "Potable Served (MLD)": "#0369A1",
            "Non-Potable TTRO Served (MLD)": "#0D9488",
            "Shortage (MLD)": "#DC2626",
        },
        value_label="MLD",
    )
