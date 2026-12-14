"""Plotly chart builders and table formatters for the HydraQ dashboard.

2D is the default for comparisons, trends and matrices. 3D is kept for the network
topology and the reservoir-by-time view, where the third axis carries real data.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import plotly.graph_objects as go

from hydraq.models.allocation_model import HydraQAllocationResult
from hydraq.models.water_network import HydraQProblem, SECTOR_LABELS, SECTOR_PRIORITY_ORDER

COLORS = {
    "ink": "#0B1B2E", "muted": "#52637A", "grid": "#E3E9EF", "axis": "#C9D4DF",
    "potable": "#1572A8", "reuse": "#2A9D8F", "shortage": "#D1495B",
    "unused_potable": "#A9C2D8", "unused_reuse": "#A6D3CC",
    "accent": "#22A7C0", "highlight": "#E39B19", "baseline": "#9AA9B8", "deep": "#0B5E8E",
}
RESERVOIR_COLORS = {"POONDI": "#1572A8", "CHOLAVARAM": "#2A9D8F", "REDHILLS": "#7A5CC0", "CHEMBARAMBAKKAM": "#D9822B", "TOTAL": "#0B1B2E"}
FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"


def style_figure(fig: go.Figure, title: str | None = None, height: int | None = None) -> go.Figure:
    """Apply HydraQ typography, hover labels and gridlines; explicit layout survives Streamlit's theme."""
    fig.update_layout(
        font={"family": FONT, "color": COLORS["ink"], "size": 12},
        paper_bgcolor="white", plot_bgcolor="white",
        hoverlabel={"bgcolor": "white", "bordercolor": COLORS["axis"], "font": {"family": FONT, "color": COLORS["ink"], "size": 12}},
    )
    if title is not None:
        # Title pinned to the top edge so a top legend can sit between it and the plot.
        fig.update_layout(title={"text": title, "x": 0.01, "xanchor": "left", "y": 1.0, "yanchor": "top", "yref": "container", "pad": {"t": 12}, "font": {"size": 15, "color": COLORS["ink"]}})
    if height is not None:
        fig.update_layout(height=height)
    axis_style = {"gridcolor": COLORS["grid"], "linecolor": COLORS["axis"], "zerolinecolor": COLORS["axis"], "tickfont": {"color": COLORS["muted"]}}
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def node_label(node_id: str) -> str:
    """Readable short label for a model node id such as WS_TTRO_KOYAMBEDU or Z_PERI_GCC."""
    label = node_id.removeprefix("WS_").removeprefix("Z_").replace("_", " ").title()
    for raw, nice in (("Ttro", "TTRO"), ("Gcc", "GCC"), ("Ind ", "Industrial "), ("Desal", "Desalination"), (" Ext", " External"), ("Sriper", "Sriperumbudur")):
        label = label.replace(raw, nice)
    return label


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
                "Residential Service (%)": round(res_ratio, 1) if res_ratio is not None else None,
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


def plot_3d_network(problem: HydraQProblem, res: HydraQAllocationResult, highlight_link: str | None = None) -> go.Figure:
    """Rotatable schematic of the active model: sources (left), demand zones (right), solved link flows."""
    sources, zones = problem.active_sources(), problem.active_zones()
    positions: dict[str, tuple[float, float, float]] = {}
    for index, source in enumerate(sources):
        y = 2.5 - 5.0 * index / max(1, len(sources) - 1)
        positions[source.source_id] = (-2.2, y, 0.55 if source.quality_class == "treated_nonpotable" else 0.0)
    for index, zone in enumerate(zones):
        y = 2.5 - 5.0 * index / max(1, len(zones) - 1)
        positions[zone.zone_id] = (2.2, y, (index % 2) * 0.35)

    links = [link for link in problem.active_links() if link.from_node in positions and link.to_node in positions]
    max_flow = max([res.link_flows_mld.get(link.link_id, 0.0) for link in links] + [1.0])
    fig = go.Figure()
    shown: set[str] = set()
    mids = {"x": [], "y": [], "z": [], "custom": [], "color": []}
    for link in links:
        start, end = positions[link.from_node], positions[link.to_node]
        flow = res.link_flows_mld.get(link.link_id, 0.0)
        reuse = link.quality_class == "treated_nonpotable"
        if link.link_id == highlight_link:
            group, color, width, dash = "Selected feeder", COLORS["highlight"], 4 + 9 * flow / max_flow + 3, "solid"
        elif flow > 1e-3:
            group = "Reused water (TTRO) flow" if reuse else "Potable flow"
            color, width, dash = (COLORS["reuse"] if reuse else COLORS["potable"]), 3 + 9 * flow / max_flow, "solid"
        else:
            group, color, width, dash = "Unused link (dotted)", COLORS["unused_reuse" if reuse else "unused_potable"], 2, "dot"
        fig.add_trace(go.Scatter3d(
            x=[start[0], end[0]], y=[start[1], end[1]], z=[start[2], end[2]], mode="lines",
            name=group, legendgroup=group, showlegend=group not in shown, hoverinfo="skip",
            line={"color": color, "width": width, "dash": dash},
        ))
        shown.add(group)
        utilization = 100 * flow / link.capacity_mld if link.capacity_mld else 0.0
        mids["x"].append((start[0] + end[0]) / 2)
        mids["y"].append((start[1] + end[1]) / 2)
        mids["z"].append((start[2] + end[2]) / 2)
        mids["color"].append(color)
        mids["custom"].append([link.link_id, node_label(link.from_node), node_label(link.to_node), flow, link.capacity_mld, utilization,
                               "reused non-potable (TTRO)" if reuse else "potable", link.data_status])
    # Link midpoints carry the hover so a reader does not have to hit a thin 3D line exactly.
    fig.add_trace(go.Scatter3d(
        x=mids["x"], y=mids["y"], z=mids["z"], mode="markers", showlegend=False, name="Links",
        marker={"size": 3, "color": mids["color"], "opacity": 0.9}, customdata=mids["custom"],
        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]} → %{customdata[2]}<br>Flow %{customdata[3]:,.1f} of %{customdata[4]:,.1f} MLD (%{customdata[5]:.0f}% used)<br>Water quality: %{customdata[6]}<br>Data basis: %{customdata[7]}<extra></extra>",
    ))

    fig.add_trace(go.Scatter3d(
        x=[positions[s.source_id][0] for s in sources], y=[positions[s.source_id][1] for s in sources], z=[positions[s.source_id][2] for s in sources],
        mode="markers+text", name="Water sources (◆)", text=[node_label(s.source_id) for s in sources], textposition="middle left",
        textfont={"size": 11, "color": COLORS["ink"]},
        customdata=[[s.source_name, s.data_status, res.source_used_mld.get(s.source_id, 0.0), s.available_mld,
                     "reused non-potable (TTRO)" if s.quality_class == "treated_nonpotable" else s.quality_class] for s in sources],
        marker={"size": 8, "symbol": "diamond", "color": [COLORS["reuse"] if s.quality_class == "treated_nonpotable" else COLORS["potable"] for s in sources], "line": {"color": "white", "width": 1}},
        hovertemplate="<b>%{customdata[0]}</b><br>Used %{customdata[2]:,.1f} of %{customdata[3]:,.1f} MLD available<br>Quality: %{customdata[4]} · basis: %{customdata[1]}<extra></extra>",
    ))
    zone_rows = {row["Zone ID"]: row for row in zone_breakdown_df(problem, res).to_dict("records")}
    service = [zone_rows[z.zone_id]["Overall Service (%)"] for z in zones]
    fig.add_trace(go.Scatter3d(
        x=[positions[z.zone_id][0] for z in zones], y=[positions[z.zone_id][1] for z in zones], z=[positions[z.zone_id][2] for z in zones],
        mode="markers+text", name="Demand zones (●)", text=[f"{node_label(z.zone_id)} · {v:.0f}%" for z, v in zip(zones, service)], textposition="middle right",
        textfont={"size": 11, "color": COLORS["ink"]},
        customdata=[[z.zone_name, z.data_status, zone_rows[z.zone_id]["Delivered (MLD)"], zone_rows[z.zone_id]["Normal Demand (MLD)"], v] for z, v in zip(zones, service)],
        marker={"size": 10, "color": service, "cmin": 50, "cmax": 100,
                "colorscale": [[0, COLORS["shortage"]], [0.6, "#9CC3DB"], [1, COLORS["deep"]]],
                "colorbar": {"title": {"text": "Zone service", "side": "right"}, "len": 0.55, "thickness": 12, "x": 0.9, "xanchor": "left", "y": 0.5,
                             "tickvals": [50, 75, 100], "ticktext": ["≤50%", "75%", "100%"]},
                "line": {"color": "white", "width": 1}},
        hovertemplate="<b>%{customdata[0]}</b><br>Delivered %{customdata[2]:,.1f} of %{customdata[3]:,.1f} MLD (%{customdata[4]:.1f}% served)<br>Basis: %{customdata[1]}<extra></extra>",
    ))
    style_figure(fig, height=560)
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 10, "b": 40}, uirevision="hydraq-network",
        legend={"orientation": "h", "y": 0.0, "yanchor": "top", "x": 0.0, "font": {"size": 11}},
        # Orthographic camera: no perspective squeeze, so far-side zone labels do not collide; own band for the colour bar.
        scene={"domain": {"x": [0.0, 0.88], "y": [0.0, 1.0]},
               "xaxis": {"visible": False, "range": [-4.4, 4.4]}, "yaxis": {"visible": False}, "zaxis": {"visible": False},
               "aspectmode": "manual", "aspectratio": {"x": 1.7, "y": 1.25, "z": 0.45}, "dragmode": "orbit",
               "camera": {"eye": {"x": 0.0, "y": -1.15, "z": 2.1}, "projection": {"type": "orthographic"}}},
    )
    return fig


def plot_flow_sankey(problem: HydraQProblem, res: HydraQAllocationResult, highlight_link: str | None = None) -> go.Figure:
    """2D source-to-zone flow view of the solved allocation; widths are solved MLD."""
    sources, zones = problem.active_sources(), problem.active_zones()
    zone_rows = {row["Zone ID"]: row for row in zone_breakdown_df(problem, res).to_dict("records")}
    flows = [(link, res.link_flows_mld.get(link.link_id, 0.0)) for link in problem.active_links()]
    flows = [(link, flow) for link, flow in flows if flow > 1e-3]
    used_nodes = {link.from_node for link, _ in flows} | {link.to_node for link, _ in flows}
    nodes = [s for s in sources if s.source_id in used_nodes] + [z for z in zones if z.zone_id in used_nodes]
    index = {getattr(n, "source_id", None) or n.zone_id: i for i, n in enumerate(nodes)}
    labels, colors, custom = [], [], []
    for node in nodes:
        if hasattr(node, "source_id"):
            used = res.source_used_mld.get(node.source_id, 0.0)
            labels.append(node_label(node.source_id))
            reuse = node.quality_class == "treated_nonpotable"
            colors.append(COLORS["reuse"] if reuse else COLORS["potable"])
            custom.append(f"{node.source_name}<br>Used {used:,.1f} of {node.available_mld:,.1f} MLD · {'reused non-potable' if reuse else 'potable'} · {node.data_status}")
        else:
            row = zone_rows[node.zone_id]
            labels.append(f"{node_label(node.zone_id)} · {row['Overall Service (%)']:.0f}%")
            colors.append(COLORS["ink"])
            custom.append(f"{node.zone_name}<br>Delivered {row['Delivered (MLD)']:,.1f} of {row['Normal Demand (MLD)']:,.1f} MLD ({row['Overall Service (%)']:.1f}% served)")

    def rgba(hex_color: str, alpha: float) -> str:
        return f"rgba({int(hex_color[1:3], 16)},{int(hex_color[3:5], 16)},{int(hex_color[5:7], 16)},{alpha})"

    fig = go.Figure(go.Sankey(
        arrangement="snap", valueformat=",.1f", valuesuffix=" MLD",
        node={"label": labels, "color": colors, "pad": 16, "thickness": 14, "line": {"color": "white", "width": 1},
              "customdata": custom, "hovertemplate": "%{customdata}<extra></extra>"},
        link={
            "source": [index[link.from_node] for link, _ in flows], "target": [index[link.to_node] for link, _ in flows],
            "value": [flow for _, flow in flows],
            "color": [rgba(COLORS["highlight"], 0.75) if link.link_id == highlight_link else rgba(COLORS["reuse"] if link.quality_class == "treated_nonpotable" else COLORS["potable"], 0.35) for link, _ in flows],
            "customdata": [f"{link.link_id} · {node_label(link.from_node)} → {node_label(link.to_node)}<br>{flow:,.1f} of {link.capacity_mld:,.1f} MLD capacity ({100 * flow / link.capacity_mld if link.capacity_mld else 0:.0f}% used) · {link.data_status}" for link, flow in flows],
            "hovertemplate": "%{customdata}<extra></extra>",
        },
    ))
    style_figure(fig, height=max(380, 46 * len(nodes)))
    fig.update_layout(margin={"l": 8, "r": 8, "t": 10, "b": 10}, font={"size": 12})
    return fig


def plot_grouped_bars(
    df: pd.DataFrame,
    category_col: str,
    value_col: str,
    series_col: str,
    title: str,
    colors: dict[str, str] | None = None,
    value_label: str = "Value",
) -> go.Figure:
    """Horizontal grouped bars: exact side-by-side comparison of a value across series."""
    colors = colors or {}
    categories = list(dict.fromkeys(df[category_col].dropna().astype(str)))
    fig = go.Figure()
    for name in dict.fromkeys(df[series_col].dropna().astype(str)):
        rows = df[df[series_col].astype(str) == name].assign(_cat=lambda d: d[category_col].astype(str)).set_index("_cat").reindex(categories)
        fig.add_trace(go.Bar(
            y=categories, x=rows[value_col], name=name, orientation="h", marker={"color": colors.get(name, COLORS["deep"])},
            text=rows[value_col], texttemplate="%{x:,.1f}", textposition="outside", cliponaxis=False,
            hovertemplate=f"<b>%{{y}}</b><br>{name}<br>{value_label}: %{{x:,.1f}}<extra></extra>",
        ))
    max_value = float(pd.to_numeric(df[value_col], errors="coerce").max() or 0) if len(df) else 0.0
    style_figure(fig, title=title, height=110 + 24 * len(categories) * max(1, len(fig.data)))
    fig.update_layout(
        barmode="group", bargap=0.28, bargroupgap=0.06, margin={"l": 8, "r": 24, "t": 48, "b": 96},
        legend={"orientation": "h", "y": -0.2, "yanchor": "top", "x": 0, "traceorder": "normal"},
        xaxis={"title": value_label, "range": [0, max_value * 1.12 if max_value else 1]},
        yaxis={"autorange": "reversed"},
    )
    return fig


def plot_reservoir_storage_3d(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    focus: str,
    capacities: dict[str, float],
) -> go.Figure:
    """Show all lake histories and forecast uncertainty in one rotatable time-space view."""
    lakes = ["POONDI", "CHOLAVARAM", "REDHILLS", "CHEMBARAMBAKKAM"]
    names = lakes + ["TOTAL"]
    colors = [RESERVOIR_COLORS[name] for name in names]
    # Weekly samples keep the 3D payload small; every plotted point is still an exact value on its date.
    history = history.iloc[::7]
    historical_dates = pd.to_datetime(history["Date"])
    forecast_dates = pd.to_datetime(forecast["Date"])
    fig = go.Figure()

    for lane, name in enumerate(names):
        color = colors[lane]
        col = "Total_MCFT" if name == "TOTAL" else name
        is_focus = focus == name or (focus == "TOTAL (4 Reservoirs)" and name == "TOTAL")
        width = 5 if is_focus else 2.2
        status = history["Data_Status"].fillna("Unclassified").astype(str).to_numpy()
        fig.add_trace(go.Scatter3d(
            x=historical_dates, y=np.full(len(history), lane), z=history[col], mode="lines",
            name=f"{name.title()} history", legendgroup=name, showlegend=True,
            line={"color": color, "width": width}, connectgaps=False, customdata=status,
            hovertemplate=f"%{{x|%b %Y}}<br>{name.title()}<br>Storage: %{{z:,.0f}} MCFT<br>Status: %{{customdata}}<extra></extra>",
        ))

        if name == "TOTAL":
            center = forecast["Total_MCFT"]
            low = forecast[[f"{lake}_uncertainty_lower" for lake in lakes]].sum(axis=1)
            high = forecast[[f"{lake}_uncertainty_upper" for lake in lakes]].sum(axis=1)
            capacity = sum(capacities.values())
        else:
            center = forecast[name]
            low = forecast[f"{name}_uncertainty_lower"]
            high = forecast[f"{name}_uncertainty_upper"]
            capacity = capacities[name]

        fig.add_trace(go.Surface(
            x=[forecast_dates, forecast_dates],
            y=[np.full(len(forecast_dates), lane - 0.16), np.full(len(forecast_dates), lane + 0.16)],
            z=[low, high], colorscale=[[0, color], [1, color]], opacity=0.14 if is_focus else 0.045,
            showscale=False, showlegend=False, hoverinfo="skip", connectgaps=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=forecast_dates, y=np.full(len(forecast_dates), lane), z=center, mode="lines",
            name=f"{name.title()} 2026 estimate", legendgroup=name, showlegend=False,
            line={"color": color, "width": 4 if is_focus else 2.5, "dash": "dash"},
            hovertemplate=f"%{{x|%b %Y}}<br>{name.title()} estimate: %{{z:,.0f}} MCFT<extra></extra>",
        ))
        fig.add_trace(go.Scatter3d(
            x=[forecast_dates.min(), forecast_dates.max()], y=[lane, lane], z=[capacity, capacity],
            mode="lines", showlegend=False, line={"color": "#82929B", "width": 1.5, "dash": "dot"},
            text=[f"{name.title()} capacity: {capacity:,.0f} MCFT"] * 2,
            hovertemplate="%{text}<extra></extra>",
        ))

    style_figure(fig, title="All four reservoirs side by side · history and 2026 outlook (MCFT)", height=610)
    fig.update_layout(
        margin={"l": 0, "r": 20, "t": 58, "b": 8}, uirevision="hydraq-reservoir-3d",
        legend={"orientation": "h", "y": 1.03, "x": 1, "xanchor": "right", "title": {"text": "Reservoir"}},
        scene={
            "xaxis": {"title": "Date", "type": "date", "nticks": 7, "tickformat": "%Y", "gridcolor": "#DCE5E8", "showbackground": False},
            "yaxis": {"title": "", "tickmode": "array", "tickvals": list(range(len(names))),
                      "ticktext": [name.title() for name in names], "range": [-0.45, len(names) - 0.55],
                      "gridcolor": "#E8EEF0", "showbackground": False},
            "zaxis": {"title": "Storage (MCFT)", "rangemode": "tozero", "gridcolor": "#DCE5E8", "showbackground": False},
            "aspectmode": "manual", "aspectratio": {"x": 2.0, "y": 1.0, "z": 0.9},
            "camera": {"eye": {"x": 1.35, "y": -1.45, "z": 0.85}, "center": {"x": 0, "y": 0, "z": -0.12}},
        },
    )
    return fig


STATUS_STYLE = {
    "OBSERVED": ("Observed daily level (2004–Dec 2020)", "solid"),
    "ESTIMATED_GAP": ("Estimated · no daily observations (Dec 2020–2025)", "dash"),
    "ESTIMATED": ("2026 outlook · model estimate", "dot"),
}


def plot_reservoir_timeline(
    levels: pd.DataFrame,
    reservoir: str,
    capacities: dict[str, float],
    spot_checks: pd.DataFrame | None = None,
    today: pd.Timestamp | None = None,
    official: pd.DataFrame | None = None,
) -> go.Figure:
    """2D storage timeline for one reservoir (or the 4-lake total) with data status, band, capacity and spot checks."""
    lakes = list(capacities)
    is_total = reservoir == "TOTAL"
    value_col = "Total_MCFT" if is_total else reservoir
    capacity = float(sum(capacities.values()) if is_total else capacities[reservoir])
    color = RESERVOIR_COLORS.get(reservoir, COLORS["deep"])
    df = levels.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    if is_total:
        low = df[[f"{lake}_uncertainty_lower" for lake in lakes]].sum(axis=1, min_count=len(lakes))
        high = df[[f"{lake}_uncertainty_upper" for lake in lakes]].sum(axis=1, min_count=len(lakes))
    else:
        low, high = df[f"{reservoir}_uncertainty_lower"], df[f"{reservoir}_uncertainty_upper"]

    fig = go.Figure()
    band = low.notna() & high.notna()
    if band.any():
        fig.add_trace(go.Scatter(x=df.loc[band, "Date"], y=high[band], mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=df.loc[band, "Date"], y=low[band], mode="lines", line={"width": 0}, fill="tonexty",
            fillcolor="rgba(34,167,192,0.16)", name="Estimate uncertainty band" + (" (sum of lake bounds)" if is_total else ""), hoverinfo="skip",
        ))

    status = df["Data_Status"].fillna("UNCLASSIFIED").astype(str)
    previous_tail = None
    for code, (label, dash) in STATUS_STYLE.items():
        part = df[status == code]
        if part.empty:
            continue
        if previous_tail is not None:  # join segments so the line has no visual gap at a status change
            part = pd.concat([previous_tail, part])
        previous_tail = part.tail(1)
        pct = 100 * part[value_col] / capacity
        bounds = np.column_stack([low.reindex(part.index), high.reindex(part.index)])
        fig.add_trace(go.Scatter(
            x=part["Date"], y=part[value_col], mode="lines", name=label,
            line={"color": color if code == "OBSERVED" else (COLORS["muted"] if code == "ESTIMATED_GAP" else color), "width": 1.6 if code == "OBSERVED" else 2.2, "dash": dash},
            customdata=np.column_stack([pct, bounds]),
            hovertemplate="%{x|%d %b %Y}<br><b>%{y:,.0f} MCFT</b> · %{customdata[0]:.0f}% of capacity"
            + ("<br>Range %{customdata[1]:,.0f}–%{customdata[2]:,.0f} MCFT" if code != "OBSERVED" else "")
            + f"<br>{label}<extra></extra>",
        ))

    if spot_checks is not None and not spot_checks.empty:
        checks = spot_checks.copy()
        checks["Date"] = pd.to_datetime(checks["Date"])
        if is_total:
            grouped = checks.groupby("Date").agg(Level_mcft=("Level_mcft", "sum"), n=("Reservoir", "nunique"), Source_URL=("Source_URL", "first")).reset_index()
            checks = grouped[grouped["n"] == len(lakes)]
        else:
            checks = checks[checks["Reservoir"] == reservoir]
        if not checks.empty:
            fig.add_trace(go.Scatter(
                x=checks["Date"], y=checks["Level_mcft"], mode="markers", name="Reported spot check (bulletin / news)",
                marker={"symbol": "diamond", "size": 11, "color": COLORS["highlight"], "line": {"color": "white", "width": 1.5}},
                customdata=checks["Source_URL"].astype(str).str.extract(r"https?://([^/]+)")[0].fillna("source"),
                hovertemplate="%{x|%d %b %Y}<br><b>%{y:,.0f} MCFT</b> reported<br>Source: %{customdata}<extra></extra>",
            ))

    if official is not None and not official.empty:
        obs = official[official["reservoir"].isin(lakes)].copy()
        obs["date"] = pd.to_datetime(obs["date"])
        if is_total:  # four-lake sum only on dates where all four lakes were published
            obs = obs.groupby("date").agg(storage_mcft=("storage_mcft", "sum"), n=("reservoir", "nunique")).reset_index()
            obs = obs[obs["n"] == len(lakes)]
        else:
            obs = obs[obs["reservoir"] == reservoir]
        if not obs.empty:
            fig.add_trace(go.Scatter(
                x=obs["date"], y=obs["storage_mcft"], mode="markers", name="Official CMWSSB reading (sampled dates)",
                marker={"symbol": "square", "size": 6, "color": COLORS["ink"], "line": {"color": "white", "width": 0.8}},
                hovertemplate="%{x|%d %b %Y}<br><b>%{y:,.0f} MCFT</b> observed · CMWSSB lake-level table<extra></extra>",
            ))

    fig.add_hline(y=capacity, line={"color": COLORS["muted"], "width": 1, "dash": "dot"},
                  annotation_text=f"Capacity {capacity:,.0f} MCFT", annotation_position="top left",
                  annotation_font={"size": 11, "color": COLORS["muted"]})
    if today is not None:
        fig.add_shape(type="line", x0=today, x1=today, y0=0, y1=1, yref="paper", line={"color": COLORS["ink"], "width": 1, "dash": "dot"})
        fig.add_annotation(x=today, y=0.02, yref="paper", text=f"Today · {today:%d %b %Y}", showarrow=False, xanchor="right", yanchor="bottom",
                           bgcolor="rgba(255,255,255,0.85)", font={"size": 11, "color": COLORS["ink"]})  # inside the plot, clear of the range buttons

    name = "Four-lake total" if is_total else reservoir.title()
    style_figure(fig, title=f"{name} storage · observed history and 2026 outlook", height=430)
    fig.update_layout(
        margin={"l": 8, "r": 12, "t": 86, "b": 8}, hovermode="x unified",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "font": {"size": 11}},
        xaxis={"range": [pd.Timestamp("2019-01-01"), df["Date"].max() + pd.Timedelta(days=20)],
               "rangeselector": {"buttons": [
                   {"count": 1, "label": "2026", "step": "year", "stepmode": "todate"},
                   {"count": 8, "label": "Since 2019", "step": "year", "stepmode": "backward"},
                   {"step": "all", "label": "2004–2026"},
               ], "x": 1, "xanchor": "right", "y": 1.0, "yanchor": "bottom", "font": {"size": 11}}},
        yaxis={"title": "Storage (MCFT)", "range": [0, capacity * 1.12], "tickformat": ","},
    )
    return fig


CLUSTER_COLORS = ["#0B5E8E", "#D9822B", "#2A9D8F", "#7A5CC0", "#D1495B"]


def _focus_on_wards(fig: go.Figure, ward_points: pd.DataFrame, pad: float = 0.05) -> None:
    """Open on the city (ward extent); the long KML conveyor corridors stay in the data, one zoom-out away."""
    if ward_points is None or ward_points.empty:
        return
    lon, lat = ward_points["centroid_lon"], ward_points["centroid_lat"]
    fig.update_xaxes(range=[float(lon.min()) - pad, float(lon.max()) + pad])
    fig.update_yaxes(range=[float(lat.min()) - pad, float(lat.max()) + pad])


def kml_segment_midpoints(pipe_vertices: pd.DataFrame) -> pd.DataFrame:
    """One hover anchor per KML segment (its middle vertex), so line traces need no per-vertex hover data."""
    pts = pipe_vertices.dropna(subset=["segment_id"])
    position = pts.groupby("segment_id", sort=False).cumcount()
    size = pts.groupby("segment_id", sort=False)["segment_id"].transform("size")
    return pts[position == size // 2].reset_index(drop=True)


def plot_transmission_kml_map(
    pipe_vertices: pd.DataFrame,
    ward_points: pd.DataFrame,
    show_pipes: bool = True,
    show_wards: bool = True,
    min_pipe_mm: float = 0.0,
    highlight: list[str] | None = None,
    midpoints: pd.DataFrame | None = None,
) -> go.Figure:
    """Supplied KML pipe geometry and ward-cluster centroids on a plain lon/lat plane (no map tiles needed)."""
    fig = go.Figure()
    if show_pipes:
        pipes = pipe_vertices
        if min_pipe_mm > 0:
            keep = pipe_vertices["segment_id"].isna() | (pipe_vertices["pipe_size_mm"] >= min_pipe_mm)
            pipes = pipe_vertices[keep]
        fig.add_trace(go.Scattergl(
            x=pipes["longitude"].astype("float32"), y=pipes["latitude"].astype("float32"), mode="lines", name="KML transmission lines",
            line={"color": "#3E7CB1", "width": 1.0}, opacity=0.6, hoverinfo="skip",
        ))
        if midpoints is not None and len(midpoints):
            mids = midpoints[midpoints["pipe_size_mm"] >= min_pipe_mm] if min_pipe_mm > 0 else midpoints
            fig.add_trace(go.Scattergl(
                x=mids["longitude"].astype("float32"), y=mids["latitude"].astype("float32"), mode="markers", name="Line details (hover)", showlegend=False,
                marker={"size": 4, "color": "#3E7CB1", "opacity": 0.0},
                customdata=mids[["segment_id", "road", "pipe_size_mm", "start_elevation_m", "end_elevation_m"]] if "start_elevation_m" in mids else mids[["segment_id", "road", "pipe_size_mm"]],
                hovertemplate="KML segment %{customdata[0]}<br>%{customdata[1]}<br>size_of_pipe_mm field: %{customdata[2]} (no code table published)"
                + ("<br>Ground elevation at ends: %{customdata[3]:.0f} → %{customdata[4]:.0f} m (Copernicus DEM 90 m, not pipe level)" if "start_elevation_m" in mids else "")
                + "<extra></extra>",
            ))
    if show_wards:
        highlight_set = set(highlight or [])
        clusters = sorted(ward_points["Cluster"].dropna().astype(str).unique())
        for index, cluster in enumerate(clusters):
            points = ward_points[ward_points["Cluster"].astype(str) == cluster]
            fig.add_trace(go.Scattergl(
                x=points["centroid_lon"], y=points["centroid_lat"], mode="markers", name=f"Ward cluster {cluster}",
                marker={"size": [13 if loc in highlight_set else 7 for loc in points["Location"]], "color": CLUSTER_COLORS[index % len(CLUSTER_COLORS)],
                        "symbol": ["circle", "square", "diamond", "triangle-up", "x"][index % 5], "line": {"color": "white", "width": 0.8}},
                customdata=points[["Location", "area_num", "Jan", "Feb", "Mar", "total_pipe_km"]],
                hovertemplate="<b>%{customdata[0]}</b> · Area %{customdata[1]}<br>Jan / Feb / Mar readings: %{customdata[2]} / %{customdata[3]} / %{customdata[4]} (unit not stated in source file)<br>Area pipe network: %{customdata[5]:.1f} km of KML lines<extra></extra>",
            ))
    _focus_on_wards(fig, ward_points)
    style_figure(fig, title="Transmission lines (supplied KML) with ward clusters", height=560)
    fig.update_layout(
        margin={"l": 8, "r": 12, "t": 80, "b": 8}, plot_bgcolor="#F4F8FB", uirevision="hydraq-kml", dragmode="zoom",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "font": {"size": 11}},
        xaxis={"title": "Longitude (°E)", "scaleanchor": "y", "scaleratio": 1, "showgrid": False, "zeroline": False},
        yaxis={"title": "Latitude (°N)", "showgrid": False, "zeroline": False},
    )
    return fig


# Assumption (labelled in the UI): CMWSSB area numbers I–XV in the ward file follow GCC zone numbering 1–15,
# which the model's zone clusters are defined on (North = zones 1–5, Central = 6–10, South = 11–15).
AREA_TO_MODEL_ZONE = {**{a: "Z_NORTH" for a in range(1, 6)}, **{a: "Z_CENTRAL" for a in range(6, 11)}, **{a: "Z_SOUTH" for a in range(11, 16)}}


def _zone_outline_trace(zones: dict) -> go.Scatter:
    """GCC zone boundaries as one line trace (rings separated by gaps)."""
    xs: list[float | None] = []
    ys: list[float | None] = []
    for feat in zones["features"]:
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            ring = poly[0]
            xs += [p[0] for p in ring] + [None]
            ys += [p[1] for p in ring] + [None]
    return go.Scatter(x=xs, y=ys, mode="lines", name="GCC zone boundaries (DataMeet, 2011)", line={"color": "#5B6B7F", "width": 1, "dash": "dot"}, hoverinfo="skip")


def plot_geo_service_map(pipe_vertices: pd.DataFrame, midpoints: pd.DataFrame, ward_points: pd.DataFrame, zone_service: dict[str, float], highlight_zone: str | None = None,
                         zones: dict | None = None, facilities: pd.DataFrame | None = None) -> go.Figure:
    """Real KML geography; each ward coloured by the solved service % of the model zone cluster it belongs to."""
    fig = plot_transmission_kml_map(pipe_vertices, ward_points, show_wards=False, midpoints=midpoints)
    if zones:
        fig.add_trace(_zone_outline_trace(zones))
    if facilities is not None and not facilities.empty:
        located = facilities.dropna(subset=["lat", "lon"])
        fig.add_trace(go.Scatter(
            x=located["lon"], y=located["lat"], mode="markers+text", name="Reservoirs & treatment works (OpenStreetMap location)",
            text=located["hydraq_name"], textposition="top center", textfont={"size": 10, "color": COLORS["ink"]},
            marker={"symbol": "star", "size": 13, "color": COLORS["highlight"], "line": {"color": "white", "width": 1}},
            customdata=located[["hydraq_name", "osm_name", "osm_ref", "match_basis"]],
            hovertemplate="<b>%{customdata[0]}</b><br>OSM: %{customdata[1]} (%{customdata[2]})<br>Matched by %{customdata[3]}<br>Location only · no flow is drawn to it<extra></extra>",
        ))
    wards = ward_points.assign(model_zone=ward_points["area_num"].map(AREA_TO_MODEL_ZONE)).dropna(subset=["model_zone"])
    for zone_id, symbol in (("Z_NORTH", "triangle-up"), ("Z_CENTRAL", "circle"), ("Z_SOUTH", "square")):
        pts = wards[wards["model_zone"] == zone_id]
        if pts.empty:
            continue
        service = zone_service.get(zone_id)
        fig.add_trace(go.Scattergl(
            x=pts["centroid_lon"], y=pts["centroid_lat"], mode="markers", name=f"{node_label(zone_id)} wards · {service:.1f}% served" if service is not None else node_label(zone_id),
            marker={"size": 12 if zone_id == highlight_zone else 8, "symbol": symbol, "color": [service if service is not None else 0] * len(pts), "cmin": 50, "cmax": 100,
                    "colorscale": [[0, COLORS["shortage"]], [0.6, "#9CC3DB"], [1, COLORS["deep"]]], "line": {"color": "white", "width": 0.8},
                    "showscale": zone_id == "Z_NORTH", "colorbar": {"title": {"text": "Zone service"}, "len": 0.5, "thickness": 12, "tickvals": [50, 75, 100], "ticktext": ["≤50%", "75%", "100%"]}},
            customdata=np.column_stack([pts["Location"], pts["area_num"], np.full(len(pts), node_label(zone_id), dtype=object), np.full(len(pts), service if service is not None else np.nan)]),
            hovertemplate="<b>%{customdata[0]}</b> · CMWSSB area %{customdata[1]}<br>Model zone: %{customdata[2]} · %{customdata[3]:.1f}% of demand served (solver output for the whole cluster)<extra></extra>",
        ))
    _focus_on_wards(fig, wards)
    fig.update_layout(title={"text": "Solved zone service on real geography (KML lines + ward centroids)"})
    return fig


def plot_wards_3d(pipe_vertices: pd.DataFrame, ward_points: pd.DataFrame, reading: str = "Mar") -> go.Figure:
    """Geography in 3D: KML lines on the ground plane, each ward raised to its recorded reading (lon × lat × reading)."""
    fig = go.Figure()
    # Ground plane limited to the ward area (long conveyor corridors would shrink the city to a dot);
    # vertices outside become gaps, so no false segments are drawn.
    pad = 0.03
    lon, lat = pipe_vertices["longitude"].to_numpy(dtype="float32").copy(), pipe_vertices["latitude"].to_numpy(dtype="float32").copy()
    outside = (lon < ward_points["centroid_lon"].min() - pad) | (lon > ward_points["centroid_lon"].max() + pad) |               (lat < ward_points["centroid_lat"].min() - pad) | (lat > ward_points["centroid_lat"].max() + pad)
    lon[outside], lat[outside] = np.nan, np.nan
    fig.add_trace(go.Scatter3d(
        x=lon, y=lat, z=np.zeros(len(lon), dtype="float32"),
        mode="lines", name="KML transmission lines (ground, ward area)", line={"color": "#7FA7C9", "width": 1.5}, hoverinfo="skip",
    ))
    clusters = sorted(ward_points["Cluster"].dropna().astype(str).unique())
    for index, cluster in enumerate(clusters):
        points = ward_points[ward_points["Cluster"].astype(str) == cluster]
        xs, ys, zs = [], [], []
        for lon, lat, val in zip(points["centroid_lon"], points["centroid_lat"], points[reading]):
            xs += [lon, lon, None]; ys += [lat, lat, None]; zs += [0, val, None]
        color = CLUSTER_COLORS[index % len(CLUSTER_COLORS)]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line={"color": color, "width": 3}, hoverinfo="skip", showlegend=False, legendgroup=cluster))
        fig.add_trace(go.Scatter3d(
            x=points["centroid_lon"], y=points["centroid_lat"], z=points[reading], mode="markers", name=f"Ward cluster {cluster}", legendgroup=cluster,
            marker={"size": 4, "color": color, "symbol": ["circle", "square", "diamond", "cross", "x"][index % 5]},
            customdata=points[["Location", "area_num", "Jan", "Feb", "Mar"]],
            hovertemplate="<b>%{customdata[0]}</b> · Area %{customdata[1]}<br>Jan / Feb / Mar: %{customdata[2]} / %{customdata[3]} / %{customdata[4]} (unit not stated)<extra></extra>",
        ))
    style_figure(fig, title=f"Wards raised to their {reading} reading above the KML network", height=600)
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 80, "b": 0}, uirevision="hydraq-wards-3d",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "font": {"size": 11}},
        scene={"xaxis": {"title": "Longitude (°E)"}, "yaxis": {"title": "Latitude (°N)"}, "zaxis": {"title": f"{reading} reading"},
               "aspectmode": "manual", "aspectratio": {"x": 1.0, "y": 1.25, "z": 0.5}, "camera": {"eye": {"x": -1.2, "y": -1.5, "z": 0.9}}},
    )
    return fig


def plot_flow_matrix_3d(problem: HydraQProblem, res: HydraQAllocationResult) -> go.Figure:
    """Source × demand zone × solved flow (MLD). One batched stem trace plus one hover trace."""
    sources, zones = problem.active_sources(), problem.active_zones()
    s_index = {s.source_id: i for i, s in enumerate(sources)}
    z_index = {z.zone_id: i for i, z in enumerate(zones)}
    xs, ys, zs, px_, py_, pz_, custom, colors = [], [], [], [], [], [], [], []
    for link in problem.active_links():
        if link.from_node not in s_index or link.to_node not in z_index:
            continue
        flow = res.link_flows_mld.get(link.link_id, 0.0)
        x, y = s_index[link.from_node], z_index[link.to_node]
        reuse = link.quality_class == "treated_nonpotable"
        xs += [x, x, None]; ys += [y, y, None]; zs += [0, flow, None]
        px_.append(x); py_.append(y); pz_.append(flow)
        colors.append(COLORS["reuse"] if reuse else (COLORS["potable"] if flow > 1e-3 else COLORS["unused_potable"]))
        custom.append([link.link_id, node_label(link.from_node), node_label(link.to_node), flow, link.capacity_mld, "reused (TTRO)" if reuse else "potable"])
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line={"color": COLORS["muted"], "width": 6}, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter3d(
        x=px_, y=py_, z=pz_, mode="markers", showlegend=False,
        marker={"size": 6, "color": colors, "symbol": ["diamond" if c == COLORS["reuse"] else "circle" for c in colors], "line": {"color": "white", "width": 1}},
        customdata=custom,
        hovertemplate="<b>%{customdata[1]} → %{customdata[2]}</b><br>%{customdata[0]} · %{customdata[5]}<br>Flow %{customdata[3]:,.1f} of %{customdata[4]:,.1f} MLD<extra></extra>",
    ))
    style_figure(fig, title="Solved flow by source and zone (MLD) · stems end at the flow value", height=560)
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 48, "b": 0}, uirevision="hydraq-flow-matrix",
        scene={"xaxis": {"title": "", "tickvals": list(range(len(sources))), "ticktext": [node_label(s.source_id) for s in sources]},
               "yaxis": {"title": "", "tickvals": list(range(len(zones))), "ticktext": [node_label(z.zone_id) for z in zones]},
               "zaxis": {"title": "Flow (MLD)", "rangemode": "tozero"},
               "aspectmode": "manual", "aspectratio": {"x": 1.2, "y": 1.0, "z": 0.75}, "camera": {"eye": {"x": 1.45, "y": -1.5, "z": 0.75}, "center": {"x": 0, "y": 0, "z": -0.15}}},
    )
    return fig


def plot_service_bars_3d(df: pd.DataFrame, category_col: str, value_col: str, series_col: str, title: str, colors: dict[str, str]) -> go.Figure:
    """Category × series × value as solid 3D columns: one Mesh3d and one hover trace per series."""
    categories = list(dict.fromkeys(df[category_col].astype(str)))
    series = list(dict.fromkeys(df[series_col].astype(str)))
    faces = [(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7), (4, 5, 6), (4, 6, 7), (0, 2, 1), (0, 3, 2)]
    fig = go.Figure()
    for s_idx, name in enumerate(series):
        rows = df[df[series_col].astype(str) == name]
        vx, vy, vz, fi, fj, fk, hx, hy, hz, custom = [], [], [], [], [], [], [], [], [], []
        for row in rows.to_dict("records"):
            value = float(row[value_col])
            c_idx = categories.index(str(row[category_col]))
            x0, x1, y0, y1 = c_idx - 0.3, c_idx + 0.3, s_idx - 0.3, s_idx + 0.3
            base = len(vx)
            for x, y, z in ((x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0), (x0, y0, value), (x1, y0, value), (x1, y1, value), (x0, y1, value)):
                vx.append(x); vy.append(y); vz.append(z)
            for a, b, c in faces:
                fi.append(base + a); fj.append(base + b); fk.append(base + c)
            hx.append(c_idx); hy.append(s_idx); hz.append(value); custom.append([row[category_col], name, value])
        color = colors.get(name, COLORS["deep"])
        fig.add_trace(go.Mesh3d(x=vx, y=vy, z=vz, i=fi, j=fj, k=fk, color=color, opacity=0.95, flatshading=True, hoverinfo="skip", name=name, showlegend=True,
                                lighting={"ambient": 0.6, "diffuse": 0.8, "specular": 0.15}))
        fig.add_trace(go.Scatter3d(x=hx, y=hy, z=hz, mode="markers", marker={"size": 3, "color": color}, showlegend=False, customdata=custom,
                                   hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}: %{customdata[2]:,.1f}%<extra></extra>"))
    style_figure(fig, title=title, height=560)
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 80, "b": 0}, uirevision=f"bars3d-{title}",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        # Short tick labels (first word) keep the axes legible; hover shows the full sector name.
        scene={"xaxis": {"title": "", "tickvals": list(range(len(categories))), "ticktext": [c.split(" ")[0] for c in categories]},
               "yaxis": {"title": "", "tickvals": list(range(len(series))), "ticktext": [n.split(" ")[0] for n in series]},
               "zaxis": {"title": "Demand served (%)", "range": [0, 105]},
               "aspectmode": "manual", "aspectratio": {"x": 1.8, "y": 1.2, "z": 0.75},
               "camera": {"eye": {"x": 0.75, "y": -1.95, "z": 1.0}, "center": {"x": 0, "y": 0, "z": -0.1}}},
    )
    return fig


def plot_trajectory(traj: pd.DataFrame, current: int, driver_label: str, compare: pd.DataFrame | None = None, compare_name: str = "Saved run") -> go.Figure:
    """Shortage and critical coverage across solved frames, with the current frame marked."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"Shortage (MLD) vs {driver_label.lower()}", "Critical coverage (%)"), horizontal_spacing=0.12)
    for col, key in ((1, "shortage_mld"), (2, "critical_coverage_pct")):
        fig.add_trace(go.Scatter(x=traj["driver_value"], y=traj[key], mode="lines+markers", name="This run", legendgroup="run", showlegend=col == 1,
                                 line={"color": COLORS["deep"], "width": 2.5}, marker={"size": 7},
                                 hovertemplate=f"{driver_label} %{{x:.2f}}×<br>%{{y:,.2f}}<extra></extra>"), row=1, col=col)
        if compare is not None:
            fig.add_trace(go.Scatter(x=compare["driver_value"], y=compare[key], mode="lines+markers", name=compare_name, legendgroup="cmp", showlegend=col == 1,
                                     line={"color": COLORS["baseline"], "width": 2, "dash": "dash"}, marker={"size": 6, "symbol": "square"},
                                     hovertemplate=f"{driver_label} %{{x:.2f}}×<br>%{{y:,.2f}}<extra></extra>"), row=1, col=col)
        cur = traj[traj["frame"] == current]
        fig.add_trace(go.Scatter(x=cur["driver_value"], y=cur[key], mode="markers", name="Current frame", legendgroup="cur", showlegend=col == 1,
                                 marker={"size": 15, "color": COLORS["highlight"], "symbol": "diamond", "line": {"color": "white", "width": 2}},
                                 hovertemplate="Current frame<br>%{y:,.2f}<extra></extra>"), row=1, col=col)
    style_figure(fig, height=300)
    fig.update_layout(margin={"l": 8, "r": 8, "t": 40, "b": 70}, legend={"orientation": "h", "y": -0.28, "x": 0})
    fig.update_xaxes(title_text="× reported")  # short: two side-by-side titles must fit on a phone
    # Fixed floor so a 0.02-point change does not look like a collapse.
    low = float(np.nanmin(traj["critical_coverage_pct"])) if traj["critical_coverage_pct"].notna().any() else 90.0
    fig.update_yaxes(range=[min(90.0, low - 2.0), 100.5], row=1, col=2)
    fig.update_yaxes(rangemode="tozero", row=1, col=1)
    return fig


def plot_maxcut_replay(trace: list[dict], round_cut_counts: list[list[int]], n_edges: int) -> go.Figure:
    """Client-side replay of recorded optimiser rounds: each frame is one round's measured shots and angles."""
    first = round_cut_counts[0]
    fig = go.Figure(
        data=[go.Bar(x=list(range(n_edges + 1)), y=first, marker={"color": COLORS["deep"]}, hovertemplate="Cut size %{x} · %{y} shots<extra></extra>")],
        frames=[
            go.Frame(
                name=str(rec["iteration"]),
                data=[go.Bar(x=list(range(n_edges + 1)), y=counts)],
                layout={"title": {"text": f"Round {rec['iteration']} · γ {rec['gamma']:.3f} · β {rec['beta']:.3f} · mean cut {rec['mean_cut']:.2f}"}},
            )
            for rec, counts in zip(trace, round_cut_counts)
        ],
    )
    style_figure(fig, title=f"Round 1 · γ {trace[0]['gamma']:.3f} · β {trace[0]['beta']:.3f} · mean cut {trace[0]['mean_cut']:.2f}", height=360)
    fig.update_layout(
        margin={"l": 8, "r": 8, "t": 48, "b": 90}, xaxis_title="Edges cut by a measured bitstring", yaxis={"title": "Shots this round", "range": [0, max(max(c) for c in round_cut_counts) * 1.1]},
        updatemenus=[{"type": "buttons", "direction": "left", "x": 0, "y": -0.32, "xanchor": "left", "showactive": False, "buttons": [
            {"label": "▶ Replay rounds", "method": "animate", "args": [None, {"frame": {"duration": 450, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}]},
            {"label": "⏸ Pause", "method": "animate", "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}}]},
        ]}],
        sliders=[{"x": 0.28, "len": 0.72, "y": -0.2, "currentvalue": {"prefix": "Round "}, "steps": [
            {"label": str(rec["iteration"]), "method": "animate", "args": [[str(rec["iteration"])], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]}
            for rec in trace
        ]}],
    )
    return fig


def plot_sector_allocation_bars(sec_df: pd.DataFrame, title: str = "Delivered and unmet demand by sector (MLD)") -> go.Figure:
    """Stacked horizontal bars of potable, reused (TTRO) and unmet water per sector, priority order top-down."""
    fig = go.Figure()
    for col, name, color in (
        ("Potable Served (MLD)", "Potable supply", COLORS["potable"]),
        ("Non-Potable TTRO Served (MLD)", "Reused water (TTRO)", COLORS["reuse"]),
        ("Shortage (MLD)", "Unmet demand", COLORS["shortage"]),
    ):
        fig.add_trace(go.Bar(
            y=sec_df["Sector"], x=sec_df[col], name=name, orientation="h",
            marker={"color": color, "line": {"color": "white", "width": 0.5}},
            customdata=sec_df[["Normal Demand (MLD)", "Service (%)", "Critical Coverage (%)"]],
            hovertemplate=f"<b>%{{y}}</b><br>{name}: %{{x:,.1f}} MLD<br>Demand %{{customdata[0]:,.1f}} MLD · %{{customdata[1]:.1f}}% served<br>Critical minimum covered: %{{customdata[2]:.1f}}%<extra></extra>",
        ))
    widest = float(sec_df[["Normal Demand (MLD)", "Total Served (MLD)"]].max().max()) if len(sec_df) else 1.0
    for row in sec_df.to_dict("records"):
        fig.add_annotation(
            x=max(row["Normal Demand (MLD)"], row["Total Served (MLD)"]), y=row["Sector"], xshift=6, xanchor="left", showarrow=False,
            text=f"{row['Service (%)']:.1f}% served", font={"size": 11, "color": COLORS["muted"]},
        )
    style_figure(fig, title=title, height=90 + 52 * max(1, len(sec_df)))
    fig.update_layout(
        barmode="stack", bargap=0.38, margin={"l": 8, "r": 16, "t": 48, "b": 96},
        legend={"orientation": "h", "y": -0.2, "yanchor": "top", "x": 0, "traceorder": "normal"},
        xaxis={"title": "MLD (million litres per day)", "range": [0, widest * 1.38], "tickformat": ","},
        yaxis={"autorange": "reversed"},
    )
    return fig
