"""Parsing, validation and crosswalk checks for the public datasets in data/raw and data/processed."""

import json

import pandas as pd
import pytest

from hydraq.data_pipeline import public_data as pdp

HEADER = ["RESERVOIR", "Full Tank Level (ft.)", "Full Capacity (mcft)", "Level (ft)", "Storage (mcft)", "Storage Level (%)",
          "Inflow (cusecs)", "Outflow (cusecs)", "Rainfall (mm)", "Storage as on same day last year (mcft)"]


def _page(rows, banner="Lake Storage As On - 14/12/2026", header=HEADER):
    tr = lambda cells: "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"  # noqa: E731
    return f"<html><body><table><tr><td><b>{banner}</b></td></tr></table><table>{tr(header)}{''.join(tr(r) for r in rows)}</table></body></html>"


ROWS = [["POONDI", "140.00", "3231.00", "126.04", "351.00", "10.86", "-", "270.00", "0.00", "3231.00"],
        ["CHEMBARAMBAKKAM", "85.40", "3645.00", "74.10", "1,138.00", "31.22", "200.00", "84.00", "0.00", "3645.00"],
        ["TOTAL", "-", "6,876.00", "-", "1,489.00", "21.65", "200.00", "354.00", "0.00", "6,876.00"]]


def test_cmwssb_table_is_parsed_verbatim_and_dash_means_missing(tmp_path) -> None:
    rec = pdp.parse_cmwssb_lake_html(_page(ROWS))
    assert rec["published_date"] == "2026-12-14" and rec["rows"][1][4] == "1,138.00"
    (tmp_path / "2026-12-14.json").write_text(json.dumps(rec), encoding="utf-8")
    df = pdp.cmwssb_frame(tmp_path)
    chem = df[df["reservoir"] == "CHEMBARAMBAKKAM"].iloc[0]
    assert chem["storage_mcft"] == 1138.0 and chem["capacity_mcft"] == 3645.0
    assert pd.isna(df[df["reservoir"] == "POONDI"].iloc[0]["inflow_cusecs"])  # '-' is not turned into 0
    assert pdp.check_cmwssb(df) == []


def test_cmwssb_layout_change_is_rejected() -> None:
    with pytest.raises(ValueError):
        pdp.parse_cmwssb_lake_html(_page(ROWS, header=HEADER[:-1]))
    with pytest.raises(ValueError):
        pdp.parse_cmwssb_lake_html(_page(ROWS, banner="no date here"))


def test_point_in_polygon_respects_holes_and_roman_zone_numbers() -> None:
    square = {"type": "Polygon", "coordinates": [[[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]], [[1, 1], [2, 1], [2, 2], [1, 2], [1, 1]]]}
    assert pdp.polygon_contains(square, 3, 3) and not pdp.polygon_contains(square, 1.5, 1.5) and not pdp.polygon_contains(square, 5, 5)
    assert pdp.zone_number({"Zone_No": "XIV"}) == 14 and pdp.zone_number({"Zone_No": "-"}) is None


def test_topology_uses_published_ids_only() -> None:
    seg = pd.DataFrame({"from_node": ["A", "B", "X", None], "to_node": ["B", "C", "Y", "Z"]})
    topo = pdp.kml_topology(seg)
    assert topo["connected_components"] == 2 and topo["segments_with_both_node_ids"] == 3


def test_saved_official_readings_are_consistent_and_match_dataset1_on_overlap() -> None:
    obs = pdp.load_cmwssb_observed()
    if obs.empty:
        pytest.skip("no CMWSSB snapshot fetched")
    issues = pdp.check_cmwssb(obs.assign(date=obs["date"].dt.strftime("%Y-%m-%d")))
    flagged = obs[obs["quality_flag"].fillna("") != ""]
    # Every storage-above-capacity issue is a flagged row, kept as published (not corrected).
    assert all(("above capacity" in i) for i in issues if "rows report" in i)
    assert len(flagged) == sum(int(i.split()[0]) for i in issues if "above capacity" in i)
    history = pd.read_csv("dataset1/chennai_reservoir_levels.csv")
    history["Date"] = pd.to_datetime(history["Date"], dayfirst=True)
    overlap = obs[obs["date"] <= history["Date"].max()]
    assert not overlap.empty
    for row in overlap[overlap["reservoir"].isin(["POONDI", "CHOLAVARAM", "REDHILLS", "CHEMBARAMBAKKAM"])].itertuples():
        assert history.loc[history["Date"] == row.date, row.reservoir].iloc[0] == pytest.approx(row.storage_mcft)


def test_zone_crosswalk_and_facility_locations_are_plausible() -> None:
    cw = pdp.load_csv("depot_gcc_zone_crosswalk.csv")
    if cw.empty:
        pytest.skip("no crosswalk built")
    assert cw["area_equals_zone"].mean() > 0.9  # the area->zone assumption holds for most depots
    fac = pdp.load_csv("facility_locations.csv")
    located = fac.dropna(subset=["lat"])
    assert all(pdp.in_bbox(lon, lat) for lon, lat in zip(located["lon"], located["lat"]))
    assert set(fac.loc[fac["confidence"] == "unmatched", "lat"].isna()) == {True}  # nothing guessed for unmatched records
    zones = pdp.load_gcc_zones()
    assert pdp.validate_feature_collection(zones) == 16
