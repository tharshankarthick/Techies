"""Charts must draw the solved allocation and the supplied data exactly, with data status kept visible."""

import pandas as pd
import pytest

from aquaq.data.forecasting_data import RESERVOIR_CAPACITY_MCFT, load_combined_levels_df, load_external_spot_checks_df
from hydraq.models.allocation_model import solve_hydraq_cpsat
from hydraq.models.scenario_engine import build_hydraq_problem
from hydraq.ui_charts import node_label, plot_flow_sankey, plot_grouped_bars, plot_reservoir_timeline


@pytest.fixture(scope="module")
def scope_b_solution():
    problem = build_hydraq_problem(scope="B")
    return problem, solve_hydraq_cpsat(problem)


def test_sankey_link_widths_equal_solved_flows(scope_b_solution) -> None:
    problem, result = scope_b_solution
    sankey = plot_flow_sankey(problem, result, highlight_link="LNK_RES_N").data[0]
    solved = {lid: f for lid, f in result.link_flows_mld.items() if f > 1e-3}
    assert sum(sankey.link.value) == pytest.approx(sum(solved.values()))
    assert len(sankey.link.value) == len(solved)
    assert sum("rgba(227,155,25" in color for color in sankey.link.color) == 1  # one highlighted feeder


def test_reservoir_timeline_separates_observed_estimated_and_outlook() -> None:
    levels = load_combined_levels_df()
    fig = plot_reservoir_timeline(levels, "POONDI", RESERVOIR_CAPACITY_MCFT, load_external_spot_checks_df())
    names = [trace.name for trace in fig.data if trace.name]
    assert any(name.startswith("Observed") for name in names)
    assert any(name.startswith("Estimated") for name in names)
    assert any(name.startswith("2026 outlook") for name in names)
    observed = next(t for t in fig.data if t.name and t.name.startswith("Observed"))
    expected = levels.loc[levels["Data_Status"] == "OBSERVED", "POONDI"].to_numpy()
    assert list(observed.y) == pytest.approx(list(expected))
    assert fig.layout.shapes[0].y0 == RESERVOIR_CAPACITY_MCFT["POONDI"]


def test_grouped_bars_keep_exact_values() -> None:
    df = pd.DataFrame({"Sector": ["A", "B", "A", "B"], "Service (%)": [90.5, 80.0, 100.0, 70.25], "Case": ["x", "x", "y", "y"]})
    fig = plot_grouped_bars(df, "Sector", "Service (%)", "Case", "t")
    assert [list(t.x) for t in fig.data] == [[90.5, 80.0], [100.0, 70.25]]


def test_node_labels_are_readable() -> None:
    assert node_label("WS_TTRO_KOYAMBEDU") == "TTRO Koyambedu"
    assert node_label("Z_PERI_GCC") == "Peri GCC"
    assert node_label("Z_IND_SRIPER") == "Industrial Sriperumbudur"
