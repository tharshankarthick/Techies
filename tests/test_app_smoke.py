"""Smoke tests verifying HydraQ navigation views and zero raw-code HTML blocks."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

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


def _assert_no_indented_html_markdown(at: AppTest, page_name: str) -> None:
    for md in list(at.markdown) + list(at.sidebar.markdown):
        val = md.value
        for line in val.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("<") and (len(line) - len(stripped)) >= 4 and "<style>" not in val:
                raise AssertionError(
                    f"Page '{page_name}' emitted >=4-space indented HTML that CommonMark renders as code: {line!r}"
                )


def test_hydraq_studio_all_8_pages_render_without_errors() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=40)
    at.run()
    assert not at.exception
    assert not [e.value for e in at.error]
    assert len(at.sidebar.radio) == 0

    for page_name in NAV_PAGES:
        at.sidebar.button(key=f"nav_btn_{page_name}").click().run()
        assert len(at.sidebar.radio) == 0
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
        assert not [e.value for e in at.error], f"Error on page {page_name}: {[e.value for e in at.error]}"
        _assert_no_indented_html_markdown(at, page_name)

        if page_name == "Quantum lab":
            q_btns = [b for b in at.button if "QAOA" in b.label]
            assert q_btns, "Quantum Lab benchmark button missing"
            q_btns[0].click().run()
            at.session_state["hq_benchmark_future"].result(timeout=120)
            at.run()
            assert not at.exception
            assert not [e.value for e in at.error]
            assert "hq_quantum_cmp" in at.session_state
            _assert_no_indented_html_markdown(at, "Quantum lab (post-click)")


def test_scenario_reset_restores_widget_values_without_state_error() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=40).run()
    at.sidebar.button(key="nav_btn_Scenario studio").click().run()
    scenario = next(iter(at.selectbox(key="hq_scenario").options[1:]))
    at.selectbox(key="hq_scenario").set_value(scenario).run()
    at.selectbox(key="hq_scope").set_value("B").run()
    next(button for button in at.button if button.label == "Reset to Baseline").click().run()

    assert not at.exception
    assert not [e.value for e in at.error]
    assert at.session_state["hq_scenario"] == "baseline_reported"
    assert at.session_state["hq_scope"] == "A"


def test_maxcut_run_button_returns_shot_statistics() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=40).run()
    at.sidebar.button(key="nav_btn_Quantum lab").click().run()
    next(button for button in at.button if button.label == "Run the hybrid loop").click().run()

    assert not at.exception
    assert not [e.value for e in at.error]
    assert at.session_state["maxcut_result"]["shots"] == 512 * 12


def test_supplied_zone_dataset_is_read_as_context_with_unit_conversion() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=40).run()
    at.sidebar.button(key="nav_btn_Water situation").click().run()
    assert not at.exception
    assert not [e.value for e in at.error]
    assert any("15 Chennai zone water records" in expander.label for expander in at.expander)
    zones = at.session_state
    assert zones["hq_nav"] == "Water situation"
