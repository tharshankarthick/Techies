"""Smoke tests verifying all 8 HydraQ Studio navigation views and zero raw-code HTML blocks."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

NAV_PAGES = [
    "Overview",
    "Water situation",
    "Allocation model",
    "Scenario studio",
    "Policy comparison",
    "Quantum lab",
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
            assert not at.exception
            assert not [e.value for e in at.error]
            _assert_no_indented_html_markdown(at, "Quantum lab (post-click)")
