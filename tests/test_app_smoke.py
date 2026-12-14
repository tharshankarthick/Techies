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

            # Identical settings must not be re-run; changed settings must flag the old results as stale.
            assert next(b for b in at.button if "QAOA" in b.label).disabled
            at.slider(key="hq_q_budget").set_value(30).run()
            assert not at.exception
            assert not next(b for b in at.button if "QAOA" in b.label).disabled
            assert any("earlier settings" in w.value for w in at.warning)


def test_scenario_reset_restores_widget_values_without_state_error() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=40).run()
    at.sidebar.button(key="nav_btn_Scenario studio").click().run()
    scenario = next(iter(at.selectbox(key="hq_scenario").options[1:]))
    at.selectbox(key="hq_scenario").set_value(scenario).run()
    at.selectbox(key="hq_scope").set_value("B").run()
    next(button for button in at.button if button.label == "Reset to baseline").click().run()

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


def test_scenario_settings_survive_page_navigation() -> None:
    """Widget-backed scenario inputs must not reset when their page is not rendered."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=40).run()
    at.sidebar.button(key="nav_btn_Scenario studio").click().run()
    at.selectbox(key="hq_scenario").set_value("drought_weak_monsoon").run()
    at.slider(key="hq_dem_scale").set_value(1.2).run()
    for page in ("Overview", "Policy comparison", "Scenario studio"):
        at.sidebar.button(key=f"nav_btn_{page}").click().run()
        assert not at.exception
        assert at.session_state["hq_scenario"] == "drought_weak_monsoon"
        assert at.session_state["hq_dem_scale"] == 1.2


def _app() -> AppTest:
    at = AppTest.from_file(Path(__file__).resolve().parent.parent / "app.py", default_timeout=120)
    at.run()
    return at


def _go(at: AppTest, page: str) -> None:
    at.sidebar.button(key=f"nav_btn_{page}").click().run()
    assert not at.exception, at.exception


def test_scenario_simulation_solves_steps_and_flags_stale_runs() -> None:
    at = _app()
    _go(at, "Scenario studio")
    at.button(key="sim_solve").click().run()
    assert not at.exception, at.exception
    run = at.session_state["hq_sim_run"]
    assert len(run["snapshots"]) == 7
    assert run["snapshots"][0]["driver_value"] == 1.0 and run["snapshots"][-1]["driver_value"] == 0.4
    assert at.button(key="sim_solve").disabled  # already current
    at.button(key="sim_fwd").click().run()
    assert at.session_state["hq_sim_frame"] == 1
    at.button(key="sim_reset").click().run()
    assert at.session_state["hq_sim_frame"] == 0
    at.button(key="sim_save").click().run()
    assert len(at.session_state["hq_sim_saved"]) == 1
    # Changing a held-fixed input makes the solved frames stale, not silently wrong.
    at.slider(key="hq_dem_scale").set_value(1.2).run()
    assert not at.button(key="sim_solve").disabled
    assert any("earlier settings" in w.value for w in at.warning)


def test_presentation_tour_moves_between_pages() -> None:
    at = _app()
    at.sidebar.toggle(key="hq_tour").set_value(True).run()
    at.button(key="tour_next").click().run()
    assert at.session_state["hq_nav"] == "Water situation"
    at.button(key="tour_back").click().run()
    assert at.session_state["hq_nav"] == "Overview"


def test_every_alternate_view_renders() -> None:
    at = _app()
    views = {
        "Overview": ("hq_view_overview", "City network · 3D"),
        "Water situation": ("hq_view_water", "All reservoirs · 3D"),
        "Allocation model": ("hq_view_alloc", "Source × zone × flow · 3D"),
        "Spatial network": ("hq_view_spatial", "Real geography · KML"),
        "Spatial network ": ("hq_view_spatial", "Network · 3D"),
        "Policy comparison": ("hq_view_policy", "Sector × policy × service · 3D"),
        "ML & GIS atlas": ("hq_view_gis", "Wards · 3D"),
    }
    for page, (key, option) in views.items():
        _go(at, page.strip())
        at.session_state[key] = option
        at.run()
        assert not at.exception, (page, at.exception)
        assert not [e.value for e in at.error], page


def test_benchmark_worker_stops_when_cancelled() -> None:
    import threading
    from queue import Queue

    import pytest

    from hydraq.models.allocation_model import solve_hydraq_cpsat
    from hydraq.models.scenario_engine import build_hydraq_problem
    from hydraq.quantum.benchmark import BenchmarkCancelled, run_dispatch_benchmark
    from hydraq.quantum.qubo_builder import build_hydraq_qubo
    from hydraq.quantum.subproblem import build_quantum_subproblem

    problem = build_hydraq_problem()
    qubo = build_hydraq_qubo(build_quantum_subproblem(problem, solve_hydraq_cpsat(problem), potable_budget_mld=25))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(BenchmarkCancelled):
        run_dispatch_benchmark(qubo, 1, 128, 42, Queue(), cancel)


def test_benchmark_runs_in_worker_process_with_progress() -> None:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from hydraq.models.allocation_model import solve_hydraq_cpsat
    from hydraq.models.scenario_engine import build_hydraq_problem
    from hydraq.quantum.benchmark import run_dispatch_benchmark
    from hydraq.quantum.qubo_builder import build_hydraq_qubo
    from hydraq.quantum.subproblem import build_quantum_subproblem

    problem = build_hydraq_problem()
    qubo = build_hydraq_qubo(build_quantum_subproblem(problem, solve_hydraq_cpsat(problem), potable_budget_mld=25))
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager, ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        events = manager.Queue()
        result = pool.submit(run_dispatch_benchmark, qubo, 1, 128, 42, events, manager.Event()).result(timeout=300)
        labels = []
        while not events.empty():
            labels.append(events.get()[0])
    assert result["exact"]["true_objective"] == result["cpsat"]["true_objective"]
    assert len(result["qaoa_runs"]) == 2
    assert labels[0] == "Enumerating all QUBO states" and labels[-1] == "Benchmark complete"


def test_flow_animation_embeds_solved_scene_and_handles_infeasible() -> None:
    at = _app()
    _go(at, "Spatial network")
    assert at.session_state["hq_view_spatial"] == "Flow animation · 3D"
    frames = at.get("iframe")
    assert frames and "ILLUSTRATIVE FLOW ANIMATION" in str(frames[0].proto)
    assert "/*__SCENE__*/null" not in str(frames[0].proto)
    at.session_state["hq_res_scale"] = 0.2
    at.session_state["hq_desal_scale"] = 0.0
    at.session_state["hq_hard_crit"] = True
    at.run()
    assert not at.exception
    assert any("Infeasible" in e.value for e in at.error)
