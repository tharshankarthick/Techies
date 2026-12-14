"""Tests for HydraQ multi-sector CP-SAT optimizer, quality compatibility, baselines, and 11 scenarios."""

import math

from hydraq.data_pipeline.loader import load_hydraq_bundle
from hydraq.models.allocation_model import solve_hydraq_cpsat
from hydraq.models.policy_baselines import (
    solve_priority_first_baseline,
    solve_proportional_baseline,
)
from hydraq.models.scenario_engine import SCENARIO_DEFINITIONS, build_hydraq_problem
from hydraq.models.water_network import is_quality_compatible


def test_quality_compatibility_blocks_nonpotable_and_unknown_for_potable_use() -> None:
    assert is_quality_compatible("potable", "potable_use")
    assert is_quality_compatible("potable", "nonpotable_use")
    assert not is_quality_compatible("treated_nonpotable", "potable_use")
    assert is_quality_compatible("treated_nonpotable", "nonpotable_use")
    assert not is_quality_compatible("raw", "potable_use")
    assert not is_quality_compatible("unknown", "potable_use")


def test_scope_a_excludes_industrial_corridors_and_scope_b_uses_ttro() -> None:
    b = load_hydraq_bundle()
    pa = build_hydraq_problem(b, "baseline_reported", scope="A")
    pb = build_hydraq_problem(b, "ttro_expansion_reuse", scope="B")

    assert "Z_IND_MANALI" not in pa.active_zone_ids()
    assert "Z_IND_MANALI" in pb.active_zone_ids()

    res_a = solve_hydraq_cpsat(pa)
    res_b = solve_hydraq_cpsat(pb)
    assert res_a.is_feasible and not res_a.violations
    assert res_b.is_feasible and not res_b.violations
    assert res_a.fairness is not None and res_b.fairness is not None
    assert res_a.fairness.nonpotable_ttro_used_mld == 0.0
    assert res_b.fairness.nonpotable_ttro_used_mld > 0.0


def test_critical_hospitals_protected_under_severe_drought() -> None:
    b = load_hydraq_bundle()
    drought = build_hydraq_problem(b, "drought_weak_monsoon", scope="A")
    cp = solve_hydraq_cpsat(drought)
    prop = solve_proportional_baseline(drought)

    assert cp.is_feasible and prop.is_feasible
    assert cp.fairness is not None and prop.fairness is not None
    cp_hosp_cov = cp.fairness.sector_critical_coverage["hospitals"] or 0.0
    prop_hosp_cov = prop.fairness.sector_critical_coverage["hospitals"] or 0.0
    assert cp_hosp_cov >= prop_hosp_cov
    assert math.isclose(cp_hosp_cov, 1.0, abs_tol=1e-4)


def test_hard_critical_floor_reports_infeasible_honestly_under_extreme_cut() -> None:
    b = load_hydraq_bundle()
    extreme = build_hydraq_problem(b, "baseline_reported", scope="A", reservoir_scale=0.1, desal_scale=0.1)
    res = solve_hydraq_cpsat(extreme, enforce_hard_critical_floors=True)
    assert not res.is_feasible
    assert res.status == "INFEASIBLE"
    assert "Hard critical-minimum" in res.error_message


def test_all_11_scenarios_and_baselines_run_reproducibly() -> None:
    b = load_hydraq_bundle()
    for sid in SCENARIO_DEFINITIONS:
        prob = build_hydraq_problem(b, sid)
        cp1 = solve_hydraq_cpsat(prob)
        cp2 = solve_hydraq_cpsat(prob)
        prop = solve_proportional_baseline(prob)
        pri = solve_priority_first_baseline(prob)

        assert cp1.is_feasible and cp1.status in ("OPTIMAL", "FEASIBLE")
        if sid in ("baseline_reported", "drought_weak_monsoon"):
            assert cp1.is_optimal
        assert not cp1.violations
        assert not prop.violations and not pri.violations
        assert cp1.fairness is not None and cp2.fairness is not None
        assert math.isclose(cp1.fairness.total_delivered_mld, cp2.fairness.total_delivered_mld)
