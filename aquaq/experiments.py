"""Controlled sensitivity, fairness-tradeoff, scenario-suite, and QAOA scaling experiments."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from aquaq.classical_solver import solve_classical_cpsat, solve_simple_greedy_baseline
from aquaq.data.chennai_data import get_experiment_scenario_suite
from aquaq.models import ScenarioConfig
from aquaq.quantum_solver import check_quantum_dependencies, solve_quantum_qaoa
from aquaq.qubo_formulation import build_water_allocation_qubo, enumerate_qubo_exact


def run_supply_sensitivity(
    scenario: ScenarioConfig,
    multipliers: list[float] | None = None,
) -> pd.DataFrame:
    """Compare efficiency_first vs fairness_aware across varying supply scarcity levels."""
    mults = multipliers or [0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
    rows: list[dict[str, Any]] = []
    for mult in mults:
        scaled_sources = [
            replace(s, supply_mld=round(s.supply_mld * mult, 2)) for s in scenario.sources
        ]
        for policy in ("efficiency_first", "fairness_aware"):
            mod = replace(scenario, sources=scaled_sources, fairness_policy=policy)
            res = solve_classical_cpsat(mod)
            fm = res.fairness_metrics
            rows.append(
                {
                    "supply_multiplier": mult,
                    "total_supply_mld": sum(s.supply_mld for s in scaled_sources),
                    "policy": policy,
                    "status": res.status,
                    "is_feasible": res.is_feasible,
                    "unmet_essential_mld": fm.total_essential_unmet_mld if fm else None,
                    "unmet_other_mld": fm.total_other_unmet_mld if fm else None,
                    "min_essential_ratio": fm.min_essential_ratio if fm else None,
                    "mean_essential_ratio": fm.mean_essential_ratio if fm else None,
                    "range_essential_ratio": fm.range_essential_ratio if fm else None,
                    "jains_fairness_index": fm.jains_fairness_index if fm else None,
                    "runtime_sec": res.runtime_sec,
                }
            )
    return pd.DataFrame(rows)


def run_scenario_suite_benchmark(
    include_qaoa: bool = True,
    max_qubits: int = 18,
    shots: int = 1024,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate all 10 preset scenarios across Simple Baseline, OR-Tools CP-SAT, and QAOA."""
    suite = get_experiment_scenario_suite()
    qdeps = check_quantum_dependencies()
    rows: list[dict[str, Any]] = []

    for sid, sc in suite.items():
        greedy = solve_simple_greedy_baseline(sc)
        cp = solve_classical_cpsat(sc)
        qubo = build_water_allocation_qubo(sc)
        exact_res = None
        if qubo.num_qubits <= max_qubits:
            ex = enumerate_qubo_exact(qubo, max_qubits=max_qubits)
            if ex.get("status") == "OK":
                exact_res = ex["result"]

        qaoa_res = None
        if include_qaoa and qdeps.available and qubo.num_qubits <= max_qubits and cp.is_feasible:
            qaoa_res = solve_quantum_qaoa(
                sc, reps=1, shots=shots, maxiter=45, n_trials=2, max_qubits=max_qubits, seed=seed
            )

        g_fm = greedy.fairness_metrics
        c_fm = cp.fairness_metrics
        q_fm = qaoa_res.fairness_metrics if qaoa_res else None
        rows.append(
            {
                "scenario_id": sid,
                "scenario_name": sc.name,
                "policy": sc.fairness_policy,
                "total_supply_mld": sum(s.supply_mld for s in sc.sources),
                "essential_demand_mld": sum(z.essential_demand_mld for z in sc.zones),
                "greedy_feasible": greedy.is_feasible,
                "greedy_unmet_ess_mld": g_fm.total_essential_unmet_mld if g_fm else None,
                "greedy_jains": g_fm.jains_fairness_index if g_fm else None,
                "cpsat_status": cp.status,
                "cpsat_feasible": cp.is_feasible,
                "cpsat_unmet_ess_mld": c_fm.total_essential_unmet_mld if c_fm else None,
                "cpsat_jains": c_fm.jains_fairness_index if c_fm else None,
                "cpsat_runtime_sec": cp.runtime_sec,
                "qubo_qubits": qubo.num_qubits,
                "exact_qubo_energy": exact_res.objective_value if exact_res else None,
                "qaoa_status": qaoa_res.status if qaoa_res else ("SKIPPED_INFEASIBLE" if not cp.is_feasible else "SKIPPED"),
                "qaoa_feasible": qaoa_res.is_feasible if qaoa_res else None,
                "qaoa_feasible_mass": qaoa_res.stage_details.get("feasible_sample_fraction") if qaoa_res else None,
                "qaoa_unmet_ess_mld": q_fm.total_essential_unmet_mld if (qaoa_res and qaoa_res.is_feasible and q_fm) else None,
                "qaoa_energy": qaoa_res.objective_value if (qaoa_res and qaoa_res.is_feasible) else None,
                "qaoa_runtime_sec": qaoa_res.runtime_sec if qaoa_res else None,
            }
        )
    return pd.DataFrame(rows)


def run_qaoa_depth_sweep(
    scenario: ScenarioConfig,
    depths: list[int] | None = None,
    shots: int = 1024,
    maxiter: int = 50,
    n_trials: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """Benchmark QAOA depth p against exact QUBO ground state and classical CP-SAT."""
    deps = check_quantum_dependencies()
    if not deps.available:
        return pd.DataFrame(
            [{"error": f"Quantum dependencies unavailable: {deps.error_message}"}]
        )

    ps = depths or [1, 2, 3]
    cp_res = solve_classical_cpsat(scenario)
    qubo_spec = build_water_allocation_qubo(scenario)
    exact = enumerate_qubo_exact(qubo_spec)
    exact_energy = exact.get("best_energy")
    exact_ess_unmet = (
        exact["result"].fairness_metrics.total_essential_unmet_mld
        if exact.get("status") == "OK" and exact["result"].fairness_metrics
        else None
    )

    rows: list[dict[str, Any]] = []
    for p in ps:
        qres = solve_quantum_qaoa(
            scenario,
            reps=p,
            shots=shots,
            maxiter=maxiter,
            n_trials=n_trials,
            seed=seed,
        )
        fm = qres.fairness_metrics
        q_energy = qres.objective_value if qres.is_feasible else None
        gap = (
            (q_energy - exact_energy)
            if (q_energy is not None and exact_energy is not None)
            else None
        )
        rows.append(
            {
                "qaoa_depth_p": p,
                "shots": shots,
                "n_trials": n_trials,
                "num_qubits": qubo_spec.num_qubits,
                "circuit_depth": qres.stage_details.get("circuit_depth"),
                "status": qres.status,
                "feasible_found": qres.is_feasible,
                "feasible_sample_fraction": qres.stage_details.get("feasible_sample_fraction"),
                "qaoa_best_feasible_energy": q_energy,
                "exact_qubo_ground_energy": exact_energy,
                "energy_gap_to_exact": gap,
                "qaoa_unmet_essential_mld": fm.total_essential_unmet_mld if (fm and qres.is_feasible) else None,
                "exact_unmet_essential_mld": exact_ess_unmet,
                "cpsat_unmet_essential_mld": cp_res.fairness_metrics.total_essential_unmet_mld if cp_res.fairness_metrics else None,
                "qaoa_jains_index": fm.jains_fairness_index if (fm and qres.is_feasible) else None,
                "qaoa_runtime_sec": qres.runtime_sec,
                "cpsat_runtime_sec": cp_res.runtime_sec,
            }
        )
    return pd.DataFrame(rows)


def run_qaoa_shot_sweep(
    scenario: ScenarioConfig,
    shot_counts: list[int] | None = None,
    seeds: list[int] | None = None,
    reps: int = 1,
    maxiter: int = 45,
) -> pd.DataFrame:
    """Measure feasible-sample fraction and objective gap across measurement shot counts and seeds."""
    deps = check_quantum_dependencies()
    if not deps.available:
        return pd.DataFrame([{"error": f"Quantum dependencies unavailable: {deps.error_message}"}])

    s_list = shot_counts or [256, 512, 1024, 2048]
    seed_list = seeds or [42, 43, 44]
    qubo_spec = build_water_allocation_qubo(scenario)
    exact = enumerate_qubo_exact(qubo_spec)
    exact_energy = exact.get("best_energy")

    rows: list[dict[str, Any]] = []
    for sh in s_list:
        for sd in seed_list:
            qres = solve_quantum_qaoa(
                scenario, reps=reps, shots=sh, maxiter=maxiter, n_trials=1, seed=sd
            )
            q_energy = qres.objective_value if qres.is_feasible else None
            gap = (q_energy - exact_energy) if (q_energy is not None and exact_energy is not None) else None
            rows.append(
                {
                    "shots": sh,
                    "seed": sd,
                    "reps": reps,
                    "status": qres.status,
                    "feasible_found": qres.is_feasible,
                    "feasible_sample_fraction": qres.stage_details.get("feasible_sample_fraction"),
                    "qaoa_best_feasible_energy": q_energy,
                    "exact_qubo_ground_energy": exact_energy,
                    "energy_gap_to_exact": gap,
                    "runtime_sec": qres.runtime_sec,
                }
            )
    return pd.DataFrame(rows)


def analyze_qubo_scaling(
    scenario: ScenarioConfig,
    quanta_mld: list[float] | None = None,
) -> pd.DataFrame:
    """Measure how discretizing flow quantum affects CP-SAT runtime vs QUBO qubit counts."""
    qs = quanta_mld or [20.0, 10.0, 5.0, 2.0, 1.0]
    rows: list[dict[str, Any]] = []
    for q in qs:
        mod = replace(scenario, flow_quantum_mld=q)
        cp_res = solve_classical_cpsat(mod)
        qubo = build_water_allocation_qubo(mod)
        pauli_terms = len(qubo.quadratic_program.to_ising()[0]) if qubo.num_qubits <= 40 else None
        rows.append(
            {
                "flow_quantum_mld": q,
                "cpsat_status": cp_res.status,
                "cpsat_runtime_sec": cp_res.runtime_sec,
                "cpsat_unmet_essential_mld": (
                    cp_res.fairness_metrics.total_essential_unmet_mld if cp_res.fairness_metrics else None
                ),
                "qubo_total_qubits": qubo.num_qubits,
                "qubo_decision_qubits": qubo.num_decision_qubits,
                "qubo_slack_qubits": qubo.num_slack_qubits,
                "ising_pauli_terms": pauli_terms,
                "statevector_dim_2_pow_n": f"2^{qubo.num_qubits}",
                "tractable_local_sim": qubo.num_qubits <= 18,
            }
        )
    return pd.DataFrame(rows)
