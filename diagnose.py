"""Diagnostic CLI to verify AquaQ classical, quantum, QUBO, and data components."""

from __future__ import annotations

import importlib
import platform
import sys

from aquaq.classical_solver import solve_classical_cpsat
from aquaq.data.chennai_data import get_builtin_scenarios, load_cmwssb_snapshot_df
from aquaq.quantum_solver import check_quantum_dependencies, solve_quantum_qaoa
from aquaq.qubo_formulation import build_water_allocation_qubo, enumerate_qubo_exact


def main() -> int:
    print("=" * 72)
    print("AquaQ Environment & Solver Diagnostic")
    print("=" * 72)
    print(f"Python      : {sys.version.split()[0]} ({platform.platform()})")

    core_pkgs = [
        "streamlit",
        "ortools",
        "numpy",
        "pandas",
        "plotly",
        "networkx",
        "scipy",
        "pytest",
    ]
    all_ok = True
    print("\n[1] Core & Classical Packages")
    for pkg in core_pkgs:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg:14s} {ver}")
        except Exception as exc:
            print(f"  [FAIL] {pkg:14s} {exc}")
            all_ok = False

    print("\n[2] Quantum Stack")
    qdeps = check_quantum_dependencies()
    if qdeps.available:
        print(f"  [OK] qiskit              {qdeps.qiskit_version}")
        print(f"  [OK] qiskit-optimization {qdeps.qiskit_optimization_version}")
        print(f"  [OK] qiskit-aer          {qdeps.qiskit_aer_version}")
    else:
        print(f"  [WARN] Quantum dependencies missing: {qdeps.missing_packages}")
        print(f"         Install with: {qdeps.install_instructions}")

    print("\n[3] Chennai CMWSSB Snapshot Data")
    try:
        df = load_cmwssb_snapshot_df()
        print(
            f"  [OK] Loaded {len(df)} reservoir rows (date={df['observation_date'].iloc[0]}, "
            f"total_storage={df['storage_mcft'].sum():.1f} mcft, "
            f"total_outflow={df['outflow_mld'].sum():.1f} MLD)"
        )
    except Exception as exc:
        print(f"  [FAIL] Could not load CMWSSB snapshot CSV: {exc}")
        all_ok = False

    print("\n[4] Classical Baseline (OR-Tools CP-SAT) on Chennai Benchmark")
    sc = get_builtin_scenarios()["chennai_small_demo"]
    cp_res = solve_classical_cpsat(sc)
    if cp_res.is_feasible and cp_res.fairness_metrics:
        fm = cp_res.fairness_metrics
        print(
            f"  [OK] Status={cp_res.status}, Runtime={cp_res.runtime_sec:.4f}s, "
            f"EssUnmet={fm.total_essential_unmet_mld:.1f} MLD, "
            f"Jain={fm.jains_fairness_index:.4f}"
        )
    else:
        print(f"  [FAIL] Classical solver failed: {cp_res.status} {cp_res.error_message}")
        all_ok = False

    if qdeps.available:
        print("\n[5] QUBO Exact Verification & Qiskit QAOA Smoke Test")
        try:
            qubo = build_water_allocation_qubo(sc)
            exact = enumerate_qubo_exact(qubo)
            eres = exact["result"]
            print(
                f"  [OK] QUBO qubits={qubo.num_qubits} (dec={qubo.num_decision_qubits}, "
                f"slk={qubo.num_slack_qubits}), ExactGS feasible={eres.is_feasible}, "
                f"EssUnmet={eres.fairness_metrics.total_essential_unmet_mld:.1f} MLD"
            )
            qaoa_res = solve_quantum_qaoa(sc, reps=1, shots=512, maxiter=40, n_trials=1, seed=42)
            print(
                f"  [OK] QAOA status={qaoa_res.status}, feasible={qaoa_res.is_feasible}, "
                f"feasible_mass={qaoa_res.stage_details.get('feasible_sample_fraction', 0.0):.3f}, "
                f"runtime={qaoa_res.runtime_sec:.2f}s"
            )
        except Exception as exc:
            print(f"  [FAIL] Quantum verification error: {exc}")
            all_ok = False

    print("\n" + "=" * 72)
    print("Diagnostic Result:", "PASS" if all_ok else "ISSUES DETECTED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
