"""Reproducible experiment runner saving CSV and JSON outputs under results/."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

# Ensure project root is importable when invoked as python scripts/run_experiments.py
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aquaq.data.chennai_data import get_builtin_scenarios
from aquaq.experiments import (
    analyze_qubo_scaling,
    run_qaoa_depth_sweep,
    run_qaoa_shot_sweep,
    run_scenario_suite_benchmark,
    run_supply_sensitivity,
)


def main() -> int:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    sc = get_builtin_scenarios()["chennai_small_demo"]

    print("[1/5] Running 10-scenario benchmark suite...")
    df_suite = run_scenario_suite_benchmark(include_qaoa=True, shots=1024, seed=42)
    df_suite.to_csv(results_dir / "scenario_suite_benchmark.csv", index=False)

    print("[2/5] Running supply sensitivity sweep...")
    df_supply = run_supply_sensitivity(sc, [0.5, 0.75, 1.0, 1.25])
    df_supply.to_csv(results_dir / "supply_sensitivity.csv", index=False)

    print("[3/5] Running QAOA depth sweep (p=1,2,3)...")
    df_depth = run_qaoa_depth_sweep(sc, depths=[1, 2, 3], shots=1024, maxiter=50, n_trials=2, seed=42)
    df_depth.to_csv(results_dir / "qaoa_depth_sweep.csv", index=False)

    print("[4/5] Running QAOA shot-count & multi-seed sweep...")
    df_shots = run_qaoa_shot_sweep(sc, shot_counts=[256, 512, 1024, 2048], seeds=[42, 43, 44], reps=1)
    df_shots.to_csv(results_dir / "qaoa_shot_sweep.csv", index=False)

    print("[5/5] Running QUBO discretization scaling analysis...")
    df_scale = analyze_qubo_scaling(sc, quanta_mld=[20.0, 10.0, 5.0, 2.0, 1.0])
    df_scale.to_csv(results_dir / "qubo_scaling.csv", index=False)

    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_scenario": sc.id,
        "seed": 42,
        "artifacts": [
            "scenario_suite_benchmark.csv",
            "supply_sensitivity.csv",
            "qaoa_depth_sweep.csv",
            "qaoa_shot_sweep.csv",
            "qubo_scaling.csv",
        ],
    }
    (results_dir / "experiment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved all reproducible experiment outputs to {results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
