# AquaQ — Experimental Methodology

## 1. Fair Comparison Protocol
All solvers (Simple Greedy Baseline, OR-Tools CP-SAT, Exact QUBO Enumeration, QAOA, and Simulated Annealing Fallback) receive the exact same `ScenarioConfig` and `DiscretizedScenario` (`flow_quantum_mld` consistently floored for supply/capacity and rounded for demand).

## 2. Scenario Suite (`data/sample/scenarios.json`)
1. `01_normal_surplus`: Supply exceeds total demand.
2. `02_moderate_scarcity`: 40 MLD supply vs 50 MLD essential + 10 MLD other.
3. `03_severe_scarcity`: 20 MLD supply (50% reduction).
4. `04_increased_essential`: 1.5x essential demand surge.
5. `05_increased_other`: 2.0x non-essential demand surge (tests essential priority).
6. `06_single_source_drop`: 50% supply loss at `S1`.
7. `07_disabled_connection`: Primary edge `E1` disabled (`active=False`).
8. `08_reduced_pipe_capacity`: 50% pipeline capacity reduction across all corridors.
9. `09_efficiency_policy`: `efficiency_first` vs `fairness_aware` comparison.
10. `10_unavoidable_infeasible_floor`: Hard 100% essential floor under scarcity (tests honest `INFEASIBLE` reporting).

## 3. Reproducibility & Saved Outputs
Run `python scripts/run_experiments.py` to regenerate all CSV and JSON artifacts in `results/` with recorded UTC timestamps and deterministic random seeds (`seed=42`, multi-seed `[42, 43, 44]`).
