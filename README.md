# AquaQ — Quantum-Assisted Water Allocation Under Scarcity

**Tagline:** Intelligent, Fair and Quantum-Inspired Water Allocation Under Scarcity  
**Competition:** Quantum Learn-a-thon 2026  
**Category:** Hybrid quantum-classical optimization for sustainable water resource management  
**Study Region:** Chennai, Tamil Nadu, India  

> **Critical Scope & Safety Disclaimer:** AquaQ is a simulation and decision-support research prototype. It **never** connects to or controls actual reservoirs, pumps, valves, pipelines, or municipal water infrastructure, and it is **not** an officially endorsed Chennai Metropolitan Water Supply and Sewerage Board (CMWSSB) system.

---

## 1. Overview & Motivation

Chennai faces recurring seasonal water stress where reservoir storage and feeder outflows fluctuate sharply across Poondi, Cholavaram, Puzhal (Red Hills), Kannankottai Thervoy Kandigai, Chembarambakkam, and Veeranam. During scarcity, ad-hoc or purely lowest-cost routing can leave peripheral neighbourhoods critically underserved even when essential household needs could be protected more equitably.

AquaQ addresses six core research questions:
1. How should limited water be allocated when daily supply falls below demand?
2. How can essential household needs receive strict priority over non-essential and agricultural demands?
3. How can allocation avoid concentrating shortages in a small number of neighbourhoods?
4. How do optimal allocations shift under supply shocks, demand surges, or pipeline disruptions?
5. How do classical (OR-Tools CP-SAT) and quantum (QUBO + QAOA) optimization compare in solution quality, feasibility rate, runtime, and scalability?
6. Under what conditions is QAOA promising, and under what conditions does it perform poorly?

---

## 2. Core Features & Architecture

- **Multi-Source Constrained Network:** Sources, optional intermediate treatment nodes (with strict flow conservation and zero double-counting), urban/agricultural demand zones, directed edges with capacities, costs, and outage toggles.
- **Essential-Needs-First & Fairness Policies:** 3-stage lexicographic OR-Tools CP-SAT optimization comparing `efficiency_first` vs `fairness_aware` (mean/min/max/range/std essential service ratios + Jain's fairness index).
- **Validated QUBO & Real Qiskit QAOA:** Bounded binary-power and one-hot encodings, analytically derived penalty bounds, exact $2^n$ enumeration verification, Qiskit `QAOA` execution on `AerSimulator` (`SamplerV2`) / `StatevectorSampler`, independent feasibility auditing of every sampled bitstring, and clearly separated post-hoc repair / classical Simulated Annealing fallback.
- **Transparent Data Provenance:** Every record is tagged `observed`, `estimated`, or `synthetic`, with explicit unit separation (`mcft` $\rightarrow$ `ML` volume vs `cusecs` $\rightarrow$ `MLD` daily flow) and reservoir water-balance calculations.
- **8-Section Interactive Streamlit Dashboard (`app.py`)** + **CLI Diagnostic (`diagnose.py`)** + **Reproducible Experiment Runner (`scripts/run_experiments.py`)**.

```text
d:\quantum\
├── app.py                              # 8-section Streamlit decision-support dashboard
├── diagnose.py                         # Environment, data, CP-SAT, QUBO & QAOA diagnostic CLI
├── requirements.txt                    # Pinned compatible dependencies
├── aquaq/
│   ├── models.py                       # Domain dataclasses, NetworkX export, DiscretizedScenario
│   ├── metrics.py                      # Independent constraint verifier & fairness metrics
│   ├── classical_solver.py             # OR-Tools CP-SAT 3-stage, Simple Greedy, Exhaustive search
│   ├── qubo_formulation.py             # QUBO builder, derived penalty bounds, 2^n verification
│   ├── quantum_solver.py               # Qiskit QAOA, circuit diagnostics, SA fallback
│   ├── experiments.py                  # 10-scenario suite, sensitivity, depth/shot/scaling sweeps
│   └── data/chennai_data.py            # CMWSSB snapshot loader, water balance, multi-file CSV/JSON I/O
├── data/
│   ├── cmwssb_lake_levels_2025_02_18.csv
│   ├── scenario_template.csv
│   └── sample/{sources.csv, demand_zones.csv, connections.csv, scenarios.json}
├── docs/
│   ├── MATHEMATICAL_MODEL.md
│   ├── QUBO_AND_QAOA.md
│   ├── DATA_DICTIONARY.md
│   ├── EXPERIMENTAL_METHODOLOGY.md
│   └── ASSUMPTIONS_AND_LIMITATIONS.md
├── scripts/run_experiments.py          # Reproducible benchmark suite runner -> results/
├── results/                            # Saved CSV/JSON outputs from executed experiments
└── tests/                              # Automated pytest suite
```

---

## 3. Technical Documentation

Detailed derivations, assumptions, and schema definitions are documented in `docs/`:
- [Mathematical Model](file:///d:/quantum/docs/MATHEMATICAL_MODEL.md) — Sets, parameters, decision variables, flow conservation, 3-stage lexicographic CP-SAT formulation, and reservoir water-balance equation.
- [QUBO and QAOA](file:///d:/quantum/docs/QUBO_AND_QAOA.md) — Binary/one-hot encodings, analytical penalty bounds, Ising conversion, QAOA execution, and raw-vs-repaired honesty policy.
- [Data Dictionary](file:///d:/quantum/docs/DATA_DICTIONARY.md) — CMWSSB `2025-02-18` observed snapshot fields, unit conversions, and separated sample CSV/JSON schemas.
- [Experimental Methodology](file:///d:/quantum/docs/EXPERIMENTAL_METHODOLOGY.md) — 10-scenario benchmark suite and fair comparison protocol.
- [Assumptions and Limitations](file:///d:/quantum/docs/ASSUMPTIONS_AND_LIMITATIONS.md) — Synthetic-data assumptions, QAOA scalability limits, ethical/operational safeguards, and future work.

---

## 4. Measured Experimental Summary (`results/`)

Executed locally (`seed=42`, `shots=1024`, `p=1..3`, Python 3.14.6, `ortools==9.15.6755`, `qiskit==2.6.3`, `qiskit-aer==0.18.4`):

- **10-Scenario Benchmark (`results/scenario_suite_benchmark.csv`):**
  - Under moderate scarcity (`02_moderate_scarcity`, 40 MLD supply vs 50 MLD essential + 10 MLD other), `OR-Tools CP-SAT` (`fairness_aware`) achieves the same minimum `10.0 MLD` essential deficit as `Simple Greedy Baseline` while raising **Jain's fairness index from `0.6667` to `0.9259`**.
  - On `10_unavoidable_infeasible_floor`, CP-SAT honestly returns `INFEASIBLE` rather than relaxing hard essential service floors.
  - Across the 9 feasible scenarios (`7`–`17` qubits), `QAOA (p=1)` finds feasible allocations on all 9 (`21.9%`–`82.5%` feasible probability mass), matching the exact QUBO optimum on 4 scenarios while exhibiting non-zero optimality gaps on harder/deeper-conflict instances (`01`, `04`, `05`, `07`, `09`).
- **QAOA Depth Sweep (`02_moderate_scarcity`, 16 qubits):** $p=1$ (`24.9%` feasible mass, `0.0` energy gap, `3.35s`), $p=2$ (`31.7%` feasible mass, `0.0` gap, `5.19s`), $p=3$ (`25.3%` feasible mass, `0.1` gap, `6.89s`), vs CP-SAT (`0.0069s`).
- **Shot-Count Sweep (`256`–`2048` shots, seeds `42, 43, 44`):** Increasing shots reduces energy gap for well-converged seeds (`42, 43` reaching `0.0–0.1` gap at `1024–2048` shots), while seed `44` remains trapped in a local minimum (`34.5–34.6` gap).
- **Scaling Bottleneck:** Refining `flow_quantum_mld` from `20` $\rightarrow$ `10` $\rightarrow$ `5` $\rightarrow$ `2` $\rightarrow$ `1` MLD expands the QUBO from `5` $\rightarrow$ `16` $\rightarrow$ `26` $\rightarrow$ `36` $\rightarrow$ `46` qubits, while CP-SAT stays under `0.01s`. No quantum advantage is claimed.

---

## 5. Installation & Usage

```powershell
# 1. Create and activate virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Verify classical, quantum, and data environment
python diagnose.py

# 3. Run automated test suite
pytest -v

# 4. Run reproducible experiments (writes to results/)
python scripts/run_experiments.py

# 5. Launch interactive 8-section Streamlit dashboard
streamlit run app.py
```

### Running Classical Optimizer Independently
```python
from aquaq.data import get_builtin_scenarios
from aquaq.classical_solver import solve_classical_cpsat

sc = get_builtin_scenarios()["chennai_small_demo"]
res = solve_classical_cpsat(sc)
print(res.status, res.fairness_metrics)
```

### Running Quantum QAOA Simulation Independently
```python
from aquaq.data import get_builtin_scenarios
from aquaq.quantum_solver import solve_quantum_qaoa

sc = get_builtin_scenarios()["chennai_small_demo"]
qres = solve_quantum_qaoa(sc, reps=1, shots=1024, seed=42)
print(qres.status, qres.stage_details["feasible_sample_fraction"], qres.zone_delivered_mld)
```
