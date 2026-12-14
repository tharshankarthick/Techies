# AquaQ — Assumptions, Scope Boundaries & Limitations

## 1. Operational Scope Limitation
AquaQ is strictly an educational and research decision-support simulation prototype. It has no telemetry, SCADA, PLC, valve, or pump interfaces and is **not** endorsed by CMWSSB.

## 2. Network & Data Assumptions
- **Schematic Topology:** Real neighborhood-level pipeline diameters, pumping heads, and zonal distribution losses in Chennai are not publicly available in itemized form; therefore, demonstration networks use explicitly tagged `synthetic` capacities and `estimated` zone demands.
- **CMWSSB Portal Observations:** The public CMS portal (`https://cmwssb-dev.interlaceindia.com/cmwssb_cms_gigw/lake-level`) displayed a `18/02/2025` table snapshot when inspected. AquaQ provides a local CSV snapshot plus optional safe single-request fetching with offline fallback.
- **Single-Day Horizon:** Daily allocations are computed over a 1-day planning period in MLD; multi-day reservoir depletion is computed separately via the explicit water-balance equation.

## 3. Optimization & Quantum Limitations
- **Discretization:** Flows are discretized into integer multiples of `flow_quantum_mld` ($\Delta q$). Coarser quanta reduce QUBO qubits at the expense of flow granularity.
- **QAOA Bottlenecks:** Adding inequality slack qubits causes Hilbert-space dimension $2^n$ to grow rapidly as $\Delta q$ becomes finer or network size grows. On 16 qubits, local QAOA achieves 24.9%–31.7% feasible sample mass in 3.35s–6.89s, whereas OR-Tools CP-SAT solves the same instance to proven optimality in <0.01s.
- **No Quantum Advantage Claimed:** Local quantum simulation demonstrates QUBO/QAOA behavior and trade-offs transparently; it does not demonstrate runtime or scalability superiority over classical MILP/CP-SAT solvers.
