# HydraQ — 5-Minute Live Hackathon Demo Script

1. **Problem Framing (Page 1 — Overview, 45s):**
   - Point out the multi-sector challenge across 6 sectors (Households, Hospitals, Essential Public Services, Schools, Commercial, Industry) and show the safety disclaimer ("simulated planning prototype — never controls real water infrastructure").
   - Highlight the baseline TNIDB `1,015 MLD` supply vs `1,017.4 MLD` Scope A demand.

2. **Real-World Chennai Context & Provenance (Page 2 — Chennai Water Situation, 60s):**
   - Show why historical `18/02/2025` portal storage (`11,062.20 MCFT`) is strictly tagged `historical`, while `05/12/2026` DT Next (`4,829.48 MCFT / 1,020 MLD`) and `30/11/2026` NIE (`~1,200 MLD`) are preserved separately without averaging.
   - Show the integrated 2004–2020 observed + 2026 `climatology_mean` estimated reservoir trajectories with 80% uncertainty bands.

3. **Multi-Sector Demand & Quality Rules (Page 3 — Multi-Sector Demand, 45s):**
   - Toggle `Residential Norm` between `75`, `100`, and `125 LPCD` (CMDA Master Plan norms).
   - Switch Geographic Scope from `Scope A (GCC Core)` to `Scope B (Metro + Industrial Belt)` to show how Manali & Sriperumbudur SIPCOT enter separately and utilize **non-potable TTRO reclaimed water** (`105 MLD` in TTRO expansion) without touching potable household supplies.

4. **Optimisation & Stress Testing (Pages 4–6, 90s):**
   - Switch scenario to `3. Severe Drought / Weak Monsoon (-55% Lakes, +15% Demand)`.
   - Show `Fairness & Policy`: compare `Proportional` (cuts hospitals alongside non-essential demand) vs `OR-Tools CP-SAT` (keeps hospital critical minimums at `100%` and balances residential zone service ratios).
   - Toggle `Planned +215 MLD Contingency` (clearly tagged `planned`, not observed) to test contingency impact.

5. **Quantum Lab & Honest Assessment (Page 7 — Quantum Lab, 60s):**
   - Explain why city-wide continuous optimization stays classical (OR-Tools CP-SAT) while a discrete 9-qubit reserve-dispatch subproblem (`512` states) is mapped to QUBO and solved via Qiskit `QAOA`.
   - Click **Run QUBO Exact + CP-SAT + Multi-Seed QAOA Comparison** to show exact agreement (`-57.0`) at `seed=42`, variational gap at `seed=43`, feasible bitstring distribution, and honest simulator disclosure.
