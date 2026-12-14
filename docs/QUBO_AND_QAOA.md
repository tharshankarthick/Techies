# AquaQ — QUBO Formulation & QAOA Workflow

## 1. Binary Variable Encodings
Each active flow variable $x_{e,k} \in \{0, 1, \dots, U_{e,k}\}$ (in $\Delta q$ units, with $U_{e,k} = \min(C_e, S_{\text{src}}, D_{\text{tgt},k})$) supports two selectable encodings in `aquaq/qubo_formulation.py`:

1. **Bounded Binary-Power Encoding (`binary`, default):** Uses coefficients $[1, 2, 4, \dots, r_{\text{last}}]$ summing to exactly $U_{e,k}$. Every integer in $[0, U_{e,k}]$ is representable and values cannot exceed $U_{e,k}$, avoiding extra upper-bound slack qubits.
2. **One-Hot Encoding (`onehot`, for $U_{e,k} \le 4$):** Allocates $U_{e,k} + 1$ bits $y_v \in \{0, 1\}$ with exclusivity penalty $P_{\text{oh}}(\sum_v y_v - 1)^2$ and $x_{e,k} = \sum_v v \, y_v$.

## 2. Constraint Slack Reduction & Penalties
Inequality constraints ($\sum x \le \text{RHS}$) are converted to equality penalties $(\sum x + s - \text{RHS})^2$ using binary slack variables $s \in \{0, \dots, \text{RHS}\}$ **only when** the sum of upper bounds exceeds $\text{RHS}$ and is not mathematically implied by a tighter source-supply bound. Intermediate node conservation ($\sum \text{in} - \sum \text{out} = 0$) requires zero slack bits.

## 3. Analytical Weight & Penalty Bounds
- **Essential Priority ($w_E$):** Computed strictly above the maximum possible secondary gain from other/agricultural demand, quadratic fairness swing $\lambda \binom{|J_+|}{2}$, and delivery cost swing across all supply units:
  $$w_E = \left\lceil \max(w_O, w_A) + \lambda \frac{|J_+|(|J_+|-1)}{2} + \text{max\_cost\_swing} \right\rceil + 5$$
- **Constraint Penalty ($P_{\text{const}}$):** Computed strictly above the maximum objective improvement obtainable from a 1-unit constraint violation:
  $$P_{\text{const}} = \lceil w_E + \text{max\_unit\_cost} + \lambda(|J_+| - 1) \rceil + 10$$

Keeping $P_{\text{const}}$ tight avoids ill-conditioned $10^6+$ penalty spectra in the Ising Hamiltonian.

## 4. QAOA Execution & Verification Pipeline
1. Convert `QuadraticProgram` to Ising Pauli-Z Hamiltonian $H_C = \sum_i h_i Z_i + \sum_{i<j} J_{ij} Z_i Z_j + \text{const}$.
2. Construct depth-$p$ QAOA ansatz (`qaoa_ansatz`) and optimize $2p$ angles $(\gamma, \beta)$ via `COBYLA`, `NELDER_MEAD`, or `SPSA` on `AerSimulator` (`SamplerV2`) or `StatevectorSampler`.
3. Decode bitstrings using Qiskit's little-endian ordering ($x_i = \text{bitstring}[-1-i]$).
4. Run `verify_allocation()` independently on **every** measured bitstring, reporting:
   - `feasible_sample_fraction` (probability mass of physically feasible bitstrings),
   - `raw_candidate` (lowest-energy raw bitstring even if infeasible),
   - best feasible sampled candidate (`FEASIBLE_SAMPLED`), or `NO_FEASIBLE_SOLUTION_SAMPLED` if none exist.
5. Repaired candidates (`allow_posthoc_repair=True`) are always stored separately in `repaired_result` and never presented as raw QAOA output.
