# AquaQ — Mathematical Optimization Model

## 1. Sets and Indices
- $I$: Water sources or reservoir feeders.
- $M$: Intermediate treatment plants / junctions.
- $J$: Service demand zones (urban or separately enabled agricultural).
- $E \subseteq (I \cup M) \times (M \cup J)$: Directed delivery connections.
- $K = \{\text{essential } (E), \text{ other } (O), \text{ agricultural } (A)\}$: Demand categories.

## 2. Parameters
- $S_i \ge 0$: Daily available supply at source $i \in I$ (MLD).
- $C_m \ge 0$: Optional throughput limit at intermediate node $m \in M$ (MLD), with optional retention $(1 - \ell_m)$.
- $D_j^k \ge 0$: Daily demand in zone $j \in J$ for category $k \in K$ (MLD).
- $C_e \ge 0$: Capacity of connection $e \in E$ (MLD), or $0$ when disabled (`active = False`).
- $c_e \ge 0$: Unit delivery cost on connection $e$.
- $\Delta q > 0$: Discretization flow quantum (MLD per integer unit).
- $w_O, w_A$: Shortage weights for non-essential and agricultural categories.
- $\lambda \ge 0$: Fairness penalty coefficient.

## 3. Decision Variables
- $x_e^k \in \mathbb{Z}_{\ge 0} \cdot \Delta q$: Flow on edge $e$ allocated to category $k$.
- $d_j^k = \sum_{e \in \text{in}(j)} x_e^k$: Water delivered to zone $j$ for category $k$.
- $u_j^k = D_j^k - d_j^k \ge 0$: Unmet demand in zone $j$ for category $k$.

## 4. Physical Constraints
1. **Source Supply:** $\sum_{e \in \text{out}(i)} \sum_{k \in K} x_e^k \le S_i, \quad \forall i \in I$.
2. **Connection Capacity:** $\sum_{k \in K} x_e^k \le C_e \cdot \mathbb{I}[\text{active}(e)], \quad \forall e \in E$.
3. **Intermediate Flow Conservation (No Double-Counting):**
   $$\sum_{e \in \text{in}(m)} x_e^k = \sum_{e \in \text{out}(m)} x_e^k, \quad \forall m \in M, k \in K$$
   (with $\sum_{\text{out}} x_e^k = (1 - \ell_m)\sum_{\text{in}} x_e^k$ when losses are enabled).
4. **Demand Balance & Non-Over-Allocation:** $d_j^k + u_j^k = D_j^k,\; 0 \le d_j^k \le D_j^k,\; \forall j \in J, k \in K$.
5. **Optional Hard Essential Floor:** $d_j^E \ge \text{min\_ratio}_j \cdot D_j^E$. If unsatisfiable, the solver reports `INFEASIBLE` with diagnostic conflicts rather than relaxing constraints.

## 5. Lexicographic 3-Stage Priority (OR-Tools CP-SAT)
1. **Stage 1:** Minimize $\sum_{j \in J} u_j^E$ to obtain $U_E^*$.
2. **Stage 2:** Enforce $\sum_{j \in J} u_j^E \le U_E^*$, then minimize $w_O \sum_j u_j^O + w_A \sum_j u_j^A$ to obtain $U_{OA}^*$.
3. **Stage 3:** Enforce Stages 1 & 2, then optimize either:
   - `efficiency_first`: minimize $\sum_{e,k} c_e x_e^k$.
   - `fairness_aware`: define integer-scaled essential service ratios $r_j = \lfloor 1000 \cdot d_j^E / D_j^E \rfloor$ for $j \in J_+ = \{j : D_j^E > 0\}$, and minimize $\lambda_{\text{scaled}}\big((r_{\max} - r_{\min}) + \sum_{a < b} |r_a - r_b|\big) + \sum_{e,k} c_e x_e^k$.

## 6. Reservoir Water-Balance Equation
Storage volume $S_t$ (converted from `mcft` via `1 mcft = 28.316846592 ML`) is strictly distinguished from daily flow rates $Q_{\text{in}}, Q_{\text{out}}$ (converted from `cusecs` via `1 cusec = 2.44657555 MLD`):
$$S_{t + \Delta t} = \max\!\big(0,\; S_t + (Q_{\text{in}} - Q_{\text{out}} - Q_{\text{evap}})\cdot \Delta t\big)$$
