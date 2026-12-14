"""Real Qiskit QAOA quantum optimization workflow, circuit diagnostics, and clearly labeled fallbacks."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import sys
import time
from typing import Any, Literal

import numpy as np

from aquaq.metrics import compute_fairness_metrics, verify_allocation
from aquaq.models import AllocationResult, CATEGORIES, DemandCategory, ScenarioConfig
from aquaq.qubo_formulation import QuboEncoding, WaterAllocationQUBO, build_water_allocation_qubo

QuantumOptimizerName = Literal["COBYLA", "NELDER_MEAD", "SPSA"]
SimulatorBackendName = Literal["aer_simulator", "statevector_sampler"]


@dataclass
class QuantumDependencyStatus:
    """Verification report for installed quantum simulation packages."""

    available: bool
    qiskit_version: str = ""
    qiskit_optimization_version: str = ""
    qiskit_aer_version: str = ""
    missing_packages: list[str] = field(default_factory=list)
    error_message: str = ""
    install_instructions: str = (
        "pip install qiskit qiskit-optimization qiskit-aer"
    )


def check_quantum_dependencies() -> QuantumDependencyStatus:
    """Check whether Qiskit, Qiskit Optimization, and Qiskit Aer are importable."""
    import importlib.metadata
    import importlib.util

    missing: list[str] = []
    q_ver = qopt_ver = aer_ver = ""
    errors: list[str] = []

    checks = [
        ("qiskit", "qiskit"),
        ("qiskit_optimization", "qiskit-optimization"),
        ("qiskit_aer", "qiskit-aer"),
    ]
    versions: dict[str, str] = {}
    for mod_name, dist_name in checks:
        try:
            spec = importlib.util.find_spec(mod_name)
            if spec is None:
                missing.append(dist_name)
                errors.append(f"{dist_name}: module '{mod_name}' not found")
            else:
                try:
                    versions[dist_name] = importlib.metadata.version(dist_name)
                except importlib.metadata.PackageNotFoundError:
                    versions[dist_name] = "installed"
        except Exception as exc:
            missing.append(dist_name)
            errors.append(f"{dist_name}: {exc}")

    q_ver = versions.get("qiskit", "")
    qopt_ver = versions.get("qiskit-optimization", "")
    aer_ver = versions.get("qiskit-aer", "")

    return QuantumDependencyStatus(
        available=len(missing) == 0,
        qiskit_version=q_ver,
        qiskit_optimization_version=qopt_ver,
        qiskit_aer_version=aer_ver,
        missing_packages=missing,
        error_message="; ".join(errors),
    )


def _repair_allocation_greedy(
    scenario: ScenarioConfig,
    raw_flows_mld: dict[str, dict[DemandCategory, float]],
) -> AllocationResult:
    """Explicit post-hoc projection of an infeasible candidate onto physical constraints.

    Always returned separately as `repaired_result` (never disguised as raw QAOA output).
    Preserves essential flows before other/agricultural flows, trims excess above zone
    demands, trims edge capacities, trims source supply limits, and enforces intermediate
    conservation by capping outgoing flows to incoming supply.
    """
    t0 = time.perf_counter()
    q = scenario.flow_quantum_mld
    flows = {
        e.id: {c: max(0.0, float(raw_flows_mld.get(e.id, {}).get(c, 0.0))) for c in CATEGORIES}
        for e in scenario.edges
    }

    # 1. Zero out disabled edges and disabled categories
    enabled = set(scenario.enabled_categories())
    for e in scenario.edges:
        for c in CATEGORIES:
            if not e.active or c not in enabled:
                flows[e.id][c] = 0.0

    # Priority order for trimming: agricultural -> other -> essential
    trim_order: list[DemandCategory] = ["agricultural", "other", "essential"]

    def _trim_edge_group(edge_ids: list[str], limit_mld: float, cats_to_trim: list[DemandCategory]) -> None:
        current = sum(flows[eid][c] for eid in edge_ids for c in cats_to_trim)
        excess = current - limit_mld
        if excess <= 1e-9:
            return
        for c in trim_order:
            if c not in cats_to_trim:
                continue
            for eid in reversed(edge_ids):
                if excess <= 1e-9:
                    break
                take = min(flows[eid][c], excess)
                # Snap down to quantum steps cleanly
                steps = math.ceil((take - 1e-9) / q) if q > 0 else 0
                cut = min(flows[eid][c], steps * q) if q > 0 else take
                flows[eid][c] -= cut
                excess -= cut

    # 2. Enforce edge capacities
    for e in scenario.edges:
        if e.active:
            _trim_edge_group([e.id], e.capacity_mld, list(enabled))

    # 3. Enforce source supply limits
    for s in scenario.sources:
        out_ids = [e.id for e in scenario.edges if e.source_id == s.id]
        _trim_edge_group(out_ids, s.supply_mld, list(enabled))

    # 4. Enforce intermediate node conservation (trim excess out or excess in)
    for m in scenario.intermediate_nodes:
        in_edges = [e.id for e in scenario.edges if e.target_id == m.id]
        out_edges = [e.id for e in scenario.edges if e.source_id == m.id]
        if m.capacity_mld is not None:
            _trim_edge_group(in_edges, m.capacity_mld, list(enabled))
        for c in enabled:
            in_sum = sum(flows[eid][c] for eid in in_edges)
            out_sum = sum(flows[eid][c] for eid in out_edges)
            if out_sum > in_sum + 1e-9:
                _trim_edge_group(out_edges, in_sum, [c])
            elif in_sum > out_sum + 1e-9:
                _trim_edge_group(in_edges, out_sum, [c])

    # 5. Enforce zone demand upper bounds
    for z in scenario.zones:
        in_ids = [e.id for e in scenario.edges if e.target_id == z.id]
        for c in enabled:
            _trim_edge_group(in_ids, z.demand_for_category(c), [c])

    is_feasible, violations, z_del, z_unm, z_rat = verify_allocation(scenario, flows)
    fm = compute_fairness_metrics(scenario, z_del, z_unm, z_rat)
    return AllocationResult(
        solver_name="Post-Hoc Repaired QAOA Candidate",
        status="REPAIRED_FEASIBLE" if is_feasible else "REPAIR_INFEASIBLE",
        is_feasible=is_feasible,
        is_optimal=False,
        objective_value=None,
        edge_flows_mld=flows,
        zone_delivered_mld=z_del,
        zone_unmet_mld=z_unm,
        zone_service_ratios=z_rat,
        fairness_metrics=fm,
        violations=violations,
        runtime_sec=time.perf_counter() - t0,
        stage_details={"repair_procedure": "Greedy essential-preserving projection onto capacity/supply/demand limits."},
    )


def solve_quantum_qaoa(
    scenario: ScenarioConfig,
    reps: int = 1,
    shots: int = 1024,
    optimizer_name: QuantumOptimizerName = "COBYLA",
    maxiter: int = 50,
    n_trials: int = 2,
    encoding: QuboEncoding = "binary",
    simulator_backend: SimulatorBackendName = "aer_simulator",
    max_qubits: int = 18,
    allow_posthoc_repair: bool = False,
    seed: int | None = None,
) -> AllocationResult:
    """Execute genuine QAOA on a local Qiskit simulator for the water allocation QUBO."""
    t0 = time.perf_counter()
    deps = check_quantum_dependencies()
    if not deps.available:
        return AllocationResult(
            solver_name="Qiskit QAOA",
            status="DEPENDENCY_UNAVAILABLE",
            is_feasible=False,
            is_optimal=False,
            objective_value=None,
            edge_flows_mld={},
            zone_delivered_mld={},
            zone_unmet_mld={},
            zone_service_ratios={},
            fairness_metrics=None,
            violations=[],
            runtime_sec=time.perf_counter() - t0,
            error_message=(
                f"Quantum dependencies unavailable ({deps.error_message}). "
                f"Install with: {deps.install_instructions}"
            ),
        )

    run_seed = int(scenario.seed if seed is None else seed)

    try:
        qubo_spec = build_water_allocation_qubo(scenario, encoding=encoding)
    except Exception as exc:
        return AllocationResult(
            solver_name="Qiskit QAOA",
            status="QUBO_BUILD_ERROR",
            is_feasible=False,
            is_optimal=False,
            objective_value=None,
            edge_flows_mld={},
            zone_delivered_mld={},
            zone_unmet_mld={},
            zone_service_ratios={},
            fairness_metrics=None,
            violations=[],
            runtime_sec=time.perf_counter() - t0,
            error_message=str(exc),
        )

    n_qubits = qubo_spec.num_qubits
    if n_qubits == 0:
        return AllocationResult(
            solver_name="Qiskit QAOA",
            status="TRIVIAL_EMPTY_QUBO",
            is_feasible=False,
            is_optimal=False,
            objective_value=None,
            edge_flows_mld={},
            zone_delivered_mld={},
            zone_unmet_mld={},
            zone_service_ratios={},
            fairness_metrics=None,
            violations=[],
            runtime_sec=time.perf_counter() - t0,
            error_message="QUBO has 0 decision variables (no active positive-capacity edges/demands).",
        )

    if n_qubits > max_qubits:
        return AllocationResult(
            solver_name="Qiskit QAOA",
            status="TOO_MANY_QUBITS",
            is_feasible=False,
            is_optimal=False,
            objective_value=None,
            edge_flows_mld={},
            zone_delivered_mld={},
            zone_unmet_mld={},
            zone_service_ratios={},
            fairness_metrics=None,
            violations=[],
            runtime_sec=time.perf_counter() - t0,
            solver_params={
                "num_qubits": n_qubits,
                "max_qubits": max_qubits,
                "decision_qubits": qubo_spec.num_decision_qubits,
                "slack_qubits": qubo_spec.num_slack_qubits,
            },
            error_message=(
                f"QUBO requires {n_qubits} qubits (decision={qubo_spec.num_decision_qubits}, "
                f"slack={qubo_spec.num_slack_qubits}), exceeding the local simulator cap of "
                f"{max_qubits} qubits. Increase flow_quantum_mld or run the clearly labeled "
                "Simulated Annealing fallback."
            ),
        )

    from qiskit.circuit.library import qaoa_ansatz
    from qiskit.primitives import StatevectorSampler
    from qiskit_optimization.minimum_eigensolvers import QAOA
    from qiskit_optimization.optimizers import COBYLA, NELDER_MEAD, SPSA

    effective_backend = simulator_backend
    aer_note = ""
    if simulator_backend == "aer_simulator" and sys.version_info >= (3, 14):
        effective_backend = "statevector_sampler"
        aer_note = "Qiskit StatevectorSampler selected for Python 3.14+ compatibility; simulated locally."
    elif simulator_backend == "aer_simulator":
        try:
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
            from qiskit_aer import AerSimulator
            from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
        except Exception as exc:
            effective_backend = "statevector_sampler"
            aer_note = f"AerSimulator unavailable in current process ({exc}); executed via Qiskit StatevectorSampler."

    ising_op, ising_offset = qubo_spec.quadratic_program.to_ising()

    # Inspect actual QAOA circuit depth and gate counts
    sample_ansatz = qaoa_ansatz(ising_op, reps=reps).decompose()
    circuit_depth = int(sample_ansatz.depth())
    gate_counts = {str(k): int(v) for k, v in sample_ansatz.count_ops().items()}

    def _make_optimizer() -> Any:
        if optimizer_name == "NELDER_MEAD":
            return NELDER_MEAD(maxiter=maxiter)
        if optimizer_name == "SPSA":
            return SPSA(maxiter=maxiter)
        return COBYLA(maxiter=maxiter)

    rng = np.random.default_rng(run_seed)

    best_feasible_candidate: dict[str, Any] | None = None
    best_raw_candidate: dict[str, Any] | None = None
    trial_summaries: list[dict[str, Any]] = []
    best_trial_trace: list[dict[str, float]] = []
    best_trial_energy = float("inf")
    total_feasible_prob_mass = 0.0
    all_sampled_rows: list[dict[str, Any]] = []

    for trial in range(max(1, int(n_trials))):
        trial_seed = run_seed + trial
        init_point = rng.uniform(-np.pi, np.pi, size=2 * reps)
        trace: list[dict[str, float]] = []

        def _callback(eval_count: int, params: np.ndarray, mean_val: float, metadata: dict[str, Any]) -> None:
            trace.append({"eval": float(eval_count), "ising_energy": float(np.real(mean_val))})

        if effective_backend == "statevector_sampler":
            sampler = StatevectorSampler(seed=trial_seed, default_shots=shots)
            pm = None
        else:
            aer_backend = AerSimulator(seed_simulator=trial_seed)
            sampler = AerSamplerV2(default_shots=shots, seed=trial_seed)
            pm = generate_preset_pass_manager(optimization_level=1, backend=aer_backend)

        qaoa = QAOA(
            sampler=sampler,
            optimizer=_make_optimizer(),
            reps=reps,
            initial_point=init_point,
            callback=_callback,
            pass_manager=pm,
        )
        qaoa_res = qaoa.compute_minimum_eigenvalue(ising_op)

        probs = qaoa_res.eigenstate.binary_probabilities()
        trial_feasible_prob = 0.0
        trial_best_qubo = float("inf")

        for bitstring, prob in probs.items():
            vec = WaterAllocationQUBO.qiskit_bitstring_to_vector(bitstring, n_qubits)
            qubo_energy = qubo_spec.evaluate_binary_vector(vec)
            flows_mld, enc_issues = qubo_spec.decode_binary_vector(vec)
            ok, violations, z_del, z_unm, z_rat = verify_allocation(scenario, flows_mld)
            feasible = bool(ok and not enc_issues)

            if feasible:
                trial_feasible_prob += float(prob)
            if qubo_energy < trial_best_qubo:
                trial_best_qubo = qubo_energy

            candidate_entry = {
                "trial": trial + 1,
                "bitstring": bitstring,
                "probability": float(prob),
                "qubo_energy": float(qubo_energy),
                "feasible": feasible,
                "violations": violations,
                "encoding_issues": enc_issues,
                "flows_mld": flows_mld,
                "z_del": z_del,
                "z_unm": z_unm,
                "z_rat": z_rat,
            }
            if trial == 0 or prob >= 0.005:
                all_sampled_rows.append(
                    {
                        "trial": trial + 1,
                        "bitstring": bitstring,
                        "probability": float(prob),
                        "qubo_energy": float(qubo_energy),
                        "feasible": feasible,
                        "num_violations": len(violations) + len(enc_issues),
                    }
                )

            if best_raw_candidate is None or qubo_energy < best_raw_candidate["qubo_energy"]:
                best_raw_candidate = candidate_entry
            if feasible and (
                best_feasible_candidate is None or qubo_energy < best_feasible_candidate["qubo_energy"]
            ):
                best_feasible_candidate = candidate_entry

        total_feasible_prob_mass += trial_feasible_prob
        trial_obj = float(np.real(qaoa_res.eigenvalue)) + ising_offset
        if trial_obj < best_trial_energy:
            best_trial_energy = trial_obj
            best_trial_trace = trace

        trial_summaries.append(
            {
                "trial": trial + 1,
                "seed": trial_seed,
                "evals": int(qaoa_res.cost_function_evals or len(trace)),
                "expected_qubo_energy": trial_obj,
                "best_sampled_qubo_energy": trial_best_qubo,
                "feasible_probability_mass": trial_feasible_prob,
                "unique_bitstrings": len(probs),
            }
        )

    runtime_sec = time.perf_counter() - t0
    avg_feasible_fraction = total_feasible_prob_mass / max(1, int(n_trials))
    top_sampled = sorted(all_sampled_rows, key=lambda r: (r["qubo_energy"], -r["probability"]))[:12]

    raw_summary = None
    if best_raw_candidate is not None:
        raw_fm = compute_fairness_metrics(
            scenario,
            best_raw_candidate["z_del"],
            best_raw_candidate["z_unm"],
            best_raw_candidate["z_rat"],
        )
        raw_summary = {
            "bitstring": best_raw_candidate["bitstring"],
            "probability": best_raw_candidate["probability"],
            "qubo_energy": best_raw_candidate["qubo_energy"],
            "feasible": best_raw_candidate["feasible"],
            "violations": [v.message for v in best_raw_candidate["violations"]] + best_raw_candidate["encoding_issues"],
            "essential_unmet_mld": raw_fm.total_essential_unmet_mld,
            "edge_flows_mld": best_raw_candidate["flows_mld"],
        }

    common_details = {
        "num_qubits": n_qubits,
        "decision_qubits": qubo_spec.num_decision_qubits,
        "slack_qubits": qubo_spec.num_slack_qubits,
        "encoding": encoding,
        "circuit_depth": circuit_depth,
        "gate_counts": gate_counts,
        "pauli_terms": len(ising_op),
        "feasible_sample_fraction": avg_feasible_fraction,
        "trials": trial_summaries,
        "convergence_trace": best_trial_trace,
        "top_sampled_bitstrings": top_sampled,
        "penalty_weights": qubo_spec.penalty_weights,
        "omitted_features": qubo_spec.omitted_features,
    }
    common_params = {
        "reps": reps,
        "shots": shots,
        "optimizer": optimizer_name,
        "maxiter": maxiter,
        "n_trials": n_trials,
        "simulator_backend": effective_backend,
        "simulator_note": aer_note,
        "seed": run_seed,
        "encoding": encoding,
    }

    if best_feasible_candidate is None:
        repaired = (
            _repair_allocation_greedy(scenario, best_raw_candidate["flows_mld"])
            if (allow_posthoc_repair and best_raw_candidate is not None)
            else None
        )
        raw_fm = (
            compute_fairness_metrics(
                scenario,
                best_raw_candidate["z_del"],
                best_raw_candidate["z_unm"],
                best_raw_candidate["z_rat"],
            )
            if best_raw_candidate is not None
            else None
        )
        return AllocationResult(
            solver_name="Qiskit QAOA",
            status="NO_FEASIBLE_SOLUTION_SAMPLED",
            is_feasible=False,
            is_optimal=False,
            objective_value=best_raw_candidate["qubo_energy"] if best_raw_candidate else None,
            edge_flows_mld=best_raw_candidate["flows_mld"] if best_raw_candidate else {},
            zone_delivered_mld=best_raw_candidate["z_del"] if best_raw_candidate else {},
            zone_unmet_mld=best_raw_candidate["z_unm"] if best_raw_candidate else {},
            zone_service_ratios=best_raw_candidate["z_rat"] if best_raw_candidate else {},
            fairness_metrics=raw_fm,
            violations=best_raw_candidate["violations"] if best_raw_candidate else [],
            runtime_sec=runtime_sec,
            stage_details=common_details,
            solver_params=common_params,
            error_message=(
                "QAOA executed successfully on the quantum simulator, but 0% of sampled bitstrings "
                "satisfied all physical network constraints. Try increasing shots, QAOA depth (p), "
                "or multi-start trials."
            ),
            raw_candidate=raw_summary,
            repaired_result=repaired,
        )

    fm = compute_fairness_metrics(
        scenario,
        best_feasible_candidate["z_del"],
        best_feasible_candidate["z_unm"],
        best_feasible_candidate["z_rat"],
    )
    return AllocationResult(
        solver_name="Qiskit QAOA",
        status="FEASIBLE_SAMPLED",
        is_feasible=True,
        is_optimal=False,  # Sampling heuristic cannot prove global optimality by itself
        objective_value=best_feasible_candidate["qubo_energy"],
        edge_flows_mld=best_feasible_candidate["flows_mld"],
        zone_delivered_mld=best_feasible_candidate["z_del"],
        zone_unmet_mld=best_feasible_candidate["z_unm"],
        zone_service_ratios=best_feasible_candidate["z_rat"],
        fairness_metrics=fm,
        violations=[],
        runtime_sec=runtime_sec,
        stage_details=common_details,
        solver_params=common_params,
        raw_candidate=raw_summary,
        repaired_result=None,
    )


def solve_qubo_simulated_annealing(
    scenario: ScenarioConfig,
    num_sweeps: int = 300,
    num_reads: int = 16,
    encoding: QuboEncoding = "binary",
    seed: int | None = None,
) -> AllocationResult:
    """Classical Simulated Annealing QUBO fallback (explicitly NOT a quantum circuit execution).

    Intended ONLY as a clearly labeled classical QUBO fallback when qubit counts exceed local
    quantum simulator limits.
    """
    t0 = time.perf_counter()
    run_seed = int(scenario.seed if seed is None else seed)
    rng = np.random.default_rng(run_seed)

    qubo_spec = build_water_allocation_qubo(scenario, encoding=encoding)
    n = qubo_spec.num_qubits
    q_mat = qubo_spec.q_matrix
    sym_q = 0.5 * (q_mat + q_mat.T)

    best_vec = None
    best_energy = float("inf")
    best_feasible_vec = None
    best_feasible_energy = float("inf")
    feasible_reads = 0

    for _ in range(max(1, num_reads)):
        vec = rng.integers(0, 2, size=n, dtype=int)
        energy = float(vec @ q_mat @ vec + qubo_spec.offset)
        for step in range(num_sweeps):
            temp = max(0.05, 20.0 * ((0.05 / 20.0) ** (step / max(1, num_sweeps - 1))))
            idx = int(rng.integers(0, n))
            # Delta E when flipping bit idx
            old_b = vec[idx]
            new_b = 1 - old_b
            sign = 1.0 if new_b == 1 else -1.0
            row_dot = float(sym_q[idx] @ vec) - sym_q[idx, idx] * old_b
            delta = sign * (q_mat[idx, idx] + 2.0 * row_dot)
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                vec[idx] = new_b
                energy += delta

        if energy < best_energy:
            best_energy = energy
            best_vec = vec.copy()

        flows_mld, enc_issues = qubo_spec.decode_binary_vector(vec)
        ok, _, _, _, _ = verify_allocation(scenario, flows_mld)
        if ok and not enc_issues:
            feasible_reads += 1
            if energy < best_feasible_energy:
                best_feasible_energy = energy
                best_feasible_vec = vec.copy()

    chosen_vec = best_feasible_vec if best_feasible_vec is not None else best_vec
    assert chosen_vec is not None
    flows_mld, enc_issues = qubo_spec.decode_binary_vector(chosen_vec)
    is_feasible, violations, z_del, z_unm, z_rat = verify_allocation(scenario, flows_mld)
    fm = compute_fairness_metrics(scenario, z_del, z_unm, z_rat)

    return AllocationResult(
        solver_name="Simulated Annealing QUBO Fallback (Classical — NOT Quantum)",
        status="FEASIBLE_FALLBACK" if (is_feasible and not enc_issues) else "INFEASIBLE_FALLBACK",
        is_feasible=bool(is_feasible and not enc_issues),
        is_optimal=False,
        objective_value=best_feasible_energy if best_feasible_vec is not None else best_energy,
        edge_flows_mld=flows_mld,
        zone_delivered_mld=z_del,
        zone_unmet_mld=z_unm,
        zone_service_ratios=z_rat,
        fairness_metrics=fm,
        violations=violations,
        runtime_sec=time.perf_counter() - t0,
        stage_details={
            "is_quantum_execution": False,
            "num_qubits": n,
            "feasible_reads": feasible_reads,
            "total_reads": num_reads,
        },
        solver_params={"num_sweeps": num_sweeps, "num_reads": num_reads, "seed": run_seed},
    )
