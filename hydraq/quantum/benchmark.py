"""Exact 2^n + CP-SAT + two-seed QAOA benchmark on one reserve-dispatch QUBO.

Runs in a separate worker process from the Streamlit app: on Python 3.14 the Qiskit
statevector path can fault natively inside its own helper threads, and a native fault
in-process would take the whole web server down. In a child process it is reported as a
failed run instead.
"""

from __future__ import annotations

from typing import Any, Protocol


class BenchmarkCancelled(Exception):
    """Raised inside the worker when the user cancels; no partial results are kept."""


class _Sink(Protocol):
    def put(self, item: Any) -> None: ...


class _Flag(Protocol):
    def is_set(self) -> bool: ...


QAOA_MAXITER = 25


def run_dispatch_benchmark(qubo, reps: int, shots: int, seed: int, events: _Sink, cancel: _Flag | None = None) -> dict[str, Any]:
    """Solve the same QUBO three ways and report (label, fraction) progress events."""
    from hydraq.quantum.exact_solver import solve_subproblem_classical_cpsat, solve_subproblem_exact_enumeration
    from hydraq.quantum.qaoa_solver import solve_subproblem_qaoa

    def check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            raise BenchmarkCancelled()

    events.put(("Enumerating all QUBO states", 0.05))
    exact = solve_subproblem_exact_enumeration(qubo)
    events.put(("Solving the CP-SAT reference", 0.15))
    check_cancel()
    cpsat = solve_subproblem_classical_cpsat(qubo)
    qaoa_runs = []
    for index, run_seed in enumerate((seed, seed + 1), start=1):
        def report_evaluation(evaluation: int, trial: int = index, trial_seed: int = run_seed) -> None:
            check_cancel()
            fraction = 0.15 + 0.425 * ((trial - 1) + min(evaluation, QAOA_MAXITER) / QAOA_MAXITER)
            events.put((f"QAOA trial {trial}/2 · optimizer evaluation {evaluation}/{QAOA_MAXITER} · seed {trial_seed}", fraction))

        check_cancel()
        events.put((f"Starting QAOA trial {index}/2 · seed {run_seed}", 0.15 + 0.425 * (index - 1)))
        qaoa_runs.append(solve_subproblem_qaoa(qubo, reps=reps, shots=shots, maxiter=QAOA_MAXITER, seed=run_seed, progress_callback=report_evaluation))
    best = min((run for run in qaoa_runs if run.get("feasible")), key=lambda run: run["best_feasible"]["qubo_energy"], default=None)
    events.put(("Benchmark complete", 1.0))
    return {"exact": exact, "cpsat": cpsat, "qaoa_runs": qaoa_runs, "best_qaoa": best, "num_qubits": qubo.num_qubits}
