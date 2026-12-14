"""Small shot-based QAOA simulator for the interactive Max-Cut walkthrough."""

from __future__ import annotations

import numpy as np


NODES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.3], [1.45, 0.9, 0.0], [0.75, 1.45, 0.4], [-0.2, 1.0, 0.1], [0.55, 0.65, 1.25]]
)
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2), (1, 3), (2, 4), (0, 5), (2, 5), (4, 5)]
_BITS = ((np.arange(1 << len(NODES))[:, None] >> np.arange(len(NODES))) & 1)
_CUTS = np.array([sum(bits[a] != bits[b] for a, b in EDGES) for bits in _BITS])


def _measure(gamma: float, beta: float, shots: int, rng: np.random.Generator) -> np.ndarray:
    state = np.full(1 << len(NODES), (1 / np.sqrt(1 << len(NODES))), dtype=complex)
    state *= np.exp(-1j * gamma * _CUTS)
    c, s = np.cos(beta), -1j * np.sin(beta)
    for q in range(len(NODES)):
        low = np.flatnonzero((_BITS[:, q] == 0))
        high = low | (1 << q)
        a, b = state[low].copy(), state[high].copy()
        state[low], state[high] = c * a + s * b, s * a + c * b
    probabilities = np.abs(state) ** 2
    probabilities /= probabilities.sum()
    return rng.choice(len(probabilities), size=shots, p=probabilities)


def run_maxcut_qaoa(shots: int, iterations: int, seed: int, on_iteration=None) -> dict:
    """Run p=1 QAOA with SPSA updates driven only by sampled cut values."""
    rng = np.random.default_rng(seed)
    angles = np.array([0.8, 0.35])
    trace = []
    round_cut_counts = []  # per-round histogram of measured cut sizes, kept for replay
    counts = np.zeros(1 << len(NODES), dtype=int)
    best_cut = -1
    best_index = 0

    for step in range(iterations):
        delta = rng.choice([-1.0, 1.0], size=2)
        c_k = 0.24 / ((step + 1) ** 0.101)
        a_k = 0.18 / ((step + 1) ** 0.602)
        plus = _measure(*(angles + c_k * delta), shots, rng)
        minus = _measure(*(angles - c_k * delta), shots, rng)
        gradient = ((float(_CUTS[plus].mean()) - float(_CUTS[minus].mean())) / (2 * c_k)) * delta
        angles = np.mod(angles + a_k * gradient, 2 * np.pi)
        measured = _measure(*angles, shots, rng)
        counts += np.bincount(measured, minlength=len(counts))
        round_cut_counts.append(np.bincount(_CUTS[measured], minlength=len(EDGES) + 1).tolist())
        best = int(_CUTS[measured].max())
        if best > best_cut:
            best_cut = best
            best_index = int(measured[np.argmax(_CUTS[measured])])
        trace.append({"iteration": step + 1, "mean_cut": float(_CUTS[measured].mean()), "best_cut": best_cut, "gamma": float(angles[0]), "beta": float(angles[1])})
        if on_iteration:
            on_iteration(step + 1, iterations, trace[-1])

    return {"trace": trace, "counts": counts, "best_index": best_index, "shots": shots * iterations, "angles": angles.tolist(), "round_cut_counts": round_cut_counts}
