"""Scenario simulation: a deterministic sweep of one model input, solved frame by frame by the real CP-SAT model.

This is not a physical time simulation. HydraQ's allocation model is a one-day snapshot,
so a "frame" is one solved day under a user-chosen assumption (for example reservoir output
falling from 1.0x to 0.4x of the reported supply). Every frame stores its inputs and the
solver's actual outputs, so playback only ever shows real solved states.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np
import pandas as pd

from hydraq.models.water_network import SECTOR_LABELS

# driver key -> (label, index of the multiplier in the solver argument tuple)
DRIVERS: dict[str, tuple[str, int]] = {
    "reservoir": ("Reservoir output", 3),
    "desal": ("Desalination output", 4),
    "demand": ("Demand level", 5),
}


@dataclass(frozen=True)
class SimulationConfig:
    """Fixed inputs plus the one input that is swept from `start` to `end` over `steps` frames."""

    scenario_id: str = "baseline_reported"
    scope: str = "A"
    lpcd: int = 100
    res_scale: float = 1.0
    desal_scale: float = 1.0
    dem_scale: float = 1.0
    ext_plan: bool = False
    ttro_plan: bool = False
    policy: str = "fairness_aware"
    hard_crit: bool = False
    seed: int = 42
    driver: str = "reservoir"
    start: float = 1.0
    end: float = 0.4
    steps: int = 7

    def __post_init__(self) -> None:
        if self.driver not in DRIVERS:
            raise ValueError(f"Unknown driver {self.driver!r}; expected one of {sorted(DRIVERS)}")
        if not 2 <= int(self.steps) <= 25:
            raise ValueError("steps must be between 2 and 25")

    def base_args(self) -> tuple:
        return (self.scenario_id, self.scope, int(self.lpcd), float(self.res_scale), float(self.desal_scale),
                float(self.dem_scale), bool(self.ext_plan), bool(self.ttro_plan), self.policy, bool(self.hard_crit), int(self.seed))

    def frame_args(self) -> list[tuple]:
        """Solver argument tuple for every frame; only the driver multiplier changes."""
        slot = DRIVERS[self.driver][1]
        frames = []
        for value in np.linspace(self.start, self.end, int(self.steps)):
            args = list(self.base_args())
            args[slot] = round(float(value), 4)
            frames.append(tuple(args))
        return frames


def snapshot_from_result(index: int, args: tuple, driver_value: float, problem, result) -> dict[str, Any]:
    """Freeze one solved frame: inputs, solver status and the values the views need."""
    fm = result.fairness
    snap: dict[str, Any] = {
        "frame": index,
        "driver_value": driver_value,
        "args": args,
        "status": result.status,
        "feasible": bool(result.is_feasible and fm is not None),
        "solved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "error": result.error_message,
    }
    if not snap["feasible"]:
        return snap
    snap.update(
        supply_mld=fm.total_available_supply_mld,
        demand_mld=fm.total_demand_mld,
        delivered_mld=fm.total_delivered_mld,
        shortage_mld=fm.total_shortage_mld,
        critical_shortage_mld=fm.total_critical_shortage_mld,
        critical_coverage_pct=fm.critical_coverage_pct,
        jain=fm.residential_jains_index,
        min_residential_pct=100 * fm.residential_zone_min_ratio,
        link_flows=dict(result.link_flows_mld),
        source_used=dict(result.source_used_mld),
        zone_service={k: (None if v is None else 100 * v) for k, v in fm.zone_service_ratios.items()},
        sector_service={k: (None if v is None else 100 * v) for k, v in fm.sector_service_ratios.items()},
    )
    return snap


def run_simulation(
    config: SimulationConfig,
    solve: Callable[..., tuple],
    on_frame: Callable[[int, int, dict], None] | None = None,
) -> list[dict[str, Any]]:
    """Solve every frame with `solve(*args) -> (problem, cp_result, ...)` and return the snapshots."""
    snapshots = []
    frames = config.frame_args()
    slot = DRIVERS[config.driver][1]
    for index, args in enumerate(frames):
        problem, result = solve(*args)[:2]
        snap = snapshot_from_result(index, args, args[slot], problem, result)
        snapshots.append(snap)
        if on_frame:
            on_frame(index + 1, len(frames), snap)
    return snapshots


METRIC_LABELS = {
    "supply_mld": "Usable supply (MLD)",
    "delivered_mld": "Delivered (MLD)",
    "shortage_mld": "Shortage (MLD)",
    "critical_coverage_pct": "Critical coverage (%)",
    "jain": "Residential fairness (Jain)",
    "min_residential_pct": "Worst-served residential zone (%)",
}


def trajectory_frame(snapshots: list[dict]) -> pd.DataFrame:
    """One row per frame with the headline metrics (NaN for infeasible frames)."""
    rows = []
    for snap in snapshots:
        row = {"frame": snap["frame"], "driver_value": snap["driver_value"], "status": snap["status"]}
        row.update({key: snap.get(key, np.nan) for key in METRIC_LABELS})
        rows.append(row)
    return pd.DataFrame(rows)


def diff_snapshots(reference: dict, current: dict, labels: Callable[[str], str] = str, min_change: float = 0.05,
                   link_labels: dict[str, str] | None = None) -> pd.DataFrame:
    """What changed between two solved frames: sources, links, zones and sectors, largest change first."""
    if not (reference.get("feasible") and current.get("feasible")):
        return pd.DataFrame(columns=["Element", "Type", "Reference", "Current", "Change"])
    rows = []

    def compare(kind: str, unit: str, ref: dict, cur: dict, name: Callable[[str], str]) -> None:
        for key in sorted(set(ref) | set(cur)):
            a, b = ref.get(key), cur.get(key)
            if a is None or b is None:
                continue
            if abs(b - a) >= min_change:
                rows.append({"Element": name(key), "Type": f"{kind} ({unit})", "Reference": round(a, 1), "Current": round(b, 1), "Change": round(b - a, 1)})

    compare("Source used", "MLD", reference["source_used"], current["source_used"], labels)
    compare("Link flow", "MLD", reference["link_flows"], current["link_flows"], lambda k: (link_labels or {}).get(k, k))
    compare("Zone service", "%", reference["zone_service"], current["zone_service"], labels)
    compare("Sector service", "%", reference["sector_service"], current["sector_service"], lambda k: SECTOR_LABELS.get(k, k))
    df = pd.DataFrame(rows, columns=["Element", "Type", "Reference", "Current", "Change"])
    return df.reindex(df["Change"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def config_dict(config: SimulationConfig) -> dict[str, Any]:
    return asdict(config)
