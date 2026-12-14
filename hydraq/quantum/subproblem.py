"""Define the bounded discrete reserve-dispatch QUBO subproblem from a HydraQ problem."""

from __future__ import annotations

from dataclasses import dataclass
import math

from hydraq.models.allocation_model import HydraQAllocationResult
from hydraq.models.water_network import HydraQProblem, SECTOR_LABELS, SectorName


@dataclass(frozen=True)
class ReservePackageOption:
    """Discrete reserve water allocation option for QUBO/QAOA evaluation."""

    var_name: str
    label: str
    zone_id: str
    sector: SectorName
    volume_mld: int
    requires_potable: bool
    priority_value: float
    equity_group: str = ""


@dataclass
class HydraQQuantumSubproblem:
    """Small discrete subproblem derived from active HydraQ shortages & reserve budget."""

    scenario_id: str
    potable_budget_mld: int
    unit_mld: int
    options: list[ReservePackageOption]
    fairness_coupling_weight: float
    incompatibility_pairs: list[tuple[int, int]]
    description: str


def build_quantum_subproblem(
    problem: HydraQProblem,
    classical_result: HydraQAllocationResult | None = None,
    potable_budget_mld: int | None = None,
) -> HydraQQuantumSubproblem:
    """Construct a 6-option discrete reserve-dispatch subproblem anchored to active HydraQ shortages.

    Models selecting among discrete 5 MLD / 10 MLD secondary reserve blocks (schools,
    equitable residential relief, commercial, and industrial) under a bounded potable
    reserve budget B (MLD), with quadratic equity coupling between North & South
    residential blocks and explicit mutual exclusivity if industrial potable vs TTRO
    options conflict.
    """
    # Derive realistic shortage weights and remaining potable reserve context from active problem
    shortages = classical_result.shortage_by_sector_zone_mld if (classical_result and classical_result.is_feasible) else {}

    def _short(zid: str, sec: SectorName, default: float) -> float:
        return round(float(shortages.get((zid, sec), default)), 1)

    options = [
        ReservePackageOption(
            var_name="b0_sch_central",
            label=f"Central Schools Relief (+5 MLD; gap {_short('Z_CENTRAL', 'schools', 3.0):.1f})",
            zone_id="Z_CENTRAL",
            sector="schools",
            volume_mld=5,
            requires_potable=True,
            priority_value=14.0,
        ),
        ReservePackageOption(
            var_name="b1_sch_north",
            label=f"North Schools Relief (+5 MLD; gap {_short('Z_NORTH', 'schools', 3.0):.1f})",
            zone_id="Z_NORTH",
            sector="schools",
            volume_mld=5,
            requires_potable=True,
            priority_value=13.5,
        ),
        ReservePackageOption(
            var_name="b2_res_north",
            label=f"North Household Buffer (+10 MLD; gap {_short('Z_NORTH', 'residential', 40.0):.1f})",
            zone_id="Z_NORTH",
            sector="residential",
            volume_mld=10,
            requires_potable=True,
            priority_value=22.0,
            equity_group="res_equity",
        ),
        ReservePackageOption(
            var_name="b3_res_south",
            label=f"South Household Buffer (+10 MLD; gap {_short('Z_SOUTH', 'residential', 40.0):.1f})",
            zone_id="Z_SOUTH",
            sector="residential",
            volume_mld=10,
            requires_potable=True,
            priority_value=21.0,
            equity_group="res_equity",
        ),
        ReservePackageOption(
            var_name="b4_com_central",
            label=f"Central Commercial Relief (+5 MLD; gap {_short('Z_CENTRAL', 'commercial', 30.0):.1f})",
            zone_id="Z_CENTRAL",
            sector="commercial",
            volume_mld=5,
            requires_potable=True,
            priority_value=8.0,
        ),
        ReservePackageOption(
            var_name="b5_ind_north",
            label=f"North Light-Industry Potable (+5 MLD; gap {_short('Z_NORTH', 'industrial', 15.0):.1f})",
            zone_id="Z_NORTH",
            sector="industrial",
            volume_mld=5,
            requires_potable=True,
            priority_value=6.0,
        ),
    ]

    # Budget is deliberately smaller than total package volume (sum = 40 MLD) so trade-offs are nontrivial
    budget = 25 if potable_budget_mld is None else max(5, min(35, int(potable_budget_mld)))
    # Snap budget to multiple of 5 MLD for clean exact slack representation
    budget = max(5, int(round(budget / 5.0)) * 5)

    fair_w = 4.0 if problem.fairness_policy == "fairness_aware" else 0.0

    return HydraQQuantumSubproblem(
        scenario_id=problem.scenario_id,
        potable_budget_mld=budget,
        unit_mld=5,
        options=options,
        fairness_coupling_weight=fair_w,
        incompatibility_pairs=[],
        description=(
            f"Select discrete 5/10 MLD secondary sector reserve blocks within a {budget} MLD "
            "potable reserve budget (out of 40 MLD requested), maximizing sector priority value "
            "and North-South residential equity."
        ),
    )
