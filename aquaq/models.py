"""Core domain models, provenance metadata, and discretization helpers for AquaQ."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
import math
import networkx as nx

ProvenanceType = Literal["observed", "estimated", "synthetic"]
DemandCategory = Literal["essential", "other", "agricultural"]
FairnessPolicy = Literal["efficiency_first", "fairness_aware"]

CATEGORIES: tuple[DemandCategory, ...] = ("essential", "other", "agricultural")


@dataclass(frozen=True)
class ProvenanceRecord:
    """Explicit data provenance metadata attached to every model input."""

    status: ProvenanceType
    source_name: str
    source_url: str = ""
    observation_date: str = ""
    unit: str = "MLD"
    data_category: str = "water_allocation_parameter"
    transformation: str = "none"
    notes: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "status": self.status,
            "source_name": self.source_name,
            "source_url": self.source_url,
            "observation_date": self.observation_date,
            "unit": self.unit,
            "data_category": self.data_category,
            "transformation": self.transformation,
            "notes": self.notes,
        }


@dataclass
class WaterSource:
    """Water supply source or reservoir feeder node (daily available supply in MLD)."""

    id: str
    name: str
    supply_mld: float
    provenance: ProvenanceRecord
    storage_ml: float | None = None
    full_capacity_ml: float | None = None
    inflow_mld: float | None = None
    outflow_mld: float | None = None

    def validate(self) -> None:
        if self.supply_mld < 0:
            raise ValueError(f"Source '{self.id}' has negative supply_mld={self.supply_mld}")


@dataclass
class IntermediateNode:
    """Intermediate junction or water treatment plant enforcing flow conservation."""

    id: str
    name: str
    provenance: ProvenanceRecord
    capacity_mld: float | None = None
    loss_fraction: float = 0.0

    def validate(self) -> None:
        if self.capacity_mld is not None and self.capacity_mld < 0:
            raise ValueError(f"Intermediate node '{self.id}' has negative capacity_mld={self.capacity_mld}")
        if not (0.0 <= self.loss_fraction < 1.0):
            raise ValueError(
                f"Intermediate node '{self.id}' loss_fraction={self.loss_fraction} must be in [0, 1)."
            )


@dataclass
class DemandZone:
    """Service zone with category-specific daily demand in MLD."""

    id: str
    name: str
    provenance: ProvenanceRecord
    zone_type: Literal["urban", "agricultural"] = "urban"
    essential_demand_mld: float = 0.0
    other_demand_mld: float = 0.0
    agri_demand_mld: float = 0.0
    min_essential_service_ratio: float = 0.0

    def demand_for_category(self, category: DemandCategory) -> float:
        if category == "essential":
            return max(0.0, float(self.essential_demand_mld))
        if category == "other":
            return max(0.0, float(self.other_demand_mld))
        return max(0.0, float(self.agri_demand_mld))

    def validate(self) -> None:
        for cat in CATEGORIES:
            val = self.demand_for_category(cat)
            if val < 0:
                raise ValueError(f"Zone '{self.id}' has negative {cat} demand {val}")
        if not (0.0 <= self.min_essential_service_ratio <= 1.0):
            raise ValueError(
                f"Zone '{self.id}' min_essential_service_ratio={self.min_essential_service_ratio} must be in [0, 1]."
            )


@dataclass
class DeliveryEdge:
    """Directed delivery connection between nodes with daily capacity (MLD) and unit cost."""

    id: str
    source_id: str
    target_id: str
    capacity_mld: float
    provenance: ProvenanceRecord
    name: str = ""
    cost_per_mld: float = 1.0
    active: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"{self.source_id} -> {self.target_id}"

    def validate(self) -> None:
        if self.capacity_mld < 0:
            raise ValueError(f"Edge '{self.id}' has negative capacity_mld={self.capacity_mld}")
        if self.cost_per_mld < 0:
            raise ValueError(f"Edge '{self.id}' has negative cost_per_mld={self.cost_per_mld}")
        if self.source_id == self.target_id:
            raise ValueError(f"Edge '{self.id}' cannot be a self-loop ({self.source_id}).")


@dataclass
class ScenarioConfig:
    """Complete scenario specification shared identically by classical and quantum solvers."""

    id: str
    name: str
    description: str
    sources: list[WaterSource]
    zones: list[DemandZone]
    edges: list[DeliveryEdge]
    intermediate_nodes: list[IntermediateNode] = field(default_factory=list)
    flow_quantum_mld: float = 10.0
    fairness_policy: FairnessPolicy = "fairness_aware"
    fairness_lambda: float = 5.0
    other_weight: float = 2.0
    agri_weight: float = 1.0
    enable_other_demand: bool = True
    enable_agriculture: bool = False
    allow_losses: bool = False
    max_operating_budget: float | None = None
    seed: int = 42

    def enabled_categories(self) -> list[DemandCategory]:
        cats: list[DemandCategory] = ["essential"]
        if self.enable_other_demand and any(z.other_demand_mld > 0 for z in self.zones):
            cats.append("other")
        if self.enable_agriculture and any(z.agri_demand_mld > 0 for z in self.zones):
            cats.append("agricultural")
        return cats

    def validate(self) -> None:
        if self.flow_quantum_mld <= 0:
            raise ValueError(f"flow_quantum_mld must be positive, got {self.flow_quantum_mld}")
        node_ids: set[str] = set()
        for src in self.sources:
            src.validate()
            if src.id in node_ids:
                raise ValueError(f"Duplicate node id '{src.id}'")
            node_ids.add(src.id)
        for mid in self.intermediate_nodes:
            mid.validate()
            if mid.id in node_ids:
                raise ValueError(f"Duplicate node id '{mid.id}'")
            node_ids.add(mid.id)
        for zone in self.zones:
            zone.validate()
            if zone.id in node_ids:
                raise ValueError(f"Duplicate node id '{zone.id}'")
            node_ids.add(zone.id)

        edge_ids: set[str] = set()
        zone_ids = {z.id for z in self.zones}
        source_ids = {s.id for s in self.sources}
        for edge in self.edges:
            edge.validate()
            if edge.id in edge_ids:
                raise ValueError(f"Duplicate edge id '{edge.id}'")
            edge_ids.add(edge.id)
            if edge.source_id not in node_ids:
                raise ValueError(f"Edge '{edge.id}' unknown source_id '{edge.source_id}'")
            if edge.target_id not in node_ids:
                raise ValueError(f"Edge '{edge.id}' unknown target_id '{edge.target_id}'")
            if edge.source_id in zone_ids:
                raise ValueError(
                    f"Edge '{edge.id}' originates at demand zone '{edge.source_id}'; zones are sinks."
                )
            if edge.target_id in source_ids:
                raise ValueError(
                    f"Edge '{edge.id}' targets source '{edge.target_id}'; sources have no incoming flow."
                )

    def to_networkx(self) -> nx.DiGraph:
        """Build a NetworkX directed graph representation of the distribution network."""
        self.validate()
        g = nx.DiGraph()
        for s in self.sources:
            g.add_node(s.id, kind="source", label=s.name, supply_mld=s.supply_mld, provenance=s.provenance.status)
        for m in self.intermediate_nodes:
            g.add_node(
                m.id,
                kind="intermediate",
                label=m.name,
                capacity_mld=m.capacity_mld,
                loss_fraction=m.loss_fraction,
                provenance=m.provenance.status,
            )
        for z in self.zones:
            g.add_node(
                z.id,
                kind="zone",
                label=z.name,
                zone_type=z.zone_type,
                essential_demand_mld=z.essential_demand_mld,
                other_demand_mld=z.other_demand_mld if self.enable_other_demand else 0.0,
                agri_demand_mld=z.agri_demand_mld if self.enable_agriculture else 0.0,
                provenance=z.provenance.status,
            )
        for e in self.edges:
            g.add_edge(
                e.source_id,
                e.target_id,
                id=e.id,
                capacity_mld=e.capacity_mld if e.active else 0.0,
                nominal_capacity_mld=e.capacity_mld,
                cost_per_mld=e.cost_per_mld,
                active=e.active,
                provenance=e.provenance.status,
            )
        return g


@dataclass(frozen=True)
class DiscretizedScenario:
    """Integer-quantum representation shared consistently by CP-SAT and QUBO solvers.

    Supplies and capacities use floor(val / quantum) so integer limits never exceed
    continuous physical bounds. Demands use round(val / quantum) with exactness tracked.
    """

    scenario: ScenarioConfig
    quantum_mld: float
    categories: tuple[DemandCategory, ...]
    supply_units: dict[str, int]
    intermediate_cap_units: dict[str, int | None]
    edge_cap_units: dict[str, int]
    edge_cost_scaled: dict[str, int]
    demand_units: dict[str, dict[DemandCategory, int]]
    min_essential_units: dict[str, int]
    discretization_notes: list[str]

    @classmethod
    def from_scenario(cls, scenario: ScenarioConfig) -> "DiscretizedScenario":
        scenario.validate()
        q = float(scenario.flow_quantum_mld)
        cats = tuple(scenario.enabled_categories())
        notes: list[str] = []

        def _floor_units(val: float, label: str) -> int:
            raw = val / q
            floored = int(math.floor(raw + 1e-9))
            if abs(raw - floored) > 1e-6:
                notes.append(f"{label}: {val:.2f} MLD floored to {floored} units ({floored * q:.2f} MLD)")
            return max(0, floored)

        def _round_units(val: float, label: str) -> int:
            raw = val / q
            rounded = int(round(raw))
            if abs(raw - rounded) > 1e-6:
                notes.append(f"{label}: {val:.2f} MLD rounded to {rounded} units ({rounded * q:.2f} MLD)")
            return max(0, rounded)

        supply_units = {s.id: _floor_units(s.supply_mld, f"Source {s.id}") for s in scenario.sources}
        mid_cap_units: dict[str, int | None] = {}
        for m in scenario.intermediate_nodes:
            if m.capacity_mld is None:
                mid_cap_units[m.id] = None
            else:
                mid_cap_units[m.id] = _floor_units(m.capacity_mld, f"Intermediate {m.id}")

        edge_cap_units = {
            e.id: (_floor_units(e.capacity_mld, f"Edge {e.id}") if e.active else 0)
            for e in scenario.edges
        }
        # Scale cost to integer hundredths per unit so CP-SAT remains integer-exact
        edge_cost_scaled = {
            e.id: int(round(e.cost_per_mld * q * 100)) for e in scenario.edges
        }

        demand_units: dict[str, dict[DemandCategory, int]] = {}
        min_ess_units: dict[str, int] = {}
        for z in scenario.zones:
            z_dem: dict[DemandCategory, int] = {}
            for cat in cats:
                z_dem[cat] = _round_units(z.demand_for_category(cat), f"Zone {z.id} ({cat})")
            demand_units[z.id] = z_dem
            ess_u = z_dem.get("essential", 0)
            min_ess_units[z.id] = int(math.ceil(z.min_essential_service_ratio * ess_u - 1e-9))

        return cls(
            scenario=scenario,
            quantum_mld=q,
            categories=cats,
            supply_units=supply_units,
            intermediate_cap_units=mid_cap_units,
            edge_cap_units=edge_cap_units,
            edge_cost_scaled=edge_cost_scaled,
            demand_units=demand_units,
            min_essential_units=min_ess_units,
            discretization_notes=notes,
        )


@dataclass
class ConstraintViolation:
    """Single physical or policy constraint violation identified by independent verifier."""

    constraint_type: str
    entity_id: str
    message: str
    excess_mld: float = 0.0


@dataclass
class FairnessMetrics:
    """Interpretable fairness and service-ratio metrics with explicit zero-demand convention."""

    active_essential_zones: int
    zero_demand_essential_zones: int
    mean_essential_ratio: float
    min_essential_ratio: float
    max_essential_ratio: float
    range_essential_ratio: float
    std_essential_ratio: float
    jains_fairness_index: float
    total_essential_demand_mld: float
    total_essential_delivered_mld: float
    total_essential_unmet_mld: float
    total_other_unmet_mld: float
    total_agri_unmet_mld: float
    total_delivered_mld: float
    total_available_supply_mld: float
    supply_utilization_ratio: float
    zero_demand_convention: str = (
        "Zones with essential_demand_mld == 0 are excluded from essential service-ratio "
        "statistics (mean, min, max, range, std, Jain's index) and counted separately."
    )


@dataclass
class AllocationResult:
    """Unified output returned by both classical and quantum solvers."""

    solver_name: str
    status: str  # e.g. "OPTIMAL", "FEASIBLE", "INFEASIBLE", "FAILED", "UNAVAILABLE"
    is_feasible: bool
    is_optimal: bool
    objective_value: float | None
    edge_flows_mld: dict[str, dict[DemandCategory, float]]
    zone_delivered_mld: dict[str, dict[DemandCategory, float]]
    zone_unmet_mld: dict[str, dict[DemandCategory, float]]
    zone_service_ratios: dict[str, dict[DemandCategory, float | None]]
    fairness_metrics: FairnessMetrics | None
    violations: list[ConstraintViolation]
    runtime_sec: float
    stage_details: dict[str, Any] = field(default_factory=dict)
    solver_params: dict[str, Any] = field(default_factory=dict)
    error_message: str = ""
    raw_candidate: dict[str, Any] | None = None
    repaired_result: "AllocationResult | None" = None
