"""HydraQ water network schema, quality compatibility matrix, and scope filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

QualityClass = Literal["potable", "treated_nonpotable", "raw", "unknown"]
UseQuality = Literal["potable_use", "nonpotable_use"]
ScopeMode = Literal["A", "B"]
SectorName = Literal[
    "hospitals",
    "essential_public_services",
    "residential",
    "schools",
    "commercial",
    "industrial",
]

SECTOR_PRIORITY_ORDER: tuple[SectorName, ...] = (
    "hospitals",
    "essential_public_services",
    "residential",
    "schools",
    "commercial",
    "industrial",
)

SECTOR_LABELS: dict[SectorName, str] = {
    "hospitals": "Hospitals & Healthcare",
    "essential_public_services": "Essential Public Services",
    "residential": "Residential Households",
    "schools": "Schools & Education",
    "commercial": "Commercial Establishments",
    "industrial": "Industrial Users",
}

# Explicit quality compatibility matrix (Section 7.3):
# Maps source/link quality_class -> permitted demand use fractions.
QUALITY_COMPATIBILITY_MATRIX: dict[QualityClass, tuple[UseQuality, ...]] = {
    "potable": ("potable_use", "nonpotable_use"),
    "treated_nonpotable": ("nonpotable_use",),
    "raw": (),  # Raw water is never directly deliverable without an explicit treatment stage
    "unknown": (),  # Unknown quality is strictly excluded from potable and municipal allocation
}


def is_quality_compatible(source_quality: QualityClass, use_quality: UseQuality) -> bool:
    return use_quality in QUALITY_COMPATIBILITY_MATRIX.get(source_quality, ())


@dataclass
class HydraQSource:
    source_id: str
    source_name: str
    source_type: str
    available_mld: float
    quality_class: QualityClass
    observation_date: str
    reliability: float
    operational_status: str
    scope: str
    source_reference: str
    data_status: str
    enabled: bool = True
    notes: str = ""


@dataclass
class HydraQZone:
    zone_id: str
    zone_name: str
    geography_name: str
    geography_type: str
    population: int
    included_in_scope_a: bool
    included_in_scope_b: bool
    boundary_confidence: str
    data_status: str
    notes: str = ""


@dataclass
class HydraQSectorDemand:
    demand_id: str
    zone_id: str
    sector: SectorName
    subsector: str
    normal_demand_mld: float
    critical_minimum_mld: float
    maximum_serviceable_mld: float
    potable_fraction: float
    nonpotable_fraction: float
    demand_method: str
    data_status: str
    source_id: str
    assumptions: str
    confidence_level: str
    population_or_activity_basis: str = ""

    @property
    def potable_demand_mld(self) -> float:
        return self.normal_demand_mld * self.potable_fraction

    @property
    def nonpotable_demand_mld(self) -> float:
        return self.normal_demand_mld * self.nonpotable_fraction


@dataclass
class HydraQLink:
    link_id: str
    from_node: str
    to_node: str
    capacity_mld: float
    cost_per_mld: float
    quality_class: QualityClass
    scope: str
    data_status: str
    source_id: str
    active: bool = True
    notes: str = ""


@dataclass
class HydraQProblem:
    """Complete, scope-filtered, reproducible multi-sector problem instance."""

    scenario_id: str
    scenario_name: str
    description: str
    scope: ScopeMode
    residential_lpcd: int
    sources: list[HydraQSource]
    zones: list[HydraQZone]
    demands: list[HydraQSectorDemand]
    links: list[HydraQLink]
    fairness_policy: Literal["fairness_aware", "efficiency_first"] = "fairness_aware"
    flow_quantum_mld: float = 0.5
    seed: int = 42
    baseline_note: str = ""
    discrepancy_notices: list[str] = field(default_factory=list)
    active_schedule_note: str = ""

    def active_zone_ids(self) -> set[str]:
        if self.scope == "A":
            return {z.zone_id for z in self.zones if z.included_in_scope_a}
        return {z.zone_id for z in self.zones if z.included_in_scope_b}

    def active_sources(self) -> list[HydraQSource]:
        return [
            s
            for s in self.sources
            if s.enabled and (s.scope == "BOTH" or s.scope == self.scope)
        ]

    def active_zones(self) -> list[HydraQZone]:
        zids = self.active_zone_ids()
        return [z for z in self.zones if z.zone_id in zids]

    def active_demands(self) -> list[HydraQSectorDemand]:
        zids = self.active_zone_ids()
        return [d for d in self.demands if d.zone_id in zids]

    def active_links(self) -> list[HydraQLink]:
        zids = self.active_zone_ids()
        sids = {s.source_id for s in self.active_sources()}
        return [
            l
            for l in self.links
            if l.active
            and (l.scope == "BOTH" or l.scope == self.scope)
            and l.from_node in sids
            and l.to_node in zids
        ]
