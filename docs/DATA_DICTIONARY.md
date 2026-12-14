# AquaQ — Data Dictionary & Provenance Specification

## 1. Provenance Classifications
Every input record carries a `ProvenanceRecord` with one of three statuses:
- `observed`: Directly captured from a documented public record (`CMWSSB Lake Level Portal`, `2025-02-18`).
- `estimated`: Derived transparently from documented conversions or scenario assumptions.
- `synthetic`: Constructed for controlled testing, benchmark verification, and demonstration.

## 2. Observed CMWSSB Reservoir Snapshot (`data/cmwssb_lake_levels_2025_02_18.csv`)
| Column | Unit | Meaning |
| :--- | :--- | :--- |
| `reservoir_name` | text | Reservoir / feeder name (Poondi, Cholavaram, Puzhal, Kannankottai Thervoy Kandigai, Chembarambakkam, Veeranam) |
| `full_tank_level_ft` | ft | Full tank level |
| `full_capacity_mcft` | mcft | Full storage capacity in million cubic feet |
| `current_level_ft` | ft | Observed water level |
| `storage_mcft` | mcft | Observed storage volume (`1 mcft = 28.316846592 ML`) |
| `storage_pct` | % | Storage percentage of full capacity |
| `inflow_cusecs` | cusecs | Observed inflow (`1 cusec = 2.44657555 MLD`; `-` on portal treated as `0.00`) |
| `outflow_cusecs` | cusecs | Observed outflow (`1 cusec = 2.44657555 MLD`) |
| `rainfall_mm` | mm | Daily rainfall |
| `observation_date` | YYYY-MM-DD | Date reported by source (`2025-02-18`) |
| `provenance` | enum | `observed` |

## 3. Separated Sample Network Files (`data/sample/`)
- `sources.csv`: `id, name, supply_mld, unit, provenance, source_name, observation_date, notes`
- `demand_zones.csv`: `id, name, zone_type, essential_demand_mld, other_demand_mld, agri_demand_mld, min_essential_service_ratio, unit, provenance, source_name, observation_date, notes`
- `connections.csv`: `id, name, source_id, target_id, capacity_mld, cost_per_mld, active, unit, provenance, source_name, observation_date, notes`
- `scenarios.json`: Definitions for the 10 reproducible benchmark scenarios.
