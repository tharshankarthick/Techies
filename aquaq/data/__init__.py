"""Data loaders, CMWSSB snapshot utilities, and benchmark Chennai scenarios."""

from aquaq.data.chennai_data import (
    CUSEC_TO_MLD,
    MCFT_TO_ML,
    compute_reservoir_water_balance,
    export_scenario_csv,
    fetch_cmwssb_live_table,
    get_builtin_scenarios,
    get_experiment_scenario_suite,
    load_cmwssb_snapshot_df,
    load_sample_network_files,
    parse_scenario_csv,
)
from aquaq.data.forecasting_data import (
    RESERVOIR_CAPACITY_MCFT,
    build_scenario_from_forecast_date,
    get_reservoir_row_for_date,
    load_combined_levels_df,
    load_external_spot_checks_df,
    load_forecast_2026_df,
    load_forecast_eval_df,
    load_forecast_metadata,
    load_rainfall_df,
)

__all__ = [
    "CUSEC_TO_MLD",
    "MCFT_TO_ML",
    "RESERVOIR_CAPACITY_MCFT",
    "build_scenario_from_forecast_date",
    "compute_reservoir_water_balance",
    "export_scenario_csv",
    "fetch_cmwssb_live_table",
    "get_builtin_scenarios",
    "get_experiment_scenario_suite",
    "get_reservoir_row_for_date",
    "load_cmwssb_snapshot_df",
    "load_combined_levels_df",
    "load_external_spot_checks_df",
    "load_forecast_2026_df",
    "load_forecast_eval_df",
    "load_forecast_metadata",
    "load_rainfall_df",
    "load_sample_network_files",
    "parse_scenario_csv",
]
