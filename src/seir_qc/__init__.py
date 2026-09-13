"""SEIR-QC dengue engine (v1.0).

Human states follow S_h -> E_h -> I_h -> R_h. Mosquito states follow
S_m -> E_m -> I_m. Reported cases are observations of transmission flow,
not the I_h compartment. See docs/MODEL_SPEC.md for approved equations.
"""

from .calibrate import FitConfig, calibrate_random_search, expected_reported, objective
from .climate import (
    ClimateDriver,
    climate_factor_bounds,
    combined_multiplier,
    disable,
    rain_multiplier,
    simulate_with_climate,
    temp_multiplier,
)
from .data import DATA_VERSION, load_qc_weekly, qc_index, workbook_sha256
from .identify import (
    DEFAULT_BETA_BOUNDS,
    DEFAULT_BETA_RATIO,
    DEFAULT_FIXED,
    ProfileSpec,
    RATIO_SET,
    RHO_SCENARIOS,
    RHO_PROVENANCE,
    beta_values_from_product,
    classify_conclusion,
    evaluate_point,
    grid_values,
    naive_baseline,
    profile_rows,
    r0_for_transmission_product,
    r0_product_coefficient,
    summarize_profile,
    transmission_product_for_r0,
)
from .interface import (
    API_VERSION,
    APP_VERSION,
    baseline_scenario,
    driver_to_beta_mult,
    result_to_dict,
    run_dict,
    scenario_from_dict,
    scenario_with_driver,
)
from .model import basic_reproduction_number, derivatives, forces_of_infection
from .observe import (
    ObservationModel,
    apply_covid_policy,
    expected_cases,
    mae,
    poisson_deviance,
    rmse,
)
from .params import InitialState, Params
from .scenarios import Intervention, Scenario, ScenarioResult, run_scenario
from .simulate import ENGINE_VERSION, SimResult, simulate
from .uncertainty import oat_sensitivity, propagate
from .validate import mean_forecast, metrics, residuals, rolling_origin, temporal_holdout_split

__version__ = APP_VERSION

__all__ = [
    "API_VERSION",
    "APP_VERSION",
    "DEFAULT_FIXED",
    "DEFAULT_BETA_BOUNDS",
    "DEFAULT_BETA_RATIO",
    "ENGINE_VERSION",
    "FitConfig",
    "InitialState",
    "Intervention",
    "ObservationModel",
    "Params",
    "ProfileSpec",
    "RATIO_SET",
    "RHO_SCENARIOS",
    "RHO_PROVENANCE",
    "Scenario",
    "ScenarioResult",
    "SimResult",
    "__version__",
    "apply_covid_policy",
    "baseline_scenario",
    "basic_reproduction_number",
    "beta_values_from_product",
    "calibrate_random_search",
    "classify_conclusion",
    "climate_factor_bounds",
    "combined_multiplier",
    "derivatives",
    "disable",
    "driver_to_beta_mult",
    "evaluate_point",
    "expected_cases",
    "expected_reported",
    "forces_of_infection",
    "grid_values",
    "load_qc_weekly",
    "mae",
    "mean_forecast",
    "metrics",
    "naive_baseline",
    "oat_sensitivity",
    "objective",
    "poisson_deviance",
    "profile_rows",
    "propagate",
    "qc_index",
    "r0_for_transmission_product",
    "r0_product_coefficient",
    "rain_multiplier",
    "residuals",
    "result_to_dict",
    "rmse",
    "rolling_origin",
    "run_dict",
    "run_scenario",
    "scenario_from_dict",
    "scenario_with_driver",
    "simulate",
    "simulate_with_climate",
    "summarize_profile",
    "temp_multiplier",
    "transmission_product_for_r0",
    "temporal_holdout_split",
    "workbook_sha256",
    "DATA_VERSION",
]
