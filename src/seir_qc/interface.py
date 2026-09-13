"""Shared thin-client layer for CLI, local API, and GUI.

All interfaces resolve to the same engine inputs and equivalent results:
dict in -> Scenario -> run_scenario() -> versioned dict out. No scientific
logic lives here; this module only adapts shapes and versions payloads.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from .climate import ClimateDriver
from .params import InitialState, Params
from .scenarios import Scenario, ScenarioResult, run_scenario

APP_VERSION = "1.0.0"
API_VERSION = 1


def baseline_scenario() -> Scenario:
    """Return canonical 56-day synthetic baseline (math check, not biology)."""
    params = Params(
        beta_mh=0.3,
        beta_hm=0.25,
        sigma_h=0.5,
        gamma_h=0.2,
        sigma_m=0.1,
        mu_m=0.12,
        Lambda_m=5000.0,
        N_h=100000.0,
    )
    init = InitialState(
        S_h=99000.0,
        E_h=500.0,
        I_h=300.0,
        R_h=200.0,
        S_m=40000.0,
        E_m=500.0,
        I_m=200.0,
    )
    return Scenario(
        name="baseline-56d",
        params=params,
        init=init,
        days=56,
        dt=0.25,
        rho=0.25,
        delay_weeks=1,
    )


def driver_to_beta_mult(driver: ClimateDriver, n_weeks: int) -> list[float]:
    """Return per-week factors from a ClimateDriver (adapter to Scenario)."""
    if not isinstance(driver, ClimateDriver):
        raise ValueError(f"driver must be a ClimateDriver, got {type(driver).__name__}")
    if isinstance(n_weeks, bool) or not isinstance(n_weeks, int) or n_weeks < 1:
        raise ValueError(f"n_weeks must be an int >= 1, got {n_weeks!r}")
    return [float(driver.get_multiplier(w)) for w in range(n_weeks)]


def scenario_with_driver(scenario: Scenario, driver: ClimateDriver) -> Scenario:
    """Return scenario with driver factors and provenance metadata."""
    if not isinstance(scenario, Scenario):
        raise ValueError("scenario must be a Scenario")
    n_weeks = scenario.n_weeks()
    mults = driver_to_beta_mult(driver, n_weeks)
    return dataclasses.replace(
        scenario,
        climate={"beta_mult": mults, "meta": driver.meta()},
    )


def scenario_from_dict(data: dict) -> Scenario:
    """Parse Scenario from JSON dict. Bad input raises ValueError."""
    if not isinstance(data, dict):
        raise ValueError(f"scenario JSON must be an object, got {type(data).__name__}")
    return Scenario.from_dict(data)


def result_to_dict(res: ScenarioResult) -> dict:
    """Return versioned serializable dict for a ScenarioResult."""
    if not isinstance(res, ScenarioResult):
        raise ValueError("res must be a ScenarioResult")
    out = {
        "api_version": API_VERSION,
        "app_version": APP_VERSION,
        "engine_version": res.engine_version,
        "run_id": res.run_id,
        "name": res.name,
        "days": int(res.days),
        "dt": float(res.dt),
        "weekly_h_inf": [float(v) for v in res.weekly_h_inf],
        "expected_reported": [float(v) for v in res.expected_reported],
        "scenario": dict(res.scenario),
    }
    if res.times.size:
        out["trajectories"] = {
            "times": [float(v) for v in res.times],
            **{k: [float(v) for v in getattr(res, k)] for k in (
                "S_h", "E_h", "I_h", "R_h", "S_m", "E_m", "I_m")},
        }
    return out


def run_dict(data: dict) -> dict:
    """Run one scenario dict through engine, return versioned result dict."""
    return result_to_dict(run_scenario(scenario_from_dict(data)))


def dumps_result(res: ScenarioResult) -> str:
    """Return canonical JSON string for a result."""
    return json.dumps(result_to_dict(res), sort_keys=True)
