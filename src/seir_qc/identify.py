"""Transmission identifiability analysis for single QC epidemic episodes.

Reported cases observe transmission flow. The two effective coefficients
beta_mh and beta_hm enter the equations as a product in several places,
and incidence data alone cannot separate them. This module therefore
profiles the product

    B = beta_mh * beta_hm

instead of fitting both coefficients together with every nuisance
parameter. beta_mh and beta_hm are reported only through a fixed ratio
convention, so no claim is made that they are separately identified.

The profile runs the approved SEIR-SEI engine unchanged through
run_scenario. For each grid value of R0 it derives B from the engine R0
formula, splits B into the two coefficients with a documented ratio,
runs one episode, and records fit loss, naive-baseline comparison, weekly
predicted versus observed cases, peak magnitude and timing, the smallest
susceptible fraction, mosquito infection states, and boundary contacts.

Reporting fraction rho is fixed to named analysis scenarios and is never
optimized here. Only stdlib plus the engine are used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .calibrate import objective
from .params import InitialState, Params
from .scenarios import Scenario, run_scenario
from .simulate import NumericalError
from .validate import mean_forecast, metrics

# Documented ratio convention. Only the product is identified, so the
# split between the two coefficients is an analysis choice. A ratio of 1.0
# means equal effective coefficients, not equal biology.
DEFAULT_BETA_RATIO = 1.0

# Small documented ratio set for the split sensitivity check.
RATIO_SET = (0.1, 1.0, 10.0)

# Reporting scenarios are fixed analysis inputs, not fitted parameters.
RHO_SCENARIOS = {
    "low_reporting_sensitivity": 0.05,
    "hospital_biased": 0.20,
}

RHO_PROVENANCE = {
    "low_reporting_sensitivity": {
        "rho": 0.05,
        "classification": "sensitivity_only",
        "statement": (
            "rho 0.05 is a deliberately conservative low-reporting "
            "sensitivity assumption. It is not implied by the cited "
            "expansion factors."
        ),
        "expansion_factor_definition": (
            "expansion factor = actual cases divided by reported cases"
        ),
        "cited_expansion_factor_comparisons": [
            {
                "source_label": "Undurraga",
                "expansion_factor": 4.7,
                "implied_reporting_fraction": round(1.0 / 4.7, 12),
            },
            {
                "source_label": "Edillo and Shepard",
                "expansion_factor": 7.2,
                "implied_reporting_fraction": round(1.0 / 7.2, 12),
            },
        ],
    },
    "hospital_biased": {
        "rho": 0.20,
        "classification": "analysis_scenario",
        "statement": (
            "rho 0.20 is an analysis scenario for reporting concentrated "
            "on severe or hospital-treated infections. It is not fitted or "
            "claimed as an evidence-derived overall reporting fraction."
        ),
    },
}

# Fixed analysis choices for the profile. These match the QC episode fit
# script so the two artifacts share one input contract. Units are per day.
DEFAULT_FIXED = {
    "sigma_h": 0.2,
    "gamma_h": 0.2,
    "sigma_m": 0.1,
    "mu_m": 0.12,
    "Lambda_m": 5000.0,
    "N_h": 3084270.0,
}

# Vector initial state used by the QC episode fit script.
DEFAULT_VECTOR_INIT = {"S_m": 40000.0, "E_m": 50.0, "I_m": 20.0}

# Exploration bounds on the individual coefficients in the prior fit.
DEFAULT_BETA_BOUNDS = (0.05, 0.6)


def _validate_beta_bounds(beta_bounds) -> tuple[float, float]:
    """Return finite non-negative coefficient bounds or raise ValueError."""
    if beta_bounds is None:
        beta_bounds = DEFAULT_BETA_BOUNDS
    try:
        lo, hi = beta_bounds
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "beta_bounds must be a pair of numeric lower and upper bounds"
        ) from exc
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError(f"beta_bounds must be finite, got {beta_bounds!r}")
    if lo < 0.0 or hi < 0.0 or lo > hi:
        raise ValueError(
            f"beta_bounds must satisfy 0 <= lower <= upper, got {beta_bounds!r}"
        )
    return lo, hi


def r0_product_coefficient(fixed: Mapping) -> float:
    """Return K such that R0 = sqrt(K * beta_mh * beta_hm).

    K = (1 / (gamma_h * mu_m)) * (N_m_star / N_h)
        * (sigma_m / (sigma_m + mu_m)), with the disease-free adult
    mosquito equilibrium N_m_star = Lambda_m / mu_m. Raises ValueError on
    non-positive rates or population.
    """
    gamma_h = float(fixed["gamma_h"])
    mu_m = float(fixed["mu_m"])
    sigma_m = float(fixed["sigma_m"])
    lambda_m = float(fixed["Lambda_m"])
    n_h = float(fixed["N_h"])
    if gamma_h <= 0 or mu_m <= 0 or sigma_m <= 0 or n_h <= 0:
        raise ValueError("gamma_h, mu_m, sigma_m, and N_h must be > 0")
    if lambda_m < 0:
        raise ValueError("Lambda_m must be >= 0")
    n_m_star = lambda_m / mu_m
    return (
        1.0 / (gamma_h * mu_m)
        * (n_m_star / n_h)
        * (sigma_m / (sigma_m + mu_m))
    )


def transmission_product_for_r0(r0: float, fixed: Mapping) -> float:
    """Return B = beta_mh * beta_hm that gives the requested R0.

    Inverts the engine R0 formula. r0 must be finite and >= 0. The result
    is 0.0 when r0 is 0. Raises ValueError on bad r0 or K = 0.
    """
    try:
        val = float(r0)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"r0 must be a number, got {r0!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"r0 must be finite and >= 0, got {r0!r}")
    k = r0_product_coefficient(fixed)
    if val == 0.0:
        return 0.0
    if k <= 0.0:
        raise ValueError("R0 coefficient is not positive; check fixed values")
    return val * val / k


def r0_for_transmission_product(product: float, fixed: Mapping) -> float:
    """Return R0 for a transmission product B. Inverse of the helper above."""
    try:
        val = float(product)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"product must be a number, got {product!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"product must be finite and >= 0, got {product!r}")
    k = r0_product_coefficient(fixed)
    inner = k * val
    if inner <= 0.0:
        return 0.0
    return math.sqrt(inner)


def beta_values_from_product(product: float, ratio: float) -> tuple[float, float]:
    """Split a product B into (beta_mh, beta_hm) using a fixed ratio.

    ratio r sets beta_mh = sqrt(B * r) and beta_hm = sqrt(B / r). r must
    be finite and > 0. Only the product B carries the transmission signal;
    the ratio is an analysis convention and does not identify either
    coefficient on its own.
    """
    try:
        b = float(product)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"product must be a number, got {product!r}") from exc
    try:
        r = float(ratio)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ratio must be a number, got {ratio!r}") from exc
    if not math.isfinite(b) or b < 0.0:
        raise ValueError(f"product must be finite and >= 0, got {product!r}")
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"ratio must be finite and > 0, got {ratio!r}")
    beta_mh = math.sqrt(b * r)
    beta_hm = math.sqrt(b / r)
    return beta_mh, beta_hm


def make_params(
    product: float, ratio: float, fixed: Mapping, beta_bounds=None
) -> Params:
    """Build a Params at one transmission product and fixed rates.

    Records no bound clipping. Callers compare the returned coefficients
    against beta_bounds themselves so a bound contact is visible evidence,
    not a hidden change.
    """
    beta_mh, beta_hm = beta_values_from_product(product, ratio)
    return Params(
        beta_mh=beta_mh,
        beta_hm=beta_hm,
        sigma_h=float(fixed["sigma_h"]),
        gamma_h=float(fixed["gamma_h"]),
        sigma_m=float(fixed["sigma_m"]),
        mu_m=float(fixed["mu_m"]),
        Lambda_m=float(fixed["Lambda_m"]),
        N_h=float(fixed["N_h"]),
    )


def make_init(fixed: Mapping, seed_e0: float, seed_i0: float, vector=None) -> InitialState:
    """Build the episode boundary condition used by the QC fit script.

    R_h = 0 at episode week 0 and S_h = N_h - E_h0 - I_h0. This is an
    analysis reset of the modeled susceptible pool, not a serological
    statement.
    """
    vec = dict(DEFAULT_VECTOR_INIT if vector is None else vector)
    n_h = float(fixed["N_h"])
    e0 = float(seed_e0)
    i0 = float(seed_i0)
    if e0 < 0.0 or i0 < 0.0:
        raise ValueError("seed values must be >= 0")
    if e0 + i0 > n_h:
        raise ValueError("seeds exceed N_h")
    return InitialState(
        S_h=n_h - e0 - i0,
        E_h=e0,
        I_h=i0,
        R_h=0.0,
        S_m=float(vec["S_m"]),
        E_m=float(vec["E_m"]),
        I_m=float(vec["I_m"]),
    )


def run_product(
    product: float,
    ratio: float,
    n_weeks: int,
    rho: float,
    fixed: Mapping,
    seed_e0: float,
    seed_i0: float,
    dt: float,
    delay_weeks: int,
    vector=None,
):
    """Run one episode at a transmission product. Return (result, params)."""
    params = make_params(product, ratio, fixed)
    init = make_init(fixed, seed_e0, seed_i0, vector=vector)
    scenario = Scenario(
        name="identify",
        params=params,
        init=init,
        days=int(n_weeks) * 7,
        dt=dt,
        rho=rho,
        delay_weeks=int(delay_weeks),
    )
    return run_scenario(scenario), params


def _fit_loss(observed: Sequence, expected: Sequence, delay: int, fit_weeks: int) -> float:
    """Return Poisson deviance over the fit window, skipping the delay head.

    The report mapping yields exactly 0 for the first delay weeks, so a
    positive observed count there scores infinite deviance for every
    candidate. The head is excluded from the fitted window, matching the
    QC episode fit script. Scoring delegates to calibrate.objective, the
    single shared Poisson scorer.
    """
    obs = list(observed)[delay:fit_weeks]
    exp = list(expected)[delay:fit_weeks]
    return float(objective(obs, exp, kind="poisson"))


def _peak(series: Sequence[float]) -> tuple[int, float]:
    """Return (index, value) of the first maximum in a series."""
    vals = list(series)
    best = 0
    for i in range(1, len(vals)):
        if vals[i] > vals[best]:
            best = i
    return best, float(vals[best])


def evaluate_point(
    r0: float,
    observed: Sequence,
    rho: float,
    fixed: Mapping,
    ratio: float = DEFAULT_BETA_RATIO,
    seed_e0: float = 1.0,
    seed_i0: float = 1.0,
    dt: float = 0.25,
    delay_weeks: int = 1,
    fit_weeks: int = 40,
    beta_bounds=None,
    vector=None,
    round_to: int = 6,
) -> dict:
    """Run and summarize one profile grid point for one episode.

    Returns a dict with the transmission product, the two coefficients,
    R0, fit loss, the weekly predicted series, peak magnitude and timing
    for both series, the smallest susceptible fraction, mosquito infection
    states, and the coefficient contact state against the prior
    exploratory bounds. Contact flags mean the value equals a bound within
    a tiny tolerance; the outside flags mean the value lies beyond the
    prior box. The observed weekly series is not repeated here; callers
    merge it from the episode record, which keeps the artifact small.
    """
    obs = [float(v) for v in validate_observed(observed)]
    product = transmission_product_for_r0(r0, fixed)
    bounds = _validate_beta_bounds(beta_bounds)
    try:
        result, params = run_product(
            product, ratio, len(obs), rho, fixed, seed_e0, seed_i0, dt,
            delay_weeks, vector=vector,
        )
    except NumericalError as exc:
        beta_mh, beta_hm = beta_values_from_product(product, ratio)
        return _numerical_error_row(
            r0, product, beta_mh, beta_hm, bounds, str(exc), round_to
        )
    expected = [float(v) for v in result.expected_reported]
    loss = _fit_loss(obs, expected, delay_weeks, fit_weeks)
    obs_peak_i, obs_peak_v = _peak(obs)
    exp_peak_i, exp_peak_v = _peak(expected)
    peak_m = metrics(obs, expected)
    total_obs = float(sum(obs))
    total_exp = float(sum(expected))
    ratio_tot = (total_exp / total_obs) if total_obs > 0 else math.inf
    min_sh = float(min(result.S_h) / params.N_h)
    i_m = [float(v) for v in result.I_m]
    at_peak = i_m[7 * exp_peak_i] if 7 * exp_peak_i < len(i_m) else i_m[-1]
    lo, hi = float(bounds[0]), float(bounds[1])
    tol = 1e-9

    def _r(x: float) -> float:
        return round(float(x), round_to)

    return {
        "numerical_error": None,
        "r0": _r(r0),
        "transmission_product": _r(product),
        "beta_mh": _r(params.beta_mh),
        "beta_hm": _r(params.beta_hm),
        "fit_loss_poisson": None if not math.isfinite(loss) else _r(loss),
        "predicted_total": _r(total_exp),
        "observed_total": _r(total_obs),
        "total_ratio": None if not math.isfinite(ratio_tot) else _r(ratio_tot),
        "predicted_peak_value": _r(exp_peak_v),
        "predicted_peak_week": int(exp_peak_i + 1),
        "observed_peak_value": _r(obs_peak_v),
        "observed_peak_week": int(obs_peak_i + 1),
        "peak_week_error": int(peak_m["peak_week_error"]),
        "peak_magnitude_error": _r(peak_m["peak_magnitude_error"]),
        "min_susceptible_fraction": _r(min_sh),
        "max_infectious_mosquitoes": _r(max(i_m)),
        "infectious_mosquitoes_at_predicted_peak": _r(at_peak),
        "infectious_mosquitoes_final": _r(i_m[-1]),
        "beta_mh_at_lower_bound": bool(abs(params.beta_mh - lo) <= tol),
        "beta_mh_at_upper_bound": bool(abs(params.beta_mh - hi) <= tol),
        "beta_hm_at_lower_bound": bool(abs(params.beta_hm - lo) <= tol),
        "beta_hm_at_upper_bound": bool(abs(params.beta_hm - hi) <= tol),
        "beta_mh_outside_prior_bounds": bool(
            params.beta_mh < lo - tol or params.beta_mh > hi + tol),
        "beta_hm_outside_prior_bounds": bool(
            params.beta_hm < lo - tol or params.beta_hm > hi + tol),
        "both_betas_within_prior_bounds": bool(
            lo - tol <= params.beta_mh <= hi + tol
            and lo - tol <= params.beta_hm <= hi + tol
        ),
        "predicted_reported": [_r(v) for v in expected],
    }


def _numerical_error_row(
    r0: float,
    product: float,
    beta_mh: float,
    beta_hm: float,
    bounds,
    message: str,
    round_to: int,
) -> dict:
    """Return a profile row for a point the explicit solver rejected."""
    lo, hi = float(bounds[0]), float(bounds[1])
    tol = 1e-9

    def _r(x: float) -> float:
        return round(float(x), round_to)

    return {
        "r0": _r(r0),
        "transmission_product": _r(product),
        "beta_mh": _r(beta_mh),
        "beta_hm": _r(beta_hm),
        "numerical_error": message,
        "fit_loss_poisson": None,
        "predicted_total": None,
        "observed_total": None,
        "total_ratio": None,
        "predicted_peak_value": None,
        "predicted_peak_week": None,
        "observed_peak_value": None,
        "observed_peak_week": None,
        "peak_week_error": None,
        "peak_magnitude_error": None,
        "min_susceptible_fraction": None,
        "max_infectious_mosquitoes": None,
        "infectious_mosquitoes_at_predicted_peak": None,
        "infectious_mosquitoes_final": None,
        "beta_mh_at_lower_bound": bool(abs(beta_mh - lo) <= tol),
        "beta_mh_at_upper_bound": bool(abs(beta_mh - hi) <= tol),
        "beta_hm_at_lower_bound": bool(abs(beta_hm - lo) <= tol),
        "beta_hm_at_upper_bound": bool(abs(beta_hm - hi) <= tol),
        "beta_mh_outside_prior_bounds": bool(beta_mh < lo - tol or beta_mh > hi + tol),
        "beta_hm_outside_prior_bounds": bool(beta_hm < lo - tol or beta_hm > hi + tol),
        "both_betas_within_prior_bounds": bool(
            lo - tol <= beta_mh <= hi + tol
            and lo - tol <= beta_hm <= hi + tol
        ),
        "predicted_reported": [],
    }


def profile_rows(
    grid_r0: Sequence[float],
    observed: Sequence,
    rho: float,
    fixed: Mapping,
    **kwargs,
) -> list[dict]:
    """Return one evaluated row per R0 grid value, in grid order."""
    return [evaluate_point(r0, observed, rho, fixed, **kwargs) for r0 in grid_r0]


def summarize_profile(
    rows: Sequence[dict],
    naive_loss: float,
    scale_tolerance: float = 2.0,
    peak_week_tolerance: int = 4,
) -> dict:
    """Summarize a profile against the naive baseline and episode shape.

    scale_tolerance is the largest allowed ratio spread; a point matches
    the scale when its total_ratio lies in [1/scale_tolerance,
    scale_tolerance]. peak_week_tolerance is the largest allowed gap
    between predicted and observed peak week. Supercritical joint matches
    satisfy R0 > 1, scale, and timing at the same grid point. Lower is
    better for fit loss. The result is a plain dict for JSON output.
    """
    if not rows:
        raise ValueError("rows must not be empty")
    try:
        scale_limit = float(scale_tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError("scale_tolerance must be a finite number >= 1") from exc
    if not math.isfinite(scale_limit) or scale_limit < 1.0:
        raise ValueError("scale_tolerance must be a finite number >= 1")
    if (
        isinstance(peak_week_tolerance, bool)
        or not isinstance(peak_week_tolerance, int)
        or peak_week_tolerance < 0
    ):
        raise ValueError("peak_week_tolerance must be an integer >= 0")

    # A point can fail numerically (for example an unstable explicit step
    # at a very high coefficient). Such a point carries no fit loss and
    # never counts as a match; it is kept in the artifact as evidence.
    finite = [
        r for r in rows
        if r.get("fit_loss_poisson") is not None and not r.get("numerical_error")
    ]
    failed = [r for r in rows if r.get("numerical_error")]
    lo, hi = 1.0 / scale_limit, scale_limit
    tol = peak_week_tolerance

    def _scale_ok(r: dict) -> bool:
        ratio = r.get("total_ratio")
        return ratio is not None and lo <= ratio <= hi

    def _timing_ok(r: dict) -> bool:
        err = r.get("peak_week_error")
        return err is not None and abs(err) <= tol

    best_loss = min(finite, key=lambda r: r["fit_loss_poisson"]) if finite else None
    scaled = [
        r for r in rows
        if not r.get("numerical_error")
        and r.get("total_ratio") not in (None, 0.0)
    ]
    best_scale = (
        min(scaled, key=lambda r: abs(math.log(r["total_ratio"])))
        if scaled else (rows[0] if rows else {"r0": None, "total_ratio": None})
    )
    super_rows = [r for r in rows if r.get("r0") is not None and r["r0"] > 1.0]
    matchable_super_rows = [
        r for r in super_rows
        if r.get("fit_loss_poisson") is not None and not r.get("numerical_error")
    ]
    joint = [r for r in matchable_super_rows if _scale_ok(r) and _timing_ok(r)]
    joint_within = [r for r in joint if r.get("both_betas_within_prior_bounds")]
    joint_outside = [
        r for r in joint if not r.get("both_betas_within_prior_bounds")
    ]
    scale_only = [r for r in matchable_super_rows if _scale_ok(r)]
    timing_only = [r for r in matchable_super_rows if _timing_ok(r)]
    better_than_naive = [
        r for r in finite
        if math.isfinite(naive_loss) and r["fit_loss_poisson"] < naive_loss
    ]
    super_better = [r for r in super_rows
                    if r.get("fit_loss_poisson") is not None
                    and math.isfinite(naive_loss)
                    and r["fit_loss_poisson"] < naive_loss]
    return {
        "n_grid_points": len(rows),
        "n_numerical_errors": len(failed),
        "naive_fit_loss_poisson": None if not math.isfinite(naive_loss) else round(naive_loss, 6),
        "best_fit_loss_poisson": None if best_loss is None else best_loss["fit_loss_poisson"],
        "best_fit_r0": None if best_loss is None else best_loss["r0"],
        "best_scale_r0": best_scale.get("r0"),
        "best_scale_total_ratio": best_scale.get("total_ratio"),
        "r0_above_one_points": len(super_rows),
        "r0_above_one_beating_naive_fit_loss": len(super_better),
        "r0_above_one_matching_scale": len(scale_only),
        "r0_above_one_matching_timing": len(timing_only),
        "r0_above_one_diagnostic_joint_matches": len(joint),
        "diagnostic_joint_match_r0_values": [r["r0"] for r in joint],
        "r0_above_one_diagnostic_joint_matches_within_prior_bounds": len(
            joint_within
        ),
        "diagnostic_joint_match_r0_values_within_prior_bounds": [
            r["r0"] for r in joint_within
        ],
        "r0_above_one_diagnostic_joint_matches_outside_prior_bounds": len(
            joint_outside
        ),
        "diagnostic_joint_match_r0_values_outside_prior_bounds": [
            r["r0"] for r in joint_outside
        ],
        "any_point_beats_naive_fit_loss": bool(better_than_naive),
        "beta_mh_at_lower_bound_count": sum(
            1 for r in rows if r.get("beta_mh_at_lower_bound")),
        "beta_mh_at_upper_bound_count": sum(
            1 for r in rows if r.get("beta_mh_at_upper_bound")),
        "beta_hm_at_lower_bound_count": sum(
            1 for r in rows if r.get("beta_hm_at_lower_bound")),
        "beta_hm_at_upper_bound_count": sum(
            1 for r in rows if r.get("beta_hm_at_upper_bound")),
        "beta_mh_outside_prior_bounds_count": sum(
            1 for r in rows if r.get("beta_mh_outside_prior_bounds")),
        "beta_hm_outside_prior_bounds_count": sum(
            1 for r in rows if r.get("beta_hm_outside_prior_bounds")),
    }


def classify_conclusion(per_episode: Sequence[Mapping]) -> dict:
    """Classify the profile evidence into one of three documented outcomes.

    per_episode holds one summary dict per episode and rho scenario, each
    with "rho_scenario", "r0_above_one_diagnostic_joint_matches",
    "r0_above_one_matching_scale", and "r0_above_one_matching_timing".

    Outcomes:
      1. calibration_or_identifiability_limitation: no supercritical point
         matches even the episode scale or timing, so the profile cannot
         place the transmission level.
      2. structural_model_data_incompatibility: supercritical points match
         the scale or the timing separately, but none matches both at the
         same transmission level, so the single-episode structure with a
         fixed reporting fraction cannot reproduce the observed shape.
      3. supercritical_diagnostic_match: at least one supercritical point
         matches scale and timing together. This is a diagnostic match, not
         independent evidence for the coefficients or the model.

    Returns a dict with category, code, statement, and the counts behind
    the decision so the reasoning is auditable.
    """
    joint_total = sum(
        int(e["r0_above_one_diagnostic_joint_matches"]) for e in per_episode
    )
    joint_within_total = sum(
        int(e["r0_above_one_diagnostic_joint_matches_within_prior_bounds"])
        for e in per_episode
    )
    joint_outside_total = sum(
        int(e["r0_above_one_diagnostic_joint_matches_outside_prior_bounds"])
        for e in per_episode
    )
    scale_total = sum(int(e["r0_above_one_matching_scale"]) for e in per_episode)
    timing_total = sum(int(e["r0_above_one_matching_timing"]) for e in per_episode)
    if joint_total != joint_within_total + joint_outside_total:
        raise ValueError(
            "joint match bound counts must sum to diagnostic joint matches"
        )
    if joint_total > 0:
        code = "supercritical_diagnostic_match"
        statement = (
            "At least one transmission product with R0 above 1 matches both "
            "the observed episode scale and the observed peak timing, so an "
            "outcome is a supercritical diagnostic match. This is not "
            "independent evidence for either coefficient."
        )
    elif scale_total > 0 or timing_total > 0:
        code = "structural_model_data_incompatibility"
        statement = (
            "Supercritical transmission products can match the observed "
            "episode scale or the observed peak timing, but not both at the "
            "same transmission level. Under the fixed rates, reporting "
            "fraction, and single-episode boundary condition, no R0 above 1 "
            "reproduces the observed episode shape."
        )
    else:
        code = "calibration_or_identifiability_limitation"
        statement = (
            "No supercritical transmission product matches the observed "
            "episode scale or peak timing. The profile cannot place the "
            "transmission level for this configuration."
        )
    return {
        "category_number": (
            3 if code == "supercritical_diagnostic_match"
            else 2 if code == "structural_model_data_incompatibility"
            else 1
        ),
        "code": code,
        "statement": statement,
        "diagnostic_joint_match_count": joint_total,
        "diagnostic_joint_match_within_prior_bounds_count": joint_within_total,
        "diagnostic_joint_match_outside_prior_bounds_count": joint_outside_total,
        "scale_only_match_count": scale_total,
        "timing_only_match_count": timing_total,
        "any_r0_above_one_joint_match": bool(joint_total),
        "r0_above_one_joint_match_found": bool(joint_total),
        "any_joint_match_within_prior_supported_beta_bounds": bool(
            joint_within_total
        ),
        "r0_above_one_joint_match_within_prior_supported_beta_bounds": bool(
            joint_within_total
        ),
        "individual_beta_coefficients_identified": False,
        "bounds_widening_justified": False,
        "independent_evidence_supported": False,
    }


@dataclass(frozen=True)
class ProfileSpec:
    """Fixed inputs for one profile run, recorded for provenance.

    rho_scenario names the reporting interpretation, rho is its fixed
    value, ratio is the documented beta split convention, seed_e0 and
    seed_i0 are the episode start seeds, fit_weeks is the fitted window
    length, and delay_weeks is the reporting delay in whole weeks.
    """

    rho_scenario: str
    rho: float
    ratio: float = DEFAULT_BETA_RATIO
    seed_e0: float = 1.0
    seed_i0: float = 1.0
    fit_weeks: int = 40
    delay_weeks: int = 1

    def as_dict(self) -> dict:
        """Return a JSON-serializable record of this specification."""
        return {
            "rho_scenario": self.rho_scenario,
            "rho": float(self.rho),
            "beta_ratio_convention": float(self.ratio),
            "seed_e0": float(self.seed_e0),
            "seed_i0": float(self.seed_i0),
            "fit_weeks": int(self.fit_weeks),
            "delay_weeks": int(self.delay_weeks),
        }


def naive_baseline(observed: Sequence, fit_weeks: int, hold_weeks: int, delay: int) -> dict:
    """Return naive train-mean baseline losses for one episode.

    fit_loss_poisson scores the train-mean forecast over the fitted window
    under the same Poisson deviance and the same delay head exclusion as
    the profile. holdout_mae scores the same constant forecast over the
    last hold_weeks weeks with validate.metrics. Both are simple
    references, not scientific claims.
    """
    obs = [float(v) if v is not None else None for v in observed]
    n = len(obs)
    train = obs[:fit_weeks]
    hold = obs[fit_weeks:fit_weeks + hold_weeks] if hold_weeks else []
    flat_train = mean_forecast(train, fit_weeks)
    fit_loss = _fit_loss(obs, flat_train, delay, fit_weeks)
    hold_mae = None
    if hold:
        mean_train = sum(v for v in train if v is not None) / max(
            1, sum(1 for v in train if v is not None)
        )
        hold_mae = float(metrics(hold, [mean_train] * len(hold))["mae"])
    return {
        "fit_loss_poisson": None if not math.isfinite(fit_loss) else round(fit_loss, 6),
        "holdout_mae": None if hold_mae is None else round(hold_mae, 6),
        "train_mean": round(sum(v for v in train if v is not None)
                            / max(1, sum(1 for v in train if v is not None)), 6),
    }


def grid_values(start: float, stop: float, step: float) -> list[float]:
    """Return an inclusive float grid from start to stop by step.

    Raises ValueError on a non-positive step or stop < start. Values are
    rounded to 6 decimals so the grid is stable across platforms.
    """
    try:
        start, stop, step = float(start), float(stop), float(step)
    except (TypeError, ValueError) as exc:
        raise ValueError("start, stop, and step must be numeric") from exc
    if not all(math.isfinite(v) for v in (start, stop, step)):
        raise ValueError("start, stop, and step must be finite")
    if step <= 0.0:
        raise ValueError(f"step must be > 0, got {step!r}")
    if stop < start:
        raise ValueError(f"stop must be >= start, got {start!r}..{stop!r}")
    out: list[float] = []
    n = int(round((stop - start) / step))
    for i in range(n + 1):
        out.append(round(start + i * step, 6))
    return out


def validate_observed(observed: Sequence) -> list[int]:
    """Return the observed series as ints. None entries raise.

    Episode selection already requires a present DC_QC count for every
    week, so a missing value here is a loud configuration error rather
    than a value to impute.
    """
    vals: list[int] = []
    for pos, v in enumerate(observed):
        if v is None:
            raise ValueError(f"observed week {pos} is missing; select complete years")
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"observed week {pos} must be an int count, got {v!r}")
        if v < 0:
            raise ValueError(f"observed week {pos} must be >= 0, got {v!r}")
        vals.append(v)
    if not vals:
        raise ValueError("observed must not be empty")
    return vals


__all__ = [
    "DEFAULT_BETA_BOUNDS",
    "DEFAULT_BETA_RATIO",
    "DEFAULT_FIXED",
    "DEFAULT_VECTOR_INIT",
    "ProfileSpec",
    "RATIO_SET",
    "RHO_SCENARIOS",
    "RHO_PROVENANCE",
    "beta_values_from_product",
    "classify_conclusion",
    "evaluate_point",
    "grid_values",
    "make_init",
    "make_params",
    "naive_baseline",
    "profile_rows",
    "r0_for_transmission_product",
    "r0_product_coefficient",
    "run_product",
    "summarize_profile",
    "transmission_product_for_r0",
    "validate_observed",
]
