"""Right hand side of the v0.2 SEIR-SEI equations.

Follows docs/MODEL_SPEC.md exactly. Time unit is days.
"""

from __future__ import annotations

import math

import numpy as np

from .params import Params

# Small negative values from roundoff are clipped to 0 by the solver.
# Anything below this bound is a real error and is left in place so tests fail.
NEG_TOL = 1e-9

# State vector order shared with simulate.py:
# [S_h, E_h, I_h, R_h, S_m, E_m, I_m, cum_h_exp, cum_h_inf, cum_m_exp]
N_STATE = 10


def forces_of_infection(params: Params, i_h: float, i_m: float) -> tuple[float, float]:
    """Return (lambda_h, lambda_m), the per capita infection pressures.

    lambda_h = beta_mh * I_m / N_h acts on each susceptible human.
    lambda_m = beta_hm * I_h / N_h acts on each susceptible mosquito.
    """
    if params.N_h <= 0:
        raise ValueError(f"N_h must be > 0, got {params.N_h}")
    lambda_h = params.beta_mh * float(i_m) / float(params.N_h)
    lambda_m = params.beta_hm * float(i_h) / float(params.N_h)
    return lambda_h, lambda_m


def derivatives(y: np.ndarray, params: Params) -> np.ndarray:
    """Return time derivatives for the 10 element state vector.

    First 7 entries are the compartment ODEs from the spec. Last 3 entries
    are the incident flow rates j_h_exp, j_h_inf, j_m_exp, so that cumulative
    counters integrated with the same solver give exact interval totals.
    """
    s_h, e_h, i_h, r_h, s_m, e_m, i_m = (float(v) for v in y[:7])
    lambda_h, lambda_m = forces_of_infection(params, i_h, i_m)

    d_s_h = -lambda_h * s_h
    d_e_h = lambda_h * s_h - params.sigma_h * e_h
    d_i_h = params.sigma_h * e_h - params.gamma_h * i_h
    d_r_h = params.gamma_h * i_h

    d_s_m = params.Lambda_m - lambda_m * s_m - params.mu_m * s_m
    d_e_m = lambda_m * s_m - (params.sigma_m + params.mu_m) * e_m
    d_i_m = params.sigma_m * e_m - params.mu_m * i_m

    j_h_exp = lambda_h * s_h
    j_h_inf = params.sigma_h * e_h
    j_m_exp = lambda_m * s_m

    return np.array(
        [d_s_h, d_e_h, d_i_h, d_r_h, d_s_m, d_e_m, d_i_m, j_h_exp, j_h_inf, j_m_exp],
        dtype=float,
    )


def basic_reproduction_number(params: Params) -> float:
    """Return the spec R0 diagnostic at the disease free vector equilibrium.

    R0 = sqrt(beta_mh * beta_hm / (gamma_h * mu_m)
              * (Lambda_m / mu_m) / N_h
              * sigma_m / (sigma_m + mu_m)).

    Returns 0 when either transmission rate is 0.
    """
    if params.mu_m <= 0:
        raise ValueError(f"mu_m must be > 0, got {params.mu_m}")
    if params.beta_mh == 0.0 or params.beta_hm == 0.0:
        return 0.0
    n_m_star = params.Lambda_m / params.mu_m
    val = (
        (params.beta_mh * params.beta_hm)
        / (params.gamma_h * params.mu_m)
        * (n_m_star / params.N_h)
        * (params.sigma_m / (params.sigma_m + params.mu_m))
    )
    if val <= 0.0:
        return 0.0
    return math.sqrt(val)
