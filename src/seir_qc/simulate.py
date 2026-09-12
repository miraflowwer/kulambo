"""Fixed step RK4 driver for the v0.2 core.

The solver steps the 7 compartments plus 3 cumulative flow counters with one
shared RK4 scheme. Because counters are part of the state, weekly incidence
from counter differences is the exact 7 day integral seen by the solver.

Small negatives from roundoff (above NEG_TOL) are clipped to 0. Larger
negatives are kept so invariant tests can catch real errors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .model import NEG_TOL, N_STATE, derivatives
from .params import InitialState, Params

ENGINE_VERSION = "0.2.0"

_DEFAULT_DT = 0.25
MAX_DAYS = 3650
MIN_DT = 0.01
# Human conservation tolerance during integration, relative to N_h.
_CONSERVE_RTOL = 1e-6


class NumericalError(ValueError):
    """Raised when integration leaves the valid numerical domain."""


@dataclass
class SimResult:
    """Solver output on a daily grid plus metadata.

    times holds integer days 0..days. Compartment and cum arrays have one
    entry per day. weekly arrays hold full 7 day blocks starting at day 0, so
    weekly_h_exp[w] = cum_h_exp[7*(w+1)] - cum_h_exp[7*w]. dt, days, and
    engine_version record how the run was made.
    """

    times: np.ndarray
    S_h: np.ndarray
    E_h: np.ndarray
    I_h: np.ndarray
    R_h: np.ndarray
    S_m: np.ndarray
    E_m: np.ndarray
    I_m: np.ndarray
    cum_h_exp: np.ndarray
    cum_h_inf: np.ndarray
    cum_m_exp: np.ndarray
    weekly_h_exp: np.ndarray
    weekly_h_inf: np.ndarray
    weekly_m_exp: np.ndarray
    dt: float
    days: int
    engine_version: str


def _check_days(days: float) -> int:
    """Return days as int or raise ValueError when not a positive integer."""
    try:
        val = float(days)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"days must be a number, got {days!r}") from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"days must be > 0, got {days!r}")
    n_days = int(round(val))
    if n_days < 1 or abs(val - n_days) > 1e-9:
        raise ValueError(f"days must be a whole number of days, got {days!r}")
    if n_days > MAX_DAYS:
        raise ValueError(f"days must be <= {MAX_DAYS}, got {n_days}")
    return n_days


def _check_dt(dt: float) -> tuple[float, int]:
    """Return (step, steps per day) or raise ValueError.

    dt must be in (0, 1] and must split one day into equal steps, so daily
    and weekly outputs land exactly on solver points.
    """
    try:
        val = float(dt)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"dt must be a number, got {dt!r}") from exc
    if not math.isfinite(val) or val <= 0 or val > 1.0:
        raise ValueError(f"dt must be in (0, 1], got {dt!r}")
    if val < MIN_DT:
        raise ValueError(f"dt must be >= {MIN_DT} days, got {val}")
    steps_per_day = int(round(1.0 / val))
    if steps_per_day < 1:
        raise ValueError(f"dt must be in (0, 1], got {dt!r}")
    step = 1.0 / steps_per_day
    if abs(step - val) > 1e-12:
        raise ValueError(f"dt={val} must divide one day into equal steps")
    return step, steps_per_day


def _clip_small_negatives(y: np.ndarray) -> None:
    """Clip compartment roundoff in [-NEG_TOL, 0) to 0, in place."""
    comp = y[:7]
    mask = (comp < 0.0) & (comp >= -NEG_TOL)
    comp[mask] = 0.0


def _check_state(
    y: np.ndarray, prev_cum: np.ndarray, n_h: float, day: int
) -> None:
    """Raise NumericalError when the state left the valid domain at a day."""
    comp = y[:7]
    if not np.all(np.isfinite(y)):
        raise NumericalError(f"non-finite state on day {day}; reduce dt or check rates")
    if np.any(comp < 0.0):
        names = ("S_h", "E_h", "I_h", "R_h", "S_m", "E_m", "I_m")
        bad = [name for name, v in zip(names, comp) if v < 0.0]
        raise NumericalError(
            f"negative compartments {bad} on day {day}; "
            "step is unstable for these rates, use a smaller dt"
        )
    total = float(comp[0] + comp[1] + comp[2] + comp[3])
    if abs(total - n_h) > _CONSERVE_RTOL * max(1.0, n_h):
        raise NumericalError(
            f"human total {total} drifted from N_h={n_h} on day {day}; "
            "use a smaller dt"
        )
    if np.any(y[7:] < 0.0) or np.any(y[7:] < prev_cum):
        raise NumericalError(f"flow counters went backward on day {day}")


def simulate(params: Params, init: InitialState, days: float, dt: float = _DEFAULT_DT) -> SimResult:
    """Run the deterministic core and return daily plus weekly outputs.

    params holds rates and N_h. init holds starting counts. days is the run
    length in whole days (at most MAX_DAYS). dt is the fixed RK4 step in
    days (default 0.25, at least MIN_DT, must split one day evenly).
    Same inputs always give identical outputs.

    Numerical domain: explicit fixed-step RK4 is only conditionally stable.
    Fast rates with a coarse step can overshoot to impossible states. Every
    daily point is therefore checked for finite nonnegative compartments,
    human conservation, and monotone flow counters; violations raise
    NumericalError (a ValueError) naming the day and suggesting a smaller
    dt. Tiny roundoff in [-NEG_TOL, 0) is still clipped to 0.
    """
    if not isinstance(params, Params):
        raise ValueError(f"params must be a Params, got {type(params).__name__}")
    if not isinstance(init, InitialState):
        raise ValueError(f"init must be an InitialState, got {type(init).__name__}")
    init.validate(params.N_h)
    n_days = _check_days(days)
    step, steps_per_day = _check_dt(dt)

    y = np.array(
        [init.S_h, init.E_h, init.I_h, init.R_h, init.S_m, init.E_m, init.I_m, 0.0, 0.0, 0.0],
        dtype=float,
    )
    if y.shape != (N_STATE,):
        raise ValueError(f"state vector must have length {N_STATE}")

    n_out = n_days + 1
    hist = np.empty((n_out, N_STATE), dtype=float)
    hist[0] = y
    n_h = float(params.N_h)

    for day in range(1, n_out):
        prev_cum = y[7:].copy()
        for _ in range(steps_per_day):
            k1 = derivatives(y, params)
            k2 = derivatives(y + 0.5 * step * k1, params)
            k3 = derivatives(y + 0.5 * step * k2, params)
            k4 = derivatives(y + step * k3, params)
            y = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            _clip_small_negatives(y)
        _check_state(y, prev_cum, n_h, day)
        hist[day] = y

    times = np.arange(n_out, dtype=float)
    n_weeks = n_days // 7
    weekly_h_exp = np.array(
        [hist[7 * (w + 1), 7] - hist[7 * w, 7] for w in range(n_weeks)], dtype=float
    )
    weekly_h_inf = np.array(
        [hist[7 * (w + 1), 8] - hist[7 * w, 8] for w in range(n_weeks)], dtype=float
    )
    weekly_m_exp = np.array(
        [hist[7 * (w + 1), 9] - hist[7 * w, 9] for w in range(n_weeks)], dtype=float
    )

    return SimResult(
        times=times,
        S_h=hist[:, 0].copy(),
        E_h=hist[:, 1].copy(),
        I_h=hist[:, 2].copy(),
        R_h=hist[:, 3].copy(),
        S_m=hist[:, 4].copy(),
        E_m=hist[:, 5].copy(),
        I_m=hist[:, 6].copy(),
        cum_h_exp=hist[:, 7].copy(),
        cum_h_inf=hist[:, 8].copy(),
        cum_m_exp=hist[:, 9].copy(),
        weekly_h_exp=weekly_h_exp,
        weekly_h_inf=weekly_h_inf,
        weekly_m_exp=weekly_m_exp,
        dt=step,
        days=n_days,
        engine_version=ENGINE_VERSION,
    )
