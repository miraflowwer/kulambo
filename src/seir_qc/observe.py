"""Observation model for v0.3.

Reported dengue cases are observations of transmission, not the I_h
compartment. I_h counts infectious people at one time. Expected reported
cases count a fraction rho of a past transmission flow, shifted by a
reporting delay. Noise and scoring live here. The core simulator stays
deterministic and knows nothing about reporting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

SOURCE_FLOWS = ("h_inf", "h_exp")
COVID_POLICIES = ("include", "exclude", "flag_only")


def _check_rho(rho: float) -> float:
    """Return rho as float or raise ValueError outside [0, 1]."""
    if isinstance(rho, bool) or not isinstance(rho, Real):
        raise ValueError(f"rho must be a number in [0, 1], got {rho!r}")
    out = float(rho)
    if not math.isfinite(out) or not 0.0 <= out <= 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho!r}")
    return out


def _check_delay(delay: int) -> int:
    """Return delay as int or raise ValueError when negative or not whole."""
    if isinstance(delay, bool) or not isinstance(delay, Integral):
        raise ValueError(f"delay must be a whole number >= 0, got {delay!r}")
    out = int(delay)
    if out < 0:
        raise ValueError(f"delay must be >= 0, got {delay!r}")
    return out


def _check_flow(weekly_flow) -> np.ndarray:
    """Return weekly flow as a 1-D float array or raise ValueError."""
    try:
        arr = np.asarray(weekly_flow, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"weekly_flow must hold numbers, got {weekly_flow!r}") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("weekly_flow must be a non empty 1-D series")
    if not np.all(np.isfinite(arr)):
        raise ValueError("weekly_flow must be finite")
    if np.any(arr < 0.0):
        raise ValueError("weekly_flow must be >= 0")
    return arr


@dataclass(frozen=True)
class ObservationModel:
    """Maps model transmission flow to expected reported cases.

    rho is the reporting fraction in [0, 1]. delay_weeks is the reporting
    delay in whole weeks, >= 0. source_flow picks the flow: "h_inf" uses
    the infectious onset flow and "h_exp" uses the infection flow. The
    default "h_inf" links reports to infectious onsets, not to I_h.
    """

    rho: float
    delay_weeks: int = 0
    source_flow: str = "h_inf"

    def __post_init__(self) -> None:
        object.__setattr__(self, "rho", _check_rho(self.rho))
        object.__setattr__(self, "delay_weeks", _check_delay(self.delay_weeks))
        if self.source_flow not in SOURCE_FLOWS:
            raise ValueError(
                f"source_flow must be one of {SOURCE_FLOWS}, "
                f"got {self.source_flow!r}"
            )

    def select_flow(self, weekly_h_exp, weekly_h_inf) -> np.ndarray:
        """Return the configured source flow as a float array."""
        if self.source_flow == "h_inf":
            return _check_flow(weekly_h_inf)
        return _check_flow(weekly_h_exp)

    def predict(self, weekly_flow) -> np.ndarray:
        """Return expected reported cases for one weekly flow series."""
        return expected_cases(weekly_flow, self.rho, self.delay_weeks)


def expected_cases(weekly_flow, rho: float, delay: int) -> np.ndarray:
    """Return deterministic expected reported cases per week.

    The flow is shifted back by delay weeks and scaled by rho. The first
    delay weeks are 0 because no past flow exists yet. There is no noise
    here. Missing observed values are handled by the scoring helpers,
    never by this function.
    """
    r = _check_rho(rho)
    d = _check_delay(delay)
    flow = _check_flow(weekly_flow)
    out = np.zeros_like(flow, dtype=float)
    if d < flow.size:
        out[d:] = r * flow[: flow.size - d]
    return out


def valid_pairs(observed, expected) -> list[tuple[float, float]]:
    """Return valid (observed, expected) pairs, skipping missing observed.

    Observed None values are skipped explicitly, never treated as 0.
    Observed NaN raises: use None for missing. Raises ValueError on length
    mismatch, bad numbers, or zero valid pairs. This is the single shared
    pairing rule for scoring, calibration, and validation.
    """
    obs = list(observed) if not isinstance(observed, str) else None
    if obs is None:
        raise ValueError("observed must be a series, not a string")
    try:
        exp = list(expected) if not isinstance(expected, str) else None
    except TypeError as exc:
        raise ValueError(f"expected must be a series, got {expected!r}") from exc
    if exp is None:
        raise ValueError("expected must be a series, not a string")
    if len(obs) != len(exp):
        raise ValueError(
            f"observed and expected lengths differ: {len(obs)} vs {len(exp)}"
        )
    pairs: list[tuple[float, float]] = []
    for o, e in zip(obs, exp, strict=True):
        if o is None or (isinstance(o, float) and math.isnan(o)):
            if o is None:
                continue
            raise ValueError("observed NaN is not allowed; use None for missing")
        if isinstance(o, bool) or not isinstance(o, Real):
            raise ValueError(f"observed must be a count or None, got {o!r}")
        if e is None or isinstance(e, bool) or not isinstance(e, Real):
            raise ValueError(f"expected must be a number, got {e!r}")
        fo, fe = float(o), float(e)
        if not math.isfinite(fo) or fo < 0.0:
            raise ValueError(f"observed must be finite and >= 0, got {o!r}")
        if not math.isfinite(fe) or fe < 0.0:
            raise ValueError(f"expected must be finite and >= 0, got {e!r}")
        pairs.append((fo, fe))
    if not pairs:
        raise ValueError("no valid pairs: all observed values are missing")
    return pairs


_pairs = valid_pairs


def poisson_deviance(observed, expected) -> float:
    """Return the Poisson deviance over valid pairs.

    Term per pair: 2 * (o * log(o / e) - (o - e)), with 0 for o = e = 0
    and 2 * e for o = 0. A pair with o > 0 and e = 0 gives infinity.
    Missing observed values are skipped, never treated as 0.
    """
    dev = 0.0
    for o, e in _pairs(observed, expected):
        if o == 0.0:
            dev += 2.0 * e
        elif e == 0.0:
            return float("inf")
        else:
            dev += 2.0 * (o * math.log(o / e) - (o - e))
    return float(dev)


def mae(observed, expected) -> float:
    """Return mean absolute error over valid pairs, skipping missing."""
    pairs = _pairs(observed, expected)
    return float(sum(abs(o - e) for o, e in pairs) / len(pairs))


def rmse(observed, expected) -> float:
    """Return root mean square error over valid pairs, skipping missing."""
    pairs = _pairs(observed, expected)
    return float(math.sqrt(sum((o - e) ** 2 for o, e in pairs) / len(pairs)))


def apply_covid_policy(rows: list[dict], policy: str) -> list[int]:
    """Return row indices kept under a COVID surveillance policy.

    "include" keeps all rows. "exclude" drops rows with FLAG_COVID == 1.
    "flag_only" keeps only rows with FLAG_COVID == 1. Flags stay in rows;
    only indices are returned, so no flag data is lost.
    """
    if policy not in COVID_POLICIES:
        raise ValueError(
            f"policy must be one of {COVID_POLICIES}, got {policy!r}"
        )
    if policy == "include":
        return list(range(len(rows)))
    kept: list[int] = []
    for pos, row in enumerate(rows):
        try:
            flag = row["FLAG_COVID"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"row {pos} has no FLAG_COVID field") from exc
        if flag not in (0, 1) or isinstance(flag, bool):
            raise ValueError(f"row {pos}: FLAG_COVID must be 0 or 1, got {flag!r}")
        if (policy == "exclude" and flag == 0) or (
            policy == "flag_only" and flag == 1
        ):
            kept.append(pos)
    return kept
