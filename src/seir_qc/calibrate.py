"""Random search calibration for the v0.5 milestone.

Observation model: reported cases in week w are a fraction rho of true
weekly human incidence, shifted by an integer reporting delay:

    expected[w] = rho * weekly_h_inf[w - delay] for w >= delay, else 0.

Report mapping and scoring are shared with observe.py: expected_reported
delegates to observe.expected_cases, and objective pairs values with
observe.valid_pairs (missing observed is None-skipped, NaN raises).
Zero-mean Poisson behavior is exact: a positive count with zero
expectation scores infinity. Only the deterministic engine plus numpy
and stdlib are used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from .observe import expected_cases, valid_pairs


def expected_reported(
    weekly_h_inf: Sequence[float], rho: float, delay_weeks: int
) -> list[float]:
    """Return expected reported cases from weekly human incidence.

    Shared implementation: delegates to observe.expected_cases so every
    entry point uses one report mapping. weekly_h_inf holds true
    E_h -> I_h flows per week. rho is the reporting fraction in [0, 1].
    delay_weeks is an integer >= 0. Weeks before the delay report 0.0.
    """
    return [float(v) for v in expected_cases(weekly_h_inf, rho, delay_weeks)]


def objective(
    observed: Sequence, expected: Sequence, kind: str = "poisson"
) -> float:
    """Return fit score between observed and expected weekly reports.

    Pairing follows observe.valid_pairs: observed None is skipped (never
    0), observed NaN raises. Zero-mean Poisson behavior is exact: with
    kind "poisson", o = 0 scores 2*e and o > 0 with e = 0 scores
    infinity, matching observe.poisson_deviance. kind "sse" sums squared
    errors. Lower is better for both.
    """
    if kind not in ("poisson", "sse"):
        raise ValueError(f'kind must be "poisson" or "sse", got {kind!r}')
    pairs = valid_pairs(observed, expected)
    total = 0.0
    for of, ef in pairs:
        if kind == "sse":
            total += (of - ef) * (of - ef)
        elif of == 0.0:
            total += 2.0 * ef
        elif ef == 0.0:
            return float("inf")
        else:
            total += 2.0 * (of * math.log(of / ef) - (of - ef))
    return float(total)


@dataclass(frozen=True)
class FitConfig:
    """Record of what a calibration run held free vs fixed.

    free lists fitted param names. fixed maps other param names to values.
    bounds maps each free name to (lo, hi). seed is the RNG seed. period is
    (start_week, n_weeks) of the fitted window.
    """

    free: list = field(default_factory=list)
    fixed: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)
    seed: int = 0
    period: tuple = (0, 0)


def _check_bounds(bounds: Mapping) -> list[str]:
    """Return ordered param names or raise ValueError on bad bounds."""
    if not isinstance(bounds, Mapping) or len(bounds) == 0:
        raise ValueError("bounds must be a non-empty dict of param -> (lo, hi)")
    names: list[str] = []
    for name, lim in bounds.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"bound names must be non-empty strings, got {name!r}")
        try:
            lo, hi = lim
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bounds[{name!r}] must be (lo, hi), got {lim!r}") from exc
        try:
            lof, hif = float(lo), float(hi)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bounds[{name!r}] must be numbers, got {lim!r}") from exc
        if not math.isfinite(lof) or not math.isfinite(hif):
            raise ValueError(f"bounds[{name!r}] must be finite, got {lim!r}")
        if lof > hif:
            raise ValueError(f"bounds[{name!r}] has lo > hi: {lim!r}")
        names.append(name)
    return names


def calibrate_random_search(
    sim_fn: Callable[[dict], Sequence],
    observed: Sequence,
    bounds: Mapping,
    n_iter: int,
    seed: int,
) -> tuple[dict, float, list]:
    """Fit weekly reports by uniform random search. Return (best, score, history).

    sim_fn maps a param dict {name: value} to expected weekly reports.
    observed holds weekly counts with None for missing weeks. bounds maps
    each free param to (lo, hi). n_iter is the draw count (>= 1). seed is an
    int driving random.Random, so the same seed plus config always gives the
    same result. history is a list of {"params": dict, "score": float} in
    draw order. Out of bound draws never happen; bad bounds raise loudly.
    """
    if not callable(sim_fn):
        raise ValueError("sim_fn must be callable")
    try:
        n = int(n_iter)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"n_iter must be an integer, got {n_iter!r}") from exc
    if n != n_iter or n < 1:
        raise ValueError(f"n_iter must be an integer >= 1, got {n_iter!r}")
    try:
        s = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"seed must be an integer, got {seed!r}") from exc
    if s != seed:
        raise ValueError(f"seed must be an integer, got {seed!r}")
    names = _check_bounds(bounds)
    obs = list(observed)
    if len(obs) == 0 or all(v is None for v in obs):
        raise ValueError("observed must hold at least one non-missing week")
    rng = random.Random(s)
    best: dict | None = None
    best_score = math.inf
    history: list = []
    for _ in range(n):
        cand = {k: rng.uniform(float(bounds[k][0]), float(bounds[k][1])) for k in names}
        got = sim_fn(dict(cand))
        score = objective(obs, list(got))
        history.append({"params": dict(cand), "score": float(score)})
        if score < best_score:
            best_score = float(score)
            best = dict(cand)
    if best is None:
        raise ValueError(
            "no candidate scored finite: every draw gave infinite "
            "deviance (often a positive observed count where the model "
            "expects exactly 0, e.g. inside the reporting delay)"
        )
    return best, best_score, history
