"""Random search calibration for the v0.5 milestone.

Observation model: reported cases in week w are a fraction rho of true
weekly human incidence, shifted by an integer reporting delay:

    expected[w] = rho * weekly_h_inf[w - delay] for w >= delay, else 0.

This helper lives here locally so calibrate never imports observation code.
Only the deterministic engine plus numpy and stdlib are used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

_EPS = 1e-12


def expected_reported(
    weekly_h_inf: Sequence[float], rho: float, delay_weeks: int
) -> list[float]:
    """Return expected reported cases from weekly human incidence.

    weekly_h_inf holds true E_h -> I_h flows per week. rho is the reporting
    fraction in [0, 1]. delay_weeks is an integer >= 0. Weeks before the
    delay has elapsed report 0.0. Fails loudly on bad rho or delay.
    """
    try:
        r = float(rho)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rho must be a number, got {rho!r}") from exc
    if not math.isfinite(r) or r < 0.0 or r > 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho!r}")
    try:
        d = int(delay_weeks)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"delay_weeks must be an integer, got {delay_weeks!r}") from exc
    if d != delay_weeks and not (isinstance(delay_weeks, float) and d == delay_weeks):
        raise ValueError(f"delay_weeks must be a whole number, got {delay_weeks!r}")
    if d < 0:
        raise ValueError(f"delay_weeks must be >= 0, got {d}")
    vals = list(weekly_h_inf)
    for v in vals:
        if v is None or not math.isfinite(float(v)) or float(v) < 0.0:
            raise ValueError(f"weekly_h_inf values must be finite and >= 0, got {v!r}")
    out = [0.0] * len(vals)
    for w in range(d, len(vals)):
        out[w] = r * float(vals[w - d])
    return out


def objective(
    observed: Sequence, expected: Sequence, kind: str = "poisson"
) -> float:
    """Return fit score between observed and expected weekly reports.

    Pairs where observed is None or NaN are skipped, so missing weeks never
    count as zero. Length mismatch raises ValueError. Expected values must
    be finite and >= 0. kind is "poisson" (deviance, default) or "sse".
    Lower is better for both.
    """
    if kind not in ("poisson", "sse"):
        raise ValueError(f'kind must be "poisson" or "sse", got {kind!r}')
    obs = list(observed)
    exp = list(expected)
    if len(obs) != len(exp):
        raise ValueError(f"length mismatch: {len(obs)} observed vs {len(exp)} expected")
    total = 0.0
    used = 0
    for o, e in zip(obs, exp):
        if o is None:
            continue
        try:
            of = float(o)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"observed values must be numbers or None, got {o!r}") from exc
        if not math.isfinite(of):
            if math.isnan(of):
                continue
            raise ValueError(f"observed values must be finite or None, got {o!r}")
        if e is None:
            raise ValueError("expected values must not be None")
        try:
            ef = float(e)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"expected values must be numbers, got {e!r}") from exc
        if not math.isfinite(ef) or ef < 0.0:
            raise ValueError(f"expected values must be finite and >= 0, got {e!r}")
        if of < 0.0:
            raise ValueError(f"observed values must be >= 0, got {o!r}")
        used += 1
        if kind == "sse":
            total += (of - ef) * (of - ef)
        else:
            ee = ef if ef > _EPS else _EPS
            if of == 0.0:
                total += 2.0 * ee
            else:
                total += 2.0 * (of * math.log(of / ee) - (of - ee))
    if used == 0:
        raise ValueError("no overlapping non-missing weeks to score")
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
    assert best is not None
    return best, best_score, history
