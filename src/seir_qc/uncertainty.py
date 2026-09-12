"""Parameter uncertainty helpers for the v0.7 milestone.

Three uncertainty kinds stay distinct here:

- param uncertainty: imperfect rates or counts. propagate() maps a set of
  sampled Params through sim_fn to weekly bands.
- observation uncertainty: imperfect rho or delay in the report layer. It is
  not sampled here; vary rho or delay in the caller and compare bands.
- scenario uncertainty: choice of future interventions or climate. It lives
  in scenarios.py, not here.

Only stdlib plus numpy are used. No randomness happens inside these
functions, so callers needing random draws must build samples with an
explicit seed and pass them in.
"""

from __future__ import annotations

import math
from dataclasses import fields
from typing import Callable, Sequence

import numpy as np

from .params import Params

_PARAM_FIELDS = [f.name for f in fields(Params)]


def propagate(
    samples: Sequence[Params], sim_fn: Callable[[Params], Sequence[float]]
) -> dict:
    """Run sim_fn over sampled Params. Return trajectories plus weekly bands.

    samples is a non-empty list of Params. sim_fn maps one Params to one
    weekly series. Returns {"trajectories": (n, weeks) array, "p5", "p50",
    "p95": (weeks,) arrays} with p5 <= p50 <= p95 elementwise. Raises
    ValueError on empty samples, bad types, or ragged outputs.
    """
    if not callable(sim_fn):
        raise ValueError("sim_fn must be callable")
    draws = list(samples)
    if not draws:
        raise ValueError("samples must be a non-empty list of Params")
    for s in draws:
        if not isinstance(s, Params):
            raise ValueError(f"samples must hold Params, got {type(s).__name__}")
    runs = []
    for s in draws:
        out = sim_fn(s)
        arr = np.asarray(list(out), dtype=float)
        if arr.ndim != 1 or arr.shape[0] == 0:
            raise ValueError("sim_fn must return a non-empty 1-D weekly series")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("sim_fn outputs must be finite and >= 0")
        runs.append(arr)
    lens = {a.shape[0] for a in runs}
    if len(lens) != 1:
        raise ValueError(f"sim_fn outputs have ragged lengths: {sorted(lens)}")
    traj = np.stack(runs)
    return {
        "trajectories": traj,
        "p5": np.percentile(traj, 5.0, axis=0),
        "p50": np.percentile(traj, 50.0, axis=0),
        "p95": np.percentile(traj, 95.0, axis=0),
    }


def oat_sensitivity(
    base: Params,
    perturbations,
    sim_fn: Callable[[Params], Sequence[float]],
    metric_fn: Callable[[Sequence[float]], float],
) -> list[dict]:
    """Rank params by one-at-a-time metric change. Largest effect first.

    base is the reference Params. perturbations is None (all params at 10%
    except N_h, which is skipped by default since a fixed init would no
    longer sum to N_h), a list of names (each at 10%), or a dict of name to fraction such as
    {"beta_mh": 0.10}. Each named param runs at base*(1-f) and base*(1+f).
    effect = max(|up - ref|, |down - ref|) on metric_fn(sim_fn(params)).
    Returns rows {"param", "fraction", "ref", "down", "up", "effect"} sorted
    by effect descending. Unknown names or bad fractions raise ValueError.
    """
    if not isinstance(base, Params):
        raise ValueError(f"base must be a Params, got {type(base).__name__}")
    if not callable(sim_fn):
        raise ValueError("sim_fn must be callable")
    if not callable(metric_fn):
        raise ValueError("metric_fn must be callable")
    if perturbations is None:
        fracs = {k: 0.10 for k in _PARAM_FIELDS if k != "N_h"}
    elif isinstance(perturbations, dict):
        fracs = dict(perturbations)
    elif isinstance(perturbations, (list, tuple)):
        fracs = {k: 0.10 for k in perturbations}
    else:
        raise ValueError("perturbations must be None, a list of names, or a dict")
    if not fracs:
        raise ValueError("perturbations must name at least one param")
    for k, f in fracs.items():
        if k not in _PARAM_FIELDS:
            raise ValueError(f"unknown param {k!r}")
        try:
            ff = float(f)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"fraction for {k!r} must be a number, got {f!r}") from exc
        if not math.isfinite(ff) or ff <= 0.0 or ff >= 1.0:
            raise ValueError(f"fraction for {k!r} must be in (0, 1), got {f!r}")

    def _metric(p: Params) -> float:
        out = np.asarray(list(sim_fn(p)), dtype=float)
        if out.ndim != 1 or out.shape[0] == 0:
            raise ValueError("sim_fn must return a non-empty 1-D weekly series")
        m = float(metric_fn(out))
        if not math.isfinite(m):
            raise ValueError("metric_fn must return a finite number")
        return m

    ref = _metric(base)
    rows: list[dict] = []
    vals = {k: getattr(base, k) for k in _PARAM_FIELDS}
    for k, f in fracs.items():
        ff = float(f)
        down_v = dict(vals, **{k: vals[k] * (1.0 - ff)})
        up_v = dict(vals, **{k: vals[k] * (1.0 + ff)})
        try:
            down_p = Params(**down_v)
            up_p = Params(**up_v)
        except ValueError as exc:
            raise ValueError(f"OAT step for {k!r} left valid bounds: {exc}") from exc
        md = _metric(down_p)
        mu = _metric(up_p)
        rows.append(
            {
                "param": k,
                "fraction": float(ff),
                "ref": float(ref),
                "down": float(md),
                "up": float(mu),
                "effect": float(max(abs(mu - ref), abs(md - ref))),
            }
        )
    rows.sort(key=lambda r: r["effect"], reverse=True)
    return rows
