"""Scenario and intervention runner for the v0.8 milestone.

A Scenario bundles engine inputs (params, init, days, dt) with an
observation layer (rho, delay_weeks), an optional climate multiplier, and a
list of interventions. run_scenario() chains simulate() in 7-day blocks so
weekly multipliers apply exactly to their intended weeks.

Climate contract: None, a ClimateDriver, or {"beta_mult": [one factor
per week]} scaling beta_mh of that week. Factors must lie inside the
shared climate_factor_bounds(). Anything else raises ValueError.

Intervention kinds:

- reduce_beta: scale beta_mh by factor during [start_week, end_week).
- reduce_recruitment: scale Lambda_m by factor during the window.
- reduce_susceptible: at start_week move (1 - factor) of S_h into R_h once.
  factor is the fraction kept, in (0, 1]. Human total stays at N_h.

Only stdlib plus numpy are used.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .observe import expected_cases
from .climate import ClimateDriver, climate_factor_bounds
from .params import InitialState, Params
from .simulate import ENGINE_VERSION, MAX_DAYS, simulate

_KINDS = ("reduce_beta", "reduce_recruitment", "reduce_susceptible")


def expected_reported(
    weekly_h_inf: Sequence[float], rho: float, delay_weeks: int
) -> list[float]:
    """Return expected reported cases from weekly human incidence.

    Shared implementation: delegates to observe.expected_cases so every
    entry point uses one report mapping. Weeks before delay report 0.0.
    Bad rho or delay raises ValueError.
    """
    return [float(v) for v in expected_cases(weekly_h_inf, rho, delay_weeks)]


@dataclass(frozen=True)
class Intervention:
    """One dated control action inside a scenario run.

    kind is one of reduce_beta, reduce_recruitment, reduce_susceptible.
    start_week is inclusive, end_week exclusive, 0-indexed. factor in
    (0, 1] is the fraction kept (1.0 is a no-op).
    """

    kind: str
    start_week: int
    end_week: int
    factor: float

    def validate(self, n_weeks: int) -> None:
        """Check kind, timing, and factor against a run of n_weeks."""
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {self.kind!r}")
        for label, v in (("start_week", self.start_week), ("end_week", self.end_week)):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{label} must be an integer, got {v!r}")
        try:
            f = float(self.factor)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"factor must be a number, got {self.factor!r}") from exc
        if not math.isfinite(f) or f <= 0.0 or f > 1.0:
            raise ValueError(f"factor must be in (0, 1], got {self.factor!r}")
        if not isinstance(n_weeks, int) or n_weeks < 1:
            raise ValueError(f"n_weeks must be an int >= 1, got {n_weeks!r}")
        if not 0 <= self.start_week < self.end_week <= n_weeks:
            raise ValueError(
                f"window [{self.start_week}, {self.end_week}) out of run [0, {n_weeks})"
            )

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict of this intervention."""
        return {
            "kind": self.kind,
            "start_week": int(self.start_week),
            "end_week": int(self.end_week),
            "factor": float(self.factor),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Intervention":
        """Rebuild an Intervention from to_dict output. Bad input raises."""
        if not isinstance(data, dict):
            raise ValueError(f"intervention must be a dict, got {data!r}")
        unknown = set(data) - {"kind", "start_week", "end_week", "factor"}
        if unknown:
            raise ValueError(f"intervention has unknown keys {sorted(unknown)}")
        try:
            return cls(
                kind=data["kind"],
                start_week=data["start_week"],
                end_week=data["end_week"],
                factor=data["factor"],
            )
        except KeyError as exc:
            raise ValueError(f"intervention missing key {exc}") from exc
        except TypeError as exc:
            raise ValueError(f"intervention has bad field types: {exc}") from exc


def _in_bounds(f: float) -> bool:
    """Return True when f lies inside the shared climate factor bounds."""
    lo, hi = climate_factor_bounds()
    return lo <= f <= hi


def _check_climate(climate, n_weeks: int) -> list[float]:
    """Return per-week climate beta factors or raise ValueError.

    Bounds are the shared climate factor bounds from climate.py, so a
    Scenario climate can never smuggle a multiplier the ClimateDriver
    would reject. Anything else raises ValueError.
    """
    if climate is None:
        return [1.0] * n_weeks
    if isinstance(climate, ClimateDriver):
        return [float(climate.get_multiplier(w)) for w in range(n_weeks)]
    if not isinstance(climate, dict) or set(climate) - {"beta_mult", "meta"} \
            or "beta_mult" not in climate:
        raise ValueError('climate must be None, a ClimateDriver, or {"beta_mult": [...]}')
    if "meta" in climate and not isinstance(climate["meta"], dict):
        raise ValueError(f"climate meta must be an object, got {climate['meta']!r}")
    lo, hi = climate_factor_bounds()
    raw = climate["beta_mult"]
    if not isinstance(raw, (list, tuple)):
        raise ValueError(
            f"climate beta_mult must be an array of {n_weeks} factors, "
            f"got {type(raw).__name__}"
        )
    mults = list(raw)
    if len(mults) != n_weeks:
        raise ValueError(f"climate beta_mult needs {n_weeks} entries, got {len(mults)}")
    out = []
    for m in mults:
        try:
            f = float(m)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"climate factors must be numbers, got {m!r}") from exc
        if not math.isfinite(f) or not _in_bounds(f):
            raise ValueError(f"climate factors must lie in [{lo}, {hi}], got {m!r}")
        out.append(f)
    return out


@dataclass(frozen=True)
class Scenario:
    """Full dated configuration for one scenario run."""

    name: str
    params: Params
    init: InitialState
    days: int
    dt: float = 0.25
    rho: float = 1.0
    delay_weeks: int = 0
    climate: dict | None = None
    interventions: list = field(default_factory=list)

    def __post_init__(self) -> None:
        """Normalize a ClimateDriver climate to a beta_mult dict once.

        Drivers carry their own lag, so expanding them here keeps every
        downstream path (validate, to_dict, run_id, run) on the single
        _check_climate bounds contract. A driver shorter than the run
        raises here instead of mid-run.
        """
        if isinstance(self.climate, ClimateDriver):
            n = self.n_weeks()
            try:
                mults = [float(self.climate.get_multiplier(w)) for w in range(n)]
            except IndexError as exc:
                raise ValueError(f"climate driver too short for {n} weeks: {exc}") from exc
            object.__setattr__(self, "climate",
                               {"beta_mult": mults, "meta": self.climate.meta()})

    def n_weeks(self) -> int:
        """Return whole weeks in this run. Raises on non-multiple of 7.

        Total duration is capped at the core MAX_DAYS before any climate
        array is allocated or the weekly loop starts, so a scenario can
        never schedule more work than one simulate() call allows.
        """
        if isinstance(self.days, bool) or not isinstance(self.days, int):
            raise ValueError(f"days must be an integer, got {self.days!r}")
        if self.days < 7 or self.days % 7 != 0:
            raise ValueError(f"days must be a positive multiple of 7, got {self.days!r}")
        if self.days > MAX_DAYS:
            raise ValueError(f"days must be <= {MAX_DAYS}, got {self.days}")
        return self.days // 7

    def validate(self) -> int:
        """Check all fields. Return n_weeks. Raises ValueError loudly."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.params, Params):
            raise ValueError("params must be a Params")
        if not isinstance(self.init, InitialState):
            raise ValueError("init must be an InitialState")
        self.init.validate(self.params.N_h)
        n_weeks = self.n_weeks()
        try:
            dt = float(self.dt)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"dt must be a number, got {self.dt!r}") from exc
        if not math.isfinite(dt) or dt <= 0.0 or dt > 1.0:
            raise ValueError(f"dt must be in (0, 1], got {self.dt!r}")
        try:
            r = float(self.rho)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"rho must be a number, got {self.rho!r}") from exc
        if not math.isfinite(r) or r < 0.0 or r > 1.0:
            raise ValueError(f"rho must be in [0, 1], got {self.rho!r}")
        if isinstance(self.delay_weeks, bool) or not isinstance(self.delay_weeks, int):
            raise ValueError(f"delay_weeks must be an integer, got {self.delay_weeks!r}")
        if self.delay_weeks < 0 or self.delay_weeks >= n_weeks:
            raise ValueError(
                f"delay_weeks must satisfy 0 <= delay < n_weeks={n_weeks}, "
                f"got {self.delay_weeks!r}"
            )
        _check_climate(self.climate, n_weeks)
        if not isinstance(self.interventions, list):
            raise ValueError("interventions must be a list")
        for iv in self.interventions:
            if not isinstance(iv, Intervention):
                raise ValueError("interventions must hold Intervention items")
            iv.validate(n_weeks)
        return n_weeks

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict of this scenario."""
        self.validate()
        return {
            "name": self.name,
            "params": {k: float(getattr(self.params, k)) for k in (
                "beta_mh", "beta_hm", "sigma_h", "gamma_h",
                "sigma_m", "mu_m", "Lambda_m", "N_h")},
            "init": {k: float(getattr(self.init, k)) for k in (
                "S_h", "E_h", "I_h", "R_h", "S_m", "E_m", "I_m")},
            "days": int(self.days),
            "dt": float(self.dt),
            "rho": float(self.rho),
            "delay_weeks": int(self.delay_weeks),
            "climate": None if self.climate is None else {
                "beta_mult": [float(v) for v in self.climate["beta_mult"]],
                **({"meta": dict(self.climate["meta"])}
                   if "meta" in self.climate else {})},
            "interventions": [iv.to_dict() for iv in self.interventions],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Scenario":
        """Rebuild a Scenario from to_dict output. Bad input raises.

        Unknown top-level keys are rejected: silently ignoring a
        misspelled field (for example rho vs reporting_fraction) would
        run a different model than the author intended.
        """
        if not isinstance(data, dict):
            raise ValueError(f"scenario must be a dict, got {type(data).__name__}")
        known = {"name", "params", "init", "days", "dt", "rho",
                 "delay_weeks", "climate", "interventions"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"scenario has unknown keys {sorted(unknown)}")
        try:
            params = Params(**data["params"])
            init = InitialState(**data["init"])
            ivs = [Intervention.from_dict(d) for d in data.get("interventions", [])]
            return cls(
                name=data["name"],
                params=params,
                init=init,
                days=data["days"],
                dt=data.get("dt", 0.25),
                rho=data.get("rho", 1.0),
                delay_weeks=data.get("delay_weeks", 0),
                climate=data.get("climate"),
                interventions=ivs,
            )
        except KeyError as exc:
            raise ValueError(f"scenario missing key {exc}") from exc
        except TypeError as exc:
            raise ValueError(f"scenario has a non-object section: {exc}") from exc

    @property
    def run_id(self) -> str:
        """Return sha1 of canonical JSON of to_dict."""
        canon = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(canon.encode("utf-8")).hexdigest()


@dataclass
class ScenarioResult:
    """Outputs of one scenario run.

    weekly_h_inf and expected_reported are the headline series. The daily
    compartment trajectories (times plus S_h .. I_m, one row per day
    0..days) are kept so clients never need to re-derive state paths
    from weekly flows.
    """

    run_id: str
    name: str
    weekly_h_inf: np.ndarray
    expected_reported: np.ndarray
    days: int
    dt: float
    engine_version: str = ENGINE_VERSION
    scenario: dict = field(default_factory=dict)
    times: np.ndarray = field(default_factory=lambda: np.empty(0))
    S_h: np.ndarray = field(default_factory=lambda: np.empty(0))
    E_h: np.ndarray = field(default_factory=lambda: np.empty(0))
    I_h: np.ndarray = field(default_factory=lambda: np.empty(0))
    R_h: np.ndarray = field(default_factory=lambda: np.empty(0))
    S_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    E_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    I_m: np.ndarray = field(default_factory=lambda: np.empty(0))


def run_scenario(scenario: Scenario) -> ScenarioResult:
    """Run a scenario by chaining simulate() in 7-day blocks.

    Climate and reduce_beta multiply beta_mh of their week.
    reduce_recruitment multiplies Lambda_m of its weeks. reduce_susceptible
    moves (1 - factor) of S_h to R_h at its start week. With no climate and
    no interventions the weekly series matches simulate() within solver tol.

    Event semantics: a reduce_susceptible intervention applies at the
    start of its week, so daily sample 7*start_week holds the POST-event
    state. The pre-event value is the last sample of the prior week (for
    start_week 0 the pre-event init is not retained). There is no separate
    pre-event event record in ScenarioResult.
    """
    if not isinstance(scenario, Scenario):
        raise ValueError(f"scenario must be a Scenario, got {type(scenario).__name__}")
    n_weeks = scenario.validate()
    clim = _check_climate(scenario.climate, n_weeks)
    beta_mult = list(clim)
    lam_mult = [1.0] * n_weeks
    sus_moves: dict[int, list[float]] = {}
    for iv in scenario.interventions:
        if iv.kind == "reduce_beta":
            for w in range(iv.start_week, iv.end_week):
                beta_mult[w] *= float(iv.factor)
        elif iv.kind == "reduce_recruitment":
            for w in range(iv.start_week, iv.end_week):
                lam_mult[w] *= float(iv.factor)
        else:
            sus_moves.setdefault(iv.start_week, []).append(float(iv.factor))

    cur = {
        k: float(getattr(scenario.init, k))
        for k in ("S_h", "E_h", "I_h", "R_h", "S_m", "E_m", "I_m")
    }
    week_inf: list[float] = []
    traj: dict[str, list[np.ndarray]] = {k: [] for k in cur}
    post_event: dict[int, dict[str, float]] = {}
    for w in range(n_weeks):
        for fac in sus_moves.get(w, []):
            move = (1.0 - fac) * cur["S_h"]
            cur["S_h"] -= move
            cur["R_h"] += move
        if w in sus_moves:
            post_event[w] = dict(cur)
        week_params = dataclasses.replace(
            scenario.params,
            beta_mh=scenario.params.beta_mh * beta_mult[w],
            Lambda_m=scenario.params.Lambda_m * lam_mult[w],
        )
        week_init = InitialState(**cur)
        res = simulate(week_params, week_init, days=7, dt=float(scenario.dt))
        week_inf.append(float(res.weekly_h_inf[0]))
        skip = 0 if w == 0 else 1  # drop the duplicated joint day
        for k in cur:
            traj[k].append(getattr(res, k)[skip:])
            cur[k] = float(getattr(res, k)[7])
    exp = expected_reported(week_inf, scenario.rho, scenario.delay_weeks)
    cat = np.concatenate
    daily = {k: cat(traj[k]) for k in cur}
    for w, state in post_event.items():
        for k in cur:
            daily[k][7 * w] = state[k]
    return ScenarioResult(
        run_id=scenario.run_id,
        name=scenario.name,
        weekly_h_inf=np.asarray(week_inf, dtype=float),
        expected_reported=np.asarray(exp, dtype=float),
        days=int(scenario.days),
        dt=float(scenario.dt),
        engine_version=ENGINE_VERSION,
        times=np.arange(int(scenario.days) + 1, dtype=float),
        S_h=daily["S_h"],
        E_h=daily["E_h"],
        I_h=daily["I_h"],
        R_h=daily["R_h"],
        S_m=daily["S_m"],
        E_m=daily["E_m"],
        I_m=daily["I_m"],
        scenario=scenario.to_dict(),
    )
