"""Bounded climate forcing for v0.4.

Climate scales the mosquito to human transmission rate beta_mh per week.
All multipliers are bounded. Missing climate values become 1.0 only when
missing_policy is "neutral", else they raise. Missing values are never
silently set to 0.

Status of the response shapes: the temperature logistic and the rainfall
saturating curve are provisional illustrative forms, not fitted or cited
vector-biology relationships (MODEL_SPEC defers temperature dependence of
vector traits to a future layer). They scale one effective beta_mh, which
absorbs biting and abundance effects without separating them (cf. Kao and
Eisenberg 2018, MODEL_SPEC ref 7: practical unidentifiability). Evidence
workflows requiring an audited basis (for example scripts under scripts/)
run neutral (disable()) and say so in their outputs.

Lag shifts climate backward only: week i uses climate week i - lag. Weeks
before the series start use 1.0. Future climate never leaks into past
weeks. Use disable() for a neutral driver and simulate_with_climate() to
run the core week by week with one driver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np

from .params import InitialState, Params
from .simulate import ENGINE_VERSION, SimResult, simulate

TEMP_REF_C = 28.0
TEMP_SLOPE = 0.3
TEMP_LO = 0.5
TEMP_HI = 1.5
RAIN_SCALE_MM = 50.0
RAIN_LO = 0.7
RAIN_HI = 1.3
MULT_LO = 0.35
MULT_HI = 1.95
MISSING_POLICIES = ("neutral", "raise")


def _check_missing_policy(missing_policy: str) -> str:
    """Return the policy or raise ValueError when unknown."""
    if missing_policy not in MISSING_POLICIES:
        raise ValueError(
            f"missing_policy must be one of {MISSING_POLICIES}, "
            f"got {missing_policy!r}"
        )
    return missing_policy


def _check_number(value: object, name: str) -> float:
    """Return value as finite float or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _check_lag(lag_weeks: int) -> int:
    """Return lag as int or raise ValueError when negative or not whole."""
    if isinstance(lag_weeks, bool) or not isinstance(lag_weeks, Integral):
        raise ValueError(f"lag_weeks must be a whole number >= 0, got {lag_weeks!r}")
    out = int(lag_weeks)
    if out < 0:
        raise ValueError(f"lag_weeks must be >= 0, got {lag_weeks!r}")
    return out


def _check_multiplier(value: object, name: str) -> float:
    """Return a per week multiplier or raise ValueError."""
    if value is None:
        raise ValueError(
            f"{name} is missing (None); build the driver with "
            "from_series() to set a missing value policy"
        )
    out = _check_number(value, name)
    if not MULT_LO <= out <= MULT_HI:
        raise ValueError(
            f"{name} must be in [{MULT_LO}, {MULT_HI}], got {out}"
        )
    return out


def temp_multiplier(T, missing_policy: str = "neutral") -> float:
    """Return a bounded temperature multiplier for degrees C.

    Logistic curve centered at 28 C: 1.0 at 28 C, rising toward 1.5 when
    warmer and falling toward 0.5 when cooler. Output stays in [0.5, 1.5].
    None returns 1.0 only when missing_policy is "neutral", else raises.
    """
    _check_missing_policy(missing_policy)
    if T is None:
        if missing_policy == "neutral":
            return 1.0
        raise ValueError("temperature is missing (None)")
    t = _check_number(T, "T")
    try:
        val = TEMP_LO + (TEMP_HI - TEMP_LO) / (
            1.0 + math.exp(-TEMP_SLOPE * (t - TEMP_REF_C))
        )
    except OverflowError:
        return TEMP_HI if t > TEMP_REF_C else TEMP_LO
    return float(min(TEMP_HI, max(TEMP_LO, val)))


def rain_multiplier(R, missing_policy: str = "neutral") -> float:
    """Return a bounded rainfall multiplier for mm per week.

    Saturating curve: 0.7 at 0 mm, rising toward 1.3 for heavy rain.
    Output stays in [0.7, 1.3]. Negative rain raises. None returns 1.0
    only when missing_policy is "neutral", else raises.
    """
    _check_missing_policy(missing_policy)
    if R is None:
        if missing_policy == "neutral":
            return 1.0
        raise ValueError("rainfall is missing (None)")
    r = _check_number(R, "R")
    if r < 0.0:
        raise ValueError(f"R must be >= 0 mm/week, got {R!r}")
    val = RAIN_LO + (RAIN_HI - RAIN_LO) * (1.0 - math.exp(-r / RAIN_SCALE_MM))
    return float(min(RAIN_HI, max(RAIN_LO, val)))


def climate_factor_bounds() -> tuple[float, float]:
    """Return the single shared (lo, hi) bounds for climate beta factors.

    Every climate input path (ClimateDriver entries and Scenario
    {"beta_mult": [...]} dicts) is checked against these bounds, so no
    caller can smuggle an out-of-range multiplier past the other.
    """
    return (MULT_LO, MULT_HI)


def combined_multiplier(T, R, missing_policy: str = "neutral") -> float:
    """Return temp times rain multiplier, clipped to [0.35, 1.95]."""
    _check_missing_policy(missing_policy)
    t = temp_multiplier(T, missing_policy)
    r = rain_multiplier(R, missing_policy)
    return float(min(MULT_HI, max(MULT_LO, t * r)))


@dataclass(frozen=True)
class ClimateDriver:
    """Weekly beta_mh multiplier driver.

    mode "constant" returns value for every week. mode "series" returns
    one stored multiplier per week with lag applied backward. Use the
    constant(), from_multipliers(), and from_series() makers instead of
    building this directly.
    """

    mode: str = "constant"
    value: float = 1.0
    multipliers: tuple[float, ...] = ()
    lag_weeks: int = 0
    source: str = ""
    missing_policy: str = "neutral"

    def __post_init__(self) -> None:
        if self.mode not in ("constant", "series"):
            raise ValueError(
                f"mode must be 'constant' or 'series', got {self.mode!r}"
            )
        object.__setattr__(self, "lag_weeks", _check_lag(self.lag_weeks))
        if self.mode == "constant":
            object.__setattr__(
                self, "value", _check_multiplier(self.value, "value")
            )
            if tuple(self.multipliers) != ():
                raise ValueError("constant driver must hold no series")
            object.__setattr__(self, "multipliers", ())
        else:
            vals = tuple(_check_multiplier(v, "multipliers entry") for v in self.multipliers)
            if not vals:
                raise ValueError("series driver needs at least one multiplier")
            object.__setattr__(self, "multipliers", vals)
        object.__setattr__(self, "missing_policy", _check_missing_policy(self.missing_policy))
        if not isinstance(self.source, str):
            raise ValueError(f"source must be a string, got {self.source!r}")

    @classmethod
    def constant(cls, value: float = 1.0, source: str = "") -> ClimateDriver:
        """Return a driver with one fixed multiplier for all weeks."""
        return cls(mode="constant", value=_check_multiplier(value, "value"),
                   source=source)

    @classmethod
    def from_multipliers(cls, values, lag_weeks: int = 0,
                         source: str = "") -> ClimateDriver:
        """Return a series driver from per week multipliers, oldest first."""
        if values is None or isinstance(values, (str, bytes)):
            raise ValueError("values must be a series of multipliers")
        try:
            items = list(values)
        except TypeError as exc:
            raise ValueError(f"values must be a series, got {values!r}") from exc
        if not items:
            raise ValueError("values must hold at least one multiplier")
        vals = tuple(_check_multiplier(v, "values entry") for v in items)
        return cls(mode="series", multipliers=vals, lag_weeks=_check_lag(lag_weeks),
                   source=source)

    @classmethod
    def from_series(
        cls,
        temp_weekly,
        rain_weekly,
        lag_weeks: int = 0,
        missing_policy: str = "neutral",
        source: str = "",
    ) -> ClimateDriver:
        """Return a series driver from weekly temperature and rainfall.

        The source string records where temp_weekly/rain_weekly came from
        (dataset name, station or grid cell); it travels with the driver
        into scenario metadata instead of being discarded.
        """
        _check_missing_policy(missing_policy)
        if temp_weekly is None or isinstance(temp_weekly, (str, bytes)):
            raise ValueError("temp_weekly must be a series")
        if rain_weekly is None or isinstance(rain_weekly, (str, bytes)):
            raise ValueError("rain_weekly must be a series")
        try:
            temps = list(temp_weekly)
            rains = list(rain_weekly)
        except TypeError as exc:
            raise ValueError("temp_weekly and rain_weekly must be series") from exc
        if not temps or len(temps) != len(rains):
            raise ValueError(
                "temp_weekly and rain_weekly must be non empty and equal length"
            )
        vals = tuple(
            combined_multiplier(t, r, missing_policy)
            for t, r in zip(temps, rains, strict=True)
        )
        return cls(mode="series", multipliers=vals, lag_weeks=_check_lag(lag_weeks),
                   source=source, missing_policy=missing_policy)

    def get_multiplier(self, week_idx: int) -> float:
        """Return the multiplier for week 0, 1, 2, ... in [0.35, 1.95].

        With lag L, week i uses series entry i - L. Weeks before the
        series start return 1.0. Indices past the series end raise
        IndexError. Negative indices raise ValueError.
        """
        if isinstance(week_idx, bool) or not isinstance(week_idx, Integral):
            raise ValueError(f"week_idx must be a whole number >= 0, got {week_idx!r}")
        week = int(week_idx)
        if week < 0:
            raise ValueError(f"week_idx must be >= 0, got {week_idx!r}")
        if self.mode == "constant":
            return float(self.value)
        pos = week - self.lag_weeks
        if pos < 0:
            return 1.0
        if pos >= len(self.multipliers):
            raise IndexError(
                f"week_idx {week} is past driver length {len(self.multipliers)}"
            )
        return float(self.multipliers[pos])

    def meta(self) -> dict:
        """Return forcing provenance: mode, lag, missing policy, source."""
        return {
            "mode": self.mode,
            "lag_weeks": int(self.lag_weeks),
            "missing_policy": self.missing_policy,
            "source": self.source,
            "bounds": list(climate_factor_bounds()),
        }

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict of this driver."""
        d: dict = {"mode": self.mode, "lag_weeks": int(self.lag_weeks),
                   "source": self.source, "missing_policy": self.missing_policy}
        if self.mode == "constant":
            d["value"] = float(self.value)
        else:
            d["multipliers"] = [float(v) for v in self.multipliers]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> ClimateDriver:
        """Rebuild a driver from to_dict output. Bad input raises."""
        if not isinstance(data, dict):
            raise ValueError(f"driver must be a dict, got {type(data).__name__}")
        known = {"mode", "value", "multipliers", "lag_weeks", "source", "missing_policy"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"driver has unknown keys {sorted(unknown)}")
        try:
            mode = data.get("mode", "constant")
            if mode == "constant":
                return cls(mode="constant", value=data.get("value", 1.0),
                           lag_weeks=data.get("lag_weeks", 0),
                           source=data.get("source", ""),
                           missing_policy=data.get("missing_policy", "neutral"))
            if mode == "series":
                return cls(mode="series",
                           multipliers=data["multipliers"],
                           lag_weeks=data.get("lag_weeks", 0),
                           source=data.get("source", ""),
                           missing_policy=data.get("missing_policy", "neutral"))
        except KeyError as exc:
            raise ValueError(f"driver missing key {exc}") from exc
        except TypeError as exc:
            raise ValueError(f"driver has bad field types: {exc}") from exc
        raise ValueError(f"mode must be 'constant' or 'series', got {mode!r}")


def disable() -> ClimateDriver:
    """Return a neutral driver whose multiplier is always 1.0."""
    return ClimateDriver.constant(1.0)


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
    return n_days


def _coerce_driver(climate_weekly, lag_weeks: int) -> ClimateDriver:
    """Return climate_weekly as a ClimateDriver.

    Accepts a ClimateDriver, a series of per week multipliers, or None
    for a neutral run. A driver holds its own lag, so passing lag_weeks
    with a driver raises.
    """
    if isinstance(climate_weekly, ClimateDriver):
        if _check_lag(lag_weeks) != 0:
            raise ValueError("lag lives in the driver; pass lag_weeks=0")
        return climate_weekly
    lag = _check_lag(lag_weeks)
    if climate_weekly is None:
        if lag != 0:
            raise ValueError("lag_weeks needs a climate series")
        return disable()
    return ClimateDriver.from_multipliers(climate_weekly, lag)


def simulate_with_climate(
    params: Params,
    init: InitialState,
    days: float,
    climate_weekly=None,
    lag_weeks: int = 0,
    dt: float = 0.25,
) -> SimResult:
    """Run the deterministic core with beta_mh scaled per week.

    Week w uses multiplier w of climate_weekly (a ClimateDriver, a series
    of multipliers, or None for neutral). Each 7 day block reuses
    simulate() with beta_mh scaled by that week multiplier, chaining the
    final state as the next block start. Same inputs give same outputs.
    days need not be a multiple of 7; a short final block uses its week
    multiplier. Weekly outputs hold full 7 day blocks only, as in
    simulate().
    """
    if not isinstance(params, Params):
        raise ValueError(f"params must be a Params, got {type(params).__name__}")
    if not isinstance(init, InitialState):
        raise ValueError(f"init must be an InitialState, got {type(init).__name__}")
    driver = _coerce_driver(climate_weekly, lag_weeks)
    n_days = _check_days(days)
    full, rest = divmod(n_days, 7)
    sizes = [7] * full + ([rest] if rest else [])

    cur = [init.S_h, init.E_h, init.I_h, init.R_h, init.S_m, init.E_m, init.I_m]
    off = [0.0, 0.0, 0.0]
    daily: list[list[np.ndarray]] = [[] for _ in range(7)]
    cums: list[list[np.ndarray]] = [[], [], []]
    week_h_exp: list[np.ndarray] = []
    week_h_inf: list[np.ndarray] = []
    week_m_exp: list[np.ndarray] = []
    step = 0.25
    names = ("S_h", "E_h", "I_h", "R_h", "S_m", "E_m", "I_m")
    for week, size in enumerate(sizes):
        mult = driver.get_multiplier(week)
        week_params = replace(params, beta_mh=params.beta_mh * mult)
        init_w = InitialState(
            S_h=cur[0],
            E_h=cur[1],
            I_h=cur[2],
            R_h=cur[3],
            S_m=cur[4],
            E_m=cur[5],
            I_m=cur[6],
        )
        res = simulate(week_params, init_w, days=size, dt=dt)
        step = res.dt
        skip = 0 if week == 0 else 1
        for slot, key in enumerate(names):
            daily[slot].append(getattr(res, key)[skip:])
        for slot, key in enumerate(("cum_h_exp", "cum_h_inf", "cum_m_exp")):
            cums[slot].append(getattr(res, key)[skip:] + off[slot])
            off[slot] += float(getattr(res, key)[-1])
        week_h_exp.append(res.weekly_h_exp)
        week_h_inf.append(res.weekly_h_inf)
        week_m_exp.append(res.weekly_m_exp)
        cur = [
            float(res.S_h[-1]),
            float(res.E_h[-1]),
            float(res.I_h[-1]),
            float(res.R_h[-1]),
            float(res.S_m[-1]),
            float(res.E_m[-1]),
            float(res.I_m[-1]),
        ]

    cat = np.concatenate
    return SimResult(
        times=np.arange(n_days + 1, dtype=float),
        S_h=cat(daily[0]),
        E_h=cat(daily[1]),
        I_h=cat(daily[2]),
        R_h=cat(daily[3]),
        S_m=cat(daily[4]),
        E_m=cat(daily[5]),
        I_m=cat(daily[6]),
        cum_h_exp=cat(cums[0]),
        cum_h_inf=cat(cums[1]),
        cum_m_exp=cat(cums[2]),
        weekly_h_exp=cat(week_h_exp) if week_h_exp else np.empty(0),
        weekly_h_inf=cat(week_h_inf) if week_h_inf else np.empty(0),
        weekly_m_exp=cat(week_m_exp) if week_m_exp else np.empty(0),
        dt=step,
        days=n_days,
        engine_version=ENGINE_VERSION,
    )
