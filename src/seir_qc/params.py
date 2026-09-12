"""Parameter and initial state holders for the v0.2 core.

This module holds input values only. It does no simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _need_finite(name: str, value: float) -> float:
    """Return value as float or raise ValueError when it is not finite."""
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class Params:
    """Model parameters for one simulation run.

    Meaning and unit of each field:

    - beta_mh: effective mosquito to human transmission rate, per day, >= 0.
      It scales how fast one infectious mosquito causes human infections.
    - beta_hm: effective human to mosquito transmission rate, per day, >= 0.
      It scales how fast one infectious human causes mosquito infections.
    - sigma_h: human progression rate from exposed to infectious, per day, > 0.
      Its inverse is the mean latent period in days.
    - gamma_h: human recovery rate out of the infectious state, per day, > 0.
      Its inverse is the mean infectious period in days.
    - sigma_m: mosquito progression rate from exposed to infectious, per day,
      > 0. Its inverse is the mean extrinsic incubation period in days.
    - mu_m: adult mosquito death rate, per day, > 0. Its inverse is the mean
      adult lifetime in days under exponential mortality.
    - Lambda_m: recruitment rate of adult female mosquitoes, mosquitoes per
      day, >= 0.
    - N_h: human population in the simulation, persons, > 0.

    There are no production defaults here. Tests pass explicit values.
    """

    beta_mh: float
    beta_hm: float
    sigma_h: float
    gamma_h: float
    sigma_m: float
    mu_m: float
    Lambda_m: float
    N_h: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "beta_mh", _need_finite("beta_mh", self.beta_mh))
        object.__setattr__(self, "beta_hm", _need_finite("beta_hm", self.beta_hm))
        object.__setattr__(self, "sigma_h", _need_finite("sigma_h", self.sigma_h))
        object.__setattr__(self, "gamma_h", _need_finite("gamma_h", self.gamma_h))
        object.__setattr__(self, "sigma_m", _need_finite("sigma_m", self.sigma_m))
        object.__setattr__(self, "mu_m", _need_finite("mu_m", self.mu_m))
        object.__setattr__(self, "Lambda_m", _need_finite("Lambda_m", self.Lambda_m))
        object.__setattr__(self, "N_h", _need_finite("N_h", self.N_h))
        if self.beta_mh < 0:
            raise ValueError(f"beta_mh must be >= 0, got {self.beta_mh}")
        if self.beta_hm < 0:
            raise ValueError(f"beta_hm must be >= 0, got {self.beta_hm}")
        if self.sigma_h <= 0:
            raise ValueError(f"sigma_h must be > 0, got {self.sigma_h}")
        if self.gamma_h <= 0:
            raise ValueError(f"gamma_h must be > 0, got {self.gamma_h}")
        if self.sigma_m <= 0:
            raise ValueError(f"sigma_m must be > 0, got {self.sigma_m}")
        if self.mu_m <= 0:
            raise ValueError(f"mu_m must be > 0, got {self.mu_m}")
        if self.Lambda_m < 0:
            raise ValueError(f"Lambda_m must be >= 0, got {self.Lambda_m}")
        if self.N_h <= 0:
            raise ValueError(f"N_h must be > 0, got {self.N_h}")


@dataclass(frozen=True)
class InitialState:
    """Starting compartment counts.

    All fields are counts of people or adult female mosquitoes, so each must
    be >= 0. The human fields must add up to N_h. That sum check needs N_h,
    so it runs in validate(), not here.
    """

    S_h: float
    E_h: float
    I_h: float
    R_h: float
    S_m: float
    E_m: float
    I_m: float

    def __post_init__(self) -> None:
        for name in ("S_h", "E_h", "I_h", "R_h", "S_m", "E_m", "I_m"):
            raw = getattr(self, name)
            val = _need_finite(name, raw)
            object.__setattr__(self, name, val)
            if val < 0:
                raise ValueError(f"{name} must be >= 0, got {raw!r}")

    def validate(self, n_h: float, tol: float = 1e-6) -> None:
        """Check that human compartments sum to N_h within tolerance.

        tol is a relative tolerance scaled by max(1, N_h).
        """
        n_h = _need_finite("N_h", n_h)
        if n_h <= 0:
            raise ValueError(f"N_h must be > 0, got {n_h}")
        total = self.S_h + self.E_h + self.I_h + self.R_h
        if abs(total - n_h) > tol * max(1.0, n_h):
            raise ValueError(
                f"human states sum to {total}, expected N_h={n_h} within tol={tol}"
            )
