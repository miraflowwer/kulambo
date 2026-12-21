"""Probabilistic & point forecast evaluation matching docs/EVALUATION_PROTOCOL.md.

Implements:
- Exact Bracher et al. (2021) Weighted Interval Score (WIS) for 5 quantiles
  (q05, q10, q50, q90, q95)
- Pinball loss per quantile
- Empirical 80% (q10-q90) and 90% (q05-q95) coverage (overall, by horizon, top quartile)
- Mean interval width / sharpness
- Zero-safe MASE / WAPE / MAE / RMSE
- Strict y_hat >= 0 and non-crossing quantile assertions
- Circular block bootstrap (L_boot=8, B=10,000)
- Modified Diebold-Mariano test with Harvey-Leybourne-Newbold (HLN) adjustment
"""

from __future__ import annotations

import math
import random
from typing import Any

from kulambo.config import (
    BLOCK_BOOTSTRAP_LENGTH,
    BLOCK_BOOTSTRAP_RESAMPLES,
    QUANTILES,
    WINNER_MAX_COVERAGE_ERR_PP,
    WINNER_MIN_WIS_REDUCTION_PCT,
)


def enforce_nonnegative_noncrossing(q_row: list[float] | tuple[float, ...]) -> list[float]:
    """Assert 5 quantiles are finite, non-negative, and monotonically non-decreasing."""
    if len(q_row) != 5:
        raise ValueError(f"Expected 5 quantiles {QUANTILES}, got {len(q_row)}")
    vals = [float(v) for v in q_row]
    for i, v in enumerate(vals):
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"Quantile index {i} is non-finite: {v}")
        if v < 0.0:
            raise ValueError(f"Predicted quantile index {i} is negative: {v}")
        if i > 0 and v < vals[i - 1]:
            raise ValueError(f"Quantile crossing detected: q[{i - 1}]={vals[i - 1]} > q[{i}]={v}")
    return vals


def clip_and_sort_quantiles(q_row: list[float] | tuple[float, ...]) -> list[float]:
    """Project raw predicted quantiles onto non-negative, non-crossing cone."""
    if len(q_row) != 5:
        raise ValueError(f"Expected 5 quantiles, got {len(q_row)}")
    return sorted(max(0.0, float(v)) for v in q_row)


def interval_score(lower: float, upper: float, y: float, alpha: float) -> float:
    """Exact interval score IS_alpha(l, u; y)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if upper < lower:
        raise ValueError(f"Interval inverted: lower={lower} > upper={upper}")
    penalty = 0.0
    if y < lower:
        penalty = (2.0 / alpha) * (lower - y)
    elif y > upper:
        penalty = (2.0 / alpha) * (y - upper)
    return (upper - lower) + penalty


def weighted_interval_score(y: float, q_row: list[float] | tuple[float, ...]) -> float:
    """Exact Bracher et al. (2021) WIS for (q05, q10, q50, q90, q95).

    With K=2 central intervals (alpha_1=0.20 for q10-q90, alpha_2=0.10 for q05-q95):
    WIS = (1 / (K + 0.5)) * (0.5 * |y - q50| + 0.10 * IS_0.20 + 0.05 * IS_0.10)
    """
    q05, q10, q50, q90, q95 = enforce_nonnegative_noncrossing(q_row)
    is_80 = interval_score(q10, q90, y, alpha=0.20)
    is_90 = interval_score(q05, q95, y, alpha=0.10)
    return (1.0 / 2.5) * (0.5 * abs(y - q50) + (0.20 / 2.0) * is_80 + (0.10 / 2.0) * is_90)


def pinball_loss(y: float, y_hat: float, q: float) -> float:
    """Quantile (pinball) loss at level q in (0, 1)."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must be in (0, 1), got {q}")
    diff = y - y_hat
    return max(q * diff, (q - 1.0) * diff)


def evaluate_forecasts(
    y_true: list[float],
    q_preds: list[list[float]],
    horizons: list[int] | None = None,
    naive_scale_mae: float | None = None,
) -> dict[str, Any]:
    """Evaluate a matched array of (y_true, q_preds) forecasts."""
    n = len(y_true)
    if n == 0 or n != len(q_preds):
        raise ValueError("y_true and q_preds must be non-empty and equal length.")
    if horizons is not None and len(horizons) != n:
        raise ValueError("horizons must match length of y_true.")

    wis_list: list[float] = []
    ae_list: list[float] = []
    se_list: list[float] = []
    cov80_list: list[bool] = []
    cov90_list: list[bool] = []
    w80_list: list[float] = []
    w90_list: list[float] = []
    pb_sums = [0.0] * 5

    for y, qr in zip(y_true, q_preds, strict=True):
        q05, q10, q50, q90, q95 = enforce_nonnegative_noncrossing(qr)
        wis_list.append(weighted_interval_score(y, [q05, q10, q50, q90, q95]))
        ae_list.append(abs(y - q50))
        se_list.append((y - q50) ** 2)
        cov80_list.append(q10 <= y <= q90)
        cov90_list.append(q05 <= y <= q95)
        w80_list.append(q90 - q10)
        w90_list.append(q95 - q05)
        for j, q_lvl in enumerate(QUANTILES):
            pb_sums[j] += pinball_loss(y, [q05, q10, q50, q90, q95][j], q_lvl)

    sum_y = sum(abs(y) for y in y_true)
    mae = sum(ae_list) / n
    rmse = math.sqrt(sum(se_list) / n)
    wape = (sum(ae_list) / sum_y) if sum_y > 0 else None
    mase = (mae / naive_scale_mae) if (naive_scale_mae is not None and naive_scale_mae > 0) else None

    # Top-quartile high-incidence regime coverage (linear-interpolated 75th percentile)
    sorted_y = sorted(y_true)
    pos = 0.75 * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    q75_thresh = sorted_y[lo] * (1.0 - (pos - lo)) + sorted_y[hi] * (pos - lo)
    top_idx = [i for i, y in enumerate(y_true) if y >= q75_thresh]
    cov80_top = sum(1 for i in top_idx if cov80_list[i]) / len(top_idx) if top_idx else None
    cov90_top = sum(1 for i in top_idx if cov90_list[i]) / len(top_idx) if top_idx else None

    by_horizon: dict[int, dict[str, float]] = {}
    if horizons is not None:
        for h in sorted(set(horizons)):
            idxs = [i for i, hh in enumerate(horizons) if hh == h]
            by_horizon[h] = {
                "n": float(len(idxs)),
                "wis": sum(wis_list[i] for i in idxs) / len(idxs),
                "cov80": sum(1 for i in idxs if cov80_list[i]) / len(idxs),
                "cov90": sum(1 for i in idxs if cov90_list[i]) / len(idxs),
                "mae": sum(ae_list[i] for i in idxs) / len(idxs),
                "width80": sum(w80_list[i] for i in idxs) / len(idxs),
                "width90": sum(w90_list[i] for i in idxs) / len(idxs),
            }

    return {
        "n": n,
        "wis": sum(wis_list) / n,
        "wis_per_obs": wis_list,
        "pinball_by_q": {f"q{int(q * 100):02d}": pb_sums[j] / n for j, q in enumerate(QUANTILES)},
        "cov80": sum(cov80_list) / n,
        "cov90": sum(cov90_list) / n,
        "cov80_top_quartile": cov80_top,
        "cov90_top_quartile": cov90_top,
        "mean_width80": sum(w80_list) / n,
        "mean_width90": sum(w90_list) / n,
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "mase": mase,
        "by_horizon": by_horizon,
    }


def aggregate_wis_by_origin(
    origins: list[Any],
    wis_per_obs: list[float],
) -> tuple[list[Any], list[float]]:
    """Average multi-horizon WIS scores per unique forecast origin in sorted order.

    Use this before ``circular_block_bootstrap_diff`` so ``L_boot=8`` resamples
    8-week origin blocks (1 entry = 1 forecast origin), never flattened
    ``(origin, horizon)`` rows.
    """
    n = len(origins)
    if n == 0 or n != len(wis_per_obs):
        raise ValueError("origins and wis_per_obs must be non-empty and equal length.")
    buckets: dict[Any, list[float]] = {}
    for origin, score in zip(origins, wis_per_obs, strict=True):
        buckets.setdefault(origin, []).append(float(score))
    ordered_origins = sorted(buckets.keys())
    origin_scores = [sum(buckets[o]) / len(buckets[o]) for o in ordered_origins]
    return ordered_origins, origin_scores


def circular_block_bootstrap_diff(
    scores_model: list[float],
    scores_comparator: list[float],
    block_length: int = BLOCK_BOOTSTRAP_LENGTH,
    n_resamples: int = BLOCK_BOOTSTRAP_RESAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired circular block bootstrap on (scores_model - scores_comparator).

    Callers evaluating multi-horizon forecasts MUST pass origin-aggregated series
    (e.g. from ``aggregate_wis_by_origin``) so ``block_length=8`` corresponds to
    8-week origin blocks, not flattened ``(origin, horizon)`` rows.
    Negative `mean_diff` indicates `model` improves over `comparator` (lower loss).
    """
    n = len(scores_model)
    if n == 0 or n != len(scores_comparator):
        raise ValueError("Score arrays must be non-empty and equal length.")
    b_len = max(1, min(block_length, n))
    diffs = [m - c for m, c in zip(scores_model, scores_comparator, strict=True)]
    obs_mean = sum(diffs) / n

    rng = random.Random(seed)
    n_blocks = math.ceil(n / b_len)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        count = 0
        for _ in range(n_blocks):
            start = rng.randrange(n)
            for k in range(b_len):
                if count >= n:
                    break
                total += diffs[(start + k) % n]
                count += 1
        boot_means.append(total / n)

    boot_means.sort()
    lo_idx = int(0.025 * (n_resamples - 1))
    hi_idx = int(0.975 * (n_resamples - 1))
    ci_lo = boot_means[lo_idx]
    ci_hi = boot_means[hi_idx]
    return {
        "mean_diff": obs_mean,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "ci95_excludes_zero": (ci_lo > 0.0) or (ci_hi < 0.0),
        "block_length": b_len,
        "n_resamples": n_resamples,
    }


def hln_modified_diebold_mariano(
    errors_model: list[float],
    errors_comparator: list[float],
    horizon: int = 1,
) -> dict[str, float]:
    """Modified Diebold-Mariano test with Harvey-Leybourne-Newbold (1997) adjustment.

    Uses squared-error loss differential d_t = e_model_t^2 - e_comp_t^2 and normal
    two-sided p-value approximation (exact t-tail approximation for large n).
    """
    n = len(errors_model)
    if n < 5 or n != len(errors_comparator):
        raise ValueError("Need >= 5 matched observations for HLN Diebold-Mariano test.")
    d = [(e1 ** 2) - (e2 ** 2) for e1, e2 in zip(errors_model, errors_comparator, strict=True)]
    d_bar = sum(d) / n

    def _gamma(k: int) -> float:
        return sum((d[t] - d_bar) * (d[t - k] - d_bar) for t in range(k, n)) / n

    max_lag = max(0, horizon - 1)
    var_sum = _gamma(0) + 2.0 * sum(_gamma(k) for k in range(1, min(max_lag + 1, n)))
    if var_sum <= 1e-18:
        return {"dm_stat": 0.0, "hln_stat": 0.0, "p_value_approx": 1.0, "mean_loss_diff": d_bar}

    dm_stat = d_bar / math.sqrt(var_sum / n)
    hln_factor = math.sqrt((n + 1.0 - 2.0 * horizon + horizon * (horizon - 1.0) / n) / n)
    hln_stat = dm_stat * hln_factor
    # Two-sided normal approximation using erfc
    p_val = math.erfc(abs(hln_stat) / math.sqrt(2.0))
    return {
        "dm_stat": dm_stat,
        "hln_stat": hln_stat,
        "p_value_approx": p_val,
        "mean_loss_diff": d_bar,
    }


def check_empirical_winner_gate(
    wis_candidate: float,
    wis_best_baseline: float,
    boot_result: dict[str, Any],
    cov80: float,
    cov90: float,
    false_alarms_candidate: float,
    false_alarms_baseline: float,
) -> dict[str, Any]:
    """Apply pre-registered Empirical Winner Selection Gate (EVALUATION_PROTOCOL.md)."""
    if wis_best_baseline <= 0:
        raise ValueError("wis_best_baseline must be positive.")
    reduction_pct = (wis_best_baseline - wis_candidate) / wis_best_baseline * 100.0
    ci_ok = bool(boot_result.get("ci95_excludes_zero")) and float(boot_result.get("mean_diff", 0.0)) < 0.0
    cov80_ok = abs(cov80 * 100.0 - 80.0) <= WINNER_MAX_COVERAGE_ERR_PP
    cov90_ok = abs(cov90 * 100.0 - 90.0) <= WINNER_MAX_COVERAGE_ERR_PP
    fa_ok = false_alarms_candidate <= false_alarms_baseline
    passed = (reduction_pct >= WINNER_MIN_WIS_REDUCTION_PCT) and ci_ok and cov80_ok and cov90_ok and fa_ok
    return {
        "wis_reduction_pct": round(reduction_pct, 4),
        "ci95_excludes_zero": ci_ok,
        "cov80_within_6pp": cov80_ok,
        "cov90_within_6pp": cov90_ok,
        "false_alarms_not_worse": fa_ok,
        "passed": passed,
    }
