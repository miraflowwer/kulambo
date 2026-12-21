#!/usr/bin/env python3
"""Phase 1 baseline evaluation runner for Kulambo (train -> dev ONLY).

Evaluates configured baseline models on the exact same matched
(forecast_origin, horizon) grid across:
- All 4 reporting-delay regimes from `data/manifests/split_manifest.json`:
  retrospective_zero (0,0), min_realistic (1,1), conservative_lgu (2,1), no_weather
- Primary horizons h in {1, 2, 3, 4} and secondary drop-off h in {5, 6, 7, 8}
- Full dev slice (2021-2023) AND post-COVID dev slice (2022-2023)
- Probabilistic WIS, Pinball, Cov80/Cov90, Width80/Width90, top-quartile coverage,
  zero-safe MASE (training-only 52-week naive MAE) & WAPE
- Paired circular block bootstrap (L_boot=8, B=10,000) vs SeasonalNaive52 using
  `aggregate_wis_by_origin` first
- Causal PIDSR outbreak alert evaluation (`target_period_end`, explicit `horizon=h`)
  under both standard 5-year window and COVID-excluded {2020, 2021} sensitivity

STRICT HOLDOUT ISOLATION: raises RuntimeError if ANY 2024 or 2025 row enters
Phase 1 training or dev evaluation. Outputs ONLY aggregate JSON scorecards and
schema-valid `dev_run_manifest.json` (never raw UPRI-NOAH CSVs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kulambo.config import (
    BLOCK_BOOTSTRAP_LENGTH,
    BLOCK_BOOTSTRAP_RESAMPLES,
    HORIZONS_PRIMARY,
    HORIZONS_SECONDARY,
    QC_PRIMARY_WEATHER_COLUMNS,
    QUANTILES,
    RUN_MANIFEST_SCHEMA_VERSION,
    SPLIT_MANIFEST_PATH,
)
from kulambo.data.feature_engineering import (
    build_supervised_table,
    resolve_delay_regime,
)
from kulambo.data.fetch_upri_noah import load_qc_weekly_rows
from kulambo.data.leakage_guard import (
    FoldMedianImputer,
    FoldScaler,
    embargo_rows,
)
from kulambo.models.baselines import (
    Chronos2Wrapper,
    ETSQuantile,
    LightGBMQuantile,
    RidgeQuantile,
    SeasonalNaive52,
    XGBoostQuantile,
)
from kulambo.models.evaluation import (
    aggregate_wis_by_origin,
    check_empirical_winner_gate,
    circular_block_bootstrap_diff,
    clip_and_sort_quantiles,
    evaluate_forecasts,
)
from kulambo.models.thresholds import (
    compute_pidsr_thresholds,
    evaluate_outbreak_alerts,
)

ALL_MODELS: tuple[str, ...] = (
    "seasonal_naive",
    "ridge",
    "ets",
    "lightgbm",
    "xgboost",
    "chronos2",
)
STDLIB_MODELS: tuple[str, ...] = ("seasonal_naive", "ridge")
ALL_HORIZONS: tuple[int, ...] = HORIZONS_PRIMARY + HORIZONS_SECONDARY
DEFAULT_CASE_LAGS: tuple[int, ...] = (1, 2, 3, 4, 8)
DEFAULT_WEATHER_LAGS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
RIDGE_WEATHER_LAGS: tuple[int, ...] = (2, 4, 8)
RIDGE_WEATHER_COLS: tuple[str, ...] = (
    "RF_NASA",
    "Temp_ERA5-Land",
    "RH_ERA5-Land",
    "SH_ERA5-Land",
)
COVID_EXCLUDE_YEARS: frozenset[int] = frozenset({2020, 2021})


def load_split_manifest(path: Path = SPLIT_MANIFEST_PATH) -> tuple[dict[str, Any], str]:
    """Load split_manifest.json and return (parsed_dict, sha256_hex)."""
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def assert_no_holdout_leakage(
    rows: list[dict[str, Any]],
    max_allowed_date: str = "2023-12-31",
    label: str = "evaluation",
) -> None:
    """Hard guard: raise RuntimeError if any 2024/2025 holdout row enters dev."""
    for row in rows:
        dt = row.get("target_period_end") or row.get("period_end") or ""
        dt_str = str(dt)[:10]
        if not dt_str:
            continue
        if dt_str > max_allowed_date:
            raise RuntimeError(
                f"HOLDOUT ISOLATION VIOLATION in {label}: encountered date {dt_str!r} "
                f"> dev cutoff {max_allowed_date!r}. 2024-2025 holdout is strictly untouched."
            )
        yr_val = row.get("target_yr") if "target_yr" in row else row.get("YR")
        if yr_val is not None and int(yr_val) >= 2024:
            raise RuntimeError(
                f"HOLDOUT ISOLATION VIOLATION in {label}: encountered year {yr_val} >= 2024."
            )


def exceedance_prob_from_quantiles(q_row: list[float], threshold: float) -> float:
    """Derive P(Y > threshold) monotonically from predicted 5 quantiles.

    Uses piecewise-linear interpolation over (q05, q10, q50, q90, q95) so the
    resulting probability is guaranteed non-increasing in `threshold` and
    non-decreasing in every quantile value.
    """
    q05, q10, q50, q90, q95 = clip_and_sort_quantiles(q_row)
    qs = (q05, q10, q50, q90, q95)
    cdfs = QUANTILES  # (0.05, 0.10, 0.50, 0.90, 0.95)
    if threshold < qs[0]:
        return 1.0
    if threshold > qs[-1]:
        return 0.0
    for j in range(len(qs) - 1):
        lo, hi = qs[j], qs[j + 1]
        if lo <= threshold <= hi:
            if hi <= lo:
                # Exact tie at quantile point: use upper CDF conservatively
                continue
            frac = (threshold - lo) / (hi - lo)
            cdf = cdfs[j] + (cdfs[j + 1] - cdfs[j]) * frac
            return max(0.0, min(1.0, 1.0 - cdf))
    # Exact tie at qs[-1] (e.g. threshold == q95 or all quantiles equal threshold)
    matching = [cdfs[i] for i, qv in enumerate(qs) if qv == threshold]
    if matching:
        return max(0.0, min(1.0, 1.0 - max(matching)))
    return 0.0


def _compute_train_naive_scale_mae(train_rows: list[dict[str, Any]], season_length: int = 52) -> float:
    """Compute strictly training-only 52-week seasonal naive MAE for MASE scaling."""
    ys = [float(r["case_count"]) for r in train_rows if r.get("case_count") is not None]
    if len(ys) <= season_length:
        return 1.0
    diffs = [abs(ys[t] - ys[t - season_length]) for t in range(season_length, len(ys))]
    mae = sum(diffs) / len(diffs)
    return mae if mae > 0.0 else 1.0


def _git_short_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _row_available_date_with_delay(target_period_end: str, surv_delay_weeks: int) -> str:
    """ISO date when a row's case_count becomes observable under surv_delay_weeks."""
    from datetime import date, timedelta

    d = date.fromisoformat(target_period_end[:10]) + timedelta(days=7 * surv_delay_weeks)
    return d.isoformat()


def _feature_columns(rows: list[dict[str, Any]]) -> list[str]:
    meta = {
        "entity_id",
        "forecast_origin",
        "origin_yr",
        "origin_wn",
        "target_period_end",
        "target_yr",
        "target_wn",
        "horizon",
        "y",
    }
    return [k for k in rows[0].keys() if k not in meta]


def _impute_and_extract_matrix(
    train_rows: list[dict[str, Any]],
    eval_row: dict[str, Any],
    feat_cols: list[str],
    scale: bool = False,
) -> tuple[list[list[float]], list[float], list[list[float]]]:
    """Fit median imputer (and optional scaler) strictly inside `train_rows`."""
    imputer = FoldMedianImputer().fit(train_rows, feat_cols)
    tr_imp = imputer.transform(train_rows, feat_cols)
    ev_imp = imputer.transform([eval_row], feat_cols)
    if scale:
        scaler = FoldScaler().fit(tr_imp, feat_cols)
        tr_imp = scaler.transform(tr_imp, feat_cols)
        ev_imp = scaler.transform(ev_imp, feat_cols)
    x_tr = [[float(r[c]) for c in feat_cols] for r in tr_imp]
    y_tr = [float(r["y"]) for r in train_rows]
    x_ev = [[float(ev_imp[0][c]) for c in feat_cols]]
    return x_tr, y_tr, x_ev


def _build_chronos_context_df(obs_rows: list[dict[str, Any]], item_id: str = "PH_QC") -> Any:
    """Build a regular 7D-spaced Chronos-2 context frame.

    Uses a sequential ``pd.date_range("2010-01-01", periods=len(obs_rows), freq="7D")``
    instead of irregular ``upri_52block`` ``period_end`` dates because 8/9-day
    Dec 31 block-52 boundaries break ``pd.infer_freq()`` in ``chronos-forecasting>=2.0``.
    """
    import pandas as pd

    return pd.DataFrame({
        "item_id": [item_id] * len(obs_rows),
        "timestamp": pd.date_range("2010-01-01", periods=len(obs_rows), freq="7D"),
        "target": [float(r["case_count"]) for r in obs_rows],
    })


def _build_chronos_batch_context_df(
    origin_obs_pairs: list[tuple[str, list[dict[str, Any]]]],
) -> Any:
    """Concatenate per-origin regular-7D context frames for one batched Chronos-2 call."""
    import pandas as pd

    frames = [
        _build_chronos_context_df(obs, item_id=f"PH_QC__{origin}")
        for origin, obs in origin_obs_pairs
    ]
    return pd.concat(frames, ignore_index=True)


def _split_chronos_batch_predictions(
    pred_df: Any,
    expected_origins: list[str],
    prediction_length: int,
) -> dict[str, list[list[float]]]:
    """Split a batched Chronos-2 prediction frame back into origin -> quantile horizon lists."""
    if isinstance(pred_df, list):
        cols = list(pred_df[0].keys()) if pred_df else []
        col_data = {c: [row[c] for row in pred_df] for c in cols}
    else:
        cols = list(pred_df.columns)
        col_data = {c: list(pred_df[c]) for c in cols}

    if "item_id" not in col_data:
        raise KeyError(f"Batched Chronos-2 prediction frame missing 'item_id' column; got {cols}")

    item_ids = col_data["item_id"]
    timestamps = col_data.get("timestamp")
    grouped: dict[str, list[int]] = {}
    for idx, item_id in enumerate(item_ids):
        grouped.setdefault(str(item_id), []).append(idx)

    out: dict[str, list[list[float]]] = {}
    for origin in expected_origins:
        item_key = f"PH_QC__{origin}"
        idxs = grouped.get(item_key)
        if not idxs:
            raise RuntimeError(f"Missing batched Chronos-2 predictions for item_id={item_key!r}")
        if timestamps is not None:
            idxs = sorted(idxs, key=lambda i: timestamps[i])
        sub_rows = [{c: col_data[c][i] for c in cols if c not in ("item_id", "timestamp", "target_name", "predictions")} for i in idxs]
        q_rows = Chronos2Wrapper.extract_chronos2_quantiles(sub_rows)
        if len(q_rows) < prediction_length:
            raise RuntimeError(
                f"Chronos-2 returned {len(q_rows)} steps for {item_key!r}, expected >= {prediction_length}"
            )
        out[origin] = q_rows[:prediction_length]
    return out


def _collect_dev_origins_by_horizon(
    qc_le_dev: list[dict[str, Any]],
    dev_start: str,
    dev_end: str,
    horizons: tuple[int, ...] = ALL_HORIZONS,
) -> tuple[dict[int, list[dict[str, Any]]], list[str]]:
    """Collect base matched dev rows per horizon and the sorted union of dev origins."""
    base_eval_by_h: dict[int, list[dict[str, Any]]] = {}
    origin_set: set[str] = set()
    for h in horizons:
        base_table = build_supervised_table(
            series_rows=qc_le_dev,
            horizon=h,
            case_lags=(),
            weather_lags=(),
            weather_cols=(),
            regime_name="no_weather",
        )
        assert_no_holdout_leakage(base_table, max_allowed_date=dev_end, label=f"base_h{h}")
        ev_rows = [
            r for r in base_table
            if dev_start <= str(r["target_period_end"]) <= dev_end
        ]
        base_eval_by_h[h] = ev_rows
        for r in ev_rows:
            origin_set.add(str(r["forecast_origin"]))
    return base_eval_by_h, sorted(origin_set)


def _build_univariate_cache_for_delay(
    model_name: str,
    qc_le_dev: list[dict[str, Any]],
    origins: list[str],
    max_horizon: int,
    surv_delay: int,
    ets_refit_every: int = 4,
    chronos_wrapper: Chronos2Wrapper | None = None,
) -> dict[str, list[list[float]]]:
    """Compute causal forecasts for horizons 1..max_horizon ONCE per unique (origin, surv_delay).

    Returns ``{origin: [q_step1, ..., q_step_{max_horizon + surv_delay}]}`` so each
    regime slices ``q_list[h + surv_delay - 1]`` for ``h in 1..max_horizon``.
    """
    sorted_origins = sorted(origins)
    pred_len = max_horizon + surv_delay
    cache: dict[str, list[list[float]]] = {}

    if model_name == "seasonal_naive":
        for origin in sorted_origins:
            obs = [
                r for r in embargo_rows(qc_le_dev, forecast_origin=origin, surveillance_delay_weeks=surv_delay)
                if r.get("case_count") is not None
            ]
            y_obs = [float(r["case_count"]) for r in obs]
            raw_seq = SeasonalNaive52(season_length=52).fit(y_obs).predict_quantiles(pred_len)
            cache[origin] = [clip_and_sort_quantiles(q) for q in raw_seq]
        return cache

    if model_name == "ets":
        step_every = max(1, int(ets_refit_every))
        cached_ets: ETSQuantile | None = None
        fit_obs_len = -1
        for idx, origin in enumerate(sorted_origins):
            obs = [
                r for r in embargo_rows(qc_le_dev, forecast_origin=origin, surveillance_delay_weeks=surv_delay)
                if r.get("case_count") is not None
            ]
            y_obs = [float(r["case_count"]) for r in obs]
            offset = len(y_obs) - fit_obs_len
            if cached_ets is None or (idx % step_every == 0) or offset < 0:
                cached_ets = ETSQuantile(season_length=52).fit(y_obs)
                fit_obs_len = len(y_obs)
                offset = 0
            full_q = cached_ets.predict_quantiles(offset + pred_len)
            cache[origin] = [clip_and_sort_quantiles(q) for q in full_q[offset : offset + pred_len]]
        return cache

    if model_name == "chronos2":
        if chronos_wrapper is None:
            raise RuntimeError("chronos_wrapper must be loaded before predicting with chronos2.")
        origin_obs_pairs: list[tuple[str, list[dict[str, Any]]]] = []
        for origin in sorted_origins:
            obs = [
                r for r in embargo_rows(qc_le_dev, forecast_origin=origin, surveillance_delay_weeks=surv_delay)
                if r.get("case_count") is not None
            ]
            origin_obs_pairs.append((origin, obs))
        ctx_df = _build_chronos_batch_context_df(origin_obs_pairs)
        pred_df = chronos_wrapper.predict_zero_shot(ctx_df, prediction_length=pred_len)
        return _split_chronos_batch_predictions(pred_df, expected_origins=sorted_origins, prediction_length=pred_len)

    raise ValueError(f"Unknown univariate model: {model_name!r}")


def _predict_tabular_model(
    model_name: str,
    all_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    horizon: int,
    surv_delay: int,
    ridge_alpha: float = 10.0,
    ridge_refit_every: int = 13,
    tree_refit_every: int = 13,
) -> dict[str, list[float]]:
    """Generate strictly causal expanding-window predictions keyed by `forecast_origin`."""
    feat_cols = _feature_columns(all_rows)
    preds: dict[str, list[float]] = {}

    if model_name == "ridge":
        step_every = max(1, int(ridge_refit_every))
        for block_start in range(0, len(eval_rows), step_every):
            block = eval_rows[block_start : block_start + step_every]
            origin = str(block[0]["forecast_origin"])
            cutoff = _row_available_date_with_delay(origin, -surv_delay) if surv_delay > 0 else origin
            train_rows = [
                r for r in all_rows
                if str(r["target_period_end"]) <= origin and str(r["target_period_end"]) <= cutoff
            ]
            assert_no_holdout_leakage(train_rows, label=f"ridge_train_h{horizon}")
            cached_imp = FoldMedianImputer().fit(train_rows, feat_cols)
            tr_imp = cached_imp.transform(train_rows, feat_cols)
            cached_sc = FoldScaler().fit(tr_imp, feat_cols)
            tr_sc = cached_sc.transform(tr_imp, feat_cols)
            x_tr = [[float(r[c]) for c in feat_cols] for r in tr_sc]
            y_tr = [float(r["y"]) for r in train_rows]
            # Embargo = h - 1 guarantees zero target overlap in expanding-window OOF residuals.
            cached_model = RidgeQuantile(alpha=ridge_alpha).fit(x_tr, y_tr, embargo=horizon - 1)
            block_sc = cached_sc.transform(cached_imp.transform(block, feat_cols), feat_cols)
            x_block = [[float(r[c]) for c in feat_cols] for r in block_sc]
            q_block = cached_model.predict_quantiles(x_block)
            for ev, q_row in zip(block, q_block, strict=True):
                preds[str(ev["forecast_origin"])] = clip_and_sort_quantiles(q_row)
        return preds

    if model_name in ("lightgbm", "xgboost"):
        step_every = max(1, int(tree_refit_every))
        for block_start in range(0, len(eval_rows), step_every):
            block = eval_rows[block_start : block_start + step_every]
            origin = str(block[0]["forecast_origin"])
            cutoff = _row_available_date_with_delay(origin, -surv_delay) if surv_delay > 0 else origin
            train_rows = [
                r for r in all_rows
                if str(r["target_period_end"]) <= origin and str(r["target_period_end"]) <= cutoff
            ]
            assert_no_holdout_leakage(train_rows, label=f"{model_name}_train_h{horizon}")
            cached_imp_t = FoldMedianImputer().fit(train_rows, feat_cols)
            tr_imp = cached_imp_t.transform(train_rows, feat_cols)
            x_tr = [[float(r[c]) for c in feat_cols] for r in tr_imp]
            y_tr = [float(r["y"]) for r in train_rows]
            cached_tree: LightGBMQuantile | XGBoostQuantile = (
                LightGBMQuantile().fit(x_tr, y_tr)
                if model_name == "lightgbm"
                else XGBoostQuantile().fit(x_tr, y_tr)
            )
            block_imp = cached_imp_t.transform(block, feat_cols)
            x_block = [[float(r[c]) for c in feat_cols] for r in block_imp]
            q_block = cached_tree.predict_quantiles(x_block)
            for ev, q_row in zip(block, q_block, strict=True):
                preds[str(ev["forecast_origin"])] = clip_and_sort_quantiles(q_row)
        return preds

    raise ValueError(f"Unknown tabular model: {model_name!r}")


def _slice_records(
    records: list[dict[str, Any]],
    horizons: tuple[int, ...],
    min_target_year: int | None = None,
) -> list[dict[str, Any]]:
    hset = set(horizons)
    out = [r for r in records if int(r["horizon"]) in hset]
    if min_target_year is not None:
        out = [r for r in out if int(r["target_yr"]) >= min_target_year]
    return out


def _evaluate_outbreak_slice(
    qc_le_dev: list[dict[str, Any]],
    records: list[dict[str, Any]],
    exclude_years: frozenset[int],
) -> dict[str, Any]:
    """Causal PIDSR alert/epidemic evaluation aligned on `target_period_end`."""
    per_h: dict[str, Any] = {}
    ep_recalls: list[float] = []
    ep_fa_per_yr: list[float] = []
    ep_pr_aucs: list[float] = []
    ep_leads: list[float] = []

    for h in HORIZONS_PRIMARY:
        sub = sorted(
            (r for r in records if int(r["horizon"]) == h),
            key=lambda r: str(r["target_period_end"]),
        )
        if not sub:
            continue
        obs_alert: list[bool] = []
        prob_alert: list[float] = []
        obs_epi: list[bool] = []
        prob_epi: list[float] = []

        for r in sub:
            origin = str(r["forecast_origin"])
            origin_yr = int(r["origin_yr"])
            target_wn = int(r["target_wn"])
            y_true = float(r["y"])
            history = [row for row in qc_le_dev if str(row["period_end"]) <= origin]
            ch = compute_pidsr_thresholds(
                history_rows=history,
                origin_year=origin_yr,
                block=target_wn,
                window_years=5,
                exclude_years=exclude_years,
            )
            q_pred = r["q_pred"]
            obs_alert.append(y_true >= ch.alert_threshold)
            prob_alert.append(exceedance_prob_from_quantiles(q_pred, ch.alert_threshold))
            obs_epi.append(y_true >= ch.epidemic_threshold)
            prob_epi.append(exceedance_prob_from_quantiles(q_pred, ch.epidemic_threshold))

        epi_res = evaluate_outbreak_alerts(
            observed_exceed=obs_epi,
            alert_prob=prob_epi,
            prob_threshold=0.5,
            alignment="target_period_end",
            horizon=h,
        )
        alert_res = evaluate_outbreak_alerts(
            observed_exceed=obs_alert,
            alert_prob=prob_alert,
            prob_threshold=0.5,
            alignment="target_period_end",
            horizon=h,
        )
        per_h[f"h{h}"] = {"epidemic": epi_res, "alert": alert_res}
        if epi_res["episode_recall"] is not None:
            ep_recalls.append(float(epi_res["episode_recall"]))
        ep_fa_per_yr.append(float(epi_res["false_alarms_per_year"]))
        ep_pr_aucs.append(float(epi_res["pr_auc"]))
        if epi_res["median_lead_weeks"] is not None:
            ep_leads.append(float(epi_res["median_lead_weeks"]))

    return {
        "exclude_years": sorted(exclude_years),
        "epidemic_h1_4_mean": {
            "episode_recall": (sum(ep_recalls) / len(ep_recalls)) if ep_recalls else None,
            "false_alarms_per_year": (sum(ep_fa_per_yr) / len(ep_fa_per_yr)) if ep_fa_per_yr else None,
            "pr_auc": (sum(ep_pr_aucs) / len(ep_pr_aucs)) if ep_pr_aucs else None,
            "median_lead_weeks": (sum(ep_leads) / len(ep_leads)) if ep_leads else None,
        },
        "by_horizon": per_h,
    }


def _round_metrics(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _round_metrics(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_metrics(v) for v in obj]
    return obj


def _summarize_slice(
    model_records: list[dict[str, Any]],
    naive_records: list[dict[str, Any]] | None,
    qc_le_dev: list[dict[str, Any]],
    naive_scale_mae: float,
    min_target_year: int | None,
    n_resamples: int,
) -> dict[str, Any]:
    prim = _slice_records(model_records, HORIZONS_PRIMARY, min_target_year=min_target_year)
    sec = _slice_records(model_records, HORIZONS_SECONDARY, min_target_year=min_target_year)

    prim_eval = evaluate_forecasts(
        y_true=[float(r["y"]) for r in prim],
        q_preds=[r["q_pred"] for r in prim],
        horizons=[int(r["horizon"]) for r in prim],
        naive_scale_mae=naive_scale_mae,
    )
    sec_eval = evaluate_forecasts(
        y_true=[float(r["y"]) for r in sec],
        q_preds=[r["q_pred"] for r in sec],
        horizons=[int(r["horizon"]) for r in sec],
        naive_scale_mae=naive_scale_mae,
    )

    boot_vs_naive: dict[str, Any] | None = None
    if naive_records is not None:
        naive_prim = _slice_records(naive_records, HORIZONS_PRIMARY, min_target_year=min_target_year)
        naive_map = {(str(r["forecast_origin"]), int(r["horizon"])): r for r in naive_prim}
        matched_origins: list[str] = []
        matched_m_wis: list[float] = []
        matched_n_wis: list[float] = []
        naive_eval_map = {
            (str(r["forecast_origin"]), int(r["horizon"])): w
            for r, w in zip(
                naive_prim,
                evaluate_forecasts(
                    y_true=[float(r["y"]) for r in naive_prim],
                    q_preds=[r["q_pred"] for r in naive_prim],
                )["wis_per_obs"],
                strict=True,
            )
        }
        for r, w_m in zip(prim, prim_eval["wis_per_obs"], strict=True):
            key = (str(r["forecast_origin"]), int(r["horizon"]))
            if key in naive_map:
                matched_origins.append(key[0])
                matched_m_wis.append(w_m)
                matched_n_wis.append(naive_eval_map[key])
        ord_m, agg_m = aggregate_wis_by_origin(matched_origins, matched_m_wis)
        ord_n, agg_n = aggregate_wis_by_origin(matched_origins, matched_n_wis)
        assert ord_m == ord_n
        boot_vs_naive = circular_block_bootstrap_diff(
            agg_m,
            agg_n,
            block_length=BLOCK_BOOTSTRAP_LENGTH,
            n_resamples=n_resamples,
            seed=42,
        )

    outbreak_standard = _evaluate_outbreak_slice(qc_le_dev, prim, exclude_years=frozenset())
    outbreak_covid_excl = _evaluate_outbreak_slice(qc_le_dev, prim, exclude_years=COVID_EXCLUDE_YEARS)

    # Strip per-observation WIS arrays from persisted JSON to keep artifacts compact.
    prim_compact = {k: v for k, v in prim_eval.items() if k != "wis_per_obs"}
    sec_compact = {k: v for k, v in sec_eval.items() if k != "wis_per_obs"}
    return {
        "h1_4": prim_compact,
        "h5_8": sec_compact,
        "bootstrap_vs_seasonal_naive_h1_4": boot_vs_naive,
        "outbreak_standard_5yr": outbreak_standard,
        "outbreak_covid_excl_2020_2021": outbreak_covid_excl,
    }


def run_phase1_dev_suite(
    models: list[str],
    regimes: list[str],
    output_dir: Path,
    qc_rows: list[dict[str, Any]] | None = None,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    n_bootstrap_resamples: int = BLOCK_BOOTSTRAP_RESAMPLES,
    ridge_alpha: float = 10.0,
    ridge_refit_every: int = 13,
    ets_refit_every: int = 4,
    tree_refit_every: int = 13,
    chronos_model_id: str = "amazon/chronos-2",
    chronos_device_map: str = "auto",
    verbose: bool = True,
    max_wall_minutes: float | None = None,
) -> dict[str, Any]:
    """Execute Phase 1 baseline suite strictly on train -> dev (never holdout)."""
    suite_start = time.monotonic()

    def _log_progress(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    def _check_wall_budget(stage: str) -> None:
        if max_wall_minutes is None:
            return
        elapsed_min = (time.monotonic() - suite_start) / 60.0
        if elapsed_min > max_wall_minutes:
            raise TimeoutError(
                f"Phase 1 wall-clock budget exceeded at {stage} "
                f"({elapsed_min:.2f} min > {max_wall_minutes:.2f} min)."
            )

    manifest, split_sha256 = load_split_manifest(split_manifest_path)
    dev_start = str(manifest["splits"]["dev"]["period_start"])
    dev_end = str(manifest["splits"]["dev"]["period_end"])
    train_end = str(manifest["splits"]["train"]["period_end"])

    all_qc = qc_rows if qc_rows is not None else load_qc_weekly_rows()
    qc_le_dev = sorted(
        (r for r in all_qc if str(r["period_end"]) <= dev_end),
        key=lambda r: str(r["period_end"]),
    )
    assert_no_holdout_leakage(qc_le_dev, max_allowed_date=dev_end, label="qc_le_dev")

    train_only_qc = [r for r in qc_le_dev if str(r["period_end"]) <= train_end]
    naive_scale_mae = _compute_train_naive_scale_mae(train_only_qc, season_length=52)

    chronos_wrapper: Chronos2Wrapper | None = None
    if "chronos2" in models:
        chronos_wrapper = Chronos2Wrapper(
            model_id=chronos_model_id,
            device_map=chronos_device_map,
        ).load()

    scorecard: dict[str, Any] = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_commit": _git_short_head(),
        "split_manifest_sha256": split_sha256,
        "scope": "phase1_dev_baselines_only_holdout_untouched",
        "holdout_cutoff_max_date": dev_end,
        "splits": {
            "train_end": train_end,
            "dev_start": dev_start,
            "dev_end": dev_end,
            "post_covid_dev_start": "2022-01-01",
        },
        "horizons_primary": list(HORIZONS_PRIMARY),
        "horizons_secondary": list(HORIZONS_SECONDARY),
        "quantiles": list(QUANTILES),
        "naive_scale_mae_train_only": round(naive_scale_mae, 6),
        "bootstrap": {
            "block_length": BLOCK_BOOTSTRAP_LENGTH,
            "n_resamples": n_bootstrap_resamples,
            "aggregation": "aggregate_wis_by_origin",
        },
        "models": models,
        "notes": {
            "chronos2_contamination_audit": (
                "If chronos2 is included, document pre-training corpus cutoff relative to "
                "Quezon City / OpenDengue 2021-2023 before interpreting zero-shot comparisons."
            ),
            "chronos2_frequency_note": (
                "Chronos-2 receives a regular sequential 7-day timestamp grid "
                "pd.date_range('2010-01-01', periods=len(obs_rows), freq='7D') matching the "
                "ordered upri_52block sequence (avoiding irregular 8/9-day Dec 31 boundaries "
                "that break pd.infer_freq() in chronos-forecasting>=2.0). All dev origins "
                "for each unique surveillance_delay_weeks are batched into one "
                "predict_zero_shot call with prediction_length = max_h + surv_delay."
            ),
            "ets_config": {
                "season_length": 52,
                "refit_every": ets_refit_every,
                "rolling_cache": "shared_per_unique_surv_delay_horizons_1_to_8",
                "convergence_fallback": "non_damped_then_ses_then_rw_with_finite_clip",
            },
            "ridge_config": {
                "alpha": ridge_alpha,
                "case_lags": list(DEFAULT_CASE_LAGS),
                "weather_cols": list(RIDGE_WEATHER_COLS),
                "weather_lags": list(RIDGE_WEATHER_LAGS),
                "refit_every": ridge_refit_every,
                "embargo_rule": "h - 1",
            },
            "tree_config": {
                "refit_every": tree_refit_every,
                "refit_rationale": (
                    "Quarterly strictly causal refit matching ridge_refit_every and "
                    "realistic LGU recalibration cadence (~3,840 fits vs 12,480 at default 13)."
                ),
                "batched_block_predict": True,
                "lightgbm_defaults": {
                    "n_estimators": 100,
                    "num_leaves": 15,
                    "max_depth": 4,
                    "min_child_samples": 15,
                    "n_jobs": -1,
                    "force_col_wise": True,
                },
                "xgboost_defaults": {
                    "n_estimators": 100,
                    "max_depth": 4,
                    "tree_method": "hist",
                    "n_jobs": -1,
                },
            },
        },
        "results": {},
    }

    # Precompute univariate forecasts ONCE per unique (model_name, surv_delay)
    # across all required dev origins (shared across horizons 1..8 and regimes
    # with identical surv_delay, e.g. retrospective_zero and no_weather).
    univariate_models = [m for m in models if m in ("seasonal_naive", "ets", "chronos2")]
    needs_full_table = any(m in ("lightgbm", "xgboost") for m in models)
    base_eval_by_h: dict[int, list[dict[str, Any]]] | None = None
    univariate_cache: dict[tuple[str, int], dict[str, list[list[float]]]] = {}
    if univariate_models:
        base_eval_by_h, all_dev_origins = _collect_dev_origins_by_horizon(
            qc_le_dev=qc_le_dev,
            dev_start=dev_start,
            dev_end=dev_end,
            horizons=ALL_HORIZONS,
        )
        max_h = max(ALL_HORIZONS)
        unique_surv_delays = sorted({resolve_delay_regime(regime_name=r)[0] for r in regimes})
        for surv_delay in unique_surv_delays:
            for m in univariate_models:
                t0 = time.monotonic()
                univariate_cache[(m, surv_delay)] = _build_univariate_cache_for_delay(
                    model_name=m,
                    qc_le_dev=qc_le_dev,
                    origins=all_dev_origins,
                    max_horizon=max_h,
                    surv_delay=surv_delay,
                    ets_refit_every=ets_refit_every,
                    chronos_wrapper=chronos_wrapper,
                )
                now = time.monotonic()
                _log_progress(
                    f"[phase1] cache surv_delay={surv_delay} model={m} "
                    f"done in {now - t0:.1f}s (elapsed {now - suite_start:.1f}s)"
                )
                _check_wall_budget(f"cache:surv_delay={surv_delay}:model={m}")

    for regime_name in regimes:
        _check_wall_budget(f"regime_start:{regime_name}")
        surv_delay, era5_delay, disable_wx = resolve_delay_regime(regime_name=regime_name)
        regime_records: dict[str, list[dict[str, Any]]] = {m: [] for m in models}

        full_table_by_h: dict[int, list[dict[str, Any]]] = {}
        ridge_table_by_h: dict[int, list[dict[str, Any]]] = {}
        ridge_eval_by_h: dict[int, list[dict[str, Any]]] = {}
        eval_rows_by_h: dict[int, list[dict[str, Any]]] = {}
        for h in ALL_HORIZONS:
            full_table = None
            if needs_full_table:
                full_table = build_supervised_table(
                    series_rows=qc_le_dev,
                    horizon=h,
                    case_lags=DEFAULT_CASE_LAGS,
                    weather_lags=DEFAULT_WEATHER_LAGS,
                    weather_cols=QC_PRIMARY_WEATHER_COLUMNS,
                    regime_name=regime_name,
                )
                assert_no_holdout_leakage(full_table, max_allowed_date=dev_end, label=f"{regime_name}_h{h}")
                full_table_by_h[h] = full_table

            ridge_eval_rows = None
            if "ridge" in models:
                ridge_table = build_supervised_table(
                    series_rows=qc_le_dev,
                    horizon=h,
                    case_lags=DEFAULT_CASE_LAGS,
                    weather_lags=RIDGE_WEATHER_LAGS,
                    weather_cols=RIDGE_WEATHER_COLS,
                    regime_name=regime_name,
                )
                assert_no_holdout_leakage(
                    ridge_table, max_allowed_date=dev_end, label=f"ridge_{regime_name}_h{h}"
                )
                ridge_eval_rows = [
                    r for r in ridge_table
                    if dev_start <= str(r["target_period_end"]) <= dev_end
                ]
                ridge_table_by_h[h] = ridge_table
                ridge_eval_by_h[h] = ridge_eval_rows

            if full_table is not None:
                eval_rows = [
                    r for r in full_table
                    if dev_start <= str(r["target_period_end"]) <= dev_end
                ]
            elif ridge_eval_rows is not None:
                eval_rows = ridge_eval_rows
            elif base_eval_by_h is not None:
                eval_rows = base_eval_by_h[h]
            else:
                base_table = build_supervised_table(
                    series_rows=qc_le_dev,
                    horizon=h,
                    case_lags=DEFAULT_CASE_LAGS,
                    weather_lags=(),
                    weather_cols=(),
                    regime_name=regime_name,
                )
                assert_no_holdout_leakage(base_table, max_allowed_date=dev_end, label=f"base_{regime_name}_h{h}")
                eval_rows = [
                    r for r in base_table
                    if dev_start <= str(r["target_period_end"]) <= dev_end
                ]
            assert_no_holdout_leakage(eval_rows, max_allowed_date=dev_end, label=f"eval_{regime_name}_h{h}")
            if ridge_eval_rows is not None:
                assert len(ridge_eval_rows) == len(eval_rows)
            eval_rows_by_h[h] = eval_rows

        for m in models:
            _check_wall_budget(f"regime={regime_name}:model_start={m}")
            t0 = time.monotonic()
            for h in ALL_HORIZONS:
                eval_rows = eval_rows_by_h[h]
                if m in ("seasonal_naive", "ets", "chronos2"):
                    cached_m = univariate_cache[(m, surv_delay)]
                    step_idx = h + surv_delay - 1
                    pred_map = {
                        str(ev["forecast_origin"]): cached_m[str(ev["forecast_origin"])][step_idx]
                        for ev in eval_rows
                    }
                elif m == "ridge":
                    pred_map = _predict_tabular_model(
                        model_name="ridge",
                        all_rows=ridge_table_by_h[h],
                        eval_rows=ridge_eval_by_h[h],
                        horizon=h,
                        surv_delay=surv_delay,
                        ridge_alpha=ridge_alpha,
                        ridge_refit_every=ridge_refit_every,
                    )
                else:
                    pred_map = _predict_tabular_model(
                        model_name=m,
                        all_rows=full_table_by_h[h],
                        eval_rows=eval_rows,
                        horizon=h,
                        surv_delay=surv_delay,
                        tree_refit_every=tree_refit_every,
                    )

                for ev in eval_rows:
                    origin = str(ev["forecast_origin"])
                    regime_records[m].append({
                        "forecast_origin": origin,
                        "origin_yr": int(ev["origin_yr"]),
                        "origin_wn": int(ev["origin_wn"]),
                        "target_period_end": str(ev["target_period_end"]),
                        "target_yr": int(ev["target_yr"]),
                        "target_wn": int(ev["target_wn"]),
                        "horizon": h,
                        "y": float(ev["y"]),
                        "q_pred": pred_map[origin],
                    })
            now = time.monotonic()
            _log_progress(
                f"[phase1] regime={regime_name} model={m} "
                f"done in {now - t0:.1f}s (elapsed {now - suite_start:.1f}s)"
            )
            _check_wall_budget(f"regime={regime_name}:model={m}")

        naive_recs = regime_records.get("seasonal_naive")
        regime_summary: dict[str, Any] = {
            "config": {
                "surveillance_delay_weeks": surv_delay,
                "era5_delay_weeks": era5_delay,
                "disable_weather": disable_wx,
            },
            "models": {},
        }
        for m in models:
            m_recs = regime_records[m]
            cmp_recs = naive_recs if (naive_recs is not None and m != "seasonal_naive") else None
            regime_summary["models"][m] = {
                "dev_2021_2023": _summarize_slice(
                    m_recs, cmp_recs, qc_le_dev, naive_scale_mae, None, n_bootstrap_resamples
                ),
                "dev_2022_2023_post_covid": _summarize_slice(
                    m_recs, cmp_recs, qc_le_dev, naive_scale_mae, 2022, n_bootstrap_resamples
                ),
            }
        scorecard["results"][regime_name] = _round_metrics(regime_summary)

    output_dir.mkdir(parents=True, exist_ok=True)
    scorecard_path = output_dir / "scorecard.json"
    scorecard_path.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")

    # Build schema-valid RunManifest v1.0.0 for dev_run_manifest.json
    ref_regime = "retrospective_zero" if "retrospective_zero" in regimes else regimes[0]
    ref_models = scorecard["results"][ref_regime]["models"]
    best_model = min(
        ref_models.keys(),
        key=lambda m: float(ref_models[m]["dev_2021_2023"]["h1_4"]["wis"]),
    )
    best_slice = ref_models[best_model]["dev_2021_2023"]
    base_slice = ref_models.get("seasonal_naive", ref_models[best_model])["dev_2021_2023"]

    wis_best = float(best_slice["h1_4"]["wis"])
    wis_base = float(base_slice["h1_4"]["wis"])
    boot_obj = best_slice["bootstrap_vs_seasonal_naive_h1_4"] or {
        "mean_diff": 0.0,
        "ci95_low": 0.0,
        "ci95_high": 0.0,
        "ci95_excludes_zero": False,
    }
    fa_best = float(best_slice["outbreak_standard_5yr"]["epidemic_h1_4_mean"]["false_alarms_per_year"] or 0.0)
    fa_base = float(base_slice["outbreak_standard_5yr"]["epidemic_h1_4_mean"]["false_alarms_per_year"] or 0.0)
    winner_gate = check_empirical_winner_gate(
        wis_candidate=wis_best,
        wis_best_baseline=wis_base,
        boot_result=boot_obj,
        cov80=float(best_slice["h1_4"]["cov80"]),
        cov90=float(best_slice["h1_4"]["cov90"]),
        false_alarms_candidate=fa_best,
        false_alarms_baseline=fa_base,
    )

    ref_cfg = scorecard["results"][ref_regime]["config"]
    dev_manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": f"phase1_dev_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "created_at_utc": scorecard["created_at_utc"],
        "protocol_commit": scorecard["protocol_commit"],
        "split_manifest_sha256": split_sha256,
        "scope": "phase1_dev_baselines_only_holdout_untouched",
        "reference_regime": ref_regime,
        "selected_model": best_model,
        "is_retrospective_backtest": True,
        "horizons_primary": list(HORIZONS_PRIMARY),
        "quantiles": list(QUANTILES),
        "reporting_delay_weeks": int(ref_cfg["surveillance_delay_weeks"]),
        "era5_lag_days": int(ref_cfg["era5_delay_weeks"]) * 7,
        "metrics_summary": {
            "wis_h1_4": best_slice["h1_4"]["wis"],
            "wis_h5_8": best_slice["h5_8"]["wis"],
            "cov80_h1_4": best_slice["h1_4"]["cov80"],
            "cov90_h1_4": best_slice["h1_4"]["cov90"],
            "mase_h1_4": best_slice["h1_4"]["mase"],
            "wape_h1_4": best_slice["h1_4"]["wape"],
        },
        "winner_gate": winner_gate,
    }
    manifest_path = output_dir / "dev_run_manifest.json"
    manifest_path.write_text(json.dumps(dev_manifest, indent=2) + "\n", encoding="utf-8")
    return scorecard


def _parse_list_arg(raw: str, allowed: tuple[str, ...]) -> list[str]:
    if raw.strip().lower() == "all":
        return list(allowed)
    items = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = [x for x in items if x not in allowed]
    if unknown:
        raise ValueError(f"Unknown items {unknown}; allowed={allowed}")
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Kulambo Phase 1 baseline evaluation strictly on train -> dev (2024-2025 untouched)."
    )
    parser.add_argument(
        "--models",
        default=",".join(STDLIB_MODELS),
        help="Comma-separated models or 'all'. Default: seasonal_naive,ridge",
    )
    parser.add_argument(
        "--regimes",
        default="all",
        help="Comma-separated reporting-delay regimes or 'all'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/phase1_dev"),
        help="Directory for derived aggregate JSON scorecards.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=BLOCK_BOOTSTRAP_RESAMPLES,
        help="Paired circular block bootstrap resamples (default: 10000).",
    )
    parser.add_argument("--ridge-alpha", type=float, default=10.0, help="L2 penalty for RidgeQuantile.")
    parser.add_argument(
        "--ridge-refit-every",
        type=int,
        default=13,
        help="Origins between RidgeQuantile refits (default: 13; quarterly strictly causal refit).",
    )
    parser.add_argument(
        "--ets-refit-every",
        type=int,
        default=4,
        help="Origins between ETSQuantile refits (default: 4; rolls forward between refits).",
    )
    parser.add_argument(
        "--tree-refit-every",
        type=int,
        default=13,
        help="Origins between LightGBM/XGBoost refits (default: 13; quarterly strictly causal refit).",
    )
    parser.add_argument("--chronos-model-id", default="amazon/chronos-2")
    parser.add_argument("--chronos-device-map", default="auto")
    args = parser.parse_args(argv)

    manifest, _ = load_split_manifest(SPLIT_MANIFEST_PATH)
    allowed_regimes = tuple(str(r["name"]) for r in manifest["reporting_delay_regimes"])
    models = _parse_list_arg(args.models, ALL_MODELS)
    regimes = _parse_list_arg(args.regimes, allowed_regimes)

    scorecard = run_phase1_dev_suite(
        models=models,
        regimes=regimes,
        output_dir=args.output_dir,
        split_manifest_path=SPLIT_MANIFEST_PATH,
        n_bootstrap_resamples=args.bootstrap_resamples,
        ridge_alpha=args.ridge_alpha,
        ridge_refit_every=args.ridge_refit_every,
        ets_refit_every=args.ets_refit_every,
        tree_refit_every=args.tree_refit_every,
        chronos_model_id=args.chronos_model_id,
        chronos_device_map=args.chronos_device_map,
    )
    print(f"OK: Phase 1 dev scorecard saved to {args.output_dir / 'scorecard.json'}")
    print(f"OK: RunManifest v1.0.0 saved to {args.output_dir / 'dev_run_manifest.json'}")
    for regime_name, rdata in scorecard["results"].items():
        print(f"\n=== Regime: {regime_name} ===")
        for m, mdata in rdata["models"].items():
            for sname in ("dev_2021_2023", "dev_2022_2023_post_covid"):
                s = mdata[sname]
                h14 = s["h1_4"]
                h58 = s["h5_8"]
                ob = s["outbreak_standard_5yr"]["epidemic_h1_4_mean"]
                boot = s["bootstrap_vs_seasonal_naive_h1_4"]
                btxt = (
                    f"dWIS={boot['mean_diff']:+.2f} [{boot['ci95_low']:+.2f}, {boot['ci95_high']:+.2f}]"
                    if boot is not None
                    else "ref"
                )
                print(
                    f"  {m:15s} {sname:24s} | "
                    f"WIS(1-4)={h14['wis']:7.2f} WIS(5-8)={h58['wis']:7.2f} | "
                    f"Cov80={h14['cov80']*100:5.1f}% Cov90={h14['cov90']*100:5.1f}% | "
                    f"MASE={h14['mase']:.3f} | "
                    f"PR-AUC={ob['pr_auc']:.3f} FA/yr={ob['false_alarms_per_year']:.2f} | {btxt}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
