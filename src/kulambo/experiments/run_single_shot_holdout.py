#!/usr/bin/env python3
"""Strictly locked, checkpointed Single-Shot 2024-2025 Holdout Evaluation runner.

ZERO HYPERPARAMETER TUNING: every architecture tier, context length, transfer pool,
delay regime, refit cadence, and seed list is frozen from completed Phase 2 dev
ablations (`docs/PHASE2_DEV_FINDINGS.md`, `artifacts/phase2_dev/`).

Anti-leakage guarantees:
- Multi-region Stage-1 pre-training (`ph17_plus_multisetting`, excluding
  `PH_REG_NCR` and `MS_PHILIPPINES/MS_PHL`) strictly accepts ONLY rows with
  `period_end <= "2023-12-31"` (`enforce_dev_holdout=True` + explicit row check).
- Expanding QC training/fine-tuning over holdout (`2024-01-01 .. 2025-12-31`)
  passes `enforce_dev_holdout=False` ONLY for QC rows strictly filtered by
  `target_period_end <= _effective_train_cutoff(block_cutoff, surv_delay)`.
- Fold-only median imputation (and scaling for Ridge) handles the 2025 WN 40-52
  `Pressure_ERA5-Land` / `SH_ERA5-Land` missingness gap without future leakage.
- Zero intervention or policy features enter any model or replay feature table.

Outputs (saved inside `output_dir`, default `artifacts/holdout_2024_2025/`):
- `holdout_scorecard.json`: full metrics, bootstraps, HLN DM tests, causal PIDSR
  outbreak alerts (standard 5-year and COVID-excluded), and empirical winner gates.
- `holdout_run_manifest.json`: schema-valid `RunManifest v1.0.0`.
- `feb2025_replay_trace.json`: week-by-week `2024 WN 44 .. 2025 WN 20` replay trace.
- `holdout_snapshot_2025w52.json`: versioned `2025-12-31` `h=1..8` forecast snapshot.
- `kulambo_tl_holdout_seed*.onnx` + `kulambo_tl_holdout_attr_h1.json` (when
  `kulambo_tl` is included).
- Per-model/seed atomic checkpoints under `output_dir / "checkpoints/"` with
  `--resume` enabled by default.
- Respects UPRI-NOAH ODC-ODbL v1.0 strictly: never writes raw 142-barangay yearly
  case tables into `artifacts/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kulambo.config import (
    BLOCK_BOOTSTRAP_LENGTH,
    BLOCK_BOOTSTRAP_RESAMPLES,
    HORIZONS_PRIMARY,
    HORIZONS_SECONDARY,
    MIN_USEFUL_LEAD_WEEKS,
    PIDSR_COOLDOWN_WEEKS,
    QC_PRIMARY_WEATHER_COLUMNS,
    QC_PSGC_CITY_CODE,
    QC_TIMEZONE,
    QUANTILES,
    RUN_MANIFEST_SCHEMA_VERSION,
    SPLIT_MANIFEST_PATH,
    UPRI_NOAH_XLSX,
)
from kulambo.data.calendar import upri_52block_bounds
from kulambo.data.feature_engineering import (
    assert_no_intervention_columns,
    build_causal_features_for_origin,
    build_supervised_table,
    resolve_delay_regime,
)
from kulambo.data.fetch_upri_noah import load_qc_weekly_rows
from kulambo.data.leakage_guard import FoldMedianImputer, FoldScaler
from kulambo.experiments.run_phase1_baselines import (
    ALL_HORIZONS,
    COVID_EXCLUDE_YEARS,
    DEFAULT_CASE_LAGS,
    DEFAULT_WEATHER_LAGS,
    RIDGE_WEATHER_COLS,
    RIDGE_WEATHER_LAGS,
    _build_univariate_cache_for_delay,
    _compute_train_naive_scale_mae,
    _feature_columns,
    _git_short_head,
    assert_no_holdout_leakage,
    exceedance_prob_from_quantiles,
    load_split_manifest,
)
from kulambo.experiments.run_phase2_dev import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_FT_BATCH_SIZE,
    DEFAULT_FT_EPOCHS,
    DEFAULT_PATIENCE,
    DEFAULT_PRETRAIN_EPOCHS,
    _average_seed_records,
    _build_model,
    _check_wall_budget,
    _effective_train_cutoff,
    _load_json_if_valid,
    _predict_dataset,
    _records_from_origin_preds,
    _release_memory,
    _save_json,
    _select_device,
    _split_temporal_early_stop,
    _train_model_on_dataset,
)
from kulambo.models.baselines import (
    Chronos2Wrapper,
    LightGBMQuantile,
    RidgeQuantile,
    XGBoostQuantile,
)
from kulambo.models.bilstm import count_bilstm_params_analytic
from kulambo.models.evaluation import (
    aggregate_wis_by_origin,
    check_empirical_winner_gate,
    circular_block_bootstrap_diff,
    clip_and_sort_quantiles,
    evaluate_forecasts,
    hln_modified_diebold_mariano,
)
from kulambo.models.explainability import ATTRIBUTION_DISCLAIMER, compute_input_x_gradient
from kulambo.models.kulambo_tl import (
    count_kulambo_tl_params_analytic,
    export_to_onnx_and_verify,
    require_torch,
)
from kulambo.models.thresholds import compute_pidsr_thresholds, evaluate_outbreak_alerts
from kulambo.models.transfer_data import (
    DEV_MAX_DATE,
    EXCLUDED_NCR_IDS,
    EXCLUDED_PHL_MULTI_IDS,
    TransferWindowDataset,
    build_transfer_windows,
    filter_rows_strictly_causal,
    load_all_upri_noah_sheets,
)

# Locked model groups and frozen Phase 2 configuration (zero holdout tuning).
ALL_HOLDOUT_MODELS: tuple[str, ...] = (
    "seasonal_naive",
    "ets",
    "ridge",
    "lightgbm",
    "xgboost",
    "chronos2",
    "bilstm",
    "kulambo_tl",
)
DEPLOYABLE_LOCAL_MODELS: tuple[str, ...] = (
    "seasonal_naive",
    "ets",
    "ridge",
    "lightgbm",
    "xgboost",
)
UNIVARIATE_MODELS: tuple[str, ...] = ("seasonal_naive", "ets", "chronos2")
TABULAR_MODELS: tuple[str, ...] = ("ridge", "lightgbm", "xgboost")
NEURAL_MODELS: tuple[str, ...] = ("bilstm", "kulambo_tl")

TABULAR_REGIMES: tuple[str, ...] = (
    "no_weather",
    "retrospective_zero",
    "min_realistic",
    "conservative_lgu",
)
NEURAL_DELAY_REGIMES: dict[str, dict[str, int | bool]] = {
    "holdout_delay_0": {"surveillance_delay_weeks": 0, "era5_delay_weeks": 0, "disable_weather": True},
    "holdout_delay_1": {"surveillance_delay_weeks": 1, "era5_delay_weeks": 0, "disable_weather": True},
    "holdout_delay_2": {"surveillance_delay_weeks": 2, "era5_delay_weeks": 0, "disable_weather": True},
}
UNIVARIATE_DELAY_REGIMES: dict[str, int] = {
    "holdout_delay_0": 0,
    "holdout_delay_1": 1,
    "holdout_delay_2": 2,
}

LOCKED_TIER: str = "small"
LOCKED_CONTEXT_LENGTH: int = 26
LOCKED_TRANSFER_MODE: str = "ph17_ms_to_qc"
LOCKED_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
LOCKED_REFIT_EVERY: int = 13
LOCKED_ETS_REFIT_EVERY: int = 13
LOCKED_RIDGE_ALPHA: float = 10.0
LOCKED_TREE_N_JOBS: int = 1
LOCKED_PRETRAIN_MAX_DATE: str = DEV_MAX_DATE
LOCKED_PRETRAIN_EPOCHS: int = DEFAULT_PRETRAIN_EPOCHS
LOCKED_FT_EPOCHS: int = DEFAULT_FT_EPOCHS
LOCKED_BATCH_SIZE: int = DEFAULT_BATCH_SIZE
LOCKED_FT_BATCH_SIZE: int = DEFAULT_FT_BATCH_SIZE
LOCKED_PATIENCE: int = DEFAULT_PATIENCE
LOCKED_LR_PRETRAIN: float = 1e-3
LOCKED_LR_FT: float = 3e-4

FEB2025_REPLAY_START: tuple[int, int] = (2024, 44)
FEB2025_REPLAY_END: tuple[int, int] = (2025, 20)
FEB2025_REPLAY_MODELS: tuple[str, ...] = ("kulambo_tl", "lightgbm", "chronos2", "seasonal_naive")

CHRONOS2_HOLDOUT_AUDIT_NOTE: str = (
    "amazon/chronos-2 (~120M params, arXiv:2510.15821, Apache-2.0) is a server-side "
    "foundation model evaluated zero-shot on a regular sequential 7D timestamp grid "
    "matching the upri_52block order. Its pre-training corpus cutoff relative to "
    "2024-2025 Quezon City / OpenDengue surveillance series cannot be verified as "
    "strictly zero-exposure and must be disclosed alongside every holdout comparison; "
    "its weight footprint also excludes it from browser-only WASM/WebGPU deployment."
)


def _locked_config_dict(
    *,
    seeds: tuple[int, ...],
    pretrain_epochs: int,
    ft_epochs: int,
    patience: int,
    tree_n_jobs: int,
) -> dict[str, Any]:
    return {
        "tier": LOCKED_TIER,
        "context_length": LOCKED_CONTEXT_LENGTH,
        "transfer_mode": LOCKED_TRANSFER_MODE,
        "neural_disable_weather": True,
        "neural_in_channels": 4,
        "seeds": list(seeds),
        "refit_every": LOCKED_REFIT_EVERY,
        "ets_refit_every": LOCKED_ETS_REFIT_EVERY,
        "ridge_alpha": LOCKED_RIDGE_ALPHA,
        "ridge_embargo": "h - 1",
        "tree_refit_every": LOCKED_REFIT_EVERY,
        "tree_n_jobs": int(tree_n_jobs),
        "pretrain_max_date": LOCKED_PRETRAIN_MAX_DATE,
        "pretrain_epochs": int(pretrain_epochs),
        "ft_epochs": int(ft_epochs),
        "batch_size": LOCKED_BATCH_SIZE,
        "ft_batch_size": LOCKED_FT_BATCH_SIZE,
        "patience": int(patience),
        "lr_pretrain": LOCKED_LR_PRETRAIN,
        "lr_ft": LOCKED_LR_FT,
        "bootstrap_block_length": BLOCK_BOOTSTRAP_LENGTH,
        "pidsr_cooldown_weeks": PIDSR_COOLDOWN_WEEKS,
        "min_useful_lead_weeks": MIN_USEFUL_LEAD_WEEKS,
    }


def _config_hash(cfg: dict[str, Any]) -> str:
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _make_holdout_logger(start_time: float, verbose: bool) -> Any:
    def _log(msg: str) -> None:
        if verbose:
            elapsed = (time.time() - start_time) / 60.0
            print(f"[holdout {elapsed:5.2f}m] {msg}", flush=True)

    return _log


def _holdout_ckpt_path(output_dir: Path, key: str) -> Path:
    safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
    return output_dir / "checkpoints" / f"holdout_{safe_key}.json"


def _save_checkpoint_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist checkpoint JSON at full float precision for bit-identical resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _load_holdout_checkpoint(
    path: Path,
    expected_meta: dict[str, Any],
) -> dict[str, Any] | None:
    data = _load_json_if_valid(path)
    if data is None or "records" not in data:
        return None
    meta = data.get("meta")
    if not isinstance(meta, dict):
        return None
    for k, v in expected_meta.items():
        if meta.get(k) != v:
            return None
    return data


def build_holdout_pretrain_dataset(
    *,
    regional_rows: list[dict[str, Any]],
    multi_setting_rows: list[dict[str, Any]],
    context_length: int = LOCKED_CONTEXT_LENGTH,
    surv_delay: int = 0,
    pretrain_max_date: str = LOCKED_PRETRAIN_MAX_DATE,
) -> TransferWindowDataset:
    """Build Stage-1 `ph17_plus_multisetting` pre-training windows strictly <= 2023-12-31.

    Strictly rejects (raises RuntimeError) if `pretrain_max_date > "2023-12-31"` or if
    ANY supplied regional or multi-setting row has `period_end > "2023-12-31"`.
    Always sets `disable_weather=True`, `include_ncr=False`, `enforce_dev_holdout=True`.
    """
    if pretrain_max_date > DEV_MAX_DATE:
        raise RuntimeError(
            f"HOLDOUT ISOLATION VIOLATION in Stage-1 pre-training: "
            f"pretrain_max_date={pretrain_max_date!r} > {DEV_MAX_DATE!r}."
        )
    assert_no_holdout_leakage(
        regional_rows,
        max_allowed_date=pretrain_max_date,
        label="holdout_stage1_pretrain_regional",
    )
    assert_no_holdout_leakage(
        multi_setting_rows,
        max_allowed_date=pretrain_max_date,
        label="holdout_stage1_pretrain_multi_setting",
    )

    ds = build_transfer_windows(
        pool_mode="ph17_plus_multisetting",
        context_length=context_length,
        horizon=len(ALL_HORIZONS),
        cutoff_date=pretrain_max_date,
        qc_rows=[],
        regional_rows=regional_rows,
        multi_setting_rows=multi_setting_rows,
        regime_name=None,
        surveillance_delay_weeks=surv_delay,
        era5_delay_weeks=0,
        disable_weather=True,
        include_ncr=False,
        enforce_dev_holdout=True,
    )

    # Post-build invariant verification: zero 2024+ dates and zero excluded overlap IDs.
    excluded = EXCLUDED_NCR_IDS | EXCLUDED_PHL_MULTI_IDS | {"PH_QC"}
    for m in ds.meta:
        eid = str(m.get("entity_id") or "").upper()
        if eid in excluded:
            raise RuntimeError(f"HOLDOUT OVERLAP VIOLATION: excluded entity {eid!r} in Stage-1 pre-training.")
        if str(m["forecast_origin"]) > pretrain_max_date:
            raise RuntimeError(
                f"HOLDOUT ISOLATION VIOLATION: Stage-1 window origin {m['forecast_origin']!r} > {pretrain_max_date!r}."
            )
        max_tgt = max(str(d) for d in m["target_period_ends"] if d)
        if max_tgt > pretrain_max_date:
            raise RuntimeError(
                f"HOLDOUT ISOLATION VIOLATION: Stage-1 window target {max_tgt!r} > {pretrain_max_date!r}."
            )
    return ds


def filter_holdout_qc_train_rows(
    qc_rows: list[dict[str, Any]],
    *,
    block_cutoff: str,
    surv_delay: int,
) -> tuple[list[dict[str, Any]], str]:
    """Strictly filter QC rows to `period_end <= _effective_train_cutoff(block_cutoff, surv_delay)`."""
    train_cutoff = _effective_train_cutoff(block_cutoff, surv_delay)
    kept, _ = filter_rows_strictly_causal(
        qc_rows,
        cutoff_date=train_cutoff,
        label=f"holdout_qc_train_{train_cutoff}",
        enforce_dev_holdout=False,
    )
    for row in kept:
        pe = str(row["period_end"])[:10]
        if pe > train_cutoff or pe > block_cutoff:
            raise RuntimeError(
                f"HOLDOUT CAUSAL VIOLATION: row period_end={pe!r} > train_cutoff={train_cutoff!r}."
            )
    return kept, train_cutoff


def build_holdout_qc_train_windows(
    qc_rows: list[dict[str, Any]],
    *,
    block_cutoff: str,
    surv_delay: int,
    context_length: int = LOCKED_CONTEXT_LENGTH,
    entity_vocab: dict[str, int] | None = None,
) -> tuple[TransferWindowDataset, str]:
    """Build strictly causal 4-channel QC fine-tuning windows for a holdout block."""
    qc_train_rows, train_cutoff = filter_holdout_qc_train_rows(
        qc_rows,
        block_cutoff=block_cutoff,
        surv_delay=surv_delay,
    )
    ds = build_transfer_windows(
        pool_mode="qc_only",
        context_length=context_length,
        horizon=len(ALL_HORIZONS),
        cutoff_date=train_cutoff,
        max_target_date=train_cutoff,
        qc_rows=qc_train_rows,
        regime_name=None,
        surveillance_delay_weeks=surv_delay,
        era5_delay_weeks=0,
        disable_weather=True,
        enforce_dev_holdout=False,
        entity_vocab=entity_vocab,
        scaler=None,
        scaler_cutoff_date=train_cutoff,
    )
    for m in ds.meta:
        max_tgt = max(str(d) for d in m["target_period_ends"] if d)
        if max_tgt > train_cutoff or str(m["forecast_origin"]) > train_cutoff:
            raise RuntimeError(
                f"HOLDOUT CAUSAL VIOLATION: training window target {max_tgt!r} > train_cutoff={train_cutoff!r}."
            )
    return ds, train_cutoff


def filter_tabular_train_rows(
    all_rows: list[dict[str, Any]],
    *,
    block_cutoff: str,
    surv_delay: int,
) -> tuple[list[dict[str, Any]], str]:
    """Filter tabular supervised rows strictly to `target_period_end <= _effective_train_cutoff`."""
    train_cutoff = _effective_train_cutoff(block_cutoff, surv_delay)
    train_rows = [
        r
        for r in all_rows
        if str(r["target_period_end"])[:10] <= train_cutoff
        and str(r["target_period_end"])[:10] <= block_cutoff
    ]
    for r in train_rows:
        tpe = str(r["target_period_end"])[:10]
        if tpe > train_cutoff or tpe > block_cutoff:
            raise RuntimeError(
                f"HOLDOUT CAUSAL VIOLATION: tabular train target {tpe!r} > train_cutoff={train_cutoff!r}."
            )
    return train_rows, train_cutoff


def _collect_holdout_origins_by_horizon(
    qc_le_holdout: list[dict[str, Any]],
    holdout_start: str,
    holdout_end: str,
    horizons: tuple[int, ...] = ALL_HORIZONS,
) -> tuple[dict[int, list[dict[str, Any]]], list[str]]:
    """Collect exact matched `(forecast_origin, horizon)` rows over holdout."""
    base_eval_by_h: dict[int, list[dict[str, Any]]] = {}
    origin_set: set[str] = set()
    for h in horizons:
        base_table = build_supervised_table(
            series_rows=qc_le_holdout,
            horizon=h,
            case_lags=(),
            weather_lags=(),
            weather_cols=(),
            regime_name="no_weather",
        )
        ev_rows = [
            r
            for r in base_table
            if holdout_start <= str(r["target_period_end"]) <= holdout_end
        ]
        base_eval_by_h[h] = ev_rows
        for r in ev_rows:
            origin_set.add(str(r["forecast_origin"]))
    return base_eval_by_h, sorted(origin_set)


def _extract_finite_matrix(rows: list[dict[str, Any]], feat_cols: list[str]) -> list[list[float]]:
    mat: list[list[float]] = []
    for r in rows:
        vec: list[float] = []
        for c in feat_cols:
            val = float(r[c])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite feature value after fold-only imputation for column {c!r}: {val}")
            vec.append(val)
        mat.append(vec)
    return mat


def _predict_holdout_tabular_model(
    *,
    model_name: str,
    all_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    horizon: int,
    surv_delay: int,
    ridge_alpha: float = LOCKED_RIDGE_ALPHA,
    refit_every: int = LOCKED_REFIT_EVERY,
    tree_n_jobs: int = LOCKED_TREE_N_JOBS,
    snapshot_feature_row: dict[str, Any] | None = None,
    snapshot_cutoff: str | None = None,
) -> tuple[dict[str, list[float]], list[float] | None]:
    """Generate strictly causal holdout tabular predictions (NaN-safe fold median imputation)."""
    feat_cols = _feature_columns(all_rows)
    preds: dict[str, list[float]] = {}
    step_every = max(1, int(refit_every))

    def _fit_and_predict_block(
        tr_rows: list[dict[str, Any]],
        pred_rows: list[dict[str, Any]],
    ) -> list[list[float]]:
        imp = FoldMedianImputer().fit(tr_rows, feat_cols)
        tr_imp = imp.transform(tr_rows, feat_cols)
        ev_imp = imp.transform(pred_rows, feat_cols)
        if model_name == "ridge":
            sc = FoldScaler().fit(tr_imp, feat_cols)
            x_tr = _extract_finite_matrix(sc.transform(tr_imp, feat_cols), feat_cols)
            x_ev = _extract_finite_matrix(sc.transform(ev_imp, feat_cols), feat_cols)
            y_tr = [float(r["y"]) for r in tr_rows]
            mdl = RidgeQuantile(alpha=ridge_alpha).fit(x_tr, y_tr, embargo=horizon - 1)
            return [clip_and_sort_quantiles(q) for q in mdl.predict_quantiles(x_ev)]

        x_tr = _extract_finite_matrix(tr_imp, feat_cols)
        x_ev = _extract_finite_matrix(ev_imp, feat_cols)
        y_tr = [float(r["y"]) for r in tr_rows]
        if model_name == "lightgbm":
            mdl_t: LightGBMQuantile | XGBoostQuantile = LightGBMQuantile(
                params={"n_jobs": int(tree_n_jobs)}
            ).fit(x_tr, y_tr)
        elif model_name == "xgboost":
            mdl_t = XGBoostQuantile(params={"n_jobs": int(tree_n_jobs)}).fit(x_tr, y_tr)
        else:
            raise ValueError(f"Unknown tabular model: {model_name!r}")
        return [clip_and_sort_quantiles(q) for q in mdl_t.predict_quantiles(x_ev)]

    for block_start in range(0, len(eval_rows), step_every):
        block = eval_rows[block_start : block_start + step_every]
        block_cutoff = str(block[0]["forecast_origin"])
        train_rows, _ = filter_tabular_train_rows(
            all_rows,
            block_cutoff=block_cutoff,
            surv_delay=surv_delay,
        )
        q_block = _fit_and_predict_block(train_rows, block)
        for ev, q_row in zip(block, q_block, strict=True):
            preds[str(ev["forecast_origin"])] = q_row

    snap_q: list[float] | None = None
    if snapshot_feature_row is not None and snapshot_cutoff is not None:
        snap_train_rows, _ = filter_tabular_train_rows(
            all_rows,
            block_cutoff=snapshot_cutoff,
            surv_delay=surv_delay,
        )
        if snap_train_rows:
            snap_q = _fit_and_predict_block(snap_train_rows, [snapshot_feature_row])[0]

    return preds, snap_q


def _evaluate_holdout_outbreak_slice(
    qc_le_holdout: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    exclude_years: frozenset[int],
    surv_delay: int = 0,
) -> dict[str, Any]:
    """Causal PIDSR Alert/Epidemic outbreak evaluation aligned on `target_period_end`."""
    per_h: dict[str, Any] = {}
    epi_recalls: list[float] = []
    epi_useful_recalls: list[float] = []
    epi_fa_per_yr: list[float] = []
    epi_pr_aucs: list[float] = []
    epi_leads: list[float] = []

    alert_recalls: list[float] = []
    alert_useful_recalls: list[float] = []
    alert_fa_per_yr: list[float] = []
    alert_pr_aucs: list[float] = []
    alert_leads: list[float] = []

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
            eff_cutoff = _effective_train_cutoff(origin, surv_delay)
            history = [row for row in qc_le_holdout if str(row["period_end"]) <= eff_cutoff]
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
            cooldown_weeks=PIDSR_COOLDOWN_WEEKS,
            min_useful_lead_weeks=MIN_USEFUL_LEAD_WEEKS,
            alignment="target_period_end",
            horizon=h,
        )
        alert_res = evaluate_outbreak_alerts(
            observed_exceed=obs_alert,
            alert_prob=prob_alert,
            prob_threshold=0.5,
            cooldown_weeks=PIDSR_COOLDOWN_WEEKS,
            min_useful_lead_weeks=MIN_USEFUL_LEAD_WEEKS,
            alignment="target_period_end",
            horizon=h,
        )
        per_h[f"h{h}"] = {"epidemic": epi_res, "alert": alert_res}

        if epi_res["episode_recall"] is not None:
            epi_recalls.append(float(epi_res["episode_recall"]))
        if epi_res["useful_lead_recall_ge_min"] is not None:
            epi_useful_recalls.append(float(epi_res["useful_lead_recall_ge_min"]))
        epi_fa_per_yr.append(float(epi_res["false_alarms_per_year"]))
        epi_pr_aucs.append(float(epi_res["pr_auc"]))
        if epi_res["median_lead_weeks"] is not None:
            epi_leads.append(float(epi_res["median_lead_weeks"]))

        if alert_res["episode_recall"] is not None:
            alert_recalls.append(float(alert_res["episode_recall"]))
        if alert_res["useful_lead_recall_ge_min"] is not None:
            alert_useful_recalls.append(float(alert_res["useful_lead_recall_ge_min"]))
        alert_fa_per_yr.append(float(alert_res["false_alarms_per_year"]))
        alert_pr_aucs.append(float(alert_res["pr_auc"]))
        if alert_res["median_lead_weeks"] is not None:
            alert_leads.append(float(alert_res["median_lead_weeks"]))

    def _mean_or_none(vals: list[float]) -> float | None:
        return (sum(vals) / len(vals)) if vals else None

    return {
        "exclude_years": sorted(exclude_years),
        "epidemic_h1_4_mean": {
            "episode_recall": _mean_or_none(epi_recalls),
            "useful_lead_recall_ge_min": _mean_or_none(epi_useful_recalls),
            "false_alarms_per_year": _mean_or_none(epi_fa_per_yr),
            "pr_auc": _mean_or_none(epi_pr_aucs),
            "median_lead_weeks": _mean_or_none(epi_leads),
        },
        "alert_h1_4_mean": {
            "episode_recall": _mean_or_none(alert_recalls),
            "useful_lead_recall_ge_min": _mean_or_none(alert_useful_recalls),
            "false_alarms_per_year": _mean_or_none(alert_fa_per_yr),
            "pr_auc": _mean_or_none(alert_pr_aucs),
            "median_lead_weeks": _mean_or_none(alert_leads),
        },
        "by_horizon": per_h,
    }


def _evaluate_holdout_records(
    records: list[dict[str, Any]],
    *,
    qc_le_holdout: list[dict[str, Any]],
    naive_scale_mae: float,
    surv_delay: int = 0,
) -> dict[str, Any]:
    prim = [r for r in records if int(r["horizon"]) in HORIZONS_PRIMARY]
    sec = [r for r in records if int(r["horizon"]) in HORIZONS_SECONDARY]
    prim_ev = evaluate_forecasts(
        y_true=[float(r["y"]) for r in prim],
        q_preds=[r["q_pred"] for r in prim],
        horizons=[int(r["horizon"]) for r in prim],
        naive_scale_mae=naive_scale_mae,
    )
    sec_ev = evaluate_forecasts(
        y_true=[float(r["y"]) for r in sec],
        q_preds=[r["q_pred"] for r in sec],
        horizons=[int(r["horizon"]) for r in sec],
        naive_scale_mae=naive_scale_mae,
    )
    outbreak_std = _evaluate_holdout_outbreak_slice(
        qc_le_holdout, prim, exclude_years=frozenset(), surv_delay=surv_delay
    )
    outbreak_covid = _evaluate_holdout_outbreak_slice(
        qc_le_holdout, prim, exclude_years=COVID_EXCLUDE_YEARS, surv_delay=surv_delay
    )
    return {
        "h1_4": {k: v for k, v in prim_ev.items() if k != "wis_per_obs"},
        "h5_8": {k: v for k, v in sec_ev.items() if k != "wis_per_obs"},
        "outbreak_standard_5yr": outbreak_std,
        "outbreak_covid_excl_2020_2021": outbreak_covid,
    }


def _paired_bootstrap_and_hln_dm(
    cand_records: list[dict[str, Any]],
    comp_records: list[dict[str, Any]],
    *,
    n_resamples: int = BLOCK_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Paired circular block bootstrap (L_boot=8) + HLN Modified DM on h=1..4."""
    hset = set(HORIZONS_PRIMARY)
    c_prim = [r for r in cand_records if int(r["horizon"]) in hset]
    b_prim = [r for r in comp_records if int(r["horizon"]) in hset]

    c_wis = evaluate_forecasts([float(r["y"]) for r in c_prim], [r["q_pred"] for r in c_prim])["wis_per_obs"]
    b_wis = evaluate_forecasts([float(r["y"]) for r in b_prim], [r["q_pred"] for r in b_prim])["wis_per_obs"]

    b_map = {
        (str(r["forecast_origin"]), int(r["horizon"])): (r, w)
        for r, w in zip(b_prim, b_wis, strict=True)
    }

    origins: list[str] = []
    m_scores: list[float] = []
    b_scores: list[float] = []
    per_h_pairs: dict[int, list[tuple[str, float, float]]] = {h: [] for h in HORIZONS_PRIMARY}
    origin_sq_m: dict[str, list[float]] = {}
    origin_sq_b: dict[str, list[float]] = {}

    for r, w_m in zip(c_prim, c_wis, strict=True):
        origin = str(r["forecast_origin"])
        h = int(r["horizon"])
        key = (origin, h)
        if key not in b_map:
            continue
        r_b, w_b = b_map[key]
        origins.append(origin)
        m_scores.append(w_m)
        b_scores.append(w_b)

        y_val = float(r["y"])
        err_m = y_val - float(r["q_pred"][2])  # q50 median error
        err_b = y_val - float(r_b["q_pred"][2])
        per_h_pairs[h].append((origin, err_m, err_b))
        origin_sq_m.setdefault(origin, []).append(err_m * err_m)
        origin_sq_b.setdefault(origin, []).append(err_b * err_b)

    ord_m, agg_m = aggregate_wis_by_origin(origins, m_scores)
    ord_b, agg_b = aggregate_wis_by_origin(origins, b_scores)
    if ord_m != ord_b:
        raise RuntimeError("Origin alignment mismatch between candidate and comparator.")

    boot = circular_block_bootstrap_diff(
        agg_m,
        agg_b,
        block_length=BLOCK_BOOTSTRAP_LENGTH,
        n_resamples=n_resamples,
        seed=42,
    )

    dm_by_h: dict[str, Any] = {}
    for h in HORIZONS_PRIMARY:
        triples = sorted(per_h_pairs[h], key=lambda t: t[0])
        if len(triples) >= 5:
            dm_by_h[f"h{h}"] = hln_modified_diebold_mariano(
                [t[1] for t in triples],
                [t[2] for t in triples],
                horizon=h,
            )
        else:
            dm_by_h[f"h{h}"] = {"skipped": True, "reason": "fewer_than_5_matched_obs"}

    ordered_origins = sorted(origin_sq_m.keys())
    if len(ordered_origins) >= 5:
        # Passing sqrt(mean_h e^2) yields exact mean_h(e_m^2) - mean_h(e_b^2) inside HLN DM.
        rms_m = [math.sqrt(sum(origin_sq_m[o]) / len(origin_sq_m[o])) for o in ordered_origins]
        rms_b = [math.sqrt(sum(origin_sq_b[o]) / len(origin_sq_b[o])) for o in ordered_origins]
        dm_agg = hln_modified_diebold_mariano(rms_m, rms_b, horizon=max(HORIZONS_PRIMARY))
    else:
        dm_agg = {"skipped": True, "reason": "fewer_than_5_matched_origins"}

    return {
        "n_matched_pairs": len(origins),
        "n_matched_origins": len(ord_m),
        "circular_block_bootstrap_h1_4": boot,
        "hln_modified_dm_h1_4": {
            "h1_4_origin_mse": dm_agg,
            "by_horizon": dm_by_h,
        },
    }


def _extract_fa_per_year(eval_summary: dict[str, Any], key: str = "outbreak_standard_5yr") -> float:
    fa = eval_summary.get(key, {}).get("epidemic_h1_4_mean", {}).get("false_alarms_per_year")
    return 0.0 if fa is None else float(fa)


def build_winner_selection_summary(
    *,
    delay0_entries: dict[str, dict[str, Any]],
    pairwise_vs_kulambo_tl: dict[str, dict[str, Any]],
    candidate_key: str = "kulambo_tl@holdout_delay_0",
) -> dict[str, Any]:
    """Apply pre-registered Empirical Winner Selection Gate honestly (EVALUATION_PROTOCOL.md).

    Evaluates `kulambo_tl` against:
    1. `best_deployable_local_baseline` (lowest holdout h=1..4 WIS among browser-deployable
       local baselines: seasonal_naive, ets, ridge, lightgbm, xgboost), AND
    2. `best_overall_baseline` (lowest holdout h=1..4 WIS among ALL non-candidate baselines,
       including 120M server-side chronos2 and bilstm).
    """
    if not delay0_entries:
        raise ValueError("delay0_entries must be non-empty.")

    def _entry_info(entry_key: str) -> dict[str, Any]:
        e = delay0_entries[entry_key]
        h14 = e["metrics"]["h1_4"]
        return {
            "entry_key": entry_key,
            "model": e["model"],
            "regime": e["regime"],
            "is_browser_deployable": bool(e["is_browser_deployable"]),
            "wis_h1_4": float(h14["wis"]),
            "cov80_h1_4": float(h14["cov80"]),
            "cov90_h1_4": float(h14["cov90"]),
            "false_alarms_per_year_std": _extract_fa_per_year(e["metrics"], "outbreak_standard_5yr"),
            "false_alarms_per_year_covid_excl": _extract_fa_per_year(
                e["metrics"], "outbreak_covid_excl_2020_2021"
            ),
        }

    all_sorted = sorted(delay0_entries.keys(), key=lambda k: delay0_entries[k]["metrics"]["h1_4"]["wis"])
    best_overall_model = _entry_info(all_sorted[0])

    local_keys = [k for k in delay0_entries if delay0_entries[k]["model"] in DEPLOYABLE_LOCAL_MODELS]
    best_local_key = (
        min(local_keys, key=lambda k: delay0_entries[k]["metrics"]["h1_4"]["wis"]) if local_keys else None
    )

    non_cand_keys = [k for k in delay0_entries if k != candidate_key]
    best_overall_base_key = (
        min(non_cand_keys, key=lambda k: delay0_entries[k]["metrics"]["h1_4"]["wis"]) if non_cand_keys else None
    )

    if candidate_key not in delay0_entries:
        # Subset mini-run (e.g. seasonal_naive, ridge without kulambo_tl): select best local model.
        chosen_key = best_local_key if best_local_key is not None else all_sorted[0]
        chosen = _entry_info(chosen_key)
        comp_candidates = [k for k in all_sorted if k != chosen_key]
        comp_key = comp_candidates[0] if comp_candidates else chosen_key
        comp = _entry_info(comp_key)
        dummy_boot = {
            "mean_diff": chosen["wis_h1_4"] - comp["wis_h1_4"],
            "ci95_excludes_zero": False,
        }
        gate = check_empirical_winner_gate(
            wis_candidate=chosen["wis_h1_4"],
            wis_best_baseline=comp["wis_h1_4"],
            boot_result=dummy_boot,
            cov80=chosen["cov80_h1_4"],
            cov90=chosen["cov90_h1_4"],
            false_alarms_candidate=chosen["false_alarms_per_year_std"],
            false_alarms_baseline=comp["false_alarms_per_year_std"],
        )
        return {
            "candidate_present": False,
            "best_deployable_local_baseline": chosen,
            "gate_vs_best_deployable_local": gate,
            "best_overall_baseline": comp,
            "gate_vs_best_overall": gate,
            "deployment_winner": {
                "entry_key": chosen["entry_key"],
                "model": chosen["model"],
                "regime": chosen["regime"],
                "selected_by_protocol": "subset_run_lowest_wis_deployable_local",
                "rationale": (
                    "kulambo_tl was not included in this subset invocation; selected the lowest-WIS "
                    f"deployable local baseline ({chosen['model']}@{chosen['regime']})."
                ),
            },
            "best_overall_model": best_overall_model,
        }

    cand = _entry_info(candidate_key)

    def _gate_against(comp_key: str) -> tuple[dict[str, Any], dict[str, Any]]:
        comp = _entry_info(comp_key)
        pair = pairwise_vs_kulambo_tl[comp_key]
        boot = pair["circular_block_bootstrap_h1_4"]
        gate_std = check_empirical_winner_gate(
            wis_candidate=cand["wis_h1_4"],
            wis_best_baseline=comp["wis_h1_4"],
            boot_result=boot,
            cov80=cand["cov80_h1_4"],
            cov90=cand["cov90_h1_4"],
            false_alarms_candidate=cand["false_alarms_per_year_std"],
            false_alarms_baseline=comp["false_alarms_per_year_std"],
        )
        gate_covid = check_empirical_winner_gate(
            wis_candidate=cand["wis_h1_4"],
            wis_best_baseline=comp["wis_h1_4"],
            boot_result=boot,
            cov80=cand["cov80_h1_4"],
            cov90=cand["cov90_h1_4"],
            false_alarms_candidate=cand["false_alarms_per_year_covid_excl"],
            false_alarms_baseline=comp["false_alarms_per_year_covid_excl"],
        )
        return gate_std, gate_covid

    if best_local_key is not None:
        local_info = _entry_info(best_local_key)
        gate_local_std, gate_local_covid = _gate_against(best_local_key)
    else:
        local_info = None
        gate_local_std, gate_local_covid = None, None

    if best_overall_base_key is not None:
        overall_base_info = _entry_info(best_overall_base_key)
        if overall_base_info["model"] == "chronos2":
            overall_base_info["audit_note"] = CHRONOS2_HOLDOUT_AUDIT_NOTE
        gate_overall_std, gate_overall_covid = _gate_against(best_overall_base_key)
    else:
        overall_base_info = None
        gate_overall_std, gate_overall_covid = None, None

    # Binding Empirical Winner Selection Rule (docs/EVALUATION_PROTOCOL.md Section 4).
    if local_info is not None and gate_local_std is not None and gate_local_std["passed"]:
        deployment_winner = {
            "entry_key": cand["entry_key"],
            "model": cand["model"],
            "regime": cand["regime"],
            "selected_by_protocol": "kulambo_tl_passed_empirical_winner_gate",
            "rationale": (
                f"kulambo_tl passed all three pre-registered criteria against the best deployable "
                f"local baseline ({local_info['model']}@{local_info['regime']}): "
                f"WIS reduction {gate_local_std['wis_reduction_pct']:.2f}% (>= 5.0%, 95% CI < 0), "
                f"Cov80={cand['cov80_h1_4']*100:.1f}% / Cov90={cand['cov90_h1_4']*100:.1f}% within +-6pp, "
                f"and epidemic false alarms/yr {cand['false_alarms_per_year_std']:.3f} <= "
                f"{local_info['false_alarms_per_year_std']:.3f}."
            ),
        }
    elif local_info is not None and gate_local_std is not None:
        failed_reasons: list[str] = []
        if gate_local_std["wis_reduction_pct"] < 5.0:
            failed_reasons.append(f"wis_reduction_pct={gate_local_std['wis_reduction_pct']:.2f}% < 5.0%")
        if not gate_local_std["ci95_excludes_zero"]:
            failed_reasons.append("95%_bootstrap_ci_includes_zero_or_positive")
        if not gate_local_std["cov80_within_6pp"]:
            failed_reasons.append(f"cov80={cand['cov80_h1_4']*100:.1f}%_outside_74_86pct")
        if not gate_local_std["cov90_within_6pp"]:
            failed_reasons.append(f"cov90={cand['cov90_h1_4']*100:.1f}%_outside_84_96pct")
        if not gate_local_std["false_alarms_not_worse"]:
            failed_reasons.append(
                f"epi_fa_yr={cand['false_alarms_per_year_std']:.3f}_gt_{local_info['false_alarms_per_year_std']:.3f}"
            )
        deployment_winner = {
            "entry_key": local_info["entry_key"],
            "model": local_info["model"],
            "regime": local_info["regime"],
            "selected_by_protocol": "empirical_local_baseline_selected_after_gate_fail",
            "failed_kulambo_tl_criteria": failed_reasons,
            "rationale": (
                f"Binding protocol rule applied: kulambo_tl failed gate criterion(s) "
                f"({', '.join(failed_reasons)}) against best deployable local baseline "
                f"{local_info['model']}@{local_info['regime']}; deploying {local_info['model']}@{local_info['regime']}."
            ),
        }
    else:
        deployment_winner = {
            "entry_key": cand["entry_key"],
            "model": cand["model"],
            "regime": cand["regime"],
            "selected_by_protocol": "only_kulambo_tl_evaluated",
            "rationale": "Only kulambo_tl was evaluated in this run.",
        }

    return {
        "candidate_present": True,
        "candidate": cand,
        "best_deployable_local_baseline": local_info,
        "gate_vs_best_deployable_local": gate_local_std,
        "gate_vs_best_deployable_local_covid_excl": gate_local_covid,
        "best_overall_baseline": overall_base_info,
        "gate_vs_best_overall": gate_overall_std,
        "gate_vs_best_overall_covid_excl": gate_overall_covid,
        "deployment_winner": deployment_winner,
        "best_overall_model": best_overall_model,
    }


def build_feb2025_replay_trace(
    *,
    qc_le_holdout: list[dict[str, Any]],
    records_by_replay_model: dict[str, list[dict[str, Any]]],
    model_regimes: dict[str, str],
    start_yr_wn: tuple[int, int] = FEB2025_REPLAY_START,
    end_yr_wn: tuple[int, int] = FEB2025_REPLAY_END,
) -> dict[str, Any]:
    """Build week-by-week 2024 WN 44 .. 2025 WN 20 replay trace with zero intervention features."""
    for row in qc_le_holdout:
        assert_no_intervention_columns(list(row.keys()))

    # Index predictions by (model_name, target_period_end, horizon)
    pred_index: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for m_name, recs in records_by_replay_model.items():
        pred_index[m_name] = {
            (str(r["target_period_end"]), int(r["horizon"])): r
            for r in recs
            if int(r["horizon"]) in HORIZONS_PRIMARY
        }

    replay_rows = sorted(
        (
            r
            for r in qc_le_holdout
            if start_yr_wn <= (int(r["YR"]), int(r["WN"])) <= end_yr_wn
        ),
        key=lambda r: (int(r["YR"]), int(r["WN"])),
    )

    weeks: list[dict[str, Any]] = []
    for row in replay_rows:
        t_yr = int(row["YR"])
        t_wn = int(row["WN"])
        t_start = str(row["period_start"])
        t_end = str(row["period_end"])
        actual = float(row["case_count"])

        # Causal prior-year history strictly before target week
        prior_history = [r for r in qc_le_holdout if str(r["period_end"]) < t_start]
        ch_std = compute_pidsr_thresholds(
            history_rows=prior_history,
            origin_year=t_yr,
            block=t_wn,
            window_years=5,
            exclude_years=frozenset(),
        )
        ch_covid = compute_pidsr_thresholds(
            history_rows=prior_history,
            origin_year=t_yr,
            block=t_wn,
            window_years=5,
            exclude_years=COVID_EXCLUDE_YEARS,
        )

        forecasts_entry: dict[str, Any] = {}
        for m_name in FEB2025_REPLAY_MODELS:
            if m_name not in pred_index:
                continue
            by_h: dict[str, Any] = {}
            for h in HORIZONS_PRIMARY:
                rec = pred_index[m_name].get((t_end, h))
                if rec is None:
                    continue
                origin = str(rec["forecast_origin"])
                origin_yr = int(rec["origin_yr"])
                q_row = clip_and_sort_quantiles(rec["q_pred"])

                # Exact causal threshold valid at `forecast_origin`
                orig_hist = [r for r in qc_le_holdout if str(r["period_end"]) <= origin]
                och_std = compute_pidsr_thresholds(
                    history_rows=orig_hist,
                    origin_year=origin_yr,
                    block=t_wn,
                    window_years=5,
                    exclude_years=frozenset(),
                )
                och_covid = compute_pidsr_thresholds(
                    history_rows=orig_hist,
                    origin_year=origin_yr,
                    block=t_wn,
                    window_years=5,
                    exclude_years=COVID_EXCLUDE_YEARS,
                )
                by_h[f"h{h}"] = {
                    "forecast_origin": origin,
                    "origin_yr": origin_yr,
                    "origin_wn": int(rec["origin_wn"]),
                    "quantiles": {
                        "q05": q_row[0],
                        "q10": q_row[1],
                        "q50": q_row[2],
                        "q90": q_row[3],
                        "q95": q_row[4],
                    },
                    "prob_exceed_alert_std": exceedance_prob_from_quantiles(q_row, och_std.alert_threshold),
                    "prob_exceed_epidemic_std": exceedance_prob_from_quantiles(q_row, och_std.epidemic_threshold),
                    "prob_exceed_alert_covid_excl": exceedance_prob_from_quantiles(q_row, och_covid.alert_threshold),
                    "prob_exceed_epidemic_covid_excl": exceedance_prob_from_quantiles(
                        q_row, och_covid.epidemic_threshold
                    ),
                }
            forecasts_entry[m_name] = by_h

        weeks.append({
            "target_yr": t_yr,
            "target_wn": t_wn,
            "target_period_start": t_start,
            "target_period_end": t_end,
            "actual_dc_qc": actual,
            "pidsr_standard_5yr": {
                "mean": ch_std.mean,
                "sd": ch_std.sd,
                "alert_threshold": ch_std.alert_threshold,
                "epidemic_threshold": ch_std.epidemic_threshold,
                "reference_years": list(ch_std.reference_years),
                "observed_exceeds_alert": actual >= ch_std.alert_threshold,
                "observed_exceeds_epidemic": actual >= ch_std.epidemic_threshold,
            },
            "pidsr_covid_excl_2020_2021": {
                "mean": ch_covid.mean,
                "sd": ch_covid.sd,
                "alert_threshold": ch_covid.alert_threshold,
                "epidemic_threshold": ch_covid.epidemic_threshold,
                "reference_years": list(ch_covid.reference_years),
                "observed_exceeds_alert": actual >= ch_covid.alert_threshold,
                "observed_exceeds_epidemic": actual >= ch_covid.epidemic_threshold,
            },
            "forecasts": forecasts_entry,
        })

    payload = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "entity_id": "PH_QC",
        "calendar_system": "upri_52block",
        "timezone": QC_TIMEZONE,
        "window": {
            "start_yr_wn": list(start_yr_wn),
            "end_yr_wn": list(end_yr_wn),
            "n_weeks": len(weeks),
        },
        "reference_event_date": "2025-02-15",
        "uses_policy_or_event_features": False,
        "case_study_note": (
            "Illustrative retrospective replay spanning 2024 WN 44 through 2025 WN 20 "
            "(covering the Feb 15, 2025 Quezon City dengue outbreak event). Event date "
            "metadata is display-only context and is never supplied as a model feature."
        ),
        "models_included": [m for m in FEB2025_REPLAY_MODELS if m in pred_index],
        "model_regimes": {m: model_regimes[m] for m in FEB2025_REPLAY_MODELS if m in model_regimes},
        "horizons": list(HORIZONS_PRIMARY),
        "quantiles": list(QUANTILES),
        "weeks": weeks,
    }
    assert_no_intervention_columns(list(payload.keys()))
    if weeks:
        assert_no_intervention_columns(list(weeks[0].keys()))
    return payload


def _advance_upri_yr_wn(yr: int, wn: int, steps: int) -> tuple[int, int]:
    total = (yr * 52) + (wn - 1) + steps
    return total // 52, (total % 52) + 1


def build_holdout_snapshot_2025w52(
    *,
    qc_le_holdout: list[dict[str, Any]],
    snapshot_preds_by_model: dict[str, list[list[float]]],
    snapshot_regimes: dict[str, str],
    deployment_winner: dict[str, Any],
    data_cutoff: str,
    issued_at_utc: str,
) -> dict[str, Any]:
    """Build versioned `data_cutoff="2025-12-31"` `h=1..8` forecast snapshot JSON."""
    last_row = max(
        (r for r in qc_le_holdout if str(r["period_end"]) <= data_cutoff),
        key=lambda r: str(r["period_end"]),
    )
    last_yr = int(last_row["YR"])
    last_wn = int(last_row["WN"])

    horizon_meta: list[dict[str, Any]] = []
    thresholds_by_h: dict[int, tuple[Any, Any]] = {}
    for h in ALL_HORIZONS:
        t_yr, t_wn = _advance_upri_yr_wn(last_yr, last_wn, h)
        bounds = upri_52block_bounds(t_yr, t_wn, QC_TIMEZONE)
        ch_std = compute_pidsr_thresholds(
            history_rows=qc_le_holdout,
            origin_year=t_yr,
            block=t_wn,
            window_years=5,
            exclude_years=frozenset(),
        )
        ch_covid = compute_pidsr_thresholds(
            history_rows=qc_le_holdout,
            origin_year=t_yr,
            block=t_wn,
            window_years=5,
            exclude_years=COVID_EXCLUDE_YEARS,
        )
        thresholds_by_h[h] = (ch_std, ch_covid)
        horizon_meta.append({
            "horizon": h,
            "target_yr": t_yr,
            "target_wn": t_wn,
            "target_period_start": bounds.period_start.isoformat(),
            "target_period_end": bounds.period_end.isoformat(),
            "pidsr_standard_5yr": {
                "alert_threshold": ch_std.alert_threshold,
                "epidemic_threshold": ch_std.epidemic_threshold,
                "reference_years": list(ch_std.reference_years),
            },
            "pidsr_covid_excl_2020_2021": {
                "alert_threshold": ch_covid.alert_threshold,
                "epidemic_threshold": ch_covid.epidemic_threshold,
                "reference_years": list(ch_covid.reference_years),
            },
        })

    models_out: dict[str, Any] = {}
    for model_name, q_seq in snapshot_preds_by_model.items():
        steps_out: list[dict[str, Any]] = []
        for idx, h in enumerate(ALL_HORIZONS):
            if idx >= len(q_seq):
                break
            q_row = clip_and_sort_quantiles(q_seq[idx])
            ch_std, ch_covid = thresholds_by_h[h]
            hm = horizon_meta[idx]
            steps_out.append({
                "horizon": h,
                "target_yr": hm["target_yr"],
                "target_wn": hm["target_wn"],
                "target_period_start": hm["target_period_start"],
                "target_period_end": hm["target_period_end"],
                "q05": q_row[0],
                "q10": q_row[1],
                "q50": q_row[2],
                "q90": q_row[3],
                "q95": q_row[4],
                "prob_exceed_alert_std": exceedance_prob_from_quantiles(q_row, ch_std.alert_threshold),
                "prob_exceed_epidemic_std": exceedance_prob_from_quantiles(q_row, ch_std.epidemic_threshold),
                "prob_exceed_alert_covid_excl": exceedance_prob_from_quantiles(q_row, ch_covid.alert_threshold),
                "prob_exceed_epidemic_covid_excl": exceedance_prob_from_quantiles(
                    q_row, ch_covid.epidemic_threshold
                ),
            })
        models_out[model_name] = {
            "regime": snapshot_regimes.get(model_name, "holdout_delay_0"),
            "forecasts": steps_out,
        }

    valid_until = horizon_meta[-1]["target_period_end"]
    return {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "snapshot_id": f"qc_dengue_snapshot_{last_yr}w{last_wn:02d}",
        "entity_id": "PH_QC",
        "entity_name": "Quezon City, Metro Manila, Philippines",
        "psgc_code": QC_PSGC_CITY_CODE,
        "calendar_system": "upri_52block",
        "timezone": QC_TIMEZONE,
        "data_cutoff": data_cutoff,
        "data_cutoff_yr_wn": [last_yr, last_wn],
        "forecast_issued_at": issued_at_utc,
        "valid_until": valid_until,
        "is_retrospective_backtest": True,
        "deployment_winner": deployment_winner,
        "horizons": list(ALL_HORIZONS),
        "quantiles": list(QUANTILES),
        "causal_pidsr_thresholds": horizon_meta,
        "models": models_out,
        "licensing_note": (
            "Model forecast outputs only. Raw 142-barangay UPRI-NOAH ODC-ODbL v1.0 "
            "tables are intentionally excluded from artifacts/ and generated locally "
            "via src/kulambo/data/qc_surveillance.py per docs/LICENSING_MATRIX.md."
        ),
    }


@dataclass
class _HoldoutContext:
    split_sha: str
    pre_holdout_end: str
    holdout_start: str
    holdout_end: str
    qc_le_holdout: list[dict[str, Any]]
    reg_le_pretrain: list[dict[str, Any]]
    ms_le_pretrain: list[dict[str, Any]]
    naive_scale_mae: float
    base_eval_by_h: dict[int, list[dict[str, Any]]]
    holdout_origins: list[str]
    device: Any = None
    pretrain_ds_cache: dict[
        int,
        tuple[TransferWindowDataset, dict[str, Any], tuple[list[int], list[int]]],
    ] = field(default_factory=dict)


def _prepare_holdout_context(
    *,
    models: list[str],
    xlsx_path: Path,
    sheets: dict[str, list[dict[str, Any]]] | None,
    split_manifest_path: Path,
    device_name: str,
) -> _HoldoutContext:
    manifest, split_sha = load_split_manifest(split_manifest_path)
    pre_holdout_end = str(manifest["splits"]["dev"]["period_end"])
    holdout_start = str(manifest["splits"]["holdout"]["period_start"])
    holdout_end = str(manifest["splits"]["holdout"]["period_end"])
    if pre_holdout_end > LOCKED_PRETRAIN_MAX_DATE:
        raise RuntimeError(
            f"HOLDOUT ISOLATION VIOLATION: split dev.period_end={pre_holdout_end!r} > {LOCKED_PRETRAIN_MAX_DATE!r}"
        )

    needs_neural = any(m in NEURAL_MODELS for m in models)
    if sheets is not None:
        raw_qc = sheets["qc"]
        raw_reg = sheets.get("regional", [])
        raw_ms = sheets.get("multi_setting", [])
    elif needs_neural:
        loaded = load_all_upri_noah_sheets(xlsx_path)
        raw_qc = loaded["qc"]
        raw_reg = loaded["regional"]
        raw_ms = loaded["multi_setting"]
    else:
        raw_qc = load_qc_weekly_rows(xlsx_path)
        raw_reg = []
        raw_ms = []

    qc_le_holdout = sorted(
        (r for r in raw_qc if str(r["period_end"]) <= holdout_end),
        key=lambda r: str(r["period_end"]),
    )
    for row in qc_le_holdout:
        assert_no_intervention_columns(list(row.keys()))

    # Stage-1 multi-region pre-training rows strictly truncated <= 2023-12-31.
    reg_le_pretrain, _ = filter_rows_strictly_causal(
        raw_reg,
        cutoff_date=pre_holdout_end,
        label="holdout_ctx_reg_pretrain",
        enforce_dev_holdout=True,
    )
    ms_le_pretrain, _ = filter_rows_strictly_causal(
        raw_ms,
        cutoff_date=pre_holdout_end,
        label="holdout_ctx_ms_pretrain",
        enforce_dev_holdout=True,
    )

    pre_holdout_qc = [r for r in qc_le_holdout if str(r["period_end"]) <= pre_holdout_end]
    naive_scale_mae = _compute_train_naive_scale_mae(pre_holdout_qc, season_length=52)
    base_eval_by_h, holdout_origins = _collect_holdout_origins_by_horizon(
        qc_le_holdout,
        holdout_start=holdout_start,
        holdout_end=holdout_end,
        horizons=ALL_HORIZONS,
    )

    device = _select_device(device_name) if needs_neural else None
    return _HoldoutContext(
        split_sha=split_sha,
        pre_holdout_end=pre_holdout_end,
        holdout_start=holdout_start,
        holdout_end=holdout_end,
        qc_le_holdout=qc_le_holdout,
        reg_le_pretrain=reg_le_pretrain,
        ms_le_pretrain=ms_le_pretrain,
        naive_scale_mae=naive_scale_mae,
        base_eval_by_h=base_eval_by_h,
        holdout_origins=holdout_origins,
        device=device,
    )


def _run_one_neural_seed_holdout(
    *,
    arch: str,
    surv_delay: int,
    seed: int,
    ctx: _HoldoutContext,
    pretrain_epochs: int,
    ft_epochs: int,
    patience: int,
    output_dir: Path,
    export_onnx: bool,
    compute_attribution: bool,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
    list[list[float]] | None,
    dict[str, Any] | None,
]:
    """Run strictly causal Stage-1 (<=2023-12-31) + quarterly holdout FT for one neural seed."""
    require_torch()
    import torch  # type: ignore[import-not-found]

    if surv_delay not in ctx.pretrain_ds_cache:
        pt_ds = build_holdout_pretrain_dataset(
            regional_rows=ctx.reg_le_pretrain,
            multi_setting_rows=ctx.ms_le_pretrain,
            context_length=LOCKED_CONTEXT_LENGTH,
            surv_delay=surv_delay,
            pretrain_max_date=ctx.pre_holdout_end,
        )
        pt_arrays = pt_ds.to_numpy()
        pt_split = _split_temporal_early_stop(pt_ds, val_weeks=52)
        ctx.pretrain_ds_cache[surv_delay] = (pt_ds, pt_arrays, pt_split)

    pt_ds, pt_arrays, pt_split = ctx.pretrain_ds_cache[surv_delay]
    active_vocab = pt_ds.entity_vocab
    in_channels = 4  # locked no_weather dynamics-only

    pt_model = _build_model(arch, LOCKED_TIER, in_channels, len(active_vocab))
    pt_state, pt_val, pt_ep = _train_model_on_dataset(
        pt_model,
        pt_ds,
        device=ctx.device,
        seed=seed,
        lr=LOCKED_LR_PRETRAIN,
        batch_size=LOCKED_BATCH_SIZE,
        max_epochs=pretrain_epochs,
        patience=patience,
        precomputed_arrays=pt_arrays,
        precomputed_split=pt_split,
    )
    pretrain_info = {
        "pretrain_max_date": ctx.pre_holdout_end,
        "pretrain_windows": len(pt_ds),
        "pretrain_entities": len(active_vocab) - 1,
        "pretrain_val_wis": round(pt_val, 5),
        "pretrain_best_epoch": pt_ep,
        "params_analytic": (
            count_kulambo_tl_params_analytic(LOCKED_TIER, in_channels=in_channels, num_entities=len(active_vocab))
            if arch == "kulambo_tl"
            else count_bilstm_params_analytic(in_channels=in_channels, num_entities=len(active_vocab))
        ),
    }
    del pt_model

    preds_by_origin: dict[str, list[list[float]]] = {}
    all_eval_chunks: list[TransferWindowDataset] = []
    block_size = LOCKED_REFIT_EVERY

    for i0 in range(0, len(ctx.holdout_origins), block_size):
        block_origins = ctx.holdout_origins[i0 : i0 + block_size]
        block_cutoff = block_origins[0]
        qc_tr, train_cutoff = build_holdout_qc_train_windows(
            ctx.qc_le_holdout,
            block_cutoff=block_cutoff,
            surv_delay=surv_delay,
            context_length=LOCKED_CONTEXT_LENGTH,
            entity_vocab=active_vocab,
        )
        qc_ev = build_transfer_windows(
            pool_mode="qc_only",
            context_length=LOCKED_CONTEXT_LENGTH,
            horizon=len(ALL_HORIZONS),
            cutoff_date=block_origins[-1],
            qc_rows=ctx.qc_le_holdout,
            regime_name=None,
            surveillance_delay_weeks=surv_delay,
            era5_delay_weeks=0,
            disable_weather=True,
            enforce_dev_holdout=False,
            entity_vocab=active_vocab,
            scaler=None,
            scaler_cutoff_date=train_cutoff,
            origin_start=block_origins[0],
            origin_end=block_origins[-1],
            max_target_date=block_origins[-1],
            require_full_target_span=False,
        )

        model = _build_model(arch, LOCKED_TIER, in_channels, len(active_vocab))
        model.load_state_dict({k: v.to(ctx.device) for k, v in pt_state.items()})
        _train_model_on_dataset(
            model,
            qc_tr,
            device=ctx.device,
            seed=seed + i0,
            lr=LOCKED_LR_FT,
            batch_size=LOCKED_FT_BATCH_SIZE,
            max_epochs=ft_epochs,
            patience=patience,
        )
        block_preds = _predict_dataset(model, qc_ev, ctx.device)
        preds_by_origin.update(block_preds)
        if compute_attribution:
            all_eval_chunks.append(qc_ev)
        del model

    records = _records_from_origin_preds(ctx.base_eval_by_h, preds_by_origin)

    # Final frozen model trained up to data_cutoff (2025-12-31) for snapshot, ONNX, and attribution.
    snapshot_q_h1_8: list[list[float]] | None = None
    onnx_report: dict[str, Any] | None = None
    if surv_delay == 0:
        final_tr, _ = build_holdout_qc_train_windows(
            ctx.qc_le_holdout,
            block_cutoff=ctx.holdout_end,
            surv_delay=0,
            context_length=LOCKED_CONTEXT_LENGTH,
            entity_vocab=active_vocab,
        )
        snap_ev = build_transfer_windows(
            pool_mode="qc_only",
            context_length=LOCKED_CONTEXT_LENGTH,
            horizon=len(ALL_HORIZONS),
            cutoff_date=ctx.holdout_end,
            qc_rows=ctx.qc_le_holdout,
            regime_name=None,
            surveillance_delay_weeks=0,
            era5_delay_weeks=0,
            disable_weather=True,
            enforce_dev_holdout=False,
            entity_vocab=active_vocab,
            scaler=None,
            scaler_cutoff_date=ctx.holdout_end,
            origin_start=ctx.holdout_end,
            origin_end=ctx.holdout_end,
            max_target_date=ctx.holdout_end,
            require_full_target_span=False,
        )
        final_model = _build_model(arch, LOCKED_TIER, in_channels, len(active_vocab))
        final_model.load_state_dict({k: v.to(ctx.device) for k, v in pt_state.items()})
        _train_model_on_dataset(
            final_model,
            final_tr,
            device=ctx.device,
            seed=seed + 999,
            lr=LOCKED_LR_FT,
            batch_size=LOCKED_FT_BATCH_SIZE,
            max_epochs=ft_epochs,
            patience=patience,
        )
        snap_preds = _predict_dataset(final_model, snap_ev, ctx.device)
        snapshot_q_h1_8 = snap_preds.get(ctx.holdout_end)

        if export_onnx and arch == "kulambo_tl":
            snap_arrays = snap_ev.to_numpy()
            sample_x = torch.from_numpy(snap_arrays["x_seq"])
            sample_e = torch.from_numpy(snap_arrays["entity_idx"])
            onnx_path = output_dir / f"kulambo_tl_holdout_seed{seed}.onnx"
            onnx_report = export_to_onnx_and_verify(
                final_model,
                sample_x,
                sample_e,
                onnx_path=onnx_path,
                opset=17,
                atol=1e-4,
            )
            onnx_report["seed"] = int(seed)
            onnx_report["onnx_filename"] = onnx_path.name

        if compute_attribution and arch == "kulambo_tl" and all_eval_chunks:
            merged = TransferWindowDataset(
                x_seq=[r for ch in all_eval_chunks for r in ch.x_seq],
                y_target=[r for ch in all_eval_chunks for r in ch.y_target],
                entity_idx=[r for ch in all_eval_chunks for r in ch.entity_idx],
                meta=[r for ch in all_eval_chunks for r in ch.meta],
                feature_names=all_eval_chunks[0].feature_names,
                entity_vocab=all_eval_chunks[0].entity_vocab,
                scaler=None,
                pool_mode="qc_only",
                context_length=LOCKED_CONTEXT_LENGTH,
                horizon=len(ALL_HORIZONS),
                regime_name="holdout_delay_0",
                cutoff_date=ctx.holdout_end,
            )
            ev_arrays = merged.to_numpy()
            attr_x = torch.from_numpy(ev_arrays["x_seq"]).to(ctx.device)
            attr_e = torch.from_numpy(ev_arrays["entity_idx"]).to(ctx.device)
            attr_report = compute_input_x_gradient(
                final_model,
                attr_x,
                attr_e,
                feature_names=merged.feature_names,
                horizon_idx=0,
                quantile_idx=2,
            )
            attr_report["model_variant"] = "kulambo_tl_ph17_ms_to_qc_no_weather"
            attr_report["tier"] = LOCKED_TIER
            attr_report["context_length"] = LOCKED_CONTEXT_LENGTH
            attr_report["regime"] = "holdout_delay_0"
            attr_report["seed"] = int(seed)
            attr_report["attribution_disclaimer"] = ATTRIBUTION_DISCLAIMER
            _save_json(output_dir / "kulambo_tl_holdout_attr_h1.json", attr_report)
            del attr_x, attr_e

        del final_model

    del pt_state
    _release_memory()
    return records, pretrain_info, snapshot_q_h1_8, onnx_report


def _aggregate_seed_stats(
    seed_records_list: list[list[dict[str, Any]]],
    naive_scale_mae: float,
) -> dict[str, Any]:
    wis14: list[float] = []
    wis58: list[float] = []
    cov80: list[float] = []
    cov90: list[float] = []
    mase14: list[float] = []
    for recs in seed_records_list:
        prim = [r for r in recs if int(r["horizon"]) in HORIZONS_PRIMARY]
        sec = [r for r in recs if int(r["horizon"]) in HORIZONS_SECONDARY]
        p = evaluate_forecasts(
            [float(r["y"]) for r in prim],
            [r["q_pred"] for r in prim],
            naive_scale_mae=naive_scale_mae,
        )
        s = evaluate_forecasts(
            [float(r["y"]) for r in sec],
            [r["q_pred"] for r in sec],
            naive_scale_mae=naive_scale_mae,
        )
        wis14.append(float(p["wis"]))
        wis58.append(float(s["wis"]))
        cov80.append(float(p["cov80"]))
        cov90.append(float(p["cov90"]))
        if p["mase"] is not None:
            mase14.append(float(p["mase"]))
    sd = lambda vals: statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "wis_h1_4_mean": statistics.mean(wis14),
        "wis_h1_4_sd": sd(wis14),
        "wis_h5_8_mean": statistics.mean(wis58),
        "wis_h5_8_sd": sd(wis58),
        "cov80_mean": statistics.mean(cov80),
        "cov80_sd": sd(cov80),
        "cov90_mean": statistics.mean(cov90),
        "cov90_sd": sd(cov90),
        "mase_h1_4_mean": statistics.mean(mase14) if mase14 else None,
    }


def run_single_shot_holdout(
    *,
    models: list[str] | tuple[str, ...] = ALL_HOLDOUT_MODELS,
    output_dir: Path = Path("artifacts/holdout_2024_2025"),
    xlsx_path: Path = UPRI_NOAH_XLSX,
    sheets: dict[str, list[dict[str, Any]]] | None = None,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    device_name: str = "auto",
    chronos_model_id: str = "amazon/chronos-2",
    chronos_device_map: str = "auto",
    seeds: tuple[int, ...] = LOCKED_SEEDS,
    pretrain_epochs: int = LOCKED_PRETRAIN_EPOCHS,
    ft_epochs: int = LOCKED_FT_EPOCHS,
    patience: int = LOCKED_PATIENCE,
    tree_n_jobs: int = LOCKED_TREE_N_JOBS,
    n_bootstrap_resamples: int = BLOCK_BOOTSTRAP_RESAMPLES,
    export_onnx_seeds: str = "all",
    resume: bool = True,
    max_wall_minutes: float | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the strictly locked single-shot 2024-2025 holdout evaluation suite."""
    unknown = sorted(set(models) - set(ALL_HOLDOUT_MODELS))
    if unknown:
        raise ValueError(f"Unknown holdout model(s): {unknown}; expected subset of {ALL_HOLDOUT_MODELS}")
    if export_onnx_seeds not in ("all", "first", "none"):
        raise ValueError(f"export_onnx_seeds must be 'all', 'first', or 'none'; got {export_onnx_seeds!r}")

    start_time = time.time()
    log = _make_holdout_logger(start_time, verbose)
    output_dir.mkdir(parents=True, exist_ok=True)
    active_models = list(dict.fromkeys(models))

    locked_cfg = _locked_config_dict(
        seeds=seeds,
        pretrain_epochs=pretrain_epochs,
        ft_epochs=ft_epochs,
        patience=patience,
        tree_n_jobs=tree_n_jobs,
    )
    cfg_hash = _config_hash(locked_cfg)

    ctx = _prepare_holdout_context(
        models=active_models,
        xlsx_path=xlsx_path,
        sheets=sheets,
        split_manifest_path=split_manifest_path,
        device_name=device_name,
    )
    log(
        f"Context ready: holdout={ctx.holdout_start}..{ctx.holdout_end}, "
        f"origins={len(ctx.holdout_origins)}, models={active_models}"
    )

    records_store: dict[tuple[str, str], list[dict[str, Any]]] = {}
    results_nested: dict[str, dict[str, Any]] = {m: {} for m in active_models}
    snapshot_preds_by_model: dict[str, list[list[float]]] = {}
    snapshot_preds_by_entry: dict[tuple[str, str], list[list[float]]] = {}
    snapshot_regimes: dict[str, str] = {}
    onnx_exports: list[dict[str, Any]] = []

    # 1. Univariate models: seasonal_naive, ets, chronos2 across surv_delay in {0, 1, 2}
    chronos_wrapper: Chronos2Wrapper | None = None
    univar_active = [m for m in active_models if m in UNIVARIATE_MODELS]
    for model_name in univar_active:
        for reg_name, surv_delay in UNIVARIATE_DELAY_REGIMES.items():
            _check_wall_budget(start_time, max_wall_minutes, f"{model_name}:{reg_name}")
            ckpt_path = _holdout_ckpt_path(output_dir, f"{model_name}_{reg_name}")
            expected_meta = {
                "model": model_name,
                "regime": reg_name,
                "surv_delay": surv_delay,
                "split_manifest_sha256": ctx.split_sha,
                "config_hash": cfg_hash,
            }
            ckpt = _load_holdout_checkpoint(ckpt_path, expected_meta) if resume else None
            if ckpt is not None:
                recs = ckpt["records"]
                snap_q = ckpt.get("snapshot_q_h1_8")
                log(f"{model_name}@{reg_name} [resumed]")
            else:
                t0 = time.time()
                if model_name == "chronos2" and chronos_wrapper is None:
                    chronos_wrapper = Chronos2Wrapper(
                        model_id=chronos_model_id,
                        device_map=chronos_device_map,
                    ).load()
                origins_for_call = list(ctx.holdout_origins)
                if surv_delay == 0 and ctx.holdout_end not in origins_for_call:
                    origins_for_call.append(ctx.holdout_end)
                cache = _build_univariate_cache_for_delay(
                    model_name=model_name,
                    qc_le_dev=ctx.qc_le_holdout,
                    origins=origins_for_call,
                    max_horizon=max(ALL_HORIZONS),
                    surv_delay=surv_delay,
                    ets_refit_every=LOCKED_ETS_REFIT_EVERY,
                    chronos_wrapper=chronos_wrapper,
                )
                recs = []
                for h in ALL_HORIZONS:
                    for row in ctx.base_eval_by_h[h]:
                        origin = str(row["forecast_origin"])
                        recs.append({
                            "forecast_origin": origin,
                            "origin_yr": int(row["origin_yr"]),
                            "origin_wn": int(row["origin_wn"]),
                            "target_period_end": str(row["target_period_end"]),
                            "target_yr": int(row["target_yr"]),
                            "target_wn": int(row["target_wn"]),
                            "horizon": int(h),
                            "y": float(row["y"]),
                            "q_pred": clip_and_sort_quantiles(cache[origin][h + surv_delay - 1]),
                        })
                raw_snap = cache.get(ctx.holdout_end) if surv_delay == 0 else None
                snap_q = raw_snap[: len(ALL_HORIZONS)] if raw_snap is not None else None
                _save_checkpoint_json(
                    ckpt_path,
                    {
                        "meta": expected_meta,
                        "records": recs,
                        "snapshot_q_h1_8": snap_q,
                        "elapsed_seconds": round(time.time() - t0, 3),
                    },
                )
                log(f"{model_name}@{reg_name} done in {time.time() - t0:.1f}s")

            records_store[(model_name, reg_name)] = recs
            metrics = _evaluate_holdout_records(
                recs,
                qc_le_holdout=ctx.qc_le_holdout,
                naive_scale_mae=ctx.naive_scale_mae,
                surv_delay=surv_delay,
            )
            metrics["surveillance_delay_weeks"] = surv_delay
            metrics["disable_weather"] = True
            results_nested[model_name][reg_name] = metrics
            if surv_delay == 0 and snap_q is not None:
                snapshot_preds_by_model[model_name] = snap_q
                snapshot_regimes[model_name] = reg_name

    if chronos_wrapper is not None:
        del chronos_wrapper
        _release_memory()

    # 2. Tabular models: ridge, lightgbm, xgboost across all 4 regimes
    tabular_active = [m for m in active_models if m in TABULAR_MODELS]
    for model_name in tabular_active:
        for reg_name in TABULAR_REGIMES:
            _check_wall_budget(start_time, max_wall_minutes, f"{model_name}:{reg_name}")
            surv_delay, era5_delay, no_wx = resolve_delay_regime(regime_name=reg_name)
            ckpt_path = _holdout_ckpt_path(output_dir, f"{model_name}_{reg_name}")
            expected_meta = {
                "model": model_name,
                "regime": reg_name,
                "surv_delay": surv_delay,
                "era5_delay": era5_delay,
                "disable_weather": no_wx,
                "split_manifest_sha256": ctx.split_sha,
                "config_hash": cfg_hash,
            }
            ckpt = _load_holdout_checkpoint(ckpt_path, expected_meta) if resume else None
            if ckpt is not None:
                recs = ckpt["records"]
                snap_q = ckpt.get("snapshot_q_h1_8")
                log(f"{model_name}@{reg_name} [resumed]")
            else:
                t0 = time.time()
                w_cols = (
                    ()
                    if no_wx
                    else (RIDGE_WEATHER_COLS if model_name == "ridge" else QC_PRIMARY_WEATHER_COLUMNS)
                )
                w_lags = (
                    ()
                    if no_wx
                    else (RIDGE_WEATHER_LAGS if model_name == "ridge" else DEFAULT_WEATHER_LAGS)
                )
                snap_feats: dict[str, Any] | None = None
                if surv_delay == 0:
                    snap_feats = build_causal_features_for_origin(
                        history_rows=ctx.qc_le_holdout,
                        forecast_origin=ctx.holdout_end,
                        case_lags=DEFAULT_CASE_LAGS,
                        weather_lags=w_lags,
                        weather_cols=w_cols,
                        regime_name=reg_name,
                    )
                recs = []
                snap_q_list: list[list[float]] = []
                for h in ALL_HORIZONS:
                    tbl = build_supervised_table(
                        series_rows=ctx.qc_le_holdout,
                        horizon=h,
                        case_lags=DEFAULT_CASE_LAGS,
                        weather_lags=w_lags,
                        weather_cols=w_cols,
                        regime_name=reg_name,
                    )
                    ev_map = {str(r["forecast_origin"]): r for r in tbl}
                    ev_rows = [ev_map[str(b["forecast_origin"])] for b in ctx.base_eval_by_h[h]]
                    preds_h, snap_h = _predict_holdout_tabular_model(
                        model_name=model_name,
                        all_rows=tbl,
                        eval_rows=ev_rows,
                        horizon=h,
                        surv_delay=surv_delay,
                        ridge_alpha=LOCKED_RIDGE_ALPHA,
                        refit_every=LOCKED_REFIT_EVERY,
                        tree_n_jobs=tree_n_jobs,
                        snapshot_feature_row=snap_feats,
                        snapshot_cutoff=ctx.holdout_end if snap_feats is not None else None,
                    )
                    if snap_h is not None:
                        snap_q_list.append(snap_h)
                    for row in ev_rows:
                        origin = str(row["forecast_origin"])
                        recs.append({
                            "forecast_origin": origin,
                            "origin_yr": int(row["origin_yr"]),
                            "origin_wn": int(row["origin_wn"]),
                            "target_period_end": str(row["target_period_end"]),
                            "target_yr": int(row["target_yr"]),
                            "target_wn": int(row["target_wn"]),
                            "horizon": int(h),
                            "y": float(row["y"]),
                            "q_pred": preds_h[origin],
                        })
                snap_q = snap_q_list if len(snap_q_list) == len(ALL_HORIZONS) else None
                _save_checkpoint_json(
                    ckpt_path,
                    {
                        "meta": expected_meta,
                        "records": recs,
                        "snapshot_q_h1_8": snap_q,
                        "elapsed_seconds": round(time.time() - t0, 3),
                    },
                )
                log(f"{model_name}@{reg_name} done in {time.time() - t0:.1f}s")

            records_store[(model_name, reg_name)] = recs
            metrics = _evaluate_holdout_records(
                recs,
                qc_le_holdout=ctx.qc_le_holdout,
                naive_scale_mae=ctx.naive_scale_mae,
                surv_delay=surv_delay,
            )
            metrics["surveillance_delay_weeks"] = surv_delay
            metrics["era5_delay_weeks"] = era5_delay
            metrics["disable_weather"] = no_wx
            results_nested[model_name][reg_name] = metrics
            if surv_delay == 0 and snap_q is not None:
                snapshot_preds_by_entry[(model_name, reg_name)] = snap_q
                if reg_name == "no_weather":
                    snapshot_preds_by_model[model_name] = snap_q
                    snapshot_regimes[model_name] = reg_name

    # 3. Neural models: bilstm, kulambo_tl (locked 4-channel no_weather across surv_delay in {0, 1, 2})
    neural_active = [m for m in active_models if m in NEURAL_MODELS]
    for arch in neural_active:
        for reg_name, reg_cfg in NEURAL_DELAY_REGIMES.items():
            surv_delay = int(reg_cfg["surveillance_delay_weeks"])
            seed_records_list: list[list[dict[str, Any]]] = []
            seed_snaps: list[list[list[float]]] = []
            pt_meta: dict[str, Any] = {}

            for seed_idx, seed in enumerate(seeds):
                _check_wall_budget(start_time, max_wall_minutes, f"{arch}:{reg_name}:seed{seed}")
                want_onnx = (
                    arch == "kulambo_tl"
                    and surv_delay == 0
                    and (export_onnx_seeds == "all" or (export_onnx_seeds == "first" and seed_idx == 0))
                )
                want_attr = arch == "kulambo_tl" and surv_delay == 0 and seed_idx == 0
                ckpt_path = _holdout_ckpt_path(output_dir, f"{arch}_{reg_name}_seed{seed}")
                expected_meta = {
                    "model": arch,
                    "regime": reg_name,
                    "surv_delay": surv_delay,
                    "disable_weather": True,
                    "seed": int(seed),
                    "split_manifest_sha256": ctx.split_sha,
                    "config_hash": cfg_hash,
                }
                ckpt = _load_holdout_checkpoint(ckpt_path, expected_meta) if resume else None
                onnx_ready = True
                if want_onnx:
                    onnx_file = output_dir / f"kulambo_tl_holdout_seed{seed}.onnx"
                    onnx_ready = (
                        ckpt is not None
                        and isinstance(ckpt.get("onnx_report"), dict)
                        and onnx_file.is_file()
                    )
                attr_ready = (not want_attr) or (output_dir / "kulambo_tl_holdout_attr_h1.json").is_file()

                if ckpt is not None and onnx_ready and attr_ready:
                    recs = ckpt["records"]
                    pt_info = ckpt.get("pretrain_info", {})
                    snap_q = ckpt.get("snapshot_q_h1_8")
                    onnx_rep = ckpt.get("onnx_report")
                    log(f"{arch}@{reg_name} seed={seed} [resumed]")
                else:
                    t0 = time.time()
                    recs, pt_info, snap_q, onnx_rep = _run_one_neural_seed_holdout(
                        arch=arch,
                        surv_delay=surv_delay,
                        seed=seed,
                        ctx=ctx,
                        pretrain_epochs=pretrain_epochs,
                        ft_epochs=ft_epochs,
                        patience=patience,
                        output_dir=output_dir,
                        export_onnx=want_onnx,
                        compute_attribution=want_attr,
                    )
                    _save_checkpoint_json(
                        ckpt_path,
                        {
                            "meta": expected_meta,
                            "records": recs,
                            "pretrain_info": pt_info,
                            "snapshot_q_h1_8": snap_q,
                            "onnx_report": onnx_rep,
                            "elapsed_seconds": round(time.time() - t0, 3),
                        },
                    )
                    log(f"{arch}@{reg_name} seed={seed} done in {time.time() - t0:.1f}s")

                seed_records_list.append(recs)
                if pt_info:
                    pt_meta = pt_info
                if surv_delay == 0 and snap_q is not None:
                    seed_snaps.append(snap_q)
                if onnx_rep is not None:
                    onnx_exports.append(onnx_rep)

            ens_records = _average_seed_records(seed_records_list)
            records_store[(arch, reg_name)] = ens_records
            ens_metrics = _evaluate_holdout_records(
                ens_records,
                qc_le_holdout=ctx.qc_le_holdout,
                naive_scale_mae=ctx.naive_scale_mae,
                surv_delay=surv_delay,
            )
            ens_metrics["n_seeds"] = len(seeds)
            ens_metrics["seeds"] = list(seeds)
            ens_metrics["seed_stats"] = _aggregate_seed_stats(seed_records_list, ctx.naive_scale_mae)
            ens_metrics["pretrain_info"] = pt_meta
            ens_metrics["surveillance_delay_weeks"] = surv_delay
            ens_metrics["disable_weather"] = True
            results_nested[arch][reg_name] = ens_metrics

            if surv_delay == 0 and len(seed_snaps) == len(seeds):
                avg_snap = [
                    clip_and_sort_quantiles([
                        sum(s_pred[h_i][q_i] for s_pred in seed_snaps) / len(seed_snaps)
                        for q_i in range(len(QUANTILES))
                    ])
                    for h_i in range(len(ALL_HORIZONS))
                ]
                snapshot_preds_by_model[arch] = avg_snap
                snapshot_regimes[arch] = reg_name

            log(
                f"{arch}@{reg_name} ensemble WIS(1-4)={ens_metrics['h1_4']['wis']:.3f} "
                f"(seed mean={ens_metrics['seed_stats']['wis_h1_4_mean']:.3f}"
                f"+-{ens_metrics['seed_stats']['wis_h1_4_sd']:.3f})"
            )

    # 4. Build primary delay=0 entries, leaderboard, paired bootstrap + HLN DM, and winner gates
    delay0_entries: dict[str, dict[str, Any]] = {}
    for m_name in active_models:
        if m_name in UNIVARIATE_MODELS or m_name in NEURAL_MODELS:
            reg = "holdout_delay_0"
            if reg in results_nested[m_name]:
                key = f"{m_name}@{reg}"
                delay0_entries[key] = {
                    "model": m_name,
                    "regime": reg,
                    "is_browser_deployable": m_name in DEPLOYABLE_LOCAL_MODELS or m_name == "kulambo_tl",
                    "metrics": results_nested[m_name][reg],
                    "records": records_store[(m_name, reg)],
                }
        else:
            for reg in ("no_weather", "retrospective_zero"):
                if reg in results_nested[m_name]:
                    key = f"{m_name}@{reg}"
                    delay0_entries[key] = {
                        "model": m_name,
                        "regime": reg,
                        "is_browser_deployable": True,
                        "metrics": results_nested[m_name][reg],
                        "records": records_store[(m_name, reg)],
                    }

    candidate_key = "kulambo_tl@holdout_delay_0"
    pairwise_vs_kulambo_tl: dict[str, dict[str, Any]] = {}
    if candidate_key in delay0_entries:
        cand_recs = delay0_entries[candidate_key]["records"]
        cand_h14 = delay0_entries[candidate_key]["metrics"]["h1_4"]
        cand_fa_std = _extract_fa_per_year(delay0_entries[candidate_key]["metrics"], "outbreak_standard_5yr")
        cand_fa_covid = _extract_fa_per_year(
            delay0_entries[candidate_key]["metrics"], "outbreak_covid_excl_2020_2021"
        )
        for comp_key, comp_entry in delay0_entries.items():
            if comp_key == candidate_key:
                continue
            pair = _paired_bootstrap_and_hln_dm(
                cand_recs,
                comp_entry["records"],
                n_resamples=n_bootstrap_resamples,
            )
            comp_wis = float(comp_entry["metrics"]["h1_4"]["wis"])
            pair["winner_gate_standard_5yr"] = check_empirical_winner_gate(
                wis_candidate=float(cand_h14["wis"]),
                wis_best_baseline=comp_wis,
                boot_result=pair["circular_block_bootstrap_h1_4"],
                cov80=float(cand_h14["cov80"]),
                cov90=float(cand_h14["cov90"]),
                false_alarms_candidate=cand_fa_std,
                false_alarms_baseline=_extract_fa_per_year(comp_entry["metrics"], "outbreak_standard_5yr"),
            )
            pair["winner_gate_covid_excl"] = check_empirical_winner_gate(
                wis_candidate=float(cand_h14["wis"]),
                wis_best_baseline=comp_wis,
                boot_result=pair["circular_block_bootstrap_h1_4"],
                cov80=float(cand_h14["cov80"]),
                cov90=float(cand_h14["cov90"]),
                false_alarms_candidate=cand_fa_covid,
                false_alarms_baseline=_extract_fa_per_year(
                    comp_entry["metrics"], "outbreak_covid_excl_2020_2021"
                ),
            )
            pairwise_vs_kulambo_tl[comp_key] = pair

    # Delay sensitivity paired comparisons at surv_delay in {1, 2}
    delay_sensitivity_comparisons: dict[str, dict[str, Any]] = {}
    if "kulambo_tl" in active_models:
        delay_map = [
            ("holdout_delay_1", "min_realistic"),
            ("holdout_delay_2", "conservative_lgu"),
        ]
        for neural_reg, tab_reg in delay_map:
            if ("kulambo_tl", neural_reg) not in records_store:
                continue
            cand_d_recs = records_store[("kulambo_tl", neural_reg)]
            comp_dict: dict[str, Any] = {}
            for m_name in active_models:
                if m_name == "kulambo_tl":
                    continue
                comp_reg = tab_reg if m_name in TABULAR_MODELS else neural_reg
                if (m_name, comp_reg) not in records_store:
                    continue
                comp_dict[f"{m_name}@{comp_reg}"] = _paired_bootstrap_and_hln_dm(
                    cand_d_recs,
                    records_store[(m_name, comp_reg)],
                    n_resamples=n_bootstrap_resamples,
                )
            delay_sensitivity_comparisons[neural_reg] = comp_dict

    winner_selection = build_winner_selection_summary(
        delay0_entries=delay0_entries,
        pairwise_vs_kulambo_tl=pairwise_vs_kulambo_tl,
        candidate_key=candidate_key,
    )

    leaderboard: list[dict[str, Any]] = []
    for key in sorted(delay0_entries.keys(), key=lambda k: delay0_entries[k]["metrics"]["h1_4"]["wis"]):
        e = delay0_entries[key]
        h14 = e["metrics"]["h1_4"]
        h58 = e["metrics"]["h5_8"]
        std_epi = e["metrics"]["outbreak_standard_5yr"]["epidemic_h1_4_mean"]
        cov_epi = e["metrics"]["outbreak_covid_excl_2020_2021"]["epidemic_h1_4_mean"]
        leaderboard.append({
            "entry_key": key,
            "model": e["model"],
            "regime": e["regime"],
            "is_browser_deployable": e["is_browser_deployable"],
            "wis_h1_4": h14["wis"],
            "wis_h5_8": h58["wis"],
            "cov80_h1_4": h14["cov80"],
            "cov90_h1_4": h14["cov90"],
            "mase_h1_4": h14["mase"],
            "wape_h1_4": h14["wape"],
            "epi_recall_std": std_epi["episode_recall"],
            "epi_fa_per_yr_std": std_epi["false_alarms_per_year"],
            "epi_recall_covid_excl": cov_epi["episode_recall"],
            "epi_fa_per_yr_covid_excl": cov_epi["false_alarms_per_year"],
        })

    # 5. Phase 3 Browser-Ready Export Artifacts
    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    proto_commit = _git_short_head()

    replay_records: dict[str, list[dict[str, Any]]] = {}
    replay_regimes: dict[str, str] = {}
    for m_name in FEB2025_REPLAY_MODELS:
        if m_name in TABULAR_MODELS:
            # Prefer no_weather if present (matches dynamics-only comparison), else retrospective_zero
            for pref_reg in ("no_weather", "retrospective_zero"):
                if (m_name, pref_reg) in records_store:
                    replay_records[m_name] = records_store[(m_name, pref_reg)]
                    replay_regimes[m_name] = pref_reg
                    break
        elif (m_name, "holdout_delay_0") in records_store:
            replay_records[m_name] = records_store[(m_name, "holdout_delay_0")]
            replay_regimes[m_name] = "holdout_delay_0"

    replay_trace = build_feb2025_replay_trace(
        qc_le_holdout=ctx.qc_le_holdout,
        records_by_replay_model=replay_records,
        model_regimes=replay_regimes,
    )
    replay_path = output_dir / "feb2025_replay_trace.json"
    _save_json(replay_path, replay_trace)

    dep_win_for_snap = winner_selection["deployment_winner"]
    dep_snap_key = (dep_win_for_snap["model"], dep_win_for_snap["regime"])
    if dep_snap_key in snapshot_preds_by_entry:
        snapshot_preds_by_model[dep_win_for_snap["model"]] = snapshot_preds_by_entry[dep_snap_key]
        snapshot_regimes[dep_win_for_snap["model"]] = dep_win_for_snap["regime"]

    snapshot_payload = build_holdout_snapshot_2025w52(
        qc_le_holdout=ctx.qc_le_holdout,
        snapshot_preds_by_model=snapshot_preds_by_model,
        snapshot_regimes=snapshot_regimes,
        deployment_winner=winner_selection["deployment_winner"],
        data_cutoff=ctx.holdout_end,
        issued_at_utc=created_utc,
    )
    snapshot_path = output_dir / "holdout_snapshot_2025w52.json"
    _save_json(snapshot_path, snapshot_payload)

    scorecard: dict[str, Any] = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "created_at_utc": created_utc,
        "protocol_commit": proto_commit,
        "split_manifest_sha256": ctx.split_sha,
        "scope": "single_shot_holdout_2024_2025",
        "holdout_policy": "SINGLE_SHOT_ONLY_ZERO_HYPERPARAMETER_TUNING",
        "device": str(ctx.device) if ctx.device is not None else "cpu",
        "wall_minutes": round((time.time() - start_time) / 60.0, 3),
        "splits": {
            "pre_holdout_end": ctx.pre_holdout_end,
            "holdout_start": ctx.holdout_start,
            "holdout_end": ctx.holdout_end,
        },
        "horizons_primary": list(HORIZONS_PRIMARY),
        "horizons_secondary": list(HORIZONS_SECONDARY),
        "quantiles": list(QUANTILES),
        "naive_scale_mae_pre_holdout": ctx.naive_scale_mae,
        "locked_config": locked_cfg,
        "chronos2_contamination_audit": CHRONOS2_HOLDOUT_AUDIT_NOTE,
        "models_evaluated": active_models,
        "primary_delay0_leaderboard": leaderboard,
        "results": results_nested,
        "pairwise_comparisons_kulambo_tl_d0": pairwise_vs_kulambo_tl,
        "delay_sensitivity_comparisons": delay_sensitivity_comparisons,
        "winner_selection": winner_selection,
        "onnx_exports": onnx_exports,
        "artifacts": {
            "holdout_scorecard": "holdout_scorecard.json",
            "holdout_run_manifest": "holdout_run_manifest.json",
            "feb2025_replay_trace": replay_path.name,
            "holdout_snapshot_2025w52": snapshot_path.name,
            "kulambo_tl_holdout_attr_h1": (
                "kulambo_tl_holdout_attr_h1.json"
                if (output_dir / "kulambo_tl_holdout_attr_h1.json").is_file()
                else None
            ),
            "onnx_files": [x["onnx_filename"] for x in onnx_exports],
        },
    }
    scorecard_path = output_dir / "holdout_scorecard.json"
    _save_json(scorecard_path, scorecard)

    # Schema-valid RunManifest v1.0.0
    dep_win = winner_selection["deployment_winner"]
    dep_key = dep_win["entry_key"]
    dep_metrics = delay0_entries[dep_key]["metrics"]
    manifest_gate = (
        winner_selection["gate_vs_best_deployable_local"]
        if winner_selection.get("gate_vs_best_deployable_local") is not None
        else check_empirical_winner_gate(
            wis_candidate=float(dep_metrics["h1_4"]["wis"]),
            wis_best_baseline=float(dep_metrics["h1_4"]["wis"]),
            boot_result={"mean_diff": 0.0, "ci95_excludes_zero": False},
            cov80=float(dep_metrics["h1_4"]["cov80"]),
            cov90=float(dep_metrics["h1_4"]["cov90"]),
            false_alarms_candidate=_extract_fa_per_year(dep_metrics, "outbreak_standard_5yr"),
            false_alarms_baseline=_extract_fa_per_year(dep_metrics, "outbreak_standard_5yr"),
        )
    )
    selected_model_id = (
        f"kulambo_tl_{LOCKED_TIER}_{LOCKED_TRANSFER_MODE}_no_weather_L{LOCKED_CONTEXT_LENGTH}"
        if dep_win["model"] == "kulambo_tl"
        else f"{dep_win['model']}_{dep_win['regime']}"
    )

    manifest: dict[str, Any] = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": f"holdout_2024_2025_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "created_at_utc": created_utc,
        "protocol_commit": proto_commit,
        "split_manifest_sha256": ctx.split_sha,
        "scope": "single_shot_holdout_2024_2025",
        "selected_model": selected_model_id,
        "deployment_winner": dep_win,
        "best_deployable_local_baseline": winner_selection.get("best_deployable_local_baseline"),
        "best_overall_baseline": winner_selection.get("best_overall_baseline"),
        "best_overall_model": winner_selection.get("best_overall_model"),
        "is_retrospective_backtest": True,
        "horizons_primary": list(HORIZONS_PRIMARY),
        "quantiles": list(QUANTILES),
        "reporting_delay_weeks": 0,
        "era5_lag_days": 0,
        "metrics_summary": {
            "wis_h1_4": dep_metrics["h1_4"]["wis"],
            "wis_h5_8": dep_metrics["h5_8"]["wis"],
            "cov80_h1_4": dep_metrics["h1_4"]["cov80"],
            "cov90_h1_4": dep_metrics["h1_4"]["cov90"],
            "mase_h1_4": dep_metrics["h1_4"]["mase"],
            "wape_h1_4": dep_metrics["h1_4"]["wape"],
        },
        "winner_gate": manifest_gate,
        "winner_gate_vs_best_overall": winner_selection.get("gate_vs_best_overall"),
    }
    if candidate_key in delay0_entries:
        km = delay0_entries[candidate_key]["metrics"]
        manifest["kulambo_tl_metrics_summary"] = {
            "wis_h1_4": km["h1_4"]["wis"],
            "wis_h5_8": km["h5_8"]["wis"],
            "cov80_h1_4": km["h1_4"]["cov80"],
            "cov90_h1_4": km["h1_4"]["cov90"],
            "mase_h1_4": km["h1_4"]["mase"],
            "wape_h1_4": km["h1_4"]["wape"],
        }
    manifest_path = output_dir / "holdout_run_manifest.json"
    _save_json(manifest_path, manifest)

    log(
        f"Single-shot holdout complete in {(time.time() - start_time)/60.0:.2f} min. "
        f"Deployment winner: {dep_win['model']}@{dep_win['regime']}"
    )
    return scorecard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Strictly locked, checkpointed Single-Shot 2024-2025 Holdout Evaluation runner "
            "(zero hyperparameter tuning; frozen Phase 2 dev configuration)."
        )
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(ALL_HOLDOUT_MODELS),
        help=f"Comma-separated models from {','.join(ALL_HOLDOUT_MODELS)}.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/holdout_2024_2025"),
        help="Directory for holdout scorecards, manifest, replay trace, snapshot, and checkpoints.",
    )
    parser.add_argument(
        "--xlsx-path",
        type=Path,
        default=UPRI_NOAH_XLSX,
        help="Path to extracted UPRI-NOAH v1.1.0 workbook.",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=SPLIT_MANIFEST_PATH,
        help="Path to frozen data/manifests/split_manifest.json.",
    )
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--chronos-model-id", type=str, default="amazon/chronos-2")
    parser.add_argument("--chronos-device-map", type=str, default="auto")
    parser.add_argument("--n-bootstrap-resamples", type=int, default=BLOCK_BOOTSTRAP_RESAMPLES)
    parser.add_argument(
        "--export-onnx-seeds",
        type=str,
        default="all",
        choices=("all", "first", "none"),
        help="Export all 5 frozen Kulambo-TL seeds, only seed=42 ('first'), or skip ('none').",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from per-model/seed checkpoints under output_dir/checkpoints/ (default: True).",
    )
    parser.add_argument(
        "--skip-brgy-export",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Skip exporting raw 142-barangay ODC-ODbL tables into artifacts/ "
            "(locked default True per docs/LICENSING_MATRIX.md)."
        ),
    )
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if not args.skip_brgy_export:
        raise ValueError(
            "Exporting raw 142-barangay UPRI-NOAH tables into artifacts/ is disabled to comply "
            "with ODC-ODbL v1.0 (docs/LICENSING_MATRIX.md); generate descriptive barangay summaries "
            "locally via src/kulambo/data/qc_surveillance.py."
        )

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    run_single_shot_holdout(
        models=models,
        output_dir=args.output_dir,
        xlsx_path=args.xlsx_path,
        split_manifest_path=args.split_manifest,
        device_name=args.device,
        chronos_model_id=args.chronos_model_id,
        chronos_device_map=args.chronos_device_map,
        n_bootstrap_resamples=args.n_bootstrap_resamples,
        export_onnx_seeds=args.export_onnx_seeds,
        resume=args.resume,
        max_wall_minutes=args.max_wall_minutes,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
