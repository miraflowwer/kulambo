#!/usr/bin/env python3
"""Phase 2 dev ablation runner for Kulambo-TL & BiLSTMQuantile (train -> dev ONLY).

STRICT HOLDOUT ISOLATION: raises RuntimeError if ANY 2024 or 2025 row enters
pre-training, scaling, early stopping, fine-tuning, or dev evaluation.
Implements 3 checkpointed, disconnect-resumable stages inside a wall-clock guard:
- Stage 1: Capacity (`tiny/small/base`) & context (`L in {16, 26, 52}`) ladder (3 seeds)
- Stage 2: Controlled factorial transfer & architecture matrix (5 seeds)
- Stage 3: Reporting-delay sensitivity (all 4 regimes, 5 seeds + seed ensemble),
           paired circular block bootstrap vs SeasonalNaive52 / LightGBM / Chronos-2,
           ONNX opset-17 export & parity check, and Input x Gradient attribution.

Saves compact JSON summaries, per-config checkpoints under `checkpoints/`, and local
`.onnx` artifact. Zero auto-uploads.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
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
    UPRI_NOAH_XLSX,
)
from kulambo.data.feature_engineering import build_supervised_table, resolve_delay_regime
from kulambo.data.leakage_guard import FoldMedianImputer
from kulambo.experiments.run_phase1_baselines import (
    ALL_HORIZONS,
    DEFAULT_CASE_LAGS,
    DEFAULT_WEATHER_LAGS,
    _build_univariate_cache_for_delay,
    _collect_dev_origins_by_horizon,
    _compute_train_naive_scale_mae,
    _git_short_head,
    _round_metrics,
    _row_available_date_with_delay,
    assert_no_holdout_leakage,
    load_split_manifest,
)
from kulambo.models.baselines import Chronos2Wrapper, LightGBMQuantile
from kulambo.models.bilstm import BiLSTMConfig, build_bilstm_quantile, count_bilstm_params_analytic
from kulambo.models.evaluation import (
    aggregate_wis_by_origin,
    check_empirical_winner_gate,
    circular_block_bootstrap_diff,
    clip_and_sort_quantiles,
    evaluate_forecasts,
)
from kulambo.models.explainability import ATTRIBUTION_DISCLAIMER, compute_input_x_gradient
from kulambo.models.kulambo_tl import (
    HAS_TORCH,
    KulamboTLConfig,
    build_kulambo_tl,
    count_kulambo_tl_params_analytic,
    export_to_onnx_and_verify,
    require_torch,
    wis_pinball_loss,
)
from kulambo.models.transfer_data import (
    DEV_MAX_DATE,
    TransferWindowDataset,
    build_transfer_windows,
    filter_rows_strictly_causal,
    load_all_upri_noah_sheets,
)

STAGE1_SEEDS: tuple[int, ...] = (42, 101, 202)
STAGE2_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
ALL_TIERS: tuple[str, ...] = ("tiny", "small", "base")
CONTEXT_GRID: tuple[int, ...] = (16, 26, 52)
ALL_REGIMES: tuple[str, ...] = (
    "retrospective_zero",
    "min_realistic",
    "conservative_lgu",
    "no_weather",
)

DEFAULT_PRETRAIN_EPOCHS: int = 25
DEFAULT_FT_EPOCHS: int = 20
DEFAULT_QC_EPOCHS: int = 30
DEFAULT_BATCH_SIZE: int = 256
DEFAULT_FT_BATCH_SIZE: int = 128
DEFAULT_PATIENCE: int = 6

STAGE2_FACTORIAL_MATRIX: tuple[dict[str, str], ...] = (
    {"name": "kulambo_tl_qc_only", "arch": "kulambo_tl", "transfer": "qc_only", "regime": "retrospective_zero"},
    {"name": "kulambo_tl_qc_only_no_weather", "arch": "kulambo_tl", "transfer": "qc_only", "regime": "no_weather"},
    {"name": "kulambo_tl_ph17_to_qc", "arch": "kulambo_tl", "transfer": "ph17_to_qc", "regime": "retrospective_zero"},
    {"name": "kulambo_tl_ph17_ms_to_qc", "arch": "kulambo_tl", "transfer": "ph17_ms_to_qc", "regime": "retrospective_zero"},
    {"name": "kulambo_tl_ph17_ms_to_qc_no_weather", "arch": "kulambo_tl", "transfer": "ph17_ms_to_qc", "regime": "no_weather"},
    {"name": "bilstm_qc_only", "arch": "bilstm", "transfer": "qc_only", "regime": "retrospective_zero"},
    {"name": "bilstm_ph17_ms_to_qc", "arch": "bilstm", "transfer": "ph17_ms_to_qc", "regime": "retrospective_zero"},
)

_SUMMARY_KEYS: tuple[str, ...] = ("n_seeds", "dev_2021_2023", "dev_2022_2023_post_covid")


def _effective_train_cutoff(block_cutoff: str, surv_delay_weeks: int) -> str:
    """Return latest target_period_end observable at `block_cutoff` under surveillance delay."""
    if surv_delay_weeks < 0:
        raise ValueError(f"surv_delay_weeks must be >= 0, got {surv_delay_weeks}")
    if surv_delay_weeks > 0:
        return _row_available_date_with_delay(block_cutoff, -surv_delay_weeks)
    return block_cutoff


def _check_wall_budget(start_time: float, max_wall_minutes: float | None, label: str) -> None:
    if max_wall_minutes is None:
        return
    elapsed_min = (time.time() - start_time) / 60.0
    if elapsed_min > max_wall_minutes:
        raise TimeoutError(
            f"Wall-clock budget exceeded before {label}: {elapsed_min:.2f} min > {max_wall_minutes:.2f} min."
        )


def _split_temporal_early_stop(
    ds: TransferWindowDataset,
    val_weeks: int = 52,
) -> tuple[list[int], list[int]]:
    """Split training windows chronologically with last `val_weeks` strictly for early stopping."""
    n = len(ds)
    if n < 10:
        return list(range(n)), list(range(n))
    target_dates = [date.fromisoformat(m["target_period_ends"][-1]) for m in ds.meta]
    max_dt = max(target_dates)
    val_cutoff = max_dt - timedelta(days=7 * val_weeks)
    fit_idx = [i for i, dt in enumerate(target_dates) if dt <= val_cutoff]
    val_idx = [i for i, dt in enumerate(target_dates) if dt > val_cutoff]
    if len(fit_idx) < 32 or len(val_idx) < 8:
        ordered = sorted(range(n), key=lambda i: target_dates[i])
        split_at = max(1, min(n - 1, int(0.8 * n)))
        fit_idx = ordered[:split_at]
        val_idx = ordered[split_at:]
    return fit_idx, val_idx


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(_round_metrics(payload), indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _load_json_if_valid(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _checkpoint_path(output_dir: Path, stage: str, key: str) -> Path:
    safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
    return output_dir / "checkpoints" / f"{stage}_{safe_key}.json"


def _save_config_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    _save_json(path, payload)


def _load_config_checkpoint(
    path: Path,
    expected_meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    data = _load_json_if_valid(path)
    if data is None or "summary" not in data:
        return None
    if expected_meta is not None:
        meta = data.get("meta")
        if not isinstance(meta, dict):
            return None
        for k, v in expected_meta.items():
            if meta.get(k) != v:
                return None
    return data


def _entity_vocab_key(vocab: dict[str, int] | None) -> tuple[tuple[str, int], ...] | None:
    if vocab is None:
        return None
    return tuple(sorted((str(k), int(v)) for k, v in vocab.items()))


def _scaler_key(
    scaler: Any,
) -> tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]] | None:
    if scaler is None:
        return None
    means = tuple(sorted((str(k), float(v)) for k, v in scaler.means_.items()))
    stds = tuple(sorted((str(k), float(v)) for k, v in scaler.stds_.items()))
    return (means, stds)


def _release_memory() -> None:
    """Release Python garbage and unused CUDA cache so RAM/VRAM stay flat across configs."""
    gc.collect()
    if HAS_TORCH:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _drop_pretrain_cache_for_config(
    pretrain_cache: dict[tuple[str, str, int, str, str, int], Any],
    arch: str,
    tier: str,
    context_length: int,
    transfer_mode: str,
    regime_name: str,
) -> None:
    stale_keys = [
        k
        for k in pretrain_cache
        if k[:5] == (arch, tier, context_length, transfer_mode, regime_name)
    ]
    for k in stale_keys:
        del pretrain_cache[k]


def _make_logger(start_time: float, verbose: bool) -> Any:
    def _log(msg: str) -> None:
        if verbose:
            elapsed = (time.time() - start_time) / 60.0
            print(f"[phase2 {elapsed:5.2f}m] {msg}", flush=True)

    return _log


def _select_device(requested: str = "auto") -> Any:
    require_torch()
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


@dataclass
class _Phase2Context:
    device: Any
    split_sha: str
    train_end: str
    dev_start: str
    dev_end: str
    qc_le_dev: list[dict[str, Any]]
    reg_le_train: list[dict[str, Any]]
    ms_le_train: list[dict[str, Any]]
    naive_scale_mae: float
    base_eval_by_h: dict[int, list[dict[str, Any]]]
    dev_origins: list[str]
    pretrain_cache: dict[
        tuple[str, str, int, str, str, int],
        tuple[dict[str, Any], dict[str, int], Any, dict[str, Any]],
    ] = field(default_factory=dict)
    pretrain_ds_cache: dict[
        tuple[str, int, str, str],
        tuple[TransferWindowDataset, dict[str, Any], tuple[list[int], list[int]]],
    ] = field(default_factory=dict)
    qc_window_cache: dict[
        tuple[Any, ...],
        tuple[TransferWindowDataset, dict[str, Any], tuple[list[int], list[int]] | None],
    ] = field(default_factory=dict)


def _prepare_phase2_context(
    *,
    xlsx_path: Path,
    sheets: dict[str, list[dict[str, Any]]] | None,
    split_manifest_path: Path,
    device_name: str,
) -> _Phase2Context:
    require_torch()
    device = _select_device(device_name)
    split_manifest, split_sha = load_split_manifest(split_manifest_path)
    train_end = str(split_manifest["splits"]["train"]["period_end"])
    dev_start = str(split_manifest["splits"]["dev"]["period_start"])
    dev_end = str(split_manifest["splits"]["dev"]["period_end"])
    if dev_end > DEV_MAX_DATE:
        raise RuntimeError(f"HOLDOUT ISOLATION VIOLATION: split_manifest dev_end={dev_end!r} > {DEV_MAX_DATE!r}")

    raw_sheets = sheets if sheets is not None else load_all_upri_noah_sheets(xlsx_path)
    # Hard anti-leakage cutoff across ALL three sheets before anything runs.
    qc_le_dev, _ = filter_rows_strictly_causal(raw_sheets["qc"], dev_end, "p2_qc_dev", True)
    reg_le_dev, _ = filter_rows_strictly_causal(raw_sheets["regional"], dev_end, "p2_reg_dev", True)
    ms_le_dev, _ = filter_rows_strictly_causal(raw_sheets["multi_setting"], dev_end, "p2_ms_dev", True)
    reg_le_train, _ = filter_rows_strictly_causal(reg_le_dev, train_end, "p2_reg_train", True)
    ms_le_train, _ = filter_rows_strictly_causal(ms_le_dev, train_end, "p2_ms_train", True)

    qc_train = [r for r in qc_le_dev if str(r["period_end"]) <= train_end]
    naive_scale_mae = _compute_train_naive_scale_mae(qc_train, season_length=52)
    base_eval_by_h, dev_origins = _collect_dev_origins_by_horizon(qc_le_dev, dev_start, dev_end, ALL_HORIZONS)
    return _Phase2Context(
        device=device,
        split_sha=split_sha,
        train_end=train_end,
        dev_start=dev_start,
        dev_end=dev_end,
        qc_le_dev=qc_le_dev,
        reg_le_train=reg_le_train,
        ms_le_train=ms_le_train,
        naive_scale_mae=naive_scale_mae,
        base_eval_by_h=base_eval_by_h,
        dev_origins=dev_origins,
    )


def _build_model(
    arch: str,
    tier: str,
    in_channels: int,
    num_entities: int,
    dropout: float = 0.1,
    entity_dropout: float = 0.2,
) -> Any:
    if arch == "kulambo_tl":
        return build_kulambo_tl(
            KulamboTLConfig(
                tier=tier,
                in_channels=in_channels,
                horizon=len(ALL_HORIZONS),
                num_entities=max(2, num_entities),
                use_entity_embedding=True,
                entity_dropout=entity_dropout,
                dropout=dropout,
            )
        )
    if arch == "bilstm":
        return build_bilstm_quantile(
            BiLSTMConfig(
                in_channels=in_channels,
                horizon=len(ALL_HORIZONS),
                num_entities=max(2, num_entities),
                use_entity_embedding=True,
                entity_dropout=entity_dropout,
                dropout=dropout,
            )
        )
    raise ValueError(f"Unknown arch={arch!r}")


def _train_model_on_dataset(
    model: Any,
    ds: TransferWindowDataset,
    *,
    device: Any,
    seed: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_epochs: int = DEFAULT_QC_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    val_weeks: int = 52,
    precomputed_arrays: dict[str, Any] | None = None,
    precomputed_split: tuple[list[int], list[int]] | None = None,
) -> tuple[dict[str, Any], float, int]:
    """Train with strict last-52-week internal early stopping; never touches dev."""
    require_torch()
    import torch

    if len(ds) == 0:
        raise ValueError("Cannot train on an empty TransferWindowDataset.")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    arrays = precomputed_arrays if precomputed_arrays is not None else ds.to_numpy()
    fit_idx, val_idx = (
        precomputed_split
        if precomputed_split is not None
        else _split_temporal_early_stop(ds, val_weeks=val_weeks)
    )

    x_fit = torch.from_numpy(arrays["x_seq"][fit_idx]).to(device)
    y_fit = torch.from_numpy(arrays["y_target"][fit_idx]).to(device)
    e_fit = torch.from_numpy(arrays["entity_idx"][fit_idx]).to(device)

    x_val = torch.from_numpy(arrays["x_seq"][val_idx]).to(device)
    y_val = torch.from_numpy(arrays["y_target"][val_idx]).to(device)
    e_val = torch.from_numpy(arrays["entity_idx"][val_idx]).to(device)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))

    best_val = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    n_fit = x_fit.shape[0]
    bs = max(1, min(batch_size, n_fit))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_fit, generator=gen).to(device)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs]
            optimizer.zero_grad(set_to_none=True)
            q_pred = model(x_fit[idx], e_fit[idx])
            loss = wis_pinball_loss(y_fit[idx], q_pred, primary_weight=1.0, secondary_weight=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(wis_pinball_loss(y_val, model(x_val, e_val), 1.0, 0.25).item())
        if math.isfinite(val_loss) and val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return best_state, best_val, best_epoch


def _predict_dataset(
    model: Any,
    ds: TransferWindowDataset,
    device: Any,
    *,
    precomputed_arrays: dict[str, Any] | None = None,
) -> dict[str, list[list[float]]]:
    """Return `{forecast_origin: [[q05..q95] for h=1..8]}` with strict cone projection."""
    require_torch()
    import torch

    if len(ds) == 0:
        return {}
    arrays = precomputed_arrays if precomputed_arrays is not None else ds.to_numpy()
    x_t = torch.from_numpy(arrays["x_seq"]).to(device)
    e_t = torch.from_numpy(arrays["entity_idx"]).to(device)
    model.eval()
    with torch.no_grad():
        preds = model(x_t, e_t).detach().cpu().tolist()
    out: dict[str, list[list[float]]] = {}
    for meta_row, seq_q in zip(ds.meta, preds, strict=True):
        origin = str(meta_row["forecast_origin"])
        out[origin] = [clip_and_sort_quantiles(qr) for qr in seq_q]
    return out


def _build_pretrain_dataset(
    transfer_mode: str,
    context_length: int,
    regime_name: str,
    reg_le_train: list[dict[str, Any]],
    ms_le_train: list[dict[str, Any]],
    train_end: str,
) -> TransferWindowDataset:
    if transfer_mode == "ph17_to_qc":
        return build_transfer_windows(
            pool_mode="qc_plus_ph17",
            context_length=context_length,
            horizon=len(ALL_HORIZONS),
            cutoff_date=train_end,
            qc_rows=[],  # Stage-1 pre-training uses strictly non-NCR PH17 (no QC mixed in).
            regional_rows=reg_le_train,
            multi_setting_rows=[],
            regime_name=regime_name,
            include_ncr=False,
            enforce_dev_holdout=True,
        )
    if transfer_mode == "ph17_ms_to_qc":
        return build_transfer_windows(
            pool_mode="ph17_plus_multisetting",
            context_length=context_length,
            horizon=len(ALL_HORIZONS),
            cutoff_date=train_end,
            qc_rows=[],
            regional_rows=reg_le_train,
            multi_setting_rows=ms_le_train,
            regime_name=regime_name,
            include_ncr=False,
            enforce_dev_holdout=True,
        )
    raise ValueError(f"Transfer mode {transfer_mode!r} does not have Stage-1 pre-training.")


def _get_cached_pretrain_dataset(
    *,
    pretrain_ds_cache: dict[
        tuple[str, int, str, str],
        tuple[TransferWindowDataset, dict[str, Any], tuple[list[int], list[int]]],
    ],
    transfer_mode: str,
    context_length: int,
    regime_name: str,
    reg_le_train: list[dict[str, Any]],
    ms_le_train: list[dict[str, Any]],
    train_end: str,
) -> tuple[TransferWindowDataset, dict[str, Any], tuple[list[int], list[int]]]:
    key = (transfer_mode, context_length, regime_name, train_end)
    if key not in pretrain_ds_cache:
        pt_ds = _build_pretrain_dataset(
            transfer_mode=transfer_mode,
            context_length=context_length,
            regime_name=regime_name,
            reg_le_train=reg_le_train,
            ms_le_train=ms_le_train,
            train_end=train_end,
        )
        pt_arrays = pt_ds.to_numpy()
        pt_split = _split_temporal_early_stop(pt_ds, val_weeks=52)
        pretrain_ds_cache[key] = (pt_ds, pt_arrays, pt_split)
    return pretrain_ds_cache[key]


def _get_cached_qc_windows(
    *,
    qc_window_cache: dict[
        tuple[Any, ...],
        tuple[TransferWindowDataset, dict[str, Any], tuple[list[int], list[int]] | None],
    ],
    qc_le_dev: list[dict[str, Any]],
    context_length: int,
    regime_name: str,
    train_cutoff: str,
    block_origin_start: str,
    block_origin_end: str,
    active_vocab: dict[str, int] | None,
    active_scaler: Any,
    vocab_key: tuple[tuple[str, int], ...] | None,
    scaler_key: tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]] | None,
) -> tuple[
    TransferWindowDataset,
    dict[str, Any],
    tuple[list[int], list[int]],
    TransferWindowDataset,
    dict[str, Any],
]:
    tr_key = ("tr", context_length, regime_name, train_cutoff, vocab_key, scaler_key)
    if tr_key not in qc_window_cache:
        qc_tr = build_transfer_windows(
            pool_mode="qc_only",
            context_length=context_length,
            horizon=len(ALL_HORIZONS),
            cutoff_date=train_cutoff,
            qc_rows=qc_le_dev,
            regime_name=regime_name,
            enforce_dev_holdout=True,
            entity_vocab=active_vocab,
            scaler=active_scaler,
            scaler_cutoff_date=train_cutoff,
        )
        tr_arrays = qc_tr.to_numpy()
        tr_split = _split_temporal_early_stop(qc_tr, val_weeks=52)
        qc_window_cache[tr_key] = (qc_tr, tr_arrays, tr_split)
    qc_tr, tr_arrays, tr_split = qc_window_cache[tr_key]
    assert tr_split is not None

    ev_key = (
        "ev",
        context_length,
        regime_name,
        train_cutoff,
        block_origin_start,
        block_origin_end,
        vocab_key,
        scaler_key,
    )
    if ev_key not in qc_window_cache:
        qc_ev = build_transfer_windows(
            pool_mode="qc_only",
            context_length=context_length,
            horizon=len(ALL_HORIZONS),
            cutoff_date=DEV_MAX_DATE,
            qc_rows=qc_le_dev,
            regime_name=regime_name,
            enforce_dev_holdout=True,
            entity_vocab=active_vocab if active_vocab is not None else qc_tr.entity_vocab,
            scaler=active_scaler if active_scaler is not None else qc_tr.scaler,
            scaler_cutoff_date=train_cutoff,
            origin_start=block_origin_start,
            origin_end=block_origin_end,
            max_target_date=DEV_MAX_DATE,
            require_full_target_span=False,
        )
        ev_arrays = qc_ev.to_numpy()
        qc_window_cache[ev_key] = (qc_ev, ev_arrays, None)
    qc_ev, ev_arrays, _ = qc_window_cache[ev_key]
    return qc_tr, tr_arrays, tr_split, qc_ev, ev_arrays


def _records_from_origin_preds(
    base_eval_by_h: dict[int, list[dict[str, Any]]],
    preds_by_origin: dict[str, list[list[float]]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for h in ALL_HORIZONS:
        for row in base_eval_by_h[h]:
            origin = str(row["forecast_origin"])
            seq_q = preds_by_origin.get(origin)
            if seq_q is None:
                raise RuntimeError(f"Missing prediction for origin={origin!r} at h={h}")
            records.append({
                "forecast_origin": origin,
                "origin_yr": int(row["origin_yr"]),
                "origin_wn": int(row["origin_wn"]),
                "target_period_end": str(row["target_period_end"]),
                "target_yr": int(row["target_yr"]),
                "target_wn": int(row["target_wn"]),
                "horizon": int(h),
                "y": float(row["y"]),
                "q_pred": clip_and_sort_quantiles(seq_q[h - 1]),
            })
    return records


def _average_seed_records(seed_records_list: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Average predicted quantile vectors across seeds (preserves non-negative non-crossing)."""
    if not seed_records_list:
        return []
    n_seeds = len(seed_records_list)
    by_key: dict[tuple[str, int], list[list[float]]] = {}
    meta_map: dict[tuple[str, int], dict[str, Any]] = {}
    for recs in seed_records_list:
        for r in recs:
            key = (str(r["forecast_origin"]), int(r["horizon"]))
            by_key.setdefault(key, []).append(r["q_pred"])
            meta_map[key] = r
    out: list[dict[str, Any]] = []
    for key in sorted(by_key.keys()):
        q_mat = by_key[key]
        if len(q_mat) != n_seeds:
            raise RuntimeError(f"Seed count mismatch at {key}: got {len(q_mat)}, expected {n_seeds}")
        q_avg = [sum(row[j] for row in q_mat) / n_seeds for j in range(len(QUANTILES))]
        rec = dict(meta_map[key])
        rec["q_pred"] = clip_and_sort_quantiles(q_avg)
        out.append(rec)
    return out


def _eval_slice_metrics(
    records: list[dict[str, Any]],
    naive_scale_mae: float,
    min_target_year: int | None = None,
) -> dict[str, Any]:
    def _sub(hs: tuple[int, ...]) -> list[dict[str, Any]]:
        hset = set(hs)
        out = [r for r in records if int(r["horizon"]) in hset]
        if min_target_year is not None:
            out = [r for r in out if int(r["target_yr"]) >= min_target_year]
        return out

    prim = _sub(HORIZONS_PRIMARY)
    sec = _sub(HORIZONS_SECONDARY)
    p_ev = evaluate_forecasts(
        y_true=[float(r["y"]) for r in prim],
        q_preds=[r["q_pred"] for r in prim],
        horizons=[int(r["horizon"]) for r in prim],
        naive_scale_mae=naive_scale_mae,
    )
    s_ev = evaluate_forecasts(
        y_true=[float(r["y"]) for r in sec],
        q_preds=[r["q_pred"] for r in sec],
        horizons=[int(r["horizon"]) for r in sec],
        naive_scale_mae=naive_scale_mae,
    )
    # Strip per-obs WIS lists to keep scorecard JSON compact.
    p_compact = {k: v for k, v in p_ev.items() if k != "wis_per_obs"}
    s_compact = {k: v for k, v in s_ev.items() if k != "wis_per_obs"}
    return {"h1_4": p_compact, "h5_8": s_compact}


def _bootstrap_vs_comparator(
    cand_records: list[dict[str, Any]],
    comp_records: list[dict[str, Any]],
    min_target_year: int | None = None,
    n_resamples: int = BLOCK_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    hset = set(HORIZONS_PRIMARY)
    c_prim = [
        r for r in cand_records
        if int(r["horizon"]) in hset and (min_target_year is None or int(r["target_yr"]) >= min_target_year)
    ]
    b_prim = [
        r for r in comp_records
        if int(r["horizon"]) in hset and (min_target_year is None or int(r["target_yr"]) >= min_target_year)
    ]
    c_wis = evaluate_forecasts([float(r["y"]) for r in c_prim], [r["q_pred"] for r in c_prim])["wis_per_obs"]
    b_wis = evaluate_forecasts([float(r["y"]) for r in b_prim], [r["q_pred"] for r in b_prim])["wis_per_obs"]
    b_map = {
        (str(r["forecast_origin"]), int(r["horizon"])): w
        for r, w in zip(b_prim, b_wis, strict=True)
    }
    origins: list[str] = []
    m_scores: list[float] = []
    b_scores: list[float] = []
    for r, w in zip(c_prim, c_wis, strict=True):
        key = (str(r["forecast_origin"]), int(r["horizon"]))
        if key in b_map:
            origins.append(key[0])
            m_scores.append(w)
            b_scores.append(b_map[key])
    _, o_m = aggregate_wis_by_origin(origins, m_scores)
    _, o_b = aggregate_wis_by_origin(origins, b_scores)
    return circular_block_bootstrap_diff(
        o_m,
        o_b,
        block_length=BLOCK_BOOTSTRAP_LENGTH,
        n_resamples=n_resamples,
        seed=42,
    )


def _summarize_multi_seed(
    seed_records_list: list[list[dict[str, Any]]],
    naive_scale_mae: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_seed_2123 = [_eval_slice_metrics(recs, naive_scale_mae, None) for recs in seed_records_list]
    per_seed_2223 = [_eval_slice_metrics(recs, naive_scale_mae, 2022) for recs in seed_records_list]
    ensemble_records = _average_seed_records(seed_records_list)
    ens_2123 = _eval_slice_metrics(ensemble_records, naive_scale_mae, None)
    ens_2223 = _eval_slice_metrics(ensemble_records, naive_scale_mae, 2022)

    def _agg(slice_list: list[dict[str, Any]]) -> dict[str, Any]:
        wis14 = [s["h1_4"]["wis"] for s in slice_list]
        wis58 = [s["h5_8"]["wis"] for s in slice_list]
        cov80 = [s["h1_4"]["cov80"] for s in slice_list]
        cov90 = [s["h1_4"]["cov90"] for s in slice_list]
        mase14 = [s["h1_4"]["mase"] for s in slice_list if s["h1_4"]["mase"] is not None]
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

    summary = {
        "n_seeds": len(seed_records_list),
        "dev_2021_2023": {"seed_stats": _agg(per_seed_2123), "ensemble": ens_2123},
        "dev_2022_2023_post_covid": {"seed_stats": _agg(per_seed_2223), "ensemble": ens_2223},
    }
    return summary, ensemble_records


def _run_one_seed_config(
    *,
    arch: str,
    tier: str,
    context_length: int,
    transfer_mode: str,
    regime_name: str,
    seed: int,
    ctx: _Phase2Context,
    refit_every: int,
    pretrain_epochs: int,
    ft_epochs: int,
    qc_epochs: int,
    batch_size: int,
    ft_batch_size: int,
    patience: int,
    collect_eval_ds: bool = False,
) -> tuple[list[dict[str, Any]], Any, TransferWindowDataset | None, dict[str, Any]]:
    """Run strictly causal quarterly expanding training/fine-tuning for one (config, seed)."""
    require_torch()
    surv_delay, _, no_wx = resolve_delay_regime(regime_name=regime_name)
    in_channels = 4 if no_wx else 12
    pretrain_state: dict[str, Any] | None = None
    active_vocab: dict[str, int] | None = None
    active_scaler: Any = None
    pretrain_info: dict[str, Any] = {}

    if transfer_mode != "qc_only":
        cache_key = (arch, tier, context_length, transfer_mode, regime_name, seed)
        if cache_key not in ctx.pretrain_cache:
            pt_ds, pt_arrays, pt_split = _get_cached_pretrain_dataset(
                pretrain_ds_cache=ctx.pretrain_ds_cache,
                transfer_mode=transfer_mode,
                context_length=context_length,
                regime_name=regime_name,
                reg_le_train=ctx.reg_le_train,
                ms_le_train=ctx.ms_le_train,
                train_end=ctx.train_end,
            )
            pt_model = _build_model(arch, tier, in_channels, len(pt_ds.entity_vocab))
            pt_state, pt_val, pt_ep = _train_model_on_dataset(
                pt_model,
                pt_ds,
                device=ctx.device,
                seed=seed,
                lr=1e-3,
                batch_size=batch_size,
                max_epochs=pretrain_epochs,
                patience=patience,
                precomputed_arrays=pt_arrays,
                precomputed_split=pt_split,
            )
            pt_info = {
                "pretrain_windows": len(pt_ds),
                "pretrain_entities": len(pt_ds.entity_vocab) - 1,
                "pretrain_val_wis": round(pt_val, 5),
                "pretrain_best_epoch": pt_ep,
            }
            ctx.pretrain_cache[cache_key] = (pt_state, pt_ds.entity_vocab, pt_ds.scaler, pt_info)
        pretrain_state, active_vocab, active_scaler, pretrain_info = ctx.pretrain_cache[cache_key]

    vocab_key = _entity_vocab_key(active_vocab)
    scaler_key = _scaler_key(active_scaler)
    preds_by_origin: dict[str, list[list[float]]] = {}
    last_model: Any = None
    all_eval_chunks: list[TransferWindowDataset] = []
    block_size = max(1, int(refit_every))

    for i0 in range(0, len(ctx.dev_origins), block_size):
        block_origins = ctx.dev_origins[i0 : i0 + block_size]
        block_cutoff = block_origins[0]
        train_cutoff = _effective_train_cutoff(block_cutoff, surv_delay)

        qc_tr, tr_arrays, tr_split, qc_ev, ev_arrays = _get_cached_qc_windows(
            qc_window_cache=ctx.qc_window_cache,
            qc_le_dev=ctx.qc_le_dev,
            context_length=context_length,
            regime_name=regime_name,
            train_cutoff=train_cutoff,
            block_origin_start=block_origins[0],
            block_origin_end=block_origins[-1],
            active_vocab=active_vocab,
            active_scaler=active_scaler,
            vocab_key=vocab_key,
            scaler_key=scaler_key,
        )
        num_ent = len(active_vocab) if active_vocab is not None else len(qc_tr.entity_vocab)
        model = _build_model(arch, tier, in_channels, num_ent)
        if pretrain_state is not None:
            model.load_state_dict({k: v.to(ctx.device) for k, v in pretrain_state.items()})
            _train_model_on_dataset(
                model,
                qc_tr,
                device=ctx.device,
                seed=seed + i0,
                lr=3e-4,
                batch_size=ft_batch_size,
                max_epochs=ft_epochs,
                patience=patience,
                precomputed_arrays=tr_arrays,
                precomputed_split=tr_split,
            )
        else:
            _train_model_on_dataset(
                model,
                qc_tr,
                device=ctx.device,
                seed=seed + i0,
                lr=1e-3,
                batch_size=ft_batch_size,
                max_epochs=qc_epochs,
                patience=patience,
                precomputed_arrays=tr_arrays,
                precomputed_split=tr_split,
            )

        block_preds = _predict_dataset(model, qc_ev, ctx.device, precomputed_arrays=ev_arrays)
        preds_by_origin.update(block_preds)
        last_model = model
        if collect_eval_ds:
            all_eval_chunks.append(qc_ev)

    records = _records_from_origin_preds(ctx.base_eval_by_h, preds_by_origin)
    merged_eval: TransferWindowDataset | None = None
    if collect_eval_ds and all_eval_chunks:
        merged_eval = all_eval_chunks[0]
        if len(all_eval_chunks) > 1:
            merged_eval = TransferWindowDataset(
                x_seq=[r for ch in all_eval_chunks for r in ch.x_seq],
                y_target=[r for ch in all_eval_chunks for r in ch.y_target],
                entity_idx=[r for ch in all_eval_chunks for r in ch.entity_idx],
                meta=[r for ch in all_eval_chunks for r in ch.meta],
                feature_names=merged_eval.feature_names,
                entity_vocab=merged_eval.entity_vocab,
                scaler=merged_eval.scaler,
                pool_mode=merged_eval.pool_mode,
                context_length=merged_eval.context_length,
                horizon=merged_eval.horizon,
                regime_name=merged_eval.regime_name,
                cutoff_date=merged_eval.cutoff_date,
            )
    return records, last_model, merged_eval, pretrain_info


def _collect_phase1_comparator_records(
    *,
    regime_name: str,
    qc_le_dev: list[dict[str, Any]],
    base_eval_by_h: dict[int, list[dict[str, Any]]],
    dev_origins: list[str],
    include_lightgbm: bool = True,
    include_chronos2: bool = False,
    chronos_wrapper: Chronos2Wrapper | None = None,
    tree_refit_every: int = 13,
) -> dict[str, list[dict[str, Any]] | None]:
    """Compute matched-origin Phase 1 comparator records for paired bootstrap."""
    surv_delay, _, no_wx = resolve_delay_regime(regime_name=regime_name)
    out: dict[str, list[dict[str, Any]] | None] = {}

    # SeasonalNaive52 (pure stdlib, always available)
    sn_cache = _build_univariate_cache_for_delay(
        "seasonal_naive", qc_le_dev, dev_origins, max(ALL_HORIZONS), surv_delay
    )
    out["seasonal_naive"] = [
        {
            "forecast_origin": str(row["forecast_origin"]),
            "target_yr": int(row["target_yr"]),
            "horizon": int(h),
            "y": float(row["y"]),
            "q_pred": clip_and_sort_quantiles(sn_cache[str(row["forecast_origin"])][h + surv_delay - 1]),
        }
        for h in HORIZONS_PRIMARY
        for row in base_eval_by_h[h]
    ]

    # Optional LightGBM comparator
    if include_lightgbm:
        try:
            import lightgbm as _lgb  # noqa: F401

            lgb_records: list[dict[str, Any]] = []
            meta_cols = {
                "entity_id", "forecast_origin", "origin_yr", "origin_wn",
                "target_period_end", "target_yr", "target_wn", "horizon", "y",
            }
            step = max(1, int(tree_refit_every))
            for h in HORIZONS_PRIMARY:
                full_tbl = build_supervised_table(
                    series_rows=qc_le_dev,
                    horizon=h,
                    case_lags=DEFAULT_CASE_LAGS,
                    weather_lags=() if no_wx else DEFAULT_WEATHER_LAGS,
                    weather_cols=() if no_wx else QC_PRIMARY_WEATHER_COLUMNS,
                    regime_name=regime_name,
                )
                assert_no_holdout_leakage(full_tbl, max_allowed_date=DEV_MAX_DATE, label=f"p2_lgb_h{h}")
                feat_cols = [c for c in full_tbl[0].keys() if c not in meta_cols]
                ev_map = {str(r["forecast_origin"]): r for r in full_tbl}
                ev_rows = [ev_map[str(b["forecast_origin"])] for b in base_eval_by_h[h]]
                for i0 in range(0, len(ev_rows), step):
                    block = ev_rows[i0 : i0 + step]
                    origin0 = str(block[0]["forecast_origin"])
                    train_rows = [
                        r for r in full_tbl
                        if _row_available_date_with_delay(str(r["target_period_end"]), surv_delay) <= origin0
                    ]
                    imp = FoldMedianImputer().fit(train_rows, feat_cols)
                    x_tr = [[float(r[c]) for c in feat_cols] for r in imp.transform(train_rows, feat_cols)]
                    y_tr = [float(r["y"]) for r in train_rows]
                    x_ev = [[float(r[c]) for c in feat_cols] for r in imp.transform(block, feat_cols)]
                    mdl = LightGBMQuantile().fit(x_tr, y_tr)
                    q_mat = mdl.predict_quantiles(x_ev)
                    for row, qp in zip(block, q_mat, strict=True):
                        lgb_records.append({
                            "forecast_origin": str(row["forecast_origin"]),
                            "target_yr": int(row["target_yr"]),
                            "horizon": int(h),
                            "y": float(row["y"]),
                            "q_pred": clip_and_sort_quantiles(qp),
                        })
            out["lightgbm"] = lgb_records
        except ImportError:
            out["lightgbm"] = None
    else:
        out["lightgbm"] = None

    # Optional Chronos-2 comparator
    if include_chronos2 and chronos_wrapper is not None:
        ch_cache = _build_univariate_cache_for_delay(
            "chronos2",
            qc_le_dev,
            dev_origins,
            max(ALL_HORIZONS),
            surv_delay,
            chronos_wrapper=chronos_wrapper,
        )
        out["chronos2"] = [
            {
                "forecast_origin": str(row["forecast_origin"]),
                "target_yr": int(row["target_yr"]),
                "horizon": int(h),
                "y": float(row["y"]),
                "q_pred": clip_and_sort_quantiles(ch_cache[str(row["forecast_origin"])][h + surv_delay - 1]),
            }
            for h in HORIZONS_PRIMARY
            for row in base_eval_by_h[h]
        ]
    else:
        out["chronos2"] = None
    return out


def run_phase2_stage1(
    *,
    output_dir: Path,
    xlsx_path: Path = UPRI_NOAH_XLSX,
    sheets: dict[str, list[dict[str, Any]]] | None = None,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    device_name: str = "auto",
    stage1_seeds: tuple[int, ...] = STAGE1_SEEDS,
    refit_every: int = 13,
    pretrain_epochs: int = DEFAULT_PRETRAIN_EPOCHS,
    ft_epochs: int = DEFAULT_FT_EPOCHS,
    qc_epochs: int = DEFAULT_QC_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    ft_batch_size: int = DEFAULT_FT_BATCH_SIZE,
    patience: int = DEFAULT_PATIENCE,
    max_wall_minutes: float | None = 30.0,
    resume: bool = True,
    verbose: bool = True,
    _ctx: _Phase2Context | None = None,
    _start_time: float | None = None,
) -> dict[str, Any]:
    """Run Stage 1 (capacity & context ladder) with per-config checkpoint resume."""
    start_time = time.time() if _start_time is None else _start_time
    log = _make_logger(start_time, verbose)
    output_dir.mkdir(parents=True, exist_ok=True)
    stage1_path = output_dir / "stage1_ladder.json"
    split_sha = _ctx.split_sha if _ctx is not None else load_split_manifest(split_manifest_path)[1]
    seeds_list = list(stage1_seeds)

    if resume:
        cached = _load_json_if_valid(stage1_path)
        if (
            cached is not None
            and cached.get("split_manifest_sha256") == split_sha
            and cached.get("seeds") == seeds_list
            and "winning_tier" in cached
            and "winning_context_length" in cached
        ):
            log(
                f"S1 resumed from {stage1_path.name} "
                f"(tier={cached['winning_tier']}, L*={cached['winning_context_length']})"
            )
            return cached

    ctx = _ctx
    _check_wall_budget(start_time, max_wall_minutes, "stage1")
    stage1_capacity: dict[str, Any] = {}
    for tier in ALL_TIERS:
        ckpt_path = _checkpoint_path(output_dir, "stage1", f"cap_{tier}_L26")
        expected_meta = {
            "arch": "kulambo_tl",
            "tier": tier,
            "context_length": 26,
            "transfer_mode": "qc_only",
            "regime_name": "retrospective_zero",
            "seeds": seeds_list,
            "split_manifest_sha256": split_sha,
        }
        ckpt = _load_config_checkpoint(ckpt_path, expected_meta) if resume else None
        if ckpt is not None:
            summary = ckpt["summary"]
            log(
                f"S1 tier={tier} L=26 [resumed] "
                f"WIS(1-4)={summary['dev_2021_2023']['seed_stats']['wis_h1_4_mean']:.3f}"
                f"+-{summary['dev_2021_2023']['seed_stats']['wis_h1_4_sd']:.3f}"
            )
        else:
            if ctx is None:
                ctx = _prepare_phase2_context(
                    xlsx_path=xlsx_path,
                    sheets=sheets,
                    split_manifest_path=split_manifest_path,
                    device_name=device_name,
                )
            _check_wall_budget(start_time, max_wall_minutes, f"stage1_{tier}_L26")
            seed_recs = []
            for s in stage1_seeds:
                recs, _, _, _ = _run_one_seed_config(
                    arch="kulambo_tl",
                    tier=tier,
                    context_length=26,
                    transfer_mode="qc_only",
                    regime_name="retrospective_zero",
                    seed=s,
                    ctx=ctx,
                    refit_every=refit_every,
                    pretrain_epochs=pretrain_epochs,
                    ft_epochs=ft_epochs,
                    qc_epochs=qc_epochs,
                    batch_size=batch_size,
                    ft_batch_size=ft_batch_size,
                    patience=patience,
                )
                seed_recs.append(recs)
            summary, _ = _summarize_multi_seed(seed_recs, ctx.naive_scale_mae)
            summary["params_analytic_c12"] = count_kulambo_tl_params_analytic(tier, in_channels=12, num_entities=2)
            _save_config_checkpoint(
                ckpt_path,
                {
                    "stage": "stage1",
                    "config_name": f"cap_{tier}_L26",
                    "meta": expected_meta,
                    "summary": summary,
                },
            )
            del seed_recs
            _release_memory()
            log(
                f"S1 tier={tier} L=26 WIS(1-4)={summary['dev_2021_2023']['seed_stats']['wis_h1_4_mean']:.3f}"
                f"+-{summary['dev_2021_2023']['seed_stats']['wis_h1_4_sd']:.3f}"
            )
        stage1_capacity[tier] = summary

    best_tier = min(
        ALL_TIERS,
        key=lambda t: stage1_capacity[t]["dev_2021_2023"]["seed_stats"]["wis_h1_4_mean"],
    )

    stage1_context: dict[str, Any] = {"26": stage1_capacity[best_tier]}
    for ctx_len in CONTEXT_GRID:
        if ctx_len == 26:
            continue
        ckpt_path = _checkpoint_path(output_dir, "stage1", f"ctx_{best_tier}_L{ctx_len}")
        expected_meta = {
            "arch": "kulambo_tl",
            "tier": best_tier,
            "context_length": ctx_len,
            "transfer_mode": "qc_only",
            "regime_name": "retrospective_zero",
            "seeds": seeds_list,
            "split_manifest_sha256": split_sha,
        }
        ckpt = _load_config_checkpoint(ckpt_path, expected_meta) if resume else None
        if ckpt is not None:
            summary = ckpt["summary"]
            log(
                f"S1 tier={best_tier} L={ctx_len} [resumed] "
                f"WIS(1-4)={summary['dev_2021_2023']['seed_stats']['wis_h1_4_mean']:.3f}"
                f"+-{summary['dev_2021_2023']['seed_stats']['wis_h1_4_sd']:.3f}"
            )
        else:
            if ctx is None:
                ctx = _prepare_phase2_context(
                    xlsx_path=xlsx_path,
                    sheets=sheets,
                    split_manifest_path=split_manifest_path,
                    device_name=device_name,
                )
            _check_wall_budget(start_time, max_wall_minutes, f"stage1_{best_tier}_L{ctx_len}")
            seed_recs = []
            for s in stage1_seeds:
                recs, _, _, _ = _run_one_seed_config(
                    arch="kulambo_tl",
                    tier=best_tier,
                    context_length=ctx_len,
                    transfer_mode="qc_only",
                    regime_name="retrospective_zero",
                    seed=s,
                    ctx=ctx,
                    refit_every=refit_every,
                    pretrain_epochs=pretrain_epochs,
                    ft_epochs=ft_epochs,
                    qc_epochs=qc_epochs,
                    batch_size=batch_size,
                    ft_batch_size=ft_batch_size,
                    patience=patience,
                )
                seed_recs.append(recs)
            summary, _ = _summarize_multi_seed(seed_recs, ctx.naive_scale_mae)
            _save_config_checkpoint(
                ckpt_path,
                {
                    "stage": "stage1",
                    "config_name": f"ctx_{best_tier}_L{ctx_len}",
                    "meta": expected_meta,
                    "summary": summary,
                },
            )
            del seed_recs
            _release_memory()
            log(
                f"S1 tier={best_tier} L={ctx_len} WIS(1-4)={summary['dev_2021_2023']['seed_stats']['wis_h1_4_mean']:.3f}"
                f"+-{summary['dev_2021_2023']['seed_stats']['wis_h1_4_sd']:.3f}"
            )
        stage1_context[str(ctx_len)] = summary

    best_context_length = int(
        min(
            CONTEXT_GRID,
            key=lambda l_val: stage1_context[str(l_val)]["dev_2021_2023"]["seed_stats"]["wis_h1_4_mean"],
        )
    )
    stage1_payload = {
        "stage": "stage1_capacity_and_context_ladder",
        "split_manifest_sha256": split_sha,
        "seeds": seeds_list,
        "capacity_at_L26": stage1_capacity,
        "winning_tier": best_tier,
        "context_at_winning_tier": stage1_context,
        "winning_context_length": best_context_length,
    }
    _save_json(stage1_path, stage1_payload)
    log(f"S1 complete -> winning tier={best_tier}, L*={best_context_length}")
    return stage1_payload


def run_phase2_stage2(
    *,
    output_dir: Path,
    stage1_payload: dict[str, Any] | None = None,
    xlsx_path: Path = UPRI_NOAH_XLSX,
    sheets: dict[str, list[dict[str, Any]]] | None = None,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    device_name: str = "auto",
    stage2_seeds: tuple[int, ...] = STAGE2_SEEDS,
    refit_every: int = 13,
    pretrain_epochs: int = DEFAULT_PRETRAIN_EPOCHS,
    ft_epochs: int = DEFAULT_FT_EPOCHS,
    qc_epochs: int = DEFAULT_QC_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    ft_batch_size: int = DEFAULT_FT_BATCH_SIZE,
    patience: int = DEFAULT_PATIENCE,
    max_wall_minutes: float | None = 30.0,
    resume: bool = True,
    verbose: bool = True,
    _ctx: _Phase2Context | None = None,
    _start_time: float | None = None,
) -> dict[str, Any]:
    """Run Stage 2 (7-config factorial matrix) with per-config checkpoints & resume."""
    start_time = time.time() if _start_time is None else _start_time
    log = _make_logger(start_time, verbose)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_sha = _ctx.split_sha if _ctx is not None else load_split_manifest(split_manifest_path)[1]
    seeds_list = list(stage2_seeds)

    if stage1_payload is None:
        s1_loaded = _load_json_if_valid(output_dir / "stage1_ladder.json")
        if s1_loaded is None:
            raise FileNotFoundError(
                f"Missing {output_dir / 'stage1_ladder.json'}; run Stage 1 before Stage 2."
            )
        stage1_payload = s1_loaded
    best_tier = str(stage1_payload["winning_tier"])
    best_context_length = int(stage1_payload["winning_context_length"])

    stage2_path = output_dir / "stage2_factorial.json"
    expected_names = {e["name"] for e in STAGE2_FACTORIAL_MATRIX}
    if resume:
        cached = _load_json_if_valid(stage2_path)
        if (
            cached is not None
            and cached.get("split_manifest_sha256") == split_sha
            and cached.get("seeds") == seeds_list
            and cached.get("tier") == best_tier
            and cached.get("context_length") == best_context_length
            and set(cached.get("models", {}).keys()) == expected_names
        ):
            log(
                f"S2 resumed from {stage2_path.name} "
                f"(winner={cached['winning_kulambo_tl_variant']})"
            )
            return cached

    ctx = _ctx
    _check_wall_budget(start_time, max_wall_minutes, "stage2")
    stage2_results: dict[str, Any] = {}
    for entry in STAGE2_FACTORIAL_MATRIX:
        name = entry["name"]
        arch = entry["arch"]
        transfer = entry["transfer"]
        regime = entry["regime"]
        ckpt_path = _checkpoint_path(output_dir, "stage2", name)
        expected_meta = {
            "arch": arch,
            "tier": best_tier,
            "context_length": best_context_length,
            "transfer_mode": transfer,
            "regime_name": regime,
            "seeds": seeds_list,
            "split_manifest_sha256": split_sha,
        }
        ckpt = _load_config_checkpoint(ckpt_path, expected_meta) if resume else None
        if ckpt is not None and "ensemble_records" in ckpt:
            summary = ckpt["summary"]
            log(
                f"S2 {name} [resumed] WIS(1-4)={summary['dev_2021_2023']['seed_stats']['wis_h1_4_mean']:.3f}"
                f"+-{summary['dev_2021_2023']['seed_stats']['wis_h1_4_sd']:.3f}"
                f" ens={summary['dev_2021_2023']['ensemble']['h1_4']['wis']:.3f}"
            )
        else:
            if ctx is None:
                ctx = _prepare_phase2_context(
                    xlsx_path=xlsx_path,
                    sheets=sheets,
                    split_manifest_path=split_manifest_path,
                    device_name=device_name,
                )
            _check_wall_budget(start_time, max_wall_minutes, f"stage2_{name}")
            seed_recs = []
            pt_meta: dict[str, Any] = {}
            for s in stage2_seeds:
                recs, _, _, pinfo = _run_one_seed_config(
                    arch=arch,
                    tier=best_tier,
                    context_length=best_context_length,
                    transfer_mode=transfer,
                    regime_name=regime,
                    seed=s,
                    ctx=ctx,
                    refit_every=refit_every,
                    pretrain_epochs=pretrain_epochs,
                    ft_epochs=ft_epochs,
                    qc_epochs=qc_epochs,
                    batch_size=batch_size,
                    ft_batch_size=ft_batch_size,
                    patience=patience,
                )
                seed_recs.append(recs)
                if pinfo:
                    pt_meta = pinfo
            summary, ens_records = _summarize_multi_seed(seed_recs, ctx.naive_scale_mae)
            summary["config"] = dict(entry, tier=best_tier, context_length=best_context_length)
            summary["pretrain_info"] = pt_meta
            in_ch = 4 if regime == "no_weather" else 12
            n_ent_est = (pt_meta.get("pretrain_entities", 0) + 1) if transfer != "qc_only" else 2
            summary["params_analytic"] = (
                count_kulambo_tl_params_analytic(best_tier, in_channels=in_ch, num_entities=max(2, n_ent_est))
                if arch == "kulambo_tl"
                else count_bilstm_params_analytic(in_channels=in_ch, num_entities=max(2, n_ent_est))
            )
            _save_config_checkpoint(
                ckpt_path,
                {
                    "stage": "stage2",
                    "config_name": name,
                    "meta": expected_meta,
                    "summary": summary,
                    "ensemble_records": ens_records,
                },
            )
            _drop_pretrain_cache_for_config(
                ctx.pretrain_cache, arch, best_tier, best_context_length, transfer, regime
            )
            del seed_recs, ens_records
            _release_memory()
            log(
                f"S2 {name} WIS(1-4)={summary['dev_2021_2023']['seed_stats']['wis_h1_4_mean']:.3f}"
                f"+-{summary['dev_2021_2023']['seed_stats']['wis_h1_4_sd']:.3f}"
                f" ens={summary['dev_2021_2023']['ensemble']['h1_4']['wis']:.3f}"
            )
        stage2_results[name] = summary

    tl_names = [e["name"] for e in STAGE2_FACTORIAL_MATRIX if e["arch"] == "kulambo_tl"]
    best_tl_name = min(
        tl_names,
        key=lambda n: stage2_results[n]["dev_2021_2023"]["seed_stats"]["wis_h1_4_mean"],
    )
    best_tl_entry = next(e for e in STAGE2_FACTORIAL_MATRIX if e["name"] == best_tl_name)
    winner_transfer = best_tl_entry["transfer"]
    winner_regime = best_tl_entry["regime"]

    stage2_payload = {
        "stage": "stage2_factorial_transfer_and_architecture",
        "split_manifest_sha256": split_sha,
        "seeds": seeds_list,
        "tier": best_tier,
        "context_length": best_context_length,
        "models": stage2_results,
        "winning_kulambo_tl_variant": best_tl_name,
        "winning_transfer_mode": winner_transfer,
        "winning_regime": winner_regime,
    }
    _save_json(stage2_path, stage2_payload)
    log(
        f"S2 complete -> winning Kulambo-TL variant={best_tl_name} "
        f"(transfer={winner_transfer}, regime={winner_regime})"
    )
    return stage2_payload


def run_phase2_stage3(
    *,
    output_dir: Path,
    stage1_payload: dict[str, Any] | None = None,
    stage2_payload: dict[str, Any] | None = None,
    xlsx_path: Path = UPRI_NOAH_XLSX,
    sheets: dict[str, list[dict[str, Any]]] | None = None,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    device_name: str = "auto",
    stage2_seeds: tuple[int, ...] = STAGE2_SEEDS,
    refit_every: int = 13,
    pretrain_epochs: int = DEFAULT_PRETRAIN_EPOCHS,
    ft_epochs: int = DEFAULT_FT_EPOCHS,
    qc_epochs: int = DEFAULT_QC_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    ft_batch_size: int = DEFAULT_FT_BATCH_SIZE,
    patience: int = DEFAULT_PATIENCE,
    n_bootstrap_resamples: int = BLOCK_BOOTSTRAP_RESAMPLES,
    include_lightgbm_bootstrap: bool = True,
    include_chronos2_bootstrap: bool = False,
    chronos_model_id: str = "amazon/chronos-2",
    max_wall_minutes: float | None = 30.0,
    resume: bool = True,
    verbose: bool = True,
    _ctx: _Phase2Context | None = None,
    _start_time: float | None = None,
) -> dict[str, Any]:
    """Run Stage 3 (delay sensitivity, bootstrap, ONNX export, attribution, manifest) with resume."""
    start_time = time.time() if _start_time is None else _start_time
    log = _make_logger(start_time, verbose)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_sha = _ctx.split_sha if _ctx is not None else load_split_manifest(split_manifest_path)[1]
    seeds_list = list(stage2_seeds)

    if stage1_payload is None:
        s1_loaded = _load_json_if_valid(output_dir / "stage1_ladder.json")
        if s1_loaded is None:
            raise FileNotFoundError(
                f"Missing {output_dir / 'stage1_ladder.json'}; run Stage 1 before Stage 3."
            )
        stage1_payload = s1_loaded
    if stage2_payload is None:
        s2_loaded = _load_json_if_valid(output_dir / "stage2_factorial.json")
        if s2_loaded is None:
            raise FileNotFoundError(
                f"Missing {output_dir / 'stage2_factorial.json'}; run Stage 2 before Stage 3."
            )
        stage2_payload = s2_loaded

    best_tier = str(stage2_payload["tier"])
    best_context_length = int(stage2_payload["context_length"])
    best_tl_name = str(stage2_payload["winning_kulambo_tl_variant"])
    winner_transfer = str(stage2_payload["winning_transfer_mode"])
    winner_regime = str(stage2_payload["winning_regime"])

    stage3_path = output_dir / "stage3_delay_onnx_attr.json"
    scorecard_path = output_dir / "phase2_dev_scorecard.json"
    manifest_path = output_dir / "phase2_dev_manifest.json"
    attr_path = output_dir / "kulambo_tl_attr_h1.json"
    onnx_path = output_dir / "kulambo_tl_winner.onnx"

    if resume and all(p.is_file() for p in (stage3_path, scorecard_path, manifest_path, attr_path, onnx_path)):
        cached_s3 = _load_json_if_valid(stage3_path)
        cached_sc = _load_json_if_valid(scorecard_path)
        if (
            cached_s3 is not None
            and cached_sc is not None
            and cached_s3.get("split_manifest_sha256") == split_sha
            and cached_s3.get("seeds") == seeds_list
            and cached_s3.get("tier") == best_tier
            and cached_s3.get("context_length") == best_context_length
            and cached_s3.get("winning_kulambo_tl_variant") == best_tl_name
            and cached_s3.get("winner_regime") == winner_regime
            and cached_s3.get("n_bootstrap_resamples") == n_bootstrap_resamples
            and cached_s3.get("include_lightgbm_bootstrap") == include_lightgbm_bootstrap
            and cached_s3.get("include_chronos2_bootstrap") == include_chronos2_bootstrap
        ):
            log(f"S3 resumed from {scorecard_path.name} (variant={best_tl_name}, regime={winner_regime})")
            return cached_sc

    ctx = _ctx
    _check_wall_budget(start_time, max_wall_minutes, "stage3")
    stage2_entry_by_key = {
        (e["arch"], e["transfer"], e["regime"]): e["name"]
        for e in STAGE2_FACTORIAL_MATRIX
    }
    chronos_wrapper: Chronos2Wrapper | None = None
    chronos_attempted = False

    stage3_regimes: dict[str, Any] = {}
    stage3_comp_wis_2123: dict[str, dict[str, float]] = {}
    for regime in ALL_REGIMES:
        ckpt_path = _checkpoint_path(output_dir, "stage3", regime)
        expected_meta = {
            "arch": "kulambo_tl",
            "tier": best_tier,
            "context_length": best_context_length,
            "transfer_mode": winner_transfer,
            "regime_name": regime,
            "seeds": seeds_list,
            "split_manifest_sha256": split_sha,
            "n_bootstrap_resamples": n_bootstrap_resamples,
            "include_lightgbm_bootstrap": include_lightgbm_bootstrap,
            "include_chronos2_bootstrap": include_chronos2_bootstrap,
        }
        ckpt = _load_config_checkpoint(ckpt_path, expected_meta) if resume else None
        if ckpt is not None and "comp_wis_2123" in ckpt:
            resumed_summary: dict[str, Any] = ckpt["summary"]
            stage3_comp_wis_2123[regime] = ckpt["comp_wis_2123"]
            stage3_regimes[regime] = resumed_summary
            log(
                f"S3 regime={regime} [resumed] "
                f"WIS(1-4)={resumed_summary['dev_2021_2023']['seed_stats']['wis_h1_4_mean']:.3f}"
                f"+-{resumed_summary['dev_2021_2023']['seed_stats']['wis_h1_4_sd']:.3f}"
                f" ens={resumed_summary['dev_2021_2023']['ensemble']['h1_4']['wis']:.3f}"
            )
            continue

        if ctx is None:
            ctx = _prepare_phase2_context(
                xlsx_path=xlsx_path,
                sheets=sheets,
                split_manifest_path=split_manifest_path,
                device_name=device_name,
            )
        _check_wall_budget(start_time, max_wall_minutes, f"stage3_{regime}")

        summary: dict[str, Any] | None = None
        ens_records: list[dict[str, Any]] | None = None
        s2_name = stage2_entry_by_key.get(("kulambo_tl", winner_transfer, regime))
        if s2_name is not None and resume:
            s2_meta = {
                "arch": "kulambo_tl",
                "tier": best_tier,
                "context_length": best_context_length,
                "transfer_mode": winner_transfer,
                "regime_name": regime,
                "seeds": seeds_list,
                "split_manifest_sha256": split_sha,
            }
            s2_ckpt = _load_config_checkpoint(_checkpoint_path(output_dir, "stage2", s2_name), s2_meta)
            if s2_ckpt is not None and "ensemble_records" in s2_ckpt:
                summary = {k: s2_ckpt["summary"][k] for k in _SUMMARY_KEYS if k in s2_ckpt["summary"]}
                ens_records = s2_ckpt["ensemble_records"]
                log(f"S3 regime={regime} reused Stage 2 checkpoint ({s2_name})")

        if summary is None or ens_records is None:
            seed_recs = []
            for s in stage2_seeds:
                recs, _, _, _ = _run_one_seed_config(
                    arch="kulambo_tl",
                    tier=best_tier,
                    context_length=best_context_length,
                    transfer_mode=winner_transfer,
                    regime_name=regime,
                    seed=s,
                    ctx=ctx,
                    refit_every=refit_every,
                    pretrain_epochs=pretrain_epochs,
                    ft_epochs=ft_epochs,
                    qc_epochs=qc_epochs,
                    batch_size=batch_size,
                    ft_batch_size=ft_batch_size,
                    patience=patience,
                )
                seed_recs.append(recs)
            summary, ens_records = _summarize_multi_seed(seed_recs, ctx.naive_scale_mae)
            del seed_recs

        if include_chronos2_bootstrap and not chronos_attempted:
            chronos_attempted = True
            try:
                chronos_wrapper = Chronos2Wrapper(model_id=chronos_model_id, device_map="auto")
                chronos_wrapper.load()
            except Exception as exc:
                log(f"Chronos-2 bootstrap comparator unavailable: {exc}")
                chronos_wrapper = None

        comps = _collect_phase1_comparator_records(
            regime_name=regime,
            qc_le_dev=ctx.qc_le_dev,
            base_eval_by_h=ctx.base_eval_by_h,
            dev_origins=ctx.dev_origins,
            include_lightgbm=include_lightgbm_bootstrap,
            include_chronos2=include_chronos2_bootstrap,
            chronos_wrapper=chronos_wrapper,
            tree_refit_every=refit_every,
        )
        boot_2123: dict[str, Any] = {}
        boot_2223: dict[str, Any] = {}
        comp_wis_2123: dict[str, float] = {}
        for comp_name, comp_recs in comps.items():
            if comp_recs is None:
                boot_2123[comp_name] = {"skipped": True}
                boot_2223[comp_name] = {"skipped": True}
            else:
                comp_wis_2123[comp_name] = evaluate_forecasts(
                    [float(r["y"]) for r in comp_recs],
                    [r["q_pred"] for r in comp_recs],
                )["wis"]
                boot_2123[comp_name] = _bootstrap_vs_comparator(ens_records, comp_recs, None, n_bootstrap_resamples)
                boot_2223[comp_name] = _bootstrap_vs_comparator(ens_records, comp_recs, 2022, n_bootstrap_resamples)
        stage3_comp_wis_2123[regime] = comp_wis_2123
        summary["comparator_wis_h1_4_2021_2023"] = comp_wis_2123
        summary["bootstrap_ensemble_vs_phase1"] = {
            "dev_2021_2023": boot_2123,
            "dev_2022_2023_post_covid": boot_2223,
        }
        _save_config_checkpoint(
            ckpt_path,
            {
                "stage": "stage3",
                "config_name": regime,
                "meta": expected_meta,
                "summary": summary,
                "comp_wis_2123": comp_wis_2123,
                "ensemble_records": ens_records,
            },
        )
        if regime != winner_regime:
            _drop_pretrain_cache_for_config(
                ctx.pretrain_cache, "kulambo_tl", best_tier, best_context_length, winner_transfer, regime
            )
        del ens_records, comps
        _release_memory()
        stage3_regimes[regime] = summary
        log(
            f"S3 regime={regime} WIS(1-4)={summary['dev_2021_2023']['seed_stats']['wis_h1_4_mean']:.3f}"
            f"+-{summary['dev_2021_2023']['seed_stats']['wis_h1_4_sd']:.3f}"
            f" ens={summary['dev_2021_2023']['ensemble']['h1_4']['wis']:.3f}"
        )

    del chronos_wrapper
    _release_memory()

    # Export ONNX opset 17 & compute Input x Gradient attribution on winning variant & regime.
    if ctx is None:
        ctx = _prepare_phase2_context(
            xlsx_path=xlsx_path,
            sheets=sheets,
            split_manifest_path=split_manifest_path,
            device_name=device_name,
        )
    require_torch()
    import torch

    _check_wall_budget(start_time, max_wall_minutes, "stage3_onnx_and_attr")
    _, export_model, export_eval_ds, _ = _run_one_seed_config(
        arch="kulambo_tl",
        tier=best_tier,
        context_length=best_context_length,
        transfer_mode=winner_transfer,
        regime_name=winner_regime,
        seed=stage2_seeds[0],
        ctx=ctx,
        refit_every=refit_every,
        pretrain_epochs=pretrain_epochs,
        ft_epochs=ft_epochs,
        qc_epochs=qc_epochs,
        batch_size=batch_size,
        ft_batch_size=ft_batch_size,
        patience=patience,
        collect_eval_ds=True,
    )
    assert export_eval_ds is not None
    ev_arrays = export_eval_ds.to_numpy()
    sample_n = min(16, len(export_eval_ds))
    sample_x = torch.from_numpy(ev_arrays["x_seq"][:sample_n])
    sample_e = torch.from_numpy(ev_arrays["entity_idx"][:sample_n])
    onnx_report = export_to_onnx_and_verify(
        export_model,
        sample_x,
        sample_e,
        onnx_path=onnx_path,
        opset=17,
        atol=1e-4,
    )

    attr_x = torch.from_numpy(ev_arrays["x_seq"]).to(ctx.device)
    attr_e = torch.from_numpy(ev_arrays["entity_idx"]).to(ctx.device)
    attr_report = compute_input_x_gradient(
        export_model,
        attr_x,
        attr_e,
        feature_names=export_eval_ds.feature_names,
        horizon_idx=0,
        quantile_idx=2,
    )
    attr_report["model_variant"] = best_tl_name
    attr_report["tier"] = best_tier
    attr_report["context_length"] = best_context_length
    attr_report["regime"] = winner_regime
    attr_report["attribution_disclaimer"] = ATTRIBUTION_DISCLAIMER
    _save_json(attr_path, attr_report)
    del export_model, export_eval_ds, attr_x, attr_e
    _release_memory()

    # Evaluate per-comparator winner gates on winner_regime and select best available comparator.
    winner_surv_delay, winner_era5_delay, _ = resolve_delay_regime(regime_name=winner_regime)
    ref_ens = stage3_regimes[winner_regime]["dev_2021_2023"]["ensemble"]
    ref_boots = stage3_regimes[winner_regime]["bootstrap_ensemble_vs_phase1"]["dev_2021_2023"]
    ref_comp_wis = stage3_comp_wis_2123[winner_regime]

    winner_gates_by_comparator: dict[str, dict[str, Any]] = {}
    for comp_name in ("seasonal_naive", "lightgbm", "chronos2"):
        if comp_name not in ref_comp_wis:
            continue
        winner_gates_by_comparator[f"vs_{comp_name}"] = check_empirical_winner_gate(
            wis_candidate=ref_ens["h1_4"]["wis"],
            wis_best_baseline=ref_comp_wis[comp_name],
            boot_result=ref_boots[comp_name],
            cov80=ref_ens["h1_4"]["cov80"],
            cov90=ref_ens["h1_4"]["cov90"],
            false_alarms_candidate=0.0,
            false_alarms_baseline=0.0,
        )

    winner_gate_comparator = min(
        ref_comp_wis.keys(),
        key=lambda c: ref_comp_wis[c],
    )
    winner_gate = winner_gates_by_comparator[f"vs_{winner_gate_comparator}"]

    stage3_payload = {
        "stage": "stage3_delay_sensitivity_onnx_attr",
        "split_manifest_sha256": split_sha,
        "seeds": seeds_list,
        "tier": best_tier,
        "context_length": best_context_length,
        "n_bootstrap_resamples": n_bootstrap_resamples,
        "include_lightgbm_bootstrap": include_lightgbm_bootstrap,
        "include_chronos2_bootstrap": include_chronos2_bootstrap,
        "winning_kulambo_tl_variant": best_tl_name,
        "winning_transfer_mode": winner_transfer,
        "winner_regime": winner_regime,
        "winner_gate_comparator": winner_gate_comparator,
        "winner_gates_by_comparator": winner_gates_by_comparator,
        "regimes": stage3_regimes,
        "onnx_export": onnx_report,
        "attribution_summary_path": "kulambo_tl_attr_h1.json",
    }
    _save_json(stage3_path, stage3_payload)

    # Assemble final scorecard + schema-valid RunManifest v1.0.0
    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    proto_commit = _git_short_head()

    scorecard = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "created_at_utc": created_utc,
        "protocol_commit": proto_commit,
        "split_manifest_sha256": split_sha,
        "scope": "phase2_dev_kulambo_tl_only_holdout_untouched",
        "holdout_cutoff_max_date": DEV_MAX_DATE,
        "device": str(ctx.device),
        "wall_minutes": round((time.time() - start_time) / 60.0, 3),
        "naive_scale_mae_train_only": ctx.naive_scale_mae,
        "stage1": stage1_payload,
        "stage2": stage2_payload,
        "stage3": stage3_payload,
        "chronos2_contamination_audit": (
            "Any Chronos-2 comparison must note pre-training corpus cutoff relative to "
            "Quezon City / OpenDengue 2021-2023."
        ),
        "attribution_disclaimer": ATTRIBUTION_DISCLAIMER,
    }
    _save_json(scorecard_path, scorecard)

    manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": f"phase2_dev_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "created_at_utc": created_utc,
        "protocol_commit": proto_commit,
        "split_manifest_sha256": split_sha,
        "scope": "phase2_dev_kulambo_tl_only_holdout_untouched",
        "reference_regime": winner_regime,
        "selected_model": f"{best_tl_name}_{best_tier}_L{best_context_length}",
        "is_retrospective_backtest": True,
        "horizons_primary": list(HORIZONS_PRIMARY),
        "quantiles": list(QUANTILES),
        "reporting_delay_weeks": winner_surv_delay,
        "era5_lag_days": winner_era5_delay * 7,
        "winner_gate_comparator": winner_gate_comparator,
        "metrics_summary": {
            "wis_h1_4": ref_ens["h1_4"]["wis"],
            "wis_h5_8": ref_ens["h5_8"]["wis"],
            "cov80_h1_4": ref_ens["h1_4"]["cov80"],
            "cov90_h1_4": ref_ens["h1_4"]["cov90"],
            "mase_h1_4": ref_ens["h1_4"]["mase"],
            "wape_h1_4": ref_ens["h1_4"]["wape"],
        },
        "winner_gate": winner_gate,
    }
    _save_json(manifest_path, manifest)
    log(f"Done! Artifacts saved to {output_dir}")
    return scorecard


def run_phase2_dev_suite(
    *,
    output_dir: Path,
    xlsx_path: Path = UPRI_NOAH_XLSX,
    sheets: dict[str, list[dict[str, Any]]] | None = None,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    device_name: str = "auto",
    stage1_seeds: tuple[int, ...] = STAGE1_SEEDS,
    stage2_seeds: tuple[int, ...] = STAGE2_SEEDS,
    refit_every: int = 13,
    pretrain_epochs: int = DEFAULT_PRETRAIN_EPOCHS,
    ft_epochs: int = DEFAULT_FT_EPOCHS,
    qc_epochs: int = DEFAULT_QC_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    ft_batch_size: int = DEFAULT_FT_BATCH_SIZE,
    patience: int = DEFAULT_PATIENCE,
    n_bootstrap_resamples: int = BLOCK_BOOTSTRAP_RESAMPLES,
    include_lightgbm_bootstrap: bool = True,
    include_chronos2_bootstrap: bool = False,
    chronos_model_id: str = "amazon/chronos-2",
    max_wall_minutes: float | None = 30.0,
    resume: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all 3 controlled Phase 2 dev stages (train -> dev ONLY; holdout untouched)."""
    start_time = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    ctx = _prepare_phase2_context(
        xlsx_path=xlsx_path,
        sheets=sheets,
        split_manifest_path=split_manifest_path,
        device_name=device_name,
    )
    stage1_payload = run_phase2_stage1(
        output_dir=output_dir,
        xlsx_path=xlsx_path,
        sheets=sheets,
        split_manifest_path=split_manifest_path,
        device_name=device_name,
        stage1_seeds=stage1_seeds,
        refit_every=refit_every,
        pretrain_epochs=pretrain_epochs,
        ft_epochs=ft_epochs,
        qc_epochs=qc_epochs,
        batch_size=batch_size,
        ft_batch_size=ft_batch_size,
        patience=patience,
        max_wall_minutes=max_wall_minutes,
        resume=resume,
        verbose=verbose,
        _ctx=ctx,
        _start_time=start_time,
    )
    stage2_payload = run_phase2_stage2(
        output_dir=output_dir,
        stage1_payload=stage1_payload,
        xlsx_path=xlsx_path,
        sheets=sheets,
        split_manifest_path=split_manifest_path,
        device_name=device_name,
        stage2_seeds=stage2_seeds,
        refit_every=refit_every,
        pretrain_epochs=pretrain_epochs,
        ft_epochs=ft_epochs,
        qc_epochs=qc_epochs,
        batch_size=batch_size,
        ft_batch_size=ft_batch_size,
        patience=patience,
        max_wall_minutes=max_wall_minutes,
        resume=resume,
        verbose=verbose,
        _ctx=ctx,
        _start_time=start_time,
    )
    return run_phase2_stage3(
        output_dir=output_dir,
        stage1_payload=stage1_payload,
        stage2_payload=stage2_payload,
        xlsx_path=xlsx_path,
        sheets=sheets,
        split_manifest_path=split_manifest_path,
        device_name=device_name,
        stage2_seeds=stage2_seeds,
        refit_every=refit_every,
        pretrain_epochs=pretrain_epochs,
        ft_epochs=ft_epochs,
        qc_epochs=qc_epochs,
        batch_size=batch_size,
        ft_batch_size=ft_batch_size,
        patience=patience,
        n_bootstrap_resamples=n_bootstrap_resamples,
        include_lightgbm_bootstrap=include_lightgbm_bootstrap,
        include_chronos2_bootstrap=include_chronos2_bootstrap,
        chronos_model_id=chronos_model_id,
        max_wall_minutes=max_wall_minutes,
        resume=resume,
        verbose=verbose,
        _ctx=ctx,
        _start_time=start_time,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Kulambo Phase 2 dev ablation suite (holdout untouched).")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phase2_dev"))
    parser.add_argument("--xlsx-path", type=Path, default=UPRI_NOAH_XLSX)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--ft-batch-size", type=int, default=DEFAULT_FT_BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--max-wall-minutes", type=float, default=30.0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-lightgbm-bootstrap", action="store_true")
    parser.add_argument("--include-chronos2-bootstrap", action="store_true")
    args = parser.parse_args(argv)

    run_phase2_dev_suite(
        output_dir=args.output_dir,
        xlsx_path=args.xlsx_path,
        device_name=args.device,
        batch_size=args.batch_size,
        ft_batch_size=args.ft_batch_size,
        patience=args.patience,
        include_lightgbm_bootstrap=not args.no_lightgbm_bootstrap,
        include_chronos2_bootstrap=args.include_chronos2_bootstrap,
        max_wall_minutes=args.max_wall_minutes,
        resume=not args.no_resume,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
