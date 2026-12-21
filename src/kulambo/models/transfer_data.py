"""Leakage-proof multi-region weekly transfer-learning data builder for Phase 2.

Loads UPRI-NOAH v1.1.0 sheets (`QC Data`, `Regional Data`, `Multi-Setting Data`)
via `fetch_upri_noah.py`, enforces hard holdout isolation (`<= 2023-12-31` in dev
mode) across ALL three datasets, prevents double-counting of QC/NCR/PHL aggregates,
blocks windows across missing-week gaps using `_is_chain_continuous` and
`_is_target_span_continuous`, and supports all 4 reporting-delay regimes.

Pure Python stdlib; NumPy is optional and used only when calling `.to_numpy()`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from kulambo.config import UPRI_NOAH_XLSX
from kulambo.data.feature_engineering import (
    _is_chain_continuous,
    _is_target_span_continuous,
    _parse_iso_date,
    _period_duration_days,
    _row_available_at,
    assert_no_intervention_columns,
    resolve_delay_regime,
)
from kulambo.data.fetch_upri_noah import (
    load_multi_setting_rows,
    load_qc_weekly_rows,
    load_regional_weekly_rows,
)
from kulambo.data.leakage_guard import FoldScaler
from kulambo.experiments.run_phase1_baselines import assert_no_holdout_leakage

DEV_MAX_DATE = "2023-12-31"
DEFAULT_HORIZON = 8
UNK_ENTITY_ID = "<UNK>"
UNK_ENTITY_IDX = 0

TRANSFER_POOL_MODES: tuple[str, ...] = (
    "qc_only",
    "qc_plus_ph17",
    "ph17_plus_multisetting",
)

HARMONIZED_WEATHER_CHANNELS: tuple[str, ...] = (
    "wx_rain",
    "wx_temp",
    "wx_sh",
    "wx_rh",
)
HARMONIZED_WEATHER_MASKS: tuple[str, ...] = (
    "mask_rain",
    "mask_temp",
    "mask_sh",
    "mask_rh",
)
BASE_FEATURE_NAMES: tuple[str, ...] = (
    "log1p_cases",
    "sin_wn",
    "cos_wn",
    "period_dur_norm",
)

EXCLUDED_NCR_IDS: frozenset[str] = frozenset({"PH_REG_NCR"})
EXCLUDED_PHL_MULTI_IDS: frozenset[str] = frozenset({"MS_PHILIPPINES", "MS_PHL"})


def get_transfer_feature_names(disable_weather: bool = False) -> tuple[str, ...]:
    """Return ordered channel names for `(L, C)` sequence tensors."""
    if disable_weather:
        return BASE_FEATURE_NAMES
    return BASE_FEATURE_NAMES + HARMONIZED_WEATHER_CHANNELS + HARMONIZED_WEATHER_MASKS


def load_all_upri_noah_sheets(xlsx_path: Path = UPRI_NOAH_XLSX) -> dict[str, list[dict[str, Any]]]:
    """Load QC, Regional (17 PH regions), and Multi-Setting (8 countries) sheets."""
    return {
        "qc": load_qc_weekly_rows(xlsx_path),
        "regional": load_regional_weekly_rows(xlsx_path),
        "multi_setting": load_multi_setting_rows(xlsx_path),
    }


def _finite_float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def harmonize_transfer_row(row: dict[str, Any]) -> dict[str, Any]:
    """Attach harmonized weather columns `(wx_rain, wx_temp, wx_sh, wx_rh)` without mutating input."""
    out = dict(row)
    if "RF_NASA" in row:
        rain = _finite_float_or_none(row.get("RF_NASA"))
    elif "RF_HDX" in row:
        rain = _finite_float_or_none(row.get("RF_HDX"))
    else:
        rain = _finite_float_or_none(row.get("wx_rain"))

    temp = _finite_float_or_none(row.get("Temp_ERA5-Land", row.get("wx_temp")))
    sh = _finite_float_or_none(row.get("SH_ERA5-Land", row.get("wx_sh")))
    rh = _finite_float_or_none(row.get("RH_ERA5-Land", row.get("wx_rh")))

    out["wx_rain"] = rain
    out["wx_temp"] = temp
    out["wx_sh"] = sh
    out["wx_rh"] = rh
    return out


def _is_ncr_row(row: dict[str, Any]) -> bool:
    eid = str(row.get("entity_id") or "").upper()
    region = str(row.get("region") or "").upper()
    return eid in EXCLUDED_NCR_IDS or region == "NCR"


def _is_phl_multisetting_row(row: dict[str, Any]) -> bool:
    eid = str(row.get("entity_id") or "").upper()
    setting = str(row.get("setting") or "").upper()
    iso3 = str(row.get("country_iso3") or "").upper()
    return (
        eid in EXCLUDED_PHL_MULTI_IDS
        or setting in ("PHILIPPINES", "PHL")
        or iso3 in ("PHL", "PHI")
    )


def filter_rows_strictly_causal(
    rows: list[dict[str, Any]],
    cutoff_date: str | date,
    label: str,
    enforce_dev_holdout: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Drop all rows with `period_end > cutoff_date` or `available_at > cutoff_date`.

    When `enforce_dev_holdout=True`, raises RuntimeError if `cutoff_date > 2023-12-31`
    and validates kept rows with `assert_no_holdout_leakage`.
    """
    cutoff_str = _parse_iso_date(cutoff_date).isoformat()
    if enforce_dev_holdout and cutoff_str > DEV_MAX_DATE:
        raise RuntimeError(
            f"HOLDOUT ISOLATION VIOLATION in {label}: cutoff_date={cutoff_str!r} "
            f"> dev max {DEV_MAX_DATE!r}. 2024-2025 holdout is strictly untouched."
        )

    kept: list[dict[str, Any]] = []
    dropped = 0
    cutoff_dt = _parse_iso_date(cutoff_str)
    for row in rows:
        assert_no_intervention_columns(list(row.keys()))
        pe = _parse_iso_date(row["period_end"])
        avail = _row_available_at(row)
        if pe > cutoff_dt or avail > cutoff_dt:
            dropped += 1
            continue
        kept.append(row)

    if enforce_dev_holdout:
        assert_no_holdout_leakage(kept, max_allowed_date=cutoff_str, label=label)
    return kept, dropped


def select_transfer_pool_rows(
    pool_mode: str,
    qc_rows: list[dict[str, Any]],
    regional_rows: list[dict[str, Any]],
    multi_setting_rows: list[dict[str, Any]],
    include_ncr: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select harmonized entity rows for a named transfer pool with overlap deduplication."""
    if pool_mode not in TRANSFER_POOL_MODES:
        raise ValueError(f"Unknown pool_mode={pool_mode!r}; expected one of {TRANSFER_POOL_MODES}")

    selected: list[dict[str, Any]] = []
    dropped_ncr = 0
    dropped_phl_ms = 0

    if pool_mode == "qc_only":
        selected.extend(harmonize_transfer_row(r) for r in qc_rows)
    elif pool_mode == "qc_plus_ph17":
        selected.extend(harmonize_transfer_row(r) for r in qc_rows)
        for r in regional_rows:
            if not include_ncr and _is_ncr_row(r):
                dropped_ncr += 1
                continue
            selected.append(harmonize_transfer_row(r))
    elif pool_mode == "ph17_plus_multisetting":
        for r in regional_rows:
            if not include_ncr and _is_ncr_row(r):
                dropped_ncr += 1
                continue
            selected.append(harmonize_transfer_row(r))
        for r in multi_setting_rows:
            if _is_phl_multisetting_row(r):
                dropped_phl_ms += 1
                continue
            selected.append(harmonize_transfer_row(r))

    return selected, {
        "dropped_overlap_ncr": dropped_ncr,
        "dropped_overlap_phl_ms": dropped_phl_ms,
    }


def build_entity_vocab(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Build deterministic entity_id -> index map with index 0 reserved for `<UNK>`."""
    vocab: dict[str, int] = {UNK_ENTITY_ID: UNK_ENTITY_IDX}
    entity_ids = sorted({str(r["entity_id"]) for r in rows if r.get("entity_id")})
    for eid in entity_ids:
        if eid not in vocab:
            vocab[eid] = len(vocab)
    return vocab


def _dedupe_causal_prefix(rows: list[dict[str, Any]], origin: date) -> list[dict[str, Any]]:
    """Retain latest revision per period_end with period_end <= origin and available_at <= origin."""
    latest: dict[date, dict[str, Any]] = {}
    for r in rows:
        pe = _parse_iso_date(r["period_end"])
        avail = _row_available_at(r)
        if pe <= origin and avail <= origin:
            latest[pe] = r
    return [latest[p] for p in sorted(latest)]


def _fit_weather_scaler(rows: list[dict[str, Any]], fit_cutoff: date) -> FoldScaler:
    """Fit FoldScaler strictly on harmonized weather rows with period_end/available_at <= fit_cutoff."""
    fit_rows = [
        r for r in rows
        if _parse_iso_date(r["period_end"]) <= fit_cutoff
        and _row_available_at(r) <= fit_cutoff
    ]
    return FoldScaler().fit(fit_rows, list(HARMONIZED_WEATHER_CHANNELS))


def _encode_sequence_step(
    cal_row: dict[str, Any],
    case_row: dict[str, Any],
    wx_row: dict[str, Any] | None,
    scaler: FoldScaler | None,
    no_wx: bool,
) -> list[float] | None:
    """Encode one timestep `(C,)` or return None if case_count is missing."""
    case_val = _finite_float_or_none(case_row.get("case_count"))
    if case_val is None:
        return None
    log1p_case = math.log1p(max(0.0, case_val))
    wn = int(cal_row.get("WN", 1))
    angle = 2.0 * math.pi * (wn - 1) / 52.0
    step = [
        log1p_case,
        math.sin(angle),
        math.cos(angle),
        float(_period_duration_days(cal_row)) / 7.0,
    ]
    if no_wx:
        return step

    wx_vals: list[float] = []
    wx_masks: list[float] = []
    for col in HARMONIZED_WEATHER_CHANNELS:
        raw_v = None if wx_row is None else _finite_float_or_none(wx_row.get(col))
        if raw_v is None:
            wx_vals.append(0.0)
            wx_masks.append(0.0)
        else:
            if scaler is not None:
                mean = scaler.means_.get(col, 0.0)
                std = scaler.stds_.get(col, 1.0)
                scaled = (raw_v - mean) / std if std > 1e-12 else 0.0
            else:
                scaled = raw_v
            if math.isnan(scaled) or math.isinf(scaled):
                wx_vals.append(0.0)
                wx_masks.append(0.0)
            else:
                wx_vals.append(scaled)
                wx_masks.append(1.0)
    step.extend(wx_vals)
    step.extend(wx_masks)
    return step


@dataclass
class TransferWindowDataset:
    """Leakage-proof multi-region sequence window dataset."""

    x_seq: list[list[list[float]]]
    y_target: list[list[float]]
    entity_idx: list[int]
    meta: list[dict[str, Any]]
    feature_names: tuple[str, ...]
    entity_vocab: dict[str, int]
    scaler: FoldScaler | None
    pool_mode: str
    context_length: int
    horizon: int
    regime_name: str | None
    cutoff_date: str
    dropped_counts: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.x_seq)

    def to_numpy(self) -> dict[str, Any]:
        """Convert tensors to NumPy arrays (float32 / int64)."""
        import numpy as np  # optional dependency

        n = len(self.x_seq)
        c = len(self.feature_names)
        if n == 0:
            x_arr = np.zeros((0, self.context_length, c), dtype=np.float32)
            y_arr = np.zeros((0, self.horizon), dtype=np.float32)
            e_arr = np.zeros((0,), dtype=np.int64)
        else:
            x_arr = np.asarray(self.x_seq, dtype=np.float32)
            y_arr = np.asarray(self.y_target, dtype=np.float32)
            e_arr = np.asarray(self.entity_idx, dtype=np.int64)
        return {"x_seq": x_arr, "y_target": y_arr, "entity_idx": e_arr}

    def subset(self, indices: list[int]) -> TransferWindowDataset:
        """Return a new dataset containing only the selected window indices."""
        return TransferWindowDataset(
            x_seq=[self.x_seq[i] for i in indices],
            y_target=[self.y_target[i] for i in indices],
            entity_idx=[self.entity_idx[i] for i in indices],
            meta=[self.meta[i] for i in indices],
            feature_names=self.feature_names,
            entity_vocab=self.entity_vocab,
            scaler=self.scaler,
            pool_mode=self.pool_mode,
            context_length=self.context_length,
            horizon=self.horizon,
            regime_name=self.regime_name,
            cutoff_date=self.cutoff_date,
            dropped_counts=dict(self.dropped_counts),
        )


def build_transfer_windows(
    *,
    pool_mode: str = "qc_only",
    context_length: int = 26,
    horizon: int = DEFAULT_HORIZON,
    cutoff_date: str = DEV_MAX_DATE,
    qc_rows: list[dict[str, Any]] | None = None,
    regional_rows: list[dict[str, Any]] | None = None,
    multi_setting_rows: list[dict[str, Any]] | None = None,
    xlsx_path: Path = UPRI_NOAH_XLSX,
    regime_name: str | None = "retrospective_zero",
    surveillance_delay_weeks: int = 0,
    era5_delay_weeks: int = 0,
    disable_weather: bool = False,
    include_ncr: bool = False,
    mask_folded_53rd: bool = False,
    enforce_dev_holdout: bool = True,
    entity_vocab: dict[str, int] | None = None,
    scaler: FoldScaler | None = None,
    scaler_cutoff_date: str | None = None,
    origin_start: str | None = None,
    origin_end: str | None = None,
    max_target_date: str | None = None,
    require_full_target_span: bool = True,
) -> TransferWindowDataset:
    """Build strictly causal `(L, C) -> (H,)` transfer-learning windows across UPRI-NOAH sheets.

    Guarantees:
    - Enforces `cutoff_date <= 2023-12-31` and `assert_no_holdout_leakage` across ALL three
      sheets (QC, Regional, Multi-Setting) whenever `enforce_dev_holdout=True`.
    - Drops rows with `period_end > cutoff_date` or `available_at > cutoff_date`.
    - Excludes `PH_REG_NCR` by default from `qc_plus_ph17` and `ph17_plus_multisetting`.
    - Excludes `MS_PHILIPPINES` / `MS_PHL` from `ph17_plus_multisetting`.
    - Blocks any input or target window spanning a missing-week gap.
    - Verifies `target_period_end <= max_target_date` (`<= cutoff_date`) for every target step.
    """
    if pool_mode not in TRANSFER_POOL_MODES:
        raise ValueError(f"Unknown pool_mode={pool_mode!r}; expected one of {TRANSFER_POOL_MODES}")
    if context_length < 1:
        raise ValueError(f"context_length must be >= 1, got {context_length}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    cutoff_str = _parse_iso_date(cutoff_date).isoformat()
    effective_max_target = _parse_iso_date(max_target_date or cutoff_str).isoformat()
    if enforce_dev_holdout and cutoff_str > DEV_MAX_DATE:
        raise RuntimeError(
            f"HOLDOUT ISOLATION VIOLATION: cutoff_date={cutoff_str!r} > dev max {DEV_MAX_DATE!r}. "
            "2024-2025 holdout is strictly untouched."
        )
    if enforce_dev_holdout and effective_max_target > DEV_MAX_DATE:
        raise RuntimeError(
            f"HOLDOUT ISOLATION VIOLATION: max_target_date={effective_max_target!r} > dev max {DEV_MAX_DATE!r}."
        )
    if effective_max_target > cutoff_str:
        raise ValueError(
            f"max_target_date ({effective_max_target}) cannot exceed cutoff_date ({cutoff_str})."
        )

    surv_delay, era5_delay, no_wx = resolve_delay_regime(
        regime_name=regime_name,
        surveillance_delay_weeks=surveillance_delay_weeks,
        era5_delay_weeks=era5_delay_weeks,
        disable_weather=disable_weather,
    )

    # Load only sheets not already supplied by the caller.
    raw_qc = qc_rows if qc_rows is not None else (
        load_qc_weekly_rows(xlsx_path) if pool_mode in ("qc_only", "qc_plus_ph17") else []
    )
    raw_reg = regional_rows if regional_rows is not None else (
        load_regional_weekly_rows(xlsx_path)
        if pool_mode in ("qc_plus_ph17", "ph17_plus_multisetting")
        else []
    )
    raw_ms = multi_setting_rows if multi_setting_rows is not None else (
        load_multi_setting_rows(xlsx_path) if pool_mode == "ph17_plus_multisetting" else []
    )

    # Hard anti-leakage cutoff across ALL three sheets before pooling, scaling, or windowing.
    qc_filt, drop_qc = filter_rows_strictly_causal(raw_qc, cutoff_str, "transfer_qc", enforce_dev_holdout)
    reg_filt, drop_reg = filter_rows_strictly_causal(raw_reg, cutoff_str, "transfer_regional", enforce_dev_holdout)
    ms_filt, drop_ms = filter_rows_strictly_causal(raw_ms, cutoff_str, "transfer_multi_setting", enforce_dev_holdout)

    pool_rows, overlap_drops = select_transfer_pool_rows(
        pool_mode=pool_mode,
        qc_rows=qc_filt,
        regional_rows=reg_filt,
        multi_setting_rows=ms_filt,
        include_ncr=include_ncr,
    )

    vocab = dict(entity_vocab) if entity_vocab is not None else build_entity_vocab(pool_rows)
    fit_cutoff_str = _parse_iso_date(scaler_cutoff_date or cutoff_str).isoformat()
    if fit_cutoff_str > cutoff_str:
        raise ValueError(
            f"scaler_cutoff_date ({fit_cutoff_str}) cannot exceed cutoff_date ({cutoff_str})."
        )
    if no_wx:
        active_scaler: FoldScaler | None = None
    elif scaler is not None:
        active_scaler = scaler
    else:
        active_scaler = _fit_weather_scaler(pool_rows, _parse_iso_date(fit_cutoff_str))

    by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pool_rows:
        eid = str(row.get("entity_id") or "")
        if eid:
            by_entity[eid].append(row)

    origin_start_str = _parse_iso_date(origin_start).isoformat() if origin_start else None
    origin_end_str = _parse_iso_date(origin_end).isoformat() if origin_end else None

    feature_names = get_transfer_feature_names(disable_weather=no_wx)
    x_list: list[list[list[float]]] = []
    y_list: list[list[float]] = []
    e_list: list[int] = []
    meta_list: list[dict[str, Any]] = []
    dropped_gap_windows = 0
    dropped_missing_case_windows = 0

    for eid in sorted(by_entity.keys()):
        sorted_rows = sorted(
            by_entity[eid],
            key=lambda r: (_parse_iso_date(r["period_end"]), _row_available_at(r)),
        )
        has_late_avail = any(
            _row_available_at(r) > _parse_iso_date(r["period_end"]) for r in sorted_rows
        )
        has_dup_periods = len({_parse_iso_date(r["period_end"]) for r in sorted_rows}) < len(sorted_rows)
        e_idx = vocab.get(eid, UNK_ENTITY_IDX)

        n_rows = len(sorted_rows)
        max_origin_idx = (n_rows - horizon - 1) if require_full_target_span else (n_rows - 1)
        if max_origin_idx < 0:
            continue

        for origin_idx in range(max_origin_idx + 1):
            origin_row = sorted_rows[origin_idx]
            origin_date_str = _parse_iso_date(origin_row["period_end"]).isoformat()
            if origin_start_str is not None and origin_date_str < origin_start_str:
                continue
            if origin_end_str is not None and origin_date_str > origin_end_str:
                continue

            # Target validation & continuity check
            target_vals: list[float] = []
            target_ends: list[str] = []
            target_yrs: list[int] = []
            target_wns: list[int] = []
            if require_full_target_span:
                if not _is_target_span_continuous(
                    sorted_rows,
                    origin_idx,
                    origin_idx + horizon,
                    horizon,
                    mask_folded_53rd=mask_folded_53rd,
                ):
                    dropped_gap_windows += 1
                    continue
                valid_targets = True
                for h in range(1, horizon + 1):
                    tr = sorted_rows[origin_idx + h]
                    t_end = _parse_iso_date(tr["period_end"]).isoformat()
                    if t_end > effective_max_target:
                        valid_targets = False
                        break
                    t_val = _finite_float_or_none(tr.get("case_count"))
                    if t_val is None:
                        valid_targets = False
                        break
                    target_vals.append(max(0.0, t_val))
                    target_ends.append(t_end)
                    target_yrs.append(int(tr["YR"]))
                    target_wns.append(int(tr["WN"]))
                if not valid_targets:
                    dropped_missing_case_windows += 1
                    continue
            else:
                for h in range(1, horizon + 1):
                    t_idx = origin_idx + h
                    if (
                        t_idx < n_rows
                        and _is_target_span_continuous(
                            sorted_rows,
                            origin_idx,
                            t_idx,
                            h,
                            mask_folded_53rd=mask_folded_53rd,
                        )
                    ):
                        tr = sorted_rows[t_idx]
                        t_end = _parse_iso_date(tr["period_end"]).isoformat()
                        t_val = _finite_float_or_none(tr.get("case_count"))
                        if t_end <= effective_max_target and t_val is not None:
                            target_vals.append(max(0.0, t_val))
                            target_ends.append(t_end)
                            target_yrs.append(int(tr["YR"]))
                            target_wns.append(int(tr["WN"]))
                            continue
                    target_vals.append(float("nan"))
                    target_ends.append("")
                    target_yrs.append(-1)
                    target_wns.append(-1)

            # Causal input prefix (deduplicating revisions if late availability exists)
            if has_late_avail or has_dup_periods:
                origin_dt = _parse_iso_date(origin_date_str)
                causal = _dedupe_causal_prefix(sorted_rows[: origin_idx + 1], origin_dt)
                c_origin_idx = len(causal) - 1
            else:
                causal = sorted_rows
                c_origin_idx = origin_idx

            if c_origin_idx < 0:
                continue

            cal_start = c_origin_idx - (context_length - 1)
            case_start = c_origin_idx - surv_delay - (context_length - 1)
            wx_start = (c_origin_idx - era5_delay - (context_length - 1)) if not no_wx else c_origin_idx
            min_start = min(cal_start, case_start, wx_start)
            if min_start < 0:
                continue
            if not _is_chain_continuous(
                causal,
                min_start,
                c_origin_idx,
                mask_folded_53rd=mask_folded_53rd,
            ):
                dropped_gap_windows += 1
                continue

            seq: list[list[float]] = []
            seq_ok = True
            for k in range(context_length):
                offset_from_end = context_length - 1 - k
                cal_row = causal[c_origin_idx - offset_from_end]
                case_row = causal[c_origin_idx - surv_delay - offset_from_end]
                wx_row = None if no_wx else causal[c_origin_idx - era5_delay - offset_from_end]
                encoded = _encode_sequence_step(cal_row, case_row, wx_row, active_scaler, no_wx)
                if encoded is None:
                    seq_ok = False
                    break
                seq.append(encoded)
            if not seq_ok:
                dropped_missing_case_windows += 1
                continue

            x_list.append(seq)
            y_list.append(target_vals)
            e_list.append(e_idx)
            meta_list.append({
                "entity_id": eid,
                "forecast_origin": origin_date_str,
                "origin_yr": int(origin_row["YR"]),
                "origin_wn": int(origin_row["WN"]),
                "target_period_ends": target_ends,
                "target_yrs": target_yrs,
                "target_wns": target_wns,
            })

    dropped_counts = {
        "dropped_cutoff_qc": drop_qc,
        "dropped_cutoff_regional": drop_reg,
        "dropped_cutoff_multi_setting": drop_ms,
        **overlap_drops,
        "dropped_gap_windows": dropped_gap_windows,
        "dropped_missing_case_windows": dropped_missing_case_windows,
    }
    return TransferWindowDataset(
        x_seq=x_list,
        y_target=y_list,
        entity_idx=e_list,
        meta=meta_list,
        feature_names=feature_names,
        entity_vocab=vocab,
        scaler=active_scaler,
        pool_mode=pool_mode,
        context_length=context_length,
        horizon=horizon,
        regime_name=regime_name,
        cutoff_date=cutoff_str,
        dropped_counts=dropped_counts,
    )
