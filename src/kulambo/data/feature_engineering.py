"""Strictly causal feature engineering for Kulambo primary forecasters.

Enforces:
- Zero intervention/policy flags in primary feature sets (raises ValueError).
- Strictly causal case & weather lags aligned to [period_start, period_end].
- Masking lags across structural gaps and folded 53rd blocks.
- Full support for all 4 TARGET_SPEC.md availability regimes:
  (0, 0), (1, 1), (2, 1), and no_weather.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

from kulambo.config import (
    FORBIDDEN_INTERVENTION_SUBSTRINGS,
    QC_PRIMARY_WEATHER_COLUMNS,
    REPORTING_DELAY_REGIMES,
)
from kulambo.data.calendar import is_lag_continuous


def assert_no_intervention_columns(columns: list[str] | tuple[str, ...] | set[str]) -> None:
    """Raise ValueError if any intervention or policy flag column is supplied."""
    flagged: list[str] = []
    for col in columns:
        low = col.lower()
        if any(term in low for term in FORBIDDEN_INTERVENTION_SUBSTRINGS):
            flagged.append(col)
    if flagged:
        raise ValueError(
            f"Primary non-causal forecaster forbids intervention/policy flag columns: {sorted(flagged)}"
        )


def resolve_delay_regime(
    regime_name: str | None = None,
    surveillance_delay_weeks: int = 0,
    era5_delay_weeks: int = 0,
    disable_weather: bool = False,
) -> tuple[int, int, bool]:
    """Return (surveillance_delay_weeks, era5_delay_weeks, disable_weather)."""
    if regime_name is not None:
        if regime_name not in REPORTING_DELAY_REGIMES:
            raise ValueError(f"Unknown reporting-delay regime: {regime_name!r}")
        cfg = REPORTING_DELAY_REGIMES[regime_name]
        return (
            int(cfg["surveillance_delay_weeks"]),
            int(cfg["era5_delay_weeks"]),
            bool(cfg["disable_weather"]),
        )
    if surveillance_delay_weeks < 0 or era5_delay_weeks < 0:
        raise ValueError("Delay weeks must be >= 0.")
    return surveillance_delay_weeks, era5_delay_weeks, disable_weather


def _parse_iso_date(value: Any) -> date:
    """Parse an ISO date or ISO datetime string (or date/datetime) into a ``date``."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _period_duration_days(row: dict[str, Any]) -> int:
    """Return explicit inclusive period duration in days (7, 8, or 9 for upri_52block)."""
    explicit = row.get("period_duration_days")
    if explicit is not None:
        return int(explicit)
    return (_parse_iso_date(row["period_end"]) - _parse_iso_date(row["period_start"])).days + 1


def _row_available_at(row: dict[str, Any]) -> date:
    """Return ``available_at`` date, defaulting to ``period_end`` only when absent."""
    raw = row.get("available_at")
    if raw is None or str(raw).strip() == "":
        return _parse_iso_date(row["period_end"])
    return _parse_iso_date(raw)


def _is_chain_continuous(
    sorted_rows: list[dict[str, Any]],
    start_idx: int,
    end_idx: int,
    mask_folded_53rd: bool = False,
) -> bool:
    """Check whether consecutive rows from start_idx..end_idx have no structural gap.

    True structural gaps (gap_days > 1) ALWAYS fail continuity. Normal year-end
    block-52 duration (8 or 9 days) stays continuous unless ``mask_folded_53rd=True``.
    """
    if start_idx < 0 or end_idx >= len(sorted_rows) or start_idx > end_idx:
        return False
    for k in range(start_idx + 1, end_idx + 1):
        prev_r = sorted_rows[k - 1]
        curr_r = sorted_rows[k]
        if not is_lag_continuous(
            _parse_iso_date(prev_r["period_start"]),
            _parse_iso_date(prev_r["period_end"]),
            _parse_iso_date(curr_r["period_start"]),
            curr_is_folded_53rd=bool(curr_r.get("is_folded_53rd", False)),
            prev_is_folded_53rd=bool(prev_r.get("is_folded_53rd", False)),
            mask_folded_53rd=mask_folded_53rd,
        ):
            return False
    return True


def _is_target_span_continuous(
    sorted_rows: list[dict[str, Any]],
    origin_idx: int,
    target_idx: int,
    horizon: int,
    mask_folded_53rd: bool = False,
) -> bool:
    """Verify exact contiguous block chain and bounded elapsed days from origin to target."""
    if target_idx - origin_idx != horizon:
        return False
    if not _is_chain_continuous(sorted_rows, origin_idx, target_idx, mask_folded_53rd=mask_folded_53rd):
        return False
    origin_end = _parse_iso_date(sorted_rows[origin_idx]["period_end"])
    target_end = _parse_iso_date(sorted_rows[target_idx]["period_end"])
    elapsed_days = (target_end - origin_end).days
    if elapsed_days <= 0:
        return False
    cal_sys = str(sorted_rows[target_idx].get("calendar_system") or "upri_52block")
    if cal_sys == "monthly":
        max_span = 31 * horizon
    else:
        # Weekly blocks are 7 days, with at most one 8- or 9-day block 52 per 52-week year.
        max_span = 7 * horizon + 2 * ((horizon + 51) // 52)
    return elapsed_days <= max_span


def _extract_features_from_deduped_causal(
    causal: list[dict[str, Any]],
    case_lags: tuple[int, ...],
    weather_lags: tuple[int, ...],
    weather_cols: tuple[str, ...],
    surv_delay: int,
    era5_delay: int,
    no_wx: bool,
    mask_folded_53rd: bool,
) -> dict[str, float | None]:
    """Compute causal lag features from an already-filtered, deduped, sorted list."""
    origin_idx = len(causal) - 1
    origin_row = causal[origin_idx]
    wn = int(origin_row.get("WN", 1))
    angle = 2.0 * math.pi * (wn - 1) / 52.0

    feats: dict[str, float | None] = {
        "sin_wn": math.sin(angle),
        "cos_wn": math.cos(angle),
        "period_duration_days": float(_period_duration_days(origin_row)),
    }

    # Case lags shifted by surveillance reporting delay
    for lag in case_lags:
        eff_lag = lag + surv_delay
        src_idx = origin_idx - (eff_lag - 1)
        if src_idx >= 0 and _is_chain_continuous(causal, src_idx, origin_idx, mask_folded_53rd=mask_folded_53rd):
            v = causal[src_idx].get("case_count")
            feats[f"case_lag_{lag}"] = None if v is None else float(v)
        else:
            feats[f"case_lag_{lag}"] = None

    # Weather lags shifted by ERA5 publication lag (omitted entirely in no_weather regime)
    if not no_wx:
        for col in weather_cols:
            for lag in weather_lags:
                eff_lag = lag + era5_delay
                src_idx = origin_idx - (eff_lag - 1)
                if src_idx >= 0 and _is_chain_continuous(causal, src_idx, origin_idx, mask_folded_53rd=mask_folded_53rd):
                    v = causal[src_idx].get(col)
                    feats[f"{col}_lag_{lag}"] = None if v is None else float(v)
                else:
                    feats[f"{col}_lag_{lag}"] = None

    return feats


def build_causal_features_for_origin(
    history_rows: list[dict[str, Any]],
    forecast_origin: str | date,
    case_lags: tuple[int, ...] = (1, 2, 3, 4, 8),
    weather_lags: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8),
    weather_cols: tuple[str, ...] = QC_PRIMARY_WEATHER_COLUMNS,
    regime_name: str | None = None,
    surveillance_delay_weeks: int = 0,
    era5_delay_weeks: int = 0,
    disable_weather: bool = False,
    mask_folded_53rd: bool = False,
) -> dict[str, float | None]:
    """Build a single strictly causal feature dict at `forecast_origin`.

    Uses ONLY rows with BOTH `period_end <= forecast_origin` AND
    `available_at <= forecast_origin` (defaulting `available_at` to `period_end`
    only when absent). Multiple revisions of the same `period_end` are
    deduplicated by retaining only the latest `available_at <= forecast_origin`.
    """
    for row in history_rows:
        assert_no_intervention_columns(list(row.keys()))
    assert_no_intervention_columns(weather_cols)

    surv_delay, era5_delay, no_wx = resolve_delay_regime(
        regime_name=regime_name,
        surveillance_delay_weeks=surveillance_delay_weeks,
        era5_delay_weeks=era5_delay_weeks,
        disable_weather=disable_weather,
    )

    origin = _parse_iso_date(forecast_origin)
    filtered = sorted(
        (
            r for r in history_rows
            if _parse_iso_date(r["period_end"]) <= origin and _row_available_at(r) <= origin
        ),
        key=lambda r: (_parse_iso_date(r["period_end"]), _row_available_at(r)),
    )
    if not filtered:
        raise ValueError(f"No causal rows available at or before forecast_origin={origin.isoformat()}")

    latest_by_period: dict[date, dict[str, Any]] = {}
    for r in filtered:
        latest_by_period[_parse_iso_date(r["period_end"])] = r
    causal = [latest_by_period[p] for p in sorted(latest_by_period)]

    return _extract_features_from_deduped_causal(
        causal=causal,
        case_lags=case_lags,
        weather_lags=weather_lags,
        weather_cols=weather_cols,
        surv_delay=surv_delay,
        era5_delay=era5_delay,
        no_wx=no_wx,
        mask_folded_53rd=mask_folded_53rd,
    )


def build_supervised_table(
    series_rows: list[dict[str, Any]],
    horizon: int,
    case_lags: tuple[int, ...] = (1, 2, 3, 4, 8),
    weather_lags: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8),
    weather_cols: tuple[str, ...] = QC_PRIMARY_WEATHER_COLUMNS,
    regime_name: str | None = None,
    surveillance_delay_weeks: int = 0,
    era5_delay_weeks: int = 0,
    disable_weather: bool = False,
    mask_folded_53rd: bool = False,
) -> list[dict[str, Any]]:
    """Construct causal supervised (origin, target_h) rows for a single entity series."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    for row in series_rows:
        assert_no_intervention_columns(list(row.keys()))
    assert_no_intervention_columns(weather_cols)

    surv_delay, era5_delay, no_wx = resolve_delay_regime(
        regime_name=regime_name,
        surveillance_delay_weeks=surveillance_delay_weeks,
        era5_delay_weeks=era5_delay_weeks,
        disable_weather=disable_weather,
    )

    sorted_rows = sorted(
        series_rows,
        key=lambda r: (_parse_iso_date(r["period_end"]), _row_available_at(r)),
    )
    dataset: list[dict[str, Any]] = []
    # Maintain strictly causal deduped prefix incrementally in O(n) total.
    # For rows whose available_at <= period_end (normal case), append directly.
    has_late_avail = any(_row_available_at(r) > _parse_iso_date(r["period_end"]) for r in sorted_rows)
    has_dup_periods = len({_parse_iso_date(r["period_end"]) for r in sorted_rows}) < len(sorted_rows)

    for i in range(len(sorted_rows) - horizon):
        origin_row = sorted_rows[i]
        target_row = sorted_rows[i + horizon]
        if target_row.get("case_count") is None:
            continue
        if not _is_target_span_continuous(sorted_rows, i, i + horizon, horizon, mask_folded_53rd=mask_folded_53rd):
            continue
        if has_late_avail or has_dup_periods:
            origin = _parse_iso_date(origin_row["period_end"])
            latest_by_period: dict[date, dict[str, Any]] = {}
            for r in sorted_rows[: i + 1]:
                pe = _parse_iso_date(r["period_end"])
                if pe <= origin and _row_available_at(r) <= origin:
                    latest_by_period[pe] = r
            if not latest_by_period:
                continue
            causal = [latest_by_period[p] for p in sorted(latest_by_period)]
        else:
            causal = sorted_rows[: i + 1]
        feats = _extract_features_from_deduped_causal(
            causal=causal,
            case_lags=case_lags,
            weather_lags=weather_lags,
            weather_cols=weather_cols,
            surv_delay=surv_delay,
            era5_delay=era5_delay,
            no_wx=no_wx,
            mask_folded_53rd=mask_folded_53rd,
        )
        rec: dict[str, Any] = {
            "entity_id": origin_row.get("entity_id"),
            "forecast_origin": str(origin_row["period_end"]),
            "origin_yr": int(origin_row["YR"]),
            "origin_wn": int(origin_row["WN"]),
            "target_period_end": str(target_row["period_end"]),
            "target_yr": int(target_row["YR"]),
            "target_wn": int(target_row["WN"]),
            "horizon": horizon,
            "y": float(target_row["case_count"]),
        }
        rec.update(feats)
        dataset.append(rec)
    return dataset
