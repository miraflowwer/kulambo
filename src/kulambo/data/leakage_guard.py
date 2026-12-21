"""Anti-leakage guard: cross-source deduplication, spatio-temporal embargo, fold-only scaling.

Guarantees every model sees strictly `period_end <= forecast_origin` and
`available_at <= forecast_origin`, and excludes overlapping QC, NCR, and PH
national rows from external transfer pre-training sets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any

EMBARGOED_QC_NCR_PH_IDS: frozenset[str] = frozenset({
    "PH_QC",
    "PH_REG_NCR",
    "MS_PHILIPPINES",
    "OD_PHILIPPINES",
})


def _is_overlapping_ph_entity(row: dict[str, Any]) -> bool:
    eid = str(row.get("entity_id") or "").upper()
    if eid in EMBARGOED_QC_NCR_PH_IDS:
        return True
    adm0 = str(row.get("adm_0_name") or row.get("setting") or "").upper()
    region = str(row.get("region") or "").upper()
    if adm0 in ("PHILIPPINES", "PHL") or region == "NCR":
        return True
    if str(row.get("country_iso3") or "").upper() in ("PHL", "PHI"):
        if str(row.get("admin_level") or "").lower() in ("national", "city"):
            return True
    return False


def _is_future_embargo_entity(row: dict[str, Any]) -> bool:
    """Entities subject to strict future embargo at forecast_origin (QC, NCR, PH-national)."""
    if _is_overlapping_ph_entity(row):
        return True
    return str(row.get("country_iso3") or "").upper() in ("PHL", "PHI")


def deduplicate_against_upri_noah(
    secondary_rows: list[dict[str, Any]],
    primary_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Remove overlapping QC/NCR/PH rows and exact period duplicates from secondary pools.

    Returns (kept_rows, n_dropped).
    """
    primary_keys: set[tuple[str, str, str]] = set()
    if primary_rows:
        for pr in primary_rows:
            primary_keys.add((
                str(pr.get("country_iso3") or "").upper(),
                str(pr.get("period_start") or ""),
                str(pr.get("period_end") or ""),
            ))

    kept: list[dict[str, Any]] = []
    seen_secondary: set[tuple[str, str, str]] = set()
    dropped = 0
    for r in secondary_rows:
        if _is_overlapping_ph_entity(r):
            dropped += 1
            continue
        sec_key = (
            str(r.get("entity_id") or "").upper(),
            str(r.get("period_start") or ""),
            str(r.get("period_end") or ""),
        )
        ph_key = (
            str(r.get("country_iso3") or "").upper(),
            str(r.get("period_start") or ""),
            str(r.get("period_end") or ""),
        )
        if ph_key in primary_keys or sec_key in seen_secondary:
            dropped += 1
            continue
        seen_secondary.add(sec_key)
        kept.append(r)
    return kept, dropped


def embargo_rows(
    rows: list[dict[str, Any]],
    forecast_origin: str | date,
    surveillance_delay_weeks: int = 0,
    embargo_all_entities: bool = True,
) -> list[dict[str, Any]]:
    """Filter strictly to rows causally observable at `forecast_origin`.

    Applies surveillance reporting delay to case observations: a row is usable
    only if `period_end + surveillance_delay_weeks*7 <= forecast_origin` AND
    `available_at <= forecast_origin`.
    """
    origin = date.fromisoformat(forecast_origin) if isinstance(forecast_origin, str) else forecast_origin
    delay_days = surveillance_delay_weeks * 7
    kept: list[dict[str, Any]] = []
    for r in rows:
        must_check = embargo_all_entities or _is_future_embargo_entity(r)
        if not must_check:
            kept.append(r)
            continue
        p_end = date.fromisoformat(str(r["period_end"]))
        avail_str = r.get("available_at") or r["period_end"]
        avail = date.fromisoformat(str(avail_str))
        effective_obs_avail = max(p_end.toordinal() + delay_days, avail.toordinal())
        if effective_obs_avail <= origin.toordinal() and p_end <= origin:
            kept.append(r)
    return kept


@dataclass
class FoldMedianImputer:
    """Median imputer fit strictly inside a single training fold."""

    medians_: dict[str, float] = field(default_factory=dict)

    def fit(self, rows: list[dict[str, Any]], columns: list[str]) -> FoldMedianImputer:
        self.medians_ = {}
        for col in columns:
            vals = sorted(
                float(r[col]) for r in rows
                if r.get(col) is not None and not math.isnan(float(r[col]))
            )
            if not vals:
                self.medians_[col] = 0.0
            else:
                mid = len(vals) // 2
                self.medians_[col] = vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])
        return self

    def transform(self, rows: list[dict[str, Any]], columns: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            copy = dict(r)
            for col in columns:
                v = copy.get(col)
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    copy[col] = self.medians_[col]
            out.append(copy)
        return out


@dataclass
class FoldScaler:
    """Standard scaler (mean/std) fit strictly inside a single training fold."""

    means_: dict[str, float] = field(default_factory=dict)
    stds_: dict[str, float] = field(default_factory=dict)

    def fit(self, rows: list[dict[str, Any]], columns: list[str]) -> FoldScaler:
        self.means_ = {}
        self.stds_ = {}
        for col in columns:
            vals = [
                float(r[col]) for r in rows
                if r.get(col) is not None and not math.isnan(float(r[col]))
            ]
            if not vals:
                self.means_[col] = 0.0
                self.stds_[col] = 1.0
                continue
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            std = math.sqrt(var)
            self.means_[col] = mean
            self.stds_[col] = std if std > 1e-12 else 1.0
        return self

    def transform(self, rows: list[dict[str, Any]], columns: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            copy = dict(r)
            for col in columns:
                v = copy.get(col)
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    copy[col] = None
                else:
                    copy[col] = (float(v) - self.means_[col]) / self.stds_[col]
            out.append(copy)
        return out
