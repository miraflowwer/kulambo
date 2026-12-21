"""Calendar and timezone harmonization for multi-source dengue surveillance.

Enforces explicit [period_start, period_end] bounds, preserves raw_week_id and
calendar_system, never joins sources on (year, week) alone, and masks lag
windows across structural gaps or folded 53rd reporting blocks.
"""

from __future__ import annotations

import calendar as _pycal
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

CalendarSystem = Literal["upri_52block", "pidsr_sun_sat", "iso_mon_sun", "monthly"]

VALID_CALENDAR_SYSTEMS: frozenset[str] = frozenset({
    "upri_52block",
    "pidsr_sun_sat",
    "iso_mon_sun",
    "monthly",
})

COUNTRY_TIMEZONES: dict[str, str] = {
    "PHL": "Asia/Manila",
    "PHILIPPINES": "Asia/Manila",
    "SGP": "Asia/Singapore",
    "SINGAPORE": "Asia/Singapore",
    "TWN": "Asia/Taipei",
    "TAIWAN": "Asia/Taipei",
    "LKA": "Asia/Colombo",
    "SRI LANKA": "Asia/Colombo",
    "BRA": "America/Sao_Paulo",
    "BRAZIL": "America/Sao_Paulo",
    "COL": "America/Bogota",
    "COLOMBIA": "America/Bogota",
    "MEX": "America/Mexico_City",
    "MEXICO": "America/Mexico_City",
    "PER": "America/Lima",
    "PERU": "America/Lima",
}


def resolve_timezone(country_or_setting: str) -> str:
    """Return canonical IANA timezone string for a country/setting identifier."""
    key = country_or_setting.strip().upper()
    tz_name = COUNTRY_TIMEZONES.get(key)
    if tz_name is None:
        raise ValueError(f"Unknown country/setting for timezone lookup: {country_or_setting!r}")
    ZoneInfo(tz_name)  # validate against system tzdata
    return tz_name


@dataclass(frozen=True)
class PeriodBounds:
    raw_week_id: str
    calendar_system: CalendarSystem
    year: int
    period_index: int
    period_start: date
    period_end: date
    timezone: str
    is_folded_53rd: bool = False

    @property
    def period_duration_days(self) -> int:
        """Inclusive duration of the period in calendar days (7, 8, or 9 for upri_52block)."""
        return (self.period_end - self.period_start).days + 1


def upri_52block_bounds(year: int, wn: int, tz_name: str = "Asia/Manila") -> PeriodBounds:
    """Compute continuous 7-day within-year block bounds for UPRI-NOAH 52-block series.

    Blocks 1..51 span 7 days starting Jan 1 of `year`. Block 52 runs through Dec 31
    (folding the remaining 1 or 2 days of a leap/non-leap year; leap years have 9 days
    and non-leap years 8 days, reflecting folded 53rd-block remainder).
    """
    if not 1 <= wn <= 52:
        raise ValueError(f"upri_52block WN must be in 1..52, got {wn}")
    ZoneInfo(tz_name)
    start = date(year, 1, 1) + timedelta(days=(wn - 1) * 7)
    if wn < 52:
        end = start + timedelta(days=6)
        folded = False
    else:
        end = date(year, 12, 31)
        folded = (end - start).days >= 7  # > 7 days inclusive (8 or 9 days)
    return PeriodBounds(
        raw_week_id=f"{year}-B{wn:02d}",
        calendar_system="upri_52block",
        year=year,
        period_index=wn,
        period_start=start,
        period_end=end,
        timezone=tz_name,
        is_folded_53rd=folded,
    )


def iso_week_bounds(year: int, iso_week: int, tz_name: str = "Asia/Manila") -> PeriodBounds:
    """Return Monday-Sunday ISO 8601 week bounds."""
    ZoneInfo(tz_name)
    start = date.fromisocalendar(year, iso_week, 1)
    end = date.fromisocalendar(year, iso_week, 7)
    return PeriodBounds(
        raw_week_id=f"{year}-W{iso_week:02d}",
        calendar_system="iso_mon_sun",
        year=year,
        period_index=iso_week,
        period_start=start,
        period_end=end,
        timezone=tz_name,
        is_folded_53rd=(iso_week == 53),
    )


def pidsr_sun_sat_bounds(year: int, mw: int, tz_name: str = "Asia/Manila") -> PeriodBounds:
    """Return DOH PIDSR / CDC MMWR Sunday-Saturday morbidity-week bounds.

    Week 1 is the first Sunday-Saturday week with at least 4 days in `year`.
    """
    if not 1 <= mw <= 53:
        raise ValueError(f"PIDSR morbidity week must be in 1..53, got {mw}")
    ZoneInfo(tz_name)
    jan1 = date(year, 1, 1)
    # Days since Sunday: Sunday=0, Monday=1, ..., Saturday=6
    days_since_sun = (jan1.weekday() + 1) % 7
    wk1_sun = jan1 - timedelta(days=days_since_sun)
    if (wk1_sun + timedelta(days=6)).day < 4:
        wk1_sun += timedelta(days=7)
    start = wk1_sun + timedelta(days=(mw - 1) * 7)
    end = start + timedelta(days=6)
    return PeriodBounds(
        raw_week_id=f"{year}-MW{mw:02d}",
        calendar_system="pidsr_sun_sat",
        year=year,
        period_index=mw,
        period_start=start,
        period_end=end,
        timezone=tz_name,
        is_folded_53rd=(mw == 53),
    )


def monthly_bounds(year: int, month: int, tz_name: str = "Asia/Manila") -> PeriodBounds:
    """Return calendar-month bounds."""
    if not 1 <= month <= 12:
        raise ValueError(f"month must be in 1..12, got {month}")
    ZoneInfo(tz_name)
    last_day = _pycal.monthrange(year, month)[1]
    return PeriodBounds(
        raw_week_id=f"{year}-M{month:02d}",
        calendar_system="monthly",
        year=year,
        period_index=month,
        period_start=date(year, month, 1),
        period_end=date(year, month, last_day),
        timezone=tz_name,
        is_folded_53rd=False,
    )


def attach_calendar_metadata(
    row: dict[str, Any],
    calendar_system: CalendarSystem,
    year: int,
    period_index: int,
    tz_name: str,
) -> dict[str, Any]:
    """Attach canonical calendar bounds and timezone metadata to a copy of `row`."""
    if calendar_system not in VALID_CALENDAR_SYSTEMS:
        raise ValueError(f"Unsupported calendar_system: {calendar_system!r}")
    if calendar_system == "upri_52block":
        bounds = upri_52block_bounds(year, period_index, tz_name)
    elif calendar_system == "iso_mon_sun":
        bounds = iso_week_bounds(year, period_index, tz_name)
    elif calendar_system == "pidsr_sun_sat":
        bounds = pidsr_sun_sat_bounds(year, period_index, tz_name)
    else:
        bounds = monthly_bounds(year, period_index, tz_name)

    out = dict(row)
    out.update({
        "raw_week_id": bounds.raw_week_id,
        "calendar_system": bounds.calendar_system,
        "timezone": bounds.timezone,
        "period_start": bounds.period_start.isoformat(),
        "period_end": bounds.period_end.isoformat(),
        "period_duration_days": bounds.period_duration_days,
        "observation_date": bounds.period_end.isoformat(),
        "is_folded_53rd": bounds.is_folded_53rd,
    })
    return out


def is_lag_continuous(
    prev_start: date,
    prev_end: date,
    curr_start: date,
    curr_is_folded_53rd: bool = False,
    prev_is_folded_53rd: bool = False,
    max_gap_days: int = 1,
    mask_folded_53rd: bool = False,
) -> bool:
    """Return True only when two periods are contiguous with no structural gap.

    True structural gaps (gap_days > max_gap_days, or gap_days < 0) ALWAYS return False.
    Normal year-end block-52 remainder duration (8 or 9 days in upri_52block) is NOT
    masked by default and should instead be signaled via ``period_duration_days``.
    Pass ``mask_folded_53rd=True`` only if explicitly ablating folded blocks.
    """
    if mask_folded_53rd and (curr_is_folded_53rd or prev_is_folded_53rd):
        return False
    gap_days = (curr_start - prev_end).days
    return 0 <= gap_days <= max_gap_days and prev_start <= prev_end


def check_safe_join_keys(keys: tuple[str, ...] | list[str]) -> None:
    """Reject unsafe multi-source joins keyed solely by (year, week)."""
    norm = {k.lower() for k in keys}
    unsafe_pairs = [
        {"year", "week"},
        {"yr", "wn"},
        {"year", "wn"},
        {"yr", "week"},
    ]
    if any(norm == pair or norm <= (pair | {"entity_id", "setting", "region"}) for pair in unsafe_pairs):
        if "calendar_system" not in norm and not ({"period_start", "period_end"} <= norm):
            raise ValueError(
                f"Unsafe join keys {list(keys)}: never join multi-source tables on (year, week) alone. "
                "Include calendar_system and explicit [period_start, period_end]."
            )


def safe_period_join(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    entity_key: str = "entity_id",
) -> list[dict[str, Any]]:
    """Join rows strictly on (entity_key, calendar_system, period_start, period_end)."""
    required = {entity_key, "calendar_system", "period_start", "period_end"}
    right_index: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in right_rows:
        missing = required - set(r.keys())
        if missing:
            raise ValueError(f"Right row missing required join keys: {sorted(missing)}")
        key = (str(r[entity_key]), str(r["calendar_system"]), str(r["period_start"]), str(r["period_end"]))
        if key in right_index:
            raise ValueError(f"Duplicate right-hand period key during join: {key}")
        right_index[key] = r

    joined: list[dict[str, Any]] = []
    for lrow in left_rows:
        missing = required - set(lrow.keys())
        if missing:
            raise ValueError(f"Left row missing required join keys: {sorted(missing)}")
        key = (str(lrow[entity_key]), str(lrow["calendar_system"]), str(lrow["period_start"]), str(lrow["period_end"]))
        match = right_index.get(key)
        if match is not None:
            merged = dict(lrow)
            for k, v in match.items():
                if k not in merged:
                    merged[k] = v
            joined.append(merged)
    return joined
