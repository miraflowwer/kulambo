"""Open-Meteo Historical Weather (ERA5) fetcher and period aggregator.

Aggregates daily observations strictly inside [period_start, period_end] and
applies explicit publication-lag shifting for ERA5 lag sensitivity analysis.
Attribution: Weather data by Open-Meteo.com (CC-BY-4.0).
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from datetime import date, timedelta
from typing import Any

from kulambo.config import QC_CENTROID_LAT, QC_CENTROID_LON, QC_TIMEZONE

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_DAILY_VARS: tuple[str, ...] = (
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "surface_pressure_mean",
)


def build_open_meteo_url(
    start_date: str,
    end_date: str,
    lat: float = QC_CENTROID_LAT,
    lon: float = QC_CENTROID_LON,
    timezone: str = QC_TIMEZONE,
    daily_vars: tuple[str, ...] = DEFAULT_DAILY_VARS,
) -> str:
    """Construct reproducible Open-Meteo ERA5 archive query URL."""
    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(daily_vars),
        "timezone": timezone,
    }
    return f"{OPEN_METEO_ARCHIVE_URL}?{urllib.parse.urlencode(params)}"


def fetch_open_meteo_daily(
    start_date: str,
    end_date: str,
    lat: float = QC_CENTROID_LAT,
    lon: float = QC_CENTROID_LON,
    timezone: str = QC_TIMEZONE,
    timeout_s: int = 30,
) -> list[dict[str, Any]]:
    """Fetch daily ERA5 reanalysis rows from Open-Meteo API."""
    url = build_open_meteo_url(start_date, end_date, lat=lat, lon=lon, timezone=timezone)
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    daily = payload.get("daily", {})
    times = daily.get("time", [])
    rows: list[dict[str, Any]] = []
    for i, t_str in enumerate(times):
        rec: dict[str, Any] = {"date": t_str}
        for var in DEFAULT_DAILY_VARS:
            vals = daily.get(var, [])
            val = vals[i] if i < len(vals) else None
            rec[var] = None if val is None else float(val)
        rows.append(rec)
    return rows


def aggregate_daily_to_period(
    daily_rows: list[dict[str, Any]],
    period_start: str,
    period_end: str,
    era5_lag_days: int = 0,
) -> dict[str, float | int | str | None]:
    """Aggregate daily weather strictly within [period_start, period_end].

    - `precipitation_sum` is summed.
    - All other variables are arithmetic means over non-null days.
    - `available_at` is set to `period_end + era5_lag_days`.
    """
    if era5_lag_days < 0:
        raise ValueError(f"era5_lag_days must be >= 0, got {era5_lag_days}")
    p_start = date.fromisoformat(period_start)
    p_end = date.fromisoformat(period_end)
    if p_end < p_start:
        raise ValueError(f"Invalid period bounds: {period_start} > {period_end}")

    matched = [
        r for r in daily_rows
        if p_start <= date.fromisoformat(str(r["date"])) <= p_end
    ]

    result: dict[str, float | int | str | None] = {
        "period_start": period_start,
        "period_end": period_end,
        "n_days_matched": len(matched),
        "available_at": (p_end + timedelta(days=era5_lag_days)).isoformat(),
    }

    for var in DEFAULT_DAILY_VARS:
        vals = [
            float(r[var])
            for r in matched
            if r.get(var) is not None and not math.isnan(float(r[var]))
        ]
        if not vals:
            result[var] = None
        elif var == "precipitation_sum":
            result[var] = sum(vals)
        else:
            result[var] = sum(vals) / len(vals)
    return result


def apply_era5_publication_lag(
    rows: list[dict[str, Any]],
    era5_lag_days: int = 7,
) -> list[dict[str, Any]]:
    """Return copies with `weather_available_at = period_end + era5_lag_days`."""
    if era5_lag_days < 0:
        raise ValueError(f"era5_lag_days must be >= 0, got {era5_lag_days}")
    shifted: list[dict[str, Any]] = []
    for r in rows:
        out = dict(r)
        p_end = date.fromisoformat(str(r["period_end"]))
        out["weather_available_at"] = (p_end + timedelta(days=era5_lag_days)).isoformat()
        shifted.append(out)
    return shifted
