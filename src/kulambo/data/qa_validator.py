"""Data QA validator enforcing NaN != 0, provenance columns, and count integrity."""

from __future__ import annotations

import math
from typing import Any

from kulambo.config import REQUIRED_PROVENANCE_COLUMNS


def is_missing(val: Any) -> bool:
    """Return True for None, blank string, or NaN without coercing to 0."""
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip() in ("", "NA", "NaN", "null", "None")
    if isinstance(val, float):
        return math.isnan(val)
    return False


def validate_provenance_and_counts(
    rows: list[dict[str, Any]],
    count_field: str = "case_count",
    require_forecast_origin: bool = False,
) -> list[str]:
    """Validate required provenance fields and non-negative finite/missing counts."""
    errors: list[str] = []
    required = list(REQUIRED_PROVENANCE_COLUMNS)
    if not require_forecast_origin:
        required = [c for c in required if c != "forecast_origin"]

    for idx, row in enumerate(rows):
        for col in required:
            if col not in row or is_missing(row[col]):
                errors.append(f"row[{idx}]: missing required provenance field '{col}'")

        if count_field not in row:
            errors.append(f"row[{idx}]: missing count field '{count_field}'")
            continue

        val = row[count_field]
        if is_missing(val):
            continue  # NaN != 0 is valid and preserved
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"row[{idx}]: non-numeric {count_field}={val!r}")
            continue
        if math.isinf(num):
            errors.append(f"row[{idx}]: infinite {count_field}")
        elif num < 0:
            errors.append(f"row[{idx}]: negative {count_field}={num}")

        if "available_at" in row and "period_end" in row:
            if not is_missing(row["available_at"]) and not is_missing(row["period_end"]):
                if str(row["available_at"]) < str(row["period_end"]):
                    errors.append(
                        f"row[{idx}]: available_at ({row['available_at']}) < period_end ({row['period_end']})"
                    )
    return errors


def count_missing_preserve_zero(values: list[float | None]) -> dict[str, int]:
    """Verify distinct accounting of confirmed zeros vs missing/NaN entries."""
    n_zero = 0
    n_missing = 0
    n_pos = 0
    for v in values:
        if is_missing(v):
            n_missing += 1
        elif float(v) == 0.0:
            n_zero += 1
        else:
            n_pos += 1
    return {"n_zero": n_zero, "n_missing": n_missing, "n_positive": n_pos}
