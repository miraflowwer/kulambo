"""Quezon City weekly data loader for v0.3.

This module reads the QC Data sheet from the source workbook. The source
file is never changed. Missing cells stay None. Missing values are never
set to 0.

WN is a fixed 52 block dataset index, not a strict ISO week number. See
docs/DATA_MANIFEST.md and docs/MODEL_SPEC.md.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

DATA_VERSION = "v0.3-qc-832"
QC_SHEET = "QC Data"
QC_EXPECTED_ROWS = 832
QC_FIRST_YEAR = 2010
QC_LAST_YEAR = 2025

QC_COLUMNS = (
    "YR",
    "WN",
    "DC_QC",
    "RF_NASA",
    "RF_PAGASA",
    "Temp_ERA5-Land",
    "TempMax_ERA5-Land",
    "TempMin_ERA5-Land",
    "RH_ERA5-Land",
    "RHMax_ERA5-Land",
    "RHMin_ERA5-Land",
    "Pressure_ERA5-Land",
    "VaporPressureSat_ERA5-Land",
    "VaporPressureAct_ERA5-Land",
    "SH_ERA5-Land",
    "Temp_PAGASA",
    "RH_PAGASA",
    "VaporPressureSat_PAGASA",
    "VaporPressureAct_PAGASA",
    "SH_PAGASA",
    "FLAG_COVID",
    "FLAG_SINGLE_CELL_RF",
    "FLAG_PLAUSIBILITY",
    "FLAG_PRESSURE_SH_GAP",
)

FLAG_COLUMNS = (
    "FLAG_COVID",
    "FLAG_SINGLE_CELL_RF",
    "FLAG_PLAUSIBILITY",
    "FLAG_PRESSURE_SH_GAP",
)


def _is_blank(value: object) -> bool:
    """Return True for None or blank string cells."""
    return value is None or (isinstance(value, str) and value.strip() == "")


def _as_year_week(value: object, name: str) -> int:
    """Return YR or WN as int or raise ValueError when missing or bad."""
    if _is_blank(value) or isinstance(value, bool):
        raise ValueError(f"{name} is missing or invalid: {value!r}")
    if isinstance(value, int):
        out = value
    elif isinstance(value, float) and value.is_integer():
        out = int(value)
    else:
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    return out


def _as_count(value: object, name: str) -> int | None:
    """Return a case count as int, None when missing, else raise."""
    if _is_blank(value):
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a count or missing, got {value!r}")
    if isinstance(value, int):
        out = value
    elif isinstance(value, float) and value.is_integer():
        out = int(value)
    else:
        raise ValueError(f"{name} must be a whole count or missing, got {value!r}")
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return out


def _as_flag(value: object, name: str) -> int:
    """Return a 0/1 flag as int or raise ValueError."""
    if _is_blank(value) or isinstance(value, bool):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    if isinstance(value, int) and value in (0, 1):
        return value
    if isinstance(value, float) and value in (0.0, 1.0):
        return int(value)
    raise ValueError(f"{name} must be 0 or 1, got {value!r}")


def _as_float_or_none(value: object, name: str) -> float | None:
    """Return a climate value as float, None when missing, else raise."""
    if _is_blank(value):
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number or missing, got {value!r}")
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number or missing, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _parse_row(cells: tuple, lineno: int) -> dict:
    """Map one sheet row to a dict with typed values."""
    vals = list(cells[: len(QC_COLUMNS)])
    while len(vals) < len(QC_COLUMNS):
        vals.append(None)
    row = dict(zip(QC_COLUMNS, vals, strict=True))
    row["YR"] = _as_year_week(row["YR"], "YR")
    row["WN"] = _as_year_week(row["WN"], "WN")
    row["DC_QC"] = _as_count(row["DC_QC"], "DC_QC")
    for name in QC_COLUMNS:
        if name in ("YR", "WN", "DC_QC") or name in FLAG_COLUMNS:
            continue
        row[name] = _as_float_or_none(row[name], name)
    for name in FLAG_COLUMNS:
        row[name] = _as_flag(row[name], name)
    if not 1 <= row["WN"] <= 52:
        raise ValueError(f"row {lineno}: WN must be in 1..52, got {row['WN']}")
    if not QC_FIRST_YEAR <= row["YR"] <= QC_LAST_YEAR:
        raise ValueError(
            f"row {lineno}: YR must be in "
            f"{QC_FIRST_YEAR}..{QC_LAST_YEAR}, got {row['YR']}"
        )
    return row


def load_qc_weekly(workbook_path: str | Path) -> list[dict]:
    """Load the QC Data sheet in file order.

    workbook_path points at the source xlsx file. Returns 832 dicts, one
    per week, with one key per column in QC_COLUMNS. Missing values are
    None, never 0.

    Raises FileNotFoundError when the file is absent. Raises ValueError
    when the sheet is missing, the header is wrong, the row count is not
    832, a (YR, WN) key repeats, a WN is outside 1..52, or rows are not
    in chronological order.
    """
    path = Path(workbook_path)
    if not path.is_file():
        raise FileNotFoundError(f"workbook not found: {path}")
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ValueError(
            "reading workbooks needs the declared 'openpyxl' dependency; "
            "install the package with its dependencies"
        ) from exc
    book = load_workbook(filename=str(path), read_only=True, data_only=True)
    try:
        if QC_SHEET not in book.sheetnames:
            raise ValueError(
                f"sheet {QC_SHEET!r} missing; found {book.sheetnames!r}"
            )
        sheet = book[QC_SHEET]
        raw = list(sheet.iter_rows(values_only=True))
    finally:
        book.close()
    if not raw:
        raise ValueError(f"sheet {QC_SHEET!r} is empty")
    header = list(raw[0])
    while header and header[-1] is None:
        header.pop()
    if header != list(QC_COLUMNS):
        raise ValueError(
            f"sheet {QC_SHEET!r} header mismatch: got {header!r}"
        )
    rows: list[dict] = []
    for lineno, cells in enumerate(raw[1:], start=2):
        if all(_is_blank(v) for v in cells):
            continue
        if len(cells) > len(QC_COLUMNS) and any(
            not _is_blank(v) for v in cells[len(QC_COLUMNS):]
        ):
            raise ValueError(f"row {lineno}: extra data beyond {QC_COLUMNS[-1]!r}")
        rows.append(_parse_row(tuple(cells), lineno))
    if len(rows) != QC_EXPECTED_ROWS:
        raise ValueError(
            f"sheet {QC_SHEET!r} has {len(rows)} data rows, "
            f"expected {QC_EXPECTED_ROWS}"
        )
    keys = [(r["YR"], r["WN"]) for r in rows]
    if len(set(keys)) != len(keys):
        seen: set[tuple[int, int]] = set()
        for key in keys:
            if key in seen:
                raise ValueError(f"duplicate week key {key}")
            seen.add(key)
    if keys != sorted(keys):
        raise ValueError("rows are not in chronological (YR, WN) order")
    want = {
        (y, w)
        for y in range(QC_FIRST_YEAR, QC_LAST_YEAR + 1)
        for w in range(1, 53)
    }
    if set(keys) != want:
        missing = sorted(want - set(keys))
        raise ValueError(f"week coverage has gaps; first missing keys: {missing[:5]!r}")
    return rows


def qc_index(rows: list[dict]) -> dict[tuple[int, int], int]:
    """Map each (YR, WN) key to its position 0..831 in rows order."""
    index: dict[tuple[int, int], int] = {}
    for pos, row in enumerate(rows):
        key = (row["YR"], row["WN"])
        if key in index:
            raise ValueError(f"duplicate week key {key}")
        index[key] = pos
    return index


def workbook_sha256(workbook_path: str | Path) -> str:
    """Return the hex SHA256 of the workbook file bytes."""
    path = Path(workbook_path)
    if not path.is_file():
        raise FileNotFoundError(f"workbook not found: {path}")
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
