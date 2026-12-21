"""Reproducible verification, extraction, and stdlib parsing for UPRI-NOAH v1.1.0.

Enforces ODC-ODbL v1.0 verification and keeps all raw/extracted data inside
gitignored data/raw/. Never modifies or rescales raw case counts.
"""

from __future__ import annotations

import hashlib
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from kulambo.config import (
    QC_TIMEZONE,
    UPRI_NOAH_EXTRACTED_DIR,
    UPRI_NOAH_MD5,
    UPRI_NOAH_SHA256,
    UPRI_NOAH_SIZE_BYTES,
    UPRI_NOAH_XLSX,
    UPRI_NOAH_ZIP,
)
from kulambo.data.calendar import attach_calendar_metadata, resolve_timezone

_XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_letters_to_index(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch) - 64)
    return idx - 1


def _to_float_or_none(val: str) -> float | None:
    s = (val or "").strip()
    if s in ("", "NA", "NaN", "null", "None"):
        return None
    num = float(s)
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _to_int_or_none(val: str) -> int | None:
    num = _to_float_or_none(val)
    return None if num is None else int(round(num))


def verify_upri_noah_archive(
    zip_path: Path = UPRI_NOAH_ZIP,
    expected_size: int = UPRI_NOAH_SIZE_BYTES,
    expected_md5: str = UPRI_NOAH_MD5,
    expected_sha256: str = UPRI_NOAH_SHA256,
) -> dict[str, Any]:
    """Verify archive size, MD5, and SHA-256 checksums."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"UPRI-NOAH archive not found: {zip_path}")
    data = zip_path.read_bytes()
    size = len(data)
    md5 = hashlib.md5(data).hexdigest()
    sha256 = hashlib.sha256(data).hexdigest()
    if size != expected_size:
        raise ValueError(f"UPRI-NOAH size mismatch: got {size}, expected {expected_size}")
    if md5 != expected_md5:
        raise ValueError(f"UPRI-NOAH MD5 mismatch: got {md5}, expected {expected_md5}")
    if sha256 != expected_sha256:
        raise ValueError(f"UPRI-NOAH SHA-256 mismatch: got {sha256}, expected {expected_sha256}")
    return {"size_bytes": size, "md5": md5, "sha256": sha256, "path": str(zip_path)}


def extract_upri_noah_archive(
    zip_path: Path = UPRI_NOAH_ZIP,
    dest_dir: Path | None = None,
) -> Path:
    """Verify checksums, extract safely into data/raw/upri_noah, and confirm ODC-ODbL LICENSE."""
    verify_upri_noah_archive(zip_path)
    target = dest_dir if dest_dir is not None else UPRI_NOAH_EXTRACTED_DIR.parent
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)
    extracted = target / "dengue-environmental-dataset-main"
    lic_path = extracted / "LICENSE"
    if not lic_path.is_file():
        raise FileNotFoundError(f"Expected LICENSE file missing at {lic_path}")
    lic_text = lic_path.read_text(encoding="utf-8")
    if "ODC-ODbL" not in lic_text:
        raise ValueError("Unexpected LICENSE text in UPRI-NOAH archive (expected ODC-ODbL).")
    return extracted


def read_xlsx_sheet_rows(xlsx_path: Path, sheet_name: str) -> list[dict[str, str]]:
    """Parse an .xlsx sheet to list-of-dicts using pure Python stdlib."""
    with zipfile.ZipFile(xlsx_path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", _XLSX_NS):
                text = "".join(t.text or "" for t in si.iter(f"{{{_XLSX_NS['m']}}}t"))
                shared.append(text)
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {el.attrib["Id"]: el.attrib["Target"] for el in rels}
        rid_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        target_xml: str | None = None
        for sh in wb.findall(".//m:sheet", _XLSX_NS):
            if sh.attrib.get("name") == sheet_name:
                t = rel_map[sh.attrib[rid_attr]].lstrip("/")
                target_xml = t if t.startswith("xl/") else f"xl/{t}"
                break
        if target_xml is None:
            raise KeyError(f"Sheet {sheet_name!r} not found in {xlsx_path}")

        root = ET.fromstring(zf.read(target_xml))
        raw_rows: list[list[str]] = []
        for row in root.findall(".//m:sheetData/m:row", _XLSX_NS):
            vals: dict[int, str] = {}
            max_c = 0
            for cell in row.findall("m:c", _XLSX_NS):
                ref = cell.attrib.get("r", "A1")
                match = re.match(r"[A-Z]+", ref)
                cidx = _col_letters_to_index(match.group(0)) if match else 0
                max_c = max(max_c, cidx)
                ctype = cell.attrib.get("t", "")
                vel = cell.find("m:v", _XLSX_NS)
                if ctype == "s" and vel is not None and vel.text is not None:
                    val = shared[int(vel.text)]
                elif ctype == "inlineStr":
                    isel = cell.find("m:is", _XLSX_NS)
                    val = "".join(t.text or "" for t in isel.iter(f"{{{_XLSX_NS['m']}}}t")) if isel is not None else ""
                elif vel is not None and vel.text is not None:
                    val = vel.text
                else:
                    val = ""
                vals[cidx] = val
            raw_rows.append([vals.get(i, "") for i in range(max_c + 1)])

    if not raw_rows:
        return []
    header = raw_rows[0]
    out: list[dict[str, str]] = []
    for r in raw_rows[1:]:
        if any(cell.strip() != "" for cell in r):
            padded = r + [""] * max(0, len(header) - len(r))
            out.append(dict(zip(header, padded, strict=False)))
    return out


def load_qc_weekly_rows(xlsx_path: Path = UPRI_NOAH_XLSX) -> list[dict[str, Any]]:
    """Load QC Data sheet preserving verbatim DC_QC, NaN != 0, and provenance fields."""
    raw = read_xlsx_sheet_rows(xlsx_path, "QC Data")
    rows: list[dict[str, Any]] = []
    for r in raw:
        yr = _to_int_or_none(r["YR"])
        wn = _to_int_or_none(r["WN"])
        if yr is None or wn is None:
            continue
        base: dict[str, Any] = {
            "entity_id": "PH_QC",
            "admin_level": "city",
            "country_iso3": "PHL",
            "YR": yr,
            "WN": wn,
            "case_count": _to_float_or_none(r["DC_QC"]),
            "DC_QC": _to_float_or_none(r["DC_QC"]),
            "source_id": "upri_noah_dengue_env_v1_1_0",
            "revision_id": "v1.1.0",
        }
        for col in (
            "RF_NASA", "RF_PAGASA", "Temp_ERA5-Land", "TempMax_ERA5-Land",
            "TempMin_ERA5-Land", "RH_ERA5-Land", "RHMax_ERA5-Land", "RHMin_ERA5-Land",
            "Pressure_ERA5-Land", "VaporPressureSat_ERA5-Land",
            "VaporPressureAct_ERA5-Land", "SH_ERA5-Land",
            "Temp_PAGASA", "RH_PAGASA", "VaporPressureSat_PAGASA",
            "VaporPressureAct_PAGASA", "SH_PAGASA",
        ):
            base[col] = _to_float_or_none(r.get(col, ""))
        for fcol in ("FLAG_COVID", "FLAG_SINGLE_CELL_RF", "FLAG_PLAUSIBILITY", "FLAG_PRESSURE_SH_GAP"):
            base[fcol] = _to_int_or_none(r.get(fcol, ""))
        rec = attach_calendar_metadata(base, "upri_52block", yr, wn, QC_TIMEZONE)
        rec["published_at"] = rec["period_end"]
        rec["available_at"] = rec["period_end"]
        rec["forecast_origin"] = None
        rows.append(rec)
    return rows


def load_regional_weekly_rows(xlsx_path: Path = UPRI_NOAH_XLSX) -> list[dict[str, Any]]:
    """Load 17 Philippine regions sheet (2016-2025 excl. 2020-2021)."""
    raw = read_xlsx_sheet_rows(xlsx_path, "Regional Data")
    rows: list[dict[str, Any]] = []
    for r in raw:
        yr = _to_int_or_none(r["YR"])
        wn = _to_int_or_none(r["WN"])
        region = r["REGION"].strip()
        if yr is None or wn is None or not region:
            continue
        base: dict[str, Any] = {
            "entity_id": f"PH_REG_{region.replace(' ', '_')}",
            "region": region,
            "admin_level": "region",
            "country_iso3": "PHL",
            "YR": yr,
            "WN": wn,
            "case_count": _to_float_or_none(r["DC_DOH"]),
            "DC_DOH": _to_float_or_none(r["DC_DOH"]),
            "RF_HDX": _to_float_or_none(r.get("RF_HDX", "")),
            "Temp_ERA5-Land": _to_float_or_none(r.get("Temp_ERA5-Land", "")),
            "SH_ERA5-Land": _to_float_or_none(r.get("SH_ERA5-Land", "")),
            "FLAG_DEKADAL_APPROX": _to_int_or_none(r.get("FLAG_DEKADAL_APPROX", "")),
            "FLAG_PLAUSIBILITY": _to_int_or_none(r.get("FLAG_PLAUSIBILITY", "")),
            "source_id": "upri_noah_dengue_env_v1_1_0",
            "revision_id": "v1.1.0",
        }
        rec = attach_calendar_metadata(base, "upri_52block", yr, wn, QC_TIMEZONE)
        rec["published_at"] = rec["period_end"]
        rec["available_at"] = rec["period_end"]
        rec["forecast_origin"] = None
        rows.append(rec)
    return rows


def load_multi_setting_rows(xlsx_path: Path = UPRI_NOAH_XLSX) -> list[dict[str, Any]]:
    """Load 8 multi-setting OpenDengue series with per-country IANA timezones."""
    raw = read_xlsx_sheet_rows(xlsx_path, "Multi-Setting Data")
    rows: list[dict[str, Any]] = []
    for r in raw:
        yr = _to_int_or_none(r["YR"])
        wn = _to_int_or_none(r["WN"])
        setting = r["SETTING"].strip().upper()
        if yr is None or wn is None or not setting:
            continue
        tz = resolve_timezone(setting)
        base: dict[str, Any] = {
            "entity_id": f"MS_{setting.replace(' ', '_')}",
            "setting": setting,
            "admin_level": "national",
            "country_iso3": setting[:3],
            "YR": yr,
            "WN": wn,
            "case_count": _to_float_or_none(r["DC_OPENDENGUE"]),
            "DC_OPENDENGUE": _to_float_or_none(r["DC_OPENDENGUE"]),
            "RF_NASA": _to_float_or_none(r.get("RF_NASA", "")),
            "RF_ERA5-Land": _to_float_or_none(r.get("RF_ERA5-Land", "")),
            "Temp_ERA5-Land": _to_float_or_none(r.get("Temp_ERA5-Land", "")),
            "SH_ERA5-Land": _to_float_or_none(r.get("SH_ERA5-Land", "")),
            "Temp_MERRA2": _to_float_or_none(r.get("Temp_MERRA2", "")),
            "TempMax_MERRA2": _to_float_or_none(r.get("TempMax_MERRA2", "")),
            "TempMin_MERRA2": _to_float_or_none(r.get("TempMin_MERRA2", "")),
            "SH_MERRA2": _to_float_or_none(r.get("SH_MERRA2", "")),
            "FLAG_SINGLE_CELL_RF": _to_int_or_none(r.get("FLAG_SINGLE_CELL_RF", "")),
            "FLAG_TERMINAL_GAP": _to_int_or_none(r.get("FLAG_TERMINAL_GAP", "")),
            "FLAG_MERRA2_SH_LOW_COVERAGE": _to_int_or_none(r.get("FLAG_MERRA2_SH_LOW_COVERAGE", "")),
            "source_id": "upri_noah_dengue_env_v1_1_0",
            "revision_id": "v1.1.0",
        }
        rec = attach_calendar_metadata(base, "upri_52block", yr, wn, tz)
        rec["published_at"] = rec["period_end"]
        rec["available_at"] = rec["period_end"]
        rec["forecast_origin"] = None
        rows.append(rec)
    return rows
