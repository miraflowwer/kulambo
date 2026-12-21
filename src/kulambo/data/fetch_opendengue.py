"""OpenDengue Raw V1.4 fetcher and parser.

Strictly excludes OpenDengue gap-filled model estimates (Nature 2026,
10.5281/zenodo.23973357) to prevent synthetic-imputation contamination.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from kulambo.config import DATA_RAW_DIR, EXCLUDED_GAPFILLED_DOIS

OPENDENGUE_V1_4_SEA_URL = (
    "https://github.com/OpenDengue/master-repo/raw/main/assets/"
    "Temporal_extract_East_Southeast_Asia_V1_4.zip"
)
OPENDENGUE_V1_4_SOURCES_URL = (
    "https://github.com/OpenDengue/master-repo/raw/main/data/raw_data/sourcedata_V1.4.csv"
)


def assert_not_gapfilled_source(identifier: str) -> None:
    """Reject Nature 2026 gap-filled dataset identifiers."""
    low = identifier.strip().lower()
    for bad in EXCLUDED_GAPFILLED_DOIS:
        if bad.lower() in low:
            raise ValueError(f"Gap-filled OpenDengue source is strictly excluded from targets: {identifier}")
    if "gap_filled" in low or "gap-filled" in low or "imputed_monthly" in low:
        raise ValueError(f"Gap-filled OpenDengue asset is strictly excluded from targets: {identifier}")


def download_opendengue_sea_v1_4(
    dest_dir: Path = DATA_RAW_DIR / "opendengue",
    url: str = OPENDENGUE_V1_4_SEA_URL,
) -> dict[str, Any]:
    """Download OpenDengue Raw V1.4 East & Southeast Asia zip into gitignored data/raw/."""
    assert_not_gapfilled_source(url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / "Temporal_extract_East_Southeast_Asia_V1_4.zip"
    urllib.request.urlretrieve(url, out_path)
    raw = out_path.read_bytes()
    return {
        "path": str(out_path),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _parse_float_or_none(val: str | None) -> float | None:
    s = (val or "").strip()
    if s in ("", "NA", "NaN", "null"):
        return None
    f = float(s)
    return None if (math.isnan(f) or math.isinf(f)) else f


def parse_opendengue_csv_rows(csv_text: str, source_version: str = "V1.4") -> list[dict[str, Any]]:
    """Parse raw OpenDengue CSV text preserving explicit start/end dates and NaN != 0."""
    assert_not_gapfilled_source(source_version)
    reader = csv.DictReader(io.StringIO(csv_text))
    rows: list[dict[str, Any]] = []
    for r in reader:
        start = (r.get("calendar_start_date") or "").strip()
        end = (r.get("calendar_end_date") or "").strip()
        adm0 = (r.get("adm_0_name") or "").strip().upper()
        adm1 = (r.get("adm_1_name") or "").strip().upper()
        adm2 = (r.get("adm_2_name") or "").strip().upper()
        t_res = (r.get("T_res") or "").strip().lower()
        cal_sys = "monthly" if t_res == "month" else "iso_mon_sun"
        entity = f"OD_{adm0}" + (f"_{adm1}" if adm1 else "") + (f"_{adm2}" if adm2 else "")
        rows.append({
            "entity_id": entity.replace(" ", "_"),
            "adm_0_name": adm0,
            "adm_1_name": adm1,
            "adm_2_name": adm2,
            "admin_level": "adm2" if adm2 else ("adm1" if adm1 else "national"),
            "country_iso3": (r.get("adm_0_code") or adm0[:3]).strip(),
            "calendar_system": cal_sys,
            "raw_week_id": f"{start}_to_{end}",
            "period_start": start,
            "period_end": end,
            "observation_date": end,
            "published_at": end,
            "available_at": end,
            "revision_id": source_version,
            "forecast_origin": None,
            "source_id": f"opendengue_raw_{source_version.lower()}",
            "case_count": _parse_float_or_none(r.get("dengue_total")),
            "t_res": t_res,
            "uuid": (r.get("UUID") or "").strip(),
        })
    return rows


def load_opendengue_zip(zip_path: Path, source_version: str = "V1.4") -> list[dict[str, Any]]:
    """Read raw OpenDengue CSV directly from a downloaded zip archive."""
    assert_not_gapfilled_source(str(zip_path))
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV file found inside {zip_path}")
        text = zf.read(csv_names[0]).decode("utf-8-sig")
    return parse_opendengue_csv_rows(text, source_version=source_version)
