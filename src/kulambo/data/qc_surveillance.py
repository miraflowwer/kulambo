"""Descriptive historical Quezon City 142-barangay & District 1-6 summaries.

Strictly decoupled from weekly forecasting: never interpolates annual barangay
totals into weekly labels. Reports BOTH raw case counts and PSA 2024 POPCEN
population-adjusted incidence per 100,000.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path
from typing import Any

from kulambo.config import (
    PSA_PSGC_CSV,
    QC_BARANGAY_COUNT,
    QC_POPULATION_2024,
    UPRI_NOAH_BRGY_CSV,
)

# Verified UPRI-NOAH v1.1.0 -> PSA PSGC 2Q 2026 normalized barangay name aliases
VERIFIED_BARANGAY_ALIASES: dict[str, str] = {
    "ns amoranto gintong silahis": "ns amoranto",
    "new era constitution hills": "new era",
    "pasong putik proper pasong putik": "pasong putik proper",
    "santo domingo matalahib": "santo domingo",
}


def repair_utf8_mojibake(name: str) -> str:
    """Repair UTF-8 text accidentally decoded as Latin-1 (e.g. 'DoÃ±a' -> 'Doña')."""
    text = name or ""
    if "Ã" in text or "Â" in text:
        try:
            return text.encode("latin-1").decode("utf-8")
        except UnicodeError:
            return text
    return text


def _norm_brgy_name(name: str) -> str:
    text = repair_utf8_mojibake(name)
    raw = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in raw if not unicodedata.combining(ch))
    s = re.sub(r"\s+", " ", ascii_only.strip().lower())
    s = s.replace("sto.", "santo").replace("sta.", "santa")
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return s.strip()


def load_psa_qc_barangay_populations(psgc_csv: Path = PSA_PSGC_CSV) -> list[dict[str, Any]]:
    """Load official PSA 2024 POPCEN counts for all 142 Quezon City barangays."""
    rows: list[dict[str, Any]] = []
    with psgc_csv.open(encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        pop_col = next((c for c in (reader.fieldnames or []) if "2024" in c and "Population" in c), None)
        if pop_col is None:
            raise ValueError(f"Could not find 2024 Population column in {psgc_csv}")
        for r in reader:
            code = (r.get("10-digit PSGC") or "").strip()
            lvl = (r.get("Geographic Level") or "").strip()
            if code.startswith("13813") and lvl == "Bgy":
                raw_pop = re.sub(r"[^0-9]", "", r.get(pop_col) or "")
                pop = int(raw_pop) if raw_pop else 0
                rows.append({
                    "psgc_10": code,
                    "barangay": (r.get("Name") or "").strip(),
                    "barangay_norm": _norm_brgy_name(r.get("Name") or ""),
                    "population_2024": pop,
                })
    if len(rows) != QC_BARANGAY_COUNT:
        raise ValueError(f"Expected {QC_BARANGAY_COUNT} QC barangays in PSA CSV, got {len(rows)}")
    total = sum(r["population_2024"] for r in rows)
    if total != QC_POPULATION_2024:
        raise ValueError(f"QC barangay population sum mismatch: got {total}, expected {QC_POPULATION_2024}")
    return rows


def load_upri_annual_barangay_cases(brgy_csv: Path = UPRI_NOAH_BRGY_CSV) -> list[dict[str, Any]]:
    """Load UPRI-NOAH annual 142-barangay cases verbatim (preserving blanks as None)."""
    rows: list[dict[str, Any]] = []
    with brgy_csv.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rec: dict[str, Any] = {
                "ADM4_PCODE": (r.get("ADM4_PCODE") or "").strip(),
                "barangay": (r.get("Barangay") or "").strip(),
                "barangay_norm": _norm_brgy_name(r.get("Barangay") or ""),
                "data_role": "descriptive_annual_surveillance_only",
            }
            for k, v in r.items():
                if k.startswith("DC_"):
                    s = (v or "").strip().replace(",", "")
                    rec[k] = None if s in ("", "NA", "NaN") else float(s)
            rows.append(rec)
    return rows


def build_barangay_incidence_summary(
    year: int,
    brgy_rows: list[dict[str, Any]] | None = None,
    pop_rows: list[dict[str, Any]] | None = None,
    district_map: dict[str, int] | None = None,
    strict_142_match: bool = True,
) -> list[dict[str, Any]]:
    """Build descriptive annual barangay summary with raw counts and cases per 100k.

    When ``strict_142_match=True`` (default), enforces 142/142 non-null PSA 2024
    populations, zero duplicate PSGC matches, and zero orphan PSA barangays.
    """
    col = f"DC_{year}"
    brows = brgy_rows if brgy_rows is not None else load_upri_annual_barangay_cases()
    prows = pop_rows if pop_rows is not None else load_psa_qc_barangay_populations()
    pop_by_norm = {p["barangay_norm"]: p for p in prows}

    summary: list[dict[str, Any]] = []
    unmatched_upri: list[str] = []
    matched_psgc: set[str] = set()
    dup_psgc: list[str] = []
    for b in brows:
        canon_norm = VERIFIED_BARANGAY_ALIASES.get(b["barangay_norm"], b["barangay_norm"])
        p = pop_by_norm.get(canon_norm)
        if p is None:
            unmatched_upri.append(str(b["barangay"]))
        else:
            psgc_code = str(p["psgc_10"])
            if psgc_code in matched_psgc:
                dup_psgc.append(psgc_code)
            matched_psgc.add(psgc_code)
        cases = b.get(col)
        pop = p["population_2024"] if p else None
        per_100k = (cases / pop * 100_000.0) if (cases is not None and pop and pop > 0) else None
        display_name = repair_utf8_mojibake(str(b["barangay"]))
        if p is not None and ("Ã" in display_name or "Â" in display_name):
            display_name = repair_utf8_mojibake(str(p["barangay"]))
        summary.append({
            "year": year,
            "ADM4_PCODE": b["ADM4_PCODE"],
            "psgc_10": p["psgc_10"] if p else None,
            "barangay": display_name,
            "district": district_map.get(canon_norm) if district_map else None,
            "case_count": cases,
            "population_2024": pop,
            "incidence_per_100k": round(per_100k, 2) if per_100k is not None else None,
            "data_role": "descriptive_annual_surveillance_only",
        })

    if strict_142_match:
        orphan_psa = [p["barangay"] for p in prows if str(p["psgc_10"]) not in matched_psgc]
        if (
            len(summary) != QC_BARANGAY_COUNT
            or len(prows) != QC_BARANGAY_COUNT
            or unmatched_upri
            or dup_psgc
            or orphan_psa
        ):
            raise ValueError(
                f"Barangay PSA join failed strict {QC_BARANGAY_COUNT}/{QC_BARANGAY_COUNT} check: "
                f"n_upri={len(summary)}, n_psa={len(prows)}, unmatched_upri={unmatched_upri}, "
                f"dup_psgc={dup_psgc}, orphan_psa={orphan_psa}"
            )
    return summary


def build_district_summary(
    barangay_summary: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate barangay summaries to Legislative Districts 1-6 (raw + per 100k)."""
    agg: dict[int, dict[str, Any]] = {}
    for row in barangay_summary:
        d = row.get("district")
        if d is None:
            continue
        bucket = agg.setdefault(int(d), {
            "district": int(d),
            "year": row["year"],
            "n_barangays": 0,
            "n_reporting": 0,
            "case_count": 0.0,
            "population_2024": 0,
            "data_role": "descriptive_annual_surveillance_only",
        })
        bucket["n_barangays"] += 1
        if row.get("case_count") is not None:
            bucket["case_count"] += float(row["case_count"])
            bucket["n_reporting"] += 1
        if row.get("population_2024") is not None:
            bucket["population_2024"] += int(row["population_2024"])

    out: list[dict[str, Any]] = []
    for d in sorted(agg):
        b = agg[d]
        pop = b["population_2024"]
        b["incidence_per_100k"] = round(b["case_count"] / pop * 100_000.0, 2) if pop > 0 else None
        out.append(b)
    return out


def compute_weekly_vs_annual_reconciliation(
    weekly_qc_rows: list[dict[str, Any]],
    brgy_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute verbatim annual deltas between weekly QC sums and 142-barangay sums."""
    wk_sum: dict[int, float] = {}
    wk_n: dict[int, int] = {}
    for r in weekly_qc_rows:
        y = int(r["YR"])
        c = r.get("case_count")
        wk_n[y] = wk_n.get(y, 0) + 1
        if c is not None:
            wk_sum[y] = wk_sum.get(y, 0.0) + float(c)

    out: list[dict[str, Any]] = []
    for y in sorted(wk_n):
        col = f"DC_{y}"
        b_vals = [b[col] for b in brgy_rows if b.get(col) is not None]
        b_miss = sum(1 for b in brgy_rows if b.get(col) is None)
        b_total = sum(float(v) for v in b_vals)
        w_total = wk_sum.get(y, 0.0)
        delta = w_total - b_total
        rel_pct = (delta / b_total * 100.0) if b_total > 0 else None
        out.append({
            "year": y,
            "weekly_n_blocks": wk_n[y],
            "weekly_sum": round(w_total, 2),
            "barangay_non_null": len(b_vals),
            "barangay_missing": b_miss,
            "barangay_sum": round(b_total, 2),
            "delta_weekly_minus_brgy": round(delta, 2),
            "rel_delta_pct": round(rel_pct, 2) if rel_pct is not None else None,
        })
    return out


def disaggregate_annual_to_weekly(*args: Any, **kwargs: Any) -> None:
    """Explicit guardrail: annual barangay totals must NEVER become weekly labels."""
    raise ValueError(
        "Forbidden: annual 142-barangay totals are strictly descriptive and must NEVER "
        "be interpolated or disaggregated into weekly forecasting labels."
    )
