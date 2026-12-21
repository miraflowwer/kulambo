"""Deterministic LGU dengue bulletin extractor (pure stdlib; optional pdfplumber).

Extracts strictly observed values into `LguBulletinRecord`. Absent fields are
returned as `None` (never coerced to 0, never guessed). Blocks Tier 2 PII
unless `redaction_audit=True` is explicitly requested.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from kulambo.briefing.pii_guard import assert_no_tier2_pii, scan_text_for_pii

MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

ISO_DATE_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
MONTH_DAY_YEAR_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(\d{1,2}),?\s+(20\d{2})\b",
    re.IGNORECASE,
)
DATE_RANGE_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2})"
    r"(?:,?\s*(20\d{2}))?\s*(?:to|through|thru|[-–])\s*"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2}),?\s*(20\d{2})\b",
    re.IGNORECASE,
)
ISO_RANGE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\s*(?:to|through|thru|[-–])\s*(20\d{2}-\d{2}-\d{2})\b", re.IGNORECASE)

CUMULATIVE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:cumulative(?:[ \t]+dengue)?[ \t]+(?:cases?|total)|total(?:[ \t]+cumulative)?[ \t]+(?:dengue[ \t]+)?cases?|"
        r"kabuuang[ \t]+(?:bilang[ \t]+ng[ \t]+)?(?:mga[ \t]+)?kaso(?:[ \t]+ng[ \t]+dengue)?|dengue[ \t]+cases?[ \t]+total)"
        r"[ \t]*(?:[:=\-–]|\b(?:is|reached|stood[ \t]+at|ay|umabot[ \t]+sa|na)\b)?[ \t]*(\d{1,3}(?:,\d{3})+|\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(\d{1,3}(?:,\d{3})+|\d+)[ \t]+(?:cumulative|total)[ \t]+(?:dengue[ \t]+)?cases?\b",
        re.IGNORECASE,
    ),
)

WEEKLY_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:weekly[ \t]+(?:dengue[ \t]+)?cases?|new[ \t]+cases?[ \t]+(?:this|for[ \t]+the)[ \t]+week|"
        r"cases?[ \t]+(?:for|in)[ \t]+(?:this|the)[ \t]+week|lingguhang[ \t]+(?:bilang[ \t]+ng[ \t]+)?kaso|"
        r"bagong[ \t]+kaso[ \t]+ngayong[ \t]+linggo|cases?[ \t]+this[ \t]+week)"
        r"[ \t]*(?:[:=\-–]|\b(?:is|at|ay|na)\b)?[ \t]*(\d{1,3}(?:,\d{3})+|\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(\d{1,3}(?:,\d{3})+|\d+)[ \t]+(?:new[ \t]+)?(?:dengue[ \t]+)?cases?[ \t]+(?:reported[ \t]+)?(?:this|for[ \t]+the)[ \t]+week\b",
        re.IGNORECASE,
    ),
)

DEATHS_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:deaths?|fatalities|mortality|dengue[ \t]+deaths?|nasawi|namatay)"
        r"[ \t]*(?:[:=\-–]|\b(?:count|total|is|at|ay)\b)?[ \t]*(\d{1,3}(?:,\d{3})+|\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(\d{1,3}(?:,\d{3})+|\d+)[ \t]+(?:dengue[- ]related[ \t]+)?(?:deaths?|fatalities|nasawi)\b",
        re.IGNORECASE,
    ),
)

PUBLISHED_DATE_RE = re.compile(
    r"(?:published|issued|released|date\s+issued|petsa)\s*[:=\-–]\s*"
    r"(20\d{2}-\d{2}-\d{2}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2},?\s+20\d{2})",
    re.IGNORECASE,
)

TOP_BRGY_SECTION_RE = re.compile(
    r"(?:top\s+barangays?|affected\s+barangays?|priority\s+barangays?|nangungunang\s+barangay|mga\s+barangay)"
    r"\s*[:=\-–]\s*([^\n]+)",
    re.IGNORECASE,
)

DENGUE_MENTION_RE = re.compile(r"\bdengue\b", re.IGNORECASE)


@dataclass
class LguBulletinRecord:
    source_org: str | None = None
    published_date: str | None = None
    reporting_period_start: str | None = None
    reporting_period_end: str | None = None
    geography: str | None = None
    cumulative_cases: int | None = None
    weekly_cases: int | None = None
    deaths: int | None = None
    top_barangays: list[str] = field(default_factory=list)
    warning_status: str | None = None
    parse_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_whitespace(text: str) -> str:
    # Collapse OCR line-wrap noise while keeping line breaks for section cues.
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in (text or "").replace("\r\n", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln)


def _parse_int(raw: str) -> int:
    return int(raw.replace(",", "").strip())


def _safe_iso(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _parse_single_date(raw: str) -> str | None:
    m_iso = ISO_DATE_RE.search(raw)
    if m_iso:
        return _safe_iso(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
    m_mdy = MONTH_DAY_YEAR_RE.search(raw)
    if m_mdy:
        mon = MONTH_MAP.get(m_mdy.group(1).lower())
        if mon is not None:
            return _safe_iso(int(m_mdy.group(3)), mon, int(m_mdy.group(2)))
    return None


def _extract_source_org(text: str) -> str | None:
    explicit = re.search(r"^(?:source|agency|office|issuer|mula\s+sa)\s*[:=\-–]\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    if explicit:
        return explicit.group(1).strip().rstrip(".")
    lowered = text.lower()
    if "qcesd" in lowered or "quezon city epidemiology" in lowered:
        return "QCESD"
    if "quezon city health department" in lowered or "qchd" in lowered:
        return "QCHD"
    if "department of health" in lowered or re.search(r"\bdoh\b", lowered):
        return "DOH"
    if "upri-noah" in lowered or "upri noah" in lowered:
        return "UPRI-NOAH"
    return None


def _extract_geography(text: str) -> str | None:
    lowered = text.lower()
    if "quezon city" in lowered or re.search(r"\bqc\b", lowered):
        return "Quezon City"
    if "metro manila" in lowered or re.search(r"\bncr\b", lowered):
        return "NCR"
    if "philippines" in lowered or "pilipinas" in lowered:
        return "Philippines"
    return None


def _extract_warning_status(text: str) -> str | None:
    lowered = text.lower()
    # Explicit normal/below-alert phrases take precedence over substring 'alert'.
    if re.search(r"\bstatus\s*:\s*normal\b|\bnormal\s+(?:level|status)\b|\bbelow\s+alert\b|\bwithin\s+normal\b", lowered):
        return "normal"
    # Highest severity check next.
    if re.search(r"\boutbreak\s+declared\b|\bdeclared\s+(?:a\s+)?dengue\s+outbreak\b|\bideklara\s+ang\s+outbreak\b|\bstate\s+of\s+outbreak\b", lowered):
        return "outbreak_declared"
    if re.search(r"\bepidemic\s+(?:threshold\s+exceeded|status|level)\b|\bstatus\s*:\s*epidemic\b|\bepidemic\b", lowered):
        return "epidemic"
    if re.search(r"\balert\s+(?:threshold\s+exceeded|status|level)\b|\bstatus\s*:\s*alert\b|\balert\b|\bbabala\b", lowered):
        return "alert"
    return None


def _extract_top_barangays(text: str) -> list[str]:
    m = TOP_BRGY_SECTION_RE.search(text)
    if not m:
        return []
    raw_list = m.group(1).strip().rstrip(".")
    # Remove trailing count annotations like "(412 cases)" or "123".
    parts = re.split(r"[,;/]|(?:\s+and\s+)|(?:\s+at\s+)", raw_list)
    cleaned: list[str] = []
    for part in parts:
        item = re.sub(r"\([^)]*\)", "", part)
        item = re.sub(r"\b(?:brgy\.?|barangay)\b", "", item, flags=re.IGNORECASE)
        item = re.sub(r"[:=\-–]\s*\d[\d,]*.*$", "", item)
        item = re.sub(r"\b\d[\d,]*\s*(?:cases?|kaso)?\b", "", item, flags=re.IGNORECASE)
        item = re.sub(r"\s+", " ", item).strip(" .:-")
        if item and len(item) >= 2 and item not in cleaned:
            cleaned.append(item)
    return cleaned


def _extract_date_ranges(text: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for m in ISO_RANGE_RE.finditer(text):
        s_iso = _parse_single_date(m.group(1))
        e_iso = _parse_single_date(m.group(2))
        if s_iso and e_iso and (s_iso, e_iso) not in found:
            found.append((s_iso, e_iso))

    for m in DATE_RANGE_RE.finditer(text):
        end_year = int(m.group(6))
        start_year = int(m.group(3)) if m.group(3) else end_year
        s_mon = MONTH_MAP.get(m.group(1).lower())
        e_mon = MONTH_MAP.get(m.group(4).lower())
        if s_mon is None or e_mon is None:
            continue
        s_iso = _safe_iso(start_year, s_mon, int(m.group(2)))
        e_iso = _safe_iso(end_year, e_mon, int(m.group(5)))
        if s_iso and e_iso and (s_iso, e_iso) not in found:
            found.append((s_iso, e_iso))
    return found


def _extract_all_ints(text: str, patterns: tuple[re.Pattern[str], ...]) -> list[int]:
    vals: list[int] = []
    for pat in patterns:
        for m in pat.finditer(text):
            val = _parse_int(m.group(1))
            if val not in vals:
                vals.append(val)
    return vals


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Optional pdfplumber wrapper; raises ImportError cleanly if pdfplumber is absent."""
    try:
        import pdfplumber  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "pdfplumber is optional and not installed. Pass plain text directly or install pdfplumber."
        ) from exc
    pages: list[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text:
                pages.append(page_text)
    return "\n".join(pages)


def extract_lgu_bulletin(
    text: str | None = None,
    *,
    pdf_path: Path | None = None,
    redaction_audit: bool = False,
) -> LguBulletinRecord:
    """Extract structured `LguBulletinRecord` deterministically from text or optional PDF."""
    raw_text = text if text is not None else ""
    if pdf_path is not None:
        raw_text = extract_text_from_pdf(pdf_path)

    warnings: list[str] = []
    if redaction_audit:
        pii_scan = scan_text_for_pii(raw_text)
        if pii_scan["has_pii"]:
            cats = sorted({str(f["category"]) for f in pii_scan["findings"]})
            warnings.append(f"pii_redacted_in_audit_mode:{','.join(cats)}")
            raw_text = str(pii_scan["redacted_preview"])
    else:
        assert_no_tier2_pii(raw_text)

    clean = _normalize_whitespace(raw_text)
    if not clean:
        return LguBulletinRecord(parse_warnings=["empty_input"])

    is_dengue = bool(DENGUE_MENTION_RE.search(clean))
    if not is_dengue:
        warnings.append("non_dengue_document")
        return LguBulletinRecord(
            source_org=_extract_source_org(clean),
            geography=_extract_geography(clean),
            parse_warnings=warnings,
        )

    pub_match = PUBLISHED_DATE_RE.search(clean)
    published_date = _parse_single_date(pub_match.group(1)) if pub_match else None

    ranges = _extract_date_ranges(clean)
    rep_start: str | None = None
    rep_end: str | None = None
    if len(ranges) == 1:
        rep_start, rep_end = ranges[0]
    elif len(ranges) > 1:
        warnings.append("conflicting_reporting_period")
        # Keep fields explicit as None when multiple conflicting periods exist.
        rep_start, rep_end = None, None
    else:
        warnings.append("missing_reporting_period")

    cum_vals = _extract_all_ints(clean, CUMULATIVE_RES)
    wk_vals = _extract_all_ints(clean, WEEKLY_RES)
    death_vals = _extract_all_ints(clean, DEATHS_RES)

    cumulative_cases: int | None = None
    if len(cum_vals) == 1:
        cumulative_cases = cum_vals[0]
    elif len(cum_vals) > 1:
        warnings.append("conflicting_cumulative_cases")
        cumulative_cases = None

    weekly_cases: int | None = None
    if len(wk_vals) == 1:
        weekly_cases = wk_vals[0]
    elif len(wk_vals) > 1:
        warnings.append("conflicting_weekly_cases")
        weekly_cases = None

    deaths: int | None = None
    if len(death_vals) == 1:
        deaths = death_vals[0]
    elif len(death_vals) > 1:
        warnings.append("conflicting_deaths")
        deaths = None

    if cumulative_cases is None and weekly_cases is None:
        warnings.append("missing_case_counts")
    if deaths is None:
        warnings.append("missing_deaths")

    return LguBulletinRecord(
        source_org=_extract_source_org(clean),
        published_date=published_date,
        reporting_period_start=rep_start,
        reporting_period_end=rep_end,
        geography=_extract_geography(clean),
        cumulative_cases=cumulative_cases,
        weekly_cases=weekly_cases,
        deaths=deaths,
        top_barangays=_extract_top_barangays(clean),
        warning_status=_extract_warning_status(clean),
        parse_warnings=warnings,
    )
