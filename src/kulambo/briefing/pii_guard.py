"""RA 10173 / Tier 2 PII and small-cell (< 5 cases) scanner for LGU text inputs.

Pure Python stdlib. Never logs unredacted matches inside raised exceptions.
"""

from __future__ import annotations

import re
from typing import Any

ALLOWED_EMAIL_DOMAINS: tuple[str, ...] = (
    "users.noreply.github.com",
    "ateneo.edu",
    "example.com",
)

PH_MOBILE_COMPACT_RE = re.compile(r"(?<![\d.])(?:\+639|09)\d{9}(?!\d)")
PH_MOBILE_SEPARATED_RE = re.compile(r"(?<![\d.])(?:\+63\s*9|09)\d{2}[-\s]\d{3}[-\s]\d{4}(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

LINELIST_HEADER_RE = re.compile(
    r"\b(?:patient[_\s-]?name|full[_\s-]?name|date[_\s-]?of[_\s-]?birth|home[_\s-]?address|"
    r"residential[_\s-]?address|philhealth[_\s-]?(?:no|num|number|id)|case[_\s-]?id|"
    r"last[_\s-]?name|first[_\s-]?name|surname|birthday)\b",
    re.IGNORECASE,
)

# Small-cell (< 5) barangay-level count disclosures (e.g., "Brgy. Payatas: 3 cases").
SMALL_CELL_BRGY_RE = re.compile(
    r"\b(?:brgy\.?|barangay)\s+[A-Za-zÑñ][A-Za-zÑñ0-9 .'\-]{1,30}?"
    r"\s*(?:[:=\-–(]|\bwith\b|\breported\b|\bmay\b)\s*([0-4])\s*(?:cases?|kaso)\b",
    re.IGNORECASE,
)


def _redact_match(label: str, raw: str) -> str:
    if label == "small_cell_barangay":
        return "[REDACTED_SMALL_CELL_BARANGAY]"
    if label == "ph_mobile_number":
        return "[REDACTED_PHONE]"
    if label == "personal_email":
        return "[REDACTED_EMAIL]"
    if label == "linelist_header":
        return f"[REDACTED_HEADER:{raw.strip().lower().replace(' ', '_')}]"
    return "[REDACTED]"


def scan_text_for_pii(
    text: str,
    *,
    allow_email_domains: tuple[str, ...] = ALLOWED_EMAIL_DOMAINS,
) -> dict[str, Any]:
    """Scan text for Tier 2 PII and small-cell (< 5) barangay case disclosures."""
    findings: list[dict[str, Any]] = []
    redacted = text or ""

    # Replace longer separated phones first so compact matches do not duplicate substrings.
    spans_to_redact: list[tuple[int, int, str]] = []

    for m in PH_MOBILE_SEPARATED_RE.finditer(text):
        findings.append({"category": "ph_mobile_number", "start": m.start(), "end": m.end()})
        spans_to_redact.append((m.start(), m.end(), _redact_match("ph_mobile_number", m.group(0))))

    for m in PH_MOBILE_COMPACT_RE.finditer(text):
        if any(s <= m.start() and m.end() <= e for s, e, _ in spans_to_redact):
            continue
        findings.append({"category": "ph_mobile_number", "start": m.start(), "end": m.end()})
        spans_to_redact.append((m.start(), m.end(), _redact_match("ph_mobile_number", m.group(0))))

    for m in EMAIL_RE.finditer(text):
        addr = m.group(0).lower()
        if not any(addr.endswith("@" + dom.lower()) for dom in allow_email_domains):
            findings.append({"category": "personal_email", "start": m.start(), "end": m.end()})
            spans_to_redact.append((m.start(), m.end(), _redact_match("personal_email", m.group(0))))

    for m in LINELIST_HEADER_RE.finditer(text):
        findings.append({"category": "linelist_header", "start": m.start(), "end": m.end(), "term": m.group(0).lower()})
        spans_to_redact.append((m.start(), m.end(), _redact_match("linelist_header", m.group(0))))

    for m in SMALL_CELL_BRGY_RE.finditer(text):
        count_val = int(m.group(1))
        if 0 <= count_val < 5:
            findings.append({"category": "small_cell_barangay", "start": m.start(), "end": m.end(), "count": count_val})
            spans_to_redact.append((m.start(), m.end(), _redact_match("small_cell_barangay", m.group(0))))

    # Apply non-overlapping redactions right-to-left.
    spans_sorted = sorted(spans_to_redact, key=lambda x: (x[0], -(x[1] - x[0])))
    filtered: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, repl in spans_sorted:
        if start >= last_end:
            filtered.append((start, end, repl))
            last_end = end
    for start, end, repl in reversed(filtered):
        redacted = redacted[:start] + repl + redacted[end:]

    preview = redacted[:400]
    findings.sort(key=lambda item: (int(item["start"]), str(item["category"])))
    return {
        "has_pii": bool(findings),
        "findings": findings,
        "redacted_preview": preview,
    }


def assert_no_tier2_pii(text: str) -> None:
    """Raise ValueError if text contains RA 10173 / Tier 2 PII or small-cell disclosures."""
    res = scan_text_for_pii(text)
    if res["has_pii"]:
        categories = sorted({str(f["category"]) for f in res["findings"]})
        raise ValueError(
            f"RA 10173 / Tier 2 PII guard blocked input ({len(res['findings'])} finding(s); "
            f"categories={categories})."
        )
