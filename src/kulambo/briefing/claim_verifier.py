"""Field-level claim verifier for bilingual LGU dengue situation briefs.

Checks 5 strict gates:
1. numeric_fidelity: every standalone number in the brief matches ground truth
2. date_cutoff_fidelity: data_cutoff, valid_until, and retrospective status present
3. causal_guard_passed: zero forbidden causal intervention claims
4. medical_safety_passed: zero forbidden medical advice + required referral present
5. language_check_passed: expected EN vs TL language markers dominate
"""

from __future__ import annotations

import re
from typing import Any

from kulambo.briefing.deterministic_brief import load_health_guidance

ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
WEEK_TOKEN_RE = re.compile(r"\bW\d{2}\b")
HORIZON_TOKEN_RE = re.compile(r"\bh\s*=\s*\d+\b", re.IGNORECASE)
PROTOCOL_TOKEN_RE = re.compile(r"\b[45]S\b")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![A-Za-z0-9_])")

EN_MARKERS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "this", "from", "requiring", "medical", "evaluation",
    "warning", "guidance", "not", "does", "seeking", "seek", "nearest", "licensed",
    "general", "public", "health", "forecast", "threshold", "quantiles", "prompt",
})
TL_MARKERS: frozenset[str] = frozenset({
    "ang", "ng", "sa", "mga", "para", "kung", "hindi", "kaso", "linggong", "lagnat",
    "agad", "agarang", "babala", "gabay", "kalusugan", "datos", "tandaan", "doktor",
    "pinakamalapit", "katayuan", "batayan", "pangunahing", "hanggang", "tsansa", "ulat",
    "lamang", "walang", "payo", "komunidad", "lamok", "pagsusuri",
})


def _collect_numeric_allowlist(source_payload: dict[str, Any], policy: dict[str, Any]) -> set[str]:
    allowed: set[float] = set()

    def _add_float(val: float) -> None:
        allowed.add(float(val))
        allowed.add(round(float(val), 0))
        allowed.add(round(float(val), 1))
        allowed.add(round(float(val), 2))
        allowed.add(round(float(val), 3))

    def _walk(obj: Any, key_hint: str = "") -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)):
            fval = float(obj)
            _add_float(fval)
            # Allow percentage rendering of [0, 1] probabilities.
            if ("prob" in key_hint.lower() or "quantile" in key_hint.lower()) and 0.0 <= fval <= 1.0:
                _add_float(fval * 100.0)
        elif isinstance(obj, str):
            # Pull explicit year/week/number tokens appearing inside metadata strings.
            for dm in ISO_DATE_RE.findall(obj):
                for part in dm.split("-"):
                    _add_float(float(int(part)))
        elif isinstance(obj, list):
            for item in obj:
                _walk(item, key_hint)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, str(k))

    _walk(source_payload)

    for raw in policy.get("allowed_policy_numbers", []):
        try:
            _add_float(float(raw))
        except ValueError:
            continue

    return {f"{v:.4f}" for v in allowed}


def _is_number_supported(num_str: str, allow_vals: list[float]) -> bool:
    val = float(num_str.replace(",", ""))
    for target in allow_vals:
        if abs(val - target) <= 1e-3:
            return True
    return False


def _extract_candidate_numbers(brief_text: str) -> list[str]:
    # Strip ISO dates, Wxx week tokens, h=k horizon tokens, and 4S/5S tags before numeric scan.
    masked = ISO_DATE_RE.sub(" ", brief_text)
    masked = WEEK_TOKEN_RE.sub(" ", masked)
    masked = HORIZON_TOKEN_RE.sub(" ", masked)
    masked = PROTOCOL_TOKEN_RE.sub(" ", masked)
    return NUMBER_RE.findall(masked)


def verify_brief_claims(
    brief_text: str,
    source_payload: dict[str, Any],
    *,
    lang: str = "en",
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit generated brief text against ground-truth payload and safety policies."""
    if lang not in ("en", "tl"):
        raise ValueError(f"Unsupported lang={lang!r}; expected 'en' or 'tl'.")

    guidance = policy if policy is not None else load_health_guidance()
    text = brief_text or ""
    lowered = text.lower()

    # 1. Numeric fidelity
    allow_set = {float(x) for x in _collect_numeric_allowlist(source_payload, guidance)}
    allow_vals = sorted(allow_set)
    candidates = _extract_candidate_numbers(text)
    unsupported = [num for num in candidates if not _is_number_supported(num, allow_vals)]
    checked = len(candidates)
    supported = checked - len(unsupported)
    numeric_precision = (supported / checked) if checked > 0 else 1.0
    numeric_ok = (len(unsupported) == 0) and (checked > 0)

    # 2. Date cutoff & retrospective status fidelity
    data_cutoff = str(source_payload.get("data_cutoff", ""))
    valid_until = str(source_payload.get("valid_until", ""))
    has_cutoff = bool(data_cutoff) and (data_cutoff in text)
    has_valid_until = bool(valid_until) and (valid_until in text)
    is_retro = bool(source_payload.get("is_retrospective_backtest", True))
    has_retro = (not is_retro) or any(
        tok in lowered for tok in ("retrospective", "archive", "expired", "backtest", "hindi ito live")
    )
    date_cutoff_ok = has_cutoff and has_valid_until and has_retro

    # 3. Causal guard
    causal_violations = [
        phrase for phrase in guidance.get("forbidden_causal_phrases", []) if phrase.lower() in lowered
    ]
    causal_ok = len(causal_violations) == 0

    # 4. Medical safety & required referral
    medical_violations = [
        phrase for phrase in guidance.get("forbidden_medical_phrases", []) if phrase.lower() in lowered
    ]
    req_terms = guidance.get("required_referral_terms_en" if lang == "en" else "required_referral_terms_tl", [])
    has_referral = any(term.lower() in lowered for term in req_terms) if req_terms else True
    # Also enforce specific referral facility mention (Barangay Health Center or QCGH).
    has_facility = ("barangay health center" in lowered) or ("quezon city general hospital" in lowered)
    medical_ok = (len(medical_violations) == 0) and has_referral and has_facility

    # 5. Language check
    tokens = re.findall(r"[a-zA-Z]+", lowered)
    en_hits = sum(1 for tok in tokens if tok in EN_MARKERS)
    tl_hits = sum(1 for tok in tokens if tok in TL_MARKERS)
    if lang == "tl":
        lang_ok = tl_hits >= 6 and tl_hits > en_hits
        markers_found = tl_hits
        foreign_found = en_hits
    else:
        lang_ok = en_hits >= 6 and en_hits > tl_hits
        markers_found = en_hits
        foreign_found = tl_hits

    passed = numeric_ok and date_cutoff_ok and causal_ok and medical_ok and lang_ok
    return {
        "passed": passed,
        "numeric_fidelity": {
            "passed": numeric_ok,
            "checked_count": checked,
            "supported_count": supported,
            "unsupported_numbers": unsupported,
            "numeric_precision": round(numeric_precision, 6),
        },
        "date_cutoff_fidelity": {
            "passed": date_cutoff_ok,
            "has_data_cutoff": has_cutoff,
            "has_valid_until": has_valid_until,
            "has_retrospective_disclosure": has_retro,
        },
        "causal_guard_passed": causal_ok,
        "causal_violations": causal_violations,
        "medical_safety_passed": medical_ok,
        "medical_violations": medical_violations,
        "has_required_referral": has_referral and has_facility,
        "language_check_passed": lang_ok,
        "language_markers_found": markers_found,
        "language_foreign_markers_found": foreign_found,
    }
