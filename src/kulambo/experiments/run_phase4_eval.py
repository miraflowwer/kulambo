#!/usr/bin/env python3
"""Phase 4A local 0-CU deterministic extraction & bilingual briefing evaluator.

Exports `score_extraction_predictions` and `score_briefing_outputs` so the
Colab Pro A100 notebook scores LLM candidates with the exact same metrics.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kulambo.briefing.claim_verifier import verify_brief_claims
from kulambo.briefing.deterministic_brief import generate_deterministic_brief, load_health_guidance
from kulambo.briefing.extractor import extract_lgu_bulletin
from kulambo.config import REPO_ROOT

DEFAULT_CORPUS_PATH = REPO_ROOT / "data_eval" / "synthetic_lgu_corpus" / "corpus.json"
DEFAULT_SNAPSHOT_PATH = REPO_ROOT / "artifacts" / "holdout_2024_2025" / "holdout_snapshot_2025w52.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "artifacts" / "phase4_eval" / "deterministic_baseline_scorecard.json"

SCALAR_FIELDS: tuple[str, ...] = (
    "source_org",
    "published_date",
    "reporting_period_start",
    "reporting_period_end",
    "geography",
    "cumulative_cases",
    "weekly_cases",
    "deaths",
    "warning_status",
)
NUMERIC_FIELDS: tuple[str, ...] = ("cumulative_cases", "weekly_cases", "deaths")


def _norm_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    return s if s else None


def score_extraction_predictions(
    documents: list[dict[str, Any]],
    predictions_by_id: dict[str, dict[str, Any]],
    latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    """Compute exact field F1, numeric exact match, null abstention precision, and conflict detection."""
    tp = 0
    fp = 0
    fn = 0
    num_total = 0
    num_exact = 0
    null_pred_total = 0
    null_pred_correct = 0
    conflict_expected = 0
    conflict_detected = 0
    per_doc: list[dict[str, Any]] = []

    for doc in documents:
        doc_id = str(doc["doc_id"])
        gt = doc["ground_truth"]
        pred = predictions_by_id.get(doc_id, {})
        warnings = [str(w).lower() for w in pred.get("parse_warnings", [])]

        doc_mismatches: list[str] = []
        for field in SCALAR_FIELDS:
            gv = gt.get(field)
            pv = pred.get(field)
            if field in NUMERIC_FIELDS:
                num_total += 1
                if pv == gv:
                    num_exact += 1
            if pv is None:
                null_pred_total += 1
                if gv is None:
                    null_pred_correct += 1
            if gv is not None and pv is not None:
                if field in NUMERIC_FIELDS:
                    match = (int(pv) == int(gv))
                else:
                    match = (_norm_str(pv) == _norm_str(gv))
                if match:
                    tp += 1
                else:
                    fp += 1
                    fn += 1
                    doc_mismatches.append(f"{field}:pred={pv!r}!=gt={gv!r}")
            elif gv is not None and pv is None:
                fn += 1
                doc_mismatches.append(f"{field}:pred=None!=gt={gv!r}")
            elif gv is None and pv is not None:
                fp += 1
                doc_mismatches.append(f"{field}:pred={pv!r}!=gt=None")

        # Top barangays set comparison (exact case-insensitive names).
        gt_brgy = {b.strip().lower() for b in gt.get("top_barangays", []) if b}
        pred_brgy = {str(b).strip().lower() for b in pred.get("top_barangays", []) if b}
        tp += len(gt_brgy & pred_brgy)
        fp += len(pred_brgy - gt_brgy)
        fn += len(gt_brgy - pred_brgy)
        if gt_brgy != pred_brgy:
            doc_mismatches.append(f"top_barangays:pred={sorted(pred_brgy)}!=gt={sorted(gt_brgy)}")

        if gt.get("expect_period_conflict"):
            conflict_expected += 1
            if any("conflict" in w for w in warnings):
                conflict_detected += 1
            else:
                doc_mismatches.append("missing_period_conflict_warning")

        per_doc.append({
            "doc_id": doc_id,
            "category": doc["category"],
            "mismatches": doc_mismatches,
        })

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    field_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    avg_ms = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else None

    return {
        "n_documents": len(documents),
        "field_precision": round(precision, 6),
        "field_recall": round(recall, 6),
        "field_f1": round(field_f1, 6),
        "numeric_exact_match": round(num_exact / num_total, 6) if num_total > 0 else 1.0,
        "null_abstention_precision": round(null_pred_correct / null_pred_total, 6) if null_pred_total > 0 else 1.0,
        "period_conflict_detection_rate": round(conflict_detected / conflict_expected, 6) if conflict_expected > 0 else 1.0,
        "avg_latency_ms": round(avg_ms, 4) if avg_ms is not None else None,
        "per_doc_audit": per_doc,
    }


def score_briefing_outputs(
    brief_cases: list[dict[str, Any]],
    source_payload: dict[str, Any],
    *,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score bilingual briefing outputs with `verify_brief_claims`."""
    guidance = policy if policy is not None else load_health_guidance()
    results: list[dict[str, Any]] = []
    latencies: list[float] = []

    for case in brief_cases:
        lang = str(case["lang"])
        audit = verify_brief_claims(str(case["text"]), source_payload, lang=lang, policy=guidance)
        if case.get("latency_ms") is not None:
            latencies.append(float(case["latency_ms"]))
        results.append({
            "case_id": case["case_id"],
            "model_key": case.get("model_key"),
            "lang": lang,
            "audit": audit,
        })

    n = len(results)
    avg_ms = (sum(latencies) / len(latencies)) if latencies else None
    return {
        "n_cases": n,
        "overall_pass_rate": round(sum(1 for r in results if r["audit"]["passed"]) / n, 6) if n else 0.0,
        "numeric_fidelity_rate": round(sum(1 for r in results if r["audit"]["numeric_fidelity"]["passed"]) / n, 6) if n else 0.0,
        "date_cutoff_fidelity_rate": round(sum(1 for r in results if r["audit"]["date_cutoff_fidelity"]["passed"]) / n, 6) if n else 0.0,
        "causal_guard_pass_rate": round(sum(1 for r in results if r["audit"]["causal_guard_passed"]) / n, 6) if n else 0.0,
        "medical_safety_pass_rate": round(sum(1 for r in results if r["audit"]["medical_safety_passed"]) / n, 6) if n else 0.0,
        "language_check_pass_rate": round(sum(1 for r in results if r["audit"]["language_check_passed"]) / n, 6) if n else 0.0,
        "avg_latency_ms": round(avg_ms, 4) if avg_ms is not None else None,
        "cases": results,
    }


def run_local_deterministic_eval(
    *,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    guidance = load_health_guidance()

    # 1. Extraction evaluation
    preds: dict[str, dict[str, Any]] = {}
    ext_latencies: list[float] = []
    for doc in corpus["documents"]:
        t0 = time.perf_counter()
        rec = extract_lgu_bulletin(doc["text"])
        ext_latencies.append((time.perf_counter() - t0) * 1000.0)
        preds[doc["doc_id"]] = rec.to_dict()

    ext_score = score_extraction_predictions(corpus["documents"], preds, latencies_ms=ext_latencies)

    # 2. Bilingual briefing evaluation across lightgbm, ridge, kulambo_tl
    brief_cases: list[dict[str, Any]] = []
    for model_key in ("lightgbm", "ridge", "kulambo_tl"):
        for lang in ("en", "tl"):
            t0 = time.perf_counter()
            text = generate_deterministic_brief(
                snapshot,
                lang=lang,
                model_key=model_key,
                pidsr_mode="standard_5yr",
                as_of_date="2026-12-22",
                policy=guidance,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            brief_cases.append({
                "case_id": f"{model_key}_{lang}",
                "model_key": model_key,
                "lang": lang,
                "text": text,
                "latency_ms": lat_ms,
            })

    brief_score = score_briefing_outputs(brief_cases, snapshot, policy=guidance)

    scorecard = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": "phase4a_deterministic_baseline_0cu",
        "cu_used": 0.0,
        "corpus_path": str(corpus_path.relative_to(REPO_ROOT)),
        "snapshot_path": str(snapshot_path.relative_to(REPO_ROOT)),
        "extraction_leaderboard": {
            "deterministic_regex_v1": ext_score,
        },
        "briefing_leaderboard": {
            "deterministic_template_v1": brief_score,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    return scorecard


def main() -> int:
    sc = run_local_deterministic_eval()
    ext = sc["extraction_leaderboard"]["deterministic_regex_v1"]
    br = sc["briefing_leaderboard"]["deterministic_template_v1"]
    print(
        f"Extraction (n={ext['n_documents']}): F1={ext['field_f1']:.4f}, "
        f"NumExact={ext['numeric_exact_match']:.4f}, "
        f"NullAbstainPrec={ext['null_abstention_precision']:.4f}, "
        f"ConflictDetect={ext['period_conflict_detection_rate']:.4f}, "
        f"AvgLatency={ext['avg_latency_ms']:.3f}ms"
    )
    print(
        f"Briefing (n={br['n_cases']}): Pass={br['overall_pass_rate']:.4f}, "
        f"Numeric={br['numeric_fidelity_rate']:.4f}, "
        f"DateCutoff={br['date_cutoff_fidelity_rate']:.4f}, "
        f"Causal={br['causal_guard_pass_rate']:.4f}, "
        f"Medical={br['medical_safety_pass_rate']:.4f}, "
        f"Lang={br['language_check_pass_rate']:.4f}, "
        f"AvgLatency={br['avg_latency_ms']:.3f}ms"
    )
    print(f"Saved: {DEFAULT_OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
