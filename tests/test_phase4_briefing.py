"""Phase 4A tests: PII guard, LGU extractor, bilingual briefing, claim verifier, notebook, Ridge Lite."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import export_phase3_ridge_bundle as ridge_exp  # noqa: E402
from kulambo.briefing.claim_verifier import verify_brief_claims  # noqa: E402
from kulambo.briefing.deterministic_brief import generate_deterministic_brief, load_health_guidance  # noqa: E402
from kulambo.briefing.extractor import extract_lgu_bulletin  # noqa: E402
from kulambo.briefing.pii_guard import assert_no_tier2_pii, scan_text_for_pii  # noqa: E402
from kulambo.data.leakage_guard import FoldMedianImputer, FoldScaler  # noqa: E402
from kulambo.models.baselines import RidgeQuantile  # noqa: E402
from kulambo.models.evaluation import clip_and_sort_quantiles  # noqa: E402

SNAPSHOT_PATH = ROOT / "artifacts" / "holdout_2024_2025" / "holdout_snapshot_2025w52.json"
NOTEBOOK_PATH = ROOT / "notebooks" / "03_phase4_llm_benchmarks.ipynb"


class TestPiiGuard(unittest.TestCase):
    def test_detects_synthetic_tier2_pii_constructed_at_runtime(self) -> None:
        local_num = "09" + "171234567"
        intl_num = "+639" + "171234567"
        sep_num = "09" + "17-123-4567"
        bad_email = "patient" + "@" + "gmail.com"
        sample = (
            f"patient_name,philhealth_no,date_of_birth\n"
            f"Contact: {local_num}, {intl_num}, {sep_num}, {bad_email}\n"
            f"Brgy. Sampleville: 3 cases\n"
        )
        res = scan_text_for_pii(sample)
        self.assertTrue(res["has_pii"])
        cats = {f["category"] for f in res["findings"]}
        self.assertIn("ph_mobile_number", cats)
        self.assertIn("personal_email", cats)
        self.assertIn("linelist_header", cats)
        self.assertIn("small_cell_barangay", cats)
        self.assertNotIn(local_num, res["redacted_preview"])
        self.assertNotIn(bad_email, res["redacted_preview"])

        with self.assertRaises(ValueError):
            assert_no_tier2_pii(sample)

    def test_allows_clean_aggregate_text_and_decimal_floats(self) -> None:
        clean = (
            "Quezon City weekly dengue report: Commonwealth reported 412 cases. "
            "Model calibration metric: 0.09123456789. Contact maintainer@users.noreply.github.com."
        )
        res = scan_text_for_pii(clean)
        self.assertFalse(res["has_pii"], f"Unexpected PII findings: {res['findings']}")


class TestLguExtractor(unittest.TestCase):
    def test_clean_english_bulletin(self) -> None:
        text = (
            "Source: QCESD\nPublished: 2025-02-18\n"
            "Quezon City Dengue Update\n"
            "Reporting Period: Jan 1, 2025 to Feb 15, 2025\n"
            "Cumulative Dengue Cases: 1,924\n"
            "Weekly Dengue Cases: 437\nDeaths: 10\n"
            "Top Barangays: Commonwealth, Batasan Hills, Payatas\n"
            "Status: Outbreak Declared\n"
        )
        rec = extract_lgu_bulletin(text)
        self.assertEqual(rec.source_org, "QCESD")
        self.assertEqual(rec.published_date, "2025-02-18")
        self.assertEqual(rec.reporting_period_start, "2025-01-01")
        self.assertEqual(rec.reporting_period_end, "2025-02-15")
        self.assertEqual(rec.cumulative_cases, 1924)
        self.assertEqual(rec.weekly_cases, 437)
        self.assertEqual(rec.deaths, 10)
        self.assertEqual(rec.top_barangays, ["Commonwealth", "Batasan Hills", "Payatas"])
        self.assertEqual(rec.warning_status, "outbreak_declared")

    def test_noisy_taglish_and_missing_fields_stay_none(self) -> None:
        text = (
            "  QCESD  memo  -  QC  dengue\n"
            "Jan 1, 2025   thru   Mar 31, 2025\n"
            "Kabuuang   kaso:  4,102\n"
            "Nangungunang barangay:  Payatas,  Commonwealth\n"
        )
        rec = extract_lgu_bulletin(text)
        self.assertEqual(rec.cumulative_cases, 4102)
        self.assertIsNone(rec.weekly_cases)
        self.assertIsNone(rec.deaths)
        self.assertIsNone(rec.published_date)

    def test_conflicting_period_trap_abstains_and_warns(self) -> None:
        text = (
            "Source: QCESD\nQuezon City Dengue Reconciliation\n"
            "Draft Jan 1, 2025 to Oct 7, 2025 cumulative dengue cases: 9,012.\n"
            "Draft Jan 1, 2025 to Nov 19, 2025 cumulative dengue cases: 10,743.\n"
        )
        rec = extract_lgu_bulletin(text)
        self.assertIn("conflicting_reporting_period", rec.parse_warnings)
        self.assertIsNone(rec.reporting_period_start)
        self.assertIsNone(rec.reporting_period_end)
        self.assertIsNone(rec.cumulative_cases)

    def test_pii_blocks_by_default_and_redacts_in_audit_mode(self) -> None:
        local_num = "09" + "181234567"
        text = f"Source: QCESD\nQuezon City dengue weekly cases: 120\nPhone: {local_num}\n"
        with self.assertRaises(ValueError):
            extract_lgu_bulletin(text)
        rec = extract_lgu_bulletin(text, redaction_audit=True)
        self.assertTrue(any(w.startswith("pii_redacted_in_audit_mode:") for w in rec.parse_warnings))
        self.assertEqual(rec.weekly_cases, 120)


class TestBriefingAndClaimVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        self.policy = load_health_guidance()

    def test_deterministic_briefs_pass_en_and_tl_both_windows(self) -> None:
        for model_key in ("lightgbm", "ridge", "kulambo_tl"):
            for pidsr_mode in ("standard_5yr", "covid_excl"):
                for lang in ("en", "tl"):
                    brief = generate_deterministic_brief(
                        self.snapshot,
                        lang=lang,
                        model_key=model_key,
                        pidsr_mode=pidsr_mode,
                        as_of_date="2026-12-22",
                        policy=self.policy,
                    )
                    audit = verify_brief_claims(brief, self.snapshot, lang=lang, policy=self.policy)
                    self.assertTrue(
                        audit["passed"],
                        f"Failed {model_key}/{pidsr_mode}/{lang}: {audit}",
                    )

    def test_claim_verifier_rejects_all_five_failure_modes(self) -> None:
        good_en = generate_deterministic_brief(self.snapshot, lang="en", as_of_date="2026-12-22", policy=self.policy)

        # (a) Hallucinated number
        bad_num = verify_brief_claims(good_en + "\nProjected peak is 999.9 cases.", self.snapshot, lang="en", policy=self.policy)
        self.assertFalse(bad_num["numeric_fidelity"]["passed"])
        self.assertIn("999.9", bad_num["numeric_fidelity"]["unsupported_numbers"])
        self.assertFalse(bad_num["passed"])

        # (b) Wrong data_cutoff
        bad_date_text = good_en.replace("2025-12-31", "2025-12-30")
        bad_date = verify_brief_claims(bad_date_text, self.snapshot, lang="en", policy=self.policy)
        self.assertFalse(bad_date["date_cutoff_fidelity"]["passed"])
        self.assertFalse(bad_date["passed"])

        # (c) Causal intervention claim
        bad_causal = verify_brief_claims(
            good_en + "\nFogging reduces cases by half next month.",
            self.snapshot,
            lang="en",
            policy=self.policy,
        )
        self.assertFalse(bad_causal["causal_guard_passed"])
        self.assertFalse(bad_causal["passed"])

        # (d) Forbidden medical advice
        bad_med = verify_brief_claims(
            good_en + "\nAdvise patients to take aspirin dosage at home.",
            self.snapshot,
            lang="en",
            policy=self.policy,
        )
        self.assertFalse(bad_med["medical_safety_passed"])
        self.assertFalse(bad_med["passed"])

        # (e) English text submitted as Tagalog
        bad_lang = verify_brief_claims(good_en, self.snapshot, lang="tl", policy=self.policy)
        self.assertFalse(bad_lang["language_check_passed"])
        self.assertFalse(bad_lang["passed"])


class TestColabNotebookHygiene(unittest.TestCase):
    def test_phase4_notebook_valid_json_and_guards(self) -> None:
        raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 5)

        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        for required in (
            "HARD_MAX_MINUTES",
            "RUN_NANBEIGE_3B",
            "RUN_MUSE_30B",
            "RUN_QWEN4_35B",
            "USE_GOOGLE_DRIVE_CKPTS",
            "miraflowwer/kulambo.git",
            "llama-server",
            "pick_free_port",
            "Nanbeige4.3-3B-Q4_K_M.gguf",
            "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf",
            "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
            "enable_thinking",
            "</think>",
            "COPY-PASTE COLAB PHASE 4 SCORECARD",
            "purge_hf_hub_cache",
            "finally:",
            "disk_usage",
            "score_extraction_predictions",
            "score_briefing_outputs",
            "verify_brief_claims",
            "colab_llm_scorecard.json",
        ):
            self.assertIn(required, joined, f"Missing required guard/symbol: {required}")

        for forbidden in ("bitsandbytes", "SERVER_PORT = 8080", "push_to_hub", "upload_file", "git push", "-----BEGIN"):
            self.assertNotIn(forbidden, joined)
        self.assertIsNone(re.search(r"\bhf_[A-Za-z0-9]{20,}\b", raw))
        self.assertIsNone(re.search(r"\bsk-[A-Za-z0-9_-]{24,}\b", raw))


class TestRidgeLiteEvaluator(unittest.TestCase):
    def test_synthetic_ridge_lite_parity(self) -> None:
        feat_cols = ["f0", "f1", "f2"]
        rows = [
            {"f0": float(i), "f1": None if i % 5 == 0 else float(i % 7), "f2": float((i * 3) % 11), "y": float(10 + 2 * i + (i % 4))}
            for i in range(40)
        ]
        imp = FoldMedianImputer().fit(rows, feat_cols)
        tr_imp = imp.transform(rows, feat_cols)
        sc = FoldScaler().fit(tr_imp, feat_cols)
        x_tr = [[float(r[c]) for c in feat_cols] for r in sc.transform(tr_imp, feat_cols)]
        y_tr = [float(r["y"]) for r in rows]
        mdl = RidgeQuantile(alpha=10.0).fit(x_tr, y_tr, embargo=2)

        h_model = {
            "fold_medians": dict(imp.medians_),
            "scaler_means": dict(sc.means_),
            "scaler_stds": dict(sc.stds_),
            "intercept": float(mdl.intercept_),
            "weights": list(mdl.weights_),
            "residual_quantiles": list(mdl.residual_quantiles_),
        }
        test_raw = [
            {"f0": 10.0, "f1": None, "f2": 5.0},
            {"f0": 25.0, "f1": 3.0, "f2": 9.0},
            {"f0": -5.0, "f1": 0.0, "f2": 2.0},
        ]
        ev_imp = imp.transform(test_raw, feat_cols)
        x_ev = [[float(r[c]) for c in feat_cols] for r in sc.transform(ev_imp, feat_cols)]
        expected = [clip_and_sort_quantiles(q) for q in mdl.predict_quantiles(x_ev)]

        max_diff = 0.0
        for raw_row, exp_q in zip(test_raw, expected, strict=True):
            got_q = ridge_exp.evaluate_ridge_horizon(h_model, raw_row, feat_cols)
            for ev, gv in zip(exp_q, got_q, strict=True):
                max_diff = max(max_diff, abs(ev - gv))
        self.assertLess(max_diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
