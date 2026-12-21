"""Phase 0 governance, hygiene, notebook validity, and manifest schema tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_release_hygiene as hygiene  # noqa: E402
import validate_artifacts as validator  # noqa: E402


class TestPhase0Gates(unittest.TestCase):
    def test_repo_hygiene_clean(self) -> None:
        gitignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        findings = hygiene.scan_repo(ROOT, gitignore_text)
        self.assertEqual(findings, [], f"Hygiene findings: {findings}")

    def test_hygiene_catches_secret_and_unignored_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            fake_tok = "hf_" + "a" * 24
            (troot / "leak.txt").write_text(f"token = {fake_tok}\n", encoding="utf-8")
            (troot / "Simulation-Based-Evaluation-of-Measles-Vaccination-Using-the-SVEIR-Model-in-Quezon-City.pdf").write_bytes(b"%PDF")
            findings = hygiene.scan_repo(troot, "")
            self.assertTrue(any("hf_token" in f for f in findings))
            self.assertTrue(any("NOT listed in .gitignore" in f for f in findings))

    def test_sources_lock_valid(self) -> None:
        data = json.loads((ROOT / "data/manifests/sources.lock.json").read_text(encoding="utf-8"))
        self.assertEqual(validator.validate_sources_lock(data), [])

    def test_run_manifest_schema_accepts_valid_and_rejects_bad(self) -> None:
        valid = {
            "schema_version": "1.0.0",
            "run_id": "test_01",
            "created_at_utc": "2026-12-21T12:00:00Z",
            "protocol_commit": "uncommitted_phase0",
            "split_manifest_sha256": "pending",
            "selected_model": "lightgbm_quantile",
            "is_retrospective_backtest": True,
            "horizons_primary": [1, 2, 3, 4],
            "quantiles": [0.05, 0.10, 0.50, 0.90, 0.95],
            "reporting_delay_weeks": 0,
            "era5_lag_days": 0,
            "metrics_summary": {"wis_h1_4": 12.5, "cov80_h1_4": 0.81, "cov90_h1_4": 0.91},
            "winner_gate": {
                "wis_reduction_pct": 2.1,
                "ci95_excludes_zero": False,
                "cov80_within_6pp": True,
                "cov90_within_6pp": True,
                "false_alarms_not_worse": True,
                "passed": False,
            },
        }
        self.assertEqual(validator.validate_manifest_dict(valid), [])
        bad = dict(valid, quantiles=[0.1, 0.5, 0.9], is_retrospective_backtest=False)
        errors = validator.validate_manifest_dict(bad)
        self.assertGreaterEqual(len(errors), 2)

    def test_pilot_notebook_valid_json(self) -> None:
        nb = json.loads((ROOT / "notebooks/00_compute_feasibility_pilot.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 5)
        cell5_src = "".join(nb["cells"][5]["source"])
        self.assertIn("disk_usage", cell5_src)
        self.assertIn("AutoModelForImageTextToText", cell5_src)
        self.assertIn("AutoModelForCausalLM", cell5_src)
        self.assertIn("purge_hf_hub_cache", cell5_src)
        self.assertIn("finally:", cell5_src)

    def test_phase0_docs_present(self) -> None:
        required = [
            ".gitignore",
            "LICENSE",
            "pyproject.toml",
            "README.md",
            "docs/LICENSING_MATRIX.md",
            "docs/DATA_GOVERNANCE.md",
            "docs/TARGET_SPEC.md",
            "docs/EVALUATION_PROTOCOL.md",
            "docs/COMPUTE_LEDGER.md",
            "paper/literature_matrix.md",
            "grants/cpdd_qcu_verification_log.md",
        ]
        for rel in required:
            self.assertTrue((ROOT / rel).is_file(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
