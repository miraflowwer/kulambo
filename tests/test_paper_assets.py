"""Tests for scripts/generate_paper_assets.py determinism, SVG XML validity, and data boundaries."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import generate_paper_assets as gpa  # noqa: E402


EXPECTED_TABLES = [
    "table1_holdout_leaderboard.md",
    "table2_reporting_delay.md",
    "table3_phase2_transfer_ablation.md",
    "table4_phase4_llm_benchmark.md",
    "table5_outbreak_warning.md",
]

EXPECTED_FIGURES = [
    "fig1_feb2025_outbreak_replay.svg",
    "fig2_reporting_delay_curves.svg",
    "fig3_holdout_wis_comparison.svg",
    "framework_input_process_output.svg",
    "procedure_flowchart.svg",
    "data_splits.svg",
]


class TestPaperAssets(unittest.TestCase):
    def test_allowed_inputs_exclude_odc_odbl_paths(self) -> None:
        for key, rel in gpa.ALLOWED_INPUT_FILES.items():
            rel_str = rel.as_posix()
            self.assertNotIn("data/raw", rel_str, f"{key} references data/raw")
            self.assertNotIn("data/processed", rel_str, f"{key} references data/processed")
            self.assertTrue((REPO_ROOT / rel).is_file(), f"missing artifact {rel_str}")

    def test_script_source_does_not_reference_raw_upri_paths(self) -> None:
        src = (REPO_ROOT / "scripts" / "generate_paper_assets.py").read_text(encoding="utf-8")
        self.assertNotIn("qc_barangay_descriptive_local", src)
        self.assertNotIn("dengue-environmental-dataset", src)
        self.assertNotIn("QC_YearlyData", src)

    def test_byte_deterministic_generation_matches_committed_paper_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "run1"
            out2 = Path(tmp) / "run2"
            gpa.generate_all(out1, REPO_ROOT)
            gpa.generate_all(out2, REPO_ROOT)

            for name in EXPECTED_TABLES:
                b1 = (out1 / "tables" / name).read_bytes()
                b2 = (out2 / "tables" / name).read_bytes()
                committed = (REPO_ROOT / "paper" / "tables" / name).read_bytes()
                self.assertEqual(b1, b2, f"non-deterministic table {name}")
                self.assertEqual(b1, committed, f"stale committed table paper/tables/{name}")
                self.assertNotIn("\u2014", b1.decode("utf-8"), f"em-dash found in {name}")
                self.assertNotRegex(b1.decode("utf-8"), r"(?m)^# Table \d", f"{name} embeds a table number")

            for name in EXPECTED_FIGURES:
                b1 = (out1 / "figures" / name).read_bytes()
                b2 = (out2 / "figures" / name).read_bytes()
                committed = (REPO_ROOT / "paper" / "figures" / name).read_bytes()
                self.assertEqual(b1, b2, f"non-deterministic figure {name}")
                self.assertEqual(b1, committed, f"stale committed figure paper/figures/{name}")
                self.assertNotIn("\u2014", b1.decode("utf-8"), f"em-dash found in {name}")

    def test_svgs_well_formed_xml_with_viewbox_and_ground_truth_values(self) -> None:
        scorecard = json.loads((REPO_ROOT / "artifacts/holdout_2024_2025/holdout_scorecard.json").read_text("utf-8"))
        replay = json.loads((REPO_ROOT / "artifacts/holdout_2024_2025/feb2025_replay_trace.json").read_text("utf-8"))

        w10 = next(w for w in replay["weeks"] if w["target_yr"] == 2025 and w["target_wn"] == 10)
        w08 = next(w for w in replay["weeks"] if w["target_yr"] == 2025 and w["target_wn"] == 8)

        lgb_d0 = scorecard["results"]["lightgbm"]["retrospective_zero"]["h1_4"]["wis"]
        lgb_d2 = scorecard["results"]["lightgbm"]["conservative_lgu"]["h1_4"]["wis"]
        lag_cost = lgb_d2 - lgb_d0
        chronos_d0 = scorecard["results"]["chronos2"]["holdout_delay_0"]["h1_4"]["wis"]
        ktl_d0 = scorecard["results"]["kulambo_tl"]["holdout_delay_0"]["h1_4"]["wis"]

        expected_snippets = {
            "fig1_feb2025_outbreak_replay.svg": [
                f"{w08['actual_dc_qc']:.0f}",
                f"{w10['actual_dc_qc']:.0f}",
                f"{w10['forecasts']['kulambo_tl']['h2']['quantiles']['q50']:.2f}",
                f"{w10['forecasts']['lightgbm']['h2']['quantiles']['q50']:.2f}",
            ],
            "fig2_reporting_delay_curves.svg": [
                f"{lag_cost:.2f}",
                f"{lgb_d2:.2f}",
                f"{scorecard['results']['ridge']['conservative_lgu']['h1_4']['wis']:.2f}",
            ],
            "fig3_holdout_wis_comparison.svg": [
                f"{lgb_d0:.2f}",
                f"{chronos_d0:.2f}",
                f"{ktl_d0:.2f}",
            ],
        }

        for name, snippets in expected_snippets.items():
            svg_text = (REPO_ROOT / "paper" / "figures" / name).read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertIn("viewBox", root.attrib, f"{name} missing viewBox")
            embedded_text = " ".join("".join(node.itertext()) for node in root.iter())
            self.assertNotRegex(
                embedded_text,
                re.compile(r"\b(?:figure|fig\.?)\s*\d", re.IGNORECASE),
                f"{name} embeds a figure number; captions own the numbering",
            )
            self.assertNotRegex(embedded_text, r"\.(?:json|md|py)\b", f"{name} embeds a file path")
            self.assertNotRegex(embedded_text, re.compile(r"winn(?:er|ing)", re.IGNORECASE), f"{name} uses a winner label")
            for snippet in snippets:
                self.assertIn(snippet, svg_text, f"{name} missing ground-truth snippet {snippet!r}")


if __name__ == "__main__":
    unittest.main()
