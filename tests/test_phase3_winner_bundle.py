"""Phase 3A tests: pure-Python LightGBM tree evaluator, overlay guard, hygiene regex."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import check_release_hygiene as hygiene  # noqa: E402
import export_local_barangay_overlay as overlay  # noqa: E402
import export_phase3_winner_bundle as exporter  # noqa: E402

try:
    import lightgbm  # noqa: F401
    import numpy  # noqa: F401

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


class TestPurePythonTreeEvaluator(unittest.TestCase):
    def test_synthetic_tree_nan_default_left_and_operators(self) -> None:
        # Root splits feature 0 <= 10.0, NaN routes left (default_left=True).
        # Left child splits feature 1 < 5.0, NaN routes right (default_left=False).
        tree_a = {
            "shrinkage": 1.0,
            "split_feature": [0, 1, -1, -1, -1],
            "threshold": [10.0, 5.0, 0.0, 0.0, 0.0],
            "decision_type": ["<=", "<", "", "", ""],
            "default_left": [True, False, False, False, False],
            "missing_type": ["NaN", "NaN", "", "", ""],
            "left_child": [1, 2, -1, -1, -1],
            "right_child": [4, 3, -1, -1, -1],
            "leaf_value": [0.0, 0.0, 12.5, 20.0, 30.0],
        }
        # Second tree carries metadata shrinkage=0.5 (already baked into leaf_value)
        # and Zero-as-missing routed right.
        tree_b = {
            "shrinkage": 0.5,
            "split_feature": [0, -1, -1],
            "threshold": [10.0, 0.0, 0.0],
            "decision_type": ["<=", "", ""],
            "default_left": [False, False, False],
            "missing_type": ["Zero", "", ""],
            "left_child": [1, -1, -1],
            "right_child": [2, -1, -1],
            "leaf_value": [0.0, 2.0, -3.0],
        }
        exporter.validate_flat_tree(tree_a)
        exporter.validate_flat_tree(tree_b)

        # Normal left -> left
        self.assertAlmostEqual(exporter.evaluate_flat_tree(tree_a, [10.0, 4.9]), 12.5)
        # Strict '<' sends equality right
        self.assertAlmostEqual(exporter.evaluate_flat_tree(tree_a, [10.0, 5.0]), 20.0)
        # NaN on feature 0 goes left; NaN on feature 1 goes right -> 20.0
        self.assertAlmostEqual(exporter.evaluate_flat_tree(tree_a, [math.nan, math.nan]), 20.0)
        # Greater than threshold goes right -> 30.0
        self.assertAlmostEqual(exporter.evaluate_flat_tree(tree_a, [10.1, 0.0]), 30.0)
        # Zero-as-missing routes 0.0 to default_left=False -> right (-3.0 directly, no double-shrinkage)
        self.assertAlmostEqual(exporter.evaluate_flat_tree(tree_b, [0.0, 0.0]), -3.0)
        # Non-zero <= 10.0 goes left (2.0 directly)
        self.assertAlmostEqual(exporter.evaluate_flat_tree(tree_b, [2.0, 0.0]), 2.0)

        # missing_type='None' treats NaN as 0.0 before comparing
        tree_none = {
            "shrinkage": 1.0,
            "split_feature": [0, -1, -1],
            "threshold": [1.0, 0.0, 0.0],
            "decision_type": ["<=", "", ""],
            "default_left": [False, False, False],
            "missing_type": ["None", "", ""],
            "left_child": [1, -1, -1],
            "right_child": [2, -1, -1],
            "leaf_value": [0.0, 7.0, 9.0],
        }
        self.assertAlmostEqual(exporter.evaluate_flat_tree(tree_none, [math.nan]), 7.0)

    def test_clipping_and_non_crossing(self) -> None:
        h_model = {
            "fold_medians": {"f0": 1.0},
            "quantiles": {
                "0.05": [{"shrinkage": 1.0, "split_feature": [-1], "threshold": [0.0], "decision_type": [""], "default_left": [False], "left_child": [-1], "right_child": [-1], "leaf_value": [-5.0]}],
                "0.10": [{"shrinkage": 1.0, "split_feature": [-1], "threshold": [0.0], "decision_type": [""], "default_left": [False], "left_child": [-1], "right_child": [-1], "leaf_value": [25.0]}],
                "0.50": [{"shrinkage": 1.0, "split_feature": [-1], "threshold": [0.0], "decision_type": [""], "default_left": [False], "left_child": [-1], "right_child": [-1], "leaf_value": [12.0]}],
                "0.90": [{"shrinkage": 1.0, "split_feature": [-1], "threshold": [0.0], "decision_type": [""], "default_left": [False], "left_child": [-1], "right_child": [-1], "leaf_value": [18.0]}],
                "0.95": [{"shrinkage": 1.0, "split_feature": [-1], "threshold": [0.0], "decision_type": [""], "default_left": [False], "left_child": [-1], "right_child": [-1], "leaf_value": [20.0]}],
            },
        }
        preds = exporter.predict_horizon_quantiles(h_model, {"f0": None}, ["f0"])
        self.assertEqual(preds, [0.0, 12.0, 18.0, 20.0, 25.0])

    def test_validate_flat_tree_rejects_bad_arrays(self) -> None:
        bad_len = {
            "split_feature": [-1],
            "threshold": [0.0, 1.0],
            "decision_type": [""],
            "default_left": [False],
            "left_child": [-1],
            "right_child": [-1],
            "leaf_value": [1.0],
        }
        with self.assertRaises(ValueError):
            exporter.validate_flat_tree(bad_len)

        bad_child = {
            "split_feature": [0, -1],
            "threshold": [1.0, 0.0],
            "decision_type": ["<=", ""],
            "default_left": [True, False],
            "left_child": [1, -1],
            "right_child": [99, -1],
            "leaf_value": [0.0, 1.0],
        }
        with self.assertRaises(ValueError):
            exporter.validate_flat_tree(bad_child)


class TestOverlayPathGuard(unittest.TestCase):
    def test_allows_processed_and_interim_and_refuses_public_trees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            p1 = overlay.validate_output_path(Path("data/processed/local.json"), repo_root=fake_root)
            self.assertEqual(p1, (fake_root / "data/processed/local.json").resolve())
            p2 = overlay.validate_output_path(Path("data/interim/local.json"), repo_root=fake_root)
            self.assertEqual(p2, (fake_root / "data/interim/local.json").resolve())

            for forbidden in ("artifacts/out.json", "artifacts/phase3_web/out.json", "web/public/out.json"):
                with self.assertRaises(ValueError):
                    overlay.validate_output_path(Path(forbidden), repo_root=fake_root, allow_custom_local_path=False)
                with self.assertRaises(ValueError):
                    overlay.validate_output_path(Path(forbidden), repo_root=fake_root, allow_custom_local_path=True)

            # Arbitrary outside path refused by default, allowed with explicit override.
            with self.assertRaises(ValueError):
                overlay.validate_output_path(Path("docs/out.json"), repo_root=fake_root, allow_custom_local_path=False)
            allowed_custom = overlay.validate_output_path(
                Path("local_exports/out.json"),
                repo_root=fake_root,
                allow_custom_local_path=True,
            )
            self.assertEqual(allowed_custom, (fake_root / "local_exports/out.json").resolve())

    def test_default_district_map_has_142_unique_barangays(self) -> None:
        dmap = overlay.build_default_district_map()
        self.assertEqual(len(dmap), 142)
        self.assertEqual(set(dmap.values()), {1, 2, 3, 4, 5, 6})


class TestReleaseHygieneHardening(unittest.TestCase):
    def test_ph_mobile_regex_and_checkpoints_ignore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            local_num = "09" + "171234567"
            intl_num = "+639" + "171234567"
            # Decimal fractions containing 09 + 9 digits must NOT trigger false positives.
            (troot / "metrics.json").write_text('{"a": 0.09123456789, "b": 12.09123456789}\n', encoding="utf-8")
            # Real checkpoints dir must be ignored.
            ckpt_dir = troot / "checkpoints"
            ckpt_dir.mkdir()
            (ckpt_dir / "model.txt").write_text(f"{local_num}\n", encoding="utf-8")
            findings_clean = hygiene.scan_repo(troot, "")
            self.assertEqual(findings_clean, [])

            # Real PH mobile formats must still be caught.
            (troot / "contact.txt").write_text(f"local={local_num} intl={intl_num}\n", encoding="utf-8")
            findings_dirty = hygiene.scan_repo(troot, "")
            mobile_hits = [f for f in findings_dirty if "ph_mobile_number" in f]
            self.assertEqual(len(mobile_hits), 2)
            self.assertTrue(hygiene.is_ignored_path(Path("checkpoints/run1/weights.json")))


@unittest.skipUnless(HAS_LIGHTGBM, "lightgbm/numpy not installed")
class TestLightGBMJsonParity(unittest.TestCase):
    def test_lightgbm_quantile_dump_matches_pure_python_evaluator(self) -> None:
        import numpy as np

        from kulambo.models.baselines import LightGBMQuantile
        from kulambo.models.evaluation import clip_and_sort_quantiles

        rng = np.random.default_rng(7)
        x_train = rng.normal(loc=50.0, scale=20.0, size=(120, 5)).astype(np.float32)
        x_train[:12, 2] = np.nan
        y_train = np.maximum(
            0.0,
            20.0 + 1.8 * x_train[:, 0] - 0.6 * np.nan_to_num(x_train[:, 2], nan=50.0) + rng.normal(scale=8.0, size=120),
        ).astype(np.float32)

        mdl = LightGBMQuantile(params={"n_jobs": 1, "n_estimators": 30}).fit(x_train, y_train)
        feat_cols = [f"f{i}" for i in range(5)]
        h_model = {
            "fold_medians": {c: 50.0 for c in feat_cols},
            "quantiles": {f"{q:.2f}": exporter.dump_booster_trees(mdl.models_[q]) for q in exporter.QUANTILES},
        }
        test_vecs = [
            [40.0, 50.0, math.nan, 30.0, 60.0],
            [65.0, 48.0, 55.0, 20.0, 40.0],
            [15.0, 72.0, 10.0, 80.0, 50.0],
            [90.0, 35.0, math.nan, 45.0, 25.0],
            [50.0, 50.0, 50.0, 50.0, 50.0],
        ]
        # Verify raw NaN parity directly against booster.predict() (default_left handling).
        x_eval = np.asarray(test_vecs, dtype=np.float32)
        expected_rows = [clip_and_sort_quantiles(q) for q in mdl.predict_quantiles(x_eval)]

        max_diff = 0.0
        for row_vec, expected_q in zip(test_vecs, expected_rows, strict=True):
            raw_pred: list[float] = [
                sum((exporter.evaluate_flat_tree(t, row_vec) for t in h_model["quantiles"][f"{q:.2f}"]), 0.0)
                for q in exporter.QUANTILES
            ]
            got_q = clip_and_sort_quantiles(raw_pred)
            for ev, gv in zip(expected_q, got_q, strict=True):
                max_diff = max(max_diff, abs(ev - gv))
        self.assertLess(max_diff, 1e-4, f"max_abs_diff={max_diff:.6e} >= 1e-4")


if __name__ == "__main__":
    unittest.main()
