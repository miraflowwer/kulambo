"""Unit tests for WIS, Pinball, coverage, constraints, bootstrap, HLN DM, and winner gate."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kulambo.models.baselines import RidgeQuantile  # noqa: E402
from kulambo.models.evaluation import (  # noqa: E402
    aggregate_wis_by_origin,
    check_empirical_winner_gate,
    circular_block_bootstrap_diff,
    enforce_nonnegative_noncrossing,
    evaluate_forecasts,
    hln_modified_diebold_mariano,
    pinball_loss,
    weighted_interval_score,
)


class TestProbabilisticEval(unittest.TestCase):
    def test_wis_exact_formula_bracher_2021(self) -> None:
        # Inside all intervals: y=50, q=[30, 40, 50, 60, 70]
        # IS_0.20 = 20, IS_0.10 = 40
        # WIS = (1/2.5) * (0.5*0 + 0.1*20 + 0.05*40) = 0.4 * 4 = 1.6
        wis_in = weighted_interval_score(50.0, [30.0, 40.0, 50.0, 60.0, 70.0])
        self.assertAlmostEqual(wis_in, 1.6, places=10)

        # Above both upper bounds: y=80, q=[30, 40, 50, 60, 70]
        # IS_0.20 = 20 + (2/0.2)*20 = 220; IS_0.10 = 40 + (2/0.1)*10 = 240
        # WIS = (1/2.5) * (0.5*30 + 0.1*220 + 0.05*240) = 0.4 * (15 + 22 + 12) = 19.6
        wis_out = weighted_interval_score(80.0, [30.0, 40.0, 50.0, 60.0, 70.0])
        self.assertAlmostEqual(wis_out, 19.6, places=10)

    def test_nonnegative_and_noncrossing_guards(self) -> None:
        with self.assertRaises(ValueError):
            enforce_nonnegative_noncrossing([-1.0, 2.0, 5.0, 8.0, 10.0])
        with self.assertRaises(ValueError):
            enforce_nonnegative_noncrossing([1.0, 6.0, 5.0, 8.0, 10.0])
        self.assertEqual(
            enforce_nonnegative_noncrossing([0.0, 2.0, 5.0, 8.0, 10.0]),
            [0.0, 2.0, 5.0, 8.0, 10.0],
        )

    def test_pinball_loss_exact(self) -> None:
        self.assertAlmostEqual(pinball_loss(10.0, 6.0, 0.9), 3.6, places=10)
        self.assertAlmostEqual(pinball_loss(6.0, 10.0, 0.9), 0.4, places=10)

    def test_evaluate_forecasts_and_zero_safe_metrics(self) -> None:
        y = [0.0, 10.0, 20.0, 40.0]
        q = [
            [0.0, 0.0, 0.0, 5.0, 10.0],
            [2.0, 5.0, 10.0, 15.0, 18.0],
            [10.0, 15.0, 20.0, 25.0, 30.0],
            [25.0, 30.0, 35.0, 38.0, 39.0],
        ]
        horizons = [1, 2, 1, 2]
        res = evaluate_forecasts(y, q, horizons=horizons, naive_scale_mae=5.0)
        self.assertAlmostEqual(res["cov80"], 0.75, places=6)
        self.assertAlmostEqual(res["cov90"], 0.75, places=6)
        self.assertAlmostEqual(res["cov80_top_quartile"], 0.0, places=6)
        self.assertAlmostEqual(res["mase"], res["mae"] / 5.0, places=6)
        self.assertEqual(sorted(res["by_horizon"].keys()), [1, 2])

    def test_bootstrap_hln_and_winner_gate(self) -> None:
        model_wis = [10.0] * 32
        base_wis = [12.0] * 32
        boot = circular_block_bootstrap_diff(model_wis, base_wis, block_length=8, n_resamples=500, seed=7)
        self.assertTrue(boot["ci95_excludes_zero"])
        self.assertLess(boot["mean_diff"], 0.0)

        e_model = [1.0 + (i % 3) * 0.2 for i in range(20)]
        e_comp = [3.0 + (i % 4) * 0.3 for i in range(20)]
        hln = hln_modified_diebold_mariano(e_model, e_comp, horizon=2)
        self.assertLess(hln["hln_stat"], 0.0)
        self.assertLess(hln["p_value_approx"], 0.05)

        gate_pass = check_empirical_winner_gate(10.0, 12.0, boot, 0.82, 0.91, 1.0, 1.0)
        self.assertTrue(gate_pass["passed"])

        # Fails calibration bar (+8pp on 80% coverage)
        gate_fail = check_empirical_winner_gate(10.0, 12.0, boot, 0.88, 0.91, 1.0, 1.0)
        self.assertFalse(gate_fail["passed"])

    def test_ridge_uses_oof_residuals_and_bootstrap_aggregates_by_origin(self) -> None:
        # Construct noisy dataset with p=5 where in-sample residuals are smaller than OOF
        x_train = [
            [
                float((i * 3 + 7) % 13),
                float(((i + 2) ** 2) % 11),
                float((i * 5 - 1) % 17),
                float((i * 2 + 4) % 19),
                float((i + 3) % 7),
            ]
            for i in range(24)
        ]
        y_train = [10.0 + 0.8 * row[0] - 0.5 * row[1] + ((i % 5) - 2) * 2.5 for i, row in enumerate(x_train)]
        model = RidgeQuantile(alpha=0.1).fit(x_train, y_train)
        self.assertGreater(len(model.oof_residuals_), 0)
        self.assertLess(len(model.oof_residuals_), len(y_train))

        in_sample_abs = [abs(y_train[i] - model._predict_one(x_train[i])) for i in range(len(y_train))]
        oof_abs = [abs(r) for r in model.oof_residuals_]
        self.assertGreater(sum(oof_abs) / len(oof_abs), sum(in_sample_abs) / len(in_sample_abs))
        # Interval width matches OOF residual spread (non-zero, ordered)
        q_pred = model.predict_quantiles(x_train[:2])
        self.assertGreater(q_pred[0][4] - q_pred[0][0], 0.0)

        # Multi-horizon bootstrap aggregation: 12 origins x 4 horizons = 48 rows -> 12 origin entries
        origins = [f"2023-01-{(w + 1):02d}" for w in range(12) for _ in range(4)]
        wis_m = [10.0 + (i % 4) for i in range(48)]
        wis_c = [12.0 + (i % 4) for i in range(48)]
        # Shuffle order to verify chronological sorting inside aggregate_wis_by_origin
        ord_m, agg_m = aggregate_wis_by_origin(list(reversed(origins)), list(reversed(wis_m)))
        ord_c, agg_c = aggregate_wis_by_origin(origins, wis_c)
        self.assertEqual(len(ord_m), 12)
        self.assertEqual(ord_m, ord_c)
        self.assertEqual(ord_m, sorted(ord_m))
        self.assertAlmostEqual(agg_m[0], 11.5, places=10)
        self.assertAlmostEqual(agg_c[0], 13.5, places=10)
        boot = circular_block_bootstrap_diff(agg_m, agg_c, block_length=8, n_resamples=200, seed=11)
        self.assertAlmostEqual(boot["mean_diff"], -2.0, places=10)
        self.assertTrue(boot["ci95_excludes_zero"])


if __name__ == "__main__":
    unittest.main()
