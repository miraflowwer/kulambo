"""Unit tests for causal PIDSR thresholds and episode-level outbreak alert metrics."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kulambo.models.thresholds import (  # noqa: E402
    compute_pidsr_thresholds,
    compute_pr_auc,
    detect_episodes,
    evaluate_outbreak_alerts,
)


class TestThresholds(unittest.TestCase):
    def test_thresholds_ignore_origin_and_future_years(self) -> None:
        rows = [
            {"YR": 2015, "WN": 10, "case_count": 40.0},
            {"YR": 2016, "WN": 10, "case_count": 50.0},
            {"YR": 2017, "WN": 10, "case_count": 60.0},
            {"YR": 2018, "WN": 10, "case_count": 50.0},
            {"YR": 2019, "WN": 10, "case_count": 100.0},
            {"YR": 2020, "WN": 10, "case_count": 99999.0},  # origin year: MUST BE IGNORED
            {"YR": 2021, "WN": 10, "case_count": 99999.0},  # future year: MUST BE IGNORED
        ]
        ch = compute_pidsr_thresholds(rows, origin_year=2020, block=10, window_years=5)
        self.assertEqual(ch.reference_years, (2015, 2016, 2017, 2018, 2019))
        self.assertAlmostEqual(ch.mean, 60.0, places=6)
        expected_sd = math.sqrt(((20**2 + 10**2 + 0**2 + 10**2 + 40**2) / 4.0))
        self.assertAlmostEqual(ch.sd, expected_sd, places=6)
        self.assertAlmostEqual(ch.alert_threshold, 60.0 + expected_sd, places=6)
        self.assertAlmostEqual(ch.epidemic_threshold, 60.0 + 2.0 * expected_sd, places=6)

    def test_covid_year_exclusion_sensitivity(self) -> None:
        rows = [
            {"YR": 2017, "WN": 5, "case_count": 100.0},
            {"YR": 2018, "WN": 5, "case_count": 110.0},
            {"YR": 2019, "WN": 5, "case_count": 120.0},
            {"YR": 2020, "WN": 5, "case_count": 5.0},
            {"YR": 2021, "WN": 5, "case_count": 5.0},
        ]
        with_covid = compute_pidsr_thresholds(rows, origin_year=2022, block=5, window_years=5)
        no_covid = compute_pidsr_thresholds(
            rows, origin_year=2022, block=5, window_years=5, exclude_years=frozenset({2020, 2021})
        )
        self.assertEqual(no_covid.reference_years, (2017, 2018, 2019))
        self.assertGreater(no_covid.mean, with_covid.mean)

    def test_episode_detection_and_cooldown(self) -> None:
        flags = [False, True, True, False, True, False, False, False, False, False, False, True]
        eps = detect_episodes(flags, cooldown_weeks=4)
        self.assertEqual(eps, [(1, 4), (11, 11)])

    def test_outbreak_alert_evaluation_metrics(self) -> None:
        obs = [False] * 10 + [True, True, True] + [False] * 39
        probs = [0.1] * 7 + [0.9, 0.9, 0.8, 0.9, 0.8, 0.7] + [0.1] * 39
        # Add one isolated false alarm cluster at index 35
        probs[35] = 0.85
        res = evaluate_outbreak_alerts(obs, probs, prob_threshold=0.5, weeks_per_year=52.0)
        self.assertEqual(res["n_true_episodes"], 1)
        self.assertEqual(res["n_recalled_episodes"], 1)
        self.assertEqual(res["episode_recall"], 1.0)
        self.assertEqual(res["median_lead_weeks"], 3.0)
        self.assertEqual(res["useful_lead_recall_ge_min"], 1.0)
        self.assertEqual(res["false_alarms_total"], 1)
        self.assertAlmostEqual(res["false_alarms_per_year"], 1.0, places=6)
        self.assertGreater(res["pr_auc"], 0.0)
        self.assertEqual(res["alignment"], "target_period_end")

        # Forecast-origin alignment shifts cleanly by horizon h so lead time is not off by h
        obs_fo = [False] * 14 + [True, True, True] + [False] * 35
        probs_fo = [0.1] * 10 + [0.9, 0.9, 0.8, 0.9, 0.8, 0.7] + [0.1] * 36
        with self.assertRaises(ValueError):
            evaluate_outbreak_alerts(obs_fo, probs_fo, alignment="forecast_origin")
        res_fo = evaluate_outbreak_alerts(
            obs_fo,
            probs_fo,
            prob_threshold=0.5,
            alignment="forecast_origin",
            horizon=4,
        )
        # Episode at t=14, first alert issued at origin t=10 targeting t=14 -> lead = 4 weeks
        self.assertEqual(res_fo["n_recalled_episodes"], 1)
        self.assertEqual(res_fo["median_lead_weeks"], 4.0)

    def test_pr_auc_invariant_to_tied_score_order(self) -> None:
        y_a = [1, 0, 1, 0, 0, 1]
        s_a = [0.5, 0.5, 0.5, 0.5, 0.2, 0.9]
        y_b = [0, 1, 0, 1, 1, 0]
        s_b = [0.5, 0.5, 0.5, 0.5, 0.9, 0.2]
        y_c = list(reversed(y_a))
        s_c = list(reversed(s_a))

        auc_a = compute_pr_auc(y_a, s_a)
        auc_b = compute_pr_auc(y_b, s_b)
        auc_c = compute_pr_auc(y_c, s_c)
        self.assertAlmostEqual(auc_a, auc_b, places=12)
        self.assertAlmostEqual(auc_a, auc_c, places=12)
        # All-tied 2 pos / 2 neg must yield exact precision = 0.5
        self.assertAlmostEqual(compute_pr_auc([1, 1, 0, 0], [0.5] * 4), 0.5, places=12)
        self.assertAlmostEqual(compute_pr_auc([0, 0, 1, 1], [0.5] * 4), 0.5, places=12)


if __name__ == "__main__":
    unittest.main()
