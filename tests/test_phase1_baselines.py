"""Regression tests for Phase 1 baselines, embargo, revisions, holdout guard, and Colab notebook."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import check_release_hygiene as hygiene  # noqa: E402
from kulambo.data.calendar import attach_calendar_metadata  # noqa: E402
from kulambo.data.feature_engineering import (  # noqa: E402
    _parse_iso_date,
    build_causal_features_for_origin,
)
from kulambo.experiments.run_phase1_baselines import (  # noqa: E402
    ALL_HORIZONS,
    _build_chronos_context_df,
    _collect_dev_origins_by_horizon,
    assert_no_holdout_leakage,
    exceedance_prob_from_quantiles,
    run_phase1_dev_suite,
)
from kulambo.data.leakage_guard import embargo_rows  # noqa: E402
from kulambo.models.baselines import (  # noqa: E402
    Chronos2Wrapper,
    ETSQuantile,
    RidgeQuantile,
    SeasonalNaive52,
)
from kulambo.models.evaluation import clip_and_sort_quantiles, evaluate_forecasts  # noqa: E402


class _FakePredDF:
    """Minimal DataFrame duck-type for testing Chronos2Wrapper without pandas."""

    def __init__(self, data: dict[object, list[float]]) -> None:
        self._data = data
        self.columns = list(data.keys())

    def __getitem__(self, col: object) -> list[float]:
        return self._data[col]


class TestPhase1Hardening(unittest.TestCase):
    def test_ridge_embargo_prevents_target_overlap_in_oof_residuals(self) -> None:
        n = 30
        x_train = [[float(i), float((i * 3) % 7), float((i * 5) % 11)] for i in range(n)]
        y_clean = [10.0 + 1.5 * r[0] - 0.8 * r[1] + 0.3 * r[2] for r in x_train]

        # Test horizon h=4 -> embargo = h - 1 = 3.
        # Set min_oof_train_size = n - 1 so there is exactly one OOF evaluation point t = n - 1 = 29.
        # With embargo=3, fitting at t=29 MUST use ONLY indices [0..25] (slice [:26]).
        # Poisoning y_train[26], y_train[27], y_train[28] must leave oof_residuals_[0] bit-identical!
        y_poison = list(y_clean)
        for idx in (26, 27, 28):
            y_poison[idx] += 50_000.0

        m_clean = RidgeQuantile(alpha=0.5, min_oof_train_size=n - 1).fit(x_train, y_clean, embargo=3)
        m_poison = RidgeQuantile(alpha=0.5, min_oof_train_size=n - 1).fit(x_train, y_poison, embargo=3)
        self.assertEqual(len(m_clean.oof_residuals_), 1)
        self.assertEqual(m_clean.oof_residuals_, m_poison.oof_residuals_)

        # Contrast: without embargo (embargo=0), poisoning indices 26..28 MUST alter the OOF residual.
        m_no_embargo_clean = RidgeQuantile(alpha=0.5, min_oof_train_size=n - 1).fit(x_train, y_clean, embargo=0)
        m_no_embargo_poison = RidgeQuantile(alpha=0.5, min_oof_train_size=n - 1).fit(x_train, y_poison, embargo=0)
        self.assertNotEqual(m_no_embargo_clean.oof_residuals_, m_no_embargo_poison.oof_residuals_)

        with self.assertRaises(ValueError):
            RidgeQuantile(alpha=1.0).fit(x_train, y_clean, embargo=-1)

    def test_parse_iso_date_handles_datetime_and_deduplicates_revisions(self) -> None:
        dt = datetime(2023, 7, 15, 14, 30, 0, tzinfo=timezone.utc)
        parsed = _parse_iso_date(dt)
        self.assertEqual(parsed.isoformat(), "2023-07-15")
        self.assertIs(type(parsed), date)

        # Build two consecutive weeks with multiple revisions of week 1:
        #   rev1: available_at = week1 period_end (case_count = 10)
        #   rev2: available_at = week1 period_end + 3 days <= origin (case_count = 25)  <-- MUST WIN
        #   rev3: available_at = 2025-01-01 > origin (case_count = 99999)                 <-- MUST BE IGNORED
        wk1_base = attach_calendar_metadata(
            {"entity_id": "PH_QC", "YR": 2022, "WN": 1, "case_count": 10.0},
            "upri_52block", 2022, 1, "Asia/Manila",
        )
        wk2_base = attach_calendar_metadata(
            {"entity_id": "PH_QC", "YR": 2022, "WN": 2, "case_count": 40.0},
            "upri_52block", 2022, 2, "Asia/Manila",
        )
        wk1_rev1 = dict(wk1_base, revision_id="r1", available_at="2022-01-07", case_count=10.0)
        wk1_rev2 = dict(wk1_base, revision_id="r2", available_at="2022-01-10", case_count=25.0)
        wk1_rev3_future = dict(wk1_base, revision_id="r3", available_at="2025-01-01", case_count=99999.0)
        wk2_row = dict(wk2_base, revision_id="r1", available_at=wk2_base["period_end"], case_count=40.0)

        # Supply revisions out of order and pass a datetime object as forecast_origin
        origin_dt = datetime(2022, 1, 14, 23, 59, 0)
        feats = build_causal_features_for_origin(
            [wk1_rev3_future, wk1_rev2, wk2_row, wk1_rev1],
            forecast_origin=origin_dt,
            case_lags=(1, 2),
            weather_cols=(),
        )
        # lag_1 = wk2 (40.0), lag_2 = latest causal revision of wk1 (25.0, NOT 10.0 or 99999.0)
        self.assertEqual(feats["case_lag_1"], 40.0)
        self.assertEqual(feats["case_lag_2"], 25.0)

    def test_extract_chronos2_quantiles_column_variants_and_projection(self) -> None:
        # Variant 1: Chronos-2 string format ("0.1", "0.5", "0.9") + negative + crossing values
        df_short = _FakePredDF({
            "0.05": [-5.0, 20.0],
            "0.1": [12.0, 15.0],
            "0.5": [8.0, 25.0],
            "0.9": [30.0, 22.0],
            "0.95": [28.0, 40.0],
        })
        out_short = Chronos2Wrapper.extract_chronos2_quantiles(df_short)
        self.assertEqual(out_short, [[0.0, 8.0, 12.0, 28.0, 30.0], [15.0, 20.0, 22.0, 25.0, 40.0]])

        # Variant 2: padded string format ("0.10", "0.50", "0.90")
        df_padded = _FakePredDF({
            "0.05": [1.0],
            "0.10": [2.0],
            "0.50": [5.0],
            "0.90": [9.0],
            "0.95": [11.0],
        })
        self.assertEqual(Chronos2Wrapper.extract_chronos2_quantiles(df_padded), [[1.0, 2.0, 5.0, 9.0, 11.0]])

        # Variant 3: float column names
        df_float = _FakePredDF({
            0.05: [1.0],
            0.1: [2.0],
            0.5: [5.0],
            0.9: [9.0],
            0.95: [11.0],
        })
        self.assertEqual(Chronos2Wrapper.extract_chronos2_quantiles(df_float), [[1.0, 2.0, 5.0, 9.0, 11.0]])

        # Missing quantile raises KeyError
        with self.assertRaises(KeyError):
            Chronos2Wrapper.extract_chronos2_quantiles(_FakePredDF({"0.1": [1.0], "0.5": [2.0]}))

    def test_ets_raises_clean_importerror_when_statsmodels_missing(self) -> None:
        with mock.patch.dict(sys.modules, {"statsmodels": None, "statsmodels.tsa": None, "statsmodels.tsa.holtwinters": None}):
            with self.assertRaises(ImportError):
                ETSQuantile().fit([float(i) for i in range(20)])

    def test_holdout_guard_raises_on_2024_or_2025_rows(self) -> None:
        ok_rows = [{"target_period_end": "2023-12-31", "target_yr": 2023}]
        assert_no_holdout_leakage(ok_rows, max_allowed_date="2023-12-31", label="unit_ok")

        for bad_row in (
            {"target_period_end": "2024-01-07", "target_yr": 2024},
            {"period_end": "2025-02-15", "YR": 2025},
        ):
            with self.assertRaises(RuntimeError):
                assert_no_holdout_leakage([bad_row], max_allowed_date="2023-12-31", label="unit_bad")

        # Verify exceedance prob monotonicity in both threshold and quantiles
        q = [10.0, 20.0, 50.0, 80.0, 90.0]
        self.assertAlmostEqual(exceedance_prob_from_quantiles(q, 50.0), 0.50, places=6)
        self.assertAlmostEqual(exceedance_prob_from_quantiles(q, 5.0), 1.0, places=6)
        self.assertAlmostEqual(exceedance_prob_from_quantiles(q, 95.0), 0.0, places=6)
        self.assertGreaterEqual(
            exceedance_prob_from_quantiles(q, 30.0),
            exceedance_prob_from_quantiles(q, 70.0),
        )

    def test_phase1_colab_notebook_valid_safe_and_verifies_checksum(self) -> None:
        nb_path = ROOT / "notebooks" / "01_phase1_baselines_dev.ipynb"
        nb_text = nb_path.read_text(encoding="utf-8")
        nb = json.loads(nb_text)
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 5)

        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("https://github.com/miraflowwer/kulambo.git", joined)
        self.assertIn("/content/kulambo", joined)
        self.assertNotIn("dengue-sveir.git", joined)
        self.assertNotIn("/content/dengue-sveir", joined)
        self.assertIn("private until Phase 5", joined)
        self.assertIn("verify_upri_noah_archive", joined)
        self.assertIn("extract_upri_noah_archive", joined)
        self.assertIn("HARD_MAX_MINUTES = 25", joined)
        self.assertIn("run_phase1_dev_suite", joined)
        self.assertIn("explain_treeshap", joined)
        self.assertIn("associative", joined.lower())
        self.assertIn("contamination", joined.lower())

        # Must never contain auto-upload calls or secrets
        for forbidden in ("push_to_hub", "upload_folder", "upload_file", "git push", "huggingface_hub"):
            self.assertNotIn(forbidden, joined)
        gitignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        findings = [f for f in hygiene.scan_repo(ROOT, gitignore_text) if "01_phase1_baselines_dev.ipynb" in f]
        self.assertEqual(findings, [])

    @staticmethod
    def _make_fake_pandas_module() -> types.ModuleType:
        """Minimal pandas stand-in exposing DataFrame, date_range, and concat."""
        fake_pd = types.ModuleType("pandas")

        class _FakeDF:
            def __init__(self, data: dict[str, list[object]]) -> None:
                self._data = {k: list(v) for k, v in data.items()}
                self.columns = list(self._data.keys())

            def __getitem__(self, col: str) -> list[object]:
                return self._data[col]

            def __len__(self) -> int:
                return len(next(iter(self._data.values()), []))

        def _date_range(start: str, periods: int, freq: str) -> list[date]:
            if freq != "7D":
                raise ValueError(f"Unexpected freq={freq!r}")
            s = date.fromisoformat(start)
            return [s + timedelta(days=7 * i) for i in range(periods)]

        def _concat(frames: list[_FakeDF], ignore_index: bool = True) -> _FakeDF:
            cols = frames[0].columns
            merged: dict[str, list[object]] = {c: [] for c in cols}
            for f in frames:
                for c in cols:
                    merged[c].extend(f[c])
            return _FakeDF(merged)

        fake_pd.DataFrame = _FakeDF  # type: ignore[attr-defined]
        fake_pd.date_range = _date_range  # type: ignore[attr-defined]
        fake_pd.concat = _concat  # type: ignore[attr-defined]
        return fake_pd

    @staticmethod
    def _make_synthetic_qc_series(start_yr: int = 2019, end_yr: int = 2023) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        seq = 0
        for yr in range(start_yr, end_yr + 1):
            for wn in range(1, 53):
                seq += 1
                row = attach_calendar_metadata(
                    {"entity_id": "PH_QC", "YR": yr, "WN": wn, "case_count": float(10 + (seq % 17))},
                    "upri_52block",
                    yr,
                    wn,
                    "Asia/Manila",
                )
                rows.append(row)
        return rows

    def test_chronos_regular_7d_grid_and_batched_once_per_surv_delay(self) -> None:
        # Build series spanning non-leap (2019-52: 8 days) and leap (2020-52: 9 days) boundaries.
        qc_rows = self._make_synthetic_qc_series(2016, 2023)
        boundary_slice = [
            r for r in qc_rows
            if (int(r["YR"]) == 2019 and int(r["WN"]) >= 50)
            or (int(r["YR"]) == 2020 and int(r["WN"]) in (1, 2, 50, 51, 52))
            or (int(r["YR"]) == 2021 and int(r["WN"]) <= 2)
        ]
        # Sanity check: raw upri_52block period_end gaps include 8- and 9-day steps.
        raw_gaps = {
            (date.fromisoformat(str(boundary_slice[i]["period_end"])) - date.fromisoformat(str(boundary_slice[i - 1]["period_end"]))).days
            for i in range(1, len(boundary_slice))
        }
        self.assertIn(8, raw_gaps)
        self.assertIn(9, raw_gaps)

        fake_pd = self._make_fake_pandas_module()
        with mock.patch.dict(sys.modules, {"pandas": fake_pd}):
            ctx = _build_chronos_context_df(boundary_slice)
            ts = ctx["timestamp"]
            self.assertEqual(len(ts), len(boundary_slice))
            spacings = {(ts[i] - ts[i - 1]).days for i in range(1, len(ts))}
            self.assertEqual(spacings, {7})
            self.assertEqual(ctx["item_id"], ["PH_QC"] * len(boundary_slice))
            self.assertEqual(ctx["target"], [float(r["case_count"]) for r in boundary_slice])

        # Verify batched chronos2 calls predict_zero_shot ONCE per unique surv_delay (3 calls for 4 regimes).
        calls: list[tuple[list[str], int]] = []

        class _FakeChronosWrapper:
            def __init__(self, model_id: str = "", device_map: str = "") -> None:
                self.model_id = model_id
                self.device_map = device_map

            def load(self) -> "_FakeChronosWrapper":
                return self

            def predict_zero_shot(self, context_df: object, prediction_length: int = 4) -> object:
                item_ids = list(dict.fromkeys(str(x) for x in context_df["item_id"]))  # type: ignore[index]
                calls.append((item_ids, prediction_length))
                # Return rows in intentionally reversed item_id order to verify key-based splitting.
                out_id: list[str] = []
                out_ts: list[int] = []
                q_cols: dict[str, list[float]] = {"0.05": [], "0.1": [], "0.5": [], "0.9": [], "0.95": []}
                for iid in reversed(item_ids):
                    for step in range(1, prediction_length + 1):
                        out_id.append(iid)
                        out_ts.append(step)
                        base = float(step)
                        q_cols["0.05"].append(base)
                        q_cols["0.1"].append(base + 1.0)
                        q_cols["0.5"].append(base + 2.0)
                        q_cols["0.9"].append(base + 3.0)
                        q_cols["0.95"].append(base + 4.0)
                return fake_pd.DataFrame({"item_id": out_id, "timestamp": out_ts, **q_cols})

        regimes = ["retrospective_zero", "min_realistic", "conservative_lgu", "no_weather"]
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch.dict(sys.modules, {"pandas": fake_pd}),
                mock.patch("kulambo.experiments.run_phase1_baselines.Chronos2Wrapper", _FakeChronosWrapper),
            ):
                # Re-bind staticmethod extract_chronos2_quantiles on our fake wrapper class
                _FakeChronosWrapper.extract_chronos2_quantiles = staticmethod(Chronos2Wrapper.extract_chronos2_quantiles)  # type: ignore[attr-defined]
                scorecard = run_phase1_dev_suite(
                    models=["chronos2"],
                    regimes=regimes,
                    output_dir=Path(tmpdir),
                    qc_rows=qc_rows,
                    n_bootstrap_resamples=20,
                )

        # Unique surv_delay values across all 4 regimes are {0, 1, 2} -> exactly 3 batched calls.
        self.assertEqual(len(calls), 3)
        self.assertEqual([pred_len for _, pred_len in calls], [8, 9, 10])
        for item_ids, _ in calls:
            self.assertEqual(len(item_ids), len(set(item_ids)))
            self.assertTrue(all(iid.startswith("PH_QC__") for iid in item_ids))
        self.assertIn("chronos2_frequency_note", scorecard["notes"])
        self.assertIn("freq='7D'", scorecard["notes"]["chronos2_frequency_note"])
        self.assertEqual(set(scorecard["results"].keys()), set(regimes))

    def test_seasonal_naive_cached_matches_uncached_across_all_regimes(self) -> None:
        qc_rows = self._make_synthetic_qc_series(2016, 2023)
        regimes = ["retrospective_zero", "min_realistic", "conservative_lgu", "no_weather"]
        regime_delays = {
            "retrospective_zero": 0,
            "min_realistic": 1,
            "conservative_lgu": 2,
            "no_weather": 0,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            scorecard = run_phase1_dev_suite(
                models=["seasonal_naive"],
                regimes=regimes,
                output_dir=Path(tmpdir),
                qc_rows=qc_rows,
                n_bootstrap_resamples=20,
            )

        base_eval_by_h, _ = _collect_dev_origins_by_horizon(
            qc_le_dev=qc_rows,
            dev_start="2021-01-01",
            dev_end="2023-12-31",
            horizons=ALL_HORIZONS,
        )
        for regime_name in regimes:
            surv_delay = regime_delays[regime_name]
            y_true_p: list[float] = []
            q_preds_p: list[list[float]] = []
            horizons_p: list[int] = []
            y_true_s: list[float] = []
            q_preds_s: list[list[float]] = []
            horizons_s: list[int] = []
            for h in ALL_HORIZONS:
                for ev in base_eval_by_h[h]:
                    origin = str(ev["forecast_origin"])
                    obs = [
                        r for r in embargo_rows(qc_rows, forecast_origin=origin, surveillance_delay_weeks=surv_delay)
                        if r.get("case_count") is not None
                    ]
                    y_obs = [float(r["case_count"]) for r in obs]
                    eff_h = h + surv_delay
                    q = clip_and_sort_quantiles(
                        SeasonalNaive52(season_length=52).fit(y_obs).predict_quantiles(eff_h)[eff_h - 1]
                    )
                    if h <= 4:
                        y_true_p.append(float(ev["y"]))
                        q_preds_p.append(q)
                        horizons_p.append(h)
                    else:
                        y_true_s.append(float(ev["y"]))
                        q_preds_s.append(q)
                        horizons_s.append(h)
            ref_p = evaluate_forecasts(y_true=y_true_p, q_preds=q_preds_p, horizons=horizons_p)
            ref_s = evaluate_forecasts(y_true=y_true_s, q_preds=q_preds_s, horizons=horizons_s)
            got = scorecard["results"][regime_name]["models"]["seasonal_naive"]["dev_2021_2023"]
            for metric in ("wis", "cov80", "cov90", "mean_width80", "mean_width90", "mae", "rmse"):
                self.assertAlmostEqual(got["h1_4"][metric], ref_p[metric], places=5)
                self.assertAlmostEqual(got["h5_8"][metric], ref_s[metric], places=5)
            for qk in ("q05", "q10", "q50", "q90", "q95"):
                self.assertAlmostEqual(got["h1_4"]["pinball_by_q"][qk], ref_p["pinball_by_q"][qk], places=5)
                self.assertAlmostEqual(got["h5_8"]["pinball_by_q"][qk], ref_s["pinball_by_q"][qk], places=5)


if __name__ == "__main__":
    unittest.main()
