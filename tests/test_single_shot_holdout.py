"""Unit tests for the strictly locked Single-Shot 2024-2025 Holdout runner.

Uses synthetic weekly rows ONLY (never touches real 2024-2025 UPRI-NOAH holdout data).
Covers:
1. Stage-1 pre-training strictly rejects any row with period_end > "2023-12-31".
2. Holdout expanding training strictly respects _effective_train_cutoff(block_cutoff, surv_delay)
   and never sees future holdout targets (verified with +100,000 future poisoning).
3. Fold-only median imputation handles the 2025 WN 40-52 Pressure/SH NaN gap cleanly.
4. feb2025_replay_trace schema & causal PIDSR thresholds contain zero intervention features.
5. Honest empirical winner selection gate (both pass and fail branches).
6. Synthetic end-to-end mini-run (seasonal_naive, ridge) passes validate_manifest_dict
   and resumes cleanly from checkpoints.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import validate_artifacts as val_art  # noqa: E402
from kulambo.config import FORBIDDEN_INTERVENTION_SUBSTRINGS, QC_PRIMARY_WEATHER_COLUMNS  # noqa: E402
from kulambo.data.calendar import attach_calendar_metadata  # noqa: E402
from kulambo.data.feature_engineering import build_supervised_table  # noqa: E402
from kulambo.experiments.run_phase1_baselines import DEFAULT_CASE_LAGS, RIDGE_WEATHER_COLS, RIDGE_WEATHER_LAGS  # noqa: E402
from kulambo.experiments.run_phase2_dev import _effective_train_cutoff  # noqa: E402
from kulambo.experiments.run_single_shot_holdout import (  # noqa: E402
    _predict_holdout_tabular_model,
    build_feb2025_replay_trace,
    build_holdout_pretrain_dataset,
    build_holdout_qc_train_windows,
    build_winner_selection_summary,
    filter_tabular_train_rows,
    run_single_shot_holdout,
)
from kulambo.models.kulambo_tl import HAS_TORCH  # noqa: E402


def _synth_weekly_series(
    entity_id: str,
    country_iso3: str,
    years: tuple[int, ...],
    *,
    region: str | None = None,
    setting: str | None = None,
    include_full_qc_weather: bool = False,
    simulate_2025_pressure_sh_gap: bool = False,
    surge_early_2025: bool = False,
) -> list[dict]:
    rows: list[dict] = []
    for yr in years:
        for wn in range(1, 53):
            seasonal = 25.0 + 18.0 * math.sin(2.0 * math.pi * (wn - 1) / 52.0)
            trend = float((yr - years[0]) * 2.5)
            cases = max(2.0, seasonal + trend + float((wn * 3 + yr) % 7))
            if surge_early_2025 and yr == 2025 and 4 <= wn <= 10:
                cases += 180.0

            rec: dict = {
                "entity_id": entity_id,
                "country_iso3": country_iso3,
                "YR": yr,
                "WN": wn,
                "case_count": cases,
                "revision_id": "v1",
            }
            if include_full_qc_weather:
                in_gap = simulate_2025_pressure_sh_gap and yr == 2025 and wn >= 40
                rec["RF_NASA"] = float(4.0 + (wn % 9) * 1.3)
                rec["Temp_ERA5-Land"] = float(26.5 + (wn % 6) * 0.4)
                rec["TempMax_ERA5-Land"] = float(31.0 + (wn % 5) * 0.5)
                rec["TempMin_ERA5-Land"] = float(23.0 + (wn % 4) * 0.3)
                rec["RH_ERA5-Land"] = float(76.0 + (wn % 8) * 0.6)
                rec["Pressure_ERA5-Land"] = None if in_gap else float(1010.0 + (wn % 5) * 0.2)
                rec["SH_ERA5-Land"] = None if in_gap else float(16.2 + (wn % 7) * 0.15)
            else:
                rec["RF_HDX" if region is not None else "RF_NASA"] = float(5.0 + (wn % 7))
                rec["Temp_ERA5-Land"] = float(26.0 + (wn % 5) * 0.3)
                rec["SH_ERA5-Land"] = float(16.0 + (wn % 5) * 0.2)

            if region is not None:
                rec["region"] = region
            if setting is not None:
                rec["setting"] = setting

            out = attach_calendar_metadata(rec, "upri_52block", yr, wn, "Asia/Manila")
            out["published_at"] = out["period_end"]
            out["available_at"] = out["period_end"]
            rows.append(out)
    return rows


class TestSingleShotHoldout(unittest.TestCase):
    def test_stage1_pretrain_strictly_rejects_post_2023_rows(self) -> None:
        reg_clean = _synth_weekly_series("PH_REG_REGION_I", "PHL", (2021, 2022, 2023), region="REGION I")
        ncr_clean = _synth_weekly_series("PH_REG_NCR", "PHL", (2021, 2022, 2023), region="NCR")
        ms_sgp = _synth_weekly_series("MS_SINGAPORE", "SGP", (2021, 2022, 2023), setting="SINGAPORE")
        ms_phl = _synth_weekly_series("MS_PHILIPPINES", "PHL", (2021, 2022, 2023), setting="PHILIPPINES")

        ds = build_holdout_pretrain_dataset(
            regional_rows=reg_clean + ncr_clean,
            multi_setting_rows=ms_sgp + ms_phl,
            context_length=26,
            surv_delay=0,
            pretrain_max_date="2023-12-31",
        )
        self.assertGreater(len(ds), 0)
        self.assertEqual(len(ds.feature_names), 4)
        self.assertNotIn("PH_REG_NCR", ds.entity_vocab)
        self.assertNotIn("MS_PHILIPPINES", ds.entity_vocab)
        for m in ds.meta:
            self.assertLessEqual(str(m["forecast_origin"]), "2023-12-31")
            self.assertLessEqual(max(str(d) for d in m["target_period_ends"]), "2023-12-31")

        # Any 2024+ regional row MUST raise RuntimeError
        reg_leak = reg_clean + _synth_weekly_series("PH_REG_REGION_I", "PHL", (2024,), region="REGION I")[:1]
        with self.assertRaises(RuntimeError):
            build_holdout_pretrain_dataset(
                regional_rows=reg_leak,
                multi_setting_rows=ms_sgp,
                context_length=26,
                surv_delay=0,
            )

        # Any 2024+ multi-setting row MUST raise RuntimeError
        ms_leak = ms_sgp + _synth_weekly_series("MS_SINGAPORE", "SGP", (2024,), setting="SINGAPORE")[:1]
        with self.assertRaises(RuntimeError):
            build_holdout_pretrain_dataset(
                regional_rows=reg_clean,
                multi_setting_rows=ms_leak,
                context_length=26,
                surv_delay=0,
            )

        # pretrain_max_date > "2023-12-31" MUST raise RuntimeError
        with self.assertRaises(RuntimeError):
            build_holdout_pretrain_dataset(
                regional_rows=reg_clean,
                multi_setting_rows=ms_sgp,
                context_length=26,
                surv_delay=0,
                pretrain_max_date="2024-01-07",
            )

    def test_holdout_expanding_training_respects_effective_train_cutoff(self) -> None:
        qc_clean = _synth_weekly_series(
            "PH_QC",
            "PHL",
            (2019, 2020, 2021, 2022, 2023, 2024, 2025),
            include_full_qc_weather=True,
        )
        block_cutoff = "2024-07-08"

        for surv_delay in (0, 1, 2):
            expected_cutoff = _effective_train_cutoff(block_cutoff, surv_delay)
            qc_poison = copy.deepcopy(qc_clean)
            for row in qc_poison:
                if str(row["period_end"]) > expected_cutoff:
                    row["case_count"] = float(row["case_count"]) + 100_000.0
                    row["Temp_ERA5-Land"] = float(row["Temp_ERA5-Land"]) + 50.0

            ds_clean, cutoff_c = build_holdout_qc_train_windows(
                qc_clean,
                block_cutoff=block_cutoff,
                surv_delay=surv_delay,
                context_length=26,
            )
            ds_poison, cutoff_p = build_holdout_qc_train_windows(
                qc_poison,
                block_cutoff=block_cutoff,
                surv_delay=surv_delay,
                context_length=26,
            )
            self.assertEqual(cutoff_c, expected_cutoff)
            self.assertEqual(cutoff_p, expected_cutoff)
            self.assertGreater(len(ds_clean), 0)
            self.assertEqual(ds_clean.x_seq, ds_poison.x_seq)
            self.assertEqual(ds_clean.y_target, ds_poison.y_target)
            self.assertEqual(ds_clean.entity_idx, ds_poison.entity_idx)
            for m in ds_clean.meta:
                self.assertLessEqual(max(str(d) for d in m["target_period_ends"]), expected_cutoff)

        # Verify tabular training cutoff and bit-identical block predictions under future poisoning
        tbl_clean = build_supervised_table(
            series_rows=qc_clean,
            horizon=4,
            case_lags=DEFAULT_CASE_LAGS,
            weather_lags=RIDGE_WEATHER_LAGS,
            weather_cols=RIDGE_WEATHER_COLS,
            regime_name="conservative_lgu",
        )
        tr_rows, tr_cut = filter_tabular_train_rows(tbl_clean, block_cutoff=block_cutoff, surv_delay=2)
        self.assertEqual(tr_cut, _effective_train_cutoff(block_cutoff, 2))
        self.assertGreater(len(tr_rows), 0)
        for r in tr_rows:
            self.assertLessEqual(str(r["target_period_end"]), tr_cut)

        # Poison targets strictly after block_cutoff (and all rows > 2024-07-08): early 2024 preds must match
        qc_future_poison = copy.deepcopy(qc_clean)
        for row in qc_future_poison:
            if str(row["period_end"]) > "2024-06-30":
                row["case_count"] = float(row["case_count"]) + 100_000.0
        tbl_poison = build_supervised_table(
            series_rows=qc_future_poison,
            horizon=4,
            case_lags=DEFAULT_CASE_LAGS,
            weather_lags=RIDGE_WEATHER_LAGS,
            weather_cols=RIDGE_WEATHER_COLS,
            regime_name="conservative_lgu",
        )
        ev_clean = [r for r in tbl_clean if "2024-01-01" <= str(r["target_period_end"]) <= "2024-06-30"]
        ev_poison = [r for r in tbl_poison if "2024-01-01" <= str(r["target_period_end"]) <= "2024-06-30"]
        p_clean, _ = _predict_holdout_tabular_model(
            model_name="ridge",
            all_rows=tbl_clean,
            eval_rows=ev_clean,
            horizon=4,
            surv_delay=2,
        )
        p_poison, _ = _predict_holdout_tabular_model(
            model_name="ridge",
            all_rows=tbl_poison,
            eval_rows=ev_poison,
            horizon=4,
            surv_delay=2,
        )
        self.assertEqual(p_clean, p_poison)

    def test_tabular_2025_wn40_52_pressure_sh_gap_nan_safe(self) -> None:
        qc_gap = _synth_weekly_series(
            "PH_QC",
            "PHL",
            (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025),
            include_full_qc_weather=True,
            simulate_2025_pressure_sh_gap=True,
        )
        gap_rows = [r for r in qc_gap if int(r["YR"]) == 2025 and int(r["WN"]) >= 40]
        self.assertEqual(len(gap_rows), 13)
        self.assertTrue(all(r["Pressure_ERA5-Land"] is None and r["SH_ERA5-Land"] is None for r in gap_rows))

        tbl = build_supervised_table(
            series_rows=qc_gap,
            horizon=1,
            case_lags=DEFAULT_CASE_LAGS,
            weather_lags=(1, 2, 4),
            weather_cols=QC_PRIMARY_WEATHER_COLUMNS,
            regime_name="retrospective_zero",
        )
        ev = [r for r in tbl if "2024-01-01" <= str(r["target_period_end"]) <= "2025-12-31"]
        self.assertEqual(len(ev), 104)
        preds, snap_q = _predict_holdout_tabular_model(
            model_name="ridge",
            all_rows=tbl,
            eval_rows=ev,
            horizon=1,
            surv_delay=0,
            snapshot_feature_row=ev[-1],
            snapshot_cutoff="2025-12-31",
        )
        self.assertEqual(len(preds), 104)
        assert snap_q is not None
        for q_row in list(preds.values()) + [snap_q]:
            self.assertEqual(len(q_row), 5)
            self.assertTrue(all(math.isfinite(v) and v >= 0.0 for v in q_row))
            self.assertEqual(q_row, sorted(q_row))

    def test_feb2025_replay_trace_schema_and_causal_pidsr_zero_interventions(self) -> None:
        qc_rows = _synth_weekly_series(
            "PH_QC",
            "PHL",
            (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025),
            include_full_qc_weather=True,
            surge_early_2025=True,
        )
        # Build synthetic h=1..4 records for all 4 replay models
        recs_by_model: dict[str, list[dict]] = {m: [] for m in ("kulambo_tl", "lightgbm", "chronos2", "seasonal_naive")}
        for h in (1, 2, 3, 4):
            tbl = build_supervised_table(
                series_rows=qc_rows,
                horizon=h,
                case_lags=(),
                weather_lags=(),
                weather_cols=(),
                regime_name="no_weather",
            )
            for r in tbl:
                if "2024-01-01" <= str(r["target_period_end"]) <= "2025-12-31":
                    y = float(r["y"])
                    for idx, m_name in enumerate(recs_by_model.keys()):
                        scale = 1.0 + 0.02 * idx
                        recs_by_model[m_name].append({
                            "forecast_origin": str(r["forecast_origin"]),
                            "origin_yr": int(r["origin_yr"]),
                            "origin_wn": int(r["origin_wn"]),
                            "target_period_end": str(r["target_period_end"]),
                            "target_yr": int(r["target_yr"]),
                            "target_wn": int(r["target_wn"]),
                            "horizon": h,
                            "y": y,
                            "q_pred": [
                                max(0.0, y * 0.7 * scale),
                                max(0.0, y * 0.85 * scale),
                                y * scale,
                                y * 1.15 * scale,
                                y * 1.3 * scale,
                            ],
                        })

        trace = build_feb2025_replay_trace(
            qc_le_holdout=qc_rows,
            records_by_replay_model=recs_by_model,
            model_regimes={
                "kulambo_tl": "holdout_delay_0",
                "lightgbm": "no_weather",
                "chronos2": "holdout_delay_0",
                "seasonal_naive": "holdout_delay_0",
            },
        )
        self.assertEqual(trace["window"]["start_yr_wn"], [2024, 44])
        self.assertEqual(trace["window"]["end_yr_wn"], [2025, 20])
        self.assertEqual(trace["window"]["n_weeks"], 29)
        self.assertFalse(trace["uses_policy_or_event_features"])
        self.assertEqual(trace["models_included"], ["kulambo_tl", "lightgbm", "chronos2", "seasonal_naive"])

        # Zero forbidden intervention substrings in any key
        all_keys = set(trace.keys()) | set(trace["weeks"][0].keys())
        for k in all_keys:
            low = k.lower()
            for term in FORBIDDEN_INTERVENTION_SUBSTRINGS:
                self.assertNotIn(term, low)

        # Verify causal PIDSR thresholds & forecast structure across all 29 weeks
        saw_surge_exceed = False
        for wk in trace["weeks"]:
            t_yr = wk["target_yr"]
            std_refs = wk["pidsr_standard_5yr"]["reference_years"]
            cov_refs = wk["pidsr_covid_excl_2020_2021"]["reference_years"]
            self.assertTrue(all(y < t_yr for y in std_refs))
            self.assertTrue(all(y < t_yr for y in cov_refs))
            self.assertNotIn(2020, cov_refs)
            self.assertNotIn(2021, cov_refs)
            if wk["pidsr_standard_5yr"]["observed_exceeds_epidemic"]:
                saw_surge_exceed = True
            for m_name in ("kulambo_tl", "lightgbm", "chronos2", "seasonal_naive"):
                for h in (1, 2, 3, 4):
                    fh = wk["forecasts"][m_name][f"h{h}"]
                    qs = [fh["quantiles"][k] for k in ("q05", "q10", "q50", "q90", "q95")]
                    self.assertEqual(qs, sorted(qs))
                    for pkey in (
                        "prob_exceed_alert_std",
                        "prob_exceed_epidemic_std",
                        "prob_exceed_alert_covid_excl",
                        "prob_exceed_epidemic_covid_excl",
                    ):
                        self.assertGreaterEqual(fh[pkey], 0.0)
                        self.assertLessEqual(fh[pkey], 1.0)
        self.assertTrue(saw_surge_exceed)

        # Reject any forbidden intervention column injected into QC rows
        poisoned_qc = copy.deepcopy(qc_rows)
        poisoned_qc[0]["outbreak_declared"] = 1
        with self.assertRaises(ValueError):
            build_feb2025_replay_trace(
                qc_le_holdout=poisoned_qc,
                records_by_replay_model=recs_by_model,
                model_regimes={"kulambo_tl": "holdout_delay_0"},
            )

    def test_winner_selection_gate_honest_pass_and_fail_selection(self) -> None:
        def _mk_entry(model: str, regime: str, wis: float, cov80: float, cov90: float, fa: float, deployable: bool) -> dict:
            return {
                "model": model,
                "regime": regime,
                "is_browser_deployable": deployable,
                "metrics": {
                    "h1_4": {"wis": wis, "cov80": cov80, "cov90": cov90},
                    "h5_8": {"wis": wis * 1.4},
                    "outbreak_standard_5yr": {"epidemic_h1_4_mean": {"false_alarms_per_year": fa}},
                    "outbreak_covid_excl_2020_2021": {"epidemic_h1_4_mean": {"false_alarms_per_year": fa}},
                },
            }

        # Case A: kulambo_tl passes against best deployable local (lightgbm), while chronos2 has lower WIS
        entries_pass = {
            "kulambo_tl@holdout_delay_0": _mk_entry("kulambo_tl", "holdout_delay_0", 7.0, 0.80, 0.90, 0.5, True),
            "lightgbm@no_weather": _mk_entry("lightgbm", "no_weather", 8.5, 0.72, 0.85, 0.5, True),
            "seasonal_naive@holdout_delay_0": _mk_entry("seasonal_naive", "holdout_delay_0", 16.0, 0.88, 0.98, 1.0, True),
            "chronos2@holdout_delay_0": _mk_entry("chronos2", "holdout_delay_0", 6.5, 0.78, 0.89, 0.5, False),
        }
        pairs_pass = {
            "lightgbm@no_weather": {
                "circular_block_bootstrap_h1_4": {"mean_diff": -1.5, "ci95_excludes_zero": True},
            },
            "seasonal_naive@holdout_delay_0": {
                "circular_block_bootstrap_h1_4": {"mean_diff": -9.0, "ci95_excludes_zero": True},
            },
            "chronos2@holdout_delay_0": {
                "circular_block_bootstrap_h1_4": {"mean_diff": 0.5, "ci95_excludes_zero": False},
            },
        }
        res_pass = build_winner_selection_summary(delay0_entries=entries_pass, pairwise_vs_kulambo_tl=pairs_pass)
        self.assertTrue(res_pass["gate_vs_best_deployable_local"]["passed"])
        self.assertEqual(res_pass["deployment_winner"]["model"], "kulambo_tl")
        self.assertEqual(res_pass["best_deployable_local_baseline"]["model"], "lightgbm")
        self.assertEqual(res_pass["best_overall_baseline"]["model"], "chronos2")
        self.assertIn("audit_note", res_pass["best_overall_baseline"])
        self.assertFalse(res_pass["gate_vs_best_overall"]["passed"])

        # Case B: kulambo_tl fails Cov80 calibration (0.70 outside 0.74..0.86) -> binding fallback to lightgbm
        entries_fail = copy.deepcopy(entries_pass)
        entries_fail["kulambo_tl@holdout_delay_0"]["metrics"]["h1_4"]["cov80"] = 0.70
        res_fail = build_winner_selection_summary(delay0_entries=entries_fail, pairwise_vs_kulambo_tl=pairs_pass)
        self.assertFalse(res_fail["gate_vs_best_deployable_local"]["passed"])
        self.assertEqual(res_fail["deployment_winner"]["model"], "lightgbm")
        self.assertEqual(res_fail["deployment_winner"]["regime"], "no_weather")
        self.assertTrue(res_fail["deployment_winner"]["failed_kulambo_tl_criteria"])

    def test_synthetic_end_to_end_mini_run_passes_manifest_validation_and_resume(self) -> None:
        qc_synth = _synth_weekly_series(
            "PH_QC",
            "PHL",
            (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025),
            include_full_qc_weather=True,
            simulate_2025_pressure_sh_gap=True,
            surge_early_2025=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "holdout_mini"
            sc1 = run_single_shot_holdout(
                models=("seasonal_naive", "ridge"),
                output_dir=out_dir,
                sheets={"qc": qc_synth},
                n_bootstrap_resamples=200,
                export_onnx_seeds="none",
                resume=True,
                verbose=False,
            )

            # All required JSON artifacts exist; zero ODbL barangay CSV/JSON tables exported
            manifest_path = out_dir / "holdout_run_manifest.json"
            scorecard_path = out_dir / "holdout_scorecard.json"
            replay_path = out_dir / "feb2025_replay_trace.json"
            snapshot_path = out_dir / "holdout_snapshot_2025w52.json"
            for p in (manifest_path, scorecard_path, replay_path, snapshot_path):
                self.assertTrue(p.is_file(), f"Missing artifact: {p.name}")
            self.assertFalse((out_dir / "barangay_descriptive_2010_2025.json").exists())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            errors = val_art.validate_manifest_dict(manifest)
            self.assertEqual(errors, [], f"Manifest validation errors: {errors}")
            self.assertTrue(manifest["is_retrospective_backtest"])
            self.assertEqual(manifest["scope"], "single_shot_holdout_2024_2025")

            # Verify replay trace & snapshot content
            replay = json.loads(replay_path.read_text(encoding="utf-8"))
            self.assertEqual(replay["window"]["n_weeks"], 29)
            self.assertIn("seasonal_naive", replay["models_included"])

            snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
            self.assertEqual(snap["data_cutoff"], "2025-12-31")
            self.assertTrue(snap["is_retrospective_backtest"])
            self.assertEqual(len(snap["causal_pidsr_thresholds"]), 8)
            self.assertEqual(len(snap["models"]["ridge"]["forecasts"]), 8)
            self.assertEqual(len(snap["models"]["seasonal_naive"]["forecasts"]), 8)

            # Verify checkpoint resume produces identical scorecard metrics
            self.assertTrue((out_dir / "checkpoints").is_dir())
            sc2 = run_single_shot_holdout(
                models=("seasonal_naive", "ridge"),
                output_dir=out_dir,
                sheets={"qc": qc_synth},
                n_bootstrap_resamples=200,
                export_onnx_seeds="none",
                resume=True,
                verbose=False,
            )
            self.assertEqual(
                sc1["results"]["ridge"]["no_weather"]["h1_4"]["wis"],
                sc2["results"]["ridge"]["no_weather"]["h1_4"]["wis"],
            )
            self.assertEqual(
                sc1["results"]["seasonal_naive"]["holdout_delay_0"]["h1_4"]["wis"],
                sc2["results"]["seasonal_naive"]["holdout_delay_0"]["h1_4"]["wis"],
            )

    @unittest.skipUnless(HAS_TORCH, "PyTorch optional dependency not installed")
    def test_optional_torch_single_seed_synthetic_holdout_pipeline(self) -> None:
        qc_synth = _synth_weekly_series(
            "PH_QC",
            "PHL",
            (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025),
            include_full_qc_weather=True,
            surge_early_2025=True,
        )
        reg_synth = _synth_weekly_series("PH_REG_REGION_I", "PHL", (2021, 2022, 2023), region="REGION I")
        ms_synth = _synth_weekly_series("MS_SINGAPORE", "SGP", (2021, 2022, 2023), setting="SINGAPORE")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "holdout_torch_mini"
            sc = run_single_shot_holdout(
                models=("seasonal_naive", "kulambo_tl"),
                output_dir=out_dir,
                sheets={"qc": qc_synth, "regional": reg_synth, "multi_setting": ms_synth},
                device_name="cpu",
                seeds=(42,),
                pretrain_epochs=1,
                ft_epochs=1,
                patience=1,
                n_bootstrap_resamples=100,
                export_onnx_seeds="none",
                resume=True,
                verbose=False,
            )
            manifest = json.loads((out_dir / "holdout_run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(val_art.validate_manifest_dict(manifest), [])
            self.assertIn("seasonal_naive@holdout_delay_0", sc["pairwise_comparisons_kulambo_tl_d0"])
            pair = sc["pairwise_comparisons_kulambo_tl_d0"]["seasonal_naive@holdout_delay_0"]
            self.assertIn("circular_block_bootstrap_h1_4", pair)
            self.assertIn("hln_modified_dm_h1_4", pair)
            self.assertIn("h1", pair["hln_modified_dm_h1_4"]["by_horizon"])
            self.assertTrue((out_dir / "kulambo_tl_holdout_attr_h1.json").is_file())


if __name__ == "__main__":
    unittest.main()
