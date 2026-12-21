"""Scientific anti-leakage trap tests for Kulambo Phase 1."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kulambo.data.calendar import attach_calendar_metadata  # noqa: E402
from kulambo.data.feature_engineering import (  # noqa: E402
    build_causal_features_for_origin,
    build_supervised_table,
)
from kulambo.data.fetch_opendengue import assert_not_gapfilled_source  # noqa: E402
from kulambo.data.leakage_guard import (  # noqa: E402
    FoldMedianImputer,
    FoldScaler,
    deduplicate_against_upri_noah,
    embargo_rows,
)
from kulambo.models.baselines import RidgeQuantile, SeasonalNaive52  # noqa: E402


def _make_synth_series(entity_id: str, country_iso3: str = "PHL", admin_level: str = "city") -> list[dict]:
    rows = []
    for yr in (2018, 2019):
        for wn in range(1, 53):
            base = {
                "entity_id": entity_id,
                "country_iso3": country_iso3,
                "admin_level": admin_level,
                "YR": yr,
                "WN": wn,
                "case_count": float(20 + (wn % 10) + (yr - 2018) * 5),
                "RF_NASA": float(10.0 + wn * 0.2),
                "Temp_ERA5-Land": float(26.5 + (wn % 4) * 0.3),
                "TempMax_ERA5-Land": 31.0,
                "TempMin_ERA5-Land": 23.0,
                "RH_ERA5-Land": 78.0,
                "Pressure_ERA5-Land": 1008.0,
                "SH_ERA5-Land": 17.5,
                "revision_id": "v1",
            }
            rec = attach_calendar_metadata(base, "upri_52block", yr, wn, "Asia/Manila")
            rec["published_at"] = rec["period_end"]
            rec["available_at"] = rec["period_end"]
            rows.append(rec)
    return rows


class TestLeakageTraps(unittest.TestCase):
    def test_future_spike_in_qc_ncr_ph_leaves_features_scalers_and_preds_bit_identical(self) -> None:
        qc = _make_synth_series("PH_QC", "PHL", "city")
        ncr = _make_synth_series("PH_REG_NCR", "PHL", "region")
        ph = _make_synth_series("MS_PHILIPPINES", "PHL", "national")
        origin = qc[69]["period_end"]  # mid-2019

        # Poison future rows in QC, NCR, and PH national with +10,000 cases
        qc_p, ncr_p, ph_p = copy.deepcopy(qc), copy.deepcopy(ncr), copy.deepcopy(ph)
        for pool in (qc_p, ncr_p, ph_p):
            for r in pool:
                if r["period_end"] > origin:
                    r["case_count"] += 10_000.0
                    r["RF_NASA"] += 500.0

        # 1. Embargo filters out all poisoned future rows across QC, NCR, and PH
        clean_all = embargo_rows(qc + ncr + ph, forecast_origin=origin)
        poison_all = embargo_rows(qc_p + ncr_p + ph_p, forecast_origin=origin)
        self.assertEqual(clean_all, poison_all)

        # 2. Features at forecast_origin are bit-identical
        f_clean = build_causal_features_for_origin(qc, forecast_origin=origin, regime_name="retrospective_zero")
        f_poison = build_causal_features_for_origin(qc_p, forecast_origin=origin, regime_name="retrospective_zero")
        self.assertEqual(f_clean, f_poison)

        # 3. Fold imputer + scaler fit on embargoed rows are bit-identical
        cols = ["case_count", "RF_NASA"]
        imp_c = FoldMedianImputer().fit(clean_all, cols)
        imp_p = FoldMedianImputer().fit(poison_all, cols)
        self.assertEqual(imp_c.medians_, imp_p.medians_)

        sc_c = FoldScaler().fit(clean_all, cols)
        sc_p = FoldScaler().fit(poison_all, cols)
        self.assertEqual(sc_c.means_, sc_p.means_)
        self.assertEqual(sc_c.stds_, sc_p.stds_)

        # 4. Baseline predictions are bit-identical
        y_clean = [r["case_count"] for r in embargo_rows(qc, forecast_origin=origin)]
        y_poison = [r["case_count"] for r in embargo_rows(qc_p, forecast_origin=origin)]
        p_clean = SeasonalNaive52().fit(y_clean).predict_quantiles(4)
        p_poison = SeasonalNaive52().fit(y_poison).predict_quantiles(4)
        self.assertEqual(p_clean, p_poison)

        # Ridge check
        x_c = [[r["RF_NASA"], r["Temp_ERA5-Land"]] for r in embargo_rows(qc, forecast_origin=origin)]
        x_p = [[r["RF_NASA"], r["Temp_ERA5-Land"]] for r in embargo_rows(qc_p, forecast_origin=origin)]
        r_clean = RidgeQuantile(alpha=1.0).fit(x_c, y_clean).predict_quantiles(x_c[-4:])
        r_poison = RidgeQuantile(alpha=1.0).fit(x_p, y_poison).predict_quantiles(x_p[-4:])
        self.assertEqual(r_clean, r_poison)

    def test_cross_source_deduplication_drops_overlapping_qc_ncr_ph(self) -> None:
        primary = _make_synth_series("PH_QC", "PHL", "city")[:5]
        secondary = [
            dict(primary[0], entity_id="OD_PHILIPPINES", adm_0_name="PHILIPPINES", country_iso3="PHL"),
            dict(primary[1], entity_id="PH_REG_NCR", region="NCR", country_iso3="PHL"),
            dict(primary[2], entity_id="OD_SINGAPORE", adm_0_name="SINGAPORE", country_iso3="SGP"),
            dict(primary[2], entity_id="OD_SINGAPORE", adm_0_name="SINGAPORE", country_iso3="SGP"),  # dup
        ]
        kept, dropped = deduplicate_against_upri_noah(secondary, primary)
        self.assertEqual(dropped, 3)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["entity_id"], "OD_SINGAPORE")

    def test_primary_builder_rejects_intervention_columns(self) -> None:
        qc = _make_synth_series("PH_QC")[:10]
        origin = qc[-1]["period_end"]
        for bad_col in ("outbreak_declared", "fogging_campaign", "intervention_flag", "policy_flag"):
            poisoned = [dict(r, **{bad_col: 1}) for r in qc]
            with self.assertRaises(ValueError):
                build_causal_features_for_origin(poisoned, forecast_origin=origin)

    def test_reporting_delay_regimes_shift_lags_and_disable_weather(self) -> None:
        qc = _make_synth_series("PH_QC")[:15]
        origin = qc[-1]["period_end"]
        f0 = build_causal_features_for_origin(qc, origin, regime_name="retrospective_zero")
        f1 = build_causal_features_for_origin(qc, origin, regime_name="min_realistic")
        f2 = build_causal_features_for_origin(qc, origin, regime_name="conservative_lgu")
        fnw = build_causal_features_for_origin(qc, origin, regime_name="no_weather")

        self.assertEqual(f0["case_lag_1"], qc[-1]["case_count"])
        self.assertEqual(f1["case_lag_1"], qc[-2]["case_count"])
        self.assertEqual(f2["case_lag_1"], qc[-3]["case_count"])
        self.assertEqual(f0["RF_NASA_lag_1"], qc[-1]["RF_NASA"])
        self.assertEqual(f1["RF_NASA_lag_1"], qc[-2]["RF_NASA"])
        self.assertEqual(f2["RF_NASA_lag_1"], qc[-2]["RF_NASA"])
        self.assertFalse(any(k.startswith("RF_NASA") for k in fnw))

    def test_rejects_gapfilled_opendengue_doi(self) -> None:
        with self.assertRaises(ValueError):
            assert_not_gapfilled_source("https://doi.org/10.5281/zenodo.23973357")
        with self.assertRaises(ValueError):
            assert_not_gapfilled_source("imputed_monthly.csv")
        assert_not_gapfilled_source("Temporal_extract_East_Southeast_Asia_V1_4.zip")

    def test_feature_engineering_enforces_available_at_and_blocks_2yr_regional_gap(self) -> None:
        # 1. Late-available revision with period_end <= origin MUST be excluded
        qc = _make_synth_series("PH_QC")[:12]
        origin = qc[-1]["period_end"]
        late = copy.deepcopy(qc)
        late[-1]["case_count"] = 99999.0
        late[-1]["available_at"] = "2020-01-01"  # far after origin
        feats = build_causal_features_for_origin(late, forecast_origin=origin, regime_name="retrospective_zero")
        self.assertEqual(feats["case_lag_1"], qc[-2]["case_count"])
        self.assertNotEqual(feats["case_lag_1"], 99999.0)
        self.assertIn("period_duration_days", feats)
        self.assertEqual(feats["period_duration_days"], 7.0)

        # 2. Structural 2-year jump (2019 WN 52 -> 2022 WN 1) MUST be skipped in build_supervised_table
        rows_2019 = [
            attach_calendar_metadata(
                {"entity_id": "PH_REG_NCR", "YR": 2019, "WN": wn, "case_count": float(10 + wn)},
                "upri_52block",
                2019,
                wn,
                "Asia/Manila",
            )
            for wn in (50, 51, 52)
        ]
        rows_2022 = [
            attach_calendar_metadata(
                {"entity_id": "PH_REG_NCR", "YR": 2022, "WN": wn, "case_count": float(20 + wn)},
                "upri_52block",
                2022,
                wn,
                "Asia/Manila",
            )
            for wn in (1, 2, 3)
        ]
        table = build_supervised_table(rows_2019 + rows_2022, horizon=1, weather_cols=())
        pairs = {(r["origin_yr"], r["origin_wn"], r["target_yr"], r["target_wn"]) for r in table}
        self.assertIn((2019, 50, 2019, 51), pairs)
        self.assertIn((2019, 51, 2019, 52), pairs)
        self.assertIn((2022, 1, 2022, 2), pairs)
        self.assertIn((2022, 2, 2022, 3), pairs)
        self.assertNotIn((2019, 52, 2022, 1), pairs)


if __name__ == "__main__":
    unittest.main()
