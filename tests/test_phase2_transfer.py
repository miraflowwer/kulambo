"""Phase 2 tests: multi-region anti-leakage, gap integrity, dedup, notebook hygiene, and optional torch."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import check_release_hygiene as hygiene  # noqa: E402
from kulambo.config import UPRI_NOAH_XLSX  # noqa: E402
from kulambo.data.calendar import attach_calendar_metadata  # noqa: E402
from kulambo.data.feature_engineering import _parse_iso_date  # noqa: E402
from kulambo.experiments.run_phase2_dev import _effective_train_cutoff  # noqa: E402
from kulambo.models.bilstm import (  # noqa: E402
    BiLSTMConfig,
    build_bilstm_quantile,
    count_bilstm_params_analytic,
)
from kulambo.models.evaluation import weighted_interval_score  # noqa: E402
from kulambo.models.explainability import ATTRIBUTION_DISCLAIMER, compute_input_x_gradient  # noqa: E402
from kulambo.models.kulambo_tl import (  # noqa: E402
    HAS_TORCH,
    KulamboTLConfig,
    build_kulambo_tl,
    count_kulambo_tl_params_analytic,
    wis_pinball_loss,
    wis_pinball_loss_reference,
)
from kulambo.models.transfer_data import (  # noqa: E402
    DEV_MAX_DATE,
    UNK_ENTITY_ID,
    UNK_ENTITY_IDX,
    build_transfer_windows,
    load_all_upri_noah_sheets,
)


def _synth_weekly(
    entity_id: str,
    country_iso3: str,
    years: tuple[int, ...],
    *,
    region: str | None = None,
    setting: str | None = None,
    has_rh: bool = False,
    rain_key: str = "RF_NASA",
) -> list[dict]:
    rows: list[dict] = []
    for yr in years:
        for wn in range(1, 53):
            base: dict = {
                "entity_id": entity_id,
                "country_iso3": country_iso3,
                "YR": yr,
                "WN": wn,
                "case_count": float(15 + (wn % 12) + (yr - years[0]) * 3),
                rain_key: float(5.0 + (wn % 8) * 1.5),
                "Temp_ERA5-Land": float(26.0 + (wn % 5) * 0.4),
                "SH_ERA5-Land": float(16.5 + (wn % 6) * 0.2),
                "revision_id": "v1",
            }
            if has_rh:
                base["RH_ERA5-Land"] = float(75.0 + (wn % 7) * 0.5)
            if region is not None:
                base["region"] = region
            if setting is not None:
                base["setting"] = setting
            rec = attach_calendar_metadata(base, "upri_52block", yr, wn, "Asia/Manila")
            rec["published_at"] = rec["period_end"]
            rec["available_at"] = rec["period_end"]
            rows.append(rec)
    return rows


class TestPhase2TransferData(unittest.TestCase):
    def test_multiregion_future_spike_produces_bit_identical_windows(self) -> None:
        cutoff = "2020-12-31"
        qc = _synth_weekly("PH_QC", "PHL", (2019, 2020, 2021), has_rh=True, rain_key="RF_NASA")
        ncr = _synth_weekly("PH_REG_NCR", "PHL", (2019, 2020, 2021), region="NCR", rain_key="RF_HDX")
        reg1 = _synth_weekly("PH_REG_REGION_I", "PHL", (2019, 2020, 2021), region="REGION I", rain_key="RF_HDX")
        phl = _synth_weekly("MS_PHILIPPINES", "PHL", (2019, 2020, 2021), setting="PHILIPPINES", rain_key="RF_NASA")
        sgp = _synth_weekly("MS_SINGAPORE", "SGP", (2019, 2020, 2021), setting="SINGAPORE", rain_key="RF_NASA")

        qc_p = copy.deepcopy(qc)
        ncr_p = copy.deepcopy(ncr)
        reg1_p = copy.deepcopy(reg1)
        phl_p = copy.deepcopy(phl)
        sgp_p = copy.deepcopy(sgp)
        for pool in (qc_p, ncr_p, reg1_p, phl_p, sgp_p):
            for r in pool:
                if r["period_end"] > cutoff:
                    r["case_count"] += 10_000.0
                    r["Temp_ERA5-Land"] += 50.0

        # Pre-training pool (PH17 + non-PHL Multi-Setting)
        pre_clean = build_transfer_windows(
            pool_mode="ph17_plus_multisetting",
            context_length=16,
            cutoff_date=cutoff,
            qc_rows=qc,
            regional_rows=ncr + reg1,
            multi_setting_rows=phl + sgp,
            regime_name="retrospective_zero",
        )
        pre_poison = build_transfer_windows(
            pool_mode="ph17_plus_multisetting",
            context_length=16,
            cutoff_date=cutoff,
            qc_rows=qc_p,
            regional_rows=ncr_p + reg1_p,
            multi_setting_rows=phl_p + sgp_p,
            regime_name="retrospective_zero",
        )
        self.assertGreater(len(pre_clean), 0)
        self.assertEqual(pre_clean.x_seq, pre_poison.x_seq)
        self.assertEqual(pre_clean.y_target, pre_poison.y_target)
        self.assertEqual(pre_clean.entity_idx, pre_poison.entity_idx)
        self.assertEqual(pre_clean.scaler.means_, pre_poison.scaler.means_)  # type: ignore[union-attr]
        self.assertEqual(pre_clean.scaler.stds_, pre_poison.scaler.stds_)  # type: ignore[union-attr]

        # QC-only pool
        qc_clean = build_transfer_windows(
            pool_mode="qc_only",
            context_length=16,
            cutoff_date=cutoff,
            qc_rows=qc,
            regional_rows=ncr + reg1,
            multi_setting_rows=phl + sgp,
            regime_name="retrospective_zero",
        )
        qc_poison = build_transfer_windows(
            pool_mode="qc_only",
            context_length=16,
            cutoff_date=cutoff,
            qc_rows=qc_p,
            regional_rows=ncr_p + reg1_p,
            multi_setting_rows=phl_p + sgp_p,
            regime_name="retrospective_zero",
        )
        self.assertGreater(len(qc_clean), 0)
        self.assertEqual(qc_clean.x_seq, qc_poison.x_seq)
        self.assertEqual(qc_clean.y_target, qc_poison.y_target)

    def test_pool_deduplication_excludes_ncr_and_phl(self) -> None:
        qc = _synth_weekly("PH_QC", "PHL", (2018, 2019), has_rh=True, rain_key="RF_NASA")
        ncr = _synth_weekly("PH_REG_NCR", "PHL", (2018, 2019), region="NCR", rain_key="RF_HDX")
        reg1 = _synth_weekly("PH_REG_REGION_I", "PHL", (2018, 2019), region="REGION I", rain_key="RF_HDX")
        phl = _synth_weekly("MS_PHILIPPINES", "PHL", (2018, 2019), setting="PHILIPPINES", rain_key="RF_NASA")
        sgp = _synth_weekly("MS_SINGAPORE", "SGP", (2018, 2019), setting="SINGAPORE", rain_key="RF_NASA")

        ds_qc_ph17 = build_transfer_windows(
            pool_mode="qc_plus_ph17",
            context_length=16,
            cutoff_date="2019-12-31",
            qc_rows=qc,
            regional_rows=ncr + reg1,
            multi_setting_rows=phl + sgp,
            regime_name="retrospective_zero",
        )
        eids_ph17 = {m["entity_id"] for m in ds_qc_ph17.meta}
        self.assertIn("PH_QC", eids_ph17)
        self.assertIn("PH_REG_REGION_I", eids_ph17)
        self.assertNotIn("PH_REG_NCR", eids_ph17)
        self.assertEqual(ds_qc_ph17.entity_vocab[UNK_ENTITY_ID], UNK_ENTITY_IDX)

        # Optional ablation flag include_ncr=True admits NCR when explicitly requested.
        ds_with_ncr = build_transfer_windows(
            pool_mode="qc_plus_ph17",
            context_length=16,
            cutoff_date="2019-12-31",
            qc_rows=qc,
            regional_rows=ncr + reg1,
            multi_setting_rows=phl + sgp,
            include_ncr=True,
            regime_name="retrospective_zero",
        )
        self.assertIn("PH_REG_NCR", {m["entity_id"] for m in ds_with_ncr.meta})

        ds_pre = build_transfer_windows(
            pool_mode="ph17_plus_multisetting",
            context_length=16,
            cutoff_date="2019-12-31",
            qc_rows=qc,
            regional_rows=ncr + reg1,
            multi_setting_rows=phl + sgp,
            regime_name="retrospective_zero",
        )
        eids_pre = {m["entity_id"] for m in ds_pre.meta}
        self.assertIn("PH_REG_REGION_I", eids_pre)
        self.assertIn("MS_SINGAPORE", eids_pre)
        self.assertNotIn("PH_REG_NCR", eids_pre)
        self.assertNotIn("MS_PHILIPPINES", eids_pre)
        self.assertNotIn("PH_QC", eids_pre)

    def test_holdout_isolation_rejects_cutoff_after_2023(self) -> None:
        qc = _synth_weekly("PH_QC", "PHL", (2022, 2023), has_rh=True)
        with self.assertRaises(RuntimeError):
            build_transfer_windows(
                pool_mode="qc_only",
                context_length=16,
                cutoff_date="2024-01-01",
                qc_rows=qc,
                enforce_dev_holdout=True,
            )
        with self.assertRaises(RuntimeError):
            build_transfer_windows(
                pool_mode="qc_only",
                context_length=16,
                cutoff_date="2025-12-31",
                qc_rows=qc,
                enforce_dev_holdout=True,
            )

    @unittest.skipUnless(UPRI_NOAH_XLSX.is_file(), "Real UPRI-NOAH xlsx not present locally")
    def test_real_upri_noah_gap_integrity_and_delay_regimes(self) -> None:
        sheets = load_all_upri_noah_sheets(UPRI_NOAH_XLSX)
        ds = build_transfer_windows(
            pool_mode="ph17_plus_multisetting",
            context_length=26,
            horizon=8,
            cutoff_date=DEV_MAX_DATE,
            qc_rows=sheets["qc"],
            regional_rows=sheets["regional"],
            multi_setting_rows=sheets["multi_setting"],
            regime_name="retrospective_zero",
            enforce_dev_holdout=True,
        )
        self.assertGreater(len(ds), 1000)
        eids = {m["entity_id"] for m in ds.meta}
        self.assertNotIn("PH_REG_NCR", eids)
        self.assertNotIn("MS_PHILIPPINES", eids)
        self.assertNotIn("PH_QC", eids)
        self.assertEqual(len(eids), 16 + 7)  # 16 non-NCR PH regions + 7 non-PHL countries

        for m in ds.meta:
            origin_dt = _parse_iso_date(m["forecast_origin"])
            last_target_dt = _parse_iso_date(m["target_period_ends"][-1])
            self.assertLessEqual(m["target_period_ends"][-1], DEV_MAX_DATE)
            # 8 weekly blocks allow at most one 8- or 9-day Dec 31 block-52 (+2 days).
            elapsed = (last_target_dt - origin_dt).days
            self.assertGreater(elapsed, 0)
            self.assertLessEqual(elapsed, 8 * 7 + 2)
            # Regional Data must never bridge the 2020-2021 gap.
            if m["entity_id"].startswith("PH_REG_") and m["origin_yr"] <= 2019:
                self.assertLessEqual(m["target_yrs"][-1], 2019)
            # Multi-Setting gap countries must never bridge 2019->2021 (or COL 2018->2021).
            if m["entity_id"] in ("MS_BRAZIL", "MS_MEXICO", "MS_PERU") and m["origin_yr"] <= 2019:
                self.assertLessEqual(m["target_yrs"][-1], 2019)
            if m["entity_id"] == "MS_COLOMBIA" and m["origin_yr"] <= 2018:
                self.assertLessEqual(m["target_yrs"][-1], 2018)

        # Verify all 4 reporting-delay regimes build NaN-free tensors with expected channel dims.
        for reg_name, exp_c in (
            ("retrospective_zero", 12),
            ("min_realistic", 12),
            ("conservative_lgu", 12),
            ("no_weather", 4),
        ):
            ds_r = build_transfer_windows(
                pool_mode="qc_only",
                context_length=26,
                cutoff_date=DEV_MAX_DATE,
                qc_rows=sheets["qc"],
                regime_name=reg_name,
            )
            self.assertEqual(len(ds_r.feature_names), exp_c)
            self.assertEqual(len(ds_r.x_seq[0][0]), exp_c)
            for row in ds_r.x_seq:
                for step in row:
                    for val in step:
                        self.assertEqual(val, val)  # not NaN

        # Regional / Multi-Setting lack RH_ERA5-Land -> rh mask must be 0.0.
        rh_mask_idx = ds.feature_names.index("mask_rh")
        self.assertEqual(ds.x_seq[0][-1][rh_mask_idx], 0.0)

    def test_param_budgets_and_wis_pinball_identity(self) -> None:
        p_tiny = count_kulambo_tl_params_analytic("tiny", in_channels=12, num_entities=32, horizon=8)
        p_small = count_kulambo_tl_params_analytic("small", in_channels=12, num_entities=32, horizon=8)
        p_base = count_kulambo_tl_params_analytic("base", in_channels=12, num_entities=32, horizon=8)
        p_bilstm = count_bilstm_params_analytic(in_channels=12, num_entities=32, horizon=8)
        self.assertTrue(45_000 <= p_tiny <= 60_000, f"tiny={p_tiny}")
        self.assertTrue(160_000 <= p_small <= 200_000, f"small={p_small}")
        self.assertTrue(400_000 <= p_base <= 480_000, f"base={p_base}")
        self.assertTrue(160_000 <= p_bilstm <= 200_000, f"bilstm={p_bilstm}")

        # Verify pure-stdlib pinball identity matches evaluation.weighted_interval_score exactly.
        y = [[10.0, 20.0, 5.0, 40.0, 30.0, 12.0, 8.0, 50.0]]
        q = [[[4.0, 8.0, 11.0, 18.0, 22.0]] * 8]
        ref_loss = wis_pinball_loss_reference(y, q, primary_weight=1.0, secondary_weight=0.25)
        h_w = [1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25]
        manual = sum(
            w * weighted_interval_score(y[0][h], q[0][h])
            for h, w in enumerate(h_w)
        ) / sum(h_w)
        self.assertAlmostEqual(ref_loss, manual, places=10)

    def test_phase2_colab_notebook_valid_and_clean(self) -> None:
        nb_path = ROOT / "notebooks" / "02_phase2_kulambo_tl_dev.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("https://github.com/miraflowwer/kulambo.git", joined)
        self.assertIn("verify_upri_noah_archive", joined)
        self.assertIn("UPRI_NOAH_SHA256", joined)
        self.assertIn("HARD_MAX_MINUTES = 30", joined)
        self.assertIn("validate_artifacts.py", joined)
        self.assertIn("winner_gates_by_comparator", joined)
        self.assertIn("winner_regime", joined)
        self.assertNotIn("GITHUB_TOKEN", joined)
        for forbidden in ("drive.mount", "google.colab import files", "huggingface_hub", "upload_file", "HfApi"):
            self.assertNotIn(forbidden, joined)
        for label, pat in hygiene.SECRET_PATTERNS:
            self.assertIsNone(pat.search(joined), f"Potential secret {label} in notebook")

    def test_effective_train_cutoff_respects_surveillance_delay(self) -> None:
        self.assertEqual(_effective_train_cutoff("2021-01-21", surv_delay_weeks=2), "2021-01-07")
        self.assertEqual(_effective_train_cutoff("2021-01-21", surv_delay_weeks=0), "2021-01-21")
        with self.assertRaises(ValueError):
            _effective_train_cutoff("2021-01-21", surv_delay_weeks=-1)

        qc = _synth_weekly("PH_QC", "PHL", (2020, 2021), has_rh=True)
        origin = "2021-01-21"
        train_cutoff = _effective_train_cutoff(origin, surv_delay_weeks=2)
        ds = build_transfer_windows(
            pool_mode="qc_only",
            context_length=16,
            horizon=8,
            cutoff_date=train_cutoff,
            qc_rows=qc,
            regime_name="conservative_lgu",
            enforce_dev_holdout=True,
            scaler_cutoff_date=train_cutoff,
        )
        self.assertGreater(len(ds), 0)
        for meta in ds.meta:
            for t_end in meta["target_period_ends"]:
                self.assertLessEqual(t_end, "2021-01-07")

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local stdlib environment")
    def test_torch_models_noncrossing_params_loss_and_attribution(self) -> None:
        import torch

        x = torch.rand(4, 26, 12)
        e = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        y = torch.rand(4, 8) * 30.0

        for tier in ("tiny", "small", "base"):
            mdl = build_kulambo_tl(KulamboTLConfig(tier=tier, in_channels=12, num_entities=32, horizon=8))
            expected = count_kulambo_tl_params_analytic(tier, in_channels=12, num_entities=32, horizon=8)
            self.assertEqual(mdl.count_parameters(), expected)
            out = mdl(x, e)
            self.assertEqual(tuple(out.shape), (4, 8, 5))
            self.assertTrue(bool((out >= 0.0).all()))
            self.assertTrue(bool((out[:, :, 1:] >= out[:, :, :-1]).all()))

        lstm = build_bilstm_quantile(BiLSTMConfig(in_channels=12, num_entities=32, horizon=8))
        self.assertEqual(
            lstm.count_parameters(),
            count_bilstm_params_analytic(in_channels=12, num_entities=32, horizon=8),
        )
        out_l = lstm(x, e)
        loss = wis_pinball_loss(y, out_l, 1.0, 0.25)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()

        names = [f"ch_{i}" for i in range(12)]
        attr = compute_input_x_gradient(lstm, x, e, names, horizon_idx=0, quantile_idx=2)
        self.assertEqual(attr["attribution_disclaimer"], ATTRIBUTION_DISCLAIMER)
        self.assertEqual(len(attr["by_channel"]), 12)


if __name__ == "__main__":
    unittest.main()
