"""Data QA tests including real UPRI-NOAH v1.1.0 & PSA 2024 reconciliation checks."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kulambo.config import (  # noqa: E402
    PSA_PSGC_CSV,
    QC_BARANGAY_COUNT,
    QC_POPULATION_2024,
    UPRI_NOAH_BRGY_CSV,
    UPRI_NOAH_XLSX,
    UPRI_NOAH_ZIP,
)
from kulambo.data.fetch_upri_noah import (  # noqa: E402
    load_qc_weekly_rows,
    verify_upri_noah_archive,
)
from kulambo.data.fetch_weather import (  # noqa: E402
    aggregate_daily_to_period,
    apply_era5_publication_lag,
)
from kulambo.data.qa_validator import (  # noqa: E402
    count_missing_preserve_zero,
    validate_provenance_and_counts,
)
from kulambo.data.qc_surveillance import (  # noqa: E402
    build_barangay_incidence_summary,
    compute_weekly_vs_annual_reconciliation,
    disaggregate_annual_to_weekly,
    load_psa_qc_barangay_populations,
    load_upri_annual_barangay_cases,
)


class TestDataQA(unittest.TestCase):
    def test_nan_not_coerced_to_zero(self) -> None:
        counts = count_missing_preserve_zero([0.0, None, math.nan, 5.0, 0.0])
        self.assertEqual(counts, {"n_zero": 2, "n_missing": 2, "n_positive": 1})

    def test_provenance_validation_rejects_negative_and_bad_availability(self) -> None:
        bad = [{
            "observation_date": "2023-01-07",
            "period_end": "2023-01-07",
            "published_at": "2023-01-07",
            "available_at": "2023-01-01",  # earlier than period_end
            "revision_id": "v1",
            "case_count": -5.0,
        }]
        errs = validate_provenance_and_counts(bad)
        self.assertTrue(any("negative" in e for e in errs))
        self.assertTrue(any("available_at" in e for e in errs))

    def test_weather_period_aggregation_and_lag_shift(self) -> None:
        daily = [
            {"date": "2023-01-01", "precipitation_sum": 10.0, "temperature_2m_mean": 26.0},
            {"date": "2023-01-02", "precipitation_sum": 5.0, "temperature_2m_mean": 28.0},
            {"date": "2023-01-08", "precipitation_sum": 999.0, "temperature_2m_mean": 40.0},  # outside window
        ]
        agg = aggregate_daily_to_period(daily, "2023-01-01", "2023-01-07", era5_lag_days=7)
        self.assertEqual(agg["n_days_matched"], 2)
        self.assertAlmostEqual(agg["precipitation_sum"], 15.0, places=6)
        self.assertAlmostEqual(agg["temperature_2m_mean"], 27.0, places=6)
        self.assertEqual(agg["available_at"], "2023-01-14")

        shifted = apply_era5_publication_lag([{"period_end": "2023-01-07"}], era5_lag_days=7)
        self.assertEqual(shifted[0]["weather_available_at"], "2023-01-14")

    def test_annual_to_weekly_guard_raises(self) -> None:
        with self.assertRaises(ValueError):
            disaggregate_annual_to_weekly()

    @unittest.skipUnless(UPRI_NOAH_ZIP.is_file() and UPRI_NOAH_XLSX.is_file(), "Local UPRI-NOAH archive missing")
    def test_real_upri_noah_checksum_and_reconciliation(self) -> None:
        info = verify_upri_noah_archive(UPRI_NOAH_ZIP)
        self.assertEqual(info["size_bytes"], 37_293_635)

        qc = load_qc_weekly_rows(UPRI_NOAH_XLSX)
        self.assertEqual(len(qc), 832)
        self.assertEqual(validate_provenance_and_counts(qc), [])

        # Confirm NaN != 0 preserved for Pressure_ERA5-Land gap (2025 WN 40-52)
        gap_rows = [r for r in qc if r["FLAG_PRESSURE_SH_GAP"] == 1]
        self.assertEqual(len(gap_rows), 13)
        self.assertTrue(all(r["Pressure_ERA5-Land"] is None for r in gap_rows))

        brgy = load_upri_annual_barangay_cases(UPRI_NOAH_BRGY_CSV)
        self.assertEqual(len(brgy), QC_BARANGAY_COUNT)
        recon = {row["year"]: row for row in compute_weekly_vs_annual_reconciliation(qc, brgy)}
        # Verified verbatim aggregate annual totals (no holdout modeling/tuning)
        self.assertEqual(recon[2024]["weekly_sum"], 8576.0)
        self.assertEqual(recon[2024]["barangay_sum"], 9437.0)
        self.assertEqual(recon[2024]["delta_weekly_minus_brgy"], -861.0)
        self.assertEqual(recon[2025]["weekly_sum"], 11107.0)
        self.assertEqual(recon[2025]["barangay_sum"], 11548.0)
        self.assertEqual(recon[2025]["delta_weekly_minus_brgy"], -441.0)
        self.assertEqual(recon[2014]["delta_weekly_minus_brgy"], 72.0)

    @unittest.skipUnless(PSA_PSGC_CSV.is_file(), "Local PSA PSGC CSV missing")
    def test_real_psa_qc_barangay_denominators(self) -> None:
        pops = load_psa_qc_barangay_populations(PSA_PSGC_CSV)
        self.assertEqual(len(pops), QC_BARANGAY_COUNT)
        self.assertEqual(sum(p["population_2024"] for p in pops), QC_POPULATION_2024)

    @unittest.skipUnless(
        UPRI_NOAH_BRGY_CSV.is_file() and PSA_PSGC_CSV.is_file(),
        "Local UPRI-NOAH barangay CSV or PSA PSGC CSV missing",
    )
    def test_real_142_barangay_zero_orphan_psa_join(self) -> None:
        brows = load_upri_annual_barangay_cases(UPRI_NOAH_BRGY_CSV)
        prows = load_psa_qc_barangay_populations(PSA_PSGC_CSV)
        summary = build_barangay_incidence_summary(2025, brows, prows, strict_142_match=True)
        self.assertEqual(len(summary), QC_BARANGAY_COUNT)
        self.assertTrue(all(r["population_2024"] is not None and r["population_2024"] > 0 for r in summary))
        self.assertTrue(all(r["psgc_10"] is not None for r in summary))
        matched_psgc = {r["psgc_10"] for r in summary}
        self.assertEqual(len(matched_psgc), QC_BARANGAY_COUNT)
        self.assertEqual(sum(r["population_2024"] for r in summary), QC_POPULATION_2024)
        names = {r["barangay"] for r in summary}
        self.assertIn("Doña Imelda", names)
        self.assertIn("Doña Josefa", names)
        self.assertFalse(any("Ã±" in n or "Ã" in n for n in names))


if __name__ == "__main__":
    unittest.main()
