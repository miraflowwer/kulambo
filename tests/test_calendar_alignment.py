"""Unit tests for calendar bounds, timezone resolution, lag masking, and safe joins."""

from __future__ import annotations

import json
import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kulambo.data.calendar import (  # noqa: E402
    attach_calendar_metadata,
    check_safe_join_keys,
    is_lag_continuous,
    iso_week_bounds,
    monthly_bounds,
    pidsr_sun_sat_bounds,
    resolve_timezone,
    safe_period_join,
    upri_52block_bounds,
)


class TestCalendarAlignment(unittest.TestCase):
    def test_upri_52block_bounds_and_folded_53rd(self) -> None:
        b1 = upri_52block_bounds(2024, 1)
        self.assertEqual(b1.period_start, date(2024, 1, 1))
        self.assertEqual(b1.period_end, date(2024, 1, 7))
        self.assertFalse(b1.is_folded_53rd)

        b52 = upri_52block_bounds(2024, 52)
        self.assertEqual(b52.period_end, date(2024, 12, 31))
        self.assertTrue(b52.is_folded_53rd)
        self.assertEqual(b52.calendar_system, "upri_52block")

    def test_pidsr_sun_sat_and_iso_differ(self) -> None:
        p = pidsr_sun_sat_bounds(2023, 1)
        iso = iso_week_bounds(2023, 1)
        self.assertEqual(p.period_start.weekday(), 6)  # Sunday
        self.assertEqual(p.period_end.weekday(), 5)  # Saturday
        self.assertEqual(iso.period_start.weekday(), 0)  # Monday
        self.assertEqual(iso.period_end.weekday(), 6)  # Sunday
        self.assertNotEqual(p.period_start, iso.period_start)

    def test_monthly_bounds_and_leap_year(self) -> None:
        m = monthly_bounds(2024, 2)
        self.assertEqual(m.period_end, date(2024, 2, 29))
        self.assertEqual(m.calendar_system, "monthly")

    def test_timezones_per_country(self) -> None:
        self.assertEqual(resolve_timezone("PHL"), "Asia/Manila")
        self.assertEqual(resolve_timezone("Singapore"), "Asia/Singapore")
        self.assertEqual(resolve_timezone("BRAZIL"), "America/Sao_Paulo")
        with self.assertRaises(ValueError):
            resolve_timezone("UNKNOWN_PLACE")

    def test_lag_continuity_masks_gaps_and_folded_block(self) -> None:
        self.assertTrue(
            is_lag_continuous(date(2023, 1, 1), date(2023, 1, 7), date(2023, 1, 8))
        )
        # 2020-2021 structural gap
        self.assertFalse(
            is_lag_continuous(date(2019, 12, 24), date(2019, 12, 31), date(2022, 1, 1))
        )
        # Folded 53rd block masked when mask_folded_53rd=True
        self.assertFalse(
            is_lag_continuous(
                date(2023, 12, 24),
                date(2023, 12, 31),
                date(2024, 1, 1),
                prev_is_folded_53rd=True,
                mask_folded_53rd=True,
            )
        )

    def test_rejects_unsafe_year_week_join(self) -> None:
        with self.assertRaises(ValueError):
            check_safe_join_keys(("YR", "WN"))
        with self.assertRaises(ValueError):
            check_safe_join_keys(("entity_id", "year", "week"))
        check_safe_join_keys(("entity_id", "calendar_system", "period_start", "period_end"))

    def test_safe_period_join_matches_strictly(self) -> None:
        left = [attach_calendar_metadata({"entity_id": "PH_QC", "cases": 10}, "upri_52block", 2022, 1, "Asia/Manila")]
        right_match = [attach_calendar_metadata({"entity_id": "PH_QC", "rain": 5.2}, "upri_52block", 2022, 1, "Asia/Manila")]
        right_diff_cal = [attach_calendar_metadata({"entity_id": "PH_QC", "rain": 99.9}, "iso_mon_sun", 2022, 1, "Asia/Manila")]

        joined = safe_period_join(left, right_match)
        self.assertEqual(len(joined), 1)
        self.assertEqual(joined[0]["rain"], 5.2)

        joined_mismatch = safe_period_join(left, right_diff_cal)
        self.assertEqual(joined_mismatch, [])

    def test_split_manifest_includes_wn52_dec31(self) -> None:
        manifest = json.loads((ROOT / "data/manifests/split_manifest.json").read_text(encoding="utf-8"))
        for split_name, expected_year in (("train", 2020), ("dev", 2023), ("holdout", 2025)):
            split = manifest["splits"][split_name]
            wn52 = upri_52block_bounds(expected_year, 52)
            self.assertEqual(wn52.period_end, date(expected_year, 12, 31))
            split_end = date.fromisoformat(split["period_end"])
            self.assertLessEqual(wn52.period_end, split_end)

        # Year-end block-52 duration (8 or 9 days) stays lag-continuous by default into Jan 1
        b52_2023 = upri_52block_bounds(2023, 52)
        b01_2024 = upri_52block_bounds(2024, 1)
        self.assertEqual(b52_2023.period_duration_days, 8)
        self.assertEqual(upri_52block_bounds(2024, 52).period_duration_days, 9)
        self.assertTrue(
            is_lag_continuous(
                b52_2023.period_start,
                b52_2023.period_end,
                b01_2024.period_start,
                prev_is_folded_53rd=b52_2023.is_folded_53rd,
            )
        )
        row_b52 = attach_calendar_metadata({"entity_id": "PH_QC"}, "upri_52block", 2024, 52, "Asia/Manila")
        self.assertEqual(row_b52["period_duration_days"], 9)


if __name__ == "__main__":
    unittest.main()
