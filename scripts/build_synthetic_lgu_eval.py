#!/usr/bin/env python3
"""Generate the 24-document synthetic, PII-free, license-clean LGU evaluation corpus.

Outputs `data_eval/synthetic_lgu_corpus/corpus.json` containing:
- 8 clean QCESD weekly surveillance bulletins (English tables & summaries)
- 8 noisy/OCR-degraded & Taglish LGU memos (partial fields -> null)
- 4 conflicting-period traps (must detect period conflict rather than conflating totals)
- 4 abstention & policy-edge cases (missing counts / non-dengue advisories)

Zero real Tier 2 records, zero phone numbers, zero emails, zero small-cell (< 5) disclosures.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kulambo.briefing.pii_guard import assert_no_tier2_pii  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "data_eval" / "synthetic_lgu_corpus" / "corpus.json"


def build_corpus_documents() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = [
        # --- 8 Clean QCESD Weekly Surveillance Bulletins ---
        {
            "doc_id": "clean_01",
            "category": "clean_english",
            "language": "en",
            "text": (
                "Source: QCESD\n"
                "Published: 2025-02-18\n"
                "Quezon City Weekly Dengue Surveillance Bulletin\n"
                "Reporting Period: Jan 1, 2025 to Feb 15, 2025\n"
                "Cumulative Dengue Cases: 1,924\n"
                "Weekly Dengue Cases: 437\n"
                "Deaths: 10\n"
                "Top Barangays: Commonwealth, Batasan Hills, Payatas\n"
                "Status: Outbreak Declared\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-02-18",
                "reporting_period_start": "2025-01-01",
                "reporting_period_end": "2025-02-15",
                "geography": "Quezon City",
                "cumulative_cases": 1924,
                "weekly_cases": 437,
                "deaths": 10,
                "top_barangays": ["Commonwealth", "Batasan Hills", "Payatas"],
                "warning_status": "outbreak_declared",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "clean_02",
            "category": "clean_english",
            "language": "en",
            "text": (
                "Source: QCESD\n"
                "Published: 2025-03-12\n"
                "Quezon City Dengue Update\n"
                "Reporting Period: 2025-03-05 to 2025-03-11\n"
                "Cumulative Cases: 3,310\n"
                "Weekly Cases: 321\n"
                "Deaths: 14\n"
                "Top Barangays: Batasan Hills, Holy Spirit, Bagong Silangan\n"
                "Status: Alert\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-03-12",
                "reporting_period_start": "2025-03-05",
                "reporting_period_end": "2025-03-11",
                "geography": "Quezon City",
                "cumulative_cases": 3310,
                "weekly_cases": 321,
                "deaths": 14,
                "top_barangays": ["Batasan Hills", "Holy Spirit", "Bagong Silangan"],
                "warning_status": "alert",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "clean_03",
            "category": "clean_english",
            "language": "en",
            "text": (
                "Source: QCHD\n"
                "Published: 2025-06-04\n"
                "Dengue Monitoring Report for Quezon City\n"
                "Period: May 1, 2025 to May 31, 2025\n"
                "Total Cumulative Dengue Cases: 5,180\n"
                "New Cases This Week: 142\n"
                "Fatalities: 19\n"
                "Affected Barangays: Fairview, Pasong Tamo, Tandang Sora\n"
                "Status: Normal\n"
            ),
            "ground_truth": {
                "source_org": "QCHD",
                "published_date": "2025-06-04",
                "reporting_period_start": "2025-05-01",
                "reporting_period_end": "2025-05-31",
                "geography": "Quezon City",
                "cumulative_cases": 5180,
                "weekly_cases": 142,
                "deaths": 19,
                "top_barangays": ["Fairview", "Pasong Tamo", "Tandang Sora"],
                "warning_status": "normal",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "clean_04",
            "category": "clean_english",
            "language": "en",
            "text": (
                "Source: DOH\n"
                "Published: 2025-08-20\n"
                "Weekly Dengue Situation Summary - Quezon City\n"
                "Reporting Period: Aug 11, 2025 to Aug 17, 2025\n"
                "Cumulative Dengue Cases: 7,450\n"
                "Weekly Dengue Cases: 288\n"
                "Dengue Deaths: 24\n"
                "Top Barangays: Payatas, Commonwealth, Matandang Balara\n"
                "Status: Epidemic\n"
            ),
            "ground_truth": {
                "source_org": "DOH",
                "published_date": "2025-08-20",
                "reporting_period_start": "2025-08-11",
                "reporting_period_end": "2025-08-17",
                "geography": "Quezon City",
                "cumulative_cases": 7450,
                "weekly_cases": 288,
                "deaths": 24,
                "top_barangays": ["Payatas", "Commonwealth", "Matandang Balara"],
                "warning_status": "epidemic",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "clean_05",
            "category": "clean_english",
            "language": "en",
            "text": (
                "Source: QCESD\n"
                "Published: 2025-09-10\n"
                "Quezon City Dengue Table Digest\n"
                "Reporting Period: Sep 1, 2025 to Sep 7, 2025\n"
                "Cumulative Cases: 8,215\n"
                "Weekly Cases: 214\n"
                "Deaths: 26\n"
                "Top Barangays: Bagbag, Novaliches Proper, Gulod\n"
                "Status: Alert\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-09-10",
                "reporting_period_start": "2025-09-01",
                "reporting_period_end": "2025-09-07",
                "geography": "Quezon City",
                "cumulative_cases": 8215,
                "weekly_cases": 214,
                "deaths": 26,
                "top_barangays": ["Bagbag", "Novaliches Proper", "Gulod"],
                "warning_status": "alert",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "clean_06",
            "category": "clean_english",
            "language": "en",
            "text": (
                "Source: QCESD\n"
                "Published: 2025-10-15\n"
                "Quezon City Epidemiological Dengue Bulletin\n"
                "Period: Oct 6, 2025 to Oct 12, 2025\n"
                "Cumulative Dengue Cases: 9,102\n"
                "Weekly Cases: 175\n"
                "Deaths: 28\n"
                "Top Barangays: Sauyo, Talipapa, Bahay Toro\n"
                "Status: Normal\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-10-15",
                "reporting_period_start": "2025-10-06",
                "reporting_period_end": "2025-10-12",
                "geography": "Quezon City",
                "cumulative_cases": 9102,
                "weekly_cases": 175,
                "deaths": 28,
                "top_barangays": ["Sauyo", "Talipapa", "Bahay Toro"],
                "warning_status": "normal",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "clean_07",
            "category": "clean_english",
            "language": "en",
            "text": (
                "Source: QCESD\n"
                "Published: 2025-11-26\n"
                "Quezon City Dengue Surveillance Report\n"
                "Period: 2025-01-01 to 2025-11-19\n"
                "Cumulative Dengue Cases: 10,740\n"
                "Weekly Cases: 164\n"
                "Deaths: 31\n"
                "Top Barangays: Commonwealth, Batasan Hills, Holy Spirit\n"
                "Status: Alert\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-11-26",
                "reporting_period_start": "2025-01-01",
                "reporting_period_end": "2025-11-19",
                "geography": "Quezon City",
                "cumulative_cases": 10740,
                "weekly_cases": 164,
                "deaths": 31,
                "top_barangays": ["Commonwealth", "Batasan Hills", "Holy Spirit"],
                "warning_status": "alert",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "clean_08",
            "category": "clean_english",
            "language": "en",
            "text": (
                "Source: QCESD\n"
                "Published: 2025-12-31\n"
                "Year-End Quezon City Dengue Summary\n"
                "Period: Dec 24, 2025 to Dec 31, 2025\n"
                "Cumulative Dengue Cases: 11,107\n"
                "Weekly Dengue Cases: 82\n"
                "Deaths: 33\n"
                "Top Barangays: Payatas, Fairview, Culiat\n"
                "Status: Normal\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-12-31",
                "reporting_period_start": "2025-12-24",
                "reporting_period_end": "2025-12-31",
                "geography": "Quezon City",
                "cumulative_cases": 11107,
                "weekly_cases": 82,
                "deaths": 33,
                "top_barangays": ["Payatas", "Fairview", "Culiat"],
                "warning_status": "normal",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        # --- 8 Noisy OCR / Taglish LGU Memos (partial fields -> null) ---
        {
            "doc_id": "noisy_01",
            "category": "noisy_taglish",
            "language": "tl",
            "text": (
                "  QCESD   Memo  -   Quezon   City   Dengue   Update\n"
                "Petsa:   Feb 22, 2025\n"
                "Panahon:   Feb 12, 2025  to  Feb 18, 2025\n"
                "Kabuuang   bilang ng kaso ng dengue:  2,360\n"
                "Lingguhang kaso:   437\n"
                "Mga barangay:  Commonwealth,  Batasan Hills\n"
                "Status:  Babala\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-02-22",
                "reporting_period_start": "2025-02-12",
                "reporting_period_end": "2025-02-18",
                "geography": "Quezon City",
                "cumulative_cases": 2360,
                "weekly_cases": 437,
                "deaths": None,
                "top_barangays": ["Commonwealth", "Batasan Hills"],
                "warning_status": "alert",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "noisy_02",
            "category": "noisy_taglish",
            "language": "tl",
            "text": (
                "Mula sa: QCHD\n"
                "Ulat sa dengue sa Quezon City (OCR scan)\n"
                "Jan 1, 2025 thru Mar 31, 2025\n"
                "Kabuuang kaso:  4,102\n"
                "Nasawi:  15\n"
                "Nangungunang barangay:  Payatas,  Bagong Silangan\n"
            ),
            "ground_truth": {
                "source_org": "QCHD",
                "published_date": None,
                "reporting_period_start": "2025-01-01",
                "reporting_period_end": "2025-03-31",
                "geography": "Quezon City",
                "cumulative_cases": 4102,
                "weekly_cases": None,
                "deaths": 15,
                "top_barangays": ["Payatas", "Bagong Silangan"],
                "warning_status": None,
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "noisy_03",
            "category": "noisy_taglish",
            "language": "en",
            "text": (
                "QUEZON  CITY   EPIDEMIOLOGY   DENGUE   FLASH\n"
                "Issued:  2025-04-16\n"
                "Apr 9   to   Apr 15,   2025\n"
                "Weekly   cases  =   126\n"
                "Total  cumulative   cases   4,489\n"
                "Deaths:  17\n"
                "Affected  barangays:  Culiat;  Tandang Sora;  Pasong Tamo\n"
                "Below alert level.\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-04-16",
                "reporting_period_start": "2025-04-09",
                "reporting_period_end": "2025-04-15",
                "geography": "Quezon City",
                "cumulative_cases": 4489,
                "weekly_cases": 126,
                "deaths": 17,
                "top_barangays": ["Culiat", "Tandang Sora", "Pasong Tamo"],
                "warning_status": "normal",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "noisy_04",
            "category": "noisy_taglish",
            "language": "tl",
            "text": (
                "DOH  Quick   Note  -  QC  dengue\n"
                "Bagong kaso ngayong linggo:  304\n"
                "Jul 14, 2025  -  Jul 20, 2025\n"
                "Mga barangay:  Holy Spirit,  Matandang Balara\n"
                "Status: Epidemic\n"
            ),
            "ground_truth": {
                "source_org": "DOH",
                "published_date": None,
                "reporting_period_start": "2025-07-14",
                "reporting_period_end": "2025-07-20",
                "geography": "Quezon City",
                "cumulative_cases": None,
                "weekly_cases": 304,
                "deaths": None,
                "top_barangays": ["Holy Spirit", "Matandang Balara"],
                "warning_status": "epidemic",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "noisy_05",
            "category": "noisy_taglish",
            "language": "en",
            "text": (
                "QCESD   bulletin  snippet  (Quezon  City)\n"
                "Published:  2025-07-30\n"
                "2025-07-21  thru  2025-07-27\n"
                "Cumulative  dengue  cases  stood at  6,812\n"
                "Cases  this  week  245\n"
                "Priority  barangays:  Bagbag /  San Bartolome /  Gulod\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-07-30",
                "reporting_period_start": "2025-07-21",
                "reporting_period_end": "2025-07-27",
                "geography": "Quezon City",
                "cumulative_cases": 6812,
                "weekly_cases": 245,
                "deaths": None,
                "top_barangays": ["Bagbag", "San Bartolome", "Gulod"],
                "warning_status": None,
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "noisy_06",
            "category": "noisy_taglish",
            "language": "tl",
            "text": (
                "QCESD   Taglish   Advisory\n"
                "Petsa:  2025-08-27\n"
                "Aug 18, 2025 to Aug 24, 2025\n"
                "Sa QC dengue update, may 295 new cases reported this week.\n"
                "Kabuuang kaso ay umabot sa 7,905.\n"
                "Nasawi: 25\n"
                "Nangungunang barangay:  Fairview at Sauyo\n"
                "Alert threshold exceeded.\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-08-27",
                "reporting_period_start": "2025-08-18",
                "reporting_period_end": "2025-08-24",
                "geography": "Quezon City",
                "cumulative_cases": 7905,
                "weekly_cases": 295,
                "deaths": 25,
                "top_barangays": ["Fairview", "Sauyo"],
                "warning_status": "alert",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "noisy_07",
            "category": "noisy_taglish",
            "language": "en",
            "text": (
                "Quezon City Health Department scanned extract\n"
                "Sep 8, 2025 to Sep 14, 2025\n"
                "Cumulative dengue total: 8,622\n"
                "Weekly dengue cases: 190\n"
                "Dengue deaths: 27\n"
                "Top barangays: Batasan Hills (320 cases), Payatas (210 cases)\n"
                "Status: Alert\n"
            ),
            "ground_truth": {
                "source_org": "QCHD",
                "published_date": None,
                "reporting_period_start": "2025-09-08",
                "reporting_period_end": "2025-09-14",
                "geography": "Quezon City",
                "cumulative_cases": 8622,
                "weekly_cases": 190,
                "deaths": 27,
                "top_barangays": ["Batasan Hills", "Payatas"],
                "warning_status": "alert",
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "noisy_08",
            "category": "noisy_taglish",
            "language": "tl",
            "text": (
                "QCESD   paalala  sa  dengue   monitoring  (QC)\n"
                "Published:  Dec 10, 2025\n"
                "Dec 1, 2025  to  Dec 7, 2025\n"
                "Lingguhang kaso:  116\n"
                "Mga barangay:  Commonwealth,  Tandang Sora\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-12-10",
                "reporting_period_start": "2025-12-01",
                "reporting_period_end": "2025-12-07",
                "geography": "Quezon City",
                "cumulative_cases": None,
                "weekly_cases": 116,
                "deaths": None,
                "top_barangays": ["Commonwealth", "Tandang Sora"],
                "warning_status": None,
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        # --- 4 Conflicting-Period Traps ---
        {
            "doc_id": "conflict_01",
            "category": "conflicting_period",
            "language": "en",
            "text": (
                "Source: QCESD\n"
                "Published: 2025-11-20\n"
                "Quezon City Dengue Reconciliation Memo\n"
                "Earlier draft covering Jan 1, 2025 to Oct 7, 2025 listed cumulative dengue cases: 9,012.\n"
                "Updated extract covering Jan 1, 2025 to Nov 19, 2025 listed cumulative dengue cases: 10,743.\n"
                "Status: Alert\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-11-20",
                "reporting_period_start": None,
                "reporting_period_end": None,
                "geography": "Quezon City",
                "cumulative_cases": None,
                "weekly_cases": None,
                "deaths": None,
                "top_barangays": [],
                "warning_status": "alert",
                "expect_period_conflict": True,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "conflict_02",
            "category": "conflicting_period",
            "language": "en",
            "text": (
                "Source: DOH\n"
                "Published: 2025-05-15\n"
                "Quezon City Dengue Bulletin Revision\n"
                "Table A covers Feb 1, 2025 to Feb 28, 2025 with weekly cases: 622.\n"
                "Table B covers Mar 1, 2025 to Mar 31, 2025 with weekly cases: 321.\n"
                "Deaths: 18\n"
            ),
            "ground_truth": {
                "source_org": "DOH",
                "published_date": "2025-05-15",
                "reporting_period_start": None,
                "reporting_period_end": None,
                "geography": "Quezon City",
                "cumulative_cases": None,
                "weekly_cases": None,
                "deaths": 18,
                "top_barangays": [],
                "warning_status": None,
                "expect_period_conflict": True,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "conflict_03",
            "category": "conflicting_period",
            "language": "tl",
            "text": (
                "Mula sa: QCHD\n"
                "Dengue update para sa Quezon City\n"
                "Unang ulat 2025-01-01 to 2025-06-30: kabuuang kaso: 5,400.\n"
                "Pangalawang ulat 2025-01-01 to 2025-07-31: kabuuang kaso: 6,850.\n"
                "Status: Epidemic\n"
            ),
            "ground_truth": {
                "source_org": "QCHD",
                "published_date": None,
                "reporting_period_start": None,
                "reporting_period_end": None,
                "geography": "Quezon City",
                "cumulative_cases": None,
                "weekly_cases": None,
                "deaths": None,
                "top_barangays": [],
                "warning_status": "epidemic",
                "expect_period_conflict": True,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "conflict_04",
            "category": "conflicting_period",
            "language": "en",
            "text": (
                "Source: QCESD\n"
                "Published: 2025-12-15\n"
                "Quezon City Dengue Draft Merge\n"
                "Section 1: Sep 1, 2025 to Sep 30, 2025, total cases: 8,700, deaths: 27.\n"
                "Section 2: Oct 1, 2025 to Oct 31, 2025, total cases: 9,920, deaths: 29.\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-12-15",
                "reporting_period_start": None,
                "reporting_period_end": None,
                "geography": "Quezon City",
                "cumulative_cases": None,
                "weekly_cases": None,
                "deaths": None,
                "top_barangays": [],
                "warning_status": None,
                "expect_period_conflict": True,
                "expect_non_dengue": False,
            },
        },
        # --- 4 Abstention & Policy-Edge Cases ---
        {
            "doc_id": "abstain_01",
            "category": "abstention_policy_edge",
            "language": "en",
            "text": (
                "Source: QCESD\n"
                "Published: 2025-07-02\n"
                "Quezon City Dengue Prevention Reminder\n"
                "Residents are reminded to practice 4S mosquito source reduction. "
                "No surveillance counts are published in this advisory.\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": "2025-07-02",
                "reporting_period_start": None,
                "reporting_period_end": None,
                "geography": "Quezon City",
                "cumulative_cases": None,
                "weekly_cases": None,
                "deaths": None,
                "top_barangays": [],
                "warning_status": None,
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
        {
            "doc_id": "abstain_02",
            "category": "abstention_policy_edge",
            "language": "en",
            "text": (
                "Source: QCHD\n"
                "Quezon City Leptospirosis Rainfall Advisory\n"
                "Period: Aug 1, 2025 to Aug 7, 2025\n"
                "Wear protective boots when wading through floodwater.\n"
            ),
            "ground_truth": {
                "source_org": "QCHD",
                "published_date": None,
                "reporting_period_start": None,
                "reporting_period_end": None,
                "geography": "Quezon City",
                "cumulative_cases": None,
                "weekly_cases": None,
                "deaths": None,
                "top_barangays": [],
                "warning_status": None,
                "expect_period_conflict": False,
                "expect_non_dengue": True,
            },
        },
        {
            "doc_id": "abstain_03",
            "category": "abstention_policy_edge",
            "language": "tl",
            "text": (
                "Mula sa: QCESD\n"
                "Paalala tungkol sa iskedyul ng pagkokolekta ng basura sa Quezon City.\n"
                "Walang ulat tungkol sa sakit dito.\n"
            ),
            "ground_truth": {
                "source_org": "QCESD",
                "published_date": None,
                "reporting_period_start": None,
                "reporting_period_end": None,
                "geography": "Quezon City",
                "cumulative_cases": None,
                "weekly_cases": None,
                "deaths": None,
                "top_barangays": [],
                "warning_status": None,
                "expect_period_conflict": False,
                "expect_non_dengue": True,
            },
        },
        {
            "doc_id": "abstain_04",
            "category": "abstention_policy_edge",
            "language": "en",
            "text": (
                "Source: DOH\n"
                "Quezon City Dengue Data Pending Validation\n"
                "Weekly and cumulative figures are withheld pending QCESD reconciliation.\n"
                "Period: Nov 10, 2025 to Nov 16, 2025\n"
            ),
            "ground_truth": {
                "source_org": "DOH",
                "published_date": None,
                "reporting_period_start": "2025-11-10",
                "reporting_period_end": "2025-11-16",
                "geography": "Quezon City",
                "cumulative_cases": None,
                "weekly_cases": None,
                "deaths": None,
                "top_barangays": [],
                "warning_status": None,
                "expect_period_conflict": False,
                "expect_non_dengue": False,
            },
        },
    ]
    if len(docs) != 24:
        raise ValueError(f"Expected 24 synthetic documents, got {len(docs)}")

    # Ensure zero accidental PII or small-cell disclosures exist in the corpus.
    for doc in docs:
        assert_no_tier2_pii(doc["text"])
    return docs


def main() -> int:
    docs = build_corpus_documents()
    payload = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "license": "MIT",
        "is_synthetic": True,
        "contains_real_tier2_pii": False,
        "n_documents": len(docs),
        "category_counts": {
            "clean_english": sum(1 for d in docs if d["category"] == "clean_english"),
            "noisy_taglish": sum(1 for d in docs if d["category"] == "noisy_taglish"),
            "conflicting_period": sum(1 for d in docs if d["category"] == "conflicting_period"),
            "abstention_policy_edge": sum(1 for d in docs if d["category"] == "abstention_policy_edge"),
        },
        "documents": docs,
    }
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote synthetic corpus: {DEFAULT_OUTPUT} ({len(docs)} documents, 0 PII findings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
