# Data Reconciliation Report (`docs/DATA_RECONCILIATION.md`)

Generated from direct local inspection of `dengue-environmental-dataset-main.zip` (`10.5281/zenodo.21978184`, v1.1.0, `37,293,635` bytes, MD5 `1400691b6d9e7f9116a5619b26c96d50`, SHA-256 `f9f6f85e2d035f3dd0c3c1fb56ea41fb46f6ce7fe2f1ebb20808d6692a39a412`) and `PSGC-2Q-2026-Publication-Datafile.csv` on **2026-12-21**.

> **Policy:** Both weekly QC series (`QC Data`) and annual 142-barangay totals (`QC_YearlyData-Barangay(CSV).csv`) are preserved **verbatim**. Neither series is rescaled or altered to force reconciliation.

## 1. Workbook & Archive Schema Summary

| Component | Source File / Sheet | Rows | Columns | Years / Span | Calendar / Notes |
|---|---|---:|---:|---|---|
| City-level QC | `QC Data` | 832 | 24 | 2010-2025 (16 yrs x 52 blocks) | `DC_QC` has 0 missing values; `WN` 1..52 every year |
| Regional PH (17 regions) | `Regional Data` | 7,072 | 9 | 2016-2025 excl. 2020-2021 (8 yrs x 52 x 17) | `DC_DOH` has 0 missing values; `FLAG_DEKADAL_APPROX=1` on all rows |
| Multi-Setting (8 settings) | `Multi-Setting Data` | 3,216 | 15 | 2016-2025 (setting-specific) | `DC_OPENDENGUE` has 0 missing values; max `WN=52` across all settings |
| Annual QC Barangays | `QC_YearlyData-Barangay(CSV).csv` | 142 | 19 | `DC_2010`..`DC_2025` + `DC_Mean` | Keyed by `ADM4_PCODE` (`PH1307404xxx`) & `Barangay` |
| Spatial Shapefiles | `DC_Regional-Brgy.7z.001/.002` | — | — | — | Inherits ODC-ODbL v1.0; not committed |
| PSA Denominators | `PSGC-2Q-2026-Publication-Datafile.csv` | 142 Bgy + 1 City | 11 | 2024 POPCEN | QC PSGC `1381300000`; sum of 142 barangays = **`3,084,270`** (exact match; 0 zero-pop rows) |

### Column Inventories
- **`QC Data` (24):** `YR`, `WN`, `DC_QC`, `RF_NASA`, `RF_PAGASA`, `Temp_ERA5-Land`, `TempMax_ERA5-Land`, `TempMin_ERA5-Land`, `RH_ERA5-Land`, `RHMax_ERA5-Land`, `RHMin_ERA5-Land`, `Pressure_ERA5-Land`, `VaporPressureSat_ERA5-Land`, `VaporPressureAct_ERA5-Land`, `SH_ERA5-Land`, `Temp_PAGASA`, `RH_PAGASA`, `VaporPressureSat_PAGASA`, `VaporPressureAct_PAGASA`, `SH_PAGASA`, `FLAG_COVID`, `FLAG_SINGLE_CELL_RF`, `FLAG_PLAUSIBILITY`, `FLAG_PRESSURE_SH_GAP`.
- **`Regional Data` (9):** `REGION`, `YR`, `WN`, `DC_DOH`, `RF_HDX`, `Temp_ERA5-Land`, `SH_ERA5-Land`, `FLAG_DEKADAL_APPROX`, `FLAG_PLAUSIBILITY`.
- **`Multi-Setting Data` (15):** `SETTING`, `YR`, `WN`, `DC_OPENDENGUE`, `RF_NASA`, `RF_ERA5-Land`, `Temp_ERA5-Land`, `SH_ERA5-Land`, `Temp_MERRA2`, `TempMax_MERRA2`, `TempMin_MERRA2`, `SH_MERRA2`, `FLAG_SINGLE_CELL_RF`, `FLAG_TERMINAL_GAP`, `FLAG_MERRA2_SH_LOW_COVERAGE`.

## 2. Calendar & Missingness Findings

- **Calendar wording discrepancy (documented by UPRI-NOAH README line 113):** The `Dataset Summary` describes continuous 7-day blocks with rare 53rd blocks folded into block 52, while the `Data Dictionary` calls `WN` an ISO epidemiological week. `Kulambo` tags every UPRI-NOAH row as `calendar_system="upri_52block"` (never joining blindly on `(year, week)` with ISO or PIDSR Sun-Sat series) and flags block 52 boundaries when masking lags across folded 53rd weeks.
- **QC missingness:**
  - `DC_QC`: **0 / 832** missing.
  - `Pressure_ERA5-Land` & `SH_ERA5-Land`: **13 / 832** missing (all in **2025 blocks 40-52**, flagged by `FLAG_PRESSURE_SH_GAP=1`).
  - `RF_PAGASA`: **572 / 832** missing (only 260 rows populated).
  - `Temp_PAGASA`, `RH_PAGASA`, `VaporPressureSat_PAGASA`, `VaporPressureAct_PAGASA`, `SH_PAGASA`: **480 / 832** missing (352 rows populated).
  - `FLAG_COVID`: 104 rows (2020-2021). `FLAG_SINGLE_CELL_RF`: 832 rows (single centroid IMERG cell). `FLAG_PLAUSIBILITY`: 0 rows.
- **Regional structural gap:** 2020-2021 are **completely absent** (no rows) for all 17 regions, including `NCR`. Lag builders must mask across the 2019->2022 gap.
- **Multi-Setting structural gaps:**
  - `BRAZIL`, `MEXICO`, `PERU`: missing year `2020`.
  - `COLOMBIA`: missing years `2019, 2020`.
  - `PHILIPPINES`: missing year `2021`; partial years `2022` (50 blocks), `2023` (47 blocks).
  - `SRI LANKA`: partial year `2023` (51 blocks).
  - `SINGAPORE` (2016-2025, 520 rows) and `TAIWAN` (2016-2024, 468 rows): complete 52-block coverage.

## 3. Exact Annual Reconciliation: QC Weekly Sum vs. 142-Barangay Sum

| Year | QC Weekly Sum (`DC_QC`) | 142-Brgy Annual Sum | Brgy Non-Null / Miss | Delta (`Weekly - Brgy`) | Rel. Delta (%) |
|---:|---:|---:|---:|---:|---:|
| 2010 | 3,667 | 5,343 | 139 / 3 | -1,676 | -31.37% |
| 2011 | 5,538 | 8,421 | 140 / 2 | -2,883 | -34.24% |
| 2012 | 7,081 | 9,214 | 139 / 3 | -2,133 | -23.15% |
| 2013 | 5,521 | 6,358 | 141 / 1 | -837 | -13.16% |
| 2014 | 2,641 | 2,569 | 130 / 12 | +72 | +2.80% |
| 2015 | 6,598 | 7,034 | 140 / 2 | -436 | -6.20% |
| 2016 | 4,459 | 4,997 | 140 / 2 | -538 | -10.77% |
| 2017 | 7,527 | 8,779 | 142 / 0 | -1,252 | -14.26% |
| 2018 | 8,158 | 9,027 | 141 / 1 | -869 | -9.63% |
| 2019 | 10,168 | 11,406 | 142 / 0 | -1,238 | -10.85% |
| 2020 | 1,538 | 1,748 | 137 / 5 | -210 | -12.01% |
| 2021 | 1,275 | 1,622 | 136 / 6 | -347 | -21.39% |
| 2022 | 3,832 | 4,723 | 141 / 1 | -891 | -18.87% |
| 2023 | 4,009 | 4,715 | 141 / 1 | -706 | -14.97% |
| **2024** | **8,576** | **9,437** | **142 / 0** | **-861** | **-9.12%** |
| **2025** | **11,107** | **11,548** | **142 / 0** | **-441** | **-3.82%** |

### Observed Causes & Hypotheses for Non-Zero Deltas
1. **Reporting/extraction vintages and deduplication differences:** In 15 of 16 years (including **2017, 2019, 2024, and 2025** where all 142 barangays are non-null), the weekly `DC_QC` sum is lower than the annual barangay sum. Consistent causes include late-reported or retroactively reclassified cases captured in annual barangay rollups but absent from weekly snapshot extracts, plus probable-vs-confirmed filtering differences across QCESD/PIDSR exports (*inferred from discrepancy pattern; upstream raw linelist unavailable*).
2. **Missing barangay cells in 2014:** The only year with `weekly > brgy` (`+72`, `+2.80%`) is 2014, which has **12 blank barangay cells** in `QC_YearlyData-Barangay(CSV).csv`—the highest missingness of any year.
3. **2025 comparison with media/QCESD matched-window reporting:** The verified 2025 UPRI-NOAH weekly sum is `11,107` and annual barangay sum is `11,548` (full year 2025). Published city counts cover shorter windows, so they are not compared directly with these totals.
4. **Modeling safeguard:** Weekly forecasting uses `DC_QC` exclusively; annual 142-barangay totals are strictly decoupled for descriptive historical mapping with PSA 2024 POPCEN per-100k incidence.

## 4. PSA 2024 Population Denominator Verification

- Quezon City city row (`1381300000`, correspondence code `137404000`): **`3,084,270`**.
- Sum across all **142** barangay rows (`1381300xxx`, 0 zero-pop rows): **`3,084,270`** (exact match).
- Population range: **Bayanihan** (`777`) to **Commonwealth** (`215,035`).
- Note on code join: UPRI-NOAH uses old 9-digit-style `ADM4_PCODE` (`PH1307404xxx`); PSA PSGC 2Q 2026 uses 10-digit `1381300xxx` (with city correspondence code `137404000`). Joining must normalize barangay names and verify all 142 matches with zero orphans (implemented in `src/kulambo/data/qc_surveillance.py`).
