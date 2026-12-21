"""Shared constants, schemas, and governance parameters for Kulambo."""

from __future__ import annotations

from pathlib import Path

# Repository paths
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
UPRI_NOAH_ZIP = DATA_RAW_DIR / "dengue-environmental-dataset-main.zip"
UPRI_NOAH_EXTRACTED_DIR = DATA_RAW_DIR / "upri_noah" / "dengue-environmental-dataset-main"
UPRI_NOAH_XLSX = UPRI_NOAH_EXTRACTED_DIR / "Dengue_Environmental Vars_Dataset.xlsx"
UPRI_NOAH_BRGY_CSV = UPRI_NOAH_EXTRACTED_DIR / "QC_YearlyData-Barangay(CSV).csv"
PSA_PSGC_CSV = DATA_RAW_DIR / "psa" / "PSGC-2Q-2026-Publication-Datafile.csv"

MANIFESTS_DIR = REPO_ROOT / "data" / "manifests"
SOURCES_LOCK_PATH = MANIFESTS_DIR / "sources.lock.json"
SPLIT_MANIFEST_PATH = MANIFESTS_DIR / "split_manifest.json"

# Pinned source digests (verified 2026-12-21)
UPRI_NOAH_DOI = "10.5281/zenodo.21978184"
UPRI_NOAH_SIZE_BYTES = 37_293_635
UPRI_NOAH_MD5 = "1400691b6d9e7f9116a5619b26c96d50"
UPRI_NOAH_SHA256 = "f9f6f85e2d035f3dd0c3c1fb56ea41fb46f6ce7fe2f1ebb20808d6692a39a412"
UPRI_NOAH_LICENSE = "ODC-ODbL-1.0"

OPENDENGUE_RAW_DOI = "10.6084/m9.figshare.24259573"
EXCLUDED_GAPFILLED_DOIS = frozenset({
    "10.5281/zenodo.23973357",
    "10.1038/s41586-026-11419-1",
})

# Verified Quezon City geographic & demographic constants (PSA 2024 POPCEN / PSGC 2Q 2026)
QC_PSGC_CITY_CODE = "1381300000"
QC_CORRESPONDENCE_CODE = "137404000"
QC_POPULATION_2024 = 3_084_270
QC_BARANGAY_COUNT = 142
QC_CENTROID_LAT = 14.676
QC_CENTROID_LON = 121.0437
QC_TIMEZONE = "Asia/Manila"

# RunManifest v1.0.0 & forecasting protocol constants
RUN_MANIFEST_SCHEMA_VERSION = "1.0.0"
QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.50, 0.90, 0.95)
HORIZONS_PRIMARY: tuple[int, ...] = (1, 2, 3, 4)
HORIZONS_SECONDARY: tuple[int, ...] = (5, 6, 7, 8)
BLOCK_BOOTSTRAP_LENGTH = 8
BLOCK_BOOTSTRAP_RESAMPLES = 10_000
PIDSR_COOLDOWN_WEEKS = 4
MIN_USEFUL_LEAD_WEEKS = 2

# Pre-registered Empirical Winner Gate thresholds (docs/EVALUATION_PROTOCOL.md)
WINNER_MIN_WIS_REDUCTION_PCT = 5.0
WINNER_MAX_COVERAGE_ERR_PP = 6.0

# Exact UPRI-NOAH v1.1.0 column inventories (verified 2026-12-21)
UPRI_QC_COLUMNS: tuple[str, ...] = (
    "YR", "WN", "DC_QC", "RF_NASA", "RF_PAGASA",
    "Temp_ERA5-Land", "TempMax_ERA5-Land", "TempMin_ERA5-Land",
    "RH_ERA5-Land", "RHMax_ERA5-Land", "RHMin_ERA5-Land",
    "Pressure_ERA5-Land", "VaporPressureSat_ERA5-Land",
    "VaporPressureAct_ERA5-Land", "SH_ERA5-Land",
    "Temp_PAGASA", "RH_PAGASA", "VaporPressureSat_PAGASA",
    "VaporPressureAct_PAGASA", "SH_PAGASA",
    "FLAG_COVID", "FLAG_SINGLE_CELL_RF", "FLAG_PLAUSIBILITY", "FLAG_PRESSURE_SH_GAP",
)

UPRI_REGIONAL_COLUMNS: tuple[str, ...] = (
    "REGION", "YR", "WN", "DC_DOH", "RF_HDX",
    "Temp_ERA5-Land", "SH_ERA5-Land", "FLAG_DEKADAL_APPROX", "FLAG_PLAUSIBILITY",
)

UPRI_MULTI_SETTING_COLUMNS: tuple[str, ...] = (
    "SETTING", "YR", "WN", "DC_OPENDENGUE", "RF_NASA", "RF_ERA5-Land",
    "Temp_ERA5-Land", "SH_ERA5-Land", "Temp_MERRA2", "TempMax_MERRA2",
    "TempMin_MERRA2", "SH_MERRA2", "FLAG_SINGLE_CELL_RF",
    "FLAG_TERMINAL_GAP", "FLAG_MERRA2_SH_LOW_COVERAGE",
)

# Primary weather covariates in QC Data (excluding sparse PAGASA series by default)
QC_PRIMARY_WEATHER_COLUMNS: tuple[str, ...] = (
    "RF_NASA",
    "Temp_ERA5-Land",
    "TempMax_ERA5-Land",
    "TempMin_ERA5-Land",
    "RH_ERA5-Land",
    "Pressure_ERA5-Land",
    "SH_ERA5-Land",
)

# Required provenance fields for harmonized forecasting rows
REQUIRED_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "observation_date",
    "period_end",
    "published_at",
    "available_at",
    "revision_id",
    "forecast_origin",
)

# Forbidden intervention/policy terms for primary non-causal forecaster
FORBIDDEN_INTERVENTION_SUBSTRINGS: tuple[str, ...] = (
    "outbreak_declared",
    "intervention",
    "fogging",
    "misting",
    "larvicid",
    "cleanup",
    "clean_up",
    "lockdown",
    "declaration",
    "policy_flag",
    "campaign",
    "emergency_declared",
)

# Target reporting-delay regimes (docs/TARGET_SPEC.md)
REPORTING_DELAY_REGIMES: dict[str, dict[str, int | bool]] = {
    "retrospective_zero": {"surveillance_delay_weeks": 0, "era5_delay_weeks": 0, "disable_weather": False},
    "min_realistic": {"surveillance_delay_weeks": 1, "era5_delay_weeks": 1, "disable_weather": False},
    "conservative_lgu": {"surveillance_delay_weeks": 2, "era5_delay_weeks": 1, "disable_weather": False},
    "no_weather": {"surveillance_delay_weeks": 0, "era5_delay_weeks": 0, "disable_weather": True},
}
