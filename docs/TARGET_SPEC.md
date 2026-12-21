# Target Specification (`TARGET_SPEC.md`)

Status: **Frozen Draft (Phase 0, 2026-12-21)** — exact split dates to be confirmed by commit hash after inspecting downloaded UPRI-NOAH week boundaries in Phase 1 step 1, *before* any model training.

## 1. Primary Forecasting Target

- **Entity:** Quezon City, Metro Manila, Philippines (`PSGC 1381300000`, citywide aggregate).
- **Variable:** `case_count` — weekly reported total dengue cases from UPRI-NOAH v1.1.0 QC sheet (`10.5281/zenodo.21978184`).
- **Date Basis:** `period_end` of each `upri_52block` within-year reporting block (`Asia/Manila`). Structural folded 53rd-week/block behavior is flagged explicitly and never silently interpolated.
- **Scale & Constraints:** Reported counts are non-negative integers/floats (`y >= 0`). Forecasts emit 5 non-negative, non-crossing quantiles: `q05 <= q10 <= q50 <= q90 <= q95`.
- **Missingness Rule:** `NaN != 0`. Weeks missing in raw surveillance are excluded from loss computation and masked in lag windows.

## 2. Forecast Horizons

| Group | Horizons (`h` blocks ahead) | Role | Meteorological Covariates Allowed |
|---|---|---|---|
| **Primary** | `h = 1, 2, 3, 4` weeks | Operational short-term early warning & H1/H2 hypothesis test | Observed lagged weather strictly `available_at <= forecast_origin` (with 1-week ERA5 lag sensitivity variant) |
| **Secondary (Drop-Off)** | `h = 5, 6, 7, 8` weeks | H3 biological-lag boundary evaluation | Same lagged observed weather only (no oracle future weather) |

## 3. Excluded Inputs (Causality Hygiene)

- **Primary feature set excludes all intervention/policy flags** (e.g., `outbreak_declared`, fogging campaigns, clean-up drives).
- Future QC, future NCR, and overlapping Philippine national series after `forecast_origin` are strictly embargoed from all pre-training folds.
- OpenDengue gap-filled monthly model estimates (`10.5281/zenodo.23973357`) are strictly excluded from targets and evaluation splits.

## 4. Descriptive Spatial Layer (Decoupled from Weekly Forecasting)

- Quezon City annual 142-barangay totals (`QC_YearlyData-Barangay(CSV).csv`) and District 1-6 aggregates are strictly **descriptive historical surveillance**.
- Every district/barangay display must show both **absolute counts** and **population-adjusted incidence per 100,000** using PSA 2024 POPCEN denominators (`3,084,270` citywide total).
- Never label annual barangay layers as weekly forecasts.

## 5. PIDSR Epidemic Thresholds (Origin-Specific, Causal)

At each `forecast_origin` year `Y`:
- Compute morbidity-block historical mean `mu(b)` and sample SD `sigma(b)` using **strictly prior years** `{Y-5, Y-4, Y-3, Y-2, Y-1}` (rolling 5-year causal window).
- **Alert threshold:** `mu(b) + 1 * sigma(b)`
- **Epidemic threshold:** `mu(b) + 2 * sigma(b)`
- **COVID-year sensitivity:** Report a parallel variant excluding 2020-2021 from the 5-year baseline window to quantify pandemic-skew sensitivity.
- Exceedance probability head predicts `P(y_{origin+h} >= epidemic_threshold_{origin, block})`.

## 6. Chronological Split Strategy (Target Window: 2010-2025)

Exact `forecast_origin` cutoff timestamps are verified and locked in `data/manifests/split_manifest.json` before modeling begins:

| Split | Target Years | Purpose | Access Rule |
|---|---|---|---|
| **Train** | 2010-2020 (QC) + strictly non-overlapping pre-`origin` PH/SEA folds | Model fitting, fold-only scaling/imputation | Rolling origin only |
| **Dev / Validation** | 2021-2023 (or 2022-2023 after inspecting COVID disruption) | Hyperparameter tuning, capacity ladder, ablation pruning, threshold calibration | Multiple iterations allowed |
| **Final Holdout** | 2024-2025 (includes Feb 15, 2025 outbreak episode as illustrative case study) | Pre-registered H1-H4 test & Empirical Winner Gate | **Single-shot only; touched once** |

## 7. Reporting-Delay & Weather Publication Lag Sensitivity

Every baseline and final candidate is evaluated under 4 availability regimes:
1. **Zero-delay retrospective (`d_surv = 0, d_era5 = 0`):** Upper-bound benchmark.
2. **1-week surveillance delay (`d_surv = 1, d_era5 = 1`):** Realistic minimum lag.
3. **2-week surveillance delay (`d_surv = 2, d_era5 = 1`):** Conservative LGU reporting lag.
4. **Pure persistence / weather-free (`no_weather`):** Isolates lagged meteorological lift for H3.

v1 is always labeled a **Retrospective Backtest with Reporting-Delay Sensitivity Analysis**, never "fully operational real-time validation."
