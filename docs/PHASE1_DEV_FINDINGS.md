# Phase 1 Dev Baseline Findings (`phase1_dev_01`)

Verified Colab L4 run from `notebooks/01_phase1_baselines_dev.ipynb` on Quezon City weekly dengue (`train 2010-2020 -> dev 2021-2023`, plus `2022-2023` post-COVID slice). The `2024-2025` holdout remained strictly untouched.

- **Run ID:** `phase1_dev_01`
- **Date (UTC):** `2026-12-21`
- **Protocol commit:** `0a62bad`
- **Hardware & telemetry:** `NVIDIA L4`, `wall_min=8.21`, `cu_used=1.82` (total billed including aborted run prior to `0a62bad` speedup), balance `336.08 -> 334.26 CU`, Phases 1-2 remaining `88.18 / 90.00 CU`
- **Machine-readable archives:** `artifacts/phase1_dev/phase1_colab_dev_summary.json` and `artifacts/phase1_dev/treeshap_h1_associative.json` (local stdlib artifacts remain in `artifacts/phase1_dev/scorecard.json` and `artifacts/phase1_dev/dev_run_manifest.json`)

## 1. Verified Scorecard (All 6 Models x 4 Regimes)

`dWIS` denotes paired circular block bootstrap mean difference (`L_boot=8, B=10,000`, origin-aggregated) vs `SeasonalNaive52` over `h=1..4` (negative favors model).

Across all 6 models and all 4 regimes, `epi_recall=null`, `epi_fa_per_yr=0.0`, and `epi_pr_auc=0.0`. Direct verification on UPRI-NOAH v1.1.0 confirms **0** weekly epidemic-threshold exceedances in Quezon City during `2021-2023` under both the standard 5-year rolling PIDSR window and the `{2020, 2021}`-excluded sensitivity; outbreak-recall separation therefore rests on the untouched `2024-2025` holdout.

### 1.1 `retrospective_zero (0, 0)`

| Model | Slice | WIS(1-4) | WIS(5-8) | Cov80 | Cov90 | MASE | dWIS vs Naive [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| `seasonal_naive` | `2021-2023` | 17.567 | 17.867 | 0.8846 | 0.9936 | 0.5297 | ref |
| `seasonal_naive` | `2022-2023` | 19.737 | 20.115 | 0.8365 | 0.9904 | 0.6175 | ref |
| `ridge` | `2021-2023` | 10.990 | 18.384 | 0.9263 | 0.9888 | 0.2982 | -6.730 [-11.862, -2.320] |
| `ridge` | `2022-2023` | 9.857 | 14.151 | 0.9615 | 0.9952 | 0.2435 | -9.740 [-16.236, -4.951] |
| `ets` | `2021-2023` | 17.379 | 21.199 | 0.8510 | 0.9792 | 0.5009 | -0.390 [-6.491, +6.354] |
| `ets` | `2022-2023` | 16.171 | 19.265 | 0.8990 | 0.9976 | 0.4401 | -3.533 [-9.697, +1.446] |
| `lightgbm` | `2021-2023` | 9.349 | 17.283 | 0.6106 | 0.7901 | 0.2779 | -8.403 [-12.486, -5.029] |
| `lightgbm` | `2022-2023` | 9.512 | 15.377 | 0.7067 | 0.8870 | 0.3155 | -10.009 [-15.051, -6.458] |
| `xgboost` | `2021-2023` | 10.223 | 19.926 | 0.5353 | 0.7276 | 0.2758 | -7.563 [-10.863, -4.895] |
| `xgboost` | `2022-2023` | 11.594 | 19.362 | 0.5553 | 0.7404 | 0.2990 | -8.003 [-12.184, -5.098] |
| `chronos2` | `2021-2023` | 6.450 | 9.527 | 0.7564 | 0.8798 | 0.1923 | -11.275 [-15.261, -8.070] |
| `chronos2` | `2022-2023` | 7.862 | 11.551 | 0.7668 | 0.8894 | 0.2373 | -11.700 [-16.899, -7.936] |

### 1.2 `min_realistic (1, 1)`

| Model | Slice | WIS(1-4) | WIS(5-8) | Cov80 | Cov90 | MASE | dWIS vs Naive [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| `seasonal_naive` | `2021-2023` | 17.653 | 17.924 | 0.8846 | 0.9936 | 0.5310 | ref |
| `seasonal_naive` | `2022-2023` | 19.848 | 20.181 | 0.8365 | 0.9904 | 0.6186 | ref |
| `ridge` | `2021-2023` | 12.894 | 19.864 | 0.9103 | 0.9920 | 0.3559 | -4.928 [-10.487, +0.171] |
| `ridge` | `2022-2023` | 11.142 | 14.746 | 0.9688 | 0.9976 | 0.2656 | -8.540 [-14.943, -3.867] |
| `ets` | `2021-2023` | 17.876 | 21.152 | 0.8862 | 0.9840 | 0.5428 | +0.053 [-5.552, +6.072] |
| `ets` | `2022-2023` | 17.430 | 20.060 | 0.9135 | 0.9928 | 0.5078 | -2.339 [-8.346, +2.412] |
| `lightgbm` | `2021-2023` | 11.234 | 18.602 | 0.5369 | 0.7933 | 0.3422 | -6.619 [-10.610, -3.204] |
| `lightgbm` | `2022-2023` | 11.193 | 15.506 | 0.6394 | 0.9062 | 0.3838 | -8.436 [-13.124, -5.067] |
| `xgboost` | `2021-2023` | 12.210 | 22.435 | 0.4888 | 0.6891 | 0.3234 | -5.679 [-8.901, -2.922] |
| `xgboost` | `2022-2023` | 13.758 | 20.916 | 0.5337 | 0.7284 | 0.3508 | -5.964 [-10.123, -2.648] |
| `chronos2` | `2021-2023` | 7.272 | 10.287 | 0.7468 | 0.8846 | 0.2172 | -10.542 [-14.437, -7.427] |
| `chronos2` | `2022-2023` | 8.898 | 12.435 | 0.7476 | 0.8918 | 0.2697 | -10.765 [-15.751, -7.237] |

### 1.3 `conservative_lgu (2, 1)`

| Model | Slice | WIS(1-4) | WIS(5-8) | Cov80 | Cov90 | MASE | dWIS vs Naive [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| `seasonal_naive` | `2021-2023` | 17.732 | 17.979 | 0.8846 | 0.9936 | 0.5321 | ref |
| `seasonal_naive` | `2022-2023` | 19.948 | 20.239 | 0.8365 | 0.9904 | 0.6196 | ref |
| `ridge` | `2021-2023` | 14.693 | 21.193 | 0.9038 | 0.9856 | 0.4150 | -3.216 [-9.237, +2.589] |
| `ridge` | `2022-2023` | 12.171 | 15.309 | 0.9712 | 0.9976 | 0.2917 | -7.641 [-14.146, -3.007] |
| `ets` | `2021-2023` | 19.530 | 22.673 | 0.8365 | 0.9840 | 0.6276 | +1.602 [-4.275, +7.768] |
| `ets` | `2022-2023` | 20.142 | 22.677 | 0.8389 | 0.9880 | 0.6273 | +0.186 [-6.539, +6.196] |
| `lightgbm` | `2021-2023` | 13.115 | 19.996 | 0.5016 | 0.7532 | 0.3996 | -4.756 [-8.786, -1.281] |
| `lightgbm` | `2022-2023` | 12.594 | 16.012 | 0.6418 | 0.9111 | 0.4344 | -7.150 [-11.822, -3.761] |
| `xgboost` | `2021-2023` | 14.376 | 23.567 | 0.4535 | 0.6362 | 0.3708 | -3.555 [-7.021, -0.348] |
| `xgboost` | `2022-2023` | 15.769 | 21.104 | 0.5144 | 0.6923 | 0.3930 | -4.042 [-8.926, +0.285] |
| `chronos2` | `2021-2023` | 8.053 | 11.076 | 0.7372 | 0.8734 | 0.2407 | -9.837 [-13.648, -6.821] |
| `chronos2` | `2022-2023` | 9.837 | 13.311 | 0.7308 | 0.8750 | 0.2986 | -9.919 [-14.624, -6.572] |

### 1.4 `no_weather (0, 0)`

| Model | Slice | WIS(1-4) | WIS(5-8) | Cov80 | Cov90 | MASE | dWIS vs Naive [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| `seasonal_naive` | `2021-2023` | 17.567 | 17.867 | 0.8846 | 0.9936 | 0.5297 | ref |
| `seasonal_naive` | `2022-2023` | 19.737 | 20.115 | 0.8365 | 0.9904 | 0.6175 | ref |
| `ridge` | `2021-2023` | 10.486 | 17.369 | 0.9551 | 0.9840 | 0.2743 | -7.239 [-12.260, -3.005] |
| `ridge` | `2022-2023` | 9.784 | 14.739 | 0.9688 | 0.9880 | 0.2401 | -9.817 [-16.194, -5.032] |
| `ets` | `2021-2023` | 17.379 | 21.199 | 0.8510 | 0.9792 | 0.5009 | -0.390 [-6.491, +6.354] |
| `ets` | `2022-2023` | 16.171 | 19.265 | 0.8990 | 0.9976 | 0.4401 | -3.533 [-9.697, +1.446] |
| `lightgbm` | `2021-2023` | 8.402 | 13.802 | 0.6474 | 0.8077 | 0.2584 | -9.356 [-13.121, -6.220] |
| `lightgbm` | `2022-2023` | 9.835 | 15.291 | 0.6731 | 0.8389 | 0.3103 | -9.714 [-14.431, -5.997] |
| `xgboost` | `2021-2023` | 8.822 | 15.258 | 0.6490 | 0.8157 | 0.2484 | -8.929 [-12.082, -6.287] |
| `xgboost` | `2022-2023` | 10.374 | 17.742 | 0.6707 | 0.8365 | 0.2858 | -9.231 [-13.383, -6.005] |
| `chronos2` | `2021-2023` | 6.450 | 9.527 | 0.7564 | 0.8798 | 0.1923 | -11.275 [-15.261, -8.070] |
| `chronos2` | `2022-2023` | 7.862 | 11.551 | 0.7668 | 0.8894 | 0.2373 | -11.700 [-16.899, -7.936] |

## 2. Associative TreeSHAP Top Features (`q50, h=1`)

> Disclaimer: Tree-model-specific associative TreeSHAP attribution on dev (`q50, h=1`); **NOT causal effects**.

| Rank | LightGBM Feature | Mean abs(SHAP) | XGBoost Feature | Mean abs(SHAP) |
|---:|---|---:|---|---:|
| 1 | `case_lag_1` | 47.5671 | `case_lag_1` | 35.8129 |
| 2 | `case_lag_2` | 4.3535 | `case_lag_2` | 2.5245 |
| 3 | `case_lag_3` | 4.1776 | `cos_wn` | 2.4629 |
| 4 | `cos_wn` | 3.2271 | `case_lag_3` | 1.7136 |
| 5 | `TempMax_ERA5-Land_lag_3` | 2.0667 | `SH_ERA5-Land_lag_6` | 1.5847 |
| 6 | `SH_ERA5-Land_lag_2` | 1.9222 | `SH_ERA5-Land_lag_4` | 1.1464 |
| 7 | `Temp_ERA5-Land_lag_8` | 1.5652 | `Temp_ERA5-Land_lag_8` | 1.1334 |
| 8 | `Pressure_ERA5-Land_lag_4` | 1.1491 | `Pressure_ERA5-Land_lag_2` | 0.9821 |
| 9 | `case_lag_4` | 1.0865 | `TempMax_ERA5-Land_lag_1` | 0.8858 |
| 10 | `SH_ERA5-Land_lag_1` | 0.9468 | `RH_ERA5-Land_lag_2` | 0.8778 |
| 11 | `Temp_ERA5-Land_lag_3` | 0.8666 | `case_lag_8` | 0.8524 |
| 12 | `SH_ERA5-Land_lag_8` | 0.8525 | `SH_ERA5-Land_lag_5` | 0.7339 |

## 3. Chronos-2 Pre-Training Contamination Audit Note

`amazon/chronos-2` is evaluated zero-shot with a regular 7-day grid (`pd.date_range('2010-01-01', periods=len(obs_rows), freq='7D')`). Because Chronos-2 is a pre-trained foundation model, its pre-training corpus cutoff relative to Quezon City surveillance and OpenDengue `2021-2023` series must be audited and disclosed before interpreting zero-shot comparisons as strictly out-of-sample against local expanding-window baselines.

## 4. Four Scientific Insights Motivating Phase 2 (`Kulambo-TL`)

1. **Calibration gap between residual-based and tree quantile heads:** Local residual baselines (`seasonal_naive`, `ridge`, `ets`) systematically over-cover (`Cov90` 0.979 to 0.998), missing sharpness, while independent quantile trees (`lightgbm`, `xgboost`) under-cover on `2021-2023` (`Cov80` 0.454 to 0.649, `Cov90` 0.636 to 0.816). Training a single joint head directly with differentiable Bracher WIS / 5-quantile pinball loss and structurally non-crossing `Softplus` offsets directly targets joint calibration and sharpness.
2. **Scale-shift sensitivity favors causal RevIN + `log1p`:** TreeSHAP is dominated by `case_lag_1` (47.57 LightGBM, 35.81 XGBoost), followed by short lags and `cos_wn`. Meanwhile, Chronos-2 (patch-normalized foundation model) achieved `WIS(1-4)=6.450` vs `9.349` (LightGBM) and held `Cov80=0.756` / `Cov90=0.880` across COVID-era lows and 2022-2023 rebounds. Adding causal per-window instance normalization (RevIN) on `log1p(case_count)` stabilizes variance and adapts amplitude shifts automatically without leaking future levels.
3. **High-dimensional weather overfits single-city small samples:** Removing lagged weather improved every local multivariate baseline on `2021-2023` (`lightgbm`: `9.349 -> 8.402`, `xgboost`: `10.223 -> 8.822`, `ridge`: `10.990 -> 10.486`). Rather than feeding 56 collinear weather lags into ~570 QC rows, Phase 2 uses a compact harmonized 4-channel weather set (`rain`, `temp`, `sh`, `rh` plus explicit missingness masks) and keeps explicit with-weather vs no-weather factorial ablations.
4. **Cross-scale representation transfer and reporting-delay resilience:** Under realistic surveillance lags `(0,0) -> (2,1)`, local models degrade sharply (`lightgbm`: `9.349 -> 13.115`, `ridge`: `10.990 -> 14.693`), whereas Chronos-2 degrades more gently (`6.450 -> 8.053`). Pre-training `Kulambo-TL` on non-NCR Philippine regions (`PH17`) and non-PHL multi-setting countries (`BRA, COL, LKA, MEX, PER, SGP, TWN`) before QC fine-tuning tests whether diverse epidemiological dynamics transfer better resilience to reporting delays and sparse local history.
