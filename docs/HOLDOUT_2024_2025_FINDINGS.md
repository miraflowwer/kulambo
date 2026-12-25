# Single-Shot 2024-2025 Holdout Findings (`holdout_2024_2025_m3`)

Verified single-shot evaluation of `src/kulambo/experiments/run_single_shot_holdout.py` on the frozen Quezon City `2024-2025` holdout (`pre_holdout_end = 2023-12-31`, `holdout_start = 2024-01-01`, `holdout_end = 2025-12-31`, zero hyperparameter tuning). All metrics in this document are read verbatim from the frozen artifacts archived at commit `3bad6bb` in `artifacts/holdout_2024_2025/`.

- **Run ID:** `holdout_2024_2025_20261221T212739Z` (Compute Ledger entry `holdout_2024_2025_m3`)
- **Date (UTC):** `2026-12-21T21:27:39Z`
- **Commits:** protocol `5c2822b`, holdout code `377055b`, results `3bad6bb`
- **Split manifest SHA-256:** `86135417a8742023e9a39ce52ce64ae531e7a384af53fb4430b46906ea2dc48d`
- **Hardware & telemetry:** `Apple M3 16 GB CPU` (`device = "cpu"`), `wall_minutes = 30.243` (`30.24 min`), `0.00 Colab CU`, balance unchanged `334.26 CU`, Phases 1-2 remaining `88.18 / 90.00 CU`
- **Pre-holdout naive MAE scale (`<= 2023-12-31`):** `59.535503`
- **Locked config:** `tier = small`, `context_length = 26`, `transfer_mode = ph17_ms_to_qc`, `neural_disable_weather = true` (`4` channels), `seeds = [42, 101, 202, 303, 404]`, `refit_every = 13`, `ets_refit_every = 13`, `ridge_alpha = 10.0`, `ridge_embargo = h - 1`, `tree_refit_every = 13`, `tree_n_jobs = 1`, `bootstrap_block_length = 8`, `pidsr_cooldown_weeks = 4`, `min_useful_lead_weeks = 2`
- **Binding deployment winner:** **`lightgbm@retrospective_zero`** (`selected_by_protocol = "empirical_local_baseline_selected_after_gate_fail"`)
- **Snapshot metadata:** `qc_dengue_snapshot_2025w52`, `data_cutoff = 2025-12-31`, `valid_until = 2026-02-25`, `is_retrospective_backtest = true`
- **Machine-readable archives:** `artifacts/holdout_2024_2025/holdout_scorecard.json`, `artifacts/holdout_2024_2025/holdout_run_manifest.json`, `artifacts/holdout_2024_2025/feb2025_replay_trace.json`, `artifacts/holdout_2024_2025/holdout_snapshot_2025w52.json`, and `artifacts/holdout_2024_2025/kulambo_tl_holdout_attr_h1.json`

## 1. Primary `d = 0` Holdout Leaderboard (All 8 Models)

The three tabular baselines (`lightgbm`, `ridge`, `xgboost`) are reported under both `retrospective_zero` (7 QC weather covariates + case lags) and `no_weather` (case lags only), giving 11 `model@regime` rows across the 8 evaluated models (`n = 416` target pairs for `h = 1..4` and `n = 416` for `h = 5..8`).

| Rank | Entry (`model@regime`) | Browser Deployable? | WIS(1-4) | WIS(5-8) | Cov80(1-4) | Cov90(1-4) | MASE(1-4) | WAPE(1-4) | Epi Recall (Std) | Epi FA/yr (Std) | Epi PR-AUC (Std) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `chronos2@holdout_delay_0`* | No (server-side) | 23.81 | 37.41 | 79.8% | 88.5% | 0.769 | 24.2% | 1.000 | 0.750 | 0.917 |
| **2** | **`lightgbm@retrospective_zero`** | **Yes (winner)** | **27.08** | **45.35** | **75.5%** | **85.3%** | **0.767** | **24.1%** | **0.750** | **0.625** | **0.920** |
| 3 | `ridge@retrospective_zero` | Yes | 27.20 | 41.94 | 67.5% | 83.2% | 0.751 | 23.6% | 0.625 | 0.500 | 0.919 |
| 4 | `lightgbm@no_weather` | Yes | 28.08 | 47.32 | 68.8% | 80.3% | 0.771 | 24.2% | 0.625 | 0.625 | 0.897 |
| 5 | `ridge@no_weather` | Yes | 28.79 | 43.68 | 66.8% | 80.0% | 0.807 | 25.4% | 1.000 | 0.500 | 0.913 |
| 6 | `xgboost@no_weather` | Yes | 31.93 | 52.42 | 61.5% | 73.1% | 0.835 | 26.3% | 0.750 | 0.500 | 0.859 |
| 7 | `xgboost@retrospective_zero` | Yes | 32.39 | 50.20 | 54.1% | 68.5% | 0.829 | 26.1% | 0.875 | 1.000 | 0.877 |
| 8 | `kulambo_tl@holdout_delay_0` | Yes | 33.29 | 57.92 | 66.8% | 82.2% | 1.017 | 32.0% | 1.000 | 1.000 | 0.869 |
| 9 | `bilstm@holdout_delay_0` | No | 35.80 | 59.87 | 60.6% | 76.9% | 1.075 | 33.8% | 1.000 | 1.000 | 0.871 |
| 10 | `ets@holdout_delay_0` | Yes | 38.16 | 48.82 | 74.0% | 80.0% | 1.070 | 33.7% | 1.000 | 1.000 | 0.853 |
| 11 | `seasonal_naive@holdout_delay_0` | Yes | 63.72 | 65.03 | 57.7% | 68.8% | 1.769 | 55.6% | 0.500 | 0.000 | 0.659 |

*\*Chronos-2 contamination audit disclosure:* `amazon/chronos-2` (~120M params, `arXiv:2510.15821`, Apache-2.0) is a server-side foundation model evaluated zero-shot on a regular sequential 7D timestamp grid matching the `upri_52block` order. Its pre-training corpus cutoff relative to `2024-2025` Quezon City / OpenDengue surveillance series cannot be verified as strictly zero-exposure and must be disclosed alongside every holdout comparison; its weight footprint also excludes it from browser-only WASM/WebGPU deployment.

### 1.1 Binding Empirical Winner Gate Outcome

Against the best browser-deployable local baseline (`lightgbm@retrospective_zero`, `WIS(1-4) = 27.082`, `Cov80 = 75.48%`, `Cov90 = 85.34%`, `Epi FA/yr = 0.625`), `kulambo_tl@holdout_delay_0` failed all 5 pre-registered Empirical Winner Gate criteria:

1. `wis_reduction_pct = -22.91% < 5.0%` (exact `-22.9109%`; `-39.8274%` vs `chronos2@holdout_delay_0`).
2. `95%_bootstrap_ci_includes_zero_or_positive` (`dWIS = +6.06 [-2.17, +16.12]`).
3. `cov80 = 66.8%_outside_74_86pct`.
4. `cov90 = 82.2%_outside_84_96pct`.
5. `epi_fa_yr = 1.000_gt_0.625`.

Per the pre-registered protocol, **`lightgbm@retrospective_zero`** is locked as the binding browser-deployable deployment winner.

### 1.2 Per-Horizon Breakdown (`h = 1..8`, `d = 0`)

| Horizon | `chronos2` WIS / MAE / C80 / C90 | `lightgbm@retrospective_zero` WIS / MAE / C80 / C90 | `kulambo_tl` WIS / MAE / C80 / C90 |
|---:|---|---|---|
| `h = 1` | 16.91 / 31.52 / 80.8% / 88.5% | 19.30 / 32.49 / 80.8% / 90.4% | 21.38 / 40.20 / 74.0% / 86.5% |
| `h = 2` | 21.66 / 42.46 / 79.8% / 88.5% | 25.39 / 41.10 / 75.0% / 86.5% | 29.82 / 54.30 / 66.3% / 83.7% |
| `h = 3` | 26.84 / 51.79 / 78.8% / 88.5% | 29.30 / 48.86 / 76.9% / 83.7% | 37.87 / 67.88 / 65.4% / 79.8% |
| `h = 4` | 29.82 / 57.27 / 79.8% / 88.5% | 34.34 / 60.32 / 69.2% / 80.8% | 44.09 / 79.69 / 61.5% / 78.8% |
| `h = 5` | 33.01 / 62.47 / 76.9% / 86.5% | 38.53 / 66.00 / 64.4% / 83.7% | 50.25 / 87.43 / 60.6% / 78.8% |
| `h = 6` | 36.55 / 66.95 / 77.9% / 88.5% | 43.85 / 70.66 / 61.5% / 76.0% | 55.50 / 93.99 / 67.3% / 80.8% |
| `h = 7` | 38.84 / 69.66 / 78.8% / 85.6% | 47.25 / 72.36 / 66.3% / 76.0% | 59.71 / 100.02 / 62.5% / 80.8% |
| `h = 8` | 41.23 / 72.43 / 73.1% / 85.6% | 51.77 / 78.61 / 59.6% / 73.1% | 66.23 / 106.79 / 61.5% / 77.9% |

## 2. Paired Circular Block-Bootstrap & HLN Modified DM vs `Kulambo-TL`

All comparisons pair `kulambo_tl@holdout_delay_0` against each comparator over `h = 1..4` (`n_matched_origins = 107`, `n_matched_pairs = 416`, circular block length `L_boot = 8`, `B = 10,000` resamples, origin-MSE Harvey-Leybourne-Newbold Modified DM test). Sign convention: `dWIS = WIS(kulambo_tl) - WIS(comparator)`, so negative favors `kulambo_tl` and positive favors the comparator.

| Comparator | `dWIS` Mean [95% CI] | CI Excludes 0? | DM Stat | HLN Stat | Approx. p-value | Direction |
|---|---|---|---:|---:|---:|---|
| `seasonal_naive@holdout_delay_0` | **-30.81 [-54.24, -9.38]** | **Yes** | -2.309 | -2.233 | 0.0255 | Favors `Kulambo-TL` |
| `ets@holdout_delay_0` | -4.73 [-19.11, +9.53] | No | -0.400 | -0.387 | 0.6990 | Indeterminate |
| `bilstm@holdout_delay_0` | **-2.58 [-5.51, -0.09]** | **Yes** | -1.401 | -1.355 | 0.1753 | Favors `Kulambo-TL` (WIS CI) |
| `xgboost@retrospective_zero` | +0.77 [-9.30, +11.16] | No | +1.273 | +1.231 | 0.2183 | Indeterminate |
| `xgboost@no_weather` | +1.49 [-9.43, +13.10] | No | +1.208 | +1.168 | 0.2426 | Indeterminate |
| `ridge@no_weather` | +4.40 [-3.07, +12.50] | No | +1.598 | +1.546 | 0.1222 | Indeterminate |
| `lightgbm@no_weather` | +5.23 [-3.48, +16.47] | No | +1.577 | +1.526 | 0.1271 | Indeterminate |
| `ridge@retrospective_zero` | +5.86 [-0.49, +13.30] | No | +2.041 | +1.974 | 0.0483 | Favors `Ridge` (HLN MSE) |
| `lightgbm@retrospective_zero` | +6.06 [-2.17, +16.12] | No | +1.584 | +1.532 | 0.1255 | Gate winner (`LightGBM`) |
| `chronos2@holdout_delay_0`* | **+9.28 [+1.80, +18.89]** | **Yes** | +1.640 | +1.587 | 0.1126 | Favors `Chronos-2`* |

*\*Requires contamination audit disclosure above.*

Key statistical takeaway: `Kulambo-TL` reliably beats `SeasonalNaive52` (`-30.81 [-54.24, -9.38]`, HLN `p = 0.0255`) and its architecture-matched `BiLSTM` baseline (`-2.58 [-5.51, -0.09]`) on WIS, confirming positive architectural value over the recurrent neural baseline. However, it trails `LightGBM@retrospective_zero` (`+6.06 [-2.17, +16.12]`), `Ridge@retrospective_zero` (`+5.86 [-0.49, +13.30]`, HLN `p = 0.0483`), and server-side `Chronos-2` (`+9.28 [+1.80, +18.89]`).

## 3. Why Dev Flipped on Holdout: `feb2025_replay_trace.json` & Weather Utility Recovery

On `2021-2023` dev (`docs/PHASE1_DEV_FINDINGS.md`, `docs/PHASE2_DEV_FINDINGS.md`), `kulambo_tl_ph17_ms_to_qc_no_weather` ranked ahead of `LightGBM` (`WIS = 7.025` vs `LightGBM no_weather = 8.402` and `LightGBM retrospective_zero = 9.349`), and `2021-2023` had zero weekly epidemic-threshold exceedances. Two distinct mechanisms drove the `2024-2025` holdout reversal:

### 3.1 Post-Peak Log-RevIN Multiplicative Overshoot After `2025 W08`

`artifacts/holdout_2024_2025/feb2025_replay_trace.json` traces 29 weeks (`2024 WN 44` through `2025 WN 20`, `uses_policy_or_event_features = false`; reference event date `2025-02-15` is display-only context). Note that inside the replay JSON, `lightgbm` is logged under `no_weather`, while `kulambo_tl`, `chronos2`, and `seasonal_naive` are logged under `holdout_delay_0`.

| Target Week | Period (`upri_52block`) | Actual `DC_QC` | `Kulambo-TL` `h=1` | `Kulambo-TL` `h=2` | `Kulambo-TL` `h=3` | `Kulambo-TL` `h=4` | `LightGBM` `h=1` | `LightGBM` `h=2` | `Chronos-2` `h=1` | `Chronos-2` `h=2` | `SeasonalNaive52` `h=1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2025 W06` | `2025-02-05..2025-02-11` | 291 | 311.07 | 264.30 | 265.55 | 267.81 | 268.97 | 264.73 | 274.70 | 235.77 | 91.00 |
| `2025 W07` | `2025-02-12..2025-02-18` | 437 | 273.19 | 301.01 | 259.51 | 271.28 | 277.59 | 241.60 | 251.78 | 252.93 | 87.00 |
| **`2025 W08`** | `2025-02-19..2025-02-25` | **622** | 398.95 | 259.74 | 295.88 | 263.21 | 410.90 | 265.66 | 332.84 | 236.40 | 78.00 |
| `2025 W09` | `2025-02-26..2025-03-04` | 427 | **597.20** | 397.11 | 251.62 | 304.50 | 419.17 | 346.13 | 461.78 | 304.05 | 80.00 |
| **`2025 W10`** | `2025-03-05..2025-03-11` | **321** | 461.73 | **616.25** | 397.26 | 251.76 | 426.13 | **348.41** | 371.55 | 407.17 | 74.00 |
| `2025 W11` | `2025-03-12..2025-03-18` | 271 | 381.83 | 458.08 | **636.43** | 417.06 | 286.35 | 350.99 | 279.57 | 340.68 | 70.00 |
| `2025 W12` | `2025-03-19..2025-03-25` | 246 | 318.25 | 379.86 | 473.65 | **682.40** | 242.18 | 248.91 | 239.76 | 253.15 | 66.00 |
| `2025 W13` | `2025-03-26..2025-04-01` | 158 | 259.60 | 307.85 | 378.78 | 491.93 | 219.29 | 230.87 | 212.03 | 219.97 | 48.00 |

Following the `2025 W08` spike of **`622` cases**, the diagonal of origins conditioned on `W08` shows `Kulambo-TL` propagating log-RevIN multiplicative overshoot across all four horizons: `W09 h=1` predicted `597.20` (actual `427`), **`W10 h=2 q50 = 616.25`** (actual **`321`**, vs `LightGBM = 348.41`), `W11 h=3 = 636.43` (actual `271`), and `W12 h=4 = 682.40` (actual `246`). Because `expm1(mu + sigma * z_hat)` scales predicted residual offsets multiplicatively on the original count scale when a single spike widens the 26-week log-RevIN window, `Kulambo-TL` suffered severe post-peak overshoot and inflated upper-horizon intervals (`h=4` mean `width90 = 233.55` vs `LightGBM = 182.48`). By contrast, bounded leaf values in `LightGBM` capped post-peak extrapolation cleanly.

### 3.2 Recovery of Local QC ERA5 Weather Utility Outside 2021 COVID

During `2021-2023` dev (dominated by the 2021 COVID mobility suppression regime), adding local QC weather hurt `LightGBM` (`8.402` `no_weather` -> `9.349` `retrospective_zero`). On the `2024-2025` outbreak holdout outside the COVID regime, local QC ERA5 + IMERG covariates improved both leading tabular models:

- `LightGBM`: `no_weather` `28.08 -> 27.08` `retrospective_zero` (`-1.00` WIS(1-4), `WIS(5-8) 47.32 -> 45.35`, `Cov80 68.8% -> 75.5%`, `Cov90 80.3% -> 85.3%`, `Epi PR-AUC 0.897 -> 0.920`).
- `Ridge`: `no_weather` `28.79 -> 27.20` `retrospective_zero` (`-1.59` WIS(1-4), `WIS(5-8) 43.68 -> 41.94`, `Cov90 80.0% -> 83.2%`).
- `XGBoost`: mixed (`WIS(1-4) 31.93 -> 32.39`, while `WIS(5-8)` improved `52.42 -> 50.20`).

The pre-registered neural configuration kept `disable_weather = true` to avoid the negative cross-region meteorological transfer observed in Phase 2 Stage 2, which meant `Kulambo-TL` could not exploit local QC ERA5 signals during the 2024-2025 holdout.

## 4. Reporting-Delay Sensitivity (`d = 0, 1, 2`)

Tabular weather-enabled rows correspond to `retrospective_zero` (`d=0, era5=0`), `min_realistic` (`d=1, era5=1`), and `conservative_lgu` (`d=2, era5=1`). Neural, foundation, and univariate models ran weather-free across `holdout_delay_0`, `holdout_delay_1`, and `holdout_delay_2`.

| Model | `d = 0` WIS(1-4) / WIS(5-8) / C80 / C90 | `d = 1` WIS(1-4) / WIS(5-8) / C80 / C90 | `d = 2` WIS(1-4) / WIS(5-8) / C80 / C90 | Lag Cost (`d=2 - d=0`, WIS(1-4)) |
|---|---|---|---|---:|
| `chronos2`* | 23.81 / 37.41 / 79.8% / 88.5% | 27.83 / 40.15 / 78.8% / 88.0% | 31.55 / 42.43 / 78.4% / 88.0% | +7.74 |
| `lightgbm` (weather) | **27.08** / 45.35 / 75.5% / 85.3% | 32.72 / 48.79 / 70.4% / 82.7% | 37.90 / 51.17 / 68.5% / 81.0% | **+10.82** |
| `ridge` (weather) | 27.20 / 41.94 / 67.5% / 83.2% | **31.70** / 44.44 / 65.1% / 82.0% | **35.86** / 46.23 / 66.6% / 80.8% | +8.66 |
| `xgboost` (weather) | 32.39 / 50.20 / 54.1% / 68.5% | 39.09 / 52.45 / 51.4% / 64.7% | 44.57 / 53.67 / 48.3% / 64.4% | +12.18 |
| `kulambo_tl` | 33.29 / 57.92 / 66.8% / 82.2% | 39.60 / 58.20 / 64.4% / 78.8% | 47.48 / 62.91 / 59.4% / 76.9% | +14.19 |
| `bilstm` | 35.80 / 59.87 / 60.6% / 76.9% | 43.69 / 63.55 / 56.0% / 72.6% | 49.53 / 66.20 / 56.5% / 73.6% | +13.73 |
| `ets` | 38.16 / 48.82 / 74.0% / 80.0% | 39.77 / 50.48 / 74.3% / 81.7% | 48.31 / 56.62 / 63.0% / 77.4% | +10.15 |
| `seasonal_naive` | 63.72 / 65.03 / 57.7% / 68.8% | 64.08 / 65.28 / 57.7% / 68.5% | 64.43 / 65.49 / 57.5% / 68.3% | +0.71 |

*\*Requires contamination audit disclosure.*

Two operational findings stand out:
1. **Model crossover under realistic lag:** While `LightGBM@retrospective_zero` wins at `d = 0` (`27.08` vs `27.20`), `Ridge` beats `LightGBM` under both 1-week (`31.70` vs `32.72`) and 2-week (`35.86` vs `37.90`) surveillance lag, and also yields lower `WIS(5-8)` at every delay (`41.94 / 44.44 / 46.23` vs `45.35 / 48.79 / 51.17`).
2. **Value of faster surveillance reporting:** Reducing LGU reporting lag from `2` weeks to `0` weeks saves `10.82` WIS for `LightGBM` (`37.90 -> 27.08`), `8.66` WIS for `Ridge`, and `14.19` WIS for `Kulambo-TL`. For municipal decision-making, accelerating data availability outweighs marginal model-family swaps.

## 5. Causal PIDSR Outbreak Early-Warning Metrics (`h = 1..4` Mean, `d = 0`)

Evaluated causally with `pidsr_cooldown_weeks = 4` and `min_useful_lead_weeks = 2`, aligned on `target_period_end`.

### 5.1 Epidemic Threshold (`mean + 2 * SD`)

| Entry (`model@regime`) | Std 5-yr Recall | Std Lead>=2w | Std FA/yr | Std PR-AUC | Std Med Lead (w) | `{2020,2021}`-Excl Recall | Excl Lead>=2w | Excl FA/yr | Excl PR-AUC | Excl Med Lead (w) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chronos2@holdout_delay_0`* | 1.000 | 0.500 | 0.750 | 0.917 | 2.00 | 1.000 | 0.000 | 0.500 | 0.911 | -1.50 |
| **`lightgbm@retrospective_zero`** | **0.750** | **0.250** | **0.625** | **0.920** | **0.62** | **1.000** | **0.000** | **0.500** | **0.896** | **-2.00** |
| `ridge@retrospective_zero` | 0.625 | 0.000 | 0.500 | 0.919 | -0.12 | 1.000 | 0.000 | 0.500 | 0.915 | -1.00 |
| `lightgbm@no_weather` | 0.625 | 0.125 | 0.625 | 0.897 | 0.00 | 1.000 | 0.000 | 0.500 | 0.890 | -2.50 |
| `ridge@no_weather` | 1.000 | 0.500 | 0.500 | 0.913 | 1.62 | 1.000 | 0.000 | 0.500 | 0.904 | -1.00 |
| `xgboost@no_weather` | 0.750 | 0.250 | 0.500 | 0.859 | 1.50 | 1.000 | 0.000 | 0.500 | 0.840 | -2.75 |
| `xgboost@retrospective_zero` | 0.875 | 0.375 | 1.000 | 0.877 | 2.75 | 1.000 | 0.000 | 0.500 | 0.844 | -2.00 |
| `kulambo_tl@holdout_delay_0` | 1.000 | 0.500 | 1.000 | 0.869 | 3.62 | 1.000 | 0.000 | 0.625 | 0.889 | -2.75 |
| `bilstm@holdout_delay_0` | 1.000 | 0.500 | 1.000 | 0.871 | 3.50 | 1.000 | 0.000 | 0.625 | 0.857 | -3.00 |
| `ets@holdout_delay_0` | 1.000 | 0.500 | 1.000 | 0.853 | 0.50 | 1.000 | 0.000 | 0.500 | 0.753 | -3.00 |
| `seasonal_naive@holdout_delay_0` | 0.500 | 0.000 | 0.000 | 0.659 | -18.50 | 0.000 | 0.000 | 0.000 | 0.321 | null |

### 5.2 Alert Threshold (`mean + 1 * SD`)

| Entry (`model@regime`) | Std 5-yr Recall | Std Lead>=2w | Std FA/yr | Std PR-AUC | Std Med Lead (w) | `{2020,2021}`-Excl Recall | Excl Lead>=2w | Excl FA/yr | Excl PR-AUC | Excl Med Lead (w) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chronos2@holdout_delay_0`* | 1.000 | 0.375 | 1.000 | 0.976 | 1.75 | 0.875 | 0.125 | 0.250 | 0.965 | 0.50 |
| **`lightgbm@retrospective_zero`** | **1.000** | **0.375** | **1.000** | **0.974** | **1.25** | **0.750** | **0.000** | **0.500** | **0.941** | **0.12** |
| `ridge@retrospective_zero` | 1.000 | 0.125 | 0.875 | 0.974 | 0.50 | 0.875 | 0.250 | 0.375 | 0.957 | 1.00 |
| `lightgbm@no_weather` | 1.000 | 0.500 | 1.000 | 0.966 | 1.62 | 0.875 | 0.000 | 0.500 | 0.921 | 0.00 |
| `ridge@no_weather` | 1.000 | 0.375 | 1.000 | 0.958 | 1.25 | 0.875 | 0.250 | 0.125 | 0.949 | 1.00 |
| `xgboost@no_weather` | 1.000 | 0.500 | 0.875 | 0.967 | 1.00 | 0.750 | 0.000 | 0.125 | 0.918 | -0.75 |
| `xgboost@retrospective_zero` | 1.000 | 0.250 | 0.875 | 0.979 | 0.62 | 0.875 | 0.250 | 0.625 | 0.932 | 0.38 |
| `kulambo_tl@holdout_delay_0` | 1.000 | 0.375 | 1.000 | 0.966 | 1.00 | 1.000 | 0.375 | 0.500 | 0.923 | 3.50 |
| `bilstm@holdout_delay_0` | 1.000 | 0.500 | 1.000 | 0.959 | 1.62 | 1.000 | 0.375 | 0.750 | 0.919 | 3.50 |
| `ets@holdout_delay_0` | 1.000 | 0.500 | 0.500 | 0.920 | -1.62 | 0.500 | 0.000 | 1.000 | 0.829 | -4.00 |
| `seasonal_naive@holdout_delay_0` | 1.000 | 0.125 | 1.000 | 0.588 | -8.50 | 0.500 | 0.125 | 0.500 | 0.411 | 0.50 |

Note on small episode count: in the 2-year holdout window, standard 5-year epidemic thresholds contain only 2 true episodes per horizon (1 when `{2020, 2021}` are excluded), so recall metrics shift in large discrete steps (0.50 or 1.00) and PR-AUC offers the smoother ranking comparison. Under `{2020, 2021}`-excluded epidemic thresholds, no model achieved `>= 2` week lead time (`useful_lead_recall_ge_min = 0.000`), reflecting the abrupt onset of the `2025 W07-W08` surge.

## 6. ONNX Opset-17 Export Telemetry (`Kulambo-TL`, 5/5 Seeds)

All 5 holdout `Kulambo-TL` seeds passed ONNX opset-17 export parity (`atol = 1e-4`; binaries remain gitignored in `artifacts/holdout_2024_2025/`). Benchmark: 50 single-origin runs on Apple M3 CPU (`CPUExecutionProvider`).

| Seed | Filename | Size (bytes) | Size (MB) | `max_abs_diff` | Parity OK? | Median CPU Latency (ms) | Mean CPU Latency (ms) |
|---:|---|---:|---:|---:|---|---:|---:|
| 42 | `kulambo_tl_holdout_seed42.onnx` | 749,204 | 0.7145 | `9.2e-05` | `true` | 0.1435 | 0.1437 |
| 101 | `kulambo_tl_holdout_seed101.onnx` | 749,204 | 0.7145 | `9.2e-05` | `true` | 0.1557 | 0.1569 |
| 202 | `kulambo_tl_holdout_seed202.onnx` | 749,204 | 0.7145 | `7.6e-05` | `true` | 0.1485 | 0.1626 |
| 303 | `kulambo_tl_holdout_seed303.onnx` | 749,204 | 0.7145 | `9.2e-05` | `true` | 0.1670 | 0.1824 |
| 404 | `kulambo_tl_holdout_seed404.onnx` | 749,204 | 0.7145 | `9.2e-05` | `true` | 0.1442 | 0.1449 |

Summary: `5/5` seeds valid, `0.7145 MB` each, `0.14-0.17 ms` median CPU latency (`0.1435-0.1670 ms`), `max_abs_diff <= 9.2e-5`.

## 7. Associative Neural Attribution (`Input x Gradient`, `q50, h = 1`)

> Disclaimer: Neural Input x Gradient associative attribution (`q50`); **NOT causal effects**.

Computed over `n = 111` holdout windows (`L = 26`, `kulambo_tl_ph17_ms_to_qc_no_weather`, `tier = small`, `seed = 42`, archived in `artifacts/holdout_2024_2025/kulambo_tl_holdout_attr_h1.json`):

| Channel | Mean abs(Attr) | Mean Signed Attr |
|---|---:|---:|
| `log1p_cases` | 54.759201 | +37.953964 |
| `period_dur_norm` | 3.219536 | -0.157393 |
| `sin_wn` | 1.529094 | -0.374939 |
| `cos_wn` | 1.384230 | -0.282261 |

Top 5 channel-lag entries: `log1p_cases` lag 1 (`619.27`, signed `+619.27`), lag 2 (`261.64`, signed `+261.64`), lag 3 (`112.08`, signed `+91.78`), lag 5 (`50.64`, signed `-18.26`), and lag 4 (`43.66`, signed `+17.47`). The dominance of recent autoregressive lags (`1-3` weeks) mirrors the post-peak overshoot behavior observed in the `2025 W08-W12` replay trace.
