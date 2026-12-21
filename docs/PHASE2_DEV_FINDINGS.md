# Phase 2 Dev Ablation Findings (`phase2_dev_m3`)

Verified Apple M3 local CPU run of `src/kulambo/experiments/run_phase2_dev.py` on Quezon City weekly dengue (`train 2010-2020 -> dev 2021-2023`, plus `2022-2023` post-COVID slice). The `2024-2025` holdout remained strictly untouched (`holdout_cutoff_max_date = 2023-12-31`).

- **Run ID:** `phase2_dev_20261221T191121Z` (Compute Ledger entry `phase2_dev_m3`)
- **Date (UTC):** `2026-12-21T19:11:21Z`
- **Protocol commit:** `9ff895b` (archived in `02abb90`)
- **Split manifest SHA-256:** `86135417a8742023e9a39ce52ce64ae531e7a384af53fb4430b46906ea2dc48d`
- **Hardware & telemetry:** `Apple M3 16 GB CPU`, `0.00 Colab CU`, balance unchanged `334.26 CU`, Phases 1-2 remaining `88.18 / 90.00 CU` (resumed Stage 3 finalization wall time `1.102 min` on CPU after checkpointed Stages 1-2)
- **Pre-dev naive MAE scale (`<= 2020-12-31`):** `66.313462`
- **Machine-readable archives:** `artifacts/phase2_dev/phase2_dev_scorecard.json`, `artifacts/phase2_dev/phase2_dev_manifest.json`, `artifacts/phase2_dev/stage1_ladder.json`, `artifacts/phase2_dev/stage2_factorial.json`, `artifacts/phase2_dev/stage3_delay_onnx_attr.json`, and `artifacts/phase2_dev/kulambo_tl_attr_h1.json`

## 1. Stage 1: Capacity & Context Length Ladder (`qc_only`, 3 Seeds)

Evaluated on `retrospective_zero (0, 0)` across seeds `(42, 101, 202)` with quarterly expanding refits (`refit_every = 13`).

### 1.1 Capacity Ladder at `L = 26` (`in_channels = 12`)

| Tier | Analytic Params | `2021-2023` Seed WIS(1-4) | `2021-2023` Ens WIS(1-4) | `2021-2023` Ens WIS(5-8) | Ens Cov80 | Ens Cov90 | `2022-2023` Seed WIS(1-4) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tiny` | 53,657 | 8.725 +- 0.420 | 8.319 | 12.690 | 0.5721 | 0.8109 | 10.485 +- 0.520 | Pruned |
| **`small`** | **172,825** | **8.096 +- 0.491** | **7.657** | **11.639** | **0.6234** | **0.8237** | **9.863 +- 0.960** | **Selected (~173K)** |
| `base` | 416,729 | 8.578 +- 0.388 | 8.257 | 11.718 | 0.5978 | 0.7853 | 10.827 +- 0.645 | Pruned |

### 1.2 Context Length Sweep at Winning Tier `small`

| Context `L` (weeks) | `2021-2023` Seed WIS(1-4) | `2021-2023` Ens WIS(1-4) | `2021-2023` Ens WIS(5-8) | Ens Cov80 | Ens Cov90 | `2022-2023` Seed WIS(1-4) | Status |
|---:|---:|---:|---:|---:|---:|---:|---|
| 16 | 8.318 +- 0.453 | 8.049 | 11.823 | 0.6490 | 0.7997 | 9.763 +- 0.606 | Pruned |
| **26** | **8.096 +- 0.491** | **7.657** | **11.639** | **0.6234** | **0.8237** | **9.863 +- 0.960** | **Selected (`L* = 26`)** |
| 52 | 8.539 +- 0.420 | 8.172 | 12.135 | 0.6474 | 0.8045 | 11.063 +- 0.687 | Pruned |

## 2. Stage 2: 7-Model Factorial Matrix (`small`, `L = 26`, 5 Seeds)

Evaluated over seeds `(42, 101, 202, 303, 404)`. Stage-1 pre-training (`ph17_to_qc`: 16 non-NCR PH regions, 2,800 windows; `ph17_ms_to_qc`: 16 non-NCR PH regions + 7 non-PHL Multi-Setting countries, 4,129 windows) used strictly `period_end <= 2020-12-31` and excluded `PH_REG_NCR` and `MS_PHILIPPINES/MS_PHL`.

| Model Variant | Params | Transfer / Weather | `2021-2023` Seed WIS(1-4) | Ens WIS(1-4) | Ens WIS(5-8) | Ens Cov80 | Ens Cov90 | Ens MASE | `2022-2023` Ens WIS(1-4) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`kulambo_tl_ph17_ms_to_qc_no_weather`** | **170,617** | **PH17+MS -> QC (4-ch no_weather)** | **7.158 +- 0.098** | **7.025** | **10.752** | **0.7115** | **0.8526** | **0.1954** | **8.651** |
| `kulambo_tl_qc_only_no_weather` | 170,265 | QC-only (4-ch no_weather) | 7.747 +- 0.229 | 7.303 | 11.546 | 0.7324 | 0.8894 | 0.2041 | 8.803 |
| `kulambo_tl_qc_only` | 172,825 | QC-only (12-ch weather) | 8.260 +- 0.464 | 7.786 | 11.591 | 0.6362 | 0.8189 | 0.2204 | 9.503 |
| `bilstm_qc_only` | 179,657 | QC-only (12-ch weather) | 8.840 +- 0.892 | 8.408 | 11.741 | 0.6522 | 0.8494 | 0.2393 | 9.701 |
| `kulambo_tl_ph17_to_qc` | 173,065 | PH17 -> QC (12-ch weather) | 8.923 +- 0.360 | 8.677 | 12.752 | 0.7436 | 0.9183 | 0.2584 | 10.321 |
| `kulambo_tl_ph17_ms_to_qc` | 173,177 | PH17+MS -> QC (12-ch weather) | 8.985 +- 0.415 | 8.763 | 13.326 | 0.7580 | 0.9022 | 0.2577 | 10.787 |
| `bilstm_ph17_ms_to_qc` | 180,009 | PH17+MS -> QC (12-ch weather) | 10.872 +- 2.432 | 9.986 | 14.021 | 0.8045 | 0.9359 | 0.3219 | 12.667 |

### Key Factorial Findings

1. **Negative meteorological transfer vs. positive dynamics-only transfer:** Under 12-channel harmonized weather (`retrospective_zero`), multi-region pre-training degraded QC `WIS(1-4)` from `8.260` (`qc_only`) to `8.923` (`ph17_to_qc`) and `8.985` (`ph17_ms_to_qc`). Heterogeneous rainfall sources (`RF_HDX` vs. `RF_NASA`), missing regional relative humidity channels, and cross-climate covariate shifts introduced negative transfer. Stripping meteorological channels (`no_weather`, 4 channels: `log1p_cases`, `sin_wn`, `cos_wn`, `period_dur_norm`) reversed transfer to strongly positive: `kulambo_tl_ph17_ms_to_qc_no_weather` improved seed-mean `WIS(1-4)` from `7.747 +- 0.229` (`qc_only_no_weather`) to `7.158 +- 0.098` (ensemble `7.025`, `WIS(5-8) = 10.752`, `WAPE = 0.2217`) and reduced cross-seed SD by 57%.
2. **Architecture isolation (`Kulambo-TL` vs. `BiLSTM`):** At matched ~173K-180K parameters with identical RevIN + `log1p`, `<UNK>` entity-dropout embedding, attention pooling, and non-crossing WIS quantile head, `Kulambo-TL` beat `BiLSTM` in both `qc_only` (`8.260 +- 0.464` vs. `8.840 +- 0.892`; ens `7.786` vs. `8.408`) and `ph17_ms_to_qc` (`8.985 +- 0.415` vs. `10.872 +- 2.432`; ens `8.763` vs. `9.986`) with much lower cross-seed variance.

## 3. Stage 3: Paired Block-Bootstrap Comparisons & Delay Regimes

Paired circular block bootstrap (`L_boot = 8`, `B = 10,000`, origin-aggregated via `aggregate_wis_by_origin`) on the locked winning variant `kulambo_tl_ph17_ms_to_qc_no_weather` (`dev 2021-2023`, `h = 1..4`, ensemble `WIS = 7.025`, `Cov80 = 0.7115`, `Cov90 = 0.8526`, top-quartile `Cov80 = 0.7821`, `Cov90 = 0.8654`):

| Comparator (`no_weather`, `d=0`) | Comparator WIS(1-4) | Relative Change | `2021-2023` dWIS [95% CI] | Significant? | `2022-2023` dWIS [95% CI] |
|---|---:|---:|---|---|---|
| `SeasonalNaive52` | 17.567 | **-60.0%** (-60.01%) | **-10.690 [-14.725, -7.374]** | **Yes** | **-11.011 [-16.396, -6.990]** |
| `LightGBM` | 8.402 | **-16.4%** (-16.39%) | **-1.334 [-2.437, -0.359]** | **Yes** | -1.297 [-2.832, +0.071] |
| `Chronos-2` (120M zero-shot*) | 6.450 | +8.9% | +0.585 [-0.204, +1.623] | No | +0.689 [-0.474, +2.163] |

*\*`amazon/chronos-2` is a ~120M server-side foundation model requiring pre-training corpus contamination disclosure relative to `2021-2023` surveillance series.*

### Per-Horizon Breakdown (`kulambo_tl_ph17_ms_to_qc_no_weather`, Ensemble, `2021-2023`)

| Horizon | WIS | MAE | Cov80 | Cov90 | Mean Width80 | Mean Width90 |
|---:|---:|---:|---:|---:|---:|---:|
| `h = 1` | 5.368 | 10.410 | 0.6987 | 0.8590 | 30.83 | 46.63 |
| `h = 2` | 6.479 | 11.920 | 0.7436 | 0.8526 | 37.72 | 55.17 |
| `h = 3` | 7.757 | 13.840 | 0.7179 | 0.8590 | 41.10 | 60.01 |
| `h = 4` | 8.497 | 15.659 | 0.6859 | 0.8397 | 43.40 | 63.80 |
| `h = 5` | 9.631 | 17.519 | 0.6667 | 0.8333 | 48.15 | 71.03 |
| `h = 6` | 10.407 | 18.822 | 0.6538 | 0.8526 | 49.96 | 76.01 |
| `h = 7` | 11.090 | 19.524 | 0.6538 | 0.8269 | 52.12 | 80.24 |
| `h = 8` | 11.882 | 20.843 | 0.6603 | 0.8397 | 53.49 | 83.16 |

### Stage 3 Delay Regimes & Dev Gate Observation

- In Stage 3, `retrospective_zero`, `min_realistic (1, 1)`, and `conservative_lgu (2, 1)` re-enabled 12-channel weather (`ens WIS(1-4) = 8.763`, `9.571`, and `10.850`, respectively), conflating reporting lag with the negative meteorological transfer discovered in Stage 2. On the locked `2024-2025` holdout, `kulambo_tl` and `bilstm` are therefore evaluated cleanly across `surveillance_delay_weeks in {0, 1, 2}` with `disable_weather = True` (`holdout_delay_0`, `holdout_delay_1`, `holdout_delay_2`).
- On the non-binding dev gate audit, `kulambo_tl_ph17_ms_to_qc_no_weather` passed the `Cov90` calibration bar (`85.26%`, inside `84%-96%`) and beat both `SeasonalNaive52` and `LightGBM` by >5% with 95% CIs strictly below 0, while overall `Cov80` (`71.15%`) fell `2.85pp` below the `74%` lower bound (driven by low-count 2021 COVID-era weeks; top-quartile high-incidence `Cov80` was `78.21%`). No post-hoc retuning was applied before holdout.

## 4. ONNX Opset-17 Export, Parity & Latency

Exported from the winning `small` 4-channel `Kulambo-TL` configuration (`artifacts/phase2_dev/kulambo_tl_winner.onnx`, gitignored binary; metrics archived in `stage3_delay_onnx_attr.json`):

- **Opset:** `17` (`do_constant_folding = True`, dynamic batch axis)
- **Model size:** `749,204` bytes (`0.7145 MB`)
- **PyTorch vs. ONNX Runtime parity (`CPUExecutionProvider`):** `max_abs_diff = 9.9e-5` (`< 1e-4` threshold; `parity_ok = true`)
- **Single-origin CPU latency (Apple M3, 50 runs):** `0.2652 ms` median (`0.265 ms`), `0.3251 ms` mean

## 5. Associative Neural Attribution (`Input x Gradient`, `q50, h = 1`)

> Disclaimer: Neural Input x Gradient associative attribution (`q50`); **NOT causal effects**.

Computed over `n = 163` dev windows (`L = 26`, 4-channel `no_weather` winner, archived in `artifacts/phase2_dev/kulambo_tl_attr_h1.json`):

| Channel | Mean abs(Attr) | Mean Signed Attr |
|---|---:|---:|
| `log1p_cases` | 13.1538 | +9.0205 |
| `period_dur_norm` | 0.7111 | -0.2135 |
| `cos_wn` | 0.4641 | +0.0077 |
| `sin_wn` | 0.4495 | -0.1725 |

Top `(feature, lag)` entries concentrate on recent autoregressive incidence dynamics (`log1p_cases` lag 1: `151.33`, lag 3: `41.19`, lag 2: `34.04`, lag 5: `23.81` with signed `-17.80`, lag 4: `10.45`) with secondary half-year seasonal echoes at lags 23-26 (`4.27` to `5.87`).

## 6. Locked Phase 2 Configuration Frozen Before Holdout

Zero hyperparameters may be altered for the single-shot `2024-2025` holdout evaluation (`src/kulambo/experiments/run_single_shot_holdout.py`):

| Setting | Frozen Value |
|---|---|
| `Kulambo-TL` tier | `small` (`d_model=80, n_heads=4, n_layers=2, ff_dim=256, emb_dim=16, head_hidden=160`) |
| Context length `L*` | `26` weeks |
| Transfer pool (Stage 1) | `ph17_plus_multisetting` (16 non-NCR PH regions + 7 non-PHL settings, strictly `period_end <= 2023-12-31`, `enforce_dev_holdout=True`) |
| Neural input channels | 4-channel dynamics-only (`disable_weather=True`: `log1p_cases, sin_wn, cos_wn, period_dur_norm`) |
| Neural delay regimes | `surveillance_delay_weeks in {0, 1, 2}` with `disable_weather=True` (`holdout_delay_0/1/2`) |
| Comparator `BiLSTMQuantile` | Matched `ph17_ms_to_qc`, 4-channel `no_weather`, `L=26`, 5 seeds, quarterly refit `13` |
| Seeds & refit cadence | `(42, 101, 202, 303, 404)`, quarterly expanding refit (`refit_every = 13`) |
| Optimization schedule | Stage 1: `lr=1e-3, epochs=25, batch=256`; Stage 2 FT: `lr=3e-4, epochs=20, batch=128`; `patience=6`, `weight_decay=1e-4`, loss `wis_pinball_loss(1.0, 0.25)` |
| Tabular & univariate baselines | `SeasonalNaive52`, `ETSQuantile (refit=13)`, `RidgeQuantile (alpha=10.0, refit=13, embargo=h-1)`, `LightGBMQuantile (refit=13, n_jobs=1)`, `XGBoostQuantile (refit=13, n_jobs=1)`, `Chronos-2` zero-shot (7D batched grid, contamination audit) |
