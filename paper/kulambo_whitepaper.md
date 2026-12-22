# Kulambo: Leakage-Proof Probabilistic Dengue Forecasting, Reporting-Delay Sensitivity, and Zero-Backend Civic Early Warning for Quezon City, Philippines

**Author:** Gabriel Ardee R. Laraño  
**Affiliation:** Quezon City University, Quezon City, Metro Manila, Philippines  
**License:** CC-BY-4.0 (manuscript and documentation); MIT (software)  
**Repository:** [https://github.com/miraflowwer/kulambo](https://github.com/miraflowwer/kulambo)  
**Live Prototype:** [https://kulambo.pages.dev](https://kulambo.pages.dev)  
**Protocol Commit (Holdout Freeze):** `377055b` (results archived in `3bad6bb`)

---

## Abstract

Municipal dengue early-warning systems face three recurring failure modes: retrospective leakage across reporting calendars, uncalibrated point forecasts evaluated under unrealistic zero-delay surveillance assumptions, and deployment stacks that depend on paid backend infrastructure or external language-model APIs incompatible with Philippine data-privacy rules. **Kulambo** addresses these gaps for Quezon City (`PSGC 1381300000`, population `3,084,270` across `142` barangays) through a pre-registered, single-shot retrospective benchmark spanning `2010-2025` weekly surveillance, a controlled multi-region transfer-learning ablation (`Kulambo-TL`), reporting-delay sensitivity (`d in {0, 1, 2}` weeks), deterministic vs. open-weights LLM workflow evaluation, and a zero-backend static web prototype.

On the frozen single-shot `2024-2025` holdout (`d = 0`), a binding pre-registered empirical-winner gate rejected our own transfer-learning model (`Kulambo-TL`: `WIS(1-4) = 33.29`, `Cov80 = 66.8%`, `Cov90 = 82.2%`) in favor of `LightGBM@retrospective_zero` (`WIS(1-4) = 27.08`, `Cov80 = 75.5%`, `Cov90 = 85.3%`, epidemic `PR-AUC = 0.920`). Post-peak replay forensics around the February 2025 outbreak (`2025 W08`: `622` cases) trace `Kulambo-TL`'s underperformance to log-RevIN multiplicative overshoot (`2025 W10` `h = 2 q50 = 616.25` vs. `LightGBM = 348.41` vs. `321` actual). Server-side `Amazon Chronos-2` (~120M params) achieved `23.81` WIS (`d = 0`), disclosed alongside an unresolved pre-training contamination audit and excluded from browser-only deployment. Two operational findings dominate municipal design: (1) under `1-2` week reporting lag, `Ridge` (`31.70 / 35.86` WIS) overtakes `LightGBM` (`32.72 / 37.90` WIS), and cutting reporting lag from `2` weeks to `0` weeks yields **`10.82` WIS** improvement for `LightGBM`, exceeding the gap between most model families; and (2) on Colab A100 benchmarks (`phase4_gguf_03`), deterministic regex extraction (`F1 = 0.9975`, `0.34 ms`) and bilingual EN/TL situation-brief templates (`100%` verifier pass, `0.03 ms`, `PHP 0` serving cost) outperformed zero-shot `Muse-Glimmer-1.5-30B` (`F1 = 0.9596`, `1.0000` numeric exact, `0% EN / 33.3% TL` briefing pass) and `Nanbeige4.3-3B` (`0%` pass, Tagalog collapse), leading to a pre-registered decision to skip QLoRA fine-tuning. All artifacts are published as a static Cloudflare Pages application with client-side RA 10173 PII blocking and script-only ODC-ODbL v1.0 compliance.

**Keywords:** dengue forecasting, Quezon City, probabilistic scoring, weighted interval score, reporting delay, transfer learning, negative result, civic technology, data governance

---

## 1. Introduction and Verified Epidemiological Context

Quezon City experiences recurring seasonal and epidemic dengue transmission across a dense urban population of **`3,084,270` residents** living in **`142` barangays** across six legislative districts (Philippine Statistics Authority 2024 POPCEN; barangay range from Bayanihan at `777` to Commonwealth at `215,035`). On **February 15, 2025**, the Quezon City Epidemiology and Surveillance Division (QCESD) declared a dengue outbreak. Verified matched-window public surveillance figures contextualize the magnitude and inter-annual volatility of recent seasons:

- **Jan 1 to Oct 7, 2025:** `8,729` reported cases (`+91%` year-on-year; `30` deaths).
- **Jan 1 to Nov 19, 2026 vs. matched Jan 1 to Nov 19, 2025:** `7,869` cases vs. `10,743` cases (`-27%` year-on-year).

Public-health utility depends less on minimizing historical point error than on providing calibrated uncertainty intervals (`q05, q10, q50, q90, q95`) before epidemic thresholds are crossed, quantifying how surveillance lag erodes lead time, and delivering concise English and Tagalog situation summaries without sending restricted local records to third-party servers.

`Kulambo` builds on the author's earlier solo Grade 12 STEM capstone on measles SVEIR compartmental modeling (Lagro High School), but **retires compartmental SVEIR modeling entirely** in favor of an empirically testable, probabilistic multi-horizon forecasting problem for dengue. Detailed methodological corrections from that v1 capstone are documented in `docs/GRADE12_AUDIT.md`. All evaluation splits, metrics, baselines, and winner-selection gates were frozen in Git prior to touching the `2024-2025` holdout.

---

## 2. Related Work

Literature verification (`paper/literature_matrix.md`, checked 2026-12-21) separates **peer-reviewed publications** from **preprints, datasets, and foundation models**.

### 2.1 Peer-Reviewed Studies

- **Quezon City forecasting:** Eligado, Hasegawa, Hattori, and Nakamura (2026, *PLOS Neglected Tropical Diseases* 20(7): e0014444, `10.1371/journal.pntd.0014444`) modeled weekly Quezon City dengue (`2012-2022`) using a univariate hybrid DWT-SARMA-LSTM, reporting point-forecast MAPE of `12.4%` vs. `25.8%` for DWT-SARMA. Senson et al. (2026, *SciEnggJ* 19(Suppl): 108-122, `10.54645/202619SupZDP-53`) partnered with QCESD to evaluate machine-learning models combining epidemiological, meteorological, environmental, and socioeconomic features on point accuracy. `Kulambo` extends Quezon City work by introducing a fully public, script-reproducible pipeline with proper probabilistic scoring (WIS), explicit reporting-delay regimes, multi-region transfer ablations, and a deployable static civic interface.
- **Global and regional probabilistic forecasting:** Bracher, Ray, Gneiting, and Reich (2021, *PLOS Computational Biology* 17(2): e1008618, `10.1371/journal.pcbi.1008618`) established the Weighted Interval Score (WIS) as a proper scoring rule for epidemic interval evaluation. Colón-González et al. (2021, *PLOS Medicine*, `10.1371/journal.pmed.1003542`) demonstrated climate-informed seasonal probabilistic superensembles across Vietnamese provinces, and Wu et al. (2025, *PNAS*, `10.1073/pnas.2422335122`) evaluated short-term dengue ensemble forecasts across more than `180` global locations, reinforcing rigorous baseline comparisons over single-model claims.

### 2.2 Preprints, Datasets, and Foundation Models

- **Transfer learning and spatiotemporal architectures (preprints):** Shukla et al. (2026, `TREA-Net`, `arXiv:2607.26854`) studied few-shot transfer from Colombia and Nicaragua to Mexico and Malaysia at an 8-week horizon with conformal intervals. Kuo et al. (`DengueNet`, `arXiv:2401.11114`) used satellite imagery CNN/RNN models across five Colombian municipalities, motivating our collision-free `Kulambo-TL` naming and lower-compute tabular weather approach.
- **Time-series foundation models (preprints):** Brittain et al. (2026, medRxiv, `10.64898/2026.11.05.26367335`) benchmarked foundation models against statistical, ML, and deep-learning baselines across `5,570` Brazilian municipalities, motivating our inclusion of `Amazon Chronos-2` (Ansari et al., 2025, `arXiv:2510.15821`, ~120M params, Apache-2.0) alongside an explicit pre-training contamination disclosure.
- **Surveillance and climate data:** Weekly and annual Quezon City surveillance comes from Pelitro et al. (2026, UPRI-NOAH v1.1.0, `10.5281/zenodo.21978184`), supplemented by raw reported counts from OpenDengue V1.4 (Clarke et al., 2024, *Scientific Data* 11:296, `10.1038/s41597-024-03120-7`; Figshare `10.6084/m9.figshare.24259573`) and historical ERA5 reanalysis via Open-Meteo (Zippenfenig, 2023, `10.5281/zenodo.7970649`). Gap-filled OpenDengue estimates (Lim et al., 2026, *Nature*) are cited for context only and **strictly excluded from targets** to prevent imputation leakage.

---

## 3. Data Provenance, Reconciliation, and ODC-ODbL Governance

### 3.1 Verified Primary Archive and Calendar Alignment

All primary series derive from `dengue-environmental-dataset-main.zip` (`10.5281/zenodo.21978184`, v1.1.0, `37,293,635` bytes, MD5 `1400691b6d9e7f9116a5619b26c96d50`, SHA-256 `f9f6f85e2d035f3dd0c3c1fb56ea41fb46f6ce7fe2f1ebb20808d6692a39a412`), paired with PSA `PSGC-2Q-2026-Publication-Datafile.csv` (`PSGC 1381300000`, `142` barangays, zero zero-population rows, exact sum `3,084,270`).

Inspection of the internal README revealed a wording discrepancy between continuous 7-day blocks (with rare 53rd blocks folded into block 52) and ISO epidemiological weeks. `Kulambo` therefore tags every UPRI-NOAH row as `calendar_system = "upri_52block"`, never blindly joining on `(year, week)` with ISO or PIDSR Sun-Sat series, and masks structural gaps rather than imputing `NaN` as `0`.

Key structural missingness verified in `docs/DATA_RECONCILIATION.md`:
- `QC Data` (`832` rows, `2010-2025`, `16 x 52` blocks): `DC_QC` has **`0 / 832` missing**; `Pressure_ERA5-Land` and `SH_ERA5-Land` have **`13 / 832` missing**, concentrated entirely in **`2025` blocks `40-52`** (`FLAG_PRESSURE_SH_GAP = 1`). PAGASA station columns carry `480-572 / 832` missing values and are excluded from the primary weather feature set.
- `Regional Data` (`7,072` rows, `17` PH regions): **`2020-2021` are completely absent** across all regions (including `NCR`); lag builders mask across the `2019 -> 2022` jump.
- `Multi-Setting Data` (`3,216` rows, `8` settings): Brazil, Mexico, and Peru miss `2020`; Colombia misses `2019-2020`; Philippines misses `2021` and has partial `2022-2023`; Singapore (`520` rows) and Taiwan (`468` rows) are complete.

### 3.2 Verbatim Annual Reconciliation (No Forced Rescaling)

Following `docs/DATA_GOVERNANCE.md`, weekly citywide counts (`DC_QC`) and annual 142-barangay rollups (`QC_YearlyData-Barangay(CSV).csv`) are preserved **verbatim** and never rescaled to force agreement. Across `15` of `16` years (including `2017, 2019, 2024, 2025` with zero missing barangays), the weekly sum falls below the annual barangay sum, consistent with late-reported or reclassified cases captured in annual rollups. Notable holdout-year deltas:
- **`2024`:** weekly sum `8,576` vs. 142-barangay sum `9,437` (`142 / 0` missing; delta **`-861`**, `-9.12%`).
- **`2025`:** weekly sum `11,107` vs. 142-barangay sum `11,548` (`142 / 0` missing; delta **`-441`**, `-3.82%`), aligning closely with QCESD's matched Jan 1-Nov 19, 2025 count of `10,743`.
- **`2014`:** the only year where weekly exceeds barangay (`2,641` vs. `2,569`, `+72`, `+2.80%`), matching the year with the highest missingness (`12` blank barangay cells).

Weekly forecasting uses `DC_QC` exclusively; annual 142-barangay totals remain decoupled for descriptive per-100k historical mapping only.

### 3.3 License Conflict Resolution (`ODC-ODbL v1.0`)

Although Zenodo API metadata lists `cc-by-4.0` for `10.5281/zenodo.21978184`, direct inspection of the bundled archive `LICENSE` file (`docs/LICENSING_MATRIX.md`, 2026-12-21) confirmed the **Project NOAH Open Data License (`ODC-ODbL v1.0`)**, which carries share-alike terms on altered or derivative databases. `Kulambo` treats the stricter **ODC-ODbL v1.0** license as binding:
1. Raw archives and derived UPRI-NOAH tables (`data/raw/`, `data/interim/`, `data/processed/`) are strictly gitignored and never committed or bundled into `web/public/`.
2. The public repository distributes reproducible Python extraction scripts (`src/kulambo/data/`, `scripts/export_local_barangay_overlay.py`), aggregate metrics, and non-reconstructing forecast bundles under MIT / CC-BY-4.0.
3. Open-Meteo ERA5 weather attribution (`Weather data by Open-Meteo.com` plus Copernicus C3S note) and PSA 2024 POPCEN citations appear across the web prototype and documentation.

---

## 4. Methodology and Pre-Registered Hypotheses

### 4.1 Hypotheses (`H1-H4`)

1. **H1 (Transfer-Learning Lift):** Multi-region PH + Southeast Asia pre-training of `Kulambo-TL` (`50K-450K` params) reduces holdout `WIS(1-4)` by `>= 5.0%` (95% paired circular block-bootstrap CI excluding `0`) relative to the identical architecture trained on Quezon City alone.
2. **H2 (Binding Empirical-Winner Gate):** `Kulambo-TL` ships as the primary deployed model **if and only if** it delivers (a) `>= 5.0%` lower `WIS(1-4)` than the best qualifying simpler baseline with 95% bootstrap CI strictly excluding `0`, (b) nominal `80%` and `90%` coverage within `+/- 6` pp (`74%-86%` and `84%-96%`), and (c) epidemic false alarms per year `<=` that baseline. Otherwise, the empirical winner deploys and negative results are published transparently.
3. **H3 (Horizon Boundary):** Lagged observed weather aids `h = 1..4` week forecasts; skill degrades across `h = 5..8` weeks once biological transmission lags expire.
4. **H4 (Reporting-Delay Penalty):** Introducing `1-` and `2-` week surveillance reporting lags (`d_surv in {1, 2}`) plus a `1-` week ERA5 publication lag (`d_era5 = 1`) monotonically degrades WIS and warning lead time vs. zero-delay retrospective evaluation.

### 4.2 Causal Hygiene, Availability Regimes, and Splits

Chronological splits (`split_manifest.json`, SHA-256 `86135417a8742023e9a39ce52ce64ae531e7a384af53fb4430b46906ea2dc48d`) strictly separate:
- **Train:** `2010-2020` (QC) plus pre-`origin` non-overlapping PH/SEA windows.
- **Dev / Validation:** `2021-2023` (plus `2022-2023` post-COVID slice for regime diagnostics).
- **Final Holdout:** `2024-2025` (**single-shot only**, frozen at protocol commit `377055b`).

Every feature uses strictly causal `available_at <= forecast_origin` timestamps. Pre-training folds (`ph17_to_qc`: `16` non-NCR PH regions, `2,800` windows; `ph17_ms_to_qc`: `16` non-NCR PH regions + `7` non-PHL Multi-Setting countries, `4,129` windows) embargo `PH_REG_NCR`, `MS_PHILIPPINES/MS_PHL`, and any rows after `2020-12-31`. Primary feature sets exclude all policy and outbreak-declaration indicators (`uses_policy_or_event_features = false`). Imputers (`FoldMedianImputer`) and scalers (`FoldScaler`) fit strictly inside each training fold, verified by leakage-trap unit tests injecting `+10,000` synthetic future cases and confirming bit-identical outputs (`tests/test_leakage_traps.py`).

Four availability regimes isolate weather and lag effects: `retrospective_zero` (`d_surv = 0, d_era5 = 0`), `min_realistic` (`d_surv = 1, d_era5 = 1`), `conservative_lgu` (`d_surv = 2, d_era5 = 1`), and `no_weather` (`d_surv = 0, d_era5 = 0`, weather excluded).

### 4.3 Model Families and Scoring Rules

- **Baselines:** `SeasonalNaive52` (empirical residual quantiles), `ETS`, `RidgeQuantile` (`alpha = 10.0`, `20` causal features), `LightGBMQuantile` (`64` causal features, `5` quantile heads), `XGBoostQuantile`, `BiLSTM` (5-seed architecture control), and zero-shot `Amazon Chronos-2` (~120M params, server-only).
- **`Kulambo-TL`:** Compact multi-horizon sequence model with reversible instance normalization (`RevIN`) in `log1p` count space, `<UNK>` entity-dropout embedding, attention pooling, and a non-crossing quantile head (`q05 <= q10 <= q50 <= q90 <= q95`). Five seeds (`42, 101, 202, 303, 404`) run per configuration, exported to ONNX opset-17.
- **Proper scoring and inference tests:** Primary metric is horizon-averaged Weighted Interval Score (`WIS`, `K = 2` central intervals at `80%` and `90%`) over `h = 1..4` (Bracher et al., 2021). Secondary metrics include `WIS(5-8)`, empirical `Cov80` / `Cov90`, zero-safe `MASE` and `WAPE`, and causal rolling 5-year PIDSR outbreak metrics (standard `{Y-5..Y-1}` and `{2020, 2021}`-excluded sensitivity; `cooldown = 4` weeks, `min_useful_lead = 2` weeks). Uncertainty comparisons use paired circular block bootstrap (`L_boot = 8` weeks, `B = 10,000` resamples) and Harvey-Leybourne-Newbold modified Diebold-Mariano (HLN-DM) tests.

---

## 5. Results

All paper tables and figures are deterministically generated from committed JSON artifacts via `scripts/generate_paper_assets.py`.

### 5.1 Phase 1 and Phase 2 Dev Ablations (`2021-2023`)

In Phase 1 dev (`phase1_dev_01`, Colab L4, `1.82 CU`, `docs/PHASE1_DEV_FINDINGS.md`), Quezon City recorded zero weekly PIDSR epidemic-threshold exceedances across `2021-2023` under both standard and `{2020, 2021}`-excluded windows, pushing outbreak-recall discrimination to the untouched `2024-2025` holdout. During this low-incidence COVID-disrupted period, adding local weather hurt `LightGBM` (`8.402` `no_weather` vs. `9.349` `retrospective_zero`), while zero-shot `Chronos-2` led (`6.450` WIS).

In Phase 2 dev (`phase2_dev_m3`, Apple M3 CPU, `0.00 CU`, `docs/PHASE2_DEV_FINDINGS.md`), Stage 1 selected tier **`small` (~173K params)** and context **`L* = 26` weeks**. Stage 2 ran a 7-model, 5-seed factorial isolating transfer scope and meteorological channels (`paper/tables/table3_phase2_transfer_ablation.md`):

- **Negative meteorological transfer:** Adding 12-channel cross-region weather degraded `Kulambo-TL` seed-mean `WIS(1-4)` from `8.260 +/- 0.464` (`qc_only`) to `8.923 +/- 0.360` (`ph17_to_qc`) and `8.985 +/- 0.415` (`ph17_ms_to_qc`), driven by heterogeneous rainfall sources (`RF_HDX` vs. `RF_NASA`), missing regional humidity, and cross-climate covariate shifts.
- **Positive dynamics-only transfer on dev:** Stripping weather channels reversed transfer to positive: `kulambo_tl_ph17_ms_to_qc_no_weather` (`170,617` params) achieved seed-mean **`7.158 +/- 0.098`** (ensemble **`7.025`**, `57%` lower cross-seed SD than `qc_only_no_weather` at `7.747 +/- 0.229`), significantly beating dev `LightGBM` (`dWIS = -1.334 [-2.437, -0.359]`) and `SeasonalNaive52` (`dWIS = -10.690 [-14.725, -7.374]`). `Kulambo-TL` also beat parameter-matched `BiLSTM` in both `qc_only` and `ph17_ms_to_qc`.

*Reference:* [`paper/tables/table3_phase2_transfer_ablation.md`](tables/table3_phase2_transfer_ablation.md)

### 5.2 Frozen Single-Shot `2024-2025` Holdout

The single-shot holdout ran locally on Apple M3 CPU (`holdout_2024_2025_m3`, `30.24 min`, `0.00 CU`, protocol `377055b`, archived in `3bad6bb`). Full `d = 0` results appear in [`paper/tables/table1_holdout_leaderboard.md`](tables/table1_holdout_leaderboard.md) and [`paper/figures/fig3_holdout_wis_comparison.svg`](figures/fig3_holdout_wis_comparison.svg):

- **Binding local deployment winner:** `LightGBM@retrospective_zero` achieved `WIS(1-4) = 27.08`, `WIS(5-8) = 45.35`, `Cov80 = 75.5%`, `Cov90 = 85.3%`, `MASE = 0.767`, `WAPE = 24.1%`, and the highest standard 5-year epidemic **`PR-AUC = 0.920`** (`COVID-excl` recall `1.000`, `FA/yr = 0.500`). Both coverage bars satisfied the `+/- 6` pp calibration requirement.
- **Server-side foundation model (`Chronos-2`):** Zero-shot `Chronos-2` achieved the lowest raw overall WIS (`23.81`, `Cov80 = 79.8%`, `Cov90 = 88.5%`, `PR-AUC = 0.917`), but carries two constraints: (1) its pre-training corpus cutoff cannot be verified as zero-exposure to `2024-2025` Quezon City / OpenDengue data, and (2) its ~120M parameter server footprint excludes browser-only deployment.
- **Honest negative result on `Kulambo-TL`:** Despite winning Phase 2 dev, `Kulambo-TL` (`33.29` WIS, `Cov80 = 66.8%`, `Cov90 = 82.2%`, `Std FA/yr = 1.000`) failed **every criterion** of the pre-registered winner gate against `LightGBM@retrospective_zero` (`-22.91%` relative reduction vs. `+5.0%` required; paired circular block-bootstrap `dWIS = +6.06 [-2.17, +16.12]`). However, `Kulambo-TL` still beat parameter-matched `BiLSTM` (`35.80`, `dWIS = -2.58 [-5.51, -0.09]`) and `SeasonalNaive52` (`63.72`, `dWIS = -30.81 [-54.24, -9.38]`).
- **Horizon boundary (H3):** Every leading model degraded substantially from `h = 1..4` to `h = 5..8` (`LightGBM`: `27.08 -> 45.35`, `+67.5%`; `Ridge`: `27.20 -> 41.94`, `+54.2%`; `Kulambo-TL`: `33.29 -> 57.92`, `+74.0%`), consistent with dengue's biological transmission horizon.

![Figure 3: Holdout WIS (1-4) Comparison by Deployment Tier](figures/fig3_holdout_wis_comparison.svg)

### 5.3 Post-Peak Outbreak Replay Forensics (`2025 W08-W12`)

[`paper/figures/fig1_feb2025_outbreak_replay.svg`](figures/fig1_feb2025_outbreak_replay.svg) traces `2025 W01-W14` (`h = 2` weeks ahead) from `feb2025_replay_trace.json`. The February 15, 2025 marker is strictly display-only context (`uses_policy_or_event_features = false`).

Following the `2025 W08` surge peak of **`622` cases**, `Kulambo-TL` propagated multiplicative overshoot across all horizons conditioned on `W08`: `W09 h = 1` predicted `597.20` (actual `427`), **`W10 h = 2 q50 = 616.25`** (actual **`321`**, vs. `LightGBM = 348.41`), `W11 h = 3 = 636.43` (actual `271`), and `W12 h = 4 = 682.40` (actual `246`). Because `expm1(mu + sigma * z_hat)` maps normalized residual offsets back to the count scale multiplicatively when a single spike expands the 26-week log-RevIN window, `Kulambo-TL` overshot rapidly declining post-peak counts. Bounded leaf outputs in `LightGBM` capped extrapolation. Outside the 2021 COVID lockdown regime, local QC ERA5 + IMERG covariates also recovered predictive lift for `LightGBM` (`28.08 -> 27.08`, `Cov80 68.8% -> 75.5%`, `PR-AUC 0.897 -> 0.920`) and `Ridge` (`28.79 -> 27.20`), which the locked weather-free `Kulambo-TL` configuration could not access. Associative `Input x Gradient` attribution (`q50, h = 1`, `n = 111` windows; strictly non-causal) confirms `log1p_cases` lags `1-3` dominate `Kulambo-TL`'s output sensitivity.

![Figure 1: February 2025 Outbreak Replay](figures/fig1_feb2025_outbreak_replay.svg)

### 5.4 Reporting-Delay Sensitivity (`d = 0, 1, 2` Weeks)

[`paper/tables/table2_reporting_delay.md`](tables/table2_reporting_delay.md) and [`paper/figures/fig2_reporting_delay_curves.svg`](figures/fig2_reporting_delay_curves.svg) confirm Hypothesis H4 monotonically across all models:

- **Cost of surveillance lag:** Moving from `d = 2` to `d = 0` saves **`10.82` WIS** for `LightGBM` (`37.90 -> 27.08`, `+39.9%` lag penalty), **`8.66` WIS** for `Ridge` (`35.86 -> 27.20`), **`14.19` WIS** for `Kulambo-TL` (`47.48 -> 33.29`), and **`7.75` WIS** for `Chronos-2` (`31.55 -> 23.81`). The `10.82` WIS gain from eliminating a 2-week reporting delay exceeds the `6.20` WIS difference between `LightGBM` and `Kulambo-TL` and dwarfs the `0.12` WIS gap between `LightGBM` and `Ridge` at `d = 0`.
- **Lag-induced crossover:** While `LightGBM` leads local models at `d = 0` (`27.08` vs. `27.20`), **`Ridge` overtakes `LightGBM`** at both `d = 1` (`31.70` vs. `32.72`) and `d = 2` (`35.86` vs. `37.90`), and outperforms `LightGBM` on `WIS(5-8)` at all three delays (`41.94 / 44.44 / 46.23` vs. `45.35 / 48.79 / 51.17`).

![Figure 2: Reporting-Delay Sensitivity Curves](figures/fig2_reporting_delay_curves.svg)

### 5.5 Phase 4 Deterministic vs. Open-Weights LLM Benchmarks

Phase 4 evaluated whether zero-shot open-weights LLMs justify serving complexity or QLoRA fine-tuning for two municipal workflow tasks: structured LGU bulletin extraction (`24` PII-free synthetic documents: `8` clean, `8` noisy/Taglish, `4` conflicting-period traps, `4` abstention/edge cases) and bilingual English/Tagalog situation briefing over the frozen `2025 W52` snapshot (`6` cases: `3` EN + `3` TL). Execution ran on Colab Pro `NVIDIA A100-SXM4-40GB` (`phase4_gguf_03`, `9.97 min`, `~1.60 CU` est., pending final confirmation from `322.12 CU`) via crash-isolated `llama-server` (`ggml-org/llama.cpp b13584`) after an earlier in-process BF16 load (`phase4_aborted_01`, `10.05 CU`) hit host RAM `SIGKILL` (`docs/COMPUTE_LEDGER.md`). Results appear in [`paper/tables/table4_phase4_llm_benchmark.md`](tables/table4_phase4_llm_benchmark.md):

- **Extraction:** `deterministic_regex_v1` achieved **`F1 = 0.9975`** and **`0.34 ms/doc`**, missing only Taglish `"ay umabot sa"` on `noisy_06`. `Muse-Glimmer-1.5-30B` (`UD-IQ4_XS`) reached **`1.0000` numeric exact match** (capturing `noisy_06`) but logged `9` schema/abstention drift entries across `6` documents (`F1 = 0.9596`, `3,644.97 ms/doc`, roughly `10,600x` slower).
- **Bilingual briefing and guardrail finding:** `deterministic_template_v1` achieved **`1.000` EN and `1.000` TL** pass rates at **`0.03 ms`**. Both LLMs scored `1.000` on numeric fidelity, date-cutoff disclosure, and causal guard, yet `Muse-Glimmer-1.5-30B` passed only `0.000` EN / `0.333` TL because it echoed the negated prompt term `"dosage"` inside a safety disclaimer, triggering the strict substring medical-safety blocklist. This exposes a real negation-blindness trade-off in naive blocklist verifiers. `Nanbeige4.3-3B` (`en`/`zh` text-only) collapsed on Tagalog as hypothesized (`0.333` language check, `0.000` overall pass, `20.43 s`). `Qwen4-35B-A3B` (`UD-IQ4_XS`) returned an isolated HTTP `500` under `llama.cpp b13584` without disrupting prior checkpoints.
- **Decision:** **Skip QLoRA.** Deterministic templates paired with automated 5-gate claim verification satisfy safety, bilingual reliability, latency, and zero-cost hosting requirements.

### 5.6 Zero-Backend Civic Deployment and Device Capability Gate

`Kulambo` runs statically on Cloudflare Pages ([https://kulambo.pages.dev](https://kulambo.pages.dev)) at **`PHP 0 / month`** with zero backend servers, zero external LLM API calls, and zero secrets (`docs/CLOUDFLARE_DEPLOY.md`). A client-side device capability assessor (`deviceCapability.ts`) routes visitors across three verified local inference tiers:
- **Lite tier (`Ridge@retrospective_zero`):** `33,237` bytes (`32.5 KB`), lag-resilient default for `Save-Data`, low-memory (`< 2 GB`), or slow connections (`maxAbsDiff = 4.98e-9` vs. Python).
- **Standard empirical winner (`LightGBM@retrospective_zero`):** pure TypeScript flat-tree engine (`3.91 MB` raw / `755.8 KB` gzipped bundle, `maxAbsDiff = 4.99e-9` vs. Python, `~0.31 ms` single-origin inference).
- **Research neural tier (`Kulambo-TL` ONNX opset-17, opt-in):** `749,204` bytes (`0.7145 MB`) model + lazy `onnxruntime-web/wasm` runtime (`14,848.85 kB` raw / `3,836.89 kB` gz, staying safely below Cloudflare Pages' `25 MiB` per-asset ceiling). Live Chromium in-browser `onnxruntime-web/wasm` execution parity was verified (`max_abs_diff = 1.07e-4`, `0.90-1.80 ms` latency, `PASS`) alongside Python `onnxruntime` CPU parity (`max_abs_diff <= 9.2e-5` across `5/5` seeds, `0.14-0.17 ms` median).

All tabs display a non-dismissible **Retrospective Archive** banner anchored to `valid_until = 2026-02-25` in `Asia/Manila`, a **non-causal observational Sensitivity Lab**, and a **Tab 6 RA 10173 PII blocker** that rejects PH mobile numbers, non-allowlisted emails, patient-linelist headers, and small-cell (`< 5`) disclosures locally in browser memory. Barangay maps hydrate strictly from a user-selected local JSON generated via `scripts/export_local_barangay_overlay.py`, keeping ODC-ODbL v1.0 tables out of public hosting.

---

## 6. Limitations, Threats to Validity, and Ethical Safeguards

1. **Retrospective backtest, not real-time operational proof:** Surveillance delay regimes (`d = 0, 1, 2`) simulate lag via input shifting on finalized `DC_QC` snapshots; they do not capture real-world intra-week revisions, retrospective case reclassification, or backfills.
2. **Small holdout episode count:** Over `2024-2025`, standard 5-year epidemic thresholds contain only `2` true episodes per horizon (`1` when `{2020, 2021}` are excluded). Discrete recall steps coarsely (`0.50` / `1.00`), making `PR-AUC` the smoother ranking summary. Under `{2020, 2021}`-excluded epidemic thresholds, no model reached `>= 2` weeks lead time due to the abrupt `2025 W07-W08` spike.
3. **Unresolved `Chronos-2` pre-training exposure:** Pre-training corpus dates for `amazon/chronos-2` relative to `2024-2025` OpenDengue/QC series remain unverifiable; raw scores must always display the contamination audit footnote.
4. **Missing meteorological gap and single-cell rainfall:** `Pressure_ERA5-Land` and `SH_ERA5-Land` are missing in `2025 WN 40-52` (handled via `FoldMedianImputer` with `null` preserved in browser payloads), and `RF_NASA` covers a single centroid cell (`FLAG_SINGLE_CELL_RF = 1`).
5. **Non-causal attribution and guidance:** `TreeSHAP`, `Input x Gradient`, and browser Sensitivity Lab perturbations reflect learned statistical associations, **not** causal effects of weather modification, fogging, or public-health interventions.
6. **Data privacy (RA 10173):** Tier 1 public aggregate data only are used in v1. Tier 2 QCESD individual linelists or small-cell (`< 5`) barangay records are strictly prohibited from public GitHub, Colab, Hugging Face, and Cloudflare Pages.

---

## 7. Conclusion and Phase II Roadmap

`Kulambo` demonstrates that disciplined evaluation protocols outperform model hype in municipal public health. Pre-registering a binding empirical-winner gate prevented deploying an underperforming transfer-learning neural net during a steep outbreak peak, surfaced `LightGBM@retrospective_zero` as the calibrated local winner (`27.08` WIS, `0.920` PR-AUC), uncovered `Ridge`'s advantage under `1-2` week reporting lag, and quantified a **`10.82` WIS** return on faster surveillance reporting pipelines. Pairing deterministic bilingual templates with automated 5-gate verification delivered safer, faster, zero-cost civic tooling than 3B-30B open-weights LLMs.

Phase II (`grants/bgb_phase2_proposal.md`, `grants/qcesd_policy_brief.md`) proposes a 12-month prospective shadow-mode pilot with QCESD across weekly 142-barangay aggregates under a formal RA 10173 Data Sharing Agreement and QCU Research Ethics Committee clearance, evaluating live revision dynamics and testing bounded/additive residual normalization to cure `Kulambo-TL`'s post-peak log-RevIN overshoot.

---

## References

1. Ansari, A. F., Shchur, O., Küken, J., et al. (2025). Chronos-2: Time Series Foundation Model. *arXiv preprint* `arXiv:2510.15821`.
2. Bracher, J., Ray, E. L., Gneiting, T., & Reich, N. G. (2021). Evaluating epidemic forecasts in an interval format. *PLOS Computational Biology*, 17(2), e1008618. `10.1371/journal.pcbi.1008618`.
3. Brittain, J., Mills, H., Judge, C., et al. (2026). Foundation models vs statistical, ML, and DL baselines for Brazilian dengue. *medRxiv preprint*, `10.64898/2026.11.05.26367335`.
4. Clarke, J., Lim, A., et al. (2024). A global dataset of publicly available dengue case count data (OpenDengue). *Scientific Data*, 11, 296. `10.1038/s41597-024-03120-7`; Figshare V1.4 `10.6084/m9.figshare.24259573`.
5. Colón-González, F. J., Bastos, L. S., Hofmann, B., et al. (2021). Probabilistic seasonal dengue forecasting in Vietnam. *PLOS Medicine*, `10.1371/journal.pmed.1003542`.
6. Eligado, R., Hasegawa, T., Hattori, K., & Nakamura, K. (2026). Hybrid DWT-SARMA-LSTM for weekly dengue forecasting in Quezon City. *PLOS Neglected Tropical Diseases*, 20(7), e0014444. `10.1371/journal.pntd.0014444`.
7. Kuo, A., Moukheiber, L., Cajas, S., et al. (2024). DengueNet: Spatiotemporal dengue forecasting from satellite imagery. *arXiv preprint* `arXiv:2401.11114`.
8. Lim, A., et al. (2026). OpenDengue gap-filled estimates. *Nature*, `10.1038/s41586-026-11419-1` (cited for context only; excluded from targets).
9. Pelitro, et al. (2026). Weekly Dengue Incidence Linked to Meteorological Variables (UPRI-NOAH v1.1.0). Zenodo `10.5281/zenodo.21978184` (internal `LICENSE`: Project NOAH ODC-ODbL v1.0).
10. Philippine Statistics Authority (PSA). (2024 POPCEN / PSGC 2Q 2026). Quezon City population (`3,084,270`, 142 barangays, `PSGC 1381300000`).
11. Senson, et al. (2026). Machine-learning models for near-term dengue prediction in Quezon City. *SciEnggJ*, 19(Suppl), 108-122. `10.54645/202619SupZDP-53`.
12. Shukla, A., Panja, M., Chakraborty, T., et al. (2026). TREA-Net: Node-invariant residual adaptation for cross-country dengue transfer. *arXiv preprint* `arXiv:2607.26854`.
13. Wu, T., Meyer, C., Clemente, L., et al. (2025). Global evaluation of ensemble short-term dengue forecasts. *PNAS*, `10.1073/pnas.2422335122`.
14. Zippenfenig, P. (2023). Open-Meteo.com Weather API. Zenodo `10.5281/zenodo.7970649`.
