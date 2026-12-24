# Kulambo: Leakage-Proof Probabilistic Dengue Forecasting, Reporting-Delay Sensitivity, and Zero-Backend Civic Early Warning for Quezon City, Philippines

**Author:** Gabriel Ardee R. Laraño  
**Affiliation:** Quezon City University, Quezon City, Metro Manila, Philippines  
**License:** CC-BY-4.0 (manuscript and documentation); MIT (software)  
**Repository:** [https://github.com/miraflowwer/kulambo](https://github.com/miraflowwer/kulambo)  
**Live Prototype:** [https://kulambo.pages.dev](https://kulambo.pages.dev)  
**Protocol Commit (Holdout Freeze):** `377055b` (results archived in `3bad6bb`)

---

## Abstract

Municipal dengue early warning faces three recurring problems: retrospective leakage across reporting calendars, point forecasts scored as if surveillance arrived without delay, and tools that depend on paid servers or external language-model services that do not fit Philippine data-privacy rules. Kulambo studies these problems for Quezon City (PSGC 1381300000, population 3,084,270 across 142 barangays). It combines a pre-registered, single-shot retrospective benchmark on 2010-2025 weekly surveillance, a controlled multi-region transfer-learning ablation (Kulambo-TL), a test of 0, 1, and 2 week reporting delays, a comparison of deterministic and open-weights language-model workflows, and a static browser prototype.

Forecasts are scored with the weighted interval score (WIS), where lower is better. On the 2024-2025 holdout, with no reporting delay and averaged over 1 to 4 week horizons, LightGBM scored 27.08, Kulambo-TL scored 33.29, and the server-only Chronos-2 model scored 23.81. Kulambo-TL failed every criterion of the pre-registered selection gate, so LightGBM became the selected browser model. Chronos-2 had the lowest score but was not eligible for browser deployment, and its possible pre-training exposure to the holdout period could not be ruled out. LightGBM covered 75.5% and 85.3% of outcomes with its nominal 80% and 90% intervals. After the 2025 W08 peak of 622 cases, Kulambo-TL overshot: its two-week median for W10 was 616.25 against 321 observed cases, while the weather-free LightGBM replay series gave 348.41. With 1 and 2 week delays, Ridge (31.70 and 35.86) scored better than LightGBM (32.72 and 37.90), and removing a two-week delay improved LightGBM by 10.82 WIS. In a separate benchmark, deterministic extraction (F1 = 0.9975) and bilingual templates (100% verifier pass) were more reliable than the open-weights language models tested. Kulambo is a research prototype evaluated on archived data. It does not issue live warnings or estimate the effect of interventions.

**Keywords:** dengue forecasting, Quezon City, probabilistic scoring, weighted interval score, reporting delay, transfer learning, negative result, civic technology, data governance

---

## 1. Introduction

### 1.1 Local Context

Quezon City experiences recurring seasonal and epidemic dengue transmission across a population of 3,084,270 residents living in 142 barangays across six legislative districts (Philippine Statistics Authority 2024 POPCEN; barangay range from Bayanihan at 777 to Commonwealth at 215,035). On **February 15, 2025**, the Quezon City Epidemiology and Surveillance Division (QCESD) declared a dengue outbreak. Verified matched-window public surveillance figures contextualize the magnitude and inter-annual volatility of recent seasons:

- **Jan 1 to Oct 7, 2025:** 8,729 reported cases (+91% year-on-year; 30 deaths).
- **Jan 1 to Nov 19, 2026, against the same window in 2025:** 7,869 cases and 10,743 cases (-27% year-on-year).

Public-health utility depends less on minimizing historical point error than on providing calibrated uncertainty intervals (q05, q10, q50, q90, q95) before epidemic thresholds are crossed, quantifying how surveillance lag erodes lead time, and delivering concise English and Tagalog situation summaries without sending restricted local records to third-party servers.

Kulambo began with a student project. As a Grade 12 STEM student at Lagro High School, the author completed a solo capstone, *Simulation-Based Evaluation of Measles Vaccination Using the SVEIR Model in Quezon City*, which was nominated for Best Research. Kulambo keeps that project's purpose, using computation to help Quezon City prepare for infectious disease, and its solo authorship.

The disease and the method are new. The capstone simulated measles vaccination and did not test its results on data the model had not seen. This study asks a question that can be tested that way: how many dengue cases will be reported in the coming weeks, and how certain is that number? The flaws found in the capstone, and how this study addresses each one, are documented in `docs/GRADE12_AUDIT.md`.

### 1.2 Research Question and Objectives

This study asks: **which forecasting approach gives Quezon City the most reliable one to four week dengue forecast that can also run in a browser, and how much does reporting delay cost it?** The objectives are to:

1. build a leakage-tested weekly forecasting dataset for Quezon City with documented provenance and licensing;
2. test whether multi-region pre-training improves a compact neural model (Kulambo-TL) over simpler baselines under a selection rule fixed in advance;
3. measure how forecast quality changes with 1 and 2 week reporting delays;
4. compare deterministic and open-weights language-model workflows for bulletin extraction and English and Tagalog briefs; and
5. present the archived results in a static prototype that states its limits.

All splits, metrics, baselines, and selection criteria were frozen in Git before the 2024-2025 holdout was evaluated.

---

## 2. Related Work

Literature verification (`paper/literature_matrix.md`, checked 2026-12-21) separates **peer-reviewed publications** from **preprints, datasets, and foundation models**.

### 2.1 Peer-Reviewed Studies

- **Quezon City forecasting:** Eligado, Hasegawa, Hattori, and Nakamura (2026, *PLOS Neglected Tropical Diseases* 20(7): e0014444, [doi:10.1371/journal.pntd.0014444](https://doi.org/10.1371/journal.pntd.0014444)) modeled weekly Quezon City dengue (2012-2022) using a univariate hybrid DWT-SARMA-LSTM, reporting point-forecast MAPE of 12.4% vs. 25.8% for DWT-SARMA. Senson et al. (2026, *SciEnggJ* 19(Suppl): 108-122, [doi:10.54645/202619SupZDP-53](https://doi.org/10.54645/202619SupZDP-53)) partnered with QCESD to evaluate machine-learning models combining epidemiological, meteorological, environmental, and socioeconomic features on point accuracy. Kulambo adds a public, script-reproducible pipeline with proper probabilistic scoring (WIS), explicit reporting-delay regimes, multi-region transfer ablations, and a deployable static civic interface.
- **Global and regional probabilistic forecasting:** Bracher, Ray, Gneiting, and Reich (2021, *PLOS Computational Biology* 17(2): e1008618, [doi:10.1371/journal.pcbi.1008618](https://doi.org/10.1371/journal.pcbi.1008618)) established the Weighted Interval Score (WIS) as a proper scoring rule for epidemic interval evaluation. Colón-González et al. (2021, *PLOS Medicine*, [doi:10.1371/journal.pmed.1003542](https://doi.org/10.1371/journal.pmed.1003542)) demonstrated climate-informed seasonal probabilistic superensembles across Vietnamese provinces, and Wu et al. (2025, *PNAS*, [doi:10.1073/pnas.2422335122](https://doi.org/10.1073/pnas.2422335122)) evaluated short-term dengue ensemble forecasts across more than 180 global locations, reinforcing rigorous baseline comparisons over single-model claims.

### 2.2 Preprints, Datasets, and Foundation Models

- **Transfer learning and spatiotemporal architectures (preprints):** Shukla et al. (2026, TREA-Net, [arXiv:2607.26854](https://arxiv.org/abs/2607.26854)) studied few-shot transfer from Colombia and Nicaragua to Mexico and Malaysia at an 8-week horizon with conformal intervals. Kuo et al. (DengueNet, [arXiv:2401.11114](https://arxiv.org/abs/2401.11114)) used satellite imagery CNN/RNN models across five Colombian municipalities, motivating our collision-free Kulambo-TL naming and lower-compute tabular weather approach.
- **Time-series foundation models (preprints):** Brittain et al. (2026, medRxiv, [doi:10.64898/2026.11.05.26367335](https://doi.org/10.64898/2026.11.05.26367335)) benchmarked foundation models against statistical, ML, and deep-learning baselines across 5,570 Brazilian municipalities, motivating our inclusion of Amazon Chronos-2 (Ansari et al., 2025, [arXiv:2510.15821](https://arxiv.org/abs/2510.15821), ~120M params, Apache-2.0) alongside an explicit disclosure of possible pre-training contamination.
- **Surveillance and climate data:** Weekly and annual Quezon City surveillance comes from Pelitro et al. (2026, UPRI-NOAH v1.1.0, [doi:10.5281/zenodo.21978184](https://doi.org/10.5281/zenodo.21978184)), supplemented by raw reported counts from OpenDengue V1.4 (Clarke et al., 2024, *Scientific Data* 11:296, [doi:10.1038/s41597-024-03120-7](https://doi.org/10.1038/s41597-024-03120-7); Figshare [doi:10.6084/m9.figshare.24259573](https://doi.org/10.6084/m9.figshare.24259573)) and historical ERA5 reanalysis via Open-Meteo (Zippenfenig, 2023, [doi:10.5281/zenodo.7970649](https://doi.org/10.5281/zenodo.7970649)). Gap-filled OpenDengue estimates (Lim et al., 2026, *Nature*) are cited for context only and **strictly excluded from targets** to prevent imputation leakage.

---

## 3. Data Provenance, Reconciliation, and ODC-ODbL Governance

### 3.1 Verified Primary Archive and Calendar Alignment

All primary series derive from `dengue-environmental-dataset-main.zip` ([doi:10.5281/zenodo.21978184](https://doi.org/10.5281/zenodo.21978184), v1.1.0, 37,293,635 bytes, MD5 `1400691b6d9e7f9116a5619b26c96d50`, SHA-256 `f9f6f85e2d035f3dd0c3c1fb56ea41fb46f6ce7fe2f1ebb20808d6692a39a412`), paired with PSA `PSGC-2Q-2026-Publication-Datafile.csv` (PSGC 1381300000, 142 barangays, zero zero-population rows, exact sum 3,084,270).

Inspection of the internal README revealed a wording discrepancy between continuous 7-day blocks (with rare 53rd blocks folded into block 52) and ISO epidemiological weeks. Kulambo therefore tags every UPRI-NOAH row as `calendar_system = "upri_52block"`, never blindly joining on (year, week) with ISO or PIDSR Sun-Sat series, and masks structural gaps rather than imputing `NaN` as 0.

Key structural missingness verified in `docs/DATA_RECONCILIATION.md`:
- QC Data (832 rows, 2010-2025, 16 x 52 blocks): `DC_QC` has **`0 of 832` missing**; `Pressure_ERA5-Land` and `SH_ERA5-Land` have **`13 of 832` missing**, concentrated entirely in 2025 blocks 40-52 (`FLAG_PRESSURE_SH_GAP = 1`). PAGASA station columns carry `480-572 of 832` missing values and are excluded from the primary weather feature set.
- Regional Data (7,072 rows, 17 PH regions): 2020-2021 are completely absent across all regions (including NCR); lag builders mask across the 2019 to 2022 jump.
- Multi-Setting Data (3,216 rows, 8 settings): Brazil, Mexico, and Peru miss 2020; Colombia misses 2019-2020; Philippines misses 2021 and has partial 2022-2023; Singapore (520 rows) and Taiwan (468 rows) are complete.

### 3.2 Verbatim Annual Reconciliation (No Forced Rescaling)

Following `docs/DATA_GOVERNANCE.md`, weekly citywide counts (`DC_QC`) and annual 142-barangay rollups (`QC_YearlyData-Barangay(CSV).csv`) are preserved **verbatim** and never rescaled to force agreement. Across 15 of 16 years (including 2017, 2019, 2024, 2025 with zero missing barangays), the weekly sum falls below the annual barangay sum, consistent with late-reported or reclassified cases captured in annual rollups. Notable holdout-year deltas:
- 2024: weekly sum 8,576 vs. 142-barangay sum 9,437 (`142 / 0` missing; delta -861, -9.12%).
- 2025: weekly sum 11,107 vs. 142-barangay sum 11,548 (`142 / 0` missing; delta -441, -3.82%), aligning closely with QCESD's matched Jan 1-Nov 19, 2025 count of 10,743.
- 2014: the only year where weekly exceeds barangay (2,641 vs. 2,569, +72, +2.80%), matching the year with the highest missingness (12 blank barangay cells).

Weekly forecasting uses `DC_QC` exclusively; annual 142-barangay totals remain decoupled for descriptive per-100k historical mapping only.

### 3.3 License Conflict Resolution (ODC-ODbL v1.0)

Although Zenodo API metadata lists cc-by-4.0 for [doi:10.5281/zenodo.21978184](https://doi.org/10.5281/zenodo.21978184), direct inspection of the bundled archive LICENSE file (`docs/LICENSING_MATRIX.md`, 2026-12-21) confirmed the **Project NOAH Open Data License (ODC-ODbL v1.0)**, which carries share-alike terms on altered or derivative databases. Kulambo treats the stricter **ODC-ODbL v1.0** license as binding:
1. Raw archives and derived UPRI-NOAH tables (`data/raw/`, `data/interim/`, `data/processed/`) are strictly gitignored and never committed or bundled into `web/public/`.
2. The public repository distributes reproducible Python extraction scripts (`src/kulambo/data/`, `scripts/export_local_barangay_overlay.py`), aggregate metrics, and non-reconstructing forecast bundles under MIT / CC-BY-4.0.
3. Open-Meteo ERA5 weather attribution (Weather data by Open-Meteo.com plus Copernicus C3S note) and PSA 2024 POPCEN citations appear across the web prototype and documentation.

---

## 4. Methodology and Pre-Registered Hypotheses

### 4.1 Hypotheses (H1-H4)

1. **H1 (Transfer-Learning Lift):** Multi-region PH + Southeast Asia pre-training of Kulambo-TL (50K-450K params) reduces holdout WIS(1-4) by at least 5.0% (95% paired circular block-bootstrap CI excluding 0) relative to the identical architecture trained on Quezon City alone.
2. **H2 (Pre-Registered Selection Gate):** Kulambo-TL becomes the selected browser model **if and only if** it delivers (a) at least 5.0% lower WIS(1-4) than the best qualifying simpler baseline with 95% bootstrap CI strictly excluding 0, (b) nominal 80% and 90% coverage within ±6 percentage points (74%-86% and 84%-96%), and (c) epidemic false alarms per year no higher than that baseline. Otherwise, the best qualifying simpler baseline is deployed and the negative result is published.
3. **H3 (Horizon Boundary):** Lagged observed weather aids h = 1..4 week forecasts; skill degrades across h = 5..8 weeks once biological transmission lags expire.
4. **H4 (Reporting-Delay Penalty):** Introducing 1- and 2-week surveillance reporting lags (`d_surv in {1, 2}`) plus a 1-week ERA5 publication lag (`d_era5 = 1`) monotonically degrades WIS and warning lead time vs. zero-delay retrospective evaluation.

### 4.2 Causal Hygiene, Availability Regimes, and Splits

Chronological splits (`split_manifest.json`, SHA-256 `86135417a8742023e9a39ce52ce64ae531e7a384af53fb4430b46906ea2dc48d`) strictly separate:
- **Train:** 2010-2020 (QC) plus pre-origin non-overlapping PH/SEA windows.
- **Dev / Validation:** 2021-2023 (plus 2022-2023 post-COVID slice for regime diagnostics).
- **Final Holdout:** 2024-2025 (**single-shot only**, frozen at protocol commit `377055b`).

Every feature uses strictly causal `available_at <= forecast_origin` timestamps. Pre-training folds (`ph17_to_qc`: 16 non-NCR PH regions, 2,800 windows; `ph17_ms_to_qc`: 16 non-NCR PH regions + 7 non-PHL Multi-Setting countries, 4,129 windows) embargo `PH_REG_NCR`, `MS_PHILIPPINES/MS_PHL`, and any rows after 2020-12-31. Primary feature sets exclude all policy and outbreak-declaration indicators (`uses_policy_or_event_features = false`). Imputers (FoldMedianImputer) and scalers (FoldScaler) fit strictly inside each training fold, verified by leakage-trap unit tests injecting +10,000 synthetic future cases and confirming bit-identical outputs (`tests/test_leakage_traps.py`).

Four availability regimes isolate weather and lag effects: `retrospective_zero` (`d_surv = 0, d_era5 = 0`), `min_realistic` (`d_surv = 1, d_era5 = 1`), `conservative_lgu` (`d_surv = 2, d_era5 = 1`), and `no_weather` (`d_surv = 0, d_era5 = 0`, weather excluded).

### 4.3 Model Families and Scoring Rules

- **Baselines:** SeasonalNaive52 (empirical residual quantiles), ETS, RidgeQuantile (alpha = 10.0, 20 causal features), LightGBMQuantile (64 causal features, 5 quantile heads), XGBoostQuantile, BiLSTM (5-seed architecture control), and zero-shot Amazon Chronos-2 (~120M params, server-only).
- **Kulambo-TL:** Compact multi-horizon sequence model with reversible instance normalization (RevIN) in `log1p` count space, `<UNK>` entity-dropout embedding, attention pooling, and a non-crossing quantile head (`q05 <= q10 <= q50 <= q90 <= q95`). Five seeds (42, 101, 202, 303, 404) run per configuration, exported to ONNX opset-17.
- **Proper scoring and inference tests:** The primary metric is the horizon-averaged weighted interval score (WIS, K = 2 central intervals at 80% and 90%) over h = 1..4 (Bracher et al., 2021). WIS rewards intervals that are both narrow and correct, and lower values are better. Secondary metrics include WIS(5-8), empirical Cov80 / Cov90, zero-safe MASE and WAPE, and causal rolling 5-year PIDSR outbreak metrics (standard {Y-5..Y-1} and {2020, 2021}-excluded sensitivity; cooldown = 4 weeks, `min_useful_lead = 2` weeks). Uncertainty comparisons use paired circular block bootstrap (`L_boot = 8` weeks, B = 10,000 resamples) and Harvey-Leybourne-Newbold modified Diebold-Mariano (HLN-DM) tests.

---

## 5. Results

All tables and figures are generated from committed JSON artifacts by `scripts/generate_paper_assets.py`. Throughout this section, h is the forecast horizon in weeks and d is the reporting delay in weeks.

### 5.1 Phase 1 and Phase 2 Dev Ablations (2021-2023)

In Phase 1 dev (`phase1_dev_01`, Colab L4, 1.82 CU, `docs/PHASE1_DEV_FINDINGS.md`), Quezon City recorded zero weekly PIDSR epidemic-threshold exceedances across 2021-2023 under both standard and {2020, 2021}-excluded windows, pushing outbreak-recall discrimination to the untouched 2024-2025 holdout. During this low-incidence COVID-disrupted period, adding local weather hurt LightGBM (8.402 `no_weather` vs. 9.349 `retrospective_zero`), while zero-shot Chronos-2 led (6.450 WIS).

In Phase 2 dev (`phase2_dev_m3`, Apple M3 CPU, 0.00 CU, `docs/PHASE2_DEV_FINDINGS.md`), Stage 1 selected tier **small (~173K params)** and context **L = 26 weeks**. Stage 2 ran a 7-model, 5-seed factorial isolating transfer scope and meteorological channels (Table 3, Appendix A):

- **Negative meteorological transfer:** Adding 12-channel cross-region weather degraded Kulambo-TL seed-mean WIS(1-4) from 8.260 ± 0.464 (`qc_only`) to 8.923 ± 0.360 (`ph17_to_qc`) and 8.985 ± 0.415 (`ph17_ms_to_qc`), driven by heterogeneous rainfall sources (`RF_HDX` vs. `RF_NASA`), missing regional humidity, and cross-climate covariate shifts.
- **Positive dynamics-only transfer on dev:** Stripping weather channels reversed transfer to positive: `kulambo_tl_ph17_ms_to_qc_no_weather` (170,617 params) achieved seed-mean 7.158 ± 0.098 (ensemble 7.025, 57% lower cross-seed SD than `qc_only_no_weather` at 7.747 ± 0.229), significantly beating dev LightGBM (dWIS = -1.334 [-2.437, -0.359]) and SeasonalNaive52 (dWIS = -10.690 [-14.725, -7.374]). Kulambo-TL also beat parameter-matched BiLSTM in both `qc_only` and `ph17_ms_to_qc`.

### 5.2 Frozen Single-Shot 2024-2025 Holdout

The single-shot holdout ran locally on Apple M3 CPU (`holdout_2024_2025_m3`, 30.24 min, 0.00 CU, protocol `377055b`, archived in `3bad6bb`). Figure 1 compares all 11 entries with no reporting delay, and Table 2 (Appendix A) gives the full results. Two separate questions apply to each model: how well it scored, and whether it could be deployed in the browser. The lowest score alone does not decide deployment.

- **Selected browser model:** LightGBM with weather inputs (`lightgbm@retrospective_zero`) achieved WIS(1-4) = 27.08, WIS(5-8) = 45.35, Cov80 = 75.5%, Cov90 = 85.3%, MASE = 0.767, WAPE = 24.1%, and the highest standard 5-year epidemic PR-AUC = 0.920 (COVID-excl recall 1.000, FA/yr = 0.500). Both coverage bars satisfied the ±6 percentage point calibration requirement when averaged over h = 1..4. By horizon, coverage weakens: at h = 4 the intervals covered 69.2% and 80.8%, below the required ranges, and coverage over h = 5..8 was lower still.
- **Server-side foundation model (Chronos-2):** Zero-shot Chronos-2 achieved the lowest raw overall WIS (23.81, Cov80 = 79.8%, Cov90 = 88.5%, PR-AUC = 0.917), but carries two constraints: (1) its pre-training corpus cutoff cannot be verified as zero-exposure to 2024-2025 Quezon City / OpenDengue data, and (2) its ~120M parameter server footprint excludes browser-only deployment.
- **Negative result for Kulambo-TL:** Despite leading Phase 2 development, Kulambo-TL (33.29 WIS, Cov80 = 66.8%, Cov90 = 82.2%, Std FA/yr = 1.000) failed **every criterion** of the pre-registered selection gate against the selected LightGBM configuration (-22.91% relative reduction vs. +5.0% required; paired circular block-bootstrap dWIS = +6.06 [-2.17, +16.12]). The interval includes zero, so the size of the gap remains uncertain. Kulambo-TL still beat the parameter-matched BiLSTM (35.80, dWIS = -2.58 [-5.51, -0.09]) and SeasonalNaive52 (63.72, dWIS = -30.81 [-54.24, -9.38]).
- **Horizon boundary (H3):** Every leading model degraded substantially from h = 1..4 to h = 5..8 (LightGBM: 27.08 to 45.35, +67.5%; Ridge: 27.20 to 41.94, +54.2%; Kulambo-TL: 33.29 to 57.92, +74.0%), consistent with dengue's biological transmission horizon.

![Horizontal bars of holdout WIS. LightGBM with weather scores 27.08, Kulambo-TL 33.29, and server-only Chronos-2 23.81.](figures/fig3_holdout_wis_comparison.svg)

**Figure 1.** Weighted interval score (WIS) on the 2024-2025 holdout with no reporting delay, averaged over 1 to 4 week horizons. Lower is better. Models are grouped by whether they can run in the browser. An asterisk marks Chronos-2, whose pre-training exposure to the holdout period could not be verified.

### 5.3 Outbreak Replay After the Peak (2025 W08-W12)

Figure 2 traces 2025 W01-W14 with forecasts made two weeks ahead (h = 2). The LightGBM series archived in this replay is the weather-free configuration (`lightgbm@no_weather`), not the selected configuration with weather inputs. The February 15, 2025 marker is display-only context and no model uses it (`uses_policy_or_event_features = false`).

Following the 2025 W08 surge peak of 622 cases, Kulambo-TL propagated multiplicative overshoot across all horizons conditioned on W08: W09 h = 1 predicted 597.20 (actual 427), W10 h = 2 q50 = 616.25 (actual 321, vs. LightGBM = 348.41), W11 h = 3 = 636.43 (actual 271), and W12 h = 4 = 682.40 (actual 246). Because `expm1(mu + sigma * z_hat)` maps normalized residual offsets back to the count scale multiplicatively when a single spike expands the 26-week log-RevIN window, Kulambo-TL overshot rapidly declining post-peak counts. Bounded leaf outputs in LightGBM capped extrapolation. Outside the 2021 COVID lockdown regime, local QC ERA5 + IMERG covariates also recovered predictive lift for LightGBM (28.08 to 27.08, Cov80 68.8% to 75.5%, PR-AUC 0.897 to 0.920) and Ridge (28.79 to 27.20), which the locked weather-free Kulambo-TL configuration could not access. Associative Input x Gradient attribution (q50, h = 1, n = 111 windows; strictly non-causal) confirms `log1p_cases` lags 1-3 dominate Kulambo-TL's output sensitivity.

![Observed weekly cases and two-week-ahead median forecasts, 2025 W01 to W14. In W10, 321 cases were observed; LightGBM forecast 348.41 and Kulambo-TL 616.25.](figures/fig1_feb2025_outbreak_replay.svg)

**Figure 2.** Observed weekly dengue cases and two-week-ahead median forecasts with 80% prediction intervals, 2025 W01-W14. W10 is shaded for comparison.

### 5.4 Reporting-Delay Sensitivity (d = 0, 1, 2 Weeks)

Table 1 and Figure 3 support Hypothesis H4 for WIS: every model scored worse with each added week of delay.

- **Cost of surveillance lag:** Moving from d = 2 to d = 0 saves 10.82 WIS for LightGBM (37.90 to 27.08, +39.9% lag penalty), 8.66 WIS for Ridge (35.86 to 27.20), 14.19 WIS for Kulambo-TL (47.48 to 33.29), and 7.75 WIS for Chronos-2 (31.55 to 23.81). The 10.82 WIS gain from eliminating a 2-week reporting delay exceeds the 6.20 WIS difference between LightGBM and Kulambo-TL and the 0.12 WIS gap between LightGBM and Ridge at d = 0.
- **Lag-induced crossover:** While LightGBM leads local models at d = 0 (27.08 vs. 27.20), Ridge overtakes LightGBM at both d = 1 (31.70 vs. 32.72) and d = 2 (35.86 vs. 37.90), and outperforms LightGBM on WIS(5-8) at all three delays (41.94 / 44.44 / 46.23 vs. 45.35 / 48.79 / 51.17).

**Table 1.** WIS by reporting delay on the 2024-2025 holdout, averaged over 1 to 4 week horizons. [Reporting-delay table](tables/table2_reporting_delay.md)

![WIS rises with reporting delay for every model. LightGBM goes from 27.08 to 37.90 and Ridge from 27.20 to 35.86.](figures/fig2_reporting_delay_curves.svg)

**Figure 3.** WIS by reporting delay for five models on the 2024-2025 holdout. Lower is better. Values at the right are for a two-week delay. An asterisk marks Chronos-2, as in Figure 1.

### 5.5 Deterministic and Open-Weights Language-Model Benchmarks

Phase 4 evaluated whether zero-shot open-weights LLMs justify serving complexity or QLoRA fine-tuning for two municipal workflow tasks: structured LGU bulletin extraction (24 PII-free synthetic documents: 8 clean, 8 noisy/Taglish, 4 conflicting-period traps, 4 abstention/edge cases) and bilingual English/Tagalog situation briefing over the frozen 2025 W52 snapshot (6 cases: 3 EN + 3 TL). Execution ran on Colab Pro NVIDIA A100-SXM4-40GB (`phase4_gguf_03`, 9.97 min, ~1.60 CU est., pending final confirmation from 322.12 CU) via crash-isolated llama-server (`ggml-org/llama.cpp b13584`) after an earlier in-process BF16 load (`phase4_aborted_01`, 10.05 CU) hit host RAM SIGKILL (`docs/COMPUTE_LEDGER.md`). Table 4 (Appendix A) gives the results:

- **Extraction:** `deterministic_regex_v1` achieved F1 = 0.9975 and 0.34 ms/doc, missing only Taglish "ay umabot sa" on `noisy_06`. Muse-Glimmer-1.5-30B (`UD-IQ4_XS`) reached 1.0000 numeric exact match (capturing `noisy_06`) but logged 9 schema/abstention drift entries across 6 documents (F1 = 0.9596, 3,644.97 ms/doc, roughly 10,600x slower).
- **Bilingual briefing and guardrail finding:** `deterministic_template_v1` achieved 1.000 EN and 1.000 TL pass rates at 0.03 ms. Both LLMs scored 1.000 on numeric fidelity, date-cutoff disclosure, and causal guard, yet Muse-Glimmer-1.5-30B passed only 0.000 EN / 0.333 TL because it echoed the negated prompt term "dosage" inside a safety disclaimer, triggering the strict substring medical-safety blocklist. This shows a limit of simple blocklist checks, which do not recognize negation. Nanbeige4.3-3B (en/zh text-only) collapsed on Tagalog as hypothesized (0.333 language check, 0.000 overall pass, 20.43 s). Qwen4-35B-A3B (`UD-IQ4_XS`) returned an isolated HTTP 500 under llama.cpp b13584 without disrupting prior checkpoints.
- **Decision:** **Skip QLoRA.** Deterministic templates paired with automated 5-gate claim verification satisfy safety, bilingual reliability, latency, and zero-cost hosting requirements.

### 5.6 Browser Deployment and Its Limits

Kulambo runs statically on Cloudflare Pages ([https://kulambo.pages.dev](https://kulambo.pages.dev)) at PHP 0 / month with zero backend servers, zero external LLM API calls, and zero secrets (`docs/CLOUDFLARE_DEPLOY.md`). A client-side device capability assessor (`deviceCapability.ts`) routes visitors across three verified local inference tiers:
- **Lite tier (`Ridge@retrospective_zero`):** 33,237 bytes (32.5 KB), lag-resilient default for Save-Data, low-memory (< 2 GB), or slow connections (maxAbsDiff = 4.98e-9 vs. Python).
- **Standard tier, the selected browser model (`LightGBM@retrospective_zero`):** pure TypeScript flat-tree engine (3.91 MB raw / 755.8 KB gzipped bundle, maxAbsDiff = 4.99e-9 vs. Python, ~0.31 ms single-origin inference).
- **Research neural tier (Kulambo-TL ONNX opset-17, opt-in):** 749,204 bytes (0.7145 MB) model + lazy `onnxruntime-web/wasm` runtime (14,848.85 kB raw / 3,836.89 kB gz, staying safely below Cloudflare Pages' 25 MiB per-asset ceiling). Live Chromium in-browser `onnxruntime-web/wasm` execution parity was verified (`max_abs_diff = 1.07e-4`, 0.90-1.80 ms latency, PASS) alongside Python onnxruntime CPU parity (`max_abs_diff <= 9.2e-5` across 5/5 seeds, 0.14-0.17 ms median).

Every view displays a non-dismissible **Retrospective Archive** notice anchored to `valid_until = 2026-02-25` in `Asia/Manila`, a Sensitivity Lab labeled as observational rather than causal, and a bulletin screen in the LGU Brief view that rejects PH mobile numbers, non-allowlisted emails, patient-linelist headers, and small-cell (< 5) disclosures locally in browser memory. Barangay maps hydrate strictly from a user-selected local JSON generated via `scripts/export_local_barangay_overlay.py`, keeping ODC-ODbL v1.0 tables out of public hosting.

---

## 6. Limitations, Threats to Validity, and Ethical Safeguards

1. **Retrospective backtest, not real-time operational proof:** Surveillance delay regimes (d = 0, 1, 2) simulate lag via input shifting on finalized `DC_QC` snapshots; they do not capture real-world intra-week revisions, retrospective case reclassification, or backfills.
2. **Small holdout episode count:** Over 2024-2025, standard 5-year epidemic thresholds contain only 2 true episodes per horizon (1 when {2020, 2021} are excluded). Discrete recall steps coarsely (0.50 / 1.00), making PR-AUC the smoother ranking summary. Under {2020, 2021}-excluded epidemic thresholds, no model reached at least 2 weeks lead time due to the abrupt 2025 W07-W08 spike.
3. **Intervals too narrow at high counts:** Average coverage hides a weakness during surges. Over the quarter of 1-4 week forecasts with the highest observed counts, 80% intervals contained the observed value only 30.8% of the time for the selected LightGBM configuration, 32.7% for Kulambo-TL, and 53.8% for Chronos-2. The ranges should not be read as an upper limit on cases.
4. **Unresolved Chronos-2 pre-training exposure:** Pre-training corpus dates for `amazon/chronos-2` relative to 2024-2025 OpenDengue/QC series remain unverifiable; raw scores must always display the contamination audit footnote.
5. **Missing meteorological gap and single-cell rainfall:** `Pressure_ERA5-Land` and `SH_ERA5-Land` are missing in 2025 WN 40-52 (handled via FoldMedianImputer with `null` preserved in browser payloads), and `RF_NASA` covers a single centroid cell (`FLAG_SINGLE_CELL_RF = 1`).
6. **Non-causal attribution and guidance:** TreeSHAP, Input x Gradient, and browser Sensitivity Lab perturbations reflect learned statistical associations, **not** causal effects of weather modification, fogging, or public-health interventions.
7. **Data privacy (RA 10173):** Tier 1 public aggregate data only are used in v1. Tier 2 QCESD individual linelists or small-cell (< 5) barangay records are strictly prohibited from public GitHub, Colab, Hugging Face, and Cloudflare Pages.

---

## 7. Conclusions and Recommendations

### 7.1 Conclusions

On the frozen 2024-2025 holdout, LightGBM with weather inputs was the best-scoring model that could run in the browser (27.08 WIS, 0.920 PR-AUC). The transfer-learning model developed for this study, Kulambo-TL, scored 33.29 and failed its pre-registered selection gate, so it was not deployed as the default. Chronos-2 scored 23.81 but could not run in the browser and carries an unresolved question about pre-training exposure. Fixing the rule before seeing the holdout is what kept a promising development result from being shipped on the strength of 2021-2023 alone.

Reporting delay mattered more than most model choices. A two-week delay cost LightGBM 10.82 WIS, and Ridge scored better than LightGBM at both 1 and 2 week delays. For briefs and bulletin extraction, deterministic templates with automated claim checks were faster and more reliable than the 3B-30B open-weights models tested.

These conclusions rest on one city, two holdout years, and very few outbreak episodes. They describe archived forecasts and do not establish operational value.

### 7.2 Recommendations

1. **Shorten reporting lag before changing models.** The delay results suggest that faster surveillance data would improve forecasts more than swapping between the leading local models.
2. **Match the model to the delay.** Where data arrive one or two weeks late, Ridge should be evaluated alongside LightGBM.
3. **Show uncertainty and archive status with every forecast.** Interval coverage weakened at longer horizons, so point estimates should not be read alone.
4. **Test prospectively before any operational use.** A shadow-mode study with live data revisions would need a Data Sharing Agreement under RA 10173 and research ethics clearance. A proposal for such a study is in `grants/bgb_phase2_proposal.md`.
5. **Revisit the normalization in Kulambo-TL.** Bounded or additive residual scaling should be tested against the overshoot seen after 2025 W08.

---

## References

1. Ansari, A. F., Shchur, O., Küken, J., Auer, A., Han, B., Mercado, P., et al. (2025). Chronos-2: From univariate to universal forecasting. *arXiv preprint*. [arXiv:2510.15821](https://arxiv.org/abs/2510.15821)
2. Bracher, J., Ray, E. L., Gneiting, T., & Reich, N. G. (2021). Evaluating epidemic forecasts in an interval format. *PLOS Computational Biology*, 17(2), e1008618. [doi:10.1371/journal.pcbi.1008618](https://doi.org/10.1371/journal.pcbi.1008618)
3. Brittain, J.-S., Mills, C., Judge, C., Bastos, L. S., Freitas, L. P., Carvalho, L. M., et al. (2026). Foundation models capture human and environmental context to improve dengue forecasting. *medRxiv preprint*. [doi:10.64898/2026.11.05.26367335](https://doi.org/10.64898/2026.11.05.26367335)
4. Clarke, J., Lim, A., Gupte, P., Pigott, D. M., van Panhuis, W. G., & Brady, O. J. (2024). A global dataset of publicly available dengue case count data. *Scientific Data*, 11, 296. [doi:10.1038/s41597-024-03120-7](https://doi.org/10.1038/s41597-024-03120-7). Data V1.4: [doi:10.6084/m9.figshare.24259573](https://doi.org/10.6084/m9.figshare.24259573)
5. Colón-González, F. J., Soares Bastos, L., Hofmann, B., Hopkin, A., Harpham, Q., Crocker, T., et al. (2021). Probabilistic seasonal dengue forecasting in Vietnam: A modelling study using superensembles. *PLOS Medicine*, 18(3), e1003542. [doi:10.1371/journal.pmed.1003542](https://doi.org/10.1371/journal.pmed.1003542)
6. Eligado, A. A., Hasegawa, T., Hattori, Y., & Nakamura, K. (2026). Advancing outbreak detection: Hybridizing machine learning with wavelets for weekly dengue case forecasting. *PLOS Neglected Tropical Diseases*, 20(7), e0014444. [doi:10.1371/journal.pntd.0014444](https://doi.org/10.1371/journal.pntd.0014444)
7. Kuo, K.-T., Moukheiber, D., Cajas Ordonez, S., Restrepo, D., Paddo, A. R., Chen, T.-Y., et al. (2024). DengueNet: Dengue prediction using spatiotemporal satellite imagery for resource-limited countries. *arXiv preprint*. [arXiv:2401.11114](https://arxiv.org/abs/2401.11114)
8. Lim, A., Joshi, K., Lakshminarayanan, P., Susong, K. M., Clarke, J., Poongavanan, J., et al. (2026). Rapid global growth and intensification of dengue since 1990. *Nature*. [doi:10.1038/s41586-026-11419-1](https://doi.org/10.1038/s41586-026-11419-1)
9. Pelitro, K. J., Matavia, T. O., Soriano, K., Garcia, G. M., Manzano, J. F., Bilbao, K., et al. (2026). *Weekly dengue incidence linked to meteorological variables at city, regional, and multi-setting scales* (v1.1.0) [Data set]. Zenodo. [doi:10.5281/zenodo.21978184](https://doi.org/10.5281/zenodo.21978184). The bundled license is ODC-ODbL v1.0.
10. Philippine Statistics Authority. (2026). *Philippine Standard Geographic Code, second quarter 2026* [Data set], with 2024 Census of Population counts for Quezon City (PSGC 1381300000).
11. Senson, A. N., Tagulao, R. M. V., Velaque, F. I., Cruz, R., Villaganes, W., Jr., Mendoza, J., et al. (2026). Using machine learning models for near-term forecasting of dengue cases in Quezon City, Philippines. *SciEnggJ*, 19(Supplement), 108-122. [doi:10.54645/202619SupZDP-53](https://doi.org/10.54645/202619SupZDP-53)
12. Shukla, I., Panja, M., Chakraborty, T., & Hens, C. (2026). TREA-Net: A transferable residual epidemiological adaptation network for dengue incidence forecasting. *arXiv preprint*. [arXiv:2607.26854](https://arxiv.org/abs/2607.26854)
13. Wu, S., Meyer, A. G., Clemente, L., Stolerman, L. M., Lu, F., Majumder, A., et al. (2025). Ensemble approaches for short-term dengue fever forecasts: A global evaluation study. *Proceedings of the National Academy of Sciences*, 122(33), e2422335122. [doi:10.1073/pnas.2422335122](https://doi.org/10.1073/pnas.2422335122)
14. Zippenfenig, P. (2023). *Open-Meteo.com Weather API* [Software]. Zenodo. [doi:10.5281/zenodo.7970649](https://doi.org/10.5281/zenodo.7970649)

---

## Appendix A. Full Comparison Tables

Table 2 gives the holdout results behind Figure 1, Table 3 the development-period ablation described in Section 5.1, and Table 4 the language-model benchmarks described in Section 5.5.

The column labels are:

- **WIS (1-4) and WIS (5-8):** weighted interval score averaged over the near and far horizons. Lower is better.
- **Cov80 and Cov90:** share of observed weeks that fell inside the 80% and 90% prediction intervals. Values near 80% and 90% are better.
- **MASE and WAPE:** median-forecast error, relative to a 52-week seasonal naive forecast and to total cases. Lower is better.
- **PR-AUC, recall, and FA/yr:** precision-recall area, share of epidemic episodes detected, and false alarms per year.
- **Browser deployable:** whether the model can run in the static prototype. This is separate from its score.

**Table 2.** Full 2024-2025 holdout results with no reporting delay for all 11 model entries. [Holdout results table](tables/table1_holdout_leaderboard.md)

**Table 3.** Transfer-learning and weather ablation on the 2021-2023 development period. [Transfer ablation table](tables/table3_phase2_transfer_ablation.md)

**Table 4.** Deterministic and open-weights language-model benchmarks for extraction and briefing. [Language-model benchmark table](tables/table4_phase4_llm_benchmark.md)

## Appendix B. Reproducibility Details

- **Protocol:** `docs/EVALUATION_PROTOCOL.md`, frozen at commit `377055b`. Holdout artifacts were archived at commit `3bad6bb`.
- **Holdout run:** `holdout_2024_2025_20261221T212739Z`, on an Apple M3 CPU with 16 GB of memory, 30.24 minutes, seeds 42, 101, 202, 303, and 404.
- **Split manifest SHA-256:** `86135417a8742023e9a39ce52ce64ae531e7a384af53fb4430b46906ea2dc48d`
- **Source archive SHA-256:** `f9f6f85e2d035f3dd0c3c1fb56ea41fb46f6ce7fe2f1ebb20808d6692a39a412`
- **Tables and figures:** `python3 scripts/generate_paper_assets.py`
- **Asset checks:** `python3 -m unittest discover -s tests -p test_paper_assets.py -q`
- **This document:** `python3 scripts/build_paper_pdf.py`, with tool versions and fonts listed in `paper/README.md`

Raw and derived barangay tables are not distributed because of their ODC-ODbL v1.0 terms. The scripts in `src/kulambo/data/` rebuild them from the source archive.
