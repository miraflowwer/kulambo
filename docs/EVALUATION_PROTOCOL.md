# Pre-Registered Evaluation Protocol (`EVALUATION_PROTOCOL.md`)

Status: **Frozen Draft (Phase 0, 2026-12-21)** — locked via Git commit hash prior to Phase 1 model training. Any post-hoc deviation must be documented explicitly in a Deviations section.

## 1. Primary Metric: Weighted Interval Score (WIS)

Following Bracher et al. (2021, *PLOS Computational Biology*, `10.1371/journal.pcbi.1008618`), for central prediction intervals at levels `(1 - alpha_k)` with `K = 2` (`alpha_1 = 0.20` for `q10-q90`, `alpha_2 = 0.10` for `q05-q95`) and median `m = q50`:

- Interval Score:
  `IS_alpha(l, u; y) = (u - l) + (2/alpha)*(l - y)*I(y < l) + (2/alpha)*(y - u)*I(y > u)`
- Weighted Interval Score:
  `WIS = (1 / (K + 0.5)) * (0.5 * |y - m| + sum_{k=1..K} (alpha_k / 2) * IS_{alpha_k}(l_k, u_k; y))`
- **Primary decision score:** Horizon-averaged WIS over `h in {1, 2, 3, 4}` on identical `(forecast_origin, horizon)` pairs across all models.

## 2. Secondary Metrics

- **Pinball loss** at each quantile `q in {0.05, 0.10, 0.50, 0.90, 0.95}`.
- **Empirical coverage** of nominal **80%** (`q10-q90`) and **90%** (`q05-q95`) intervals, overall, by horizon, and on top-quartile high-incidence weeks.
- **Sharpness / mean interval width** (normalized by series mean where helpful).
- **Zero-safe point metrics** on `q50`: `MASE` (vs. 52-week Seasonal Naive), `WAPE`, `MAE`, `RMSE`. (`MAPE` is never used as a decision metric due to small/zero-count instability.)
- **Outbreak early-warning metrics (episode-level):**
  - Episode Recall, False Alarms per Year (with explicit cooldown window of 4 weeks), `PR-AUC`, and Median Lead Time (minimum useful lead time = `2` weeks prior to crossing the causal epidemic threshold).
  - Evaluates all historical threshold-crossing episodes in the split; Feb 2025 is an illustrative case study, never the sole proof.

## 3. Uncertainty & Statistical Testing

- **Seeds:** Minimum `5` random seeds per neural configuration (`3` only under documented compute fallback for non-primary ablations).
- **Paired comparisons:** Circular/moving **block bootstrap** (block length `L_boot = 8` weeks, `B = 10,000` resamples) on `(WIS_model - WIS_comparator)` matched by `(forecast_origin, horizon)`.
- **Point forecast complement:** Modified Diebold-Mariano test with Harvey-Leybourne-Newbold adjustment on `h = 1..4` errors.

## 4. Pre-Registered Empirical Winner Selection Gate

`Kulambo-TL` is selected for deployment in `Kulambo` over the best simpler baseline (`LightGBM`, `XGBoost`, `SARIMA/Ridge`, `Seasonal Naive`, or `Amazon Chronos-2`) **if and only if ALL three conditions hold on the single-shot holdout**:

1. **>= 5.0% relative reduction** in Horizon-Averaged WIS (`h = 1..4`) vs. the best simpler baseline, with **95% paired block-bootstrap CI strictly excluding 0**.
2. **Calibration bar:** Both **80% (`q10-q90`)** and **90% (`q05-q95`)** empirical coverage within **+-6 percentage points** of nominal (`74%-86%` and `84%-96%`, respectively).
3. **No worse false alarms:** Epidemic false alarms per year `<=` the best simpler baseline.

**Binding Rule:** If `Kulambo-TL` fails any criterion, the **best qualifying simpler baseline is deployed** in `Kulambo`, and negative/null results are published transparently.

## 5. Required Baselines & Controlled Ablations

- **Phase 1 Baselines:**
  1. `SeasonalNaive52` (empirical quantile residuals from past-only window)
  2. `SARIMA_ETS` / `Ridge_ElasticNet` (regularized linear lag model)
  3. `LightGBM` (5 quantile heads + TreeSHAP)
  4. `XGBoost` (5 quantile heads + TreeSHAP)
  5. `Amazon Chronos-2` (zero-shot and fine-tuned evaluated separately, with pre-training contamination note)
- **Phase 2 Neural Matrix:**
  1. Capacity ladder: `Tiny (~50K)`, `Small (~180K)`, `Base (~450K)` params
  2. Context length: `L in {16, 26, 52}` weeks
  3. Data vs. architecture isolation: `Kulambo-TL` (`QC-only`, `QC+PH17`, `PH+SEA -> QC fine-tune`) and `BiLSTM` (`QC-only`, `multi-region`)
  4. Weather ablation: with vs. without lagged meteorological covariates
  5. Secondary experimental intervention-aware flag (`published_at <= forecast_origin` only; never merged into primary winner comparison)

## 6. Anti-Leakage Certification

Before any score is entered into `RunManifest v1.0.0`, `tests/test_leakage_traps.py` must pass:
- Injecting `+10,000` synthetic cases into QC, NCR, and national rows after `forecast_origin` produces **bit-identical** features, scalers, and predictions.
- Scalers and imputers are fit strictly inside each training fold.
- Cross-source deduplication removes overlapping QC/NCR/PH rows across OpenDengue and UPRI-NOAH.
