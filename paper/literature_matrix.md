# Literature Review & Novelty Matrix

Verified on **2026-12-21** against primary publishers, DOIs, arXiv, Zenodo, and GitHub. Strictly separates **Peer-Reviewed Literature** from **Preprints, Datasets & Foundation Models**.

## A. Peer-Reviewed Literature & Preprints

| # | Citation | Venue & Year | Identifier | Setting & Target | Method | Calibration / Uncertainty | Reporting-Delay / Transfer Test | Key Gap Addressed by `Kulambo` |
|---|---|---|---|---|---|---|---|---|
| 1 | **Eligado, Hasegawa, Hattori & Nakamura** | *PLOS Neglected Tropical Diseases* 20(7): e0014444 (Jul 2026) | `10.1371/journal.pntd.0014444` | Quezon City weekly dengue (2012-2022) | Hybrid DWT-SARMA-LSTM (point forecast; MAPE 12.4% vs 25.8% DWT-SARMA) | Dynamic alarm/epidemic thresholds; point-error focus | Single-city, univariate; no multi-region transfer; verify DWT boundary causality | `Kulambo` adds causal probabilistic intervals (WIS), multi-region transfer, weather covariates, and reporting-delay sensitivity |
| 2 | **Senson, Tagulao, Velaque, Cruz, Villaganes, Mendoza, De Lara-Tuprio, Teng & Tolentino** | *SciEnggJ* 19(Suppl): 108-122 (May 2026) | `10.54645/202619SupZDP-53` | Quezon City near-term dengue (QCESD partnership) | ML models with epi, meteorological, environmental & socioeconomic features | Point accuracy & robustness focus | Closed/partnered QCESD data; single-city focus | `Kulambo` provides fully open reproducible public pipeline, PH+SEA transfer learning, WIS calibration, and static civic prototype |
| 3 | **Kuo, Moukheiber, Cajas et al. (`DengueNet`)** | IJCAI Workshop / arXiv (2023/2024) | `arXiv:2401.11114` | 5 Colombian municipalities (2016-2018) | Spatiotemporal satellite imagery CNN/RNN (`DengueNet`) | Point error focus | Different country & heavy imagery input | Motivates collision-free `Kulambo-TL` naming; tabular weather-reanalysis approach lowers LGU compute barrier |
| 4 | **Shukla, Panja, Chakraborty et al. (`TREA-Net`)** | arXiv preprint (Jul 2026) | `arXiv:2607.26854` | Colombia & Nicaragua -> Mexico & Malaysia (8-wk ahead) | Node-invariant residual adaptation atop neural backbones + ET-SIR | Conformal prediction intervals | Few-shot transfer (78-104 wk target) | Strong contemporary benchmark for transfer-learning framing; `Kulambo` tests pure-ML compact PH+SEA transfer vs strong tabular/FM baselines under reporting lag |
| 5 | **Wu, Meyer, Clemente et al.** | *PNAS* (Aug 2025) | `10.1073/pnas.2422335122` | >180 global locations incl. Malaysia, Thailand, Brazil, Colombia | Global evaluation of ensemble short-term dengue forecasts | Probabilistic ensemble scoring | Multi-country out-of-sample retrospective | Reinforces rigorous ensemble/baseline comparisons over single-model claims |
| 6 | **Brittain, Mills, Judge et al.** | medRxiv preprint (Nov 2026) | `10.64898/2026.11.05.26367335` | 5,570 Brazilian municipalities (monthly, 2020-2025) | Foundation models vs statistical/ML/DL (1, 3, 6, 12 mo) | Probabilistic forecasting | Long backtest across space | Justifies benchmarking `Amazon Chronos-2` explicitly on weekly city-level dengue |
| 7 | **Colón-González, Bastos, Hofmann et al.** | *PLOS Medicine* (Mar 2021) | `10.1371/journal.pmed.1003542` | Vietnam provinces (seasonal) | Probabilistic superensembles with climate forecasts | Probabilistic lead-time skill | Operational seasonal horizon | Demonstrates value of seasonal weather lead-time evaluation and uncertainty communication |
| 8 | **Liu & Cao** | *PMC* open-access (Feb 2026) | `PMC12913526` | Cross-regional multi-disease surveillance | Dynamic spatiotemporal GAT | Multi-disease focus | Cross-regional mobility | Context for compact vs over-parameterized spatial transfer models on small city counts |
| 9 | **Bracher, Ray, Gneiting & Reich** | *PLOS Computational Biology* 17(2): e1008618 (Feb 2021; corr. Oct 2022) | `10.1371/journal.pcbi.1008618` | Epidemic interval forecasting standard | Weighted Interval Score (WIS) proper scoring rule | Theoretical & empirical calibration standard | Horizon-matched scoring | Defines `Kulambo`'s pre-registered primary metric and interval-format contract |

## B. Primary Datasets & Foundation Models

| # | Resource | Publisher & Version | Identifier | License | Role in `Kulambo` |
|---|---|---|---|---|---|
| 10 | **Pelitro et al. — Weekly Dengue Incidence Linked to Meteorological Variables** | UPRI-NOAH, v1.1.0 (Aug 2026) | `10.5281/zenodo.21978184` | Zenodo `cc-by-4.0` (verify internal archive license for ODbL 1.0) | Primary QC weekly (2010-2025), 17 PH regions, 8 multi-setting series, annual 142-barangay totals |
| 11 | **Clarke et al. — OpenDengue Raw Database** | *Scientific Data* 11:296 (2024) + Figshare V1.4 (2026) | `10.1038/s41597-024-03120-7` / `10.6084/m9.figshare.24259573` | CC-BY-4.0 | SEA transfer pre-training corpus (raw reported counts only, deduplicated vs UPRI-NOAH) |
| 12 | **Lim et al. — OpenDengue Gap-Filled Estimates** | *Nature* (2026) + Zenodo v1.0.1 | `10.1038/s41586-026-11419-1` / `10.5281/zenodo.23973357` | Verify Zenodo record | Cited for context only; excluded from forecasting targets to avoid imputation leakage |
| 13 | **Ansari, Shchur, Küken et al. — Chronos-2** | arXiv preprint (Oct 2025) | `arXiv:2510.15821` | Apache-2.0 | Zero-shot & fine-tuned foundation-model baseline (120M params; covariate-informed) |
| 14 | **Zippenfenig — Open-Meteo Weather API** | Zenodo (2023) | `10.5281/zenodo.7970649` | CC-BY-4.0 (data) | ECMWF ERA5 historical reanalysis covariates & 1-week publication-lag sensitivity |

## C. Differentiated Novelty Summary for `Kulambo`

No verified prior study combines all five elements for Quezon City:
1. **Strict leak-free multi-source calendar & origin alignment** (52-block UPRI, PIDSR Sun-Sat, ISO, cross-source deduplication, future QC/NCR/PH embargo).
2. **Controlled PH + SEA transfer-learning factorial ablation** (`Kulambo-TL` 50K-450K params vs identical QC-only architecture, `BiLSTM`, GBDTs, `SARIMA/Ridge`, `Seasonal Naive`, and `Chronos-2`).
3. **Pre-registered proper probabilistic evaluation (`WIS`, 80%/90% coverage, PIDSR episode alerts, >=5% empirical-winner rule)** with full negative-result commitment.
4. **Explicit 0/1/2-week surveillance reporting-delay + 1-week ERA5 publication-lag sensitivity** and 1-4 wk vs 5-8 wk horizon boundary analysis.
5. **Deployable static civic prototype** with automatic stale-snapshot expiry, observational sensitivity framing, and PSA-normalized 142-barangay annual context.
