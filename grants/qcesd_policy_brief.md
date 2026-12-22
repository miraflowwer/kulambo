# Executive Policy Brief: Faster Dengue Reporting Delivers Larger Gains Than Switching Forecast Models

**To:** Leadership and Surveillance Team, Quezon City Epidemiology and Surveillance Division (QCESD)  
**From:** Gabriel Ardee R. Laraño, Quezon City University (`Kulambo` Open Research Project)  
**Live Prototype:** [https://kulambo.pages.dev](https://kulambo.pages.dev) | **Code & Reproducibility:** [https://github.com/miraflowwer/kulambo](https://github.com/miraflowwer/kulambo)  
**Date:** December 2026 | **Page 1 of 2**

---

## Headline Finding

**Cutting dengue surveillance reporting lag from 2 weeks to 0 weeks improves Quezon City forecast accuracy by `10.82` Weighted Interval Score (WIS) points (`37.90 -> 27.08`, a `28.5%` error reduction)** in our frozen `2024-2025` single-shot evaluation. That gain is larger than the accuracy difference between switching from a statistical linear model to gradient-boosted trees or deep transfer learning.

For local public-health operations, **accelerating how quickly weekly case counts clear reporting pipelines yields more early-warning value than buying heavier AI hardware or swapping model architectures.**

| Operational Scenario (`2024-2025` Holdout) | `Ridge` (weather) WIS | `LightGBM` (weather) WIS | `Kulambo-TL` (neural) WIS | Operational Takeaway |
|---|---:|---:|---:|---|
| **`d = 0` weeks** (immediate data) | 27.20 | **27.08** | 33.29 | `LightGBM` wins marginally (`+0.12` over `Ridge`) |
| **`d = 1` week** (minimum realistic lag) | **31.70** | 32.72 | 39.60 | **`Ridge` overtakes `LightGBM`** |
| **`d = 2` weeks** (conservative LGU lag) | **35.86** | 37.90 | 47.48 | **`Ridge` overtakes `LightGBM` by `2.04` WIS** |
| **Lag Penalty (`d=2 - d=0`)** | `+8.66` | **`+10.82`** | `+14.19` | Reporting speed dominates model swaps |

*Lower WIS is better. Full `2024-2025` holdout scores generated from `artifacts/holdout_2024_2025/holdout_scorecard.json` (protocol commit `377055b`).*

---

## Local Epidemiological Stakes

Quezon City serves **`3,084,270` residents across `142` barangays** (PSA 2024 POPCEN). Recent verified QCESD matched-window surveillance highlights why calibrated, lag-aware early warning matters:
- **February 15, 2025 outbreak declaration:** weekly cases peaked at `622` in `2025 W08` (UPRI-NOAH v1.1.0 `DC_QC`).
- **Jan 1 to Oct 7, 2025:** `8,729` cases (`+91%` YoY; `30` deaths).
- **Jan 1 to Nov 19, 2026 vs. matched 2025:** `7,869` cases vs. `10,743` cases (`-27%` YoY).

During fast rises, decision-makers need probabilistic intervals (`80%` and `90%` bands) and exceedance probabilities against Quezon City's own rolling 5-year PIDSR Alert (`mean + 1 SD`) and Epidemic (`mean + 2 SD`) thresholds, paired with transparent disclosure of COVID-era (`2020-2021`) baseline distortion.

---

## What `Kulambo` Offers Today (Zero Cost, Zero Server Dependency)

[`https://kulambo.pages.dev`](https://kulambo.pages.dev) is a working, zero-backend civic prototype hosted at **`PHP 0 / month`** on Cloudflare Pages. No database, GPU server, or external AI API is required to inspect or run it:

1. **Honest model selection:** When our own neural transfer model (`Kulambo-TL`) overshot post-peak counts after the `2025 W08` spike (`616.25` vs. `321` actual in `W10`), our pre-registered rule rejected it and shipped the better-calibrated **`LightGBM@retrospective_zero`** (`Cov80 = 75.5%`, `Cov90 = 85.3%`, epidemic `PR-AUC = 0.920`).
2. **Low-bandwidth automatic tiering:** Phones on `Save-Data` or low memory automatically run a `32.5 KB` lag-resilient `Ridge` engine; standard laptops/phones run `LightGBM` (`755.8 KB` gz) in `< 1 ms`.
3. **Bilingual EN/TL verified situation briefs:** Plain-language English and Tagalog situation summaries pass **100%** of automated numeric, date-cutoff, non-causal, medical-safety, and language checks in `0.03 ms`. Tested 3B-30B open-weights LLMs failed medical-safety substring checks (`0%-33%`) and ran `> 300,000x` slower, so we deliberately excluded LLMs from live civic briefings.
4. **Built-in RA 10173 privacy guard:** A client-side PII blocker intercepts Philippine mobile numbers, non-allowlisted emails, patient-linelist column headers, and small-cell (`< 5`) barangay disclosures strictly inside browser memory before any parsing occurs. Zero data leaves the user's device.

---

**Page 2 of 2**

## Why Model Forecasts Are Not Operational Magic (Honest Boundaries)

- **Retrospective, not yet live:** Phase I evaluates finalized `2010-2025` UPRI-NOAH v1.1.0 weekly data with simulated `0/1/2`-week lags. Real-world intra-week revisions and delayed barangay reporting require prospective shadow-mode tracking.
- **No causal intervention claims:** Sensitivity sliders and feature-importance plots show historical statistical associations only. They **do not** claim that fogging, rainfall shifts, or policy declarations reduce cases by a fixed percentage.
- **No patient-level data:** Public dashboards and GitHub contain zero individual records, zero raw UPRI-NOAH ODC-ODbL v1.0 tables, and zero small-cell (`< 5`) counts. Annual 142-barangay maps hydrate strictly from a local file selected inside the user's browser and report both raw counts and PSA-normalized incidence per `100,000`.
- **Automatic archive expiry:** Every screen displays a non-dismissible **Retrospective Archive** banner whenever snapshot freshness (`valid_until = 2026-02-25`) expires, preventing stale forecasts from being mistaken for live alerts.

---

## Practical Policy Recommendations

1. **Prioritize weekly reporting turnaround alongside analytics:** Shortening QCESD reporting-to-dashboard latency from `14` days toward `< 7` days recovers up to `5.18-10.82` WIS points (`LightGBM`: `37.90 -> 32.72 -> 27.08`) using existing data pipelines.
2. **Match model choice to current lag:** While lag exceeds `7` days, keep regularized linear forecasts (`Ridge`) running alongside `LightGBM` because `Ridge` handles delayed inputs more smoothly (`31.70` vs. `32.72` at `d = 1`; `35.86` vs. `37.90` at `d = 2`).
3. **Require automated verification before adopting generative AI:** Do not connect third-party or unverified LLM APIs directly to LGU health advisories. Keep deterministic, human-reviewed English/Tagalog templates backed by numeric and referral-safety checks.

---

## 3-Step Phase II Shadow-Mode Partnership Ask

This is a **low-friction, advisory-only** 12-month academic collaboration (aligned with a planned Quezon City University Betty Go-Belmonte Research Grant proposal under Ordinance No. SP-3174, S-2023):

| Step | Action | QCESD Effort | Governance Gate |
|---|---|---|---|
| **1. Governance First** | Designate a QCESD point person to review a QCU-endorsed **Data Sharing Agreement (DSA)** for **weekly aggregate `142`-barangay counts only** (zero patient names, zero addresses, zero linelists). | 1 review meeting | QCU Research Ethics Committee clearance + RA 10173 compliance |
| **2. 12-Month Shadow Mode** | Provide weekly timestamped aggregate updates so `Kulambo` logs live backfill curves and evaluates forecasts silently **beside** existing QCESD workflows (zero clinical mandate). | Existing weekly aggregate sheet | Stored strictly on encrypted local institutional media (never public cloud) |
| **3. Joint Review & Handover** | Quarterly `30`-minute review of lag costs, bilingual briefing usability, and final public summary acknowledging Quezon City Government. | ~2 hours/year | Human-in-the-loop review; shared publication rights per SP-3174 |

---

*Data & Licensing Attribution: Primary historical counts reproduced via script from UPRI-NOAH v1.1.0 (`10.5281/zenodo.21978184`, internal Project NOAH ODC-ODbL v1.0). Population denominators from PSA 2024 POPCEN / PSGC 2Q 2026 (`3,084,270`). Weather reanalysis by Open-Meteo.com (Copernicus C3S / ERA5). Software released under MIT; policy brief and documentation under CC-BY-4.0.*
