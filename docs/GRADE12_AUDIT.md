# Methodological Post-Mortem: From Grade 12 Measles SVEIR Capstone to `Kulambo`

This document records an honest, zero-PII methodological audit explaining why the author's earlier Grade 12 STEM research capstone was retired and redesigned from scratch as `Kulambo`. No personal biographical details, contact information, addresses, birthdates, or CVs from the original academic PDF are reproduced here; that PDF remains strictly gitignored and excluded from all public artifacts.

---

## What the Earlier Capstone Got Right

The original Grade 12 STEM research capstone at Lagro High School (`Simulation-Based Evaluation of Measles Vaccination Using the SVEIR Model in Quezon City`; Best Research nominee, `93/100` adviser score) got two foundational things right:
1. **Civic motivation:** Focusing quantitative computing work on infectious-disease risk for Quezon City residents rather than toy textbook datasets.
2. **Solo execution discipline:** Carrying a mathematical modeling project independently from problem formulation through manuscript defense as a senior high school student.

However, applying research-grade epidemiological and machine-learning standards exposed **six concrete methodological flaws** that could not be patched incrementally. Rather than polish a flawed compartmental simulation, `Kulambo` retired it entirely.

---

## Six Methodological Flaws Retired and How `Kulambo` Fixed Them

| # | Flaw in Grade 12 Measles SVEIR v1 | Why It Failed Scientific / Operational Standards | How `Kulambo` Fixes It |
|---:|---|---|---|
| **1** | **Single-disease compartmental SVEIR framing** | Measles vaccination dynamics do not transfer to vector-borne dengue, which depends on climate lags, serotype shifts, urban mosquito ecology, and incomplete surveillance reporting. | Retired SVEIR entirely; pivoted to multi-horizon probabilistic dengue forecasting grounded in verified Quezon City surveillance (`UPRI-NOAH v1.1.0`, `2010-2025`) and recent matched QCESD windows. |
| **2** | **Uncalibrated point outputs** | Deterministic ODE curves output a single trajectory without quantified uncertainty bounds, giving health officers no measure of tail risk or probability of crossing epidemic thresholds. | Emits 5 non-crossing quantiles (`q05 <= q10 <= q50 <= q90 <= q95`), nominal `80%` and `90%` intervals, and causal PIDSR Alert/Epidemic exceedance probabilities. |
| **3** | **One validation period and no reporting-lag realism** | The capstone checked its fit against one later outbreak period. A single check without repeated forecast dates, or one that assumes instantaneous case counts, can overstate real-world accuracy and hide severe sensitivity to surveillance lag. | Enforces expanding-window chronological splits (`train 2010-2020`, `dev 2021-2023`, frozen single-shot holdout `2024-2025`), explicit `available_at <= forecast_origin` gating, leakage-trap tests (`+10,000` future injection), and `d in {0, 1, 2}` reporting-delay regimes. |
| **4** | **Missing proper scoring rules & winner discipline** | Point-error metrics (`MAPE` or visual curve fit) break on low/zero counts and allow post-hoc cherry-picking of favored models. | Evaluates with Weighted Interval Score (`WIS`, Bracher et al. 2021), zero-safe `MASE`/`WAPE`, paired circular block bootstrap (`L_boot = 8`, `B = 10,000`), HLN-DM tests, and a **binding empirical-winner gate** that rejected our own `Kulambo-TL` (`33.29` WIS) when `LightGBM` (`27.08`) beat it on holdout. |
| **5** | **Non-reproducible manual workflow** | Static PDF writeups and unpinned scripts prevent independent verification, license auditing, or exact regeneration of tables and figures. | Pins upstream DOIs and SHA-256 checksums (`data/manifests/sources.lock.json`), separates `upri_52block` vs. PIDSR/ISO calendars, automates `RunManifest v1.0.0` validation, regenerates `paper/tables/` and `paper/figures/` deterministically via `scripts/generate_paper_assets.py`, and verifies `83` Python + `16` TypeScript tests. |
| **6** | **Privacy, licensing, and archival hygiene gaps** | Academic appendices often bundle personal biographical sheets/CVs and copy upstream datasets without auditing internal database licenses. | Isolates the Grade 12 PDF in `.gitignore`, runs automated release-hygiene regex scanning (`scripts/check_release_hygiene.py`), enforces script-only `ODC-ODbL v1.0` compliance for UPRI-NOAH data, and embeds an in-browser RA 10173 PII blocker in `web/`. |

---

## Key Takeaway

Honest progression in applied science means being willing to discard your own earlier model when stronger evidence standards demand it. `Kulambo` applies that same rule to itself today: publishing the negative result on `Kulambo-TL` after the frozen `2024-2025` holdout and skipping QLoRA after Phase 4 benchmarks confirmed deterministic templates were safer and cheaper.
