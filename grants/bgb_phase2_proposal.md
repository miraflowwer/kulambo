# Phase II Research Proposal: Betty Go-Belmonte Research Grants Program (City Ordinance No. SP-3174, S-2023)

**Project Title:** *Kulambo Phase II: Twelve-Month Prospective Shadow-Mode Validation of Probabilistic Dengue Early Warning and Reporting-Lag Reduction Across 142 Quezon City Barangays*  
**Principal Proponent:** Gabriel Ardee R. Laraño, Quezon City University (QCU)  
**Target Administering Office:** City Planning and Development Department (CPDD), LGU-Academe Secretariat (Quezon City eServices)  
**Legal Basis:** Quezon City Ordinance No. SP-3174, S-2023  
**Preliminary Open Prototype & Code:** [https://kulambo.pages.dev](https://kulambo.pages.dev) | [https://github.com/miraflowwer/kulambo](https://github.com/miraflowwer/kulambo)

> **Draft Status:** Prepared against official Quezon City Government program pages verified `2026-12-21` (`grants/cpdd_qcu_verification_log.md`). Confirm next intake cycle dates, QCU faculty endorsement, and open CPDD items (Section 7) before formal submission via `https://bit.ly/BGBforms`.

---

## Executive Summary

Quezon City declared a dengue outbreak on February 15, 2025, after recording `1,769` cases from January 1 to February 14, nearly 200% more than a year earlier ([Quezon City Government](https://quezoncity.gov.ph/quezon-city-declares-outbreak-amid-rise-of-dengue-cases/)). In Phase I (completed open-source baseline at zero grant cost), `Kulambo` built a leakage-proof probabilistic forecasting benchmark across `2010-2025` Quezon City surveillance and deployed a zero-backend static civic web prototype hosted at `PHP 0 / month`. Its headline policy result is actionable immediately: **reducing surveillance reporting lag from `2` weeks to `0` weeks improves forecast accuracy by `10.82` Weighted Interval Score (WIS) points** (`LightGBM`: `37.90 -> 27.08`), delivering larger gains than switching model families.

Phase II proposes a **12-month prospective, shadow-mode validation** alongside the Quezon City Epidemiology and Surveillance Division (QCESD), moving from retrospective citywide backtesting to live weekly revision tracking across `142` aggregated barangays under a formal **RA 10173 Data Sharing Agreement (DSA)** and **QCU Research Ethics Committee** clearance. Phase II operates strictly in advisory shadow mode: zero clinical directives, zero patient-level records on public cloud systems, and transparent bilingual (English and Tagalog) situation briefs verified deterministically at `100%` numeric and medical-safety compliance.

---

## 1. Significance and Relevance (CPDD Criterion 1)

1. **Direct alignment with QC public-health priorities:** Dengue affects all six legislative districts (`3,084,270` residents, PSA 2024 POPCEN), with wide burden differences across barangays (population range `777` in Bayanihan to `215,035` in Commonwealth). Decision-makers need both citywide probabilistic forecasts and population-adjusted (per 100,000) barangay context.
2. **Quantified return on reporting speed:** Phase I single-shot `2024-2025` holdout results show a `2`-week surveillance delay erodes `LightGBM` WIS by `+10.82` (`+39.9%`) and shifts the optimal local model from `LightGBM` (`d = 0`: `27.08` vs. `Ridge` `27.20`) to `Ridge` (`d = 1`: `31.70` vs. `32.72`; `d = 2`: `35.86` vs. `37.90`). Quantifying live weekly backfills during Phase II helps QCESD prioritize reporting-pipeline bottlenecks with empirical evidence.
3. **Zero recurring hosting burden:** The static Cloudflare Pages architecture runs client-side without paid cloud servers or per-token LLM API bills, lowering adoption barriers for resource-constrained local health units.

---

## 2. Originality and Local Adaptability (CPDD Criterion 2)

1. **Honest empirical-winner deployment:** Rather than forcing a complex neural architecture after holdout failure, Phase I's binding gate selected `LightGBM@retrospective_zero` (`WIS = 27.08`, `Cov80 = 75.5%`, `Cov90 = 85.3%`, epidemic `PR-AUC = 0.920`) over our own transfer-learning network `Kulambo-TL` (`33.29`, affected by post-peak log-RevIN overshoot).
2. **Bilingual, verified, privacy-first workflow tooling:** Phase I benchmarked open-weights LLMs (`Nanbeige4.3-3B`, `Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`) on Colab A100 against deterministic regex/template baselines. Deterministic bilingual EN/TL templates passed `100%` of numeric, cutoff, causal, medical-safety, and language checks in `0.03 ms` at `PHP 0`, whereas both tested LLMs failed medical-safety substring checks (`0.000-0.333`).
3. **Designed for low-bandwidth barangay access:** Automatic device capability detection serves a `32.5 KB` `Ridge` model on `Save-Data` / low-memory devices, `LightGBM` (`755.8 KB` gz) by default, and opt-in `Kulambo-TL` ONNX WebAssembly (`732 KB` model) for research comparison.
4. **Adaptable template for other QC/Philippine LGUs:** Strict `upri_52block` vs. PIDSR Sun-Sat calendar alignment, small-cell (`< 5`) suppression, and script-reproducible ODC-ODbL v1.0 compliance make the workflow portable to neighboring Metro Manila cities.

---

## 3. Technical Merit and Methodology (CPDD Criterion 3)

### 3.1 Phase I Preliminary Proof (Frozen at Commit `377055b`)
- **Single-shot `2024-2025` holdout:** `LightGBM@retrospective_zero` (`WIS 27.08`, `Cov80 75.5%`, `Cov90 85.3%`, `PR-AUC 0.920`); `Ridge@retrospective_zero` (`d = 0/1/2`: `27.20 / 31.70 / 35.86`); `Kulambo-TL` (`33.29`, beating parameter-matched `BiLSTM` `35.80`, `dWIS = -2.58 [-5.51, -0.09]`, and `SeasonalNaive52` `63.72`).
- **Leakage & hygiene assurance:** `83` Python unit tests, `16` TypeScript Vitest tests (exact browser parity `maxAbsDiff < 5e-9` for `LightGBM` and `Ridge`), automated release-hygiene scanning, and `RunManifest v1.0.0` schema verification.
- **Data-governance boundary:** All weekly-vs-barangay deltas (`2024`: `-861`; `2025`: `-441`) are preserved verbatim. Annual barangay overlays remain strictly decoupled from weekly forecasting.

### 3.2 Phase II Prospective Shadow-Mode Protocol (12 Months)
1. **Formal intake & clearance (Months 1-2):** Execute QCU-QCESD Data Sharing Agreement (DSA), obtain QCU Research Ethics Committee review/exemption, lock PIDSR Sun-Sat calendar mapping, and define encrypted local-only storage rules for Tier 2 aggregate data (zero Tier 2 uploads to Colab, GitHub, Hugging Face, or Cloudflare).
2. **Shadow-mode weekly pipeline (Months 3-10, 35+ consecutive morbidity weeks):**
   - Record every weekly snapshot (`raw_week_id`, `published_at`, `available_at`, `revision_id`) to measure empirical QC backfill curves rather than simulated delays.
   - Generate side-by-side 1-4 week probabilistic forecasts (`LightGBM`, `Ridge`, `SeasonalNaive52`, plus experimental bounded-residual `Kulambo-TL v2` tested offline to eliminate post-peak log-RevIN overshoot).
   - Compare weekly `DC_QC` lag-adjusted forecasts against actual finalized QCESD tallies using WIS, nominal `80%`/`90%` coverage, PIDSR episode recall/false alarms per year, and paired block bootstrap.
   - Gather structured qualitative usability feedback from `6-10` QCESD surveillance officers on bilingual EN/TL situation briefs and small-cell suppression clarity (zero patient records collected).
3. **Evaluation, synthesis & dissemination (Months 11-12):** Publish finalized Phase II prospective validation report, submit peer-reviewed manuscript (with QC Government acknowledgment and shared publication rights per SP-3174), and deliver an operational handover workshop and SOP binder to QCESD.

### 3.3 Privacy and Ethical Safeguards (RA 10173)
- Strict aggregate-only request: weekly `142`-barangay **counts**, never patient names, addresses, birthdates, PhilHealth IDs, or individual linelists.
- Public outputs apply small-cell suppression (`< 5` cases masked).
- Non-causal framing throughout: forecasts and sensitivity sliders never prescribe clinical treatments or claim causal efficacy of fogging or vector-control interventions.

---

## 4. Feasibility of Implementation (CPDD Criterion 4)

### 4.1 12-Month Milestone Timeline

| Quarter | Months | Key Deliverable | Verification Gate |
|---|---|---|---|
| **Q1** | M1-M3 | QCU Ethics clearance, QCU-QCESD DSA, PIDSR Sun-Sat calibration harness, encrypted local storage setup | Signed DSA & Ethics letter |
| **Q2** | M4-M6 | Live shadow-mode Weeks `1-13` + first semi-annual progress report & liquidation | CPDD Semi-Annual Report #1 + ORs |
| **Q3** | M7-M9 | Live shadow-mode Weeks `14-26` + QCESD usability walkthrough + `Kulambo-TL v2` bounded-residual test | Mid-year WIS & backfill audit |
| **Q4** | M10-M12 | Shadow-mode completion (Weeks `27-35+`), final report, peer-reviewed draft, QCESD workshop, final liquidation | CPDD Final Output & Acceptance |

### 4.2 Itemized Budget (Strictly Within SP-3174 Caps)

Aligned with Ordinance No. SP-3174, S-2023 caps (**Cash Research Grant <= PHP 100,000.00**; **three allowances <= PHP 20,000.00 each**). **Zero** ineligible items (no office rent/utilities, no staff salaries/wages/honoraria, no personal laptops/devices, no unrelated international travel, no unrelated printing).

| Budget Category | SP-3174 Cap (PHP) | Proposed Allocation (PHP) | Allowable Line Items |
|---|---:|---:|---|
| **Cash Research Grant** | 100,000.00 | **92,000.00** | (a) Dedicated external encrypted backup SSDs & archive media for local-only Tier 2 aggregate storage: `18,000`; (b) Field validation logistics, workshop venue/supplies & usability session kits for QCESD officers: `32,000`; (c) Open-access journal APC / local conference registration & peer-review submission fees: `28,000`; (d) Statistical/GIS software license renewals & small-cell auditing consumables (non-personal-device): `14,000` |
| **Allowance A: Books & Instructional Materials** | 20,000.00 | **18,000.00** | Reference texts in infectious-disease forecasting, biostatistics, Bayesian/probabilistic evaluation, and RA 10173 data privacy compliance |
| **Allowance B: Health, Insurance & Transportation** | 20,000.00 | **18,000.00** | Local Quezon City transit between QCU, QCESD, CPDD, and barangay health center consultation visits; proponent research insurance |
| **Allowance C: Printing, Reproduction & Dissemination** | 20,000.00 | **19,000.00** | Bound Phase II final reports, laminated EN/TL QCESD Operations SOP cards, stakeholder briefing handouts, and colloquium posters |
| **Total Proposed Budget** | **160,000.00 max** | **147,000.00** | All disbursements backed by official receipts (ORs) and liquidated twice yearly |

---

## 5. Competence of Research Proponent(s) (CPDD Criterion 5)

**Gabriel Ardee R. Laraño** (Principal Proponent, Quezon City University) designed, implemented, audited, and published the complete Phase I `Kulambo` pipeline independently:
- Engineered leak-free chronological backtesting, multi-source calendar reconciliation (`upri_52block` vs. PIDSR/ISO), `ODC-ODbL v1.0` compliance verification, and automated release-hygiene tooling (`83` Python unit tests).
- Executed GPU compute experiments (`NVIDIA L4` and `A100-SXM4-40GB`) strictly within budget (`~15.6 CU` spent across Phases 0-4 out of `336.08 CU`, `Phase 1-2` core completed at `1.82 CU`).
- Built and deployed the zero-backend React + TypeScript + ONNX WebAssembly civic prototype (`16` Vitest tests, `< 5e-9` numerical parity against Python) live at `https://kulambo.pages.dev`.
- Previously completed a Grade 12 STEM research capstone on measles SVEIR modeling at Lagro High School (Best Research nominee, `93/100` adviser score), honestly documented and methodologically upgraded in `docs/GRADE12_AUDIT.md`.

*Faculty Co-Adviser / Endorsing Unit:* Pending confirmation from QCU College of Computer Studies (CCS) / Research Office prior to submission.

---

## 6. IP Ownership, Publication Rights, and Liquidation Schedule

- **Intellectual Property:** Pursuant to City Ordinance No. SP-3174, S-2023, intellectual property remains with the **Principal Proponent**.
- **Shared Publication Rights:** Publication rights are **shared** between the Principal Proponent and the Quezon City Government. All whitepapers, preprints, policy briefs, and presentations will formally acknowledge the Quezon City Government and CPDD. Compatibility between existing MIT/CC-BY-4.0 Phase I releases and SP-3174 shared publication rights will be confirmed with CPDD / QCU Legal before grant execution.
- **Semi-Annual Reporting & Liquidation:** Progress reports and official-receipt financial liquidations will be submitted **twice per year** (Month 6 and Month 12), respecting tranche withholding pending final CPDD output acceptance.

---

## 7. Pre-Submission Document & CPDD Verification Checklist

**Required Attachments (via `https://bit.ly/BGBforms` & QC eServices):**
- [ ] Verified QCitizen ID
- [ ] Government-issued ID and current Proof of Enrollment (QCU)
- [ ] Updated Curriculum Vitae (kept off public Git) and finalized Research Proposal
- [ ] Endorsement letter from QCU Department Chair / Unit Head / Research Committee Head
- [ ] QCU Research Ethics Committee review/clearance (or exempt determination)

**Open Items to Confirm Before Submission (from `grants/cpdd_qcu_verification_log.md`):**
1. Next BGB intake cycle date and submission deadline after Batch 1 (July 2026).
2. Confirm eligibility of open-source Phase I (`Kulambo`) as preliminary proof for a **new entrant** Phase II proposal.
3. Confirm MIT / CC-BY-4.0 Phase I compatibility with SP-3174 shared publication rights.
4. Confirm QCU Ethics Board expedited/exempt vs. full review path for weekly aggregate 142-barangay counts.
5. Secure QCU faculty adviser endorsement (plus parallel non-monetary QCU-QCESD MOU fallback pathway).
