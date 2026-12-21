# Data Governance, Privacy & Integrity Policy

## 1. Two Strict Data Tiers

| Tier | Description | Allowed Environments | Forbidden Actions |
|---|---|---|---|
| **Tier 1: Public Aggregate Research (v1)** | Citywide/regional/national weekly aggregate counts, annual 142-barangay UPRI-NOAH totals, Open-Meteo reanalysis, PSA census aggregates | Local dev, Google Colab Pro, private/public GitHub (scripts & metrics), static web prototype | Mixing raw unverified totals silently; redistributing ODbL-encumbered merged CSVs without review |
| **Tier 2: Restricted LGU Data (Phase II)** | QCESD individual-level, linelist, or small-cell barangay records (< 5 cases/week) | Approved institutional storage under QCU-QCESD Data Sharing Agreement only | **Strictly prohibited** on Google Colab, public GitHub, Hugging Face, Vercel/Cloudflare, and third-party hosted LLM APIs |

Preconditions for any Tier 2 work:
1. Executed Data Sharing Agreement (DSA) or MOU between QCU and QCESD.
2. Research Ethics Committee clearance / waiver determination.
3. Philippine **Data Privacy Act of 2012 (RA 10173)** compliance review.
4. Small-cell suppression rules (suppressing counts `< 5` in any public output).

## 2. PII & Secret Isolation (Pre-Git Hard Gate)

- The original Grade 12 capstone PDF (`Simulation-Based-Evaluation-of-Measles-Vaccination-Using-the-SVEIR-Model-in-Quezon-City.pdf`) contains personal addresses, phone numbers, birthdates, and CVs (pp. 81-84). It is gitignored and must never enter Git history, notebooks, figures, or release bundles.
- Run `python3 scripts/check_release_hygiene.py` before every commit, release, or external push.
- Never commit `.env` files, API keys, Hugging Face tokens, Google Drive credentials, or service-account JSONs.

## 3. Source-of-Truth & Reconciliation Policy

- Weekly QC dengue counts and annual 142-barangay QC dengue totals from UPRI-NOAH (`10.5281/zenodo.21978184`) are **preserved verbatim**.
- Never rescale or overwrite weekly totals to force agreement with annual barangay sums. Document every delta in `docs/DATA_RECONCILIATION.md` (Phase 1).
- Distinguish `NaN` (missing/unreported) from `0` (confirmed zero cases). Mask rolling/lagged windows across structural gaps (including 2020-2021 regional gaps).

## 4. Provenance Columns Required for Forecasting Tables

Every harmonized time-series row must carry:
- `entity_id`, `admin_level`, `country_iso3`, `timezone`
- `calendar_system` (`upri_52block`, `pidsr_sun_sat`, `iso_mon_sun`, `monthly`)
- `raw_week_id`, `period_start`, `period_end`
- `observation_date`, `published_at`, `available_at`, `revision_id`
- `source_id`, `case_count` (nullable float), `quality_flag`

## 5. Manual Release Gate

- Notebooks never auto-push weights, datasets, or metrics to Hugging Face, GitHub, or deployment hosts.
- Every external publication (GitHub repo push, Hugging Face release, Vercel/Cloudflare deploy) requires explicit manual user approval after `check_release_hygiene.py` exits `0`.
