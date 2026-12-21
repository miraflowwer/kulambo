# Kulambo

Open-source, probabilistic dengue forecasting and civic early-warning prototype for Quezon City, Philippines, backed by reproducible evaluation protocols and an optional compact transfer-learning model (`Kulambo-TL`).

> **Status:** Phase 0 (Evidence, Governance & Feasibility Gate) complete locally; Colab Pro compute pilot pending execution. No predictive performance claims are published prior to frozen-protocol evaluation.

## Why Kulambo Exists

This independent college project at Quezon City University evolves a solo Grade 12 Lagro High School STEM capstone on measles SVEIR compartmental modeling (93/100 adviser score) into a **new epidemiological problem**: weather-driven, multi-horizon dengue forecasting and surveillance workflow support for Quezon City. SVEIR compartmental modeling is retired entirely in favor of leakage-proof probabilistic machine learning evaluated under realistic reporting delays.

## Epidemiological Context (Matched Windows)

- Quezon City declared a dengue outbreak on **February 15, 2025** (QCESD).
- Matched-window QCESD/DOH figures: **8,729 cases** from Jan 1 to Oct 7, 2025 (+91% YoY; 30 deaths); **7,869 cases** from Jan 1 to Nov 19, 2026 vs. **10,743 cases** in the matched Jan 1 to Nov 19, 2025 period (-27% YoY).
- Population denominator: **3,084,270** residents across **142 barangays** (PSA 2024 POPCEN). All spatial summaries report both raw case counts and population-adjusted incidence per 100,000.

## Pre-Registered Hypotheses

1. **Transfer-Learning Lift (H1):** Multi-region PH + Southeast Asia pre-training of `Kulambo-TL` (`50K-450K` params) reduces holdout Horizon-Averaged Weighted Interval Score (WIS) by >= 5% (95% paired block-bootstrap CI excluding 0) vs. the exact same architecture trained on QC alone.
2. **Empirical Winner Rule (H2):** `Kulambo-TL` is deployed over simpler baselines (`LightGBM`, `XGBoost`, `SARIMA/Ridge`, `Seasonal Naive`, `Amazon Chronos-2`) only if it achieves >= 5% lower holdout WIS (CI excluding 0), 80% and 90% empirical coverage within +-6 pp, and no increase in epidemic false alarms/year. Otherwise, the empirical winner ships.
3. **Horizon Boundary (H3):** Lagged observed weather aids 1-4 week forecasts; skill degrades at 5-8 weeks when the biological lag expires.
4. **Reporting-Delay Gap (H4):** Adding 1- and 2-week surveillance reporting delays plus a 1-week ERA5 weather publication lag degrades WIS and warning lead time vs. zero-delay backtesting.

## Repository Layout

```text
data/manifests/sources.lock.json   Pinned upstream dataset DOIs, versions & checksums
docs/                              Target spec, evaluation protocol, licensing & governance
grants/                            CPDD/BGB (SP-3174) verification log & Phase II briefs
notebooks/                         Colab Pro pilot & reproducible experiment notebooks
paper/                             Literature matrix & technical whitepaper sources
scripts/                           Release hygiene scanner & RunManifest v1.0.0 validator
src/kulambo/                       Core Python package (data, models, copilot)
tests/                             Automated hygiene, leakage, calendar & metric tests
```

## Quick Verification (Phase 0)

```bash
python3 scripts/check_release_hygiene.py
python3 scripts/validate_artifacts.py --help
python3 -m unittest discover -s tests -q
```

## Privacy, Licensing & Scientific Integrity

- **PII isolation:** The original Grade 12 capstone PDF contains personal biographical details and is strictly gitignored and excluded from all public artifacts.
- **Public vs. restricted data:** v1 uses public aggregate data only. Restricted QCESD individual or small-cell records are prohibited from Colab, GitHub, and public endpoints.
- **Licensing:** Code is MIT; original prose/whitepaper under `docs/` and `paper/` is CC-BY-4.0. Upstream data terms are tracked in `docs/LICENSING_MATRIX.md`.
- **Non-causal framing:** Primary forecasters exclude intervention flags. Sensitivity controls are strictly observational, not causal efficacy claims.
