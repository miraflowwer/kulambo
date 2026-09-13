# AGENTS.md (repo)

## Mission

Dengue SEIR-QC is a reproducible, local-first dengue simulation engine.
The engine is the versioned product; agents are builders, not part of
the scientific system.

## Source of truth

- `docs/MODEL_SPEC.md` is the approved scientific specification (from
  `main`). Code follows it; when prose and code disagree, code behavior
  is fixed to match the spec, never the reverse.
- Parent planning files (`AGENTS.md`, `DESIGN.md`, `VALIDATION_PLAN.md`,
  `pr3-audit/`) stay out of git.

## Scientific rules

- Human states `S_h -> E_h -> I_h -> R_h`; mosquito states
  `S_m -> E_m -> I_m`.
- Reported cases are observations of transmission flow, not `I_h`.
- No unsourced production defaults. Episode fits record boundary
  conditions as analysis choices, never as biology.
- Never fit a single irreversible trajectory across 2010-2025 as immune
  history; use episode structure (MODEL_SPEC s42).
- Do not fit `beta_mh` and `beta_hm` as separate free parameters from
  incidence alone. Profile the product `beta_mh * beta_hm` and split it
  with a documented fixed ratio. Never claim the coefficients are
  separately identified.
- Diagnostics fix `rho` to named analysis scenarios (0.05 low-reporting
  sensitivity, 0.20 hospital biased) and never optimize it inside a
  diagnostic. The 0.05 scenario is sensitivity-only, not an
  expansion-factor-derived estimate.
- Climate temperature/rain shapes are provisional; evidence runs use
  neutral forcing. Coefficients are effective (no separate
  biting/abundance claims).
- Missing values stay missing; fail loudly on bad config or schema.

## Engineering rules

- Thin clients only: CLI, API, GUI share `interface.run_dict`; no
  duplicated science, no math in the browser.
- stdlib plus numpy and openpyxl. Deterministic paths reproducible;
  stochastic paths take explicit seeds.
- Tests with every behavior change; full suite must pass before commit.
- No em dashes in source, tests, docs, or scripts.
- Never commit `__pycache__`, secrets, or private audit material.
- Regenerate saved evidence with its script; never edit it by hand. The
  identifiability profile lives in
  `reference/qc_transmission_identifiability.json` and is produced by
  `scripts/profile_qc_transmission.py`; `docs/IDENTIFIABILITY.md`
  explains it.
