# Changelog

## v1.0.0 - 2026-09-13

Initial engine import: deterministic SEIR-SEI core, QC data loader,
observation model, climate forcing, calibration, validation metrics,
uncertainty bands, scenario runner, CLI/API/GUI, baseline fixture.
Engine version 0.2.0; app version 1.0.0.

### PR #3 review fixes

Corrections against the PR #3 audit, all verified by the test suite:

- Solver now raises NumericalError on invalid grids instead of returning
  negative states; the audit repro config fails loudly (B-002)
- openpyxl declared as a runtime dependency (B-001)
- Observation and Poisson scoring consolidated in observe.py; exact
  zero-mean deviance, no epsilon floor (M-001)
- Scenario and intervention payloads reject unknown keys; params:null
  raises instead of disconnecting (M-002)
- Peak-timing errors reported on the source week axis (M-003)
- ScenarioResult carries daily trajectories plus the effective scenario
  config; GUI covers load/run/pin/compare/download (B-004)
- Climate factor bounds live in one contract used by drivers and
  scenarios; temperature/rain shapes marked provisional (B-005)
- QC episode fits saved under reference/qc_episodes_fit.json with
  holdout and seed/OAT/baseline robustness (B-003)
- Audit script gains --check verify mode with platform-neutral newlines (M-004)

### PR #3 follow-up review

Second correction round; regression tests in tests/test_v12_followup.py
plus the node rendered-GUI check (tests/gui_render_check.js, wired via
tests/test_v11_gui_render.py):

- A/B compare renders on one shared value scale and one shared week
  axis with labelled numeric ticks; shorter runs no longer stretch full
  width (F1)
- Non-list beta_mult raises ValueError; malformed climate over HTTP
  returns structured 400 instead of disconnecting (F2)
- Scenario duration capped at the core 3650-day maximum before any
  allocation or looping (F3)
- Daily trajectories record post-intervention boundary states, so
  susceptible-removal events appear at their actual week; no separate
  pre-event event record is exported (F8)
- Episode fit protocol completed: all-seed holdout, train/holdout rank
  stability, residual diagnostics, search-history identifiability
  correlations, boundary-hit flags, full OAT plus fixed-rate and
  vector/abundance sensitivity; per-episode and overall verdicts (F4)
- GUI workflows completed: config save/open, QC observed overlay,
  cancel with elapsed/running state, stale-clear on failure, synthetic
  badge (F5)
- Checksums hash newline-normalized text sources; binary sources hash
  raw; --check verifies CRLF-robust (F6)
- ClimateDriver carries source/missing_policy metadata with
  to_dict/from_dict roundtrip; scenario climate records driver meta;
  results carry their own engine_version; requirements.lock is the full
  transitive closure (F7)
- The public climate adapter now preserves driver metadata in serialized
  effective scenarios (R1)
- Text checksum normalization carries a boundary CR across streaming chunks,
  and the boundary case has a regression test (R2)
- Observed-workbook caching is keyed by canonical path and current content
  hash, with distinct-source, source-change, and missing-source coverage (R3)
- QC fit artifacts report subcritical-transmission trajectory diagnostics;
  the explanation no longer attributes holdout decay to susceptible-pool
  depletion, and the validation gate remains FAIL (R4)
- The GUI can align observed QC weeks to a selected calendar start and
  disables competing run controls while a request is active

### PR #3 parameterization review

Evidence pass over the episode fit configuration; engine equations unchanged:

- sigma_h corrected from 0.5 to 0.2 per day (5.0 d infection to
  infectiousness, proxy for Chan and Johansson mean IIP 5.9 d minus
  about 1 d pre-symptom infectiousness; WHO onset 4 to 10 d); the prior
  2.0 d value was fast versus the IIP-derived proxy and R0 is unaffected
  because sigma_h cancels in the next-generation derivation
- gamma_h 0.2, sigma_m 0.1, mu_m 0.12 kept as values inside their cited
  ranges (WHO viremia 4 to 5 d; WHO EIP 8 to 12 d at 25 to 28 C; field
  low-mortality survival); vector scale, Lambda_m, rho upper, delay, and
  beta bounds stay exploratory with sensitivity quantified, not biology
- Fit script no longer states that beta absorbs abundance: abundance
  enters separately via Lambda_m/mu_m per MODEL_SPEC s10.8
- New regression locks the 5.0 d latent analysis choice and the
  subcritical R0 ceiling of the configured bounds
- Rerun calibration reproducibly: gate still FAIL at 1/14 episodes over
  naive, winner R0 0.248 to 0.282 with max-bound 0.303, decay is
  subcritical transmission not susceptible depletion

### PR #3 transmission identifiability diagnostic

Single-episode identifiability diagnostic on top of the parameterization
review; engine equations and the validation gate are unchanged:

- New `src/seir_qc/identify.py` profiles the transmission product
  `beta_mh * beta_hm` over an R0 grid instead of fitting both
  coefficients with all nuisance parameters; individual coefficients are
  reported only through a documented fixed ratio and are not claimed to
  be separately identified
- `rho` is fixed to named analysis scenarios (0.05 low-reporting
  sensitivity, 0.20 hospital-biased) and is never optimized in the
  diagnostic; 0.05 is sensitivity-only and is not implied by expansion
  factors. EF 4.7 and 7.2 imply reporting fractions 0.212766 and 0.138889
  under the actual-divided-by-reported definition
- New `scripts/profile_qc_transmission.py` writes
  `reference/qc_transmission_identifiability.json` for every qualifying
  episode selected by `scripts/fit_qc_episodes.py`, across 59 R0 points and
  both rho scenarios. Full ratio sensitivity covers every episode, rho
  scenario, and ratio 0.1, 1.0, and 10.0. The complete grid is 84
  profiles with 59 points each, for 4,956 unique evaluations. The 28
  primary ratio-1.0 profiles are the reused ratio-1.0 subset, not
  additional runs. The artifact records fit loss,
  naive-baseline comparison, predicted versus observed weekly cases, peak
  size and timing, minimum S_h/N_h, mosquito infection states,
  parameter-bound contacts, and provenance
- Conclusion code `structural_model_data_incompatibility`: no R0 above 1
  matches episode scale and timing together; some supercritical points
  match scale and others match timing; diagnostic joint matches are split
  into within-prior and outside-prior counts; the gate stays FAIL
- The profile records that every R0 above 1 needs coefficients outside
  the prior exploratory 0.05 to 0.6 box instead of widening that box; the
  largest R0 inside the box is 0.303
- New `tests/test_v13_identifiability.py` locks the profile math, the
  three conclusion branches, and artifact reproducibility
- New `docs/IDENTIFIABILITY.md` explains the diagnostic in plain
  language; README, DATA_MANIFEST, and AGENTS updated
- Full test-suite CI added in `.github/workflows/tests.yml`; the v0.1
  machine audit workflow is retained for source-data checks

Honest gate status: the episode fits beat the naive holdout baseline in
1/14 episodes and the saved gate_verdict is FAIL. Winner replay
diagnostics show subcritical transmission under the configured fixed
rates and search bounds, while more than 99.87% of the modeled human
population remains susceptible at holdout end. The artifact documents
the failure; it is not claimed as a passed validation gate or as evidence
that a biological model extension is required.

Known limits: no production defaults; episode fits are analysis
snapshots with a stated R_h 0 boundary condition, not forecasts;
climate shapes are provisional and evidence runs use neutral forcing.

The package version and GUI milestone label identify the v1.0 engine
contract. They do not certify this branch as a research-grade validated
release while the saved episode validation gate is FAIL.
