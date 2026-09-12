# Changelog

## Unreleased (PR #3 review fixes)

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

## Unreleased (PR #3 follow-up review)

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
  susceptible-removal events appear at their actual week (F8)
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

Honest gate status: the episode fits beat the naive holdout baseline in
1/14 episodes and the saved gate_verdict is FAIL (single-serotype
episodes collapse toward zero on 12-week holdout per MODEL_SPEC s42).
The artifact documents the failure; it is not claimed as a passed
validation gate.

Known limits: no production defaults; episode fits are analysis
snapshots with a stated R_h 0 boundary condition, not forecasts;
climate shapes are provisional and evidence runs use neutral forcing.

## v1.0.0 - 2026-09-12

Initial engine import: deterministic SEIR-SEI core, QC data loader,
observation model, climate forcing, calibration, validation metrics,
uncertainty bands, scenario runner, CLI/API/GUI, baseline fixture.
Engine version 0.2.0; app version 1.0.0.
