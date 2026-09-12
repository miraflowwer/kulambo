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

Known limits: no production defaults; episode fits are analysis
snapshots with a stated R_h 0 boundary condition, not forecasts;
climate shapes are provisional and evidence runs use neutral forcing.

## v1.0.0 - 2026-09-12

Initial engine import: deterministic SEIR-SEI core, QC data loader,
observation model, climate forcing, calibration, validation metrics,
uncertainty bands, scenario runner, CLI/API/GUI, baseline fixture.
Engine version 0.2.0; app version 1.0.0.
