# Changelog

## v1.0.0 — 2026-09-12

Stable research-grade engine, local-first:

- Deterministic SEIR-SEI core (RK4, stdlib + numpy), invariants tested
- QC weekly data loader (832 rows, missingness explicit) + observation model
- Bounded climate forcing (backward lag only) + seeded calibration
- Holdout/rolling validation metrics, p5/p50/p95 uncertainty, OAT sensitivity
- Scenario/intervention runner with JSON round-trip and run_id
- Thin CLI (`run`, `demo`, `serve`), loopback API, static GUI; parity tested
- Canonical `examples/baseline.json` + pinned `reference/baseline_56d.json`

Engine version stays `0.2.0`; app version is `1.0.0`.
