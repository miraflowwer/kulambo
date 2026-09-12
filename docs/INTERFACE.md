# Interface contract (v1.0)

One engine path for all clients: dict in -> `Scenario` -> `run_scenario()`
-> versioned dict out. CLI, API, and GUI resolve to same inputs and
equivalent results.

## CLI

- `seir-qc demo` prints canonical 56-day baseline result JSON.
- `seir-qc run examples/baseline.json [-o out.json]` runs a scenario file.
- `seir-qc serve [--host 127.0.0.1] [--port 8000] [--workbook PATH]`
  starts local API.

## API (loopback default `127.0.0.1`)

- `GET /health` -> `{status, api_version, app_version, engine_version}`
- `GET /api/v1/baseline` -> canonical scenario dict
- `GET /api/v1/observed` -> QC observed-case weeks
  `{workbook, sha256, weeks: [{yr, wn, dc_qc, flag_covid,
  flag_plausibility}]}`; missing DC_QC stays null; 503 when the
  workbook cannot be loaded. Context only: scenario weeks are
  relative and do not align with calendar weeks.
- `POST /api/v1/run` with scenario JSON -> versioned result dict.
  Malformed payloads (unknown keys, null sections, non-list
  beta_mult, out-of-range factors, unstable grids) return a
  structured 400 `{error: ...}`; the connection is never dropped.
- `GET /` serves static GUI (`src/seir_qc/gui/index.html`)

Result envelope: `api_version`, `app_version`, `engine_version`,
`run_id` (sha1 of canonical scenario JSON), `name`, `days`, `dt`,
`weekly_h_inf`, `expected_reported`, `scenario` (effective config),
plus `trajectories` (daily compartments) when present.

## GUI

Static page, no science in browser. Workflows: load baseline, open/save
scenario config files, run with cancel and elapsed status, pin A and
compare A-vs-current on one shared value scale and one shared week
axis, QC observed overlay, result download. Failed runs clear stale
results and report the error. Baseline results carry a visible
SYNTHETIC BASELINE badge; the badge is driven by the result name, so
edited configs that keep the baseline name stay labelled.

## Climate adapter

`ClimateDriver` factors feed scenarios via
`scenario_with_driver(scenario, driver)`, which sets
`climate={"beta_mult": [...], "meta": driver.meta()}`. Drivers never
leak future weeks (backward lag only); missing values are neutral
(1.0) or raise. Both dict factors and driver entries are checked
against the single shared bounds from `climate_factor_bounds()`.
Driver provenance (mode, lag_weeks, missing_policy, source, bounds)
travels in `meta`; temperature/rain response shapes are provisional
(see MODEL_SPEC) and evidence runs use neutral forcing.

## Execution bounds

Core runs are capped at 3650 days (`simulate.MAX_DAYS`); scenarios
enforce the same cap before allocating climate arrays or looping.
Minimum step `simulate.MIN_DT` (0.01 day); grids outside the valid
domain raise NumericalError (a ValueError) instead of returning
non-physical states.
