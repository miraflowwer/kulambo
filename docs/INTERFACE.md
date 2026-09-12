# Interface contract (v1.0)

One engine path for all clients: dict in -> `Scenario` -> `run_scenario()`
-> versioned dict out. CLI, API, and GUI resolve to same inputs and
equivalent results.

## CLI

- `seir-qc demo` prints canonical 56-day baseline result JSON.
- `seir-qc run examples/baseline.json [-o out.json]` runs a scenario file.
- `seir-qc serve [--host 127.0.0.1] [--port 8000]` starts local API.

## API (loopback default `127.0.0.1`)

- `GET /health` -> `{status, api_version, app_version, engine_version}`
- `GET /api/v1/baseline` -> canonical scenario dict
- `POST /api/v1/run` with scenario JSON -> versioned result dict
- `GET /` serves static GUI (`src/seir_qc/gui/index.html`)

Result envelope: `api_version`, `app_version`, `engine_version`, `run_id`
(sha1 of canonical scenario JSON), `name`, `days`, `dt`,
`weekly_h_inf`, `expected_reported`.

## GUI

Static page, no science in browser. Posts scenario JSON to
`/api/v1/run`, renders weekly table + expected-cases plot, warns when
all expected cases are zero.

## Climate adapter

`ClimateDriver` factors feed scenarios via
`scenario_with_driver(scenario, driver)`, which sets
`climate={"beta_mult": [...]}`. Drivers never leak future weeks
(backward lag only); missing values are neutral (1.0) or raise.
