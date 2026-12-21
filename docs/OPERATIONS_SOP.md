# Operations SOP (`Kulambo` Quezon City Dengue Forecasting)

Standard operating procedures for weekly surveillance ingestion, causal validation, model refresh, archive expiry handling, and license-boundary enforcement.

## 1. Weekly QCESD Ingestion & Validation Cadence

1. **Receive source files into Tier-locked local folders only:**
   - Public Tier 1 extracts (UPRI-NOAH v1.1.0, OpenDengue Raw V1.4, Open-Meteo ERA5, PSA PSGC): store strictly under gitignored `data/raw/`.
   - Any future Tier 2 QCESD linelist or small-cell (< 5 cases/week) file: store only on approved institutional storage covered by an executed QCU-QCESD DSA, ethics clearance, and RA 10173 review. Never upload Tier 2 data to Colab, GitHub, Hugging Face, static hosts, or external LLM APIs.
2. **Verify pinned source digests before ingesting:**
   - Check `data/manifests/sources.lock.json` via `python scripts/validate_artifacts.py --sources-lock data/manifests/sources.lock.json --manifest artifacts/holdout_2024_2025/holdout_run_manifest.json`.
   - Never modify `data/raw/upri_noah/` files in place. Preserve `DC_QC` weekly totals and `QC_YearlyData-Barangay(CSV).csv` annual totals verbatim; never rescale one to match the other.
3. **Run data QA and annual reconciliation checks:**
   - Validate schema, missingness (`NaN` vs confirmed `0`), plausibility flags (`FLAG_COVID`, `FLAG_SINGLE_CELL_RF`, `FLAG_PRESSURE_SH_GAP`), and non-null counts before promoting a new weekly cutoff.
   - Record any new annual delta between weekly `DC_QC` sums and 142-barangay annual sums in `docs/DATA_RECONCILIATION.md`.
   - Never disaggregate annual barangay counts into synthetic weekly labels (`disaggregate_annual_to_weekly` intentionally raises).

## 2. Strict Calendar & `available_at` Timestamp Rules

1. **Explicit calendar tagging (no blind `(year, week)` joins):**
   - Tag every UPRI-NOAH row as `calendar_system = "upri_52block"` (52 blocks per year, rare 53rd block folded into block 52, `timezone = "Asia/Manila"`).
   - Never join `upri_52block` rows blindly onto `pidsr_sun_sat` or `iso_mon_sun` rows by `(YR, WN)`. Always match on explicit `period_start` / `period_end` date bounds and mask lags across folded 53rd-week boundaries and structural gaps (e.g., 2020-2021 regional gaps).
2. **Dual causality filter at every `forecast_origin`:**
   - A surveillance or weather row is eligible only when **both** `period_end <= forecast_origin` **and** `available_at <= forecast_origin`.
   - Deduplicate revised rows for the same `period_end` by retaining only the latest revision with `available_at <= forecast_origin`.
   - Apply explicit reporting-delay shifts (`surveillance_delay_weeks`, `era5_delay_weeks`) rather than assuming retrospective zero lag during operational runs. Note from `docs/HOLDOUT_2024_2025_FINDINGS.md`: under `1-2` week lag, `Ridge@weather` outperformed `LightGBM@weather` (`31.70 / 35.86` vs `32.72 / 37.90`), while reducing lag from `2` weeks to `0` weeks recovered `10.82` WIS for `LightGBM`.
3. **Zero intervention/policy leakage:**
   - Do not include outbreak declaration dates, fogging/cleanup campaigns, lockdowns, or media events in feature tables (`assert_no_intervention_columns`). Display such dates strictly as context metadata.

## 3. Frozen Holdout Policy, Model Refresh & Parity Checks

- **Do NOT re-run `run_single_shot_holdout.py`** or tune hyperparameters against the frozen `2024-2025` holdout (`artifacts/holdout_2024_2025/`, locked at commit `3bad6bb`). Any future modeling iteration requires a newly collected forward evaluation window after `2025-12-31`.
- **Standard verification & refresh commands** (run inside `/Users/ardee/GittyHubHub/dengue-sveir/.venv/bin/python` with `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE`):

```bash
# 1. Unit & integration tests (leakage traps, calendar, tree parity, hygiene, overlay guard)
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python -m unittest discover -s tests -v

# 2. Rebuild browser-ready empirical winner bundle (LightGBM@retrospective_zero, pure JSON)
#    Asserts max_abs_diff < 1e-4 vs LightGBMQuantile and holdout_snapshot_2025w52.json
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python scripts/export_phase3_winner_bundle.py

# 3. Rebuild local-only ODC-ODbL 142-barangay descriptive overlay into gitignored data/processed/
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python scripts/export_local_barangay_overlay.py

# 4. Validate pinned source digests and RunManifest v1.0.0
.venv/bin/python scripts/validate_artifacts.py \
  --sources-lock data/manifests/sources.lock.json \
  --manifest artifacts/holdout_2024_2025/holdout_run_manifest.json

# 5. Pre-commit / pre-release PII, secret, archive, and ODbL path scan (must exit 0)
.venv/bin/python scripts/check_release_hygiene.py
```

- **Parity gate:** Block deployment of `artifacts/phase3_web/lightgbm_winner_bundle.json` if pure-Python tree evaluation or TypeScript client evaluation exceeds `max_abs_diff >= 1e-4` against `LightGBMQuantile.predict_quantiles()` on any golden parity case.

## 4. Automatic Stale-Data Archive Banner Expiry Rule (`valid_until`)

- Every forecast snapshot and browser bundle declares `data_cutoff` (last included surveillance week `period_end`) and `valid_until = data_cutoff + 56 days` (`8` forecast horizons).
  - For the frozen `2025 W52` snapshot: `data_cutoff = "2025-12-31"`, `valid_until = "2026-02-25"`.
- **Automatic UI expiry enforcement:**
  - Compare the viewer's current calendar date in `Asia/Manila` against `valid_until`.
  - When `today_asia_manila > valid_until` **or** `is_retrospective_backtest === true`, the web application must display a persistent non-dismissible **Retrospective Archive / Stale Data** banner showing `data_cutoff` and `valid_until`, and must suppress live operational warning language.
- Refreshing `valid_until` requires new verified weekly observations, regenerating the snapshot/bundle with an updated `data_cutoff`, re-running parity checks, and passing `check_release_hygiene.py`.

## 5. ODC-ODbL v1.0 vs. MIT / CC-BY-4.0 Boundary Rules

Per `docs/LICENSING_MATRIX.md`, the internal Project NOAH Open Data License (`ODC-ODbL v1.0`) inside UPRI-NOAH v1.1.0 is binding and supersedes the Zenodo API `cc-by-4.0` tag.

| Asset Category | License | Commit / Public Bundle Allowed? | Required Handling |
|---|---|---|---|
| Source code (`src/`, `scripts/`, `tests/`, `web/`) | MIT | Yes | Retain copyright notice |
| Original docs & whitepaper (`docs/`, `paper/`) | CC-BY-4.0 | Yes | Cite author & repository |
| Aggregate forecast JSON, scorecards, manifests (`artifacts/`) | Non-reconstructing model outputs | Yes (after hygiene scan) | Carry attribution & `is_retrospective_backtest` metadata |
| Pure-JSON winner model bundle (`artifacts/phase3_web/lightgbm_winner_bundle.json`) | Model weights + 8-week seed summary | Yes (verify `licensing_note` & hygiene scan) | No full UPRI-NOAH database rows bundled |
| Raw UPRI-NOAH archives, spreadsheets, `.7z` shapefiles (`data/raw/`) | ODC-ODbL v1.0 | **No (strictly gitignored)** | Script-reproducible local download only |
| Merged/derived UPRI-NOAH tables & local barangay overlay (`data/processed/qc_barangay_descriptive_local.json`) | ODC-ODbL v1.0 share-alike | **No (strictly gitignored)** | Generate locally; never place under `artifacts/` or `web/public/`; hydrate in browser only via explicit client-side local file picker |
| PSA PSGC 2Q 2026 / 2024 POPCEN CSVs (`data/raw/psa/`) | PSA public stats | No (gitignored cache) | SHA-256 pinned in `data/manifests/sources.lock.json`; cite PSA |
| Open-Meteo / ERA5 weather attribution | CC-BY-4.0 | Scripts/specs only | Display `Weather data by Open-Meteo.com` beside weather views |
| Grade 12 SVEIR PDF | Personal academic PDF (PII) | **No (strictly gitignored)** | Never commit or bundle |
