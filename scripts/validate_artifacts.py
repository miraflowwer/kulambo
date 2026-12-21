#!/usr/bin/env python3
"""Cross-runtime RunManifest v1.0.0 validator for Kulambo.

Uses pure Python stdlib so Phase 0 validation runs with zero external installs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REQUIRED_MANIFEST_KEYS = {
    "schema_version",
    "run_id",
    "created_at_utc",
    "protocol_commit",
    "split_manifest_sha256",
    "selected_model",
    "is_retrospective_backtest",
    "horizons_primary",
    "quantiles",
    "reporting_delay_weeks",
    "era5_lag_days",
    "metrics_summary",
    "winner_gate",
}

EXPECTED_QUANTILES = [0.05, 0.10, 0.50, 0.90, 0.95]


def validate_manifest_dict(data: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["Manifest root must be a JSON object."]

    missing = sorted(REQUIRED_MANIFEST_KEYS - set(data.keys()))
    if missing:
        errors.append(f"Missing required keys: {missing}")

    if data.get("schema_version") != "1.0.0":
        errors.append(f"schema_version must be '1.0.0', got {data.get('schema_version')!r}")

    if data.get("is_retrospective_backtest") is not True:
        errors.append("v1 manifests must set is_retrospective_backtest=true.")

    quantiles = data.get("quantiles")
    if quantiles != EXPECTED_QUANTILES:
        errors.append(f"quantiles must be {EXPECTED_QUANTILES}, got {quantiles!r}")

    winner_gate = data.get("winner_gate")
    if isinstance(winner_gate, dict):
        for field in ("wis_reduction_pct", "ci95_excludes_zero", "cov80_within_6pp", "cov90_within_6pp", "false_alarms_not_worse", "passed"):
            if field not in winner_gate:
                errors.append(f"winner_gate missing field: {field}")
    elif "winner_gate" in data:
        errors.append("winner_gate must be a JSON object.")

    metrics = data.get("metrics_summary")
    if isinstance(metrics, dict):
        for field in ("wis_h1_4", "cov80_h1_4", "cov90_h1_4"):
            val = metrics.get(field)
            if not isinstance(val, (int, float)):
                errors.append(f"metrics_summary.{field} must be numeric.")
    elif "metrics_summary" in data:
        errors.append("metrics_summary must be a JSON object.")

    return errors


def validate_sources_lock(data: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["sources.lock.json root must be a JSON object."]
    if data.get("schema_version") != "1.0.0":
        errors.append("sources.lock.json schema_version must be '1.0.0'.")
    sources = data.get("sources")
    if not isinstance(sources, list) or len(sources) < 4:
        errors.append("sources.lock.json must list at least 4 pinned sources.")
    else:
        required_ids = {"upri_noah_dengue_env_v1_1_0", "opendengue_raw_v1_4", "open_meteo_era5_historical", "psa_popcen_2024_qc"}
        found_ids = {s.get("id") for s in sources if isinstance(s, dict)}
        missing = sorted(required_ids - found_ids)
        if missing:
            errors.append(f"sources.lock.json missing required source IDs: {missing}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Kulambo RunManifest v1.0.0 and sources.lock.json.")
    parser.add_argument("--manifest", type=Path, help="Path to a RunManifest v1.0.0 JSON file.")
    parser.add_argument("--sources-lock", type=Path, help="Path to data/manifests/sources.lock.json.")
    args = parser.parse_args(argv)

    if not args.manifest and not args.sources_lock:
        parser.error("Provide --manifest and/or --sources-lock.")

    all_errors: list[str] = []
    if args.sources_lock:
        data = json.loads(args.sources_lock.read_text(encoding="utf-8"))
        all_errors.extend(validate_sources_lock(data))
    if args.manifest:
        data = json.loads(args.manifest.read_text(encoding="utf-8"))
        all_errors.extend(validate_manifest_dict(data))

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print("OK: artifact schema validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
