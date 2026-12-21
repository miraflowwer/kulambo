#!/usr/bin/env python3
"""Export compact Lite-tier pure-JSON bundle for Ridge@retrospective_zero (alpha=10.0).

Fits the locked `RidgeQuantile(alpha=10.0)` (`h = 1..8`, `embargo = h - 1`,
`RIDGE_WEATHER_COLS`, `RIDGE_WEATHER_LAGS`, `DEFAULT_CASE_LAGS`,
`FoldMedianImputer` + `FoldScaler`) strictly on QC weekly rows `<= 2025-12-31`,
matching `src/kulambo/experiments/run_single_shot_holdout.py`.

Self-checks pure-Python linear evaluation parity (`max_abs_diff < 1e-4`) across 5
deterministic golden cases AND cross-checks `ridge@no_weather` against
`holdout_snapshot_2025w52.json` (which archives `ridge` under `regime="no_weather"`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kulambo.config import (  # noqa: E402
    HORIZONS_PRIMARY,
    HORIZONS_SECONDARY,
    QUANTILES,
    REPO_ROOT as CONFIG_REPO_ROOT,
    UPRI_NOAH_DOI,
    UPRI_NOAH_LICENSE,
    UPRI_NOAH_XLSX,
)
from kulambo.data.feature_engineering import (  # noqa: E402
    _period_duration_days,
    build_causal_features_for_origin,
    build_supervised_table,
)
from kulambo.data.fetch_upri_noah import load_qc_weekly_rows  # noqa: E402
from kulambo.data.leakage_guard import FoldMedianImputer, FoldScaler  # noqa: E402
from kulambo.experiments.run_phase1_baselines import (  # noqa: E402
    DEFAULT_CASE_LAGS,
    RIDGE_WEATHER_COLS,
    RIDGE_WEATHER_LAGS,
    _feature_columns,
)
from kulambo.models.baselines import RidgeQuantile  # noqa: E402
from kulambo.models.evaluation import clip_and_sort_quantiles  # noqa: E402

SCHEMA_VERSION = "1.0.0"
MODEL_ID = "ridge_retrospective_zero_lite_2025w52"
RIDGE_ALPHA = 10.0
REGIME_NAME = "retrospective_zero"
DATA_CUTOFF = "2025-12-31"
VALID_UNTIL = "2026-02-25"
ALL_HORIZONS: tuple[int, ...] = tuple(HORIZONS_PRIMARY) + tuple(HORIZONS_SECONDARY)
PARITY_ATOL = 1e-4

DEFAULT_MANIFEST_PATH = CONFIG_REPO_ROOT / "artifacts" / "holdout_2024_2025" / "holdout_run_manifest.json"
DEFAULT_SNAPSHOT_PATH = CONFIG_REPO_ROOT / "artifacts" / "holdout_2024_2025" / "holdout_snapshot_2025w52.json"
DEFAULT_OUTPUT_PATH = CONFIG_REPO_ROOT / "artifacts" / "phase3_web" / "ridge_lite_bundle.json"

TEMP_PREFIXES = ("Temp_ERA5-Land_lag_",)


def _extract_finite_matrix(rows: list[dict[str, Any]], feat_cols: list[str]) -> list[list[float]]:
    mat: list[list[float]] = []
    for r in rows:
        vec: list[float] = []
        for c in feat_cols:
            val = float(r[c])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite feature value for {c!r}: {val}")
            vec.append(val)
        mat.append(vec)
    return mat


def evaluate_ridge_horizon(
    horizon_model: dict[str, Any],
    raw_features: dict[str, float | None],
    feature_columns: list[str],
) -> list[float]:
    """Pure-Python Lite-tier Ridge quantile evaluator (TypeScript-port reference)."""
    medians = horizon_model["fold_medians"]
    means = horizon_model["scaler_means"]
    stds = horizon_model["scaler_stds"]
    weights = horizon_model["weights"]
    intercept = float(horizon_model["intercept"])
    res_q = horizon_model["residual_quantiles"]

    y_hat = intercept
    for idx, col in enumerate(feature_columns):
        v = raw_features.get(col)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            x_val = float(medians[col])
        else:
            x_val = float(v)
        z = (x_val - float(means[col])) / float(stds[col])
        y_hat += float(weights[idx]) * z

    return clip_and_sort_quantiles([y_hat + float(rq) for rq in res_q])


def evaluate_ridge_bundle(
    bundle: dict[str, Any],
    raw_features: dict[str, float | None],
) -> dict[str, list[float]]:
    feat_cols = bundle["feature_columns"]
    return {
        str(h): evaluate_ridge_horizon(bundle["horizons_models"][str(h)], raw_features, feat_cols)
        for h in bundle["horizons"]
    }


def _build_golden_feature_cases(
    baseline_features: dict[str, float | None],
) -> list[tuple[str, str, dict[str, float | None]]]:
    def _clone(fn: Any) -> dict[str, float | None]:
        return {k: (None if v is None else float(fn(k, float(v)))) for k, v in baseline_features.items()}

    return [
        ("baseline_2025w52", "Exact 2025-12-31 causal Ridge feature vector", dict(baseline_features)),
        (
            "cases_plus_30pct",
            "All observed case_lag_* features scaled by 1.30x",
            _clone(lambda k, v: v * 1.30 if k.startswith("case_lag_") else v),
        ),
        (
            "cases_minus_30pct",
            "All observed case_lag_* features scaled by 0.70x",
            _clone(lambda k, v: v * 0.70 if k.startswith("case_lag_") else v),
        ),
        (
            "rainfall_plus_50pct",
            "All observed RF_NASA_lag_* features scaled by 1.50x",
            _clone(lambda k, v: v * 1.50 if k.startswith("RF_NASA_lag_") else v),
        ),
        (
            "temp_plus_1_5c",
            "All observed Temp_ERA5-Land_lag_* features shifted +1.5 C",
            _clone(lambda k, v: v + 1.5 if k.startswith(TEMP_PREFIXES) else v),
        ),
    ]


def _build_seed_tail(qc_le_cutoff: list[dict[str, Any]], tail_len: int = 8) -> list[dict[str, Any]]:
    tail = qc_le_cutoff[-tail_len:]
    out: list[dict[str, Any]] = []
    for row in tail:
        entry: dict[str, Any] = {
            "period_start": str(row["period_start"]),
            "period_end": str(row["period_end"]),
            "YR": int(row["YR"]),
            "WN": int(row["WN"]),
            "period_duration_days": int(_period_duration_days(row)),
            "case_count": None if row.get("case_count") is None else float(row["case_count"]),
        }
        for col in RIDGE_WEATHER_COLS:
            v = row.get(col)
            entry[col] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
        out.append(entry)
    return out


def _cross_check_snapshot_ridge_no_weather(
    qc_le_cutoff: list[dict[str, Any]],
    snapshot: dict[str, Any],
    data_cutoff: str,
) -> tuple[str, float]:
    """Cross-check holdout_snapshot_2025w52.json ridge entry (stored under its actual regime)."""
    snap_block = snapshot["models"]["ridge"]
    snap_regime = str(snap_block["regime"])
    snap_feats = build_causal_features_for_origin(
        history_rows=qc_le_cutoff,
        forecast_origin=data_cutoff,
        case_lags=DEFAULT_CASE_LAGS,
        weather_lags=(),
        weather_cols=(),
        regime_name=snap_regime,
    )
    q_labels = ("q05", "q10", "q50", "q90", "q95")
    max_diff = 0.0
    for fc in snap_block["forecasts"]:
        h = int(fc["horizon"])
        tbl = build_supervised_table(
            series_rows=qc_le_cutoff,
            horizon=h,
            case_lags=DEFAULT_CASE_LAGS,
            weather_lags=(),
            weather_cols=(),
            regime_name=snap_regime,
        )
        train_rows = [r for r in tbl if str(r["target_period_end"])[:10] <= data_cutoff]
        fc_cols = _feature_columns(tbl)
        imp = FoldMedianImputer().fit(train_rows, fc_cols)
        tr_imp = imp.transform(train_rows, fc_cols)
        ev_imp = imp.transform([snap_feats], fc_cols)
        sc = FoldScaler().fit(tr_imp, fc_cols)
        x_tr = _extract_finite_matrix(sc.transform(tr_imp, fc_cols), fc_cols)
        x_ev = _extract_finite_matrix(sc.transform(ev_imp, fc_cols), fc_cols)
        y_tr = [float(r["y"]) for r in train_rows]
        mdl = RidgeQuantile(alpha=RIDGE_ALPHA).fit(x_tr, y_tr, embargo=h - 1)
        pred_q = clip_and_sort_quantiles(mdl.predict_quantiles(x_ev)[0])
        for i, q_lbl in enumerate(q_labels):
            max_diff = max(max_diff, abs(float(fc[q_lbl]) - pred_q[i]))
    return snap_regime, max_diff


def build_ridge_lite_bundle(
    *,
    xlsx_path: Path = UPRI_NOAH_XLSX,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    data_cutoff: str = DATA_CUTOFF,
) -> tuple[dict[str, Any], float, float]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))

    raw_qc = load_qc_weekly_rows(xlsx_path)
    qc_le_cutoff = sorted(
        (r for r in raw_qc if str(r["period_end"])[:10] <= data_cutoff),
        key=lambda r: str(r["period_end"]),
    )

    baseline_features = build_causal_features_for_origin(
        history_rows=qc_le_cutoff,
        forecast_origin=data_cutoff,
        case_lags=DEFAULT_CASE_LAGS,
        weather_lags=RIDGE_WEATHER_LAGS,
        weather_cols=RIDGE_WEATHER_COLS,
        regime_name=REGIME_NAME,
    )
    golden_specs = _build_golden_feature_cases(baseline_features)
    golden_outputs: dict[str, dict[str, list[float]]] = {cid: {} for cid, _, _ in golden_specs}

    feature_columns: list[str] | None = None
    horizons_models: dict[str, Any] = {}
    max_parity_diff = 0.0

    for h in ALL_HORIZONS:
        tbl = build_supervised_table(
            series_rows=qc_le_cutoff,
            horizon=h,
            case_lags=DEFAULT_CASE_LAGS,
            weather_lags=RIDGE_WEATHER_LAGS,
            weather_cols=RIDGE_WEATHER_COLS,
            regime_name=REGIME_NAME,
        )
        train_rows = [r for r in tbl if str(r["target_period_end"])[:10] <= data_cutoff]
        h_cols = _feature_columns(tbl)
        if feature_columns is None:
            feature_columns = list(h_cols)
        elif h_cols != feature_columns:
            raise ValueError(f"Feature column mismatch at h={h}")

        imp = FoldMedianImputer().fit(train_rows, feature_columns)
        tr_imp = imp.transform(train_rows, feature_columns)
        sc = FoldScaler().fit(tr_imp, feature_columns)
        x_tr = _extract_finite_matrix(sc.transform(tr_imp, feature_columns), feature_columns)
        y_tr = [float(r["y"]) for r in train_rows]

        mdl = RidgeQuantile(alpha=RIDGE_ALPHA).fit(x_tr, y_tr, embargo=h - 1)

        raw_eval = [feats for _, _, feats in golden_specs]
        ev_imp = imp.transform(raw_eval, feature_columns)
        x_ev = _extract_finite_matrix(sc.transform(ev_imp, feature_columns), feature_columns)
        py_preds = [clip_and_sort_quantiles(q) for q in mdl.predict_quantiles(x_ev)]

        h_model = {
            "n_train_rows": len(train_rows),
            "embargo": h - 1,
            "fold_medians": {col: float(imp.medians_[col]) for col in feature_columns},
            "scaler_means": {col: float(sc.means_[col]) for col in feature_columns},
            "scaler_stds": {col: float(sc.stds_[col]) for col in feature_columns},
            "intercept": float(mdl.intercept_),
            "weights": [float(w) for w in mdl.weights_],
            "residual_quantiles": [float(rq) for rq in mdl.residual_quantiles_],
        }
        horizons_models[str(h)] = h_model

        for (cid, _, raw_feats), expected_q in zip(golden_specs, py_preds, strict=True):
            got_q = evaluate_ridge_horizon(h_model, raw_feats, feature_columns)
            for ev, gv in zip(expected_q, got_q, strict=True):
                max_parity_diff = max(max_parity_diff, abs(ev - gv))
            golden_outputs[cid][str(h)] = [round(v, 8) for v in expected_q]

    if max_parity_diff >= PARITY_ATOL:
        raise RuntimeError(f"Ridge Lite parity failed: max_abs_diff={max_parity_diff:.6e} >= {PARITY_ATOL}")

    snap_regime, snap_diff = _cross_check_snapshot_ridge_no_weather(qc_le_cutoff, snapshot, data_cutoff)
    if snap_diff >= PARITY_ATOL:
        raise RuntimeError(
            f"Ridge snapshot cross-check ({snap_regime}) failed: max_abs_diff={snap_diff:.6e} >= {PARITY_ATOL}"
        )

    assert feature_columns is not None
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "tier": "lite_linear_fallback",
        "regime": REGIME_NAME,
        "alpha": RIDGE_ALPHA,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_cutoff": data_cutoff,
        "valid_until": VALID_UNTIL,
        "is_retrospective_backtest": True,
        "protocol_commit": str(manifest["protocol_commit"]),
        "split_manifest_sha256": str(manifest["split_manifest_sha256"]),
        "feature_columns": feature_columns,
        "case_lags": list(DEFAULT_CASE_LAGS),
        "weather_lags": list(RIDGE_WEATHER_LAGS),
        "weather_columns": list(RIDGE_WEATHER_COLS),
        "quantiles": list(QUANTILES),
        "horizons": list(ALL_HORIZONS),
        "parity_check": {
            "evaluator": "pure_python_linear_ridge",
            "atol": PARITY_ATOL,
            "max_abs_diff_vs_ridge": float(f"{max_parity_diff:.12g}"),
            "passed": True,
        },
        "snapshot_cross_check": {
            "snapshot_ridge_regime": snap_regime,
            "max_abs_diff_vs_snapshot_ridge": float(f"{snap_diff:.12g}"),
            "note": (
                "holdout_snapshot_2025w52.json stores ridge under regime=no_weather; "
                "this Lite-tier bundle exports ridge@retrospective_zero (20 features) while "
                "cross-checking ridge@no_weather exact match against the frozen snapshot."
            ),
        },
        "baseline_seed_tail": _build_seed_tail(qc_le_cutoff, tail_len=8),
        "causal_pidsr_thresholds": snapshot["causal_pidsr_thresholds"],
        "horizons_models": horizons_models,
        "golden_parity_cases": [
            {
                "case_id": cid,
                "description": desc,
                "features": raw_feats,
                "expected_quantiles_by_horizon": golden_outputs[cid],
            }
            for cid, desc, raw_feats in golden_specs
        ],
        "licensing_note": (
            f"Fitted Ridge linear model weights plus minimal 8-week seed tail (2025 WN 45-52). "
            f"Full UPRI-NOAH v1.1.0 database (DOI: {UPRI_NOAH_DOI}, {UPRI_NOAH_LICENSE}) is excluded."
        ),
    }
    return bundle, max_parity_diff, snap_diff


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Lite-tier Ridge@retrospective_zero pure-JSON bundle.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--data-cutoff", type=str, default=DATA_CUTOFF)
    args = parser.parse_args(argv)

    bundle, max_diff, snap_diff = build_ridge_lite_bundle(data_cutoff=args.data_cutoff)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    size_bytes = args.output.stat().st_size
    print(
        f"Exported {args.output}: {size_bytes / 1024:.2f} KB ({size_bytes:,} bytes), "
        f"{len(bundle['feature_columns'])} features, "
        f"parity_max_abs_diff={max_diff:.6e} (< {PARITY_ATOL}), "
        f"snapshot_no_weather_cross_check={snap_diff:.6e} (< {PARITY_ATOL})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
