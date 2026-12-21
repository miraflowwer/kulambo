#!/usr/bin/env python3
"""Export browser-ready pure-JSON bundle for the binding holdout winner.

Fits locked `LightGBMQuantile(params={"n_jobs": 1})` (`retrospective_zero`,
`h = 1..8`, `QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)`) strictly on QC weekly
rows `<= 2025-12-31`, matching `src/kulambo/experiments/run_single_shot_holdout.py`.

Verifies pure-Python tree evaluation parity (`max_abs_diff < 1e-4`) against both
`LightGBMQuantile.predict_quantiles()` across 5 deterministic golden cases and
the frozen `artifacts/holdout_2024_2025/holdout_snapshot_2025w52.json` forecasts.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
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
    QC_PRIMARY_WEATHER_COLUMNS,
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
from kulambo.data.leakage_guard import FoldMedianImputer  # noqa: E402
from kulambo.experiments.run_phase1_baselines import (  # noqa: E402
    DEFAULT_CASE_LAGS,
    DEFAULT_WEATHER_LAGS,
    _feature_columns,
)
from kulambo.models.baselines import LightGBMQuantile  # noqa: E402
from kulambo.models.evaluation import clip_and_sort_quantiles  # noqa: E402

SCHEMA_VERSION = "1.0.0"
MODEL_ID = "lightgbm_retrospective_zero_final_2025w52"
SELECTED_BY = "empirical_winner_gate_holdout_2024_2025"
REGIME_NAME = "retrospective_zero"
DATA_CUTOFF = "2025-12-31"
VALID_UNTIL = "2026-02-25"
ALL_HORIZONS: tuple[int, ...] = tuple(HORIZONS_PRIMARY) + tuple(HORIZONS_SECONDARY)
PARITY_ATOL = 1e-4

DEFAULT_MANIFEST_PATH = CONFIG_REPO_ROOT / "artifacts" / "holdout_2024_2025" / "holdout_run_manifest.json"
DEFAULT_SNAPSHOT_PATH = CONFIG_REPO_ROOT / "artifacts" / "holdout_2024_2025" / "holdout_snapshot_2025w52.json"
DEFAULT_OUTPUT_PATH = CONFIG_REPO_ROOT / "artifacts" / "phase3_web" / "lightgbm_winner_bundle.json"

TEMP_PREFIXES = (
    "Temp_ERA5-Land_lag_",
    "TempMax_ERA5-Land_lag_",
    "TempMin_ERA5-Land_lag_",
)


def _to_float32_value(value: float) -> float:
    """Match LightGBM's float32 feature buffer coercion before float64 split checks."""
    if not math.isfinite(value):
        return value
    try:
        return float(struct.unpack("f", struct.pack("f", value))[0])
    except OverflowError:
        return math.copysign(math.inf, value)


def flatten_lightgbm_tree(tree_info: dict[str, Any]) -> dict[str, Any]:
    """Flatten a single LightGBM `tree_info` dict into compact node-index arrays."""
    split_feature: list[int] = []
    threshold: list[float] = []
    decision_type: list[str] = []
    default_left: list[bool] = []
    missing_type: list[str] = []
    left_child: list[int] = []
    right_child: list[int] = []
    leaf_value: list[float] = []

    def _visit(node: dict[str, Any]) -> int:
        idx = len(split_feature)
        if "leaf_value" in node:
            split_feature.append(-1)
            threshold.append(0.0)
            decision_type.append("")
            default_left.append(False)
            missing_type.append("")
            left_child.append(-1)
            right_child.append(-1)
            leaf_value.append(float(node["leaf_value"]))
            return idx

        if node.get("decision_type", "<=") not in ("<=", "<", ">=", ">"):
            raise ValueError(f"Unsupported non-numeric LightGBM decision_type: {node.get('decision_type')!r}")

        split_feature.append(int(node["split_feature"]))
        threshold.append(float(node["threshold"]))
        decision_type.append(str(node.get("decision_type", "<=")))
        default_left.append(bool(node.get("default_left", True)))
        missing_type.append(str(node.get("missing_type", "NaN")))
        left_child.append(-1)
        right_child.append(-1)
        leaf_value.append(0.0)

        left_idx = _visit(node["left_child"])
        right_idx = _visit(node["right_child"])
        left_child[idx] = left_idx
        right_child[idx] = right_idx
        return idx

    _visit(tree_info["tree_structure"])
    return {
        "shrinkage": float(tree_info.get("shrinkage", 1.0)),
        "split_feature": split_feature,
        "threshold": threshold,
        "decision_type": decision_type,
        "default_left": default_left,
        "missing_type": missing_type,
        "left_child": left_child,
        "right_child": right_child,
        "leaf_value": leaf_value,
    }


def dump_booster_trees(lgbm_estimator: Any) -> list[dict[str, Any]]:
    """Export all trees from a fitted `LGBMRegressor` into compact flat dicts."""
    dump = lgbm_estimator.booster_.dump_model()
    return [flatten_lightgbm_tree(tree_info) for tree_info in dump["tree_info"]]


def validate_flat_tree(tree: dict[str, Any]) -> None:
    """Verify node-array length invariants and child bounds before evaluation."""
    required = (
        "split_feature",
        "threshold",
        "decision_type",
        "default_left",
        "left_child",
        "right_child",
        "leaf_value",
    )
    lengths = {len(tree[k]) for k in required}
    if len(lengths) != 1:
        raise ValueError(f"Mismatched tree node array lengths: { {k: len(tree[k]) for k in required} }")
    n = lengths.pop()
    if n < 1:
        raise ValueError("Tree must contain at least one node.")
    mt_arr = tree.get("missing_type")
    if mt_arr is not None and len(mt_arr) != n:
        raise ValueError(f"missing_type length {len(mt_arr)} != node count {n}")
    for i in range(n):
        if tree["split_feature"][i] == -1:
            continue
        lc = tree["left_child"][i]
        rc = tree["right_child"][i]
        if not (0 <= lc < n and 0 <= rc < n):
            raise ValueError(f"Out-of-bounds child indices at node {i}: left={lc}, right={rc}, n={n}")


def evaluate_flat_tree(tree: dict[str, Any], x_row: list[float]) -> float:
    """Pure-Python iterative LightGBM tree evaluator (TypeScript-port reference)."""
    split_feature = tree["split_feature"]
    threshold = tree["threshold"]
    decision_type = tree["decision_type"]
    default_left = tree["default_left"]
    missing_type = tree.get("missing_type")
    left_child = tree["left_child"]
    right_child = tree["right_child"]
    leaf_value = tree["leaf_value"]

    max_steps = len(split_feature)
    idx = 0
    for _ in range(max_steps):
        feat_idx = split_feature[idx]
        if feat_idx == -1:
            # LightGBM dump_model() leaf_value already includes shrinkage (learning_rate).
            return float(leaf_value[idx])

        val = _to_float32_value(float(x_row[feat_idx]))
        mt = missing_type[idx] if missing_type is not None else "NaN"
        thr = float(threshold[idx])
        dtype = decision_type[idx]

        if math.isnan(val):
            if mt in ("NaN", "Zero"):
                go_left = bool(default_left[idx])
            else:
                val = 0.0
                go_left = _compare_split(val, thr, dtype)
        elif mt == "Zero" and abs(val) <= 1e-35:
            go_left = bool(default_left[idx])
        else:
            go_left = _compare_split(val, thr, dtype)

        idx = int(left_child[idx] if go_left else right_child[idx])
        if idx < 0 or idx >= max_steps:
            raise ValueError(f"Tree traversal stepped out of bounds: idx={idx}, n={max_steps}")

    raise ValueError("Tree traversal exceeded node count (possible cycle).")


def _compare_split(val: float, thr: float, dtype: str) -> bool:
    if dtype == "<=":
        return val <= thr
    if dtype == "<":
        return val < thr
    if dtype == ">=":
        return val >= thr
    if dtype == ">":
        return val > thr
    raise ValueError(f"Unsupported split decision_type: {dtype!r}")


def impute_feature_vector(
    raw_features: dict[str, float | None],
    feature_columns: list[str],
    fold_medians: dict[str, float],
) -> list[float]:
    """Apply `FoldMedianImputer` semantics matching Python training folds."""
    vec: list[float] = []
    for col in feature_columns:
        v = raw_features.get(col)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            val = float(fold_medians[col])
        else:
            val = float(v)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite feature value after imputation for {col!r}: {val}")
        vec.append(val)
    return vec


def predict_horizon_quantiles(
    horizon_model: dict[str, Any],
    raw_features: dict[str, float | None],
    feature_columns: list[str],
    quantiles: list[float] | tuple[float, ...] = QUANTILES,
) -> list[float]:
    """Predict non-negative, non-crossing 5 quantiles for a single horizon."""
    x_row = impute_feature_vector(raw_features, feature_columns, horizon_model["fold_medians"])
    raw_preds: list[float] = []
    for q in quantiles:
        q_key = f"{q:.2f}"
        trees = horizon_model["quantiles"][q_key]
        raw_preds.append(sum(evaluate_flat_tree(tree, x_row) for tree in trees))
    return clip_and_sort_quantiles(raw_preds)


def predict_bundle_quantiles(
    bundle: dict[str, Any],
    raw_features: dict[str, float | None],
) -> dict[str, list[float]]:
    """Predict `h = 1..8` quantile vectors using the exported pure-JSON bundle."""
    feat_cols = bundle["feature_columns"]
    quantiles = bundle["quantiles"]
    out: dict[str, list[float]] = {}
    for h in bundle["horizons"]:
        h_key = str(h)
        out[h_key] = predict_horizon_quantiles(
            bundle["horizons_models"][h_key],
            raw_features,
            feat_cols,
            quantiles=quantiles,
        )
    return out


def _extract_finite_matrix(rows: list[dict[str, Any]], feat_cols: list[str]) -> list[list[float]]:
    mat: list[list[float]] = []
    for r in rows:
        vec: list[float] = []
        for c in feat_cols:
            val = float(r[c])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite feature value after fold-only imputation for {c!r}: {val}")
            vec.append(val)
        mat.append(vec)
    return mat


def _build_golden_feature_cases(baseline_features: dict[str, float | None]) -> list[tuple[str, str, dict[str, float | None]]]:
    def _clone(fn: Any) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for k, v in baseline_features.items():
            out[k] = None if v is None else float(fn(k, float(v)))
        return out

    return [
        ("baseline_2025w52", "Exact 2025-12-31 causal feature vector", dict(baseline_features)),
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
            "All observed Temp/TempMax/TempMin ERA5-Land lags shifted +1.5 C",
            _clone(lambda k, v: v + 1.5 if k.startswith(TEMP_PREFIXES) else v),
        ),
    ]


def _build_baseline_seed_tail(qc_le_cutoff: list[dict[str, Any]], tail_len: int = 8) -> list[dict[str, Any]]:
    tail = qc_le_cutoff[-tail_len:]
    if len(tail) != tail_len:
        raise ValueError(f"Expected {tail_len} seed tail weeks, got {len(tail)}")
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
        for col in QC_PRIMARY_WEATHER_COLUMNS:
            v = row.get(col)
            entry[col] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
        out.append(entry)
    return out


def build_winner_bundle(
    *,
    xlsx_path: Path = UPRI_NOAH_XLSX,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    data_cutoff: str = DATA_CUTOFF,
) -> tuple[dict[str, Any], float, float]:
    """Fit locked `LightGBMQuantile` and build verified pure-JSON browser bundle.

    Returns `(bundle, max_parity_diff, max_snapshot_diff)`.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))

    raw_qc = load_qc_weekly_rows(xlsx_path)
    qc_le_cutoff = sorted(
        (r for r in raw_qc if str(r["period_end"])[:10] <= data_cutoff),
        key=lambda r: str(r["period_end"]),
    )
    if not qc_le_cutoff:
        raise ValueError(f"No QC weekly rows found <= {data_cutoff}")

    baseline_features = build_causal_features_for_origin(
        history_rows=qc_le_cutoff,
        forecast_origin=data_cutoff,
        case_lags=DEFAULT_CASE_LAGS,
        weather_lags=DEFAULT_WEATHER_LAGS,
        weather_cols=QC_PRIMARY_WEATHER_COLUMNS,
        regime_name=REGIME_NAME,
    )
    golden_specs = _build_golden_feature_cases(baseline_features)
    golden_outputs: dict[str, dict[str, list[float]]] = {case_id: {} for case_id, _, _ in golden_specs}

    feature_columns: list[str] | None = None
    horizons_models: dict[str, Any] = {}
    max_parity_diff = 0.0

    for h in ALL_HORIZONS:
        tbl = build_supervised_table(
            series_rows=qc_le_cutoff,
            horizon=h,
            case_lags=DEFAULT_CASE_LAGS,
            weather_lags=DEFAULT_WEATHER_LAGS,
            weather_cols=QC_PRIMARY_WEATHER_COLUMNS,
            regime_name=REGIME_NAME,
        )
        # Matches run_single_shot_holdout.filter_tabular_train_rows(..., surv_delay=0)
        train_rows = [r for r in tbl if str(r["target_period_end"])[:10] <= data_cutoff]
        if not train_rows:
            raise ValueError(f"No training rows for horizon h={h} <= {data_cutoff}")

        h_feat_cols = _feature_columns(tbl)
        if feature_columns is None:
            feature_columns = list(h_feat_cols)
        elif h_feat_cols != feature_columns:
            raise ValueError(f"Feature column order mismatch at h={h}: {h_feat_cols} != {feature_columns}")

        imp = FoldMedianImputer().fit(train_rows, feature_columns)
        tr_imp = imp.transform(train_rows, feature_columns)
        x_tr = _extract_finite_matrix(tr_imp, feature_columns)
        y_tr = [float(r["y"]) for r in train_rows]

        model = LightGBMQuantile(params={"n_jobs": 1}).fit(x_tr, y_tr)

        raw_case_rows = [feats for _, _, feats in golden_specs]
        imp_case_rows = imp.transform(raw_case_rows, feature_columns)
        x_eval = _extract_finite_matrix(imp_case_rows, feature_columns)
        py_preds = [clip_and_sort_quantiles(q) for q in model.predict_quantiles(x_eval)]

        q_trees: dict[str, list[dict[str, Any]]] = {}
        for q in QUANTILES:
            trees = dump_booster_trees(model.models_[q])
            for tree in trees:
                validate_flat_tree(tree)
            q_trees[f"{q:.2f}"] = trees

        h_model = {
            "n_train_rows": len(train_rows),
            "fold_medians": {col: float(imp.medians_[col]) for col in feature_columns},
            "quantiles": q_trees,
        }
        horizons_models[str(h)] = h_model

        # Self-check pure-Python evaluator parity against LightGBMQuantile.predict_quantiles().
        for (case_id, _, raw_feats), expected_q in zip(golden_specs, py_preds, strict=True):
            got_q = predict_horizon_quantiles(h_model, raw_feats, feature_columns, quantiles=QUANTILES)
            for ev, gv in zip(expected_q, got_q, strict=True):
                diff = abs(ev - gv)
                if diff > max_parity_diff:
                    max_parity_diff = diff
            golden_outputs[case_id][str(h)] = [round(v, 8) for v in expected_q]

    if max_parity_diff >= PARITY_ATOL:
        raise RuntimeError(
            f"Pure-Python LightGBM tree parity check failed: max_abs_diff={max_parity_diff:.6e} >= {PARITY_ATOL}"
        )

    assert feature_columns is not None

    # Verify exact match against frozen holdout_snapshot_2025w52.json lightgbm predictions.
    snap_lgb = snapshot["models"]["lightgbm"]["forecasts"]
    max_snapshot_diff = 0.0
    q_labels = ("q05", "q10", "q50", "q90", "q95")
    for entry in snap_lgb:
        h = int(entry["horizon"])
        pred_q = golden_outputs["baseline_2025w52"][str(h)]
        for q_idx, q_label in enumerate(q_labels):
            diff = abs(float(entry[q_label]) - pred_q[q_idx])
            if diff > max_snapshot_diff:
                max_snapshot_diff = diff
    if max_snapshot_diff >= PARITY_ATOL:
        raise RuntimeError(
            f"Baseline 2025W52 predictions diverge from holdout_snapshot_2025w52.json: "
            f"max_abs_diff={max_snapshot_diff:.6e} >= {PARITY_ATOL}"
        )

    golden_parity_cases = [
        {
            "case_id": case_id,
            "description": desc,
            "features": raw_feats,
            "expected_quantiles_by_horizon": golden_outputs[case_id],
        }
        for case_id, desc, raw_feats in golden_specs
    ]

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "selected_by": SELECTED_BY,
        "regime": REGIME_NAME,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_cutoff": data_cutoff,
        "valid_until": VALID_UNTIL,
        "is_retrospective_backtest": True,
        "protocol_commit": str(manifest["protocol_commit"]),
        "split_manifest_sha256": str(manifest["split_manifest_sha256"]),
        "feature_columns": feature_columns,
        "case_lags": list(DEFAULT_CASE_LAGS),
        "weather_lags": list(DEFAULT_WEATHER_LAGS),
        "weather_columns": list(QC_PRIMARY_WEATHER_COLUMNS),
        "quantiles": list(QUANTILES),
        "horizons": list(ALL_HORIZONS),
        "parity_check": {
            "evaluator": "pure_python_flat_tree_f32_coercion",
            "atol": PARITY_ATOL,
            "max_abs_diff_vs_lightgbm": float(f"{max_parity_diff:.12g}"),
            "max_abs_diff_vs_snapshot_2025w52": float(f"{max_snapshot_diff:.12g}"),
            "passed": True,
        },
        "baseline_seed_tail": _build_baseline_seed_tail(qc_le_cutoff, tail_len=8),
        "causal_pidsr_thresholds": snapshot["causal_pidsr_thresholds"],
        "horizons_models": horizons_models,
        "golden_parity_cases": golden_parity_cases,
        "licensing_note": (
            f"Fitted LightGBM tree model parameters plus minimal 8-week observational seed tail "
            f"(2025 WN 45-52) for client-side sensitivity exploration. Full UPRI-NOAH v1.1.0 database "
            f"(DOI: {UPRI_NOAH_DOI}, {UPRI_NOAH_LICENSE}) is excluded."
        ),
    }
    return bundle, max_parity_diff, max_snapshot_diff


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export pure-JSON LightGBM@retrospective_zero winner bundle for Phase 3 browser inference."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output JSON bundle path.")
    parser.add_argument("--data-cutoff", type=str, default=DATA_CUTOFF, help="Inclusive cutoff date (YYYY-MM-DD).")
    args = parser.parse_args(argv)

    bundle, max_parity_diff, max_snapshot_diff = build_winner_bundle(data_cutoff=args.data_cutoff)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(bundle, separators=(",", ":"))
    args.output.write_text(serialized, encoding="utf-8")

    size_bytes = args.output.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    n_trees = sum(
        len(bundle["horizons_models"][str(h)]["quantiles"][f"{q:.2f}"])
        for h in bundle["horizons"]
        for q in bundle["quantiles"]
    )
    print(
        f"Exported {args.output}: {size_mb:.4f} MB ({size_bytes:,} bytes), "
        f"{len(bundle['feature_columns'])} features, {n_trees} trees, "
        f"parity_max_abs_diff={max_parity_diff:.6e} (< {PARITY_ATOL}), "
        f"snapshot_2025w52_max_abs_diff={max_snapshot_diff:.6e} (< {PARITY_ATOL})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
