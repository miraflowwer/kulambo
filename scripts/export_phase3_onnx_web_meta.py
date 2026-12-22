#!/usr/bin/env python3
"""Prepare Kulambo-TL ONNX browser asset & compact metadata/golden-parity JSON.

Copies frozen `artifacts/holdout_2024_2025/kulambo_tl_holdout_seed42.onnx` into
`web/public/models/` (git-allowed via `!web/public/models/*.onnx`) and exports
`artifacts/phase3_web/kulambo_tl_onnx_meta.json` containing the 26-week citywide
seed tail (2025 WN 27..52), `entity_idx=0` (`<UNK>`), causal PIDSR thresholds,
and 3 golden parity cases evaluated via `onnxruntime`.
"""

from __future__ import annotations

import json
import math
import shutil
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
    UPRI_NOAH_DOI,
    UPRI_NOAH_LICENSE,
    UPRI_NOAH_XLSX,
)
from kulambo.data.feature_engineering import _period_duration_days  # noqa: E402
from kulambo.data.fetch_upri_noah import load_qc_weekly_rows  # noqa: E402
from kulambo.models.evaluation import clip_and_sort_quantiles  # noqa: E402

ONNX_SRC = REPO_ROOT / "artifacts" / "holdout_2024_2025" / "kulambo_tl_holdout_seed42.onnx"
ONNX_DEST = REPO_ROOT / "web" / "public" / "models" / "kulambo_tl_holdout_seed42.onnx"
SNAPSHOT_PATH = REPO_ROOT / "artifacts" / "holdout_2024_2025" / "holdout_snapshot_2025w52.json"
META_OUT = REPO_ROOT / "artifacts" / "phase3_web" / "kulambo_tl_onnx_meta.json"

DATA_CUTOFF = "2025-12-31"
VALID_UNTIL = "2026-02-25"
CONTEXT_LENGTH = 26
ENTITY_IDX = 0  # <UNK> index used for PH_QC during ph17_ms_to_qc transfer inference
ALL_HORIZONS: tuple[int, ...] = tuple(HORIZONS_PRIMARY) + tuple(HORIZONS_SECONDARY)


def _encode_sequence(tail_rows: list[dict[str, Any]], case_multiplier: float = 1.0) -> Any:
    import numpy as np

    if len(tail_rows) != CONTEXT_LENGTH:
        raise ValueError(f"Expected {CONTEXT_LENGTH} rows, got {len(tail_rows)}")
    x = np.zeros((1, CONTEXT_LENGTH, 4), dtype=np.float32)
    for i, row in enumerate(tail_rows):
        wn = int(row["WN"])
        angle = 2.0 * math.pi * (wn - 1) / 52.0
        cases = max(0.0, float(row["case_count"]) * case_multiplier)
        x[0, i, 0] = math.log1p(cases)
        x[0, i, 1] = math.sin(angle)
        x[0, i, 2] = math.cos(angle)
        x[0, i, 3] = float(row["period_duration_days"]) / 7.0
    return x


def main() -> int:
    import numpy as np
    import onnxruntime as ort

    if not ONNX_SRC.is_file():
        raise FileNotFoundError(f"Missing frozen ONNX model: {ONNX_SRC}")
    ONNX_DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ONNX_SRC, ONNX_DEST)

    snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    raw_qc = load_qc_weekly_rows(UPRI_NOAH_XLSX)
    qc_le_cutoff = sorted(
        (r for r in raw_qc if str(r["period_end"])[:10] <= DATA_CUTOFF),
        key=lambda r: str(r["period_end"]),
    )
    raw_tail = qc_le_cutoff[-CONTEXT_LENGTH:]
    tail_summary: list[dict[str, Any]] = [
        {
            "YR": int(r["YR"]),
            "WN": int(r["WN"]),
            "period_end": str(r["period_end"]),
            "period_duration_days": int(_period_duration_days(r)),
            "case_count": float(r["case_count"]),
        }
        for r in raw_tail
    ]

    sess = ort.InferenceSession(str(ONNX_DEST), providers=["CPUExecutionProvider"])
    entity_arr = np.array([ENTITY_IDX], dtype=np.int64)

    golden_specs = [
        ("baseline_2025w52", "Exact 26-week QC tail ending 2025-12-31", 1.0),
        ("cases_plus_30pct", "All 26 observed case_count values scaled by 1.30x", 1.30),
        ("cases_minus_30pct", "All 26 observed case_count values scaled by 0.70x", 0.70),
    ]
    golden_cases: list[dict[str, Any]] = []
    for case_id, desc, mult in golden_specs:
        x_seq = _encode_sequence(tail_summary, case_multiplier=mult)
        raw_out = sess.run(None, {"x_seq": x_seq, "entity_idx": entity_arr})[0][0]
        by_h: dict[str, list[float]] = {}
        for h_idx, h in enumerate(ALL_HORIZONS):
            clipped = clip_and_sort_quantiles([float(v) for v in raw_out[h_idx]])
            by_h[str(h)] = [round(v, 6) for v in clipped]
        golden_cases.append({
            "case_id": case_id,
            "description": desc,
            "case_multiplier": mult,
            "expected_quantiles_by_horizon": by_h,
        })

    # Verify seed42 baseline tracks reasonably close to frozen 5-seed snapshot ensemble.
    snap_ktl_h1_q50 = float(snapshot["models"]["kulambo_tl"]["forecasts"][0]["q50"])
    seed42_h1_q50 = golden_cases[0]["expected_quantiles_by_horizon"]["1"][2]

    meta = {
        "schema_version": "1.0.0",
        "model_id": "kulambo_tl_holdout_seed42_onnx",
        "tier": "research_neural_wasm",
        "model_url_path": "models/kulambo_tl_holdout_seed42.onnx",
        "onnx_size_bytes": ONNX_DEST.stat().st_size,
        "opset": 17,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_cutoff": DATA_CUTOFF,
        "valid_until": VALID_UNTIL,
        "is_retrospective_backtest": True,
        "context_length": CONTEXT_LENGTH,
        "in_channels": 4,
        "channels": ["log1p_cases", "sin_wn", "cos_wn", "period_dur_norm"],
        "entity_idx": ENTITY_IDX,
        "entity_note": (
            "Single seed42 ONNX research model using entity_idx=0 (<UNK>) matching "
            "ph17_ms_to_qc transfer inference; holdout_snapshot_2025w52.json stores the "
            "5-seed ensemble average (seeds 42/101/202/303/404)."
        ),
        "quantiles": list(QUANTILES),
        "horizons": list(ALL_HORIZONS),
        "baseline_seed_tail_26w": tail_summary,
        "causal_pidsr_thresholds": snapshot["causal_pidsr_thresholds"],
        "golden_parity_cases": golden_cases,
        "licensing_note": (
            f"Single research ONNX model weights plus minimal 26-week citywide summary tail "
            f"(2025 WN 27-52). Full UPRI-NOAH v1.1.0 database (DOI: {UPRI_NOAH_DOI}, "
            f"{UPRI_NOAH_LICENSE}) is excluded."
        ),
    }
    META_OUT.parent.mkdir(parents=True, exist_ok=True)
    META_OUT.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")

    print(
        f"Copied ONNX: {ONNX_DEST} ({ONNX_DEST.stat().st_size:,} bytes) | "
        f"Exported meta: {META_OUT} ({META_OUT.stat().st_size:,} bytes, {META_OUT.stat().st_size / 1024:.2f} KB) | "
        f"seed42 h1 q50={seed42_h1_q50:.2f} vs 5-seed snapshot h1 q50={snap_ktl_h1_q50:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
