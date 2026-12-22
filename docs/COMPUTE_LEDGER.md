# Compute & Resource Ledger (`336.08` Google Colab Pro CU Budget)

All Phase 1-4 estimates are anchored to the **verified Colab Pro balance of `336.08 CU` (2026-12-21)** and **measured telemetry** from `notebooks/00_compute_feasibility_pilot.ipynb` (`pilot_00`).

## 1. Locked Budget Envelopes (Re-Baselined 2026-12-21)

| Budget Envelope | Target Hardware | Scope | Hard Cap (CU) | Spent (CU) | Remaining (CU) | Status |
|---|---|---|---:|---:|---:|---|
| Phase 0 Feasibility Pilot | Colab T4 / L4 | Forecasting ladder + Chronos-2 smoke test + checkpoint resume (Phase 4 4-bit deferred) | **3.00** | 0.00 | 3.00 | **COMPLETE** (forecasting pilot; <0.05 CU billed, 336.08 -> 336.08) |
| Phases 1-2 Forecasting Core | CPU / Colab T4 / L4 | Baselines, Chronos-2 zero-shot/FT, `50K/180K/450K` ladder, `L in {16,26,52}`, factorial ablations (5 seeds), single-shot holdout | **90.00** | 1.82 | 88.18 | **COMPLETE** (`phase1_dev_01` + `phase2_dev_m3` + `holdout_2024_2025_m3` complete) |
| Retry & Reproducibility Reserve | Colab T4 / L4 | Disconnect recovery, reporting-delay reruns, clean end-to-end reproduction | **60.00** | 0.00 | 60.00 | Protected |
| Gated Phase 4 Optional LLM Track | Colab L4 / A100 | Deterministic baselines (0 CU), zero-shot Extraction & Briefing leaderboards, max 1 gated QLoRA run | **80.00** | 12.14 | 67.86 | **IN PROGRESS** (`phase4_aborted_01` + `phase4_port_collision_02` logged; ephemeral-port GGUF rerun ready) |
| Untouched Safety Reserve | - | QCU thesis revisions or Phase II QCESD pilot | **103.08** | 0.00 | 103.08 | Untouched |
| **Total** | | | **336.08** | **13.96** | **322.12** | |

## 2. Verified Phase 4 Model Weight Sizes (from Hugging Face API, 2026-12-21)

| Model | License | Verified BF16 Params | Verified BF16 Disk/VRAM | Practical Colab Pro Note |
|---|---|---:|---:|---|
| `amazon/chronos-2` | Apache-2.0 | ~120M | < 1 GB | Verified on L4: **0.497 GB** peak VRAM |
| `Nanbeige/Nanbeige4.3-3B` | Apache-2.0 | 3B non-embedding | ~6-8 GB est. | Fits on T4/L4; text-only (`en`, `zh`) — intentional English-memo vs Tagalog-brief stress test in Phase 4 |
| `meta-models/Muse-Glimmer-1.5-30B` | Apache-2.0 | 29,776,626,688 | **59.55 GB** | Requires 4-bit quantization (INT4/NF4 ~18-22 GB) for L4/A100 40GB; deferred until Phase 4 unlock |
| `Qwen/Qwen4-35B-A3B` | Apache-2.0 | 56,823,261,808 | **113.65 GB** | Includes 20B n-gram table; 4-bit/offload test deferred until Phase 4 unlock |

## 3. Pilot Measurement Log (`pilot_00` from `00_compute_feasibility_pilot.ipynb`)

Run summary: `date_utc=2026-12-21T13:14:15Z`, `python=3.13.18`, `gpu=NVIDIA L4`, `vram_gb=23.66`, `total_wall_s=36.0` (`0.60 min`), `cu_used=0.00` (`336.08 -> 336.08`), `checkpoint_resume_ok=true`.

| Run ID | Date (UTC) | GPU Model | VRAM (GB) | Measured CU/hr | Task | Wall Time (s) | Peak VRAM (GB) | CU Used | Checkpoint Resume OK? | Notes |
|---|---|---|---|---:|---|---:|---:|---:|---|---|
| `pilot_00` | `2026-12-21T13:14:15Z` | `NVIDIA L4` | 23.66 | < 0.05 billed | `Kulambo-TL` synthetic 100-step (`tiny`, 40,676 params) | 2.827 | 0.040 (40.46 MB) | 0.00 | `true` | Includes CUDA init; Python 3.13.18 |
| `pilot_00` | `2026-12-21T13:14:15Z` | `NVIDIA L4` | 23.66 | < 0.05 billed | `Kulambo-TL` synthetic 100-step (`small`, 160,820 params) | 0.900 | 0.070 (72.07 MB) | 0.00 | `true` | Steady-state 100-step synthetic throughput |
| `pilot_00` | `2026-12-21T13:14:15Z` | `NVIDIA L4` | 23.66 | < 0.05 billed | `Kulambo-TL` synthetic 100-step (`base`, 404,756 params) | 0.864 | 0.104 (106.00 MB) | 0.00 | `true` | Steady-state 100-step synthetic throughput |
| `pilot_00` | `2026-12-21T13:14:15Z` | `NVIDIA L4` | 23.66 | < 0.05 billed | `amazon/chronos-2` zero-shot smoke test | 6.88 load / 4.50 infer | 0.497 | 0.00 | `true` | Verified quantile columns: `["0.05", "0.1", "0.5", "0.9", "0.95"]` |
| `pilot_00` | `2026-12-21T13:14:15Z` | `NVIDIA L4` | 23.66 | — | `phase4_4bit_load` | — | — | 0.00 | — | Skipped intentionally to preserve CU until Phase 4 unlock |
| `pilot_00` | `2026-12-21T13:14:15Z` | `NVIDIA L4` | 23.66 | < 0.05 billed | **Total pilot session** | **36.0** (0.60 min) | **0.497** | **0.00** | **`true`** | Balance verified `336.08 -> 336.08` CU |

## 4. Phase 1 Dev Baseline Log (`phase1_dev_01` from `01_phase1_baselines_dev.ipynb`)

Run summary: `date_utc=2026-12-21`, `protocol_commit=0a62bad`, `gpu=NVIDIA L4`, `wall_min=8.21`, `cu_used=1.82` (total billed including aborted run before commit `0a62bad` speedup), balance `336.08 -> 334.26 CU`, Phases 1-2 remaining `88.18 / 90.00 CU`. Holdout `2024-2025` remained strictly untouched.

| Run ID | Date (UTC) | GPU Model | Protocol Commit | Task | Wall Time (min) | CU Used | Balance After (CU) | Phases 1-2 Remaining (CU) | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `phase1_dev_01` | `2026-12-21` | `NVIDIA L4` | `0a62bad` | All 6 Phase 1 models x 4 regimes (`2021-2023` & `2022-2023` dev) + TreeSHAP | 8.21 | 1.82 | 334.26 | 88.18 / 90.00 | Total CU incl. aborted run prior to `0a62bad` speedup; summary archived in `docs/PHASE1_DEV_FINDINGS.md` and `artifacts/phase1_dev/phase1_colab_dev_summary.json` |

## 5. Phase 2 Dev Ablation Log (`phase2_dev_m3` from `run_phase2_dev.py`)

Run summary: `date_utc=2026-12-21T19:11:21Z`, `protocol_commit=9ff895b` (archived in `02abb90`), `hardware=Apple M3 16 GB CPU`, `cu_used=0.00` (local CPU execution), balance unchanged `334.26 CU`, Phases 1-2 remaining `88.18 / 90.00 CU`. Holdout `2024-2025` remained strictly untouched.

| Run ID | Date (UTC) | Hardware | Protocol Commit | Task | CU Used | Balance After (CU) | Phases 1-2 Remaining (CU) | Notes |
|---|---|---|---|---|---:|---:|---:|---|
| `phase2_dev_m3` | `2026-12-21T19:11:21Z` | `Apple M3 16 GB CPU` | `9ff895b` | Stage 1 capacity/context ladder + Stage 2 7-model factorial (5 seeds) + Stage 3 delay/bootstrap/ONNX/attribution (`2021-2023` dev) | 0.00 | 334.26 | 88.18 / 90.00 | Winner locked: `kulambo_tl_ph17_ms_to_qc_no_weather` (`small`, `L*=26`, ens `WIS=7.025`, ONNX `0.7145 MB`, `0.265 ms` CPU median); archived in `docs/PHASE2_DEV_FINDINGS.md` and `artifacts/phase2_dev/` |

## 6. Single-Shot 2024-2025 Holdout Log (`holdout_2024_2025_m3` from `run_single_shot_holdout.py`)

Run summary: `run_id=holdout_2024_2025_20261221T212739Z`, `date_utc=2026-12-21T21:27:39Z`, `protocol_commit=377055b` (archived in `3bad6bb`), `hardware=Apple M3 16 GB CPU`, `wall_min=30.24` (`30.243 min`), `cu_used=0.00` (local CPU execution), balance unchanged `334.26 CU`, Phases 1-2 remaining `88.18 / 90.00 CU`. Single-shot holdout frozen; zero hyperparameter tuning permitted after evaluation.

| Run ID | Date (UTC) | Hardware | Protocol Commit | Task | Wall Time (min) | CU Used | Balance After (CU) | Phases 1-2 Remaining (CU) | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `holdout_2024_2025_m3` | `2026-12-21T21:27:39Z` | `Apple M3 16 GB CPU` | `377055b` | Single-shot `2024-2025` holdout (8 models, `d in {0,1,2}`, bootstrap + HLN-DM, PIDSR early-warning, 5-seed ONNX opset-17 export, `Input x Gradient` attr) | 30.24 | 0.00 | 334.26 | 88.18 / 90.00 | Binding browser-deployable winner: `lightgbm@retrospective_zero` (`WIS=27.08`, `Cov80=75.5%`, `Cov90=85.3%`, `PR-AUC=0.920`); `Chronos-2` `23.81` server-side w/ contamination audit; `Kulambo-TL` `33.29` (ONNX 5/5, `0.7145 MB`, `0.14-0.17 ms` median); archived in `3bad6bb`, `docs/HOLDOUT_2024_2025_FINDINGS.md`, and `artifacts/holdout_2024_2025/` |

## 7. Phase 4 LLM Run Log (`phase4_aborted_01`, `phase4_port_collision_02`)

Cumulative Phase 4 spend: `12.14 / 80.00 CU` (`67.86 CU` remaining); total account spend `13.96 CU`, balance `322.12 CU` (`336.08 -> 334.26 -> 324.21 -> 322.12 CU`).

| Run ID | Date (UTC) | Hardware | Task | Wall Time (min) | CU Used | Balance After (CU) | Phase 4 Remaining (CU) | Status | Root Cause & Remediation |
|---|---|---|---|---:|---:|---:|---:|---|---|
| `phase4_aborted_01` | `2026-12-21` | `NVIDIA A100 (Colab Pro)` | In-process BF16 `transformers` + `bitsandbytes` load (`Qwen4-35B-A3B`) | - | 10.05 | 324.21 | 69.95 / 80.00 | **ABORTED (`SIGKILL`)** | Host RAM OOM (`SIGKILL`) during in-process load of 113.65 GB BF16 `Qwen4-35B-A3B` including unquantized 20B n-gram table; remediated in `notebooks/03_phase4_llm_benchmarks.ipynb` via crash-isolated `llama-server` CUDA subprocess with pre-quantized GGUF weights (`HARD_MAX_MINUTES=25`) |
| `phase4_port_collision_02` | `2026-12-22` | `NVIDIA A100 (40,013 MiB, CUDA 13.0)` | GGUF `llama-server` `b13584` dry-run | 3.13 | 2.09 | 322.12 | 67.86 / 80.00 | **PORT COLLISION** | CUDA 13.0 / `b13584` / `40,013 MiB` A100 and 400 MB/s GGUF download verified; Colab internal runtime proxy occupied port `8080`, fixed via ephemeral `pick_free_port()` per model |

## 8. Phase 4B Completed GGUF Benchmark Log (`phase4_gguf_03`)

Run summary: `date_utc=2026-12-21T23:58:21Z`, `hardware=NVIDIA A100-SXM4-40GB (40.0 GB)`, `wall_min=9.97`, `cu_used=~1.60 est. (pending final balance confirmation from 322.12 CU)`, status **`COMPLETE (QLoRA SKIPPED)`**. Archived in `docs/PHASE4_LLM_FINDINGS.md` and `artifacts/phase4_eval/colab_llm_scorecard.json`.

| Run ID | Date (UTC) | Hardware | Task | Wall Time (min) | CU Used | Balance After (CU) | Status | Notes |
|---|---|---|---|---:|---:|---:|---|---|
| `phase4_gguf_03` | `2026-12-21T23:58:21Z` | `NVIDIA A100-SXM4-40GB` | Zero-shot GGUF Extraction + EN/TL Briefing (`Nanbeige4.3-3B`, `Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`) via `llama-server b13584` | 9.97 | ~1.60 est. | pending final confirmation (from `322.12 CU`) | **COMPLETE - QLoRA SKIPPED** | `Nanbeige` ok (`191.24 s`, `0.0` pass), `Muse-30B` ok (`201.43 s`, ext `F1=0.9596` / `NumExact=1.0`, brief `0.0 EN / 0.333 TL`), `Qwen4-35B` isolated HTTP `500`; deterministic baselines (`F1=0.9975`, brief `1.000`, `0.034 ms`, `PHP 0`) retained |
