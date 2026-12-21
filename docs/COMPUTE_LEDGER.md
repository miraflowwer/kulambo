# Compute & Resource Ledger (`590` Google Colab Pro CU Budget)

All Phase 1-4 estimates must be recalibrated using **measured CU/hr** recorded from `notebooks/00_compute_feasibility_pilot.ipynb` before launching full training runs.

## 1. Locked Budget Envelopes

| Budget Envelope | Target Hardware | Scope | Hard Cap (CU) | Spent (CU) | Remaining (CU) | Status |
|---|---|---|---:|---:|---:|---|
| Phase 0 Feasibility Pilot | Colab L4 / A100 | Real GPU/CU rate, peak VRAM, 1-fold `Kulambo-TL`, Chronos-2 smoke test, 4-bit LLM load tests, checkpoint resume | **15** | 0.00 | 15.00 | Pending Colab run |
| Phases 1-2 Forecasting Core | CPU / Colab T4 / L4 | Baselines, Chronos-2 zero-shot/FT, `50K/180K/450K` ladder, `L in {16,26,52}`, factorial ablations (5 seeds) | **120** | 0.00 | 120.00 | Blocked on Pilot |
| Retry & Reproducibility Reserve | Colab T4 / L4 | Disconnect recovery, reporting-delay reruns, clean end-to-end reproduction | **100** | 0.00 | 100.00 | Protected |
| Gated Phase 4 LLM Track | Colab L4 / A100 | Deterministic baselines (0 CU), zero-shot Extraction & Briefing leaderboards, max 1 gated QLoRA run | **100** | 0.00 | 100.00 | Locked until Phase 3 |
| Untouched Safety Reserve | — | QCU thesis revisions or Phase II QCESD pilot | **255** | 0.00 | 255.00 | Untouched |
| **Total** | | | **590** | **0.00** | **590.00** | |

## 2. Verified Phase 4 Model Weight Sizes (from Hugging Face API, 2026-12-21)

| Model | License | Verified BF16 Params | Verified BF16 Disk/VRAM | Practical Colab Pro Note |
|---|---|---:|---:|---|
| `amazon/chronos-2` | Apache-2.0 | ~120M | < 1 GB | Fits easily on CPU/T4/L4 |
| `Nanbeige/Nanbeige4.3-3B` | Apache-2.0 | 3B non-embedding | ~6-8 GB est. | Fits on T4/L4; text-only (`en`, `zh`) — intentional English-memo vs Tagalog-brief stress test in Phase 4 |
| `meta-models/Muse-Glimmer-1.5-30B` | Apache-2.0 | 29,776,626,688 | **59.55 GB** | Requires 4-bit quantization (INT4/NF4 ~18-22 GB) for L4/A100 40GB |
| `Qwen/Qwen4-35B-A3B` | Apache-2.0 | 56,823,261,808 | **113.65 GB** | Includes 20B n-gram table; test quantized/offloaded load carefully in Pilot |

## 3. Pilot Measurement Log (Populate from `00_compute_feasibility_pilot.ipynb`)

| Run ID | Date (UTC) | GPU Model | VRAM (GB) | Measured CU/hr | Task | Wall Time (s) | Peak VRAM (GB) | CU Used | Checkpoint Resume OK? | Notes |
|---|---|---|---|---:|---|---:|---:|---:|---|---|
| `pilot_00_pending` | — | — | — | — | — | — | — | — | — | Run notebook on Colab Pro, never fabricate values |
