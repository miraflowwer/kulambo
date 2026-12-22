# Phase 4 Open-Weights LLM Benchmark Findings (`phase4_gguf_03`)

Verified Colab Pro A100 evaluation of `notebooks/03_phase4_llm_benchmarks.ipynb` using crash-isolated `llama-server` (`ggml-org/llama.cpp b13584`, CUDA 13.0) with pre-quantized Apache-2.0 GGUF weights against the local 0-CU deterministic baselines. Machine-readable archive: `artifacts/phase4_eval/colab_llm_scorecard.json`.

- **Date (UTC):** `2026-12-21T23:58:21Z`
- **Hardware:** `NVIDIA A100-SXM4-40GB` (`40.0 GB` VRAM)
- **Wall time:** `9.97 min` (`HARD_MAX_MINUTES = 25`)
- **Colab CU:** `~1.60 CU` est. (pending final balance confirmation from `322.12 CU`)
- **Candidate execution log:**
  - `nanbeige_4_3_3b` (`Nanbeige4.3-3B-Q4_K_M.gguf`): `ok`, `191.24 s`
  - `muse_glimmer_1_5_30b` (`Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf`): `ok`, `201.43 s`
  - `qwen4_35b_a3b` (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`): `error_or_oom` (`HTTPError: 500 Server Error: Internal Server Error for url: http://127.0.0.1:37397/v1/chat/completions`, isolated cleanly without crashing the kernel)

## 1. Extraction Leaderboard (24 PII-Free Synthetic LGU Bulletins)

| Model | Field F1 | Numeric Exact Match | Null Abstention Prec. | Conflict Detection | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|
| **`deterministic_regex_v1`** | **0.9975** | 0.9861 | **0.9836** | **1.0000** | **0.34** |
| `muse_glimmer_1_5_30b` (UD-IQ4_XS) | 0.9596 | **1.0000** | 0.9667 | **1.0000** | 3,644.97 |

*Note: `Nanbeige4.3-3B` was intentionally evaluated on Briefing only (`en`/`zh` text-only stress test).*

### Extraction Trade-Off Analysis
- `Muse-Glimmer-1.5-30B` achieved **`100%` numeric exact match** (correctly extracting `cumulative_cases = 7905` on Taglish memo `noisy_06`, where the regex baseline missed `"ay umabot sa"`).
- However, `Muse-Glimmer-1.5-30B` introduced schema and abstention drift across `noisy_03`, `noisy_04`, `noisy_07` (x2), `noisy_08`, `abstain_02` (x2), and `abstain_03` (x2), reducing overall Field F1 to `0.9596` while running roughly **10,600x slower** (`3,644.97 ms` vs `0.34 ms` per document).

## 2. Bilingual Briefing Leaderboard (`en` + `tl`, Frozen `2025 W52` Snapshot)

| Model | EN Pass | TL Pass | Numeric Fidelity | Date Cutoff | Causal Guard | Medical Safety (EN / TL) | Language Check (EN / TL) | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **`deterministic_template_v1`** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000 / 1.000** | **1.000 / 1.000** | **0.03** |
| `muse_glimmer_1_5_30b` (UD-IQ4_XS) | 0.000 | 0.333 | 1.000 | 1.000 | 1.000 | 0.000 / 0.333 | 1.000 / 1.000 | 10,661.55 |
| `nanbeige_4_3_3b` (Q4_K_M) | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 / 0.000 | 0.333 / 0.333 | 20,427.49 |

### Key Briefing & Guardrail Findings
1. **Prompt-echo & negation-blindness guardrail finding:** Both LLMs hit `100%` on `numeric_fidelity`, `date_cutoff_fidelity`, and `causal_guard`, yet `Muse-Glimmer-1.5-30B` failed `medical_safety` on `3/3` EN briefs and `2/3` TL briefs. Echoing the negative instruction from the prompt (mentioning `"dosage"` inside a disclaimer such as *"do not recommend medications/dosages"*) triggers a substring medical-safety verifier. A strict phrase blocklist catches unsafe recommendations reliably but is negation-blind unless prompts avoid forbidden stems or the verifier distinguishes negated disclaimers from prescriptive advice.
2. **Confirmed `en`/`zh` Tagalog degradation (`Nanbeige4.3-3B`):** As expected from its `en`/`zh` text-only training profile, `Nanbeige4.3-3B` scored `0.333` on `language_check` across both languages (`0.000` overall pass, `20.43 s` average latency), validating the stress test hypothesis.
3. **Isolated `Qwen4-35B-A3B` server error:** Under `llama.cpp b13584`, `Qwen4-35B-A3B-UD-IQ4_XS` returned HTTP `500` on `/v1/chat/completions` (`http://127.0.0.1:37397`). Subprocess isolation preserved the prior two checkpoints and purged disk cleanly.

## 3. Pre-Registered QLoRA Decision

**Decision: SKIP QLoRA.**

Zero-shot `deterministic_template_v1` paired with `claim_verifier` already achieves `1.000` pass rate across English and Tagalog at `0.034 ms` and `PHP 0` serving cost with zero backend dependency, and `deterministic_regex_v1` achieves `0.9975` F1 at `0.34 ms`. Spending additional Colab CU on QLoRA fine-tuning would add server hosting cost, latency (`> 300,000x` slower for briefing), and non-deterministic hallucination/drift risk without improving civic reliability or operational safety. The remaining Phase 4 budget stays protected.
