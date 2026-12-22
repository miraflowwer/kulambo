# Table 4: Phase 4 Deterministic vs. Open-Weights LLM Benchmarks (Colab A100)

Hardware: `NVIDIA A100-SXM4-40GB` (40.0 GB VRAM) | Wall time: `9.97 min` | Decision: `SKIPPED_IN_FAVOR_OF_DETERMINISTIC_TEMPLATES_AND_CLAIM_VERIFIER`.

## A. Structured Extraction Leaderboard (24 PII-Free Synthetic LGU Bulletins)

| Model | Field F1 | Numeric Exact Match | Null Abstention Prec. | Conflict Detection | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|
| **`deterministic_regex_v1`** | 0.9975 | 0.9861 | 0.9836 | 1.0000 | 0.34 |
| `muse_glimmer_1_5_30b` | 0.9596 | 1.0000 | 0.9667 | 1.0000 | 3,644.97 |

## B. Bilingual Situation Briefing Leaderboard (`en` + `tl`, Frozen `2025 W52` Snapshot)

| Model | EN Pass | TL Pass | Numeric Fidelity | Date Cutoff | Causal Guard | Medical Safety (EN / TL) | Lang Check (EN / TL) | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **`deterministic_template_v1`** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.03 |
| `nanbeige_4_3_3b` | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 / 0.000 | 0.333 / 0.333 | 20,427.49 |
| `muse_glimmer_1_5_30b` | 0.000 | 0.333 | 1.000 | 1.000 | 1.000 | 0.000 / 0.333 | 1.000 / 1.000 | 10,661.55 |

Notes: `muse_glimmer_1_5_30b` achieved 1.0000 numeric exact match (catching Taglish `noisy_06`) but logged 9 mismatch entries across 6 documents (schema/abstention drift) and echoed the negated prompt term `"dosage"`, failing substring medical-safety checks on EN (3/3) and TL (2/3). `qwen4_35b_a3b` failed cleanly inside its isolated subprocess: `HTTPError: 500 Server Error: Internal Server Error for url: http://127.0.0.1:37397/v1/chat/completions`. Zero-shot `Nanbeige4.3-3B` degraded on Tagalog (`en`/`zh` text-only training profile) as hypothesized.
