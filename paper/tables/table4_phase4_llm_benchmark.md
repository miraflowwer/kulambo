# Rule-Based Tools and Open-Weights Language Models

## A. Reading 24 synthetic bulletins

| Method | Field F1 | Exact numbers | Correct blanks | Conflicts caught | Time per bulletin (ms) |
|---|---:|---:|---:|---:|---:|
| Written rules | 0.9975 | 0.9861 | 0.9836 | 1.0000 | 0.34 |
| Muse-Glimmer-1.5-30B | 0.9596 | 1.0000 | 0.9667 | 1.0000 | 3,644.97 |

## B. Writing three English and three Tagalog briefs

| Method | English pass rate | Tagalog pass rate | Numbers kept | Data cutoff stated | No causal claims | Medical wording (English / Tagalog) | Language check (English / Tagalog) | Time per brief (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed templates | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.03 |
| Nanbeige4.3-3B | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 / 0.000 | 0.333 / 0.333 | 20,427.49 |
| Muse-Glimmer-1.5-30B | 0.000 | 0.333 | 1.000 | 1.000 | 1.000 | 0.000 / 0.333 | 1.000 / 1.000 | 10,661.55 |

*Note.* All runs used one NVIDIA A100 A100 cloud GPU session of 9.97 minutes. Qwen4-35B-A3B was also tried, but its server returned an error and produced no scores.
