# Table 3: Phase 2 Stage 2 Transfer & Weather Factorial Ablation (`dev 2021-2023`)

Architecture tier: `small` | Context length `L = 26` weeks | Seeds: `[42, 101, 202, 303, 404]` | Dev winning variant: `kulambo_tl_ph17_ms_to_qc_no_weather`.

| Model Variant | Transfer Scope | Channels | Seed Mean WIS (1-4) +/- SD | Ens WIS (1-4) | Ens WIS (5-8) | Cov80 | Cov90 | MASE | WAPE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`kulambo_tl_ph17_ms_to_qc_no_weather`** | PH17+MS -> QC | 4-ch no_weather | 7.158 +/- 0.098 | 7.025 | 10.752 | 71.2% | 85.3% | 0.1954 | 22.2% |
| `kulambo_tl_qc_only_no_weather` | QC-only | 4-ch no_weather | 7.747 +/- 0.229 | 7.303 | 11.546 | 73.2% | 88.9% | 0.2041 | 23.2% |
| `kulambo_tl_qc_only` | QC-only | 12-ch weather | 8.260 +/- 0.464 | 7.786 | 11.591 | 63.6% | 81.9% | 0.2204 | 25.0% |
| `bilstm_qc_only` | QC-only | 12-ch weather | 8.840 +/- 0.892 | 8.408 | 11.741 | 65.2% | 84.9% | 0.2393 | 27.2% |
| `kulambo_tl_ph17_to_qc` | PH17 -> QC | 12-ch weather | 8.923 +/- 0.360 | 8.677 | 12.752 | 74.4% | 91.8% | 0.2584 | 29.3% |
| `kulambo_tl_ph17_ms_to_qc` | PH17+MS -> QC | 12-ch weather | 8.985 +/- 0.415 | 8.763 | 13.326 | 75.8% | 90.2% | 0.2577 | 29.2% |
| `bilstm_ph17_ms_to_qc` | PH17+MS -> QC | 12-ch weather | 10.872 +/- 2.432 | 9.986 | 14.021 | 80.4% | 93.6% | 0.3219 | 36.5% |

Factorial contrast: adding 12-channel cross-region meteorological inputs caused negative transfer (`8.260` QC-only to `8.985` PH17+MS, `+0.725` WIS). Removing weather channels reversed transfer to strongly positive (`7.747` QC-only to `7.158` PH17+MS, `-0.589` WIS), motivating the dynamics-only neural configuration locked for holdout.
