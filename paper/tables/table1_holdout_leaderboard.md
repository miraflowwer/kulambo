# Table 1: Single-Shot 2024-2025 Holdout Leaderboard (`d = 0`)

Protocol commit `377055b` | Split manifest SHA-256 `86135417a874...` | Binding local deployment winner: `lightgbm@retrospective_zero` | Covers all 8 evaluated models (11 `d = 0` regime entries).

| Rank | Model (`model@regime`) | Browser Deployable | WIS (1-4) | WIS (5-8) | Cov80 | Cov90 | MASE | WAPE | Epi PR-AUC (Std) | COVID-excl Recall | COVID-excl FA/yr |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `chronos2@holdout_delay_0`* | No (server-only) | 23.81 | 37.41 | 79.8% | 88.5% | 0.769 | 24.2% | 0.917 | 1.000 | 0.500 |
| 2 | **`lightgbm@retrospective_zero` (winner)** | Yes | 27.08 | 45.35 | 75.5% | 85.3% | 0.767 | 24.1% | 0.920 | 1.000 | 0.500 |
| 3 | `ridge@retrospective_zero` | Yes | 27.20 | 41.94 | 67.5% | 83.2% | 0.751 | 23.6% | 0.919 | 1.000 | 0.500 |
| 4 | `lightgbm@no_weather` | Yes | 28.08 | 47.32 | 68.8% | 80.3% | 0.771 | 24.2% | 0.897 | 1.000 | 0.500 |
| 5 | `ridge@no_weather` | Yes | 28.79 | 43.68 | 66.8% | 80.0% | 0.807 | 25.4% | 0.913 | 1.000 | 0.500 |
| 6 | `xgboost@no_weather` | Yes | 31.93 | 52.42 | 61.5% | 73.1% | 0.835 | 26.3% | 0.859 | 1.000 | 0.500 |
| 7 | `xgboost@retrospective_zero` | Yes | 32.39 | 50.20 | 54.1% | 68.5% | 0.829 | 26.1% | 0.877 | 1.000 | 0.500 |
| 8 | `kulambo_tl@holdout_delay_0` | Yes | 33.29 | 57.92 | 66.8% | 82.2% | 1.017 | 32.0% | 0.869 | 1.000 | 0.625 |
| 9 | `bilstm@holdout_delay_0` | No (server-only) | 35.80 | 59.87 | 60.6% | 76.9% | 1.075 | 33.8% | 0.871 | 1.000 | 0.625 |
| 10 | `ets@holdout_delay_0` | Yes | 38.16 | 48.82 | 74.0% | 80.0% | 1.070 | 33.7% | 0.853 | 1.000 | 0.500 |
| 11 | `seasonal_naive@holdout_delay_0` | Yes | 63.72 | 65.03 | 57.7% | 68.8% | 1.769 | 55.6% | 0.659 | 0.000 | 0.000 |

*\*Contamination audit disclosure:* `amazon/chronos-2` (~120M params, Apache-2.0) is a server-side foundation model whose pre-training corpus cutoff relative to 2024-2025 Quezon City / OpenDengue data cannot be verified as strictly zero-exposure, and its weight footprint excludes browser-only deployment.

Paired circular block bootstrap (`L_boot = 8`, `B = 10,000`, `Kulambo-TL - comparator`, negative favors `Kulambo-TL`): vs `LightGBM@retrospective_zero` `+6.06 [-2.17, +16.12]`; vs `BiLSTM` `-2.58 [-5.51, -0.09]`; vs `SeasonalNaive52` `-30.81 [-54.24, -9.38]`.
