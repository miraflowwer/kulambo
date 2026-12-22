# Reporting-Delay Sensitivity (`d = 0, 1, 2` Weeks, Holdout 2024-2025)

Weather-enabled tabular models span `retrospective_zero (0, 0)`, `min_realistic (1, 1)`, and `conservative_lgu (2, 1)`. Neural, foundation, and univariate models ran weather-free under `holdout_delay_{0,1,2}`.

| Model | `d = 0` WIS (1-4) | `d = 1` WIS (1-4) | `d = 2` WIS (1-4) | Lag Cost (`d=2 - d=0`) | Relative Increase |
|---|---:|---:|---:|---:|---:|
| SeasonalNaive52 | 63.72 | 64.08 | 64.43 | +0.70 | +1.1% |
| Ridge (weather) | 27.20 | 31.70 | 35.86 | +8.66 | +31.8% |
| LightGBM (weather) | 27.08 | 32.72 | 37.90 | **+10.82** | **+39.9%** |
| XGBoost (weather) | 32.39 | 39.09 | 44.57 | +12.18 | +37.6% |
| Kulambo-TL | 33.29 | 39.60 | 47.48 | +14.19 | +42.6% |
| BiLSTM | 35.80 | 43.69 | 49.53 | +13.72 | +38.3% |
| ETS | 38.16 | 39.77 | 48.31 | +10.16 | +26.6% |
| Chronos-2* | 23.81 | 27.83 | 31.55 | +7.75 | +32.6% |

Key operational takeaway: cutting surveillance lag from 2 weeks to 0 weeks saves **10.82 WIS** for `LightGBM` (37.90 to 27.08). Under realistic lag, `Ridge` overtakes `LightGBM` at both `d = 1` (31.70 vs 32.72) and `d = 2` (35.86 vs 37.90).

*\*Requires `Chronos-2` pre-training contamination audit disclosure given with the full holdout results.*
