# Reporting-Delay Results, 2024-2025 Holdout

| Model | WIS, no delay | WIS, 1 week | WIS, 2 weeks | Change, 0 to 2 weeks | Change (%) |
|---|---:|---:|---:|---:|---:|
| Chronos-2\* | 23.81 | 27.83 | 31.55 | +7.75 | +32.6% |
| LightGBM (weather) | 27.08 | 32.72 | 37.90 | +10.82 | +39.9% |
| Ridge (weather) | 27.20 | 31.70 | 35.86 | +8.66 | +31.8% |
| XGBoost (weather) | 32.39 | 39.09 | 44.57 | +12.18 | +37.6% |
| Kulambo-TL | 33.29 | 39.60 | 47.48 | +14.19 | +42.6% |
| BiLSTM | 35.80 | 43.69 | 49.53 | +13.72 | +38.3% |
| ETS | 38.16 | 39.77 | 48.31 | +10.16 | +26.6% |
| Same week last year | 63.72 | 64.08 | 64.43 | +0.70 | +1.1% |

*Note.* Rows are ordered by the score with no delay. Models marked (weather) also received weather data one week late in the 1-week and 2-week settings. The other models use case counts only. Changes are computed before rounding. \*See the note on Chronos-2 under the full holdout results.
