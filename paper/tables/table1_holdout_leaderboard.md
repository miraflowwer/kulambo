# Full 2024-2025 Holdout Results With No Reporting Delay

| Rank | Model | Runs in browser | WIS, weeks 1-4 | WIS, weeks 5-8 | 80% range coverage | 90% range coverage | MASE | WAPE |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Chronos-2\* | No | 23.81 | 37.41 | 79.8% | 88.5% | 0.769 | 24.2% |
| 2 | **LightGBM (weather), selected** | Yes | 27.08 | 45.35 | 75.5% | 85.3% | 0.767 | 24.1% |
| 3 | Ridge (weather) | Yes | 27.20 | 41.94 | 67.5% | 83.2% | 0.751 | 23.6% |
| 4 | LightGBM (no weather) | Yes | 28.08 | 47.32 | 68.8% | 80.3% | 0.771 | 24.2% |
| 5 | Ridge (no weather) | Yes | 28.79 | 43.68 | 66.8% | 80.0% | 0.807 | 25.4% |
| 6 | XGBoost (no weather) | Yes | 31.93 | 52.42 | 61.5% | 73.1% | 0.835 | 26.3% |
| 7 | XGBoost (weather) | Yes | 32.39 | 50.20 | 54.1% | 68.5% | 0.829 | 26.1% |
| 8 | Kulambo-TL | Yes | 33.29 | 57.92 | 66.8% | 82.2% | 1.017 | 32.0% |
| 9 | BiLSTM | No | 35.80 | 59.87 | 60.6% | 76.9% | 1.075 | 33.8% |
| 10 | ETS | Yes | 38.16 | 48.82 | 74.0% | 80.0% | 1.070 | 33.7% |
| 11 | Same week last year | Yes | 63.72 | 65.03 | 57.7% | 68.8% | 1.769 | 55.6% |

*Note.* Eight models give eleven entries because three were run with and without weather. Coverage, MASE, and WAPE are for weeks 1 to 4, over 416 forecasts per entry. \*Chronos-2 may have seen part of the holdout period during its own training; this could not be checked.
