# Outbreak-Warning Results, 2024-2025 Holdout

| Model | Episodes found | Found 2 or more weeks early | False alarms per year | Median lead (weeks) | PR-AUC | False alarms per year, 2020-2021 left out | Median lead, 2020-2021 left out |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chronos-2\* | 1.000 | 0.500 | 0.750 | 2.00 | 0.917 | 0.500 | -1.50 |
| LightGBM (weather) | 0.750 | 0.250 | 0.625 | 0.62 | 0.920 | 0.500 | -2.00 |
| Ridge (weather) | 0.625 | 0.000 | 0.500 | -0.12 | 0.919 | 0.500 | -1.00 |
| LightGBM (no weather) | 0.625 | 0.125 | 0.625 | 0.00 | 0.897 | 0.500 | -2.50 |
| Ridge (no weather) | 1.000 | 0.500 | 0.500 | 1.62 | 0.913 | 0.500 | -1.00 |
| XGBoost (no weather) | 0.750 | 0.250 | 0.500 | 1.50 | 0.859 | 0.500 | -2.75 |
| XGBoost (weather) | 0.875 | 0.375 | 1.000 | 2.75 | 0.877 | 0.500 | -2.00 |
| Kulambo-TL | 1.000 | 0.500 | 1.000 | 3.62 | 0.869 | 0.625 | -2.75 |
| BiLSTM | 1.000 | 0.500 | 1.000 | 3.50 | 0.871 | 0.625 | -3.00 |
| ETS | 1.000 | 0.500 | 1.000 | 0.50 | 0.853 | 0.500 | -3.00 |
| Same week last year | 0.500 | 0.000 | 0.000 | -18.50 | 0.659 | 0.000 | none |

*Note.* Each value averages the 1, 2, 3, and 4 week forecasts. The standard threshold uses the previous five years and gives two epidemic episodes. Leaving out 2020 and 2021 gives one. A negative lead means the alert came after the episode began.
