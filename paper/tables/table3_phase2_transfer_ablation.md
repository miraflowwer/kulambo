# Transfer-Learning and Weather Comparison, 2021-2023 Development Years

| Model | Training data | Weather | Mean WIS of five runs | SD | Combined WIS, weeks 1-4 | Combined WIS, weeks 5-8 | 80% range coverage | 90% range coverage |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Kulambo-TL, chosen** | PH + Intl, then QC | No | 7.158 | 0.098 | 7.025 | 10.752 | 71.2% | 85.3% |
| Kulambo-TL | QC only | No | 7.747 | 0.229 | 7.303 | 11.546 | 73.2% | 88.9% |
| Kulambo-TL | QC only | Yes | 8.260 | 0.464 | 7.786 | 11.591 | 63.6% | 81.9% |
| BiLSTM | QC only | Yes | 8.840 | 0.892 | 8.408 | 11.741 | 65.2% | 84.9% |
| Kulambo-TL | PH, then QC | Yes | 8.923 | 0.360 | 8.677 | 12.752 | 74.4% | 91.8% |
| Kulambo-TL | PH + Intl, then QC | Yes | 8.985 | 0.415 | 8.763 | 13.326 | 75.8% | 90.2% |
| BiLSTM | PH + Intl, then QC | Yes | 10.872 | 2.432 | 9.986 | 14.021 | 80.4% | 93.6% |

*Note.* QC is Quezon City, PH is 16 Philippine regions outside Metro Manila, and Intl is seven settings outside the Philippines. The combined forecast averages five training runs that differ only in their random seed. SD is the standard deviation across those runs.
