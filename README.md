# Dengue SEIR-QC

[![Study area](https://img.shields.io/badge/study%20area-Quezon%20City-0b7285)](#data)
[![Data period](https://img.shields.io/badge/data-2010--2025-2b8a3e)](#data)
[![Model](https://img.shields.io/badge/model-SEIR--SEI-6f42c1)](#scientific-model)
[![Code license](https://img.shields.io/badge/code%20license-Apache%202.0-blue)](#license)
[![Dataset license](https://img.shields.io/badge/dataset-ODbL%201.0-orange)](#license)

A local dengue transmission simulation engine for Quezon City, Philippines,
with optional provisional climate forcing.

Release status: the v1.0 engine contract is implemented, but the saved QC
episode validation artifact currently has a FAIL research-grade gate. The
artifact is exploratory evidence and must not be cited as a passed forecast
validation release.

Dengue SEIR-QC represents dengue transmission as a connected human and mosquito system. It combines weekly dengue surveillance with weather and demographic data so that transmission can change with environmental conditions.

## Scientific model

The engine represents humans with an SEIR model:

$$
S_h \rightarrow E_h \rightarrow I_h \rightarrow R_h
$$

where:

- $S_h$ is the susceptible human population
- $E_h$ is the exposed human population, infected but not yet infectious
- $I_h$ is the infectious human population
- $R_h$ is the recovered human population

Mosquitoes use an SEI model:

$$
S_m \rightarrow E_m \rightarrow I_m
$$

where:

- $S_m$ is the susceptible mosquito population
- $E_m$ is the exposed mosquito population, infected but not yet infectious
- $I_m$ is the infectious mosquito population

Dengue transmission connects the two populations through mosquito bites. Infectious mosquitoes can infect susceptible humans, while susceptible mosquitoes can become infected after biting infectious humans.

$$
I_m \rightarrow S_h
$$

$$
I_h \rightarrow S_m
$$

Climate variables can affect selected mosquito-side or transmission processes when supported by biological evidence. Available environmental variables include rainfall, temperature, relative humidity, pressure, vapor-pressure measures, and specific humidity.

Reported dengue cases are treated as observations of the transmission process. They are not assumed to be identical to the infectious-human compartment.

## Data

The main Quezon City dataset contains **832 weekly records from 2010 through 2025**. It combines dengue surveillance with environmental measurements and derived weather variables.

The available data include:

- weekly confirmed and probable dengue cases in Quezon City
- NASA GPM IMERG rainfall
- ERA5-Land temperature and relative humidity
- ERA5-Land pressure and derived humidity variables where available
- PAGASA reference weather observations where available
- annual dengue totals for all 142 Quezon City barangays
- Philippine Statistics Authority geographic and 2024 population reference data

The barangay dengue data are annual and do not provide observed weekly transmission for individual barangays. Years 2020 and 2021 are flagged in the source dataset because dengue surveillance during the COVID period may not be directly comparable with other years.

Detailed data definitions, coverage, provenance, and known limitations are documented in [docs/DATA_MANIFEST.md](docs/DATA_MANIFEST.md).

The dengue and environmental dataset is distributed through Zenodo and Project NOAH. Its dataset citation is:

> Matavia, T. O., Pelitro, K. J., Soriano, K., Garcia, G. M., Manzano, J. F., Bilbao, K., Delos Angeles, A. J., Cruz, R., Lagmay, A. M., & Bandoy, D. J. D. (2026). *Weekly dengue incidence linked to meteorological variables at city, regional, and multi-setting scales* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.19448854

The dataset documentation also identifies an associated data descriptor for citation when available. Original source documentation is included at [`data/aug2026-upri-noah-dengue-environmental-dataset-main/README.md`](data/aug2026-upri-noah-dengue-environmental-dataset-main/README.md).

Philippine Standard Geographic Code and population reference data are sourced from the **Philippine Statistics Authority (PSA)**.

## Outputs

The engine is designed to produce:

- human SEIR compartment time series
- mosquito SEI compartment time series
- weekly infection flows
- model-based reported-case estimates
- climate-sensitive transmission trajectories

These outputs support population-level analysis of dengue transmission over time. The engine does not predict whether a specific person will become infected.

## Scope and limitations

Dengue SEIR-QC is centered on Quezon City and uses city-level weekly surveillance as its main epidemiological time series.

Important data limits include:

- reported dengue cases can differ from the true number of infections
- the main Quezon City rainfall series uses one IMERG grid cell at the city centroid
- the exact PAGASA station is not identified in the source workbook
- some pressure and specific-humidity values are missing near the end of 2025
- barangay dengue observations are annual rather than weekly
- weather associations do not by themselves establish a biological cause

Dengue SEIR-QC is a research simulation system. It is not an operational public-health forecasting service and does not replace official health guidance or surveillance decisions.

## Validation status

The v1.0 episode validation gate is FAIL. One of 14 qualifying fitted
episodes beat a simple train-mean baseline on held-out weekly cases. The
saved evidence lives in `reference/qc_episodes_fit.json`.

A follow-up diagnostic profiles the transmission product
`beta_mh * beta_hm` instead of fitting both coefficients separately. It
uses every qualifying episode selected by
`scripts/fit_qc_episodes.py:select_episodes`, both named reporting
scenarios (`low_reporting_sensitivity` rho 0.05 and `hospital_biased` rho
0.20), and beta-ratio sensitivity values 0.1, 1.0, and 10.0. The complete
grid is 84 profiles (14 episodes times 2 scenarios times 3 ratios) with
59 R0 points each, for 4,956 unique evaluations. The 28 primary ratio-1.0
profiles are the reused ratio-1.0 subset, not additional runs. No R0 above
1 can reproduce the observed episode size and timing together. Some
levels match the size and others match the timing, but none matches both at
the same level. The saved evidence is
`reference/qc_transmission_identifiability.json`, and
`docs/IDENTIFIABILITY.md` explains it in plain language. The gate stays
FAIL, and the diagnostic does not replace it. Rho 0.05 is sensitivity-only,
not an expansion-factor-derived estimate.

## Install and run

Requires Python 3.12 or later. Pinned verification versions live in
`requirements.lock`.

```
pip install -e .[dev]
python -m pytest tests/ -q
seir-qc demo
seir-qc run examples/baseline.json
seir-qc serve
python scripts/fit_qc_episodes.py
python scripts/profile_qc_transmission.py
```

The two script commands regenerate the saved validation evidence files.

`seir-qc serve` binds loopback (`127.0.0.1:8000`) and exposes the same
engine through `GET /health`, `GET /api/v1/baseline`,
`POST /api/v1/run`, and the static GUI at `/`.

## License

Original project code and project documentation are licensed under the [Apache License 2.0](LICENSE).

The bundled Project NOAH dengue environmental dataset is distributed under the **Open Data Commons Open Database License, ODC-ODbL 1.0**. Its original license is included with the dataset.

Third-party data retain their original licenses and attribution requirements. The repository's Apache license does not replace those terms.
