# Data Manifest

This manifest records the datasets, provenance, coverage, project role, licensing, and known limitations used by Dengue SEIR-QC.

## 1. Data handling

Files under `data/` are treated as source data or source documentation. Source files remain unchanged. Cleaning, filtering, joins, unit conversion, imputation, and other transformations are performed by code and written to separate processed-data outputs.

The repository's Apache License 2.0 applies to original project code and documentation. Third-party datasets retain their original licenses, attribution requirements, and redistribution terms.

## 2. Inventory

| File or folder | Contents | Project role |
|---|---|---|
| `data/PSGC-2Q-2026-Publication-Datafile.csv` | Philippine Standard Geographic Code publication data | Administrative geography and 2024 population reference |
| `data/PSGC-2Q-2026-Metadata.csv` | PSGC source, publication, contact, and use information | Provenance and attribution |
| `data/PSGC-2Q-2026-Notes.csv` | PSGC field notes and population notes | PSGC interpretation |
| `data/aug2026-upri-noah-dengue-environmental-dataset-main/Dengue_Environmental Vars_Dataset.xlsx` | Weekly dengue and environmental data | Primary epidemiological and climate source |
| `data/aug2026-upri-noah-dengue-environmental-dataset-main/QC_YearlyData-Barangay(CSV).csv` | Annual dengue totals for 142 Quezon City barangays | Spatial description and annual hotspot context |
| `data/aug2026-upri-noah-dengue-environmental-dataset-main/PH_REGIONS-DC.csv` | Annual dengue totals for 17 Philippine regions | Regional context |
| `data/aug2026-upri-noah-dengue-environmental-dataset-main/DC_Regional-Brgy.7z.001` | First part of the spatial archive | Mapping support |
| `data/aug2026-upri-noah-dengue-environmental-dataset-main/DC_Regional-Brgy.7z.002` | Second part of the spatial archive | Mapping support |
| `data/aug2026-upri-noah-dengue-environmental-dataset-main/Dengue_Environmental Vars_Validation.R` | Source validation workflow | Input-data quality reference |
| `data/aug2026-upri-noah-dengue-environmental-dataset-main/environmental_validation_report.xlsx` | Source environmental validation report | Supporting data-quality evidence |
| `data/aug2026-upri-noah-dengue-environmental-dataset-main/README.md` | Source dataset documentation | Variable definitions, provenance, and limitations |
| `data/aug2026-upri-noah-dengue-environmental-dataset-main/LICENSE` | Project NOAH Open Data License text | Third-party dataset license |

## 3. Quezon City weekly dataset

The primary research input is the `QC Data` sheet in `Dengue_Environmental Vars_Dataset.xlsx`. The source documentation records 832 weekly observations from 2010 through 2025.

### Main fields

| Field | Meaning | Unit or type | Coverage |
|---|---|---|---|
| `YR` | Calendar year | Integer | 2010-2025 |
| `WN` | Week index used by the workbook | Integer | 832 rows |
| `DC_QC` | Weekly confirmed and probable dengue cases | Cases per week | 832 rows |
| `RF_NASA` | NASA GPM IMERG rainfall at one Quezon City centroid grid cell | mm/week | 832 rows |
| `RF_PAGASA` | PAGASA rainfall reference series | mm/week | 260 rows |
| `Temp_ERA5-Land` | Weekly mean temperature | degrees C | 832 rows |
| `TempMax_ERA5-Land` | Weekly mean of daily maximum temperature | degrees C | 832 rows |
| `TempMin_ERA5-Land` | Weekly mean of daily minimum temperature | degrees C | 832 rows |
| `RH_ERA5-Land` | Weekly mean relative humidity | percent | 832 rows |
| `RHMax_ERA5-Land` | Weekly mean of daily maximum relative humidity | percent | 832 rows |
| `RHMin_ERA5-Land` | Weekly mean of daily minimum relative humidity | percent | 832 rows |
| `Pressure_ERA5-Land` | Weekly mean surface pressure | hPa | 819 rows |
| `VaporPressureSat_ERA5-Land` | Saturation vapor pressure derived from temperature | hPa | Source-derived field |
| `VaporPressureAct_ERA5-Land` | Actual vapor pressure derived from temperature and humidity | hPa | Source-derived field |
| `SH_ERA5-Land` | Specific humidity derived from temperature, humidity, and pressure | g/kg | 819 rows |
| `Temp_PAGASA` | PAGASA temperature reference series | degrees C | 352 rows |
| `RH_PAGASA` | PAGASA relative humidity reference series | percent | 352 rows |
| `VaporPressureSat_PAGASA` | Saturation vapor pressure derived from PAGASA temperature | hPa | Source-derived field |
| `VaporPressureAct_PAGASA` | Actual vapor pressure derived from PAGASA temperature and humidity | hPa | Source-derived field |
| `SH_PAGASA` | Specific humidity derived from PAGASA temperature and humidity using ERA5-Land pressure | g/kg | PAGASA-source coverage |
| `FLAG_COVID` | Marks 2020-2021 records | 0 or 1 | 104 flagged rows |
| `FLAG_SINGLE_CELL_RF` | Marks the single-cell Quezon City IMERG rainfall method | 0 or 1 | 832 flagged rows |
| `FLAG_PLAUSIBILITY` | Marks a week-to-week dengue change above the source threshold | 0 or 1 | No Quezon City rows flagged in the source documentation |
| `FLAG_PRESSURE_SH_GAP` | Marks missing ERA5-Land pressure and specific humidity | 0 or 1 | 13 rows, 2025 weeks 40-52 |

## 4. Additional workbook sheets

`Regional Data` contains 7,072 weekly records for 17 Philippine administrative regions. Its documented period is 2016-2025, with 2020-2021 absent.

`Multi-Setting Data` contains 3,216 weekly records for eight dengue surveillance settings: Brazil, Colombia, Mexico, Peru, Philippines, Singapore, Sri Lanka, and Taiwan. Coverage differs by setting.

These sheets provide source comparison and broader context. They are not part of the primary Quezon City calibration dataset for the v1.0 engine.

## 5. Barangay dengue data

`QC_YearlyData-Barangay(CSV).csv` contains one row for each of 142 Quezon City barangays.

The main fields are:

- `ADM4_PCODE`, the geographic code used by the source file
- `Barangay`, the barangay name
- `DC_2010` through `DC_2025`, annual dengue case totals
- `DC_Mean`, mean annual dengue cases across the listed years

The file contains annual observations. It supports annual maps, descriptive hotspot analysis, and spatial context. It does not contain observed weekly barangay dengue counts, so weekly barangay transmission cannot be inferred directly from these observations.

The source file uses identifiers such as `PH1307404001`. The current PSA PSGC release uses a different code format. A verified crosswalk is required before the two identifier systems are joined in spatial analyses.

## 6. Spatial data

`DC_Regional-Brgy.7z.001` and `DC_Regional-Brgy.7z.002` form one split archive and are extracted together.

The source documentation describes Quezon City barangay boundaries and Philippine regional boundaries within the spatial package. These files provide geographic geometry for mapping and spatial description. They do not add weekly barangay-level climate or weekly barangay-level dengue observations.

## 7. Philippine Standard Geographic Code data

The PSGC files are published by the Philippine Statistics Authority.

The included metadata records:

- title: Philippine Standard Geographic Code
- originator: Philippine Statistics Authority
- publication date: 30 June 2026
- update schedule: quarterly
- access constraints: none
- use constraint: acknowledgement of the Philippine Statistics Authority as the source

The included notes state that the `2024 Population` field is based on the 2024 Census of Population. Geographic levels include region, province, municipality, barangay, district, and sub-municipality.

Within Dengue SEIR-QC, PSGC data provide administrative geography and population reference information. They are not a dengue surveillance source.

## 8. Provenance and citation

The dengue environmental dataset documents the following source families:

| Source | Data contribution |
|---|---|
| Quezon City Epidemiology and Surveillance Division, PIDSR | Quezon City dengue cases |
| Department of Health Epidemiology Bureau | Regional dengue cases |
| OpenDengue | Multi-setting dengue cases |
| NASA GPM IMERG | Rainfall |
| CHIRPS through HDX | Regional rainfall |
| ERA5-Land | Temperature, humidity, pressure-related variables, and selected rainfall fields |
| PAGASA | Quezon City reference weather observations |
| NASA MERRA-2 | Multi-setting temperature and specific humidity |

The dataset is distributed through Zenodo and Project NOAH. The citation recorded in the source documentation is:

> Matavia, T. O., Pelitro, K. J., Soriano, K., Garcia, G. M., Manzano, J. F., Bilbao, K., Delos Angeles, A. J., Cruz, R., Lagmay, A. M., & Bandoy, D. J. D. (2026). *Weekly dengue incidence linked to meteorological variables at city, regional, and multi-setting scales* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.19448854

The source documentation also identifies an associated data descriptor for citation when available.

PSGC and 2024 population reference data are attributed to the Philippine Statistics Authority.

## 9. Licensing

Original Dengue SEIR-QC code and documentation are licensed under Apache License 2.0.

The bundled Project NOAH dengue environmental dataset is distributed under the Open Data Commons Open Database License, ODC-ODbL 1.0. Its license requires attribution and includes share-alike conditions for altered or derived databases.

Source-specific terms for surveillance, meteorological, geographic, and demographic data remain in effect. The repository's Apache license does not replace those terms.

## 10. Model-relevant data limitations

1. Quezon City records from 2020-2021 are flagged because surveillance conditions may differ from other years.
2. `RF_NASA` for Quezon City is based on one 0.1 by 0.1 degree IMERG grid cell at the city centroid and does not represent barangay-level rainfall variation.
3. The exact PAGASA station is not identified in the workbook. PAGASA fields are reference observations rather than an independent ground-truth series.
4. `Pressure_ERA5-Land` and `SH_ERA5-Land` are missing for 2025 weeks 40-52. The source dataset retains these values as missing.
5. The source documentation contains a week-definition conflict. The Data Dictionary describes `WN` as an ISO epidemiological week number, while the Dataset Summary describes continuous seven-day blocks with rare 53rd blocks folded into week 52.
6. `RF_PAGASA` is present in the Quezon City data but has no matching row in the source workbook Data Dictionary.
7. Correlations and lag screens in the source validation workflow are descriptive and do not establish causal climate effects.
8. Agreement between environmental products measures concordance and does not establish that either product is correct.
9. Annual barangay totals do not provide observed weekly barangay case counts.
10. Current PSGC codes and older `ADM4_PCODE` identifiers require a verified crosswalk before joint spatial use.

## 11. Data roles

| Data source | Role in the v1.0 engine |
|---|---|
| Weekly `DC_QC` | Primary epidemiological target |
| Quezon City environmental variables | Candidate climate inputs with documented units and coverage |
| Annual barangay dengue totals | Spatial description and annual hotspot context |
| Barangay boundaries | Mapping geometry |
| PSA PSGC and 2024 population | Administrative and demographic reference |
| Regional and multi-setting workbook sheets | Context and optional robustness analysis |
| Source validation script and report | Evidence about input-data quality, not validation of the SEIR-SEI engine |

Final climate forcing variables are defined in the model specification rather than in this manifest.

## 12. Verification status

| Item | Status |
|---|---|
| Source workbook sheet names and documented row counts | Documented by the source dataset; independent pipeline verification pending |
| Quezon City year-week uniqueness | Documented as 832 weekly rows; independent pipeline verification pending |
| Source-file checksums | Recorded and verified in `audit/v0.1/checksums.csv` using the canonical text-byte policy |
| Missing-value counts | Documented by the source dataset; independent pipeline verification pending |
| 142-barangay code crosswalk | Required before combined PSGC and dengue spatial analysis |
| Week-index interpretation | Fixed 52-block dataset index `WN`, not a strict ISO-week key; climate-lag use still requires a separately selected forcing source |
| Primary climate variables | Not fixed in the data manifest; defined by the model specification |

## 13. Source records

The authoritative source records stored with the data are:

- `data/aug2026-upri-noah-dengue-environmental-dataset-main/README.md`
- `data/aug2026-upri-noah-dengue-environmental-dataset-main/LICENSE`
- `data/PSGC-2Q-2026-Metadata.csv`
- `data/PSGC-2Q-2026-Notes.csv`

This manifest summarizes project-relevant information from those records without replacing their original definitions, attribution requirements, or license terms.

## 14. Derived outputs

Regenerated by code, never edited by hand:

- audit/v0.1/ (checksums, missingness, crosswalk, weekly diagnostics, audit.json) from scripts/audit_v0_1.py; verify with python scripts/audit_v0_1.py --check.
- reference/baseline_56d.json from seir-qc demo (canonical synthetic baseline).
- reference/qc_episodes_fit.json from scripts/fit_qc_episodes.py (per-year episode fits, 40-week fit plus 12-week holdout, seeds 11/22/33; boundary condition R_h 0 recorded as analysis choice, not biology).
- reference/qc_transmission_identifiability.json from scripts/profile_qc_transmission.py (episode profile of the transmission product beta_mh * beta_hm over an R0 grid of 0.10 to 3.00; every qualifying episode from scripts/fit_qc_episodes.py:select_episodes; rho fixed to the low-reporting sensitivity 0.05 and hospital-biased 0.20 scenarios; full beta-ratio sensitivity at 0.1, 1.0, and 10.0; diagnostic conclusion and prior-bound match counts recorded separately from the unchanged FAIL gate).
- docs/IDENTIFIABILITY.md explains the transmission product profile in plain language and lists what the result does and does not show.
