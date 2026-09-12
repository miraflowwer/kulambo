# v0.1 machine audit

Status: **PASS**

## Weekly index resolution

**DATASET_FIXED_52_BLOCK_INDEX**

QC has 16 complete 1..52 year blocks; every Regional region-year is 1..52; no WN=53 exists. Treat WN as the workbook's fixed weekly block index, not as a strict ISO-week key.

## Core counts

- QC workbook rows: 832
- Regional workbook rows: 7,072
- Multi-setting workbook rows: 3,216
- Barangay yearly rows: 142
- Official Quezon City PSGC barangays: 142
- Crosswalk matches: 142/142

## Outputs

- `checksums.csv` — SHA-256 and byte size for audited source files
- `missingness.csv` — workbook cell missingness by sheet/column
- `barangay_crosswalk.csv` — dataset-to-PSGC mapping
- `weekly_*.csv` — year/group week-key diagnostics
- `audit.json` — machine-readable audit result
