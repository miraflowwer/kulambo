# Licensing Matrix (`Kulambo` & `Kulambo-TL`)

Verified against upstream APIs, primary pages, and **extracted local archive `LICENSE` text** on **2026-12-21**.

| Asset | Source / Identifier | Declared License | Redistribution Rule | Attribution Requirement | Status |
|---|---|---|---|---|---|
| `Kulambo` source code | `src/`, `scripts/`, `tests/`, `web/` | **MIT** | Redistributable | Retain copyright notice | Verified |
| Technical whitepaper & original docs | `paper/`, `docs/` | **CC-BY-4.0** | Redistributable | Cite author & repository | Verified |
| UPRI-NOAH dengue + meteorological dataset | `10.5281/zenodo.21978184` (v1.1.0, `sha256:f9f6f85e...9a412`) | **Internal `LICENSE`: Project NOAH Open Data License (`ODC-ODbL v1.0`)** (Zenodo API metadata erroneously lists `cc-by-4.0`) | **LOCKED: Script-reproducible only.** Never commit raw archives or merged derived UPRI-NOAH CSVs. | Cite Pelitro et al. (2026) + DOI + Project NOAH + underlying IMERG/ERA5/PAGASA/CHIRPS/MERRA-2/OpenDengue | **LOCKED (ODC-ODbL v1.0)** |
| OpenDengue Raw V1.4 | `10.6084/m9.figshare.24259573` | **CC-BY-4.0** | Scripts preferred; cite source per row via `sourcedata_V1.4.csv` | Cite Clarke et al. (*Sci Data* 2024) + Figshare V1.4 DOI | Verified |
| OpenDengue Gap-Filled V1.0.1 | `10.5281/zenodo.23973357` | Verify Zenodo record | **Excluded from targets** (citation only) | Cite Lim et al. (*Nature* 2026) | Citation only |
| Open-Meteo Historical Weather API (ERA5) | `10.5281/zenodo.7970649` | **CC-BY-4.0** (data); AGPLv3 (API server code, not bundled) | Cached locally only; query spec committed | Display link `Weather data by Open-Meteo.com` beside displayed data + Copernicus C3S note | Verified |
| PSA PSGC 2Q 2026 & 2024 POPCEN tables | `PSGC-2Q-2026-Publication-Datafile.csv` (QC `3,084,270`, 142 barangays) | Public government statistics (PSA) | Stored strictly in gitignored `data/raw/psa/`; SHA-256 pinned in `sources.lock.json` | Cite Philippine Statistics Authority (2024 POPCEN / PSGC 2Q 2026) | Verified locally |
| Quezon City spatial boundary files | `DC_Regional-Brgy.7z.*` inside UPRI-NOAH | Inherits **ODC-ODbL v1.0** from archive | Never commit raw `.7z` archives; inspect internal shapefile attribution before web GeoJSON export | Attribute Project NOAH + PSA/NAMRIA/GADM | **LOCKED (ODC-ODbL v1.0)** |
| Amazon Chronos-2 | `amazon/chronos-2` (`arXiv:2510.15821`) | **Apache-2.0** | Weights downloaded at runtime; never committed | Cite Ansari et al. (2025) | Verified |
| Meta Muse Glimmer 1.5 (30B) | `meta-models/Muse-Glimmer-1.5-30B` | **Apache-2.0** | Phase 4 eval only; never hosted in static web app | Cite Meta Superintelligence Labs model card | Verified |
| Qwen4-35B-A3B (56.8B BF16 total) | `Qwen/Qwen4-35B-A3B` | **Apache-2.0** | Phase 4 eval only; never hosted in static web app | Cite Qwen model card | Verified |
| Nanbeige4.3-3B | `Nanbeige/Nanbeige4.3-3B` | **Apache-2.0** | Phase 4 eval only (`en`/`zh` text-only); never hosted in static web app | Cite Nanbeige model card | Verified |
| Hanken Grotesk typeface (web interface) | [`marcologous/hanken-grotesk`](https://github.com/marcologous/hanken-grotesk), packaged by `@fontsource-variable/hanken-grotesk` | **SIL OFL 1.1** | Served locally as WOFF2 subsets with the license text | Copyright 2021 The Hanken Grotesk Project Authors; [`hanken-grotesk-OFL.txt`](../web/public/licenses/hanken-grotesk-OFL.txt) | Verified |
| Instrument Serif Italic typeface (web interface) | [`Instrument/instrument-serif`](https://github.com/Instrument/instrument-serif), packaged by `@fontsource/instrument-serif` | **SIL OFL 1.1** | Served locally as a WOFF2 subset with the license text | Copyright 2022 The Instrument Serif Project Authors; [`instrument-serif-OFL.txt`](../web/public/licenses/instrument-serif-OFL.txt) | Verified |
| Lucide icons (web interface) | [`lucide-icons/lucide`](https://github.com/lucide-icons/lucide), packaged by `lucide-react` | **ISC** (some icons derive from Feather, **MIT**) | Only the icons used are bundled, with the license text | Copyright Lucide Icons and Contributors; Copyright Cole Bemis; [`lucide-ISC.txt`](../web/public/licenses/lucide-ISC.txt) | Verified |
| Demo video music and sound effects | [Another August](https://opengameart.org/content/another-august) by The Cynic Project; effects by [Kenney](https://kenney.nl) and pyranostudios, each listed in [`CREDITS.md`](../web/voiceover/sounds/CREDITS.md) | **CC0 1.0** | Source files kept beside the script that mixes them, and mixed into the video | None required; credited in `CREDITS.md` | Verified |
| Grade 12 SVEIR PDF | Local reference only | Author personal academic PDF (contains PII) | **Strictly excluded & gitignored** | Referenced in `docs/GRADE12_AUDIT.md` without personal data | Isolated |

## Confirmed License Conflict & Locked Redistribution Rule

Inspected directly at `data/raw/upri_noah/dengue-environmental-dataset-main/LICENSE` on **2026-12-21**:
- The bundled file is the **Project NOAH Open Data License**, explicitly stating:
  *"open data licensed under the Open Data Commons Open Database License (ODC-ODbL)... https://opendatacommons.org/licenses/odbl/1.0/. If you alter or build upon our data, you may only distribute the result under the same license (ODC-ODbL)."*
- Zenodo API metadata (`10.5281/zenodo.21978184`) separately declares `cc-by-4.0`.
- **Policy Decision (LOCKED):** Treat the stricter internal **ODC-ODbL v1.0** share-alike terms as binding. Therefore:
  1. `Kulambo` is **strictly script-reproducible only** (`data/raw/`, `data/interim/`, `data/processed/`, `data/restricted/` gitignored).
  2. **Zero** raw or merged derived UPRI-NOAH CSV/XLSX/7z files may be committed to Git or bundled into public datasets.
  3. Only reproducible fetch/parse scripts (`src/kulambo/data/`), aggregate model evaluation metrics, and non-reconstructing forecast artifacts may be published under MIT / CC-BY-4.0.
