<div align="center">

<h1>Kulambo</h1>

<p><strong>Leakage-proof probabilistic dengue forecasting, reporting-delay analysis, and zero-backend civic early warning for Quezon City, Philippines.</strong></p>

<p>
  <a href="https://kulambo.pages.dev">
    <img src="https://img.shields.io/badge/LIVE_DEMO-kulambo.pages.dev-0F5C5C?style=for-the-badge&logo=cloudflarepages&logoColor=white" alt="Open Live Demo on Cloudflare Pages" />
  </a>
</p>

<p>
  <a href="paper/kulambo_whitepaper.md"><img src="https://img.shields.io/badge/Whitepaper-CC--BY--4.0-57606A?style=flat-square" alt="Whitepaper CC-BY-4.0" /></a>
  <a href="docs/LICENSING_MATRIX.md"><img src="https://img.shields.io/badge/Code-MIT-0F5C5C?style=flat-square" alt="MIT License" /></a>
  <a href="docs/DATA_RECONCILIATION.md"><img src="https://img.shields.io/badge/UPRI--NOAH-ODC--ODbL_v1.0-B45309?style=flat-square" alt="UPRI-NOAH ODC-ODbL v1.0" /></a>
  <a href="docs/HOLDOUT_2024_2025_FINDINGS.md"><img src="https://img.shields.io/badge/Holdout_2024--2025-Frozen_Single--Shot-171A1C?style=flat-square" alt="Frozen 2024-2025 Holdout" /></a>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-Kulambo--TL-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="https://lightgbm.readthedocs.io/"><img src="https://img.shields.io/badge/LightGBM-Winner-0F5C5C?style=for-the-badge" alt="LightGBM" /></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX_Runtime-WASM-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime" /></a>
  <a href="https://react.dev/"><img src="https://img.shields.io/badge/React_19_+_TS-Vite-61DAFB?style=for-the-badge&logo=react&logoColor=171A1C" alt="React and TypeScript" /></a>
</p>

<p>
  <a href="#results">Holdout Results</a> &bull;
  <a href="#run-locally">Run Locally</a> &bull;
  <a href="#what-i-learned">What I Learned</a> &bull;
  <a href="#documentation--deliverables">Docs &amp; Paper</a> &bull;
  <a href="#faq">FAQ</a>
</p>

</div>

---

Quezon City (`3,084,270` residents across `142` barangays, PSA 2024 POPCEN) declared a dengue outbreak on **February 15, 2025**. Verified matched-window QCESD/DOH counts record **`8,729` cases** from Jan 1 to Oct 7, 2025 (`+91%` YoY; `30` deaths) and **`7,869` cases** from Jan 1 to Nov 19, 2026 vs. **`10,743` cases** in the matched 2025 window (`-27%` YoY).

**Kulambo** evaluates multi-horizon probabilistic forecasting (`h = 1..4` primary, `h = 5..8` drop-off) under strict `available_at <= forecast_origin` gating and `0/1/2`-week reporting delays, then ships the empirically selected winner inside a **zero-backend Cloudflare Pages civic prototype** at `PHP 0 / month` with automatic device tiering, verified bilingual English/Tagalog situation briefs, and client-side RA 10173 PII blocking.

> **V1 Capstone Retirement Note:** This independent Quezon City University research project evolves the author's solo Grade 12 Lagro High School STEM capstone on measles SVEIR compartmental modeling (Best Research nominee, `93/100`). SVEIR modeling is retired entirely in favor of leakage-proof probabilistic dengue forecasting. See [docs/GRADE12_AUDIT.md](docs/GRADE12_AUDIT.md).

---

## Results

All `2024-2025` holdout scores were evaluated **once** at frozen protocol commit `377055b` (archived in `3bad6bb`). Lower **Weighted Interval Score (`WIS`)** is better.

<table align="center">
  <thead>
    <tr>
      <th align="left">Model (<code>model@regime</code>)</th>
      <th align="center">Browser Deployable</th>
      <th align="right">WIS (1-4)</th>
      <th align="right">WIS (5-8)</th>
      <th align="right">Cov80</th>
      <th align="right">Cov90</th>
      <th align="right">Epi PR-AUC (Std)</th>
      <th align="right">d=2 Lag Cost</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>chronos2@holdout_delay_0</code>*</td>
      <td align="center">No (server-only)</td>
      <td align="right">23.81</td>
      <td align="right">37.41</td>
      <td align="right">79.8%</td>
      <td align="right">88.5%</td>
      <td align="right">0.917</td>
      <td align="right">+7.75</td>
    </tr>
    <tr>
      <td><strong><code>lightgbm@retrospective_zero</code> (winner)</strong></td>
      <td align="center"><strong>Yes</strong></td>
      <td align="right"><strong>27.08</strong></td>
      <td align="right">45.35</td>
      <td align="right"><strong>75.5%</strong></td>
      <td align="right"><strong>85.3%</strong></td>
      <td align="right"><strong>0.920</strong></td>
      <td align="right"><strong>+10.82</strong></td>
    </tr>
    <tr>
      <td><code>ridge@retrospective_zero</code></td>
      <td align="center">Yes</td>
      <td align="right">27.20</td>
      <td align="right">41.94</td>
      <td align="right">67.5%</td>
      <td align="right">83.2%</td>
      <td align="right">0.919</td>
      <td align="right">+8.66</td>
    </tr>
    <tr>
      <td><code>lightgbm@no_weather</code></td>
      <td align="center">Yes</td>
      <td align="right">28.08</td>
      <td align="right">47.32</td>
      <td align="right">68.8%</td>
      <td align="right">80.3%</td>
      <td align="right">0.897</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td><code>xgboost@no_weather</code></td>
      <td align="center">Yes</td>
      <td align="right">31.93</td>
      <td align="right">52.42</td>
      <td align="right">61.5%</td>
      <td align="right">73.1%</td>
      <td align="right">0.859</td>
      <td align="right">+12.18**</td>
    </tr>
    <tr>
      <td><code>kulambo_tl@holdout_delay_0</code></td>
      <td align="center">Yes (ONNX)</td>
      <td align="right">33.29</td>
      <td align="right">57.92</td>
      <td align="right">66.8%</td>
      <td align="right">82.2%</td>
      <td align="right">0.869</td>
      <td align="right">+14.19</td>
    </tr>
    <tr>
      <td><code>bilstm@holdout_delay_0</code></td>
      <td align="center">No (server-only)</td>
      <td align="right">35.80</td>
      <td align="right">59.87</td>
      <td align="right">60.6%</td>
      <td align="right">76.9%</td>
      <td align="right">0.871</td>
      <td align="right">+13.72</td>
    </tr>
    <tr>
      <td><code>ets@holdout_delay_0</code></td>
      <td align="center">Yes</td>
      <td align="right">38.16</td>
      <td align="right">48.82</td>
      <td align="right">74.0%</td>
      <td align="right">80.0%</td>
      <td align="right">0.853</td>
      <td align="right">+10.16</td>
    </tr>
    <tr>
      <td><code>seasonal_naive@holdout_delay_0</code></td>
      <td align="center">Yes</td>
      <td align="right">63.72</td>
      <td align="right">65.03</td>
      <td align="right">57.7%</td>
      <td align="right">68.8%</td>
      <td align="right">0.659</td>
      <td align="right">+0.70</td>
    </tr>
  </tbody>
</table>
<p align="center"><em>Single-shot 2024-2025 holdout leaderboard summary (<code>d = 0</code>). Full 11-entry table in <a href="paper/tables/table1_holdout_leaderboard.md">table1_holdout_leaderboard.md</a>. *<code>Chronos-2</code> (~120M) carries an unresolved pre-training contamination audit and is server-only. **<code>XGBoost</code> lag cost shown for weather-enabled <code>retrospective_zero</code> (32.39 &rarr; 44.57).</em></p>

<p align="center">
  <img src="paper/figures/fig1_feb2025_outbreak_replay.svg" width="820" alt="February 2025 Outbreak Replay comparing LightGBM and Kulambo-TL h=2 forecasts" />
</p>
<p align="center"><em>Post-peak outbreak replay (2025 W01-W14, <code>h = 2</code>): after the W08 spike (622 cases), <code>Kulambo-TL</code> overshot W10 due to log-RevIN multiplicative scaling (616.25 vs. LightGBM 348.41 vs. 321 actual). Regenerated deterministically via <code>scripts/generate_paper_assets.py</code>.</em></p>

### Key Empirical Findings
- **Honest negative result on `Kulambo-TL`:** Although our multi-region transfer model beat `LightGBM` on `2021-2023` dev (`7.025` vs. `8.402` WIS), it failed the pre-registered holdout gate (`33.29` vs. `27.08`, bootstrap `dWIS = +6.06 [-2.17, +16.12]`). It still beat parameter-matched `BiLSTM` (`-2.58 [-5.51, -0.09]`) and `SeasonalNaive52` (`-30.81 [-54.24, -9.38]`). Per binding protocol, **`LightGBM@retrospective_zero` ships as the default local winner**.
- **Reporting speed outweighs model swaps:** Cutting surveillance lag from `2` weeks to `0` weeks saves **`10.82` WIS** for `LightGBM` (`37.90 -> 27.08`). Under realistic `1-2` week lag, **`Ridge` overtakes `LightGBM`** (`31.70` vs. `32.72` at `d = 1`; `35.86` vs. `37.90` at `d = 2`).
- **Phase 4 LLMs vs. deterministic guardrails (`QLoRA: SKIPPED`):** On Colab Pro A100 (`phase4_gguf_03`, `9.97 min`), deterministic regex extraction (`F1 = 0.9975`, `0.34 ms`) and bilingual EN/TL templates (`100%` verifier pass, `0.03 ms`, `PHP 0`) outperformed zero-shot `Muse-Glimmer-1.5-30B` (`F1 = 0.9596`, `1.0000` numeric exact, `0% EN / 33.3% TL` briefing pass after echoing negated `"dosage"` prompt text) and `Nanbeige4.3-3B` (`0%` pass, Tagalog collapse). `Qwen4-35B-A3B` hit an isolated HTTP `500` under `llama.cpp b13584`.

---

## Run Locally

Skip setup entirely by opening the live app at **[https://kulambo.pages.dev](https://kulambo.pages.dev)**. To reproduce tests, paper tables/SVGs, or the web interface locally (Python `3.12+`, Node `22+`, `pnpm`):

```bash
git clone https://github.com/miraflowwer/kulambo.git
cd kulambo

# 1. Regenerate deterministic paper tables & SVG figures
python3 scripts/generate_paper_assets.py

# 2. Run Python unit, leakage, parity & hygiene checks
python3 -m unittest discover -s tests -q
python3 scripts/validate_artifacts.py --sources-lock data/manifests/sources.lock.json --manifest artifacts/holdout_2024_2025/holdout_run_manifest.json
python3 scripts/check_release_hygiene.py

# 3. Run the static civic web prototype locally
cd web && pnpm install && pnpm test && pnpm dev
```

<table align="center">
  <thead>
    <tr>
      <th align="left">Task</th>
      <th align="left">Command</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Regenerate paper tables &amp; SVGs</td>
      <td><code>python3 scripts/generate_paper_assets.py</code></td>
    </tr>
    <tr>
      <td>Verify manifest &amp; release hygiene</td>
      <td><code>python3 scripts/check_release_hygiene.py</code></td>
    </tr>
    <tr>
      <td>Build local ODC-ODbL barangay JSON (never committed)</td>
      <td><code>python3 scripts/export_local_barangay_overlay.py</code></td>
    </tr>
    <tr>
      <td>Run web parity tests &amp; production build</td>
      <td><code>cd web &amp;&amp; pnpm test &amp;&amp; pnpm build</code></td>
    </tr>
  </tbody>
</table>
<p align="center"><em>Common local reproduction commands. Hydrating Tab 5 barangay maps requires generating <code>data/processed/qc_barangay_descriptive_local.json</code> locally from your own UPRI-NOAH v1.1.0 download and selecting it in the browser.</em></p>

---

## What I Learned

Pre-registering the empirical-winner rule saved this project from becoming another selective neural-network demo. When `Kulambo-TL` beat `LightGBM` on `2021-2023` dev, I expected transfer learning to carry through to holdout. Instead, watching `log-RevIN` amplify the `622`-case `2025 W08` spike into a `616`-case forecast for a `321`-case week forced a clearer understanding of multiplicative normalization tails and made shipping `LightGBM` an easy decision.

Reading the internal `LICENSE` text inside the UPRI-NOAH archive rather than trusting Zenodo's API tag also changed the whole web architecture. Finding `ODC-ODbL v1.0` share-alike terms meant keeping every raw and annual barangay table out of Git and Cloudflare Pages, building a local-only overlay generator, and designing browser inference around pure JSON trees (`LightGBM`), linear weights (`Ridge`), and a lazy `onnxruntime-web/wasm` import that fits under Cloudflare's `25 MiB` file limit.

Finally, benchmarking `3B-30B` open-weights LLMs directly against deterministic code cured any temptation to wrap a public-health dashboard in generative AI. A negated disclaimer word (`"dosage"`) tripped a strict safety check on `Muse-Glimmer-1.5-30B`, while `0.03 ms` verified bilingual templates delivered `100%` reliability at zero hosting cost.

---

## Documentation & Deliverables

<table align="center">
  <thead>
    <tr>
      <th align="left">Area</th>
      <th align="left">Primary Entrypoints</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Whitepaper &amp; Figures</strong></td>
      <td><a href="paper/kulambo_whitepaper.md"><code>paper/kulambo_whitepaper.md</code></a>, <a href="paper/literature_matrix.md"><code>literature_matrix.md</code></a>, <a href="paper/tables/"><code>paper/tables/</code></a>, <a href="paper/figures/"><code>paper/figures/</code></a></td>
    </tr>
    <tr>
      <td><strong>LGU Grants &amp; Policy</strong></td>
      <td><a href="grants/bgb_phase2_proposal.md"><code>grants/bgb_phase2_proposal.md</code></a>, <a href="grants/qcesd_policy_brief.md"><code>qcesd_policy_brief.md</code></a>, <a href="grants/cpdd_qcu_verification_log.md"><code>cpdd_qcu_verification_log.md</code></a></td>
    </tr>
    <tr>
      <td><strong>Findings &amp; Case Study</strong></td>
      <td><a href="docs/CASE_STUDY.md"><code>docs/CASE_STUDY.md</code></a>, <a href="docs/HOLDOUT_2024_2025_FINDINGS.md"><code>HOLDOUT_2024_2025_FINDINGS.md</code></a>, <a href="docs/PHASE4_LLM_FINDINGS.md"><code>PHASE4_LLM_FINDINGS.md</code></a>, <a href="docs/GRADE12_AUDIT.md"><code>GRADE12_AUDIT.md</code></a>, <a href="docs/COMPUTE_LEDGER.md"><code>COMPUTE_LEDGER.md</code></a></td>
    </tr>
    <tr>
      <td><strong>Notebooks &amp; Core Package</strong></td>
      <td><a href="notebooks/"><code>notebooks/</code></a> (Colab pilot, Phase 1 dev, Phase 4 GGUF benchmark), <a href="src/kulambo/"><code>src/kulambo/</code></a> (data, models, experiments, briefing)</td>
    </tr>
    <tr>
      <td><strong>Static Civic Web App</strong></td>
      <td><a href="web/"><code>web/</code></a> (React 19 + TS + Vite + ONNX WASM), <a href="docs/CLOUDFLARE_DEPLOY.md"><code>CLOUDFLARE_DEPLOY.md</code></a>, <a href="docs/OPERATIONS_SOP.md"><code>OPERATIONS_SOP.md</code></a></td>
    </tr>
  </tbody>
</table>
<p align="center"><em>Direct links to Kulambo's research paper, LGU proposals, evaluation reports, reproducible notebooks, core Python library, and Cloudflare Pages frontend.</em></p>

---

## Privacy, Licensing & Non-Causal Framing

- **RA 10173 & Tier 2 isolation:** v1 uses public aggregate data only. Individual linelists, personal identifiers, and small-cell (`< 5`) barangay counts are prohibited from Colab, GitHub, Hugging Face, and Cloudflare Pages. The original Grade 12 PDF contains personal details and is strictly gitignored.
- **Licensing:** Software (`src/`, `scripts/`, `tests/`, `web/`) is **MIT**. Original prose and documentation (`paper/`, `docs/`, `grants/`) are **CC-BY-4.0**. Primary Quezon City weekly/annual tables from UPRI-NOAH v1.1.0 (`10.5281/zenodo.21978184`) carry an internal **ODC-ODbL v1.0** license and are strictly script-reproducible only (`docs/LICENSING_MATRIX.md`). Weather data by [Open-Meteo.com](https://open-meteo.com/) (Copernicus C3S / ERA5). Population denominators from PSA 2024 POPCEN / PSGC 2Q 2026.
- **Non-causal framing:** Primary forecasters exclude policy and outbreak-declaration flags. Sensitivity Lab sliders, `TreeSHAP`, and `Input x Gradient` plots show strictly observational associations, never causal intervention efficacy claims.

---

## FAQ

<details>
  <summary><strong>Why is the live app showing a Retrospective Archive banner?</strong></summary>
  <p>The frozen snapshot ends on <code>2025-12-31</code> (<code>valid_until = 2026-02-25</code>, <code>Asia/Manila</code>). To prevent stale backtests from being mistaken for live public-health alerts, the interface displays a non-dismissible archive banner automatically whenever <code>is_retrospective_backtest</code> is true or today's Manila date exceeds <code>valid_until</code>.</p>
</details>

<details>
  <summary><strong>Why are barangay maps empty until I select a local JSON file?</strong></summary>
  <p>UPRI-NOAH v1.1.0 includes an internal <strong>ODC-ODbL v1.0</strong> share-alike license. Rather than redistribute derived annual barangay tables under MIT on Cloudflare Pages, Kulambo ships <code>scripts/export_local_barangay_overlay.py</code> to build <code>data/processed/qc_barangay_descriptive_local.json</code> locally. Selecting it in Tab 5 hydrates the map strictly inside browser memory with zero network upload.</p>
</details>

<details>
  <summary><strong>Why not deploy Chronos-2 since it scored 23.81 WIS?</strong></summary>
  <p>Two reasons: <code>amazon/chronos-2</code> (~120M params) cannot run inside a lightweight zero-backend browser bundle, and its pre-training corpus cutoff relative to <code>2024-2025</code> Quezon City / OpenDengue data cannot be verified as zero-exposure. Both facts are disclosed alongside every comparison.</p>
</details>

<details>
  <summary><strong>Can Kulambo predict the impact of fogging or clean-up drives?</strong></summary>
  <p>No. Primary forecasters exclude intervention indicators, and the browser Sensitivity Lab only measures observational statistical sensitivity to lagged case and weather inputs. Estimating intervention efficacy requires causal designs or prospective trials, not forecasting regressions.</p>
</details>

<details>
  <summary><strong>Is this an official Quezon City Government tool?</strong></summary>
  <p>No. Kulambo is an independent academic research prototype developed at Quezon City University. Phase II proposes a formal QCU-QCESD Data Sharing Agreement and Ethics Committee clearance before any prospective shadow-mode collaboration.</p>
</details>
