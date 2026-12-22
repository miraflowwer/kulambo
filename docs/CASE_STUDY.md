# Case Study: Building `Kulambo`, a Zero-Backend Dengue Early-Warning System That Refused to Hype Its Own Neural Net

**Live App:** [https://kulambo.pages.dev](https://kulambo.pages.dev) | **Repository:** [https://github.com/miraflowwer/kulambo](https://github.com/miraflowwer/kulambo) | **Role:** Solo Researcher & Engineer  
**Stack:** Python (PyTorch, LightGBM, XGBoost, ONNX Runtime), React 19, TypeScript, Vite, `onnxruntime-web/wasm`, Cloudflare Pages (`PHP 0 / mo`)

---

## The Problem

In February 2025, Quezon City (`3,084,270` residents across `142` barangays) declared a dengue outbreak, with weekly reported cases spiking to `622` in `2025 W08` and reaching `8,729` cases by October 7, 2025 (`+91%` YoY; `30` deaths). Most student and research forecasting projects stop at a notebook curve showing `MAPE` on clean historical data, assume zero reporting delay, hide behind paid backend servers, and quietly drop experiments that do not beat baselines.

I wanted to build something Quezon City health officers and civic readers could actually inspect in a browser without servers, API keys, or privacy risks, and evaluate it with rules strict enough to kill my own favorite model if the data said so.

---

## Four Decisions That Defined the Build

### 1. Killing My Own Transfer-Learning Model on Holdout

In Phase 2 dev (`2021-2023`), my custom multi-region transfer-learning architecture (`Kulambo-TL`, `170,617` params pre-trained across 16 non-NCR Philippine regions and 7 non-PHL countries) beat `LightGBM` decisively (`7.025` ensemble WIS vs. `8.402`, `-16.4%`, 95% CI excluding `0`). Crucially, the Stage 2 ablation also caught negative meteorological transfer (`8.260 -> 8.985` WIS when adding heterogeneous cross-region weather), so we locked a dynamics-only 4-channel model for holdout.

Then we unsealed the frozen `2024-2025` single-shot holdout **once**. Everything flipped. `Kulambo-TL` scored `33.29` WIS (`Cov80 = 66.8%`, `Cov90 = 82.2%`), while `LightGBM@retrospective_zero` scored **`27.08` WIS** (`Cov80 = 75.5%`, `Cov90 = 85.3%`, epidemic **`PR-AUC = 0.920`**). Replay forensics around the February 2025 outbreak explained why: after the `622`-case `2025 W08` spike widened the 26-week log-RevIN window, `expm1(mu + sigma * z_hat)` produced severe post-peak multiplicative overshoot (`2025 W10` `h = 2 q50 = 616.25` vs. `LightGBM = 348.41` vs. `321` actual).

Because the empirical-winner rule was pre-registered in Git (`377055b`) before seeing holdout scores, **`LightGBM@retrospective_zero` shipped as the default model**, and `Kulambo-TL` became an opt-in research tier alongside the full negative result.

### 2. Discovering That Reporting Speed Beats Model Swaps

Evaluating `d = 0, 1, 2` weeks of simulated surveillance lag produced the project's sharpest policy result:
- Eliminating a `2`-week reporting lag saves **`10.82` WIS** for `LightGBM` (`37.90 -> 27.08`), exceeding the entire gap between `LightGBM` and `Kulambo-TL`.
- Under realistic `1-2` week lag, simple regularized **`Ridge` overtakes `LightGBM`** (`31.70` vs. `32.72` at `d = 1`; `35.86` vs. `37.90` at `d = 2`).

For a city health office, shaving days off weekly reporting workflows pays off more than chasing bigger neural networks.

### 3. Proving Deterministic Templates Beat 3B-30B LLMs on Safety and Cost

In Phase 4, I benchmarked zero-shot open-weights LLMs on a Colab Pro `A100-SXM4-40GB` (`phase4_gguf_03`, `9.97 min`, crash-isolated `llama-server` GGUF subprocesses after an earlier `113.65 GB` BF16 load triggered host RAM `SIGKILL` at `10.05 CU`) against pure-stdlib deterministic regex extraction and bilingual EN/TL templates:
- **Extraction (24 synthetic bulletins):** `deterministic_regex_v1` hit `0.9975` F1 in `0.34 ms`, beating `Muse-Glimmer-1.5-30B` (`0.9596` F1, `3,645 ms`, despite `1.0000` numeric exact match on Taglish `noisy_06`).
- **EN/TL Briefing (frozen `2025 W52` snapshot):** `deterministic_template_v1` passed `100%` of numeric, date-cutoff, causal, medical-safety, and language checks in `0.03 ms`. `Muse-Glimmer-1.5-30B` passed `0% EN / 33.3% TL` because echoing the negated prompt term `"dosage"` tripped our strict substring medical-safety guard. `Nanbeige4.3-3B` collapsed on Tagalog (`0.333` language pass), and `Qwen4-35B-A3B` hit an isolated HTTP `500` under `llama.cpp b13584`.

Result: **QLoRA skipped**, zero LLM API cost, zero hallucination surface, and an automated 5-gate verifier running live inside the browser.

### 4. Shipping Three ML Tiers at `PHP 0 / Month` Under Strict Privacy Rules

Rather than run a Python API, I ported inference directly into TypeScript and WebAssembly on Cloudflare Pages:
- **Lite tier (`Ridge`):** `33.2 KB` JSON, automatically recommended on `Save-Data` or `< 2 GB` RAM devices (`maxAbsDiff = 4.98e-9` vs. Python).
- **Default winner (`LightGBM`):** pure TypeScript flat-tree engine (`755.8 KB` gzipped bundle, `maxAbsDiff = 4.99e-9` vs. Python, `~0.31 ms` inference). Notice one subtle bug caught during parity testing: LightGBM's `dump_model()` already bakes `learning_rate` shrinkage into `leaf_value`, so multiplying twice produced `173.5` error until removed.
- **Research neural tier (`Kulambo-TL` ONNX):** lazy `import("onnxruntime-web/wasm")` kept the WASM runtime at `14.85 MB` (`3.84 MB` gz) instead of the `29.52 MB` default `jsep` build that would have blown Cloudflare Pages' `25 MiB` per-asset ceiling.
- **ODC-ODbL v1.0 & RA 10173 enforcement:** Reading the *internal* `LICENSE` inside UPRI-NOAH v1.1.0 caught an `ODC-ODbL v1.0` share-alike license contradicting Zenodo's `cc-by-4.0` tag. Raw and annual barangay tables stay strictly gitignored; the browser hydrates barangay maps only from a user-selected local JSON, and Tab 6 runs a client-side PII blocker refusing mobile numbers, emails, patient-linelist headers, and `< 5` small-cell counts.

---

## Verified Outcome

- **Live prototype:** [https://kulambo.pages.dev](https://kulambo.pages.dev) (6 interactive tabs, responsive `1440px` desktop and `390px` mobile, automatic `valid_until` archive expiry banner).
- **Reproducibility:** `83` Python unit tests, `16` Vitest tests, deterministic paper table/SVG generation (`scripts/generate_paper_assets.py`), `RunManifest v1.0.0` schema verification, and clean release-hygiene scanning.
- **Next step:** 12-month prospective shadow-mode pilot proposal (`grants/bgb_phase2_proposal.md`) and executive policy brief (`grants/qcesd_policy_brief.md`) targeting Quezon City's Betty Go-Belmonte Research Grant (SP-3174).
