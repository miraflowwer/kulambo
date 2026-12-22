<div align="center">

<h1>Kulambo</h1>

<p>How many dengue cases should Quezon City expect in the coming weeks, and how sure can we be?</p>

<p>
  <a href="https://kulambo.pages.dev"><img src="https://img.shields.io/badge/Open_the_live_demo-1D5FD1?style=for-the-badge" alt="Open the live demo" height="32" /></a>
</p>

<p>
  <a href="#limits"><img src="https://img.shields.io/badge/status-research_prototype-7F4A00?style=flat" alt="Status: research prototype" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-4B525D?style=flat" alt="Code license: MIT" /></a>
  <a href="docs/LICENSING_MATRIX.md"><img src="https://img.shields.io/badge/writing-CC_BY_4.0-4B525D?style=flat" alt="Writing license: CC BY 4.0" /></a>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11+-30363F?style=flat&logo=python" alt="Python 3.11 or later" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-30363F?style=flat&logo=pytorch" alt="PyTorch" /></a>
  <a href="https://lightgbm.readthedocs.io/"><img src="https://img.shields.io/badge/LightGBM-30363F?style=flat" alt="LightGBM" /></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX_Runtime-30363F?style=flat" alt="ONNX Runtime" /></a>
  <a href="https://react.dev/"><img src="https://img.shields.io/badge/React-19-30363F?style=flat&logo=react" alt="React 19" /></a>
  <a href="https://www.typescriptlang.org/"><img src="https://img.shields.io/badge/TypeScript-5-30363F?style=flat&logo=typescript" alt="TypeScript 5" /></a>
  <a href="https://vite.dev/"><img src="https://img.shields.io/badge/Vite-6-30363F?style=flat&logo=vite" alt="Vite 6" /></a>
</p>

<p>
  <a href="#what-you-can-do-with-it">What it does</a> &bull;
  <a href="docs/public/kulambo.pdf">Paper (PDF)</a> &bull;
  <a href="#run-it-locally">Run it</a> &bull;
  <a href="#limits">Limits</a> &bull;
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

</div>

In early 2025, weekly dengue cases in Quezon City went from 291 to 622 in two weeks. Kulambo is a solo research project that asks what a forecast could have told the city beforehand. It estimates cases one to eight weeks ahead, shows how wide the uncertainty is, and turns the result into a brief whose every number is checked.

The demo shows an **archived** forecast made from data through December 31, 2025. It expired on February 25, 2026, and it is not a live warning.

<p align="center">
  <a href="https://kulambo.pages.dev"><img src="docs/public/kulambo-snapshot.png" width="860" alt="Step 1 of the site, Forecast. A chart shows cases falling through late 2025, then an eight-week forecast for 2026. A panel beside it gives the best estimate for the first week, 80 cases, with a likely range of 63 to 134. An orange label marks the forecast as expired." /></a>
</p>
<p align="center"><em>The archived forecast, with its range and expiry in view.</em></p>

## What you can do with it

The site is four short steps, and a guided tour walks you through them on the real controls.

1. **Forecast.** Pick a week to see the best estimate, its likely range, and the chance of passing the alert level.
2. **Outbreak.** Go back to early 2025 and compare what was forecast with what happened.
3. **What if.** See how the forecast reacts to more cases, more rain, or warmer weather.
4. **Brief.** Copy a situation brief in English or Tagalog, with every number, date, and claim checked against the data.

Model choices, exact figures, and technical notes are folded under each step. The More menu holds the test results for every model and a district view, which needs a file you create locally because the source license keeps those tables out of this repository.

Everything runs in your browser. There is no server, and nothing you type or load leaves your device.

## What the 2025 outbreak shows

<p align="center">
  <a href="paper/figures/fig1_feb2025_outbreak_replay.svg"><img src="paper/figures/fig1_feb2025_outbreak_replay.svg" width="820" alt="Weekly dengue cases and two-week-ahead forecasts, January to early April 2025. Cases peak at 622 in week 8 and fall to 321 in week 10. For week 10, LightGBM forecast 348 and Kulambo-TL forecast 616." /></a>
</p>
<p align="center"><em>Neither forecast saw the week 8 peak coming two weeks ahead.</em></p>

- **Sudden peaks are the hard part.** Both forecasts missed the jump to 622 cases. Two weeks later, one had carried the spike forward to 616 while actual cases fell to 321.
- **Ranges are too narrow when it matters most.** Across 2024 and 2025, the demo model's 80% range held the real count 75.5% of the time, but only 31% in the busiest quarter of weeks.
- **Late reports make every forecast worse.** When case reports arrive two weeks late, the demo model's error score rises from 27.08 to 37.90.

The LightGBM line here ran without weather, a different setup from the one in the demo. The February 15 line marks the city's outbreak declaration for context only, and no model saw it. [Open the chart at full size](paper/figures/fig1_feb2025_outbreak_replay.svg).

## How it was tested

The years 2024 and 2025 were held back and forecast once, under [rules fixed beforehand](docs/EVALUATION_PROTOCOL.md). The demo runs LightGBM, which had the best score among the models small enough for a browser. The neural model I built for this project, Kulambo-TL, did not pass and stays in the site for comparison.

Read the [paper](docs/public/kulambo.pdf) or its [Markdown source](paper/kulambo_whitepaper.md) for the methods, and the [full results](paper/tables/table1_holdout_leaderboard.md) for every model.

## Run it locally

You need Git, [Node.js](https://nodejs.org/) 22, and [pnpm](https://pnpm.io/installation).

```bash
git clone https://github.com/miraflowwer/kulambo.git
cd kulambo/web
pnpm install
pnpm dev
```

Python setup, tests, and steps for rebuilding the figures and paper are in the [contribution guide](CONTRIBUTING.md).

## What I learned

My own model looked better during development, and I expected that to hold on new data. It did not. Because the rules were already written down, there was no room to argue for the result I wanted.

The cause was specific. The model scales its output by recent case counts, so a peak gets multiplied into the weeks that follow. That is what a planner least wants just after an outbreak crests.

Reading the license inside the data archive also changed the design. The download page says CC BY, but the archive itself carries a share-alike database license. I followed the stricter one, which is why the barangay view asks for a local file.

## Limits

- This is a test on past data. It has not been used to make live decisions, and real reports get revised in ways the delay test does not copy.
- The two test years contain only two epidemic periods, so alarm results move in large steps.
- Changing an input in the What if step shows how a model behaves. It does not show what causes dengue or whether fogging or cleanup works.
- I prepared the paper for review by the College of Computer Studies, Quezon City University. It has not been submitted, accepted, or endorsed, and Kulambo is not an official service of the city or the university.

The [paper](docs/public/kulambo.pdf) covers these in Section 6. The [data governance policy](docs/DATA_GOVERNANCE.md) covers privacy.

## Data and licenses

Dengue and weather records come from [UPRI-NOAH v1.1.0](https://doi.org/10.5281/zenodo.21978184) (Pelitro et al., 2026), under ODC-ODbL 1.0. [Weather data by Open-Meteo.com](https://open-meteo.com/). Population counts come from the Philippine Statistics Authority. No raw records are in this repository.

Code is [MIT](LICENSE). Writing in `paper/`, `docs/`, and `grants/` is CC BY 4.0. The [licensing matrix](docs/LICENSING_MATRIX.md) lists every source, including the typeface and icons.
