<div align="center">

<a href="https://kulambo.pages.dev"><img src="docs/public/kulambo-banner.png" width="100%" alt="Kulambo: dengue forecasts for Quezon City. A line of weekly cases rises to 622." /></a>

<h3>Weekly case estimates, eight weeks ahead, that show how unsure they are.</h3>

<p>
  <a href="https://kulambo.pages.dev"><img src="https://img.shields.io/badge/Open_the_live_demo-1D5FD1?style=for-the-badge" alt="Open the live demo" height="32" /></a>
</p>

<p>
  <a href="#how-far-can-you-trust-it"><img src="https://img.shields.io/badge/status-research_prototype-7F4A00?style=flat" alt="Status: research prototype" /></a>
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
  <a href="#what-you-can-do">What it does</a> &bull;
  <a href="#how-far-can-you-trust-it">Results</a> &bull;
  <a href="#run-it-locally">Run it</a> &bull;
  <a href="docs/public/kulambo.pdf">Paper (PDF)</a> &bull;
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

</div>

<div align="center">

https://github.com/user-attachments/assets/dabf1a59-3d82-487d-86bf-483363221a6f

<em>Narrated demo, 1:52, with subtitles. You can also <a href="https://kulambo.pages.dev">watch it on the site</a>.</em>

</div>

In early 2025, dengue cases in Quezon City went from 291 a week to 622 in two weeks. That is very little time to prepare beds, test kits, and people.

Kulambo grew out of my senior high school research capstone at Lagro High School, a measles simulation I built on my own that was nominated for Best Research. I have since rebuilt the idea around dengue and forecasts that can be checked against real counts.

I built it to see what a forecast could have told the city beforehand. It estimates weekly cases for each of the next eight weeks, shows how unsure each estimate is, and says where it has been wrong.

> [!IMPORTANT]
> Kulambo is a research prototype, not a live warning. The forecast on the site uses data up to December 31, 2025, and expired on February 25, 2026.

## What you can do

- **Forecast.** Pick a week to see the best estimate, its likely range, and the chance of passing the alert level.
- **Outbreak.** Compare the forecasts for early 2025 with what happened.
- **What if.** See how the forecast reacts to more cases, more rain, or warmer weather.
- **Brief.** Copy a one-page summary in English or Tagalog, with every number checked against the forecast.

Everything runs in your browser. There is no server, and nothing you load leaves your device.

## How it works

The site runs LightGBM: 40 small models, one for each of the eight weeks ahead and five points in the range. Together they hold 4,000 decision trees. They read past cases, weather, and the time of year.

I fixed the [test rules](docs/EVALUATION_PROTOCOL.md) first, then forecast 2024 and 2025 once. Each forecast saw only the weeks before it.

<table align="center">
  <thead>
    <tr><th align="left">Model</th><th align="right">Error score</th><th align="left">Where it runs</th></tr>
  </thead>
  <tbody>
    <tr><td>Chronos-2</td><td align="right">23.81</td><td>Needs a server</td></tr>
    <tr><td><strong>LightGBM (on the site)</strong></td><td align="right"><strong>27.08</strong></td><td>Browser</td></tr>
    <tr><td>Kulambo-TL, the neural model I built</td><td align="right">33.29</td><td>Browser</td></tr>
    <tr><td>Same week last year</td><td align="right">63.72</td><td>Browser</td></tr>
  </tbody>
</table>
<p align="center"><em>Weighted interval score, one to four weeks ahead. Lower is better. Four of the eight models tested; see the <a href="paper/tables/table1_holdout_leaderboard.md">full results</a>.</em></p>

## How far can you trust it?

<p align="center">
  <a href="paper/figures/fig1_feb2025_outbreak_replay.svg"><img src="paper/figures/fig1_feb2025_outbreak_replay.svg" width="820" alt="Weekly dengue cases and two-week-ahead forecasts, January to early April 2025. Cases peak at 622 in week 8 and fall to 321 in week 10. For week 10, LightGBM forecast 348 and Kulambo-TL forecast 616." /></a>
</p>
<p align="center"><em>Forecasts made two weeks ahead. LightGBM ran without weather data here, unlike on the Forecast page. The February 15 line marks the city's outbreak declaration, which no model saw.</em></p>

- **It missed the peak.** Two weeks ahead, LightGBM said 266. The real count was 622. Two weeks later it came close: 348 forecast, 321 real.
- **It is too sure when cases are high.** Its 80% range held the real count 75.5% of the time across 2024 and 2025, but only 31% in the busiest quarter of weeks.
- **Late reports hurt.** When case reports arrive two weeks late, and weather data one week late, its error score rises from 27.08 to 37.90.
- **The test is small.** The two years contain only two epidemic periods, and past data cannot copy how real reports get revised.

That is why Kulambo supports a health officer's judgment and does not replace it. The What if page shows how a model behaves, not what causes dengue or whether fogging or cleanup works. Running live would need current weekly case reports.

## Run it locally

You need Git, [Node.js](https://nodejs.org/) 22, and [pnpm](https://pnpm.io/installation).

```bash
git clone https://github.com/miraflowwer/kulambo.git
cd kulambo/web
pnpm install
pnpm dev
```

The [contribution guide](CONTRIBUTING.md) covers Python setup, tests, and rebuilding the figures, paper, and demo video.

## Lessons learned

**A good result in development can disappear on new data.** Kulambo-TL, the custom neural network, beat LightGBM on 2021 to 2023 data but lost to it on 2024 and 2025. The rule for choosing a model was written before training, so LightGBM became the default.

**A model can overreact to an outbreak.** Cases peaked at 622 in one week of February 2025, then fell. Two weeks after the peak, Kulambo-TL forecast 616 cases when the real count was 321. It probably relied too much on the recent spike, though this cause has not been tested.

**Check the license inside the download.** The dengue archive's web page lists a CC BY license, but the file inside has stricter sharing terms. Kulambo follows the stricter terms, so the data is not included here and the District records page asks you to load your own file.

## Paper, data, and licenses

The [paper](docs/public/kulambo.pdf) ([Markdown source](paper/kulambo_whitepaper.md)) covers the methods and limits in full. It is independent work for my portfolio. It has not been submitted, accepted, or endorsed, and Kulambo is not an official service of the city or the university.

Dengue and weather records come from [UPRI-NOAH v1.1.0](https://doi.org/10.5281/zenodo.21978184) (Pelitro et al., 2026), under ODC-ODbL 1.0. [Weather data by Open-Meteo.com](https://open-meteo.com/). Population counts come from the Philippine Statistics Authority. No raw records are in this repository, and the [data governance policy](docs/DATA_GOVERNANCE.md) covers privacy.

Code is [MIT](LICENSE). Writing in `paper/`, `docs/`, and `grants/` is CC BY 4.0. The demo's music is [Another August](https://opengameart.org/content/another-august) by The Cynic Project. The [licensing matrix](docs/LICENSING_MATRIX.md) lists every source.
