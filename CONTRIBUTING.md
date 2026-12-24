# Contributing to Kulambo

Bug reports, corrections to the research, and improvements to the site are welcome. For anything larger than a small fix, open an issue first so we can agree on the approach.

## Before you share anything

Use made-up examples in issues, tests, and screenshots. Never post patient records, names, phone numbers, email addresses, or barangay counts below 5, even if you are allowed to see them. The [data governance policy](docs/DATA_GOVERNANCE.md) explains why.

The source data is licensed under ODC-ODbL 1.0. Keep raw and derived tables in `data/raw/` and `data/processed/`, which Git ignores. Do not commit them or attach them to an issue.

## Set up

The site needs Node.js 22 and [pnpm](https://pnpm.io/installation):

```bash
cd web
pnpm install
pnpm dev
```

The research code needs Python 3.11 or later. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Add the `ml` extra, `pip install -e ".[dev,ml]"`, only if you will train models or export them.

## Check your change

Run the checks for what you touched, plus the release check at the end.

| You changed | Run |
|---|---|
| Site code or styles | `pnpm typecheck` and `pnpm test`, in `web/` |
| Site data, fonts, or build settings | `pnpm build`, in `web/` |
| Python code | `python -m unittest discover -s tests -q` |
| Evaluation artifacts | `python scripts/validate_artifacts.py --sources-lock data/manifests/sources.lock.json --manifest artifacts/holdout_2024_2025/holdout_run_manifest.json` |
| Paper text, tables, or figures | The two commands under [Rebuild the figures and paper](#rebuild-the-figures-and-paper) |
| Anything | `python scripts/check_release_hygiene.py` |

Some Python tests skip themselves when PyTorch, LightGBM, or the source data is not installed. Say so in your pull request if that applies.

## Keep the evaluation frozen

The 2024 to 2025 test was run once, under rules fixed beforehand. Do not tune a model on those years, rerun the test, or edit the files in `artifacts/holdout_2024_2025/`. If you find an error in the results, open an issue with the evidence.

Changes to targets, thresholds, or splits must follow the [evaluation protocol](docs/EVALUATION_PROTOCOL.md) and the [target specification](docs/TARGET_SPEC.md). New results need new data and their own written rules.

Keep unfavorable results in the text. Describe model behavior as association, never as cause.

## Rebuild the figures and paper

```bash
python scripts/generate_paper_assets.py
```

```bash
python scripts/build_paper_pdf.py
```

The first command writes the tables and charts from the committed results. The second typesets the PDF and needs Pandoc, librsvg, and LuaLaTeX. [Building the paper](paper/README.md) lists the versions and fonts. Commit the regenerated files with the change that caused them.

## Work with the source data

You need this only for training or for the districts view.

1. Download UPRI-NOAH v1.1.0 from [Zenodo](https://doi.org/10.5281/zenodo.21978184) and save the archive as `data/raw/dengue-environmental-dataset-main.zip`.
2. Check and unpack it:

   ```bash
   python -c "from kulambo.data.fetch_upri_noah import extract_upri_noah_archive; extract_upri_noah_archive()"
   ```

3. Create the file for the districts view:

   ```bash
   python scripts/export_local_barangay_overlay.py
   ```

## Change the interface

- Everything must work with a keyboard alone, at 320 pixels wide, and at 200% zoom. Aim for 44-pixel touch targets and WCAG 2.2 AA contrast.
- Give every chart a text or table equivalent. Do not rely on color alone.
- Use the colors, spacing, and motion values at the top of `web/src/index.css`. Timers read the same values.
- Check rapid tab changes, a rotation midway through one, and the reduced motion setting. Nothing may depend on an animation finishing.
- Keep the archive warning visible in every view and in copied text.
- Keep uploads and pasted text in memory. They must not reach storage, URLs, logs, or the network.
- Record the source and license of any font, icon, or image in the [licensing matrix](docs/LICENSING_MATRIX.md).

The demo video shows the real pages, so film it again after a visible change. You need [ffmpeg](https://ffmpeg.org/) and a Python environment with NumPy. With `pnpm dev` running, run these in `web/`:

```bash
pnpm exec playwright-core install chromium
pnpm film-demo
python scripts/mix-demo.py film-work
```

The first script films the site to match the recorded voice. The second adds the voice, music, and sound effects, then writes `public/demo/kulambo-demo.mp4`. The words are in [`voiceover.txt`](web/voiceover/voiceover.txt) and the shots in [`visual_script.md`](web/voiceover/visual_script.md). If you record the voice again, update the times in `film-voiceover.mjs`.

## Report a problem

Include:

1. what you did, step by step, using made-up data
2. what you expected and what happened
3. your browser and device, or your Python version and operating system
4. the commit you are on, from `git rev-parse --short HEAD`

If the report involves exposed personal data, do not describe the data in a public issue. Say only that you found a privacy problem and where.

## Open a pull request

Keep each pull request to one purpose, and write commit messages in the [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) style, for example `fix(web): keep the selected week after a tab change`.

In the description, say what changed and why, list the checks you ran with their results, and name anything you could not test. For interface changes, add screenshots at phone and desktop widths.

By contributing, you agree that your code is released under MIT and your writing under CC BY 4.0.
