# Building the paper

The manuscript is [`kulambo_whitepaper.md`](kulambo_whitepaper.md). Its tables and charts come from committed evaluation artifacts, and the PDF is typeset from the same files, so numbers are never copied by hand.

Regenerate the tables and charts, then the PDF, from the repository root:

```bash
python3 scripts/generate_paper_assets.py
```

```bash
python3 scripts/build_paper_pdf.py
```

The result is [`docs/public/kulambo.pdf`](../docs/public/kulambo.pdf). The build takes a few seconds and fixes its timestamps, so the same inputs and tools produce the same document.

## Tools used for the published copy

| Tool | Version | Purpose |
|---|---|---|
| Pandoc | 3.15 | Reads the Markdown and applies `pdf/filter.lua` |
| LuaHBTeX | 1.24.0 (TeX Live 2026) | Typesets `pdf/template.tex` |
| librsvg (`rsvg-convert`) | 2.63.5 | Converts each SVG chart to vector PDF |
| Python | 3.9 or later | Runs both scripts, standard library only |

On macOS, `brew install pandoc librsvg` covers the first and third. Any TeX Live 2026 installation works for the second. A small one such as TinyTeX also needs these packages:

```bash
tlmgr install setspace needspace amsmath pdflscape enumitem caption fancyhdr tocloft microtype xurl bookmark luaotfload fontspec tex-gyre lm babel-english etoolbox float
```

The script looks on `PATH` and in the default TinyTeX folder. Use `--lualatex` to point elsewhere, and `--keep-tex` to keep the intermediate files.

## Fonts

- **Body:** Times New Roman when the system has it. Otherwise the build uses TeX Gyre Termes, an open font with the same metrics, and says so.
- **Code:** Latin Modern Mono.
- **Charts:** the first available font in each SVG's font list (Helvetica Neue in the published copy).

All fonts are embedded as subsets.

## Layout

US Letter portrait with one-inch margins, 12 pt double-spaced text, a running header, and four chapters in thesis order. Tables are ruled, and titles for figures, tables, and equations are centered. `pdf/filter.lua` places the manuscript in this layout, checks that figure, table, and equation numbers follow reading order, and turns relative links into repository links.

The two prototype screenshots in `figures/` were taken from the live site in December 2026.

The paper is independent research prepared for the author's portfolio. It has not been submitted, accepted, or endorsed.
