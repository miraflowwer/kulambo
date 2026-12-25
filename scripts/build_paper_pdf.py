#!/usr/bin/env python3
"""Typeset paper/kulambo_whitepaper.md as docs/public/kulambo.pdf.

Needs pandoc, rsvg-convert, and lualatex on PATH (or --lualatex). Versions,
fonts, and TeX packages are listed in paper/README.md.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = REPO_ROOT / "paper"
PDF_DIR = PAPER_DIR / "pdf"
MANUSCRIPT = PAPER_DIR / "kulambo_whitepaper.md"
OUTPUT = REPO_ROOT / "docs" / "public" / "kulambo.pdf"
PAPER_DATE = "December 2026"
# Pins PDF timestamps to the holdout freeze date so repeat builds are identical.
SOURCE_DATE_EPOCH = "1797811200"
PREFERRED_SERIF = "Times New Roman"
FALLBACK_SERIF = "texgyretermes"
LATEX_PASSES = 3


def find_tool(name: str, override: str | None = None) -> str:
    candidates = [override] if override else [
        shutil.which(name),
        str(Path.home() / "Library/TinyTeX/bin/universal-darwin" / name),
        str(Path.home() / ".TinyTeX/bin/x86_64-linux" / name),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise SystemExit(f"{name} not found. See paper/README.md for the required tools.")


def has_font(lualatex: str, family: str, env: dict[str, str]) -> bool:
    tool = Path(lualatex).with_name("luaotfload-tool")
    if not tool.exists():
        return False
    result = subprocess.run([str(tool), "--find", family], capture_output=True, text=True, check=False, env=env)
    report = (result.stdout + result.stderr).lower()
    return "resolved file name" in report


def run(command: list[str], **kwargs: object) -> None:
    result = subprocess.run(command, capture_output=True, text=True, check=False, **kwargs)  # type: ignore[call-overload]
    if result.returncode != 0:
        sys.stderr.write((result.stdout + result.stderr)[-1500:] + "\n")
        raise SystemExit(f"{Path(command[0]).name} failed with exit code {result.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--lualatex", help="Path to lualatex when it is not on PATH.")
    parser.add_argument("--keep-tex", type=Path, help="Copy the intermediate .tex and .log files here.")
    args = parser.parse_args()

    pandoc = find_tool("pandoc")
    rsvg = find_tool("rsvg-convert")
    lualatex = find_tool("lualatex", args.lualatex)
    path = os.pathsep.join([str(Path(lualatex).parent), os.environ.get("PATH", "")])
    env = {**os.environ, "PATH": path, "SOURCE_DATE_EPOCH": SOURCE_DATE_EPOCH, "FORCE_SOURCE_DATE": "1"}

    if has_font(lualatex, PREFERRED_SERIF, env):
        font_args = ["-V", f"serif={PREFERRED_SERIF}"]
    else:
        print(f"{PREFERRED_SERIF} not found; using the metric-compatible {FALLBACK_SERIF}.")
        font_args = ["-V", f"texserif={FALLBACK_SERIF}"]

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for svg in sorted((PAPER_DIR / "figures").glob("*.svg")):
            run([rsvg, "--format=pdf", "--output", str(work / f"{svg.stem}.pdf"), str(svg)], env=env)
        for screenshot in (PAPER_DIR / "figures").glob("*.png"):
            shutil.copy2(screenshot, work)
        tex = work / "kulambo.tex"
        run([
            pandoc, str(MANUSCRIPT), "--from=gfm+smart", "--to=latex", "--standalone", "--wrap=none",
            f"--template={PDF_DIR / 'template.tex'}", f"--lua-filter={PDF_DIR / 'filter.lua'}",
            "-M", f"paper_dir={PAPER_DIR}", "-M", f"figure_dir={work}", "-V", f"date={PAPER_DATE}",
            *font_args, "-o", str(tex),
        ])
        try:
            for _ in range(LATEX_PASSES):
                run([lualatex, "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=work, env=env)
        finally:
            if args.keep_tex:
                args.keep_tex.mkdir(parents=True, exist_ok=True)
                for suffix in (".tex", ".log"):
                    if (work / f"kulambo{suffix}").exists():
                        shutil.copy2(work / f"kulambo{suffix}", args.keep_tex)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "kulambo.pdf", args.output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
