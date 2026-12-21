#!/usr/bin/env python3
"""Release hygiene scanner for Kulambo.

Scans publishable repository files for:
- Forbidden files (Grade 12 PDF, raw/restricted datasets, .env, private keys)
- Hardcoded API keys / tokens / secrets
- Philippine phone numbers or personal email leaks outside approved noreply addresses
- Unreviewed derived dataset redistribution inside data/

Exits 0 when clean, 1 if any finding fails hygiene checks.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

FORBIDDEN_FILENAMES = {
    "Simulation-Based-Evaluation-of-Measles-Vaccination-Using-the-SVEIR-Model-in-Quezon-City.pdf",
    ".env",
    "credentials.json",
}

FORBIDDEN_SUFFIXES = {".pem", ".key", ".p12", ".7z", ".zip", ".fst", ".parquet", ".feather"}

IGNORE_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "checkpoints",
    "dist",
    "build",
    "data/raw",
    "data/interim",
    "data/processed",
    "data/restricted",
    "data/external",
}

SCANNABLE_SUFFIXES = {
    ".py",
    ".md",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".txt",
    ".ipynb",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".html",
    ".css",
    ".bib",
    ".tex",
}

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("ph_mobile_number", re.compile(r"(?<![\d.])(?:\+639|09)\d{9}(?!\d)")),
]

ALLOWED_EMAIL_DOMAINS = ("users.noreply.github.com", "ateneo.edu", "example.com")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def is_ignored_path(rel_path: Path) -> bool:
    parts = set(rel_path.parts)
    if parts & {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "checkpoints", "dist", "build"}:
        return True
    if rel_path.name in {".DS_Store", "Thumbs.db"}:
        return True
    rel_posix = rel_path.as_posix()
    for prefix in ("data/raw/", "data/interim/", "data/processed/", "data/restricted/", "data/external/"):
        if rel_posix.startswith(prefix):
            return True
    return False


def scan_repo(root: Path, gitignore_text: str) -> list[str]:
    findings: list[str] = []

    pdf_name = "Simulation-Based-Evaluation-of-Measles-Vaccination-Using-the-SVEIR-Model-in-Quezon-City.pdf"
    if (root / pdf_name).exists() and pdf_name not in gitignore_text:
        findings.append(f"HIGH: Grade 12 PDF exists at root and is NOT listed in .gitignore: {pdf_name}")

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if is_ignored_path(rel):
            continue

        # Local root PDF is permitted ONLY when explicitly gitignored.
        if path.name == pdf_name and pdf_name in gitignore_text:
            continue

        if path.name in FORBIDDEN_FILENAMES:
            findings.append(f"HIGH: Forbidden file in publishable tree: {rel}")
            continue

        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            findings.append(f"HIGH: Forbidden archive/secret/data suffix in publishable tree: {rel}")
            continue

        if rel.as_posix().startswith("data/") and not rel.as_posix().startswith("data/manifests/"):
            findings.append(f"WARN: Non-manifest file under data/ (verify ODbL/licensing): {rel}")

        if path.suffix.lower() not in SCANNABLE_SUFFIXES:
            continue

        # Skip scanning self for regex pattern names
        if rel.as_posix() == "scripts/check_release_hygiene.py":
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        for label, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                findings.append(f"HIGH: Potential {label} at {rel}:{line_no}")

        for match in EMAIL_PATTERN.finditer(text):
            email = match.group(0).lower()
            if not any(email.endswith("@" + dom) for dom in ALLOWED_EMAIL_DOMAINS):
                line_no = text.count("\n", 0, match.start()) + 1
                findings.append(f"MEDIUM: Unallowlisted email address at {rel}:{line_no}: {email}")

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan Kulambo repository for PII, secrets, and forbidden files.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root.")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    gitignore_path = root / ".gitignore"
    if not gitignore_path.exists():
        print("FAIL: Missing .gitignore", file=sys.stderr)
        return 1
    gitignore_text = gitignore_path.read_text(encoding="utf-8")

    findings = scan_repo(root, gitignore_text)
    if findings:
        for item in findings:
            print(item, file=sys.stderr)
        return 1

    print(f"OK: release hygiene clean ({root})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
