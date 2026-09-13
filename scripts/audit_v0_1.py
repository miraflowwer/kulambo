#!/usr/bin/env python3
"""v0.1 machine audit for the dengue SEIR source data.

Produces reproducible checksums, workbook missingness, a Quezon City 142-barangay
PSGC crosswalk, and a weekly-index decision. Exits non-zero on hard audit failures.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SRC = DATA / "aug2026-upri-noah-dengue-environmental-dataset-main"
OUT = ROOT / "audit" / "v0.1"
OUT.mkdir(parents=True, exist_ok=True)

WORKBOOK = SRC / "Dengue_Environmental Vars_Dataset.xlsx"
YEARLY = SRC / "QC_YearlyData-Barangay(CSV).csv"
PSGC = DATA / "PSGC-2Q-2026-Publication-Datafile.csv"

# Suffixes hashed with newline normalization (see sha256 policy).
TEXT_SUFFIXES = frozenset({".csv", ".md", ".py", ".r", ".txt", ".json", ".yml", ".yaml"})

AUDIT_FILES = [
    DATA / "PSGC-2Q-2026-Metadata.csv",
    DATA / "PSGC-2Q-2026-Notes.csv",
    PSGC,
    SRC / "DC_Regional-Brgy.7z.001",
    SRC / "DC_Regional-Brgy.7z.002",
    WORKBOOK,
    SRC / "Dengue_Environmental Vars_Validation.R",
    SRC / "PH_REGIONS-DC.csv",
    YEARLY,
    SRC / "README.md",
    SRC / "environmental_validation_report.xlsx",
]


def sha256(path: Path) -> str:
    """Return the portable canonical hash of a source file.

    Canonical-source-byte policy: text files (by suffix, see
    TEXT_SUFFIXES) are hashed with CR and CRLF normalized to LF, so a
    CRLF checkout verifies against hashes recorded on LF and vice
    versa. Binary files (.xlsx, .7z, ...) are hashed raw, since their
    CR bytes are content, not line endings. Third-party source files
    are never modified; normalization applies to the hashed bytes only.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        pending_cr = False
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            if path.suffix.lower() in TEXT_SUFFIXES:
                if pending_cr:
                    chunk = b"\r" + chunk
                    pending_cr = False
                if chunk.endswith(b"\r"):
                    chunk = chunk[:-1]
                    pending_cr = True
                chunk = chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            h.update(chunk)
        if pending_cr:
            h.update(b"\n")
    return h.hexdigest()


def repair_text(value: object) -> str:
    s = "" if value is None else str(value).strip()
    if "Ã" in s or "Â" in s:
        try:
            s = s.encode("latin1").decode("utf8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return unicodedata.normalize("NFC", s)


def norm_name(value: object) -> str:
    s = repair_text(value).casefold()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("&", " and ")
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def read_csv(path: Path):
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                rows = list(csv.DictReader(f))
                if rows:
                    return rows, list(rows[0].keys()), enc
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Could not decode {path}")


def pick_col(cols, patterns):
    lowered = {c: re.sub(r"[^a-z0-9]", "", repair_text(c).casefold()) for c in cols}
    for pattern in patterns:
        p = re.sub(r"[^a-z0-9]", "", pattern.casefold())
        for c, n in lowered.items():
            if n == p:
                return c
    for pattern in patterns:
        p = re.sub(r"[^a-z0-9]", "", pattern.casefold())
        for c, n in lowered.items():
            if p in n:
                return c
    return None


def workbook_rows(ws):
    it = ws.iter_rows(values_only=True)
    headers = [repair_text(v) for v in next(it)]
    rows = [dict(zip(headers, row)) for row in it if any(v is not None for v in row)]
    return headers, rows


def is_blank(v):
    return v is None or (isinstance(v, str) and not v.strip())


def as_int(v):
    if v is None or v == "":
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def weekly_groups(rows, key_cols):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row.get(c) for c in key_cols)
        groups[key].append(as_int(row.get("WN")))
    out = []
    for key, weeks in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        vals = [w for w in weeks if w is not None]
        counts = Counter(vals)
        out.append({
            **{c: v for c, v in zip(key_cols, key)},
            "rows": len(weeks),
            "wn_distinct": len(set(vals)),
            "wn_min": min(vals) if vals else None,
            "wn_max": max(vals) if vals else None,
            "missing_1_52": [w for w in range(1, 53) if w not in counts],
            "duplicate_weeks": [w for w, n in counts.items() if n > 1],
        })
    return out


def write_csv(path: Path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def check_recorded() -> int:
    """Verify recorded audit outputs without regenerating them.

    Recomputes source-file hashes and compares them to the recorded
    checksums.csv, and requires audit.json status PASS. CSV input is
    read with universal newlines so CRLF/LF platform differences never
    count as verification failures.
    """
    failures = []
    recorded = {}
    cpath = OUT / "checksums.csv"
    if not cpath.is_file():
        return _fail(["checksums.csv not recorded; run the audit once to generate it"])
    with cpath.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            recorded[row["path"]] = row
    for rel, row in recorded.items():
        if row.get("status") == "MISSING":
            failures.append(f"recorded missing file: {rel}")
            continue
        path = ROOT / rel
        if not path.is_file():
            failures.append(f"file vanished: {rel}")
        elif sha256(path) != row.get("sha256", ""):
            failures.append(f"hash mismatch: {rel}")
    aj = OUT / "audit.json"
    if not aj.is_file():
        failures.append("audit.json not recorded")
    else:
        try:
            status = json.loads(aj.read_text(encoding="utf-8"))["status"]
        except (ValueError, KeyError) as exc:
            failures.append(f"audit.json unreadable: {exc}")
        else:
            if status != "PASS":
                failures.append(f"recorded audit status is {status}, not PASS")
    return _fail(failures)


def _fail(failures) -> int:
    print(json.dumps({"status": "PASS" if not failures else "FAIL", "failures": failures}, indent=2))
    return 0 if not failures else 1


def main(argv=None):
    check_only = "--check" in (argv or sys.argv[1:])
    if check_only:
        return check_recorded()
    failures = []
    report = {"audit_version": "v0.1", "files": {}, "workbook": {}, "crosswalk": {}, "weekly_index": {}}

    # 1. File-level verification and SHA-256.
    checksum_rows = []
    for path in AUDIT_FILES:
        rel = path.relative_to(ROOT).as_posix()
        if not path.is_file():
            failures.append(f"missing file: {rel}")
            checksum_rows.append({"path": rel, "bytes": "", "sha256": "", "status": "MISSING"})
            continue
        item = {"path": rel, "bytes": path.stat().st_size, "sha256": sha256(path), "status": "OK"}
        checksum_rows.append(item)
        report["files"][rel] = item
    write_csv(OUT / "checksums.csv", checksum_rows)

    # 2. Workbook schema, row counts, and missingness.
    wb = load_workbook(WORKBOOK, read_only=True, data_only=True)
    expected_sheets = ["Dataset Summary", "Data Dictionary", "QC Data", "Regional Data", "Multi-Setting Data"]
    missing_sheets = [s for s in expected_sheets if s not in wb.sheetnames]
    if missing_sheets:
        failures.append(f"workbook missing sheets: {missing_sheets}")

    all_sheet_rows = {}
    missing_rows = []
    for sheet in ("QC Data", "Regional Data", "Multi-Setting Data"):
        if sheet not in wb.sheetnames:
            continue
        headers, rows = workbook_rows(wb[sheet])
        all_sheet_rows[sheet] = rows
        report["workbook"][sheet] = {"rows": len(rows), "columns": len(headers), "headers": headers}
        for col in headers:
            n = sum(is_blank(r.get(col)) for r in rows)
            missing_rows.append({
                "sheet": sheet, "column": col, "rows": len(rows), "missing": n,
                "missing_pct": round(100.0 * n / len(rows), 6) if rows else None,
            })
    write_csv(OUT / "missingness.csv", missing_rows)

    expected_counts = {"QC Data": 832, "Regional Data": 7072, "Multi-Setting Data": 3216}
    for sheet, expected in expected_counts.items():
        actual = len(all_sheet_rows.get(sheet, []))
        if actual != expected:
            failures.append(f"{sheet} row count {actual}, expected {expected}")

    # 3. 142-barangay source and PSGC crosswalk.
    yearly_rows, yearly_cols, yearly_enc = read_csv(YEARLY)
    pcode_col = pick_col(yearly_cols, ["ADM4_PCODE", "pcode"])
    brgy_col = pick_col(yearly_cols, ["Barangay", "name"])
    if not pcode_col or not brgy_col:
        failures.append(f"cannot identify barangay columns in {YEARLY.name}: {yearly_cols}")
        dataset_brgy = []
    else:
        dataset_brgy = [{"dataset_pcode": repair_text(r[pcode_col]), "dataset_name": repair_text(r[brgy_col])} for r in yearly_rows]
    if len(dataset_brgy) != 142:
        failures.append(f"yearly barangay CSV has {len(dataset_brgy)} rows, expected 142")
    if len({r["dataset_pcode"] for r in dataset_brgy}) != len(dataset_brgy):
        failures.append("duplicate ADM4_PCODE in yearly barangay CSV")
    if len({norm_name(r["dataset_name"]) for r in dataset_brgy}) != len(dataset_brgy):
        failures.append("duplicate normalized barangay name in yearly barangay CSV")

    psgc_rows, psgc_cols, psgc_enc = read_csv(PSGC)
    name_col = pick_col(psgc_cols, ["Name", "Geographic Name", "PSGC Name"])
    code_col = pick_col(psgc_cols, ["PSGC", "10-digit PSGC", "Code"])
    level_col = pick_col(psgc_cols, ["Geographic Level", "Geo Level", "Level"])
    if not name_col or not code_col or not level_col:
        failures.append(f"cannot identify PSGC columns: {psgc_cols}")
        qc_official = []
        qc_code = None
    else:
        qc_city = [r for r in psgc_rows if norm_name(r.get(name_col)) == "quezon city" and "city" in norm_name(r.get(level_col))]
        if len(qc_city) != 1:
            failures.append(f"expected one Quezon City PSGC city row, found {len(qc_city)}")
            qc_code = None
            qc_official = []
        else:
            qc_code = re.sub(r"\D", "", repair_text(qc_city[0].get(code_col)))
            prefix = qc_code.rstrip("0")
            qc_official = []
            for r in psgc_rows:
                code = re.sub(r"\D", "", repair_text(r.get(code_col)))
                level = norm_name(r.get(level_col))
                if code.startswith(prefix) and ("bgy" in level or "barangay" in level):
                    qc_official.append({"psgc_code": code, "psgc_name": repair_text(r.get(name_col))})
    if len(qc_official) != 142:
        failures.append(f"PSGC Quezon City barangays found {len(qc_official)}, expected 142")

    official_by_norm = defaultdict(list)
    for r in qc_official:
        official_by_norm[norm_name(r["psgc_name"])].append(r)
    crosswalk = []
    used_codes = set()
    for d in dataset_brgy:
        candidates = official_by_norm.get(norm_name(d["dataset_name"]), [])
        if len(candidates) == 1:
            o = candidates[0]
            status = "MATCH"
            used_codes.add(o["psgc_code"])
            crosswalk.append({**d, **o, "status": status})
        else:
            crosswalk.append({**d, "psgc_code": "", "psgc_name": "", "status": "UNRESOLVED"})
    write_csv(OUT / "barangay_crosswalk.csv", crosswalk)
    unmatched_dataset = [r for r in crosswalk if r["status"] != "MATCH"]
    unmatched_psgc = [r for r in qc_official if r["psgc_code"] not in used_codes]
    report["crosswalk"] = {
        "yearly_encoding": yearly_enc, "psgc_encoding": psgc_enc,
        "dataset_rows": len(dataset_brgy), "official_qc_rows": len(qc_official),
        "matched": len(crosswalk) - len(unmatched_dataset),
        "unmatched_dataset": unmatched_dataset, "unmatched_psgc": unmatched_psgc,
    }
    if unmatched_dataset or unmatched_psgc:
        failures.append(f"barangay crosswalk incomplete: {len(unmatched_dataset)} dataset / {len(unmatched_psgc)} PSGC unmatched")

    # 4. Weekly index verification and resolution.
    qc = all_sheet_rows.get("QC Data", [])
    regional = all_sheet_rows.get("Regional Data", [])
    multi = all_sheet_rows.get("Multi-Setting Data", [])
    qc_weekly = weekly_groups(qc, ["YR"])
    regional_weekly = weekly_groups(regional, ["REGION", "YR"])
    multi_weekly = weekly_groups(multi, ["SETTING", "YR"])
    write_csv(OUT / "weekly_qc.csv", [{**r, "missing_1_52": json.dumps(r["missing_1_52"]), "duplicate_weeks": json.dumps(r["duplicate_weeks"])} for r in qc_weekly])
    write_csv(OUT / "weekly_regional.csv", [{**r, "missing_1_52": json.dumps(r["missing_1_52"]), "duplicate_weeks": json.dumps(r["duplicate_weeks"])} for r in regional_weekly])
    write_csv(OUT / "weekly_multisetting.csv", [{**r, "missing_1_52": json.dumps(r["missing_1_52"]), "duplicate_weeks": json.dumps(r["duplicate_weeks"])} for r in multi_weekly])

    all_wn = [as_int(r.get("WN")) for rows in all_sheet_rows.values() for r in rows]
    has_53 = 53 in all_wn
    qc_fixed = len(qc_weekly) == 16 and all(r["rows"] == 52 and r["wn_distinct"] == 52 and r["wn_min"] == 1 and r["wn_max"] == 52 and not r["duplicate_weeks"] for r in qc_weekly)
    regional_fixed = bool(regional_weekly) and all(r["rows"] == 52 and r["wn_distinct"] == 52 and r["wn_min"] == 1 and r["wn_max"] == 52 and not r["duplicate_weeks"] for r in regional_weekly)
    if qc_fixed and regional_fixed and not has_53:
        decision = "DATASET_FIXED_52_BLOCK_INDEX"
        rationale = "QC has 16 complete 1..52 year blocks; every Regional region-year is 1..52; no WN=53 exists. Treat WN as the workbook's fixed weekly block index, not as a strict ISO-week key."
    else:
        decision = "UNRESOLVED"
        rationale = "Observed workbook keys do not satisfy the fixed-52 invariants; inspect source dates before modeling."
        failures.append("weekly index could not be resolved to fixed 1..52 blocks")
    report["weekly_index"] = {
        "decision": decision, "rationale": rationale, "has_week_53": has_53,
        "qc_groups": len(qc_weekly), "qc_fixed_52": qc_fixed,
        "regional_groups": len(regional_weekly), "regional_fixed_52": regional_fixed,
        "multi_groups": len(multi_weekly),
    }

    report["failures"] = failures
    report["status"] = "PASS" if not failures else "FAIL"
    (OUT / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n")

    md = [
        "# v0.1 machine audit", "",
        f"Status: **{report['status']}**", "",
        "## Weekly index resolution", "",
        f"**{decision}**", "", rationale, "",
        "## Core counts", "",
        f"- QC workbook rows: {len(qc):,}",
        f"- Regional workbook rows: {len(regional):,}",
        f"- Multi-setting workbook rows: {len(multi):,}",
        f"- Barangay yearly rows: {len(dataset_brgy):,}",
        f"- Official Quezon City PSGC barangays: {len(qc_official):,}",
        f"- Crosswalk matches: {len(crosswalk) - len(unmatched_dataset):,}/142", "",
        "## Outputs", "",
        "- `checksums.csv` : SHA-256 and byte size for audited source files",
        "- `missingness.csv` : workbook cell missingness by sheet/column",
        "- `barangay_crosswalk.csv` : dataset-to-PSGC mapping",
        "- `weekly_*.csv` : year/group week-key diagnostics",
        "- `audit.json` : machine-readable audit result", "",
    ]
    if failures:
        md += ["## Failures", ""] + [f"- {x}" for x in failures] + [""]
    (OUT / "README.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
