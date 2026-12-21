#!/usr/bin/env python3
"""Export local-only ODC-ODbL v1.0 Quezon City 142-barangay descriptive overlay.

Writes descriptive annual 2010-2025 barangay and District 1-6 summaries (raw counts
plus PSA 2024 POPCEN per-100k incidence, exact sum 3,084,270) STRICTLY into gitignored
`data/processed/` (never inside `artifacts/` or `web/public/`).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kulambo.config import (  # noqa: E402
    PSA_PSGC_CSV,
    QC_BARANGAY_COUNT,
    QC_POPULATION_2024,
    UPRI_NOAH_BRGY_CSV,
    UPRI_NOAH_DOI,
    UPRI_NOAH_LICENSE,
)
from kulambo.data.qc_surveillance import (  # noqa: E402
    VERIFIED_BARANGAY_ALIASES,
    build_barangay_incidence_summary,
    build_district_summary,
    load_psa_qc_barangay_populations,
    load_upri_annual_barangay_cases,
)

DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "qc_barangay_descriptive_local.json"
YEARS = tuple(range(2010, 2026))

# Verified Quezon City Legislative Districts 1-6 (142 barangays total: 37+5+37+38+14+11).
# Districts 2, 5, and 6 per Republic Act No. 10170 (lawphil.net); Districts 1, 3, and 4
# per 1987 Constitution Ordinance / Quezon City Council (qccouncil.quezoncity.gov.ph).
QC_BARANGAY_DISTRICT_GROUPS: dict[int, tuple[str, ...]] = {
    1: (
        "alicia",
        "bagong pagasa",
        "bahay toro",
        "balingasa",
        "bungad",
        "damar",
        "damayan",
        "del monte",
        "katipunan",
        "lourdes",
        "maharlika",
        "manresa",
        "mariblo",
        "masambong",
        "ns amoranto",
        "nayong kanluran",
        "paang bundok",
        "pagibig sa nayon",
        "paltok",
        "paraiso",
        "philam",
        "project 6",
        "ramon magsaysay",
        "saint peter",
        "salvacion",
        "san antonio",
        "san isidro labrador",
        "san jose",
        "santa cruz",
        "santa teresita",
        "santo cristo",
        "santo domingo",
        "sienna",
        "talayan",
        "vasra",
        "veterans village",
        "west triangle",
    ),
    2: (
        "bagong silangan",
        "batasan hills",
        "commonwealth",
        "holy spirit",
        "payatas",
    ),
    3: (
        "amihan",
        "bagumbayan",
        "bagumbuhay",
        "bayanihan",
        "blue ridge a",
        "blue ridge b",
        "camp aguinaldo",
        "claro",
        "dioquino zobel",
        "duyanduyan",
        "e rodriguez",
        "east kamias",
        "escopa i",
        "escopa ii",
        "escopa iii",
        "escopa iv",
        "libis",
        "loyola heights",
        "mangga",
        "marilag",
        "masagana",
        "matandang balara",
        "milagrosa",
        "pansol",
        "quirino 2a",
        "quirino 2b",
        "quirino 2c",
        "quirino 3a",
        "saint ignatius",
        "san roque",
        "silangan",
        "socorro",
        "tagumpay",
        "ugong norte",
        "villa maria clara",
        "west kamias",
        "white plains",
    ),
    4: (
        "aurora",
        "bagong lipunan ng crame",
        "botocan",
        "central",
        "damayang lagi",
        "don manuel",
        "dona imelda",
        "dona josefa",
        "horseshoe",
        "immaculate concepcion",
        "kalusugan",
        "kamuning",
        "kaunlaran",
        "kristong hari",
        "krus na ligas",
        "laging handa",
        "malaya",
        "mariana",
        "obrero",
        "old capitol site",
        "paligsahan",
        "pinagkaisahan",
        "pinyahan",
        "roxas",
        "sacred heart",
        "san isidro",
        "san martin de porres",
        "san vicente",
        "santo nino",
        "santol",
        "sikatuna village",
        "south triangle",
        "tatalon",
        "teachers village east",
        "teachers village west",
        "up campus",
        "up village",
        "valencia",
    ),
    5: (
        "bagbag",
        "capri",
        "fairview",
        "greater lagro",
        "gulod",
        "kaligayahan",
        "nagkaisang nayon",
        "north fairview",
        "novaliches proper",
        "pasong putik proper",
        "san agustin",
        "san bartolome",
        "santa lucia",
        "santa monica",
    ),
    6: (
        "apolonio samson",
        "baesa",
        "balong bato",
        "culiat",
        "new era",
        "pasong tamo",
        "sangandaan",
        "sauyo",
        "talipapa",
        "tandang sora",
        "unang sigaw",
    ),
}


def build_default_district_map() -> dict[str, int]:
    """Return canonical normalized barangay -> Legislative District (1-6) map."""
    out: dict[str, int] = {}
    for district, names in QC_BARANGAY_DISTRICT_GROUPS.items():
        for name in names:
            if name in out:
                raise ValueError(f"Duplicate barangay in district map: {name!r}")
            out[name] = district
    if len(out) != QC_BARANGAY_COUNT:
        raise ValueError(f"Expected {QC_BARANGAY_COUNT} barangays in district map, got {len(out)}")
    return out


def validate_output_path(
    output_path: Path,
    *,
    repo_root: Path = REPO_ROOT,
    allow_custom_local_path: bool = False,
) -> Path:
    """Enforce ODC-ODbL v1.0 local-only path rules.

    Always refuses paths inside `<repo_root>/artifacts/` or `<repo_root>/web/public/`,
    even when `allow_custom_local_path=True`. By default refuses any path outside
    `<repo_root>/data/processed/` or `<repo_root>/data/interim/`.
    """
    resolved_root = repo_root.expanduser().resolve()
    raw = output_path.expanduser()
    resolved = raw.resolve() if raw.is_absolute() else (resolved_root / raw).resolve()

    forbidden_roots = (
        resolved_root / "artifacts",
        resolved_root / "web" / "public",
    )
    for forbidden in forbidden_roots:
        if resolved == forbidden or resolved.is_relative_to(forbidden):
            raise ValueError(
                f"ODC-ODbL guard refused output path inside forbidden public tree {forbidden}: {resolved}"
            )

    if not allow_custom_local_path:
        allowed_roots = (
            resolved_root / "data" / "processed",
            resolved_root / "data" / "interim",
        )
        if not any(resolved == root or resolved.is_relative_to(root) for root in allowed_roots):
            raise ValueError(
                "ODC-ODbL guard refused output path outside gitignored data/processed/ or "
                f"data/interim/ (pass --allow-custom-local-path to override): {resolved}"
            )

    return resolved


def build_local_barangay_overlay(
    *,
    brgy_csv: Path = UPRI_NOAH_BRGY_CSV,
    psgc_csv: Path = PSA_PSGC_CSV,
    district_map: dict[str, int] | None = None,
    years: tuple[int, ...] = YEARS,
) -> dict[str, Any]:
    """Build local-only annual 142-barangay & District 1-6 descriptive overlay dict."""
    brgy_rows = load_upri_annual_barangay_cases(brgy_csv)
    pop_rows = load_psa_qc_barangay_populations(psgc_csv)
    pop_sum = sum(int(p["population_2024"]) for p in pop_rows)
    if pop_sum != QC_POPULATION_2024:
        raise ValueError(f"PSA 2024 POPCEN sum mismatch: got {pop_sum}, expected {QC_POPULATION_2024}")

    dmap = district_map if district_map is not None else build_default_district_map()
    by_year: dict[str, Any] = {}
    annual_city_totals: list[dict[str, Any]] = []

    for year in years:
        brgy_summary = build_barangay_incidence_summary(
            year=year,
            brgy_rows=brgy_rows,
            pop_rows=pop_rows,
            district_map=dmap,
            strict_142_match=True,
        )
        missing_districts = [r["barangay"] for r in brgy_summary if r["district"] is None]
        if missing_districts:
            raise ValueError(f"Missing district assignments in {year}: {missing_districts}")

        district_summary = build_district_summary(brgy_summary)
        if len(district_summary) != 6:
            raise ValueError(f"Expected 6 districts in {year}, got {len(district_summary)}")
        dist_pop_sum = sum(int(d["population_2024"]) for d in district_summary)
        if dist_pop_sum != QC_POPULATION_2024:
            raise ValueError(f"District population sum mismatch in {year}: {dist_pop_sum} != {QC_POPULATION_2024}")

        n_non_null = sum(1 for r in brgy_summary if r["case_count"] is not None)
        city_sum = sum(float(r["case_count"]) for r in brgy_summary if r["case_count"] is not None)
        annual_city_totals.append({
            "year": year,
            "brgy_case_sum": round(city_sum, 2),
            "n_reporting": n_non_null,
            "n_missing": len(brgy_summary) - n_non_null,
            "population_2024": pop_sum,
            "incidence_per_100k": round(city_sum / pop_sum * 100_000.0, 2),
        })
        by_year[str(year)] = {
            "barangays": brgy_summary,
            "districts": district_summary,
        }

    # Include alias dictionary used for audit transparency.
    return {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_role": "descriptive_annual_surveillance_only",
        "never_interpolated_to_weekly": True,
        "license": UPRI_NOAH_LICENSE,
        "redistribution_rule": "LOCAL_ONLY_DO_NOT_COMMIT_OR_BUNDLE",
        "attribution": {
            "dengue_counts": f"UPRI-NOAH v1.1.0 (DOI: {UPRI_NOAH_DOI}, Project NOAH Open Data License / ODC-ODbL v1.0)",
            "population_denominators": "Philippine Statistics Authority (PSA) 2024 POPCEN / PSGC 2Q 2026",
            "district_boundaries": "Republic Act No. 10170 (Districts 2, 5, 6); 1987 Constitution Ordinance / QC Council (Districts 1, 3, 4)",
        },
        "n_barangays": QC_BARANGAY_COUNT,
        "n_districts": 6,
        "qc_population_2024_total": pop_sum,
        "years": list(years),
        "verified_name_aliases": dict(VERIFIED_BARANGAY_ALIASES),
        "annual_city_totals_brgy_sum": annual_city_totals,
        "by_year": by_year,
    }


def _load_district_map_json(path: Path) -> dict[str, int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("District map JSON must be an object mapping normalized barangay name -> district int (1..6).")
    return {str(k): int(v) for k, v in raw.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate local-only ODC-ODbL Quezon City 142-barangay descriptive overlay JSON."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path (must stay inside gitignored data/processed/ or data/interim/).",
    )
    parser.add_argument(
        "--allow-custom-local-path",
        action="store_true",
        help="Allow a local path outside data/processed/ or data/interim/ (artifacts/ and web/public/ remain forbidden).",
    )
    parser.add_argument(
        "--district-map",
        type=Path,
        default=None,
        help="Optional JSON override mapping canonical normalized barangay name -> district (1..6).",
    )
    args = parser.parse_args(argv)

    out_path = validate_output_path(
        args.output,
        repo_root=REPO_ROOT,
        allow_custom_local_path=args.allow_custom_local_path,
    )
    dmap = _load_district_map_json(args.district_map) if args.district_map is not None else None
    payload = build_local_barangay_overlay(district_map=dmap)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Wrote local-only ODC-ODbL overlay: {out_path} "
        f"({size_mb:.4f} MB, {payload['n_barangays']} barangays, {payload['n_districts']} districts, "
        f"pop_sum={payload['qc_population_2024_total']:,}, years={payload['years'][0]}-{payload['years'][-1]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
