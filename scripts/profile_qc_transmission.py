"""Transmission identifiability profile for representative QC episodes.

Reported cases observe transmission flow. The effective coefficients
beta_mh and beta_hm are practically unidentifiable from incidence alone
(MODEL_SPEC section 10.8 and reference 7, Kao and Eisenberg). The prior
episode fit script fit both coefficients together with reporting
fraction, delay, and two seeded states. This script replaces that search
with a one dimensional profile of the transmission product

    B = beta_mh * beta_hm

so the transmission level is examined directly instead of being scattered
across a broad joint search.

Method per episode and reporting scenario:

- Fix rho to an evidence-derived value and never optimize it. The
  overall-reporting scenario uses rho 0.05, near the reporting fraction
  implied by published expansion factors. The hospital-biased scenario
  uses rho 0.20 for reports that concentrate on severe and hospital
  treated infections.
- Build an R0 grid from 0.10 to 3.00 in steps of 0.05, giving 59 points.
- Convert each R0 to B with the engine R0 formula, then split B into the
  two coefficients with a documented ratio. The default ratio is 1.0. A
  ratio set of 0.1, 1.0, and 10.0 checks whether the split changes the
  conclusion. Only B is treated as identified. The individual
  coefficients are not claimed to be separately identified.
- Run the approved engine unchanged through run_scenario, score the fit
  window with Poisson deviance, and compare against a naive train-mean
  baseline under the same loss.
- Record predicted and observed weekly cases, peak magnitude and timing,
  the smallest susceptible fraction, mosquito infection states, and any
  contact with the prior exploratory coefficient bounds.

Episodes are the smallest, median, and largest complete qualifying
calendar years by observed total, plus the year with the latest peak
week. Seasonality in this climate is not a single annual wave, so these
four episodes sample different observed shapes rather than one shape
scaled by size.

Available data limits: the repository holds weekly case counts, climate
variables, and population. It holds no serology, no entomology, and no
vector-abundance measurements, so this profile does not use any and does
not invent them. Vector initial state and Lambda_m stay explicit
assumptions and are reported, not justified as fact.

Output: reference/qc_transmission_identifiability.json with provenance
and a written conclusion that separates a calibration and
identifiability limit, a structural model and data incompatibility, and
an evidence-compatible supercritical solution.

Only stdlib plus the engine are used.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seir_qc import (  # noqa: E402
    DEFAULT_FIXED,
    ENGINE_VERSION,
    ProfileSpec,
    RATIO_SET,
    RHO_SCENARIOS,
    classify_conclusion,
    grid_values,
    load_qc_weekly,
    naive_baseline,
    profile_rows,
    r0_for_transmission_product,
    r0_product_coefficient,
    summarize_profile,
    transmission_product_for_r0,
    workbook_sha256,
)
from seir_qc.interface import APP_VERSION  # noqa: E402

N_H = DEFAULT_FIXED["N_h"]
N_H_SOURCE = (
    "PSA 2024 Census of Population, Quezon City total 3084270, "
    "via data/PSGC-2Q-2026-Publication-Datafile.csv ' 2024 Population ' field"
)

FIT_WEEKS = 40
HOLD_WEEKS = 12
DELAY_WEEKS = 1
DT = 0.25
SEED_E0 = 1.0
SEED_I0 = 1.0
PROFILE_MODE = "r0"

# R0 grid. Bounds are for the plotted range only, not a claim about
# biology. Both subcritical and supercritical levels are included so the
# question "can R0 above 1 match the episode" is answered by evidence.
GRID_START = 0.10
GRID_STOP = 3.00
GRID_STEP = 0.05

# Reporting scenario evidence. rho is fixed here and is never fitted.
RHO_EVIDENCE = {
    "overall_reporting": (
        "rho 0.05: near the overall reporting fraction implied by "
        "published dengue expansion factors (Undurraga EF 4.7; Edillo and "
        "Shepard EF 7.2), matching the tension already recorded in "
        "scripts/fit_qc_episodes.py"
    ),
    "hospital_biased": (
        "rho 0.20: reported cases concentrate on severe and hospital "
        "treated infections when many infections are mild or "
        "asymptomatic; this is a wider reporting interpretation, not a "
        "fitted value"
    ),
}

# Data availability statement. No missing measurement is filled in.
DATA_AVAILABILITY = {
    "serology": "absent from the repository; not used and not imputed",
    "entomology": "absent from the repository; not used and not imputed",
    "vector_abundance": "absent from the repository; not used and not imputed",
    "used_inputs": [
        "weekly DC_QC case counts from the QC Data sheet",
        "calendar year and week keys (YR, WN)",
        "Quezon City population from the PSA 2024 census file",
    ],
    "assumed_inputs": [
        "vector initial state S_m 40000, E_m 50, I_m 20",
        "Lambda_m 5000 per day and the fixed rates in DEFAULT_FIXED",
    ],
}

# Rules used to decide whether a profile point matches the observed
# episode. They are analysis choices and are held fixed across episodes.
SCALE_TOLERANCE = 2.0
PEAK_WEEK_TOLERANCE = 4


def select_representative_episodes(rows: list[dict], n_extra: int = 1) -> list[dict]:
    """Return representative complete qualifying episodes with reasons.

    The smallest, median, and largest qualifying years by observed total
    are always included. Additional years with the latest peak week are
    added until n_extra distinct years are present. Every returned item
    records its observed total, peak value, peak week, and selection role.
    """
    # Reuse the episode selection rule from the QC fit script instead of
    # copying it. Both scripts ship in the same directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fit_qc_episodes  # noqa: PLC0415

    years = fit_qc_episodes.select_episodes(rows)
    by_year: dict[int, list[dict]] = {}
    for row in rows:
        by_year.setdefault(row["YR"], []).append(row)
    stats = []
    for year in years:
        counts = [w["DC_QC"] for w in by_year[year]]
        peak_i = max(range(len(counts)), key=lambda i: counts[i])
        stats.append({
            "year": year,
            "observed_total": int(sum(counts)),
            "observed_peak_value": int(counts[peak_i]),
            "observed_peak_week": int(peak_i + 1),
        })
    ordered = sorted(stats, key=lambda s: (s["observed_total"], s["year"]))
    chosen: dict[int, str] = {}
    chosen[ordered[0]["year"]] = "smallest observed total"
    chosen[ordered[len(ordered) // 2]["year"]] = "median observed total"
    chosen[ordered[-1]["year"]] = "largest observed total"
    by_late_peak = sorted(stats, key=lambda s: (-s["observed_peak_week"], s["year"]))
    for item in by_late_peak:
        if len(chosen) - 3 >= n_extra:
            break
        if item["year"] not in chosen:
            chosen[item["year"]] = f"latest peak week ({item['observed_peak_week']})"
    out = []
    for item in stats:
        if item["year"] in chosen:
            out.append({**item, "selection_role": chosen[item["year"]]})
    return sorted(out, key=lambda s: s["year"])


def build_profile_specs() -> list[ProfileSpec]:
    """Return one fixed profile specification per reporting scenario."""
    return [
        ProfileSpec(
            rho_scenario=name,
            rho=value,
            ratio=1.0,
            seed_e0=SEED_E0,
            seed_i0=SEED_I0,
            fit_weeks=FIT_WEEKS,
            delay_weeks=DELAY_WEEKS,
        )
        for name, value in RHO_SCENARIOS.items()
    ]


def profile_episode(year: int, counts: list[int], spec: ProfileSpec,
                    ratio: float) -> dict:
    """Run one episode and reporting scenario profile. Return its record."""
    grid = grid_values(GRID_START, GRID_STOP, GRID_STEP)
    baseline = naive_baseline(counts, FIT_WEEKS, HOLD_WEEKS, DELAY_WEEKS)
    grid_rows = profile_rows(
        grid, counts, spec.rho, DEFAULT_FIXED,
        ratio=ratio,
        seed_e0=spec.seed_e0,
        seed_i0=spec.seed_i0,
        dt=DT,
        delay_weeks=spec.delay_weeks,
        fit_weeks=spec.fit_weeks,
    )
    summary = summarize_profile(
        grid_rows, baseline["fit_loss_poisson"],
        scale_tolerance=SCALE_TOLERANCE,
        peak_week_tolerance=PEAK_WEEK_TOLERANCE,
    )
    return {
        "year": year,
        "rho_scenario": spec.rho_scenario,
        "rho": spec.rho,
        "beta_ratio_convention": ratio,
        "naive_baseline": baseline,
        "summary": summary,
        "grid": grid_rows,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the identifiability profile and write the evidence file."""
    ap = argparse.ArgumentParser(
        description="Profile the QC transmission product (identifiability evidence)"
    )
    ap.add_argument(
        "--workbook",
        default=("data/aug2026-upri-noah-dengue-environmental-dataset-main/"
                 "Dengue_Environmental Vars_Dataset.xlsx"),
    )
    ap.add_argument("--out", default="reference/qc_transmission_identifiability.json")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    rows = load_qc_weekly(args.workbook)
    sha = workbook_sha256(args.workbook)
    by_year: dict[int, list[dict]] = {}
    for row in rows:
        by_year.setdefault(row["YR"], []).append(row)
    episodes = select_representative_episodes(rows)
    specs = build_profile_specs()
    profiles = []
    for item in episodes:
        year = item["year"]
        counts = [w["DC_QC"] for w in by_year[year]]
        for spec in specs:
            rec = profile_episode(year, counts, spec, spec.ratio)
            rec["selection_role"] = item["selection_role"]
            rec["observed"] = {
                "total": item["observed_total"],
                "peak_value": item["observed_peak_value"],
                "peak_week": item["observed_peak_week"],
                "weekly": [int(v) for v in counts],
            }
            profiles.append(rec)
            print(
                f"{year} {spec.rho_scenario}: best R0 "
                f"{rec['summary']['best_fit_r0']} "
                f"(loss {rec['summary']['best_fit_loss_poisson']}), "
                f"joint supercritical matches "
                f"{rec['summary']['r0_above_one_joint_matches']}"
            )
    # Ratio sensitivity: repeat one representative episode at the small
    # documented ratio set to show whether the split changes the answer.
    ratio_checks = []
    probe = next(
        (e for e in episodes if "median" in e["selection_role"]),
        episodes[0] if episodes else None,
    )
    if probe is not None:
        counts = [w["DC_QC"] for w in by_year[probe["year"]]]
        spec = specs[0]
        for ratio in RATIO_SET:
            rec = profile_episode(probe["year"], counts, spec, ratio)
            ratio_checks.append({
                "year": probe["year"],
                "rho_scenario": spec.rho_scenario,
                "beta_ratio_convention": ratio,
                "summary": rec["summary"],
            })
            print(
                f"ratio {ratio}: best R0 {rec['summary']['best_fit_r0']}, "
                f"joint supercritical matches "
                f"{rec['summary']['r0_above_one_joint_matches']}"
            )
    summaries = [
        {
            "year": p["year"],
            "rho_scenario": p["rho_scenario"],
            "r0_above_one_joint_matches": p["summary"]["r0_above_one_joint_matches"],
            "r0_above_one_matching_scale": p["summary"]["r0_above_one_matching_scale"],
            "r0_above_one_matching_timing": p["summary"]["r0_above_one_matching_timing"],
            "r0_above_one_beating_naive_fit_loss": p["summary"][
                "r0_above_one_beating_naive_fit_loss"],
        }
        for p in profiles
    ]
    conclusion = classify_conclusion(summaries)
    ratio_stable = all(
        r["summary"]["r0_above_one_joint_matches"]
        == ratio_checks[0]["summary"]["r0_above_one_joint_matches"]
        for r in ratio_checks
    ) if ratio_checks else True
    payload = {
        "analysis": "single episode transmission identifiability profile",
        "engine_version": ENGINE_VERSION,
        "app_version": APP_VERSION,
        "workbook_sha256": sha,
        "engine_equations": "unchanged; docs/MODEL_SPEC.md sections 5 and 6",
        "profile_mode": PROFILE_MODE,
        "profile_quantity": "B = beta_mh * beta_hm (transmission product)",
        "identifiability_statement": (
            "Only the product B is profiled. The individual coefficients "
            "beta_mh and beta_hm are reported only through a fixed ratio "
            "convention and are not claimed to be separately identified."
        ),
        "rho_policy": (
            "rho is fixed per reporting scenario and is never optimized in "
            "this diagnostic"
        ),
        "rho_scenarios": dict(RHO_SCENARIOS),
        "rho_evidence": RHO_EVIDENCE,
        "beta_ratio_default": 1.0,
        "beta_ratio_set": list(RATIO_SET),
        "grid": {
            "mode": PROFILE_MODE,
            "start": GRID_START,
            "stop": GRID_STOP,
            "step": GRID_STEP,
            "n_points": len(grid_values(GRID_START, GRID_STOP, GRID_STEP)),
        },
        "match_rules": {
            "scale_tolerance": SCALE_TOLERANCE,
            "scale_rule": "total_ratio within [1/tol, tol]",
            "peak_week_tolerance": PEAK_WEEK_TOLERANCE,
            "timing_rule": "absolute peak week error <= tol weeks",
        },
        "fixed_assumptions": {
            "rates": {
                "sigma_h": DEFAULT_FIXED["sigma_h"],
                "gamma_h": DEFAULT_FIXED["gamma_h"],
                "sigma_m": DEFAULT_FIXED["sigma_m"],
                "mu_m": DEFAULT_FIXED["mu_m"],
                "Lambda_m": DEFAULT_FIXED["Lambda_m"],
                "N_h": DEFAULT_FIXED["N_h"],
            },
            "provenance": {
                "sigma_h": "0.2 per day, 5.0 d infection to infectiousness proxy (Chan and Johansson mean IIP 5.9 d minus about 1 d pre-symptom infectiousness; WHO onset 4 to 10 d)",
                "gamma_h": "0.2 per day, 5.0 d viremia (WHO most viremic 4 to 5 d; Duong infectious about 2 d pre to about 6 d post onset)",
                "sigma_m": "0.1 per day, 10.0 d extrinsic incubation inside WHO 8 to 12 d at 25 to 28 C",
                "mu_m": "0.12 per day, field low-mortality end, daily survival 0.887",
                "Lambda_m": "5000 per day, exploratory assumption; sensitivity quantified in reference/qc_episodes_fit.json",
                "N_h": N_H_SOURCE,
                "vector_initial_state": "S_m 40000, E_m 50, I_m 20; exploratory assumption, not biology",
                "delay_weeks": f"{DELAY_WEEKS} week; optimistic against PIDSR 2 to 3 week submission lags",
            },
            "boundary_condition": (
                "R_h=0 and S_h=N_h-E_h0-I_h0 at episode week 0 "
                "(analysis reset, not serology)"
            ),
            "seeds": {"E_h0": SEED_E0, "I_h0": SEED_I0},
            "climate": "neutral 1.0 throughout (response functions deferred)",
            "dt": DT,
            "delay_weeks": DELAY_WEEKS,
            "fit_weeks": FIT_WEEKS,
            "holdout_weeks": HOLD_WEEKS,
            "prior_exploratory_beta_bounds": [0.05, 0.6],
        },
        "data_availability": DATA_AVAILABILITY,
        "r0_coefficient": round(r0_product_coefficient(DEFAULT_FIXED), 10),
        "r0_one_product": round(transmission_product_for_r0(1.0, DEFAULT_FIXED), 10),
        "prior_bounds_max_product": 0.36,
        "prior_bounds_max_r0": round(
            r0_for_transmission_product(0.36, DEFAULT_FIXED), 10
        ),
        "prior_bounds_note": (
            "The prior fit script used beta bounds 0.05 to 0.6 for each "
            "coefficient, so its largest possible product was 0.36 and its "
            "largest possible R0 was the recorded prior_bounds_max_r0. Any "
            "R0 above 1 in this profile therefore uses coefficients outside "
            "that exploratory box. The profile reports those contacts "
            "instead of widening the box."
        ),
        "episodes": [
            {
                "year": e["year"],
                "selection_role": e["selection_role"],
                "observed_total": e["observed_total"],
                "observed_peak_value": e["observed_peak_value"],
                "observed_peak_week": e["observed_peak_week"],
            }
            for e in episodes
        ],
        "profiles": profiles,
        "ratio_sensitivity": {
            "probe_year": ratio_checks[0]["year"] if ratio_checks else None,
            "ratio_set": list(RATIO_SET),
            "checks": ratio_checks,
            "conclusion_unchanged_across_ratios": bool(ratio_stable),
            "note": (
                "A change in the ratio changes the individual coefficients "
                "and the trajectory. It does not identify the coefficients; "
                "it tests whether the product profile conclusion depends on "
                "the documented split."
            ),
        },
        "conclusion": conclusion,
        "evidence_compatible_r0_above_one_solution": bool(
            conclusion["joint_match_count"] > 0
        ),
        "gate_status": "FAIL (v1.0 episode validation gate is unchanged)",
        "total_seconds": round(time.perf_counter() - t0, 3),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {out} ({len(profiles)} profiles)")
    print(f"conclusion: {conclusion['code']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
