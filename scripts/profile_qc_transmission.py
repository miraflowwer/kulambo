"""Transmission identifiability profile for all qualifying QC episodes.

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

- Fix rho to a named analysis scenario and never optimize it. The
  low-reporting sensitivity scenario uses rho 0.05. It is not implied by
  expansion factors. The hospital-biased scenario uses rho 0.20 for a
  reporting interpretation in which severe or hospital-treated infections
  are more likely to appear in the data.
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

Primary profiles use every complete qualifying calendar year returned by
the authoritative selection function in scripts/fit_qc_episodes.py. The
default beta ratio is used for primary profiles. Full ratio sensitivity
uses every qualifying year, reporting scenario, and ratio in RATIO_SET.
Counting rule: 14 episodes times 2 rho scenarios times 3 ratios gives 84
profiles with 59 R0 points each, for 4,956 unique evaluations. The 28
primary profiles at ratio 1.0 are the ratio-1.0 subset reused from
primary_cache, not additional runs; 6,608 would double-count that subset.

Available data limits: the repository holds weekly case counts, climate
variables, and population. It holds no serology, no entomology, and no
vector-abundance measurements, so this profile does not use any and does
not invent them. Vector initial state and Lambda_m stay explicit
assumptions and are reported, not justified as fact.

Output: reference/qc_transmission_identifiability.json with provenance
and a written conclusion that separates a calibration or identifiability
limit, a structural model and data incompatibility, and a supercritical
diagnostic match. A diagnostic match outside the prior exploratory
coefficient bounds is not independently supported by this analysis.

Only stdlib plus the engine are used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seir_qc import (  # noqa: E402
    DEFAULT_BETA_BOUNDS,
    DEFAULT_BETA_RATIO,
    DEFAULT_FIXED,
    ENGINE_VERSION,
    ProfileSpec,
    RATIO_SET,
    RHO_PROVENANCE,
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
PRIOR_BETA_BOUNDS = tuple(DEFAULT_BETA_BOUNDS)


def select_qualifying_episodes(rows: list[dict]) -> list[dict]:
    """Return all episode metadata from the authoritative selection rule."""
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
    return sorted(stats, key=lambda s: s["year"])


def build_profile_specs() -> list[ProfileSpec]:
    """Return one fixed profile specification per reporting scenario."""
    return [
        ProfileSpec(
            rho_scenario=name,
            rho=value,
            ratio=DEFAULT_BETA_RATIO,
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


SUMMARY_COUNT_FIELDS = (
    "n_grid_points",
    "n_numerical_errors",
    "r0_above_one_points",
    "r0_above_one_beating_naive_fit_loss",
    "r0_above_one_matching_scale",
    "r0_above_one_matching_timing",
    "r0_above_one_diagnostic_joint_matches",
    "r0_above_one_diagnostic_joint_matches_within_prior_bounds",
    "r0_above_one_diagnostic_joint_matches_outside_prior_bounds",
    "beta_mh_at_lower_bound_count",
    "beta_mh_at_upper_bound_count",
    "beta_hm_at_lower_bound_count",
    "beta_hm_at_upper_bound_count",
    "beta_mh_outside_prior_bounds_count",
    "beta_hm_outside_prior_bounds_count",
)

SUMMARY_VALUE_FIELDS = (
    "naive_fit_loss_poisson",
    "best_fit_loss_poisson",
    "best_fit_r0",
    "best_scale_r0",
    "best_scale_total_ratio",
)


def _summary_record(profile: dict) -> dict:
    """Flatten one profile summary for classification and aggregate evidence."""
    summary = profile["summary"]
    return {
        "year": profile["year"],
        "rho_scenario": profile["rho_scenario"],
        "rho": profile["rho"],
        "beta_ratio_convention": profile["beta_ratio_convention"],
        **{key: summary[key] for key in SUMMARY_COUNT_FIELDS},
        **{key: summary[key] for key in SUMMARY_VALUE_FIELDS},
        "diagnostic_joint_match_r0_values": list(
            summary["diagnostic_joint_match_r0_values"]
        ),
        "diagnostic_joint_match_r0_values_within_prior_bounds": list(
            summary["diagnostic_joint_match_r0_values_within_prior_bounds"]
        ),
        "diagnostic_joint_match_r0_values_outside_prior_bounds": list(
            summary["diagnostic_joint_match_r0_values_outside_prior_bounds"]
        ),
        "any_point_beats_naive_fit_loss": bool(
            summary["any_point_beats_naive_fit_loss"]
        ),
    }


def _aggregate_summaries(records: list[dict]) -> dict:
    """Aggregate count evidence without hiding per-profile summaries."""
    aggregate = {
        "n_profiles": len(records),
        "n_grid_points": sum(int(r["n_grid_points"]) for r in records),
        "any_point_beats_naive_fit_loss": any(
            r["any_point_beats_naive_fit_loss"] for r in records
        ),
    }
    for key in SUMMARY_COUNT_FIELDS:
        if key == "n_grid_points":
            continue
        aggregate[key] = sum(int(r[key]) for r in records)
    for key in (
        "diagnostic_joint_match_r0_values",
        "diagnostic_joint_match_r0_values_within_prior_bounds",
        "diagnostic_joint_match_r0_values_outside_prior_bounds",
    ):
        aggregate[key] = [value for record in records for value in record[key]]
    return aggregate


def _group_records(records: list[dict], field: str) -> dict[str, list[dict]]:
    """Group flattened summaries by one stable string field."""
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(str(record[field]), []).append(record)
    return groups


def _classification_by_ratio(records: list[dict]) -> dict[str, dict]:
    """Classify each documented beta-ratio convention."""
    return {
        str(ratio): classify_conclusion(group)
        for ratio, group in _group_records(records, "beta_ratio_convention").items()
    }


def _classification_by_scenario(records: list[dict]) -> dict[str, dict]:
    """Classify each named reporting scenario."""
    return {
        name: classify_conclusion(group)
        for name, group in _group_records(records, "rho_scenario").items()
    }


def _classification_signature(result: dict) -> tuple:
    """Return the scientific classification fields used for stability checks."""
    return tuple(
        result[key]
        for key in (
            "code",
            "any_r0_above_one_joint_match",
            "any_joint_match_within_prior_supported_beta_bounds",
            "individual_beta_coefficients_identified",
            "bounds_widening_justified",
        )
    )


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
    rows = load_qc_weekly(args.workbook)
    sha = workbook_sha256(args.workbook)
    by_year: dict[int, list[dict]] = {}
    for row in rows:
        by_year.setdefault(row["YR"], []).append(row)
    episodes = select_qualifying_episodes(rows)
    if not episodes:
        raise ValueError("authoritative episode selection returned no qualifying years")
    specs = build_profile_specs()
    grid = grid_values(GRID_START, GRID_STOP, GRID_STEP)
    prior_bounds_max_product = PRIOR_BETA_BOUNDS[1] ** 2
    profiles: list[dict] = []
    primary_records: list[dict] = []
    primary_cache: dict[tuple[int, str, float], dict] = {}
    for item in episodes:
        year = item["year"]
        counts = [w["DC_QC"] for w in by_year[year]]
        for spec in specs:
            rec = profile_episode(year, counts, spec, spec.ratio)
            rec["observed"] = {
                "total": item["observed_total"],
                "peak_value": item["observed_peak_value"],
                "peak_week": item["observed_peak_week"],
                "weekly": [int(v) for v in counts],
            }
            profiles.append(rec)
            primary_records.append(_summary_record(rec))
            primary_cache[(year, spec.rho_scenario, spec.ratio)] = rec
            print(
                f"{year} {spec.rho_scenario}: best R0 "
                f"{rec['summary']['best_fit_r0']} "
                f"(loss {rec['summary']['best_fit_loss_poisson']}), "
                f"diagnostic joint matches "
                f"{rec['summary']['r0_above_one_diagnostic_joint_matches']}"
            )
    expected_primary_keys = {
        (item["year"], spec.rho_scenario, float(spec.ratio))
        for item in episodes
        for spec in specs
    }
    actual_primary_keys = {
        (record["year"], record["rho_scenario"], record["beta_ratio_convention"])
        for record in primary_records
    }
    primary_complete = (
        len(primary_records) == len(expected_primary_keys)
        and actual_primary_keys == expected_primary_keys
    )
    if not primary_complete:
        raise RuntimeError(
            "primary profile coverage does not match all qualifying episodes "
            "and reporting scenarios"
        )
    ratio_records: list[dict] = []
    for item in episodes:
        year = item["year"]
        counts = [w["DC_QC"] for w in by_year[year]]
        for spec in specs:
            for ratio in RATIO_SET:
                key = (year, spec.rho_scenario, ratio)
                rec = primary_cache.get(key)
                if rec is None:
                    rec = profile_episode(year, counts, spec, ratio)
                record = _summary_record(rec)
                ratio_records.append(record)
                print(
                    f"ratio {ratio} {year} {spec.rho_scenario}: "
                    f"diagnostic joint matches "
                    f"{record['r0_above_one_diagnostic_joint_matches']}"
                )
    expected_ratio_keys = {
        (item["year"], spec.rho_scenario, float(ratio))
        for item in episodes
        for spec in specs
        for ratio in RATIO_SET
    }
    actual_ratio_keys = {
        (record["year"], record["rho_scenario"], record["beta_ratio_convention"])
        for record in ratio_records
    }
    sensitivity_complete = (
        len(ratio_records) == len(expected_ratio_keys)
        and actual_ratio_keys == expected_ratio_keys
    )
    if not sensitivity_complete:
        raise RuntimeError(
            "ratio sensitivity coverage does not match all qualifying episodes, "
            "reporting scenarios, and documented ratios"
        )
    primary_aggregate = _aggregate_summaries(primary_records)
    ratio_aggregate = _aggregate_summaries(ratio_records)
    primary_by_scenario = {
        name: _aggregate_summaries(group)
        for name, group in _group_records(primary_records, "rho_scenario").items()
    }
    ratio_by_scenario = {
        name: _aggregate_summaries(group)
        for name, group in _group_records(ratio_records, "rho_scenario").items()
    }
    ratio_by_convention = {
        ratio: _aggregate_summaries(group)
        for ratio, group in _group_records(
            ratio_records, "beta_ratio_convention"
        ).items()
    }
    conclusion = classify_conclusion(primary_records)
    scenario_conclusions = _classification_by_scenario(primary_records)
    ratio_conclusions = _classification_by_ratio(ratio_records)
    scenario_signatures = {
        _classification_signature(result)
        for result in scenario_conclusions.values()
    }
    ratio_signatures = {
        _classification_signature(result)
        for result in ratio_conclusions.values()
    }
    observed_episodes = [
        {
            "year": item["year"],
            "observed_total": item["observed_total"],
            "observed_peak_value": item["observed_peak_value"],
            "observed_peak_week": item["observed_peak_week"],
            "weekly": [
                int(row["DC_QC"]) for row in by_year[item["year"]]
            ],
        }
        for item in episodes
    ]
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
        "rho_provenance": RHO_PROVENANCE,
        "beta_ratio_default": DEFAULT_BETA_RATIO,
        "beta_ratio_set": list(RATIO_SET),
        "grid": {
            "mode": PROFILE_MODE,
            "start": GRID_START,
            "stop": GRID_STOP,
            "step": GRID_STEP,
            "n_points": len(grid),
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
            "prior_exploratory_beta_bounds": list(PRIOR_BETA_BOUNDS),
        },
        "data_availability": DATA_AVAILABILITY,
        "r0_coefficient": round(r0_product_coefficient(DEFAULT_FIXED), 10),
        "r0_one_product": round(transmission_product_for_r0(1.0, DEFAULT_FIXED), 10),
        "prior_bounds_max_product": prior_bounds_max_product,
        "prior_bounds_max_r0": round(
            r0_for_transmission_product(prior_bounds_max_product, DEFAULT_FIXED), 10
        ),
        "prior_bounds_note": (
            f"The prior fit script used beta bounds {PRIOR_BETA_BOUNDS[0]} to "
            f"{PRIOR_BETA_BOUNDS[1]} for each coefficient, so its largest "
            f"possible product was {prior_bounds_max_product} and its "
            "largest possible R0 was the recorded prior_bounds_max_r0. Any "
            "R0 above 1 in this profile therefore uses coefficients outside "
            "that exploratory box. The profile reports those contacts "
            "instead of widening the box."
        ),
        "episode_selection": {
            "authoritative_function": "scripts/fit_qc_episodes.py:select_episodes",
            "rule": (
                "calendar year with exactly 52 rows, non-missing DC_QC in every "
                "week, FLAG_COVID == 0, and FLAG_PLAUSIBILITY == 0"
            ),
            "qualifying_years": [item["year"] for item in episodes],
            "n_qualifying_episodes": len(episodes),
        },
        "episodes": [
            {
                "year": e["year"],
                "observed_total": e["observed_total"],
                "observed_peak_value": e["observed_peak_value"],
                "observed_peak_week": e["observed_peak_week"],
            }
            for e in episodes
        ],
        "observed_episodes": observed_episodes,
        "profile_count": len(profiles),
        "total_grid_points_evaluated": primary_aggregate["n_grid_points"],
        "evaluation_counts": {
            "primary_profiles": len(profiles),
            "primary_grid_points": primary_aggregate["n_grid_points"],
            "ratio_sensitivity_profiles": len(ratio_records),
            "ratio_sensitivity_grid_points": ratio_aggregate["n_grid_points"],
            "all_ratio_grid_points": ratio_aggregate["n_grid_points"],
        },
        "coverage": {
            "n_profiles": len(ratio_records),
            "n_grid_evaluations": ratio_aggregate["n_grid_points"],
            "n_supercritical_points": ratio_aggregate["r0_above_one_points"],
            "n_numerical_errors": ratio_aggregate["n_numerical_errors"],
            "complete": sensitivity_complete,
            "primary_complete": primary_complete,
            "expected_primary_profiles": len(expected_primary_keys),
            "expected_ratio_sensitivity_profiles": len(expected_ratio_keys),
            "primary": primary_aggregate,
            "ratio_sensitivity": ratio_aggregate,
        },
        "aggregate_metrics": {
            "primary": primary_aggregate,
            "ratio_sensitivity": ratio_aggregate,
            "primary_by_rho_scenario": primary_by_scenario,
            "ratio_sensitivity_by_rho_scenario": ratio_by_scenario,
            "ratio_sensitivity_by_beta_ratio": ratio_by_convention,
        },
        "profiles": profiles,
        "ratio_sensitivity": {
            "ratio_set": list(RATIO_SET),
            "n_profiles": len(ratio_records),
            "n_grid_evaluations": ratio_aggregate["n_grid_points"],
            "scope": {
                "qualifying_years": [item["year"] for item in episodes],
                "rho_scenarios": list(RHO_SCENARIOS),
                "ratios": list(RATIO_SET),
            },
            "profiles": ratio_records,
            "classification_by_beta_ratio": ratio_conclusions,
            "conclusion_unchanged_across_ratios": len(ratio_signatures) == 1,
            "coverage_complete": sensitivity_complete,
            "note": (
                "Every qualifying episode and named reporting scenario is "
                "checked at every documented ratio. A change in the ratio "
                "changes the individual coefficients and trajectory. It does "
                "not identify the coefficients; it tests whether the product "
                "profile conclusion depends on the documented split."
            ),
        },
        "scenario_dependence": {
            "primary_classification_by_rho": scenario_conclusions,
            "classification_unchanged_across_rho_scenarios": len(scenario_signatures) == 1,
            "statement": (
                "Classification is compared across named rho scenarios; "
                "aggregate match and boundary counts remain scenario-specific."
            ),
        },
        "conclusion": conclusion,
        "r0_above_one_joint_match_found": bool(
            conclusion["r0_above_one_joint_match_found"]
        ),
        "r0_above_one_joint_match_within_prior_supported_beta_bounds": bool(
            conclusion["r0_above_one_joint_match_within_prior_supported_beta_bounds"]
        ),
        "diagnostic_joint_match_count": conclusion["diagnostic_joint_match_count"],
        "diagnostic_joint_match_within_prior_bounds_count": conclusion[
            "diagnostic_joint_match_within_prior_bounds_count"
        ],
        "diagnostic_joint_match_outside_prior_bounds_count": conclusion[
            "diagnostic_joint_match_outside_prior_bounds_count"
        ],
        "gate_status": "FAIL (v1.0 episode validation gate is unchanged)",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {out} ({len(profiles)} primary profiles, "
        f"{len(ratio_records)} ratio-sensitivity profiles)"
    )
    print(f"conclusion: {conclusion['code']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
