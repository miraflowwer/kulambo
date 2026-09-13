"""Fit independent single-season episode windows of QC dengue reports.

Why episodes, not one 2010-2025 trajectory: MODEL_SPEC section 42 states
the engine is an effective single-serotype outbreak process and must not
be read as the complete 2010-2025 dengue immune history (four serotypes,
no permanent cross-protection). Each episode therefore starts from its
own boundary condition below; nothing here claims knowledge of immunity
carried between years.

Episode boundary condition (recorded, not inferred): at week 0 of an
episode R_h = 0 and S_h = N_h - E_h0 - I_h0 with small seeded E_h0, I_h0.
That is a reset of the modeled susceptible pool at the episode start, an
explicit analysis choice, not a serological statement.

Episode selection (data-driven, reproducible): a calendar year qualifies
when all 52 weeks have FLAG_COVID == 0, FLAG_PLAUSIBILITY == 0, and a
present DC_QC count. DC_QC is complete for all 832 weeks per
audit/v0.1/missingness.csv; the COVID-flagged weeks are 2020-2021.

N_h = 3084270 persons, PSA 2024 Census of Population for Quezon City via
data/PSGC-2Q-2026-Publication-Datafile.csv (see docs/DATA_MANIFEST.md).

Method per episode: fit the first 40 weeks by seeded uniform random
search over effective transmission coefficients (beta_mh, beta_hm),
reporting fraction rho, delay, and seeded E_h0/I_h0; hold out the last 12
weeks. Robustness: three RNG seeds (train score AND holdout MAE for every
seed, plus train/holdout rank agreement), one-at-a-time ±10%
perturbation of all five fitted params at the winner, ±20% sensitivity of
each unevidenced fixed rate, vector-scale and Lambda_m assumption checks,
boundary-hit flags, residual diagnostics, and search-history
identifiability correlations (per MODEL_SPEC, beta components are
expected to be practically unidentifiable from incidence alone; Kao and
Eisenberg).

Fixed progression, recovery, and mortality rates are literature-informed
analysis choices, not production defaults (MODEL_SPEC s8): sigma_h 0.2
per day (5.0 d infection to infectiousness, proxy for Chan and Johansson
mean intrinsic incubation 5.9 d minus about 1 d pre-symptom
infectiousness; WHO symptom onset 4 to 10 d); gamma_h 0.2 per day
(5.0 d viremia; WHO most viremic 4 to 5 d); sigma_m 0.1 per day
(10.0 d extrinsic incubation inside WHO 8 to 12 d at 25 to 28 C);
mu_m 0.12 per day (field low-mortality end; daily survival 0.887).
Vector initial conditions, Lambda_m absolute scale, and search BOUNDS
remain unevidenced exploratory choices; their influence is quantified by
the sensitivity section instead of justified as fact. Reporting delay 1
week is optimistic against Philippines PIDSR 2 to 3 week submission lags
(WHO WPRO annex) and rho upper 0.6 exceeds the cited inverse expansion
factors 0.212766 (Undurraga EF 4.7) and 0.138889 (Edillo and Shepard EF
7.2); the fitted rho bound is retained for gate comparability, not
presented as an evidence-derived overall reporting fraction.

Coefficients are effective with no separate biting, abundance, or
per-bite claims (MODEL_SPEC s10.8; Kao and Eisenberg). Vector abundance
enters separately through Lambda_m/mu_m (N_m star), not inside beta. No
climate forcing is applied: climate response functions are deferred
pending a cited basis, so every multiplier is the neutral 1.0.

Output: reference/qc_episodes_fit.json with full provenance (engine and
app versions, workbook SHA256, config, per-episode results, timings).
Only stdlib plus the engine are used.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seir_qc import (  # noqa: E402
    ENGINE_VERSION,
    InitialState,
    Params,
    Scenario,
    basic_reproduction_number,
    calibrate_random_search,
    load_qc_weekly,
    mean_forecast,
    objective,
    run_scenario,
    temporal_holdout_split,
    metrics,
    workbook_sha256,
)
from seir_qc.interface import APP_VERSION  # noqa: E402

N_H = 3084270.0
N_H_SOURCE = (
    "PSA 2024 Census of Population, Quezon City total 3084270, "
    "via data/PSGC-2Q-2026-Publication-Datafile.csv ' 2024 Population ' field"
)
TRAIN_WEEKS = 40
HOLD_WEEKS = 12
SEEDS = (11, 22, 33)
N_ITER = 60
PERTURB = 0.10

BOUNDS = {
    "beta_mh": (0.05, 0.6),
    "beta_hm": (0.05, 0.6),
    "rho": (0.05, 0.6),
    "E_h0": (1.0, 2000.0),
    "I_h0": (1.0, 2000.0),
}
FIXED = {
    # sigma_h 0.2/day = 5.0 d infection to infectiousness: Chan and
    # Johansson mean IIP 5.9 d minus ~1 d pre-symptom infectiousness
    # (WHO onset 4-10 d). Corrects prior 0.5 (2.0 d), which was fast
    # versus the IIP-derived proxy. R0 is unaffected (sigma_h cancels).
    "sigma_h": 0.2,
    "gamma_h": 0.2,
    "sigma_m": 0.1,
    "mu_m": 0.12,
    "Lambda_m": 5000.0,
    "delay_weeks": 1,
    "dt": 0.25,
}


def select_episodes(rows: list[dict]) -> list[int]:
    """Return qualifying years in ascending order (see module docstring)."""
    by_year: dict[int, list[dict]] = {}
    for row in rows:
        by_year.setdefault(row["YR"], []).append(row)
    good = []
    for year in sorted(by_year):
        weeks = by_year[year]
        if len(weeks) != 52:
            continue
        if all(
            w["DC_QC"] is not None
            and w["FLAG_COVID"] == 0
            and w["FLAG_PLAUSIBILITY"] == 0
            for w in weeks
        ):
            good.append(year)
    return good


def _build_scenario(cand: dict, n_weeks: int, fixed: dict | None = None,
                    vector_scale: float = 1.0,
                    lambda_scale: float = 1.0) -> tuple[Scenario, Params]:
    """Build one candidate scenario and its effective parameter object."""
    f = dict(FIXED)
    if fixed:
        f.update(fixed)
    params = Params(
        beta_mh=cand["beta_mh"],
        beta_hm=cand["beta_hm"],
        sigma_h=f["sigma_h"],
        gamma_h=f["gamma_h"],
        sigma_m=f["sigma_m"],
        mu_m=f["mu_m"],
        Lambda_m=f["Lambda_m"] * lambda_scale,
        N_h=N_H,
    )
    e0 = float(cand["E_h0"])
    i0 = float(cand["I_h0"])
    init = InitialState(
        S_h=N_H - e0 - i0,
        E_h=e0,
        I_h=i0,
        R_h=0.0,
        S_m=40000.0 * vector_scale,
        E_m=50.0 * vector_scale,
        I_m=20.0 * vector_scale,
    )
    return (
        Scenario(
            name="fit",
            params=params,
            init=init,
            days=n_weeks * 7,
            dt=f["dt"],
            rho=float(cand["rho"]),
            delay_weeks=f["delay_weeks"],
        ),
        params,
    )


def _run_candidate(cand: dict, n_weeks: int, fixed: dict | None = None,
                   vector_scale: float = 1.0,
                   lambda_scale: float = 1.0):
    """Run one candidate and return its result plus effective parameters."""
    scenario, params = _build_scenario(
        cand, n_weeks, fixed=fixed, vector_scale=vector_scale,
        lambda_scale=lambda_scale,
    )
    return run_scenario(scenario), params


def make_sim(observed: list, n_weeks: int, fixed: dict | None = None,
             vector_scale: float = 1.0, lambda_scale: float = 1.0):
    """Return sim_fn mapping candidate dicts to expected weekly reports.

    fixed overrides FIXED rates/assumptions for sensitivity runs;
    vector_scale multiplies the vector initial conditions; lambda_scale
    multiplies Lambda_m (equilibrium abundance assumption check).
    """
    def sim_fn(cand: dict) -> list[float]:
        res, _ = _run_candidate(
            cand, n_weeks, fixed=fixed, vector_scale=vector_scale,
            lambda_scale=lambda_scale,
        )
        return [float(v) for v in res.expected_reported]

    return sim_fn


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    """Return Pearson r or None when either series has zero variance."""
    n = len(xs)
    if n != len(ys) or n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0.0 or syy == 0.0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def _residual_diagnostics(obs: list[float], exp: list[float]) -> dict:
    """Return train-window residual summaries (no distributional claims)."""
    r = [o - e for o, e in zip(obs, exp)]
    n = len(r)
    mean = sum(r) / n
    mae = sum(abs(v) for v in r) / n
    var = sum((v - mean) ** 2 for v in r) / n
    lag1 = None
    if n > 2:
        x, y = r[:-1], r[1:]
        lag1 = _pearson(x, y)
    return {
        "n": n,
        "mean": float(mean),
        "mae": float(mae),
        "variance": float(var),
        "lag1_autocorr": lag1,
        "frac_positive": float(sum(1 for v in r if v > 0) / n),
    }


def _trajectory_diagnostics(result, params: Params, train_weeks: int) -> dict:
    """Summarize the fitted trajectory mechanism without causal overreach."""
    train_day = train_weeks * 7
    return {
        "basic_reproduction_number": float(basic_reproduction_number(params)),
        "initial_susceptible_fraction": float(result.S_h[0] / N_H),
        "train_end_susceptible_fraction": float(result.S_h[train_day] / N_H),
        "holdout_end_susceptible_fraction": float(result.S_h[-1] / N_H),
        "initial_infectious_humans": float(result.I_h[0]),
        "train_end_infectious_humans": float(result.I_h[train_day]),
        "holdout_end_infectious_humans": float(result.I_h[-1]),
        "initial_infectious_mosquitoes": float(result.I_m[0]),
        "train_end_infectious_mosquitoes": float(result.I_m[train_day]),
        "holdout_end_infectious_mosquitoes": float(result.I_m[-1]),
        "holdout_expected_reported_total": float(
            sum(result.expected_reported[train_weeks:])
        ),
    }


def _maximum_bound_r0() -> float:
    """Return R0 at the upper beta bounds with configured fixed rates."""
    candidate = {
        "beta_mh": BOUNDS["beta_mh"][1],
        "beta_hm": BOUNDS["beta_hm"][1],
        "E_h0": 1.0,
        "I_h0": 1.0,
        "rho": 1.0,
    }
    _, params = _build_scenario(candidate, 1)
    return float(basic_reproduction_number(params))


def fit_episode(year: int, counts: list[int]) -> dict:
    """Fit one episode year; return train/holdout/robustness evidence."""
    train_idx, test_idx = temporal_holdout_split(len(counts), HOLD_WEEKS)
    train_obs = [counts[i] for i in train_idx]
    test_obs = [counts[i] for i in test_idx]
    # The report mapping yields exactly 0 for the first `delay` weeks (no
    # past flow exists yet), so a positive observed count there scores
    # infinite Poisson deviance for every candidate. Fitting compares the
    # explainable window only; full-window metrics below still show the
    # delay cost honestly.
    delay = int(FIXED["delay_weeks"])
    fit_obs = train_obs[delay:]
    sim_fn = make_sim(train_obs, len(train_idx))
    fit_sim = lambda cand: sim_fn(cand)[delay:]  # noqa: E731
    seed_runs = []
    t0 = time.perf_counter()
    for seed in SEEDS:
        best, score, history = calibrate_random_search(
            fit_sim, fit_obs, BOUNDS, N_ITER, seed
        )
        seed_runs.append({"seed": seed, "best": best, "train_score": score,
                          "history": history})
    fit_s = time.perf_counter() - t0
    winner = min(seed_runs, key=lambda r: r["train_score"])
    # Identifiability from the winner seed's search history: per-param
    # correlation with score, plus the beta_mh/beta_hm ridge check among
    # the top quartile (Kao and Eisenberg predict a product ridge, i.e.
    # the two effective coefficients trading off with score flat).
    whist = [r for r in seed_runs if r["seed"] == winner["seed"]][0]["history"]
    scores = [h["score"] for h in whist]
    ident = {}
    for name in BOUNDS:
        ident[f"corr_{name}_vs_score"] = _pearson(
            [h["params"][name] for h in whist], scores)
    top = sorted(whist, key=lambda h: h["score"])[: max(3, len(whist) // 4)]
    ident["top_quartile_corr_beta_mh_beta_hm"] = _pearson(
        [h["params"]["beta_mh"] for h in top],
        [h["params"]["beta_hm"] for h in top])
    ident["top_quartile_corr_logproduct_vs_score"] = _pearson(
        [math.log(h["params"]["beta_mh"] * h["params"]["beta_hm"]) for h in top],
        [h["score"] for h in top])
    full_res, full_params = _run_candidate(dict(winner["best"]), len(counts))
    full_exp = [float(v) for v in full_res.expected_reported]
    # Holdout skill for EVERY seed (not the winner alone): refits the
    # full-window trajectory from each seed's best train params.
    for run in seed_runs:
        exp_all = make_sim(counts, len(counts))(dict(run["best"]))
        hm = metrics(test_obs, exp_all[len(train_idx):])
        run["holdout_mae"] = hm["mae"]
        run["holdout_total_ratio"] = hm["total_ratio"]
        del run["history"]  # summarized by ident below; keeps artifact small
    by_train = sorted(seed_runs, key=lambda r: r["train_score"])
    by_hold = sorted(seed_runs, key=lambda r: r["holdout_mae"])
    rank_stable = [r["seed"] for r in by_train] == [r["seed"] for r in by_hold]
    train_m = metrics(train_obs, full_exp[: len(train_idx)])
    hold_m = metrics(test_obs, full_exp[len(train_idx):])
    naive_m = metrics(test_obs, mean_forecast(train_obs, len(test_idx)))
    resid = _residual_diagnostics(fit_obs, fit_sim(dict(winner["best"])))
    # (ident computed above from the winner seed's search history)
    base = float(objective(fit_obs, fit_sim(dict(winner["best"]))))
    pert = {}
    for name in ("beta_mh", "beta_hm", "rho", "E_h0", "I_h0"):
        row = {"base_deviance": base}
        for sign in (-1.0, 1.0):
            cand = dict(winner["best"])
            cand[name] = float(cand[name]) * (1.0 + sign * PERTURB)
            row[f"{sign:+.0%}"] = float(objective(fit_obs, fit_sim(cand)))
        pert[name] = row
    # Boundary hits: winner within 2% of a bound edge means the bound,
    # not the data, may be setting the value.
    hits = {}
    for name, (lo, hi) in BOUNDS.items():
        v = float(winner["best"][name])
        span = hi - lo
        hits[name] = bool(v - lo < 0.02 * span or hi - v < 0.02 * span)
    # Unevidenced-assumption sensitivity at the winner: fixed rates ±20%,
    # vector initial scale x0.5/x2, equilibrium abundance (Lambda_m) x0.5/x2.
    sens = {}
    for name in ("sigma_h", "gamma_h", "sigma_m", "mu_m"):
        for sign in (-1.0, 1.0):
            sfn = make_sim(train_obs, len(train_idx),
                           fixed={name: FIXED[name] * (1.0 + sign * 0.20)})
            sens[f"{name}{sign:+.0%}"] = float(
                objective(fit_obs, sfn(dict(winner["best"]))[delay:]))
    for tag, kw in (("vector_x0.5", {"vector_scale": 0.5}),
                    ("vector_x2", {"vector_scale": 2.0}),
                    ("lambda_x0.5", {"lambda_scale": 0.5}),
                    ("lambda_x2", {"lambda_scale": 2.0})):
        sfn = make_sim(train_obs, len(train_idx), **kw)
        sens[tag] = float(objective(fit_obs, sfn(dict(winner["best"]))[delay:]))
    sens["base_deviance"] = base
    beats_naive = bool(hold_m["mae"] < naive_m["mae"])
    return {
        "year": year,
        "train_weeks": len(train_idx),
        "holdout_weeks": len(test_idx),
        "seeds": seed_runs,
        "winner_seed": winner["seed"],
        "winner_params": winner["best"],
        "seed_rank_stable_train_vs_holdout": rank_stable,
        "boundary_hits": hits,
        "train_metrics": train_m,
        "holdout_metrics": hold_m,
        "holdout_naive_mean_metrics": naive_m,
        "beats_naive_holdout_mae": beats_naive,
        "identifiability": ident,
        "train_residuals": resid,
        "perturb_train_sse": pert,
        "assumption_sensitivity": sens,
        "trajectory_diagnostics": _trajectory_diagnostics(
            full_res, full_params, len(train_idx)
        ),
        "fit_seconds": fit_s,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the episode fit workflow and write the evidence file."""
    ap = argparse.ArgumentParser(description="Fit QC episode windows (B-003 evidence)")
    ap.add_argument("--workbook", default="data/aug2026-upri-noah-dengue-environmental-dataset-main/Dengue_Environmental Vars_Dataset.xlsx")
    ap.add_argument("--out", default="reference/qc_episodes_fit.json")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    rows = load_qc_weekly(args.workbook)
    sha = workbook_sha256(args.workbook)
    years = select_episodes(rows)
    by_year = {}
    for row in rows:
        by_year.setdefault(row["YR"], []).append(row)
    episodes = []
    for year in years:
        counts = [w["DC_QC"] for w in by_year[year]]
        episodes.append(fit_episode(year, counts))
        print(f"episode {year}: holdout MAE {episodes[-1]['holdout_metrics']['mae']:.1f}")
    n_beat = sum(1 for e in episodes if e["beats_naive_holdout_mae"])
    n_stable = sum(1 for e in episodes if e["seed_rank_stable_train_vs_holdout"])
    r0s = [e["trajectory_diagnostics"]["basic_reproduction_number"] for e in episodes]
    holdout_s = [
        e["trajectory_diagnostics"]["holdout_end_susceptible_fraction"]
        for e in episodes
    ]
    holdout_im = [
        e["trajectory_diagnostics"]["holdout_end_infectious_mosquitoes"]
        for e in episodes
    ]
    max_bound_r0 = _maximum_bound_r0()
    gate_verdict = (
        "FAIL: single-serotype episode fits do not demonstrate 12-week "
        f"holdout skill (beat naive train-mean MAE in {n_beat}/{len(episodes)} "
        f"episodes; train/holdout seed ranking agrees in {n_stable}/{len(episodes)}). "
        f"Winner replay diagnostics have basic reproduction numbers from "
        f"{min(r0s):.3f} to {max(r0s):.3f}; the configured beta bounds reach "
        f"only {max_bound_r0:.3f} with the fixed rates. Infectious mosquitoes "
        f"decay to at most {max(abs(v) for v in holdout_im):.3g} by holdout end "
        f"while the smallest holdout S_h/N_h is {min(holdout_s):.6f}. "
        "The decay is therefore a subcritical-transmission diagnostic under "
        "the stated analysis choices, not susceptible-pool depletion. "
        "The seed-order statistic is fit repeatability evidence only, not a "
        "parameter-sensitivity ranking stability test. Progression, recovery, "
        "and mortality rates are literature-informed analysis choices; vector "
        "initial conditions, Lambda_m scale, and search bounds (including rho "
        "upper and delay) remain unevidenced exploratory choices. "
        "This artifact records the failure honestly; it does not satisfy a "
        "research-grade validation gate and must not be cited as one."
    )
    interpretation = (
        f"Winner replays have basic reproduction numbers from {min(r0s):.3f} "
        f"to {max(r0s):.3f}; even the upper beta bounds with the fixed rates "
        f"give {max_bound_r0:.3f}. In those replays, the smallest holdout "
        f"susceptible fraction is {min(holdout_s):.6f} and infectious "
        f"mosquitoes end at no more than {max(abs(v) for v in holdout_im):.3g}. "
        "The near-zero holdout forecasts are consistent with subcritical "
        "transmission under the configured fixed rates, initial vector state, "
        "and search bounds, not with depletion of the susceptible pool. This "
        "is a diagnostic of the exploratory fit configuration, not evidence "
        "that the remaining exploratory choices (vector scale, bounds, rho "
        "upper, delay) are biologically valid or that a structural model "
        "extension is already justified. The train-versus-holdout "
        "seed order is reported for fit repeatability only and does not "
        "establish stable parameter-sensitivity rankings."
    )
    payload = {
        "engine_version": ENGINE_VERSION,
        "app_version": APP_VERSION,
        "workbook_sha256": sha,
        "N_h": N_H,
        "N_h_source": N_H_SOURCE,
        "boundary_condition": "R_h=0, S_h=N_h-E_h0-I_h0 at episode week 0 (analysis reset, not serology)",
        "spec_basis": "MODEL_SPEC s42: no single 2010-2025 immune-history trajectory; episode structure used",
        "climate": "neutral 1.0 throughout (response functions deferred)",
        "coefficients": "effective beta_mh/beta_hm (no separate biting/abundance/per-bite claims); abundance via Lambda_m/mu_m",
        "parameter_evidence": {
            "sigma_h": "0.2/day (5.0 d infection to infectiousness; Chan and Johansson mean IIP 5.9 d minus ~1 d pre-symptom infectiousness; WHO onset 4-10 d)",
            "gamma_h": "0.2/day (5.0 d viremia; WHO most viremic 4-5 d; Duong infectious ~2 d pre to ~6 d post onset)",
            "sigma_m": "0.1/day (10.0 d EIP inside WHO 8-12 d at 25-28 C)",
            "mu_m": "0.12/day (field low-mortality end; daily survival 0.887)",
            "vector_init_lambda_bounds": "exploratory, unevidenced; sensitivity quantified, not biology",
            "rho_delay": (
                "kept for gate comparability; rho upper 0.6 exceeds cited "
                "inverse expansion factors 0.212766 (Undurraga EF 4.7) and "
                "0.138889 (Edillo and Shepard EF 7.2); the fitted rho bound "
                "is not an evidence-derived overall reporting fraction; "
                "delay 1 week is optimistic vs WPRO 2-3 weeks"
            ),
        },
        "diagnostics": {
            "winner_basic_reproduction_number_min": min(r0s),
            "winner_basic_reproduction_number_max": max(r0s),
            "maximum_basic_reproduction_number_from_beta_bounds": max_bound_r0,
            "winner_holdout_susceptible_fraction_min": min(holdout_s),
            "winner_holdout_end_infectious_mosquitoes_max_abs": max(
                abs(v) for v in holdout_im
            ),
        },
        "interpretation": interpretation,
        "config": {"bounds": BOUNDS, "fixed": FIXED, "seeds": list(SEEDS),
                   "n_iter": N_ITER, "train_weeks": TRAIN_WEEKS,
                   "holdout_weeks": HOLD_WEEKS, "perturb": PERTURB},
        "episodes": episodes,
        "gate_verdict": gate_verdict,
        "total_seconds": time.perf_counter() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(episodes)} episodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
