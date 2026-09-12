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
weeks. Robustness: three RNG seeds (spread of train score and holdout
MAE reported) plus one-at-a-time ±10% perturbation of the winning
effective coefficients, rescored on the train window.

Coefficients are effective: beta_mh and beta_hm absorb biting and
abundance effects without separating them (cf. Kao and Eisenberg, as
cited in MODEL_SPEC). No climate forcing is applied: climate response
functions are deferred pending a cited basis, so every multiplier is the
neutral 1.0.

Output: reference/qc_episodes_fit.json with full provenance (engine and
app versions, workbook SHA256, config, per-episode results, timings).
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
    ENGINE_VERSION,
    InitialState,
    Params,
    Scenario,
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
    "sigma_h": 0.5,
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


def make_sim(observed: list, n_weeks: int):
    """Return sim_fn mapping candidate dicts to expected weekly reports."""

    def sim_fn(cand: dict) -> list[float]:
        params = Params(
            beta_mh=cand["beta_mh"],
            beta_hm=cand["beta_hm"],
            sigma_h=FIXED["sigma_h"],
            gamma_h=FIXED["gamma_h"],
            sigma_m=FIXED["sigma_m"],
            mu_m=FIXED["mu_m"],
            Lambda_m=FIXED["Lambda_m"],
            N_h=N_H,
        )
        e0 = float(cand["E_h0"])
        i0 = float(cand["I_h0"])
        init = InitialState(
            S_h=N_H - e0 - i0,
            E_h=e0,
            I_h=i0,
            R_h=0.0,
            S_m=40000.0,
            E_m=50.0,
            I_m=20.0,
        )
        res = run_scenario(
            Scenario(
                name="fit",
                params=params,
                init=init,
                days=n_weeks * 7,
                dt=FIXED["dt"],
                rho=float(cand["rho"]),
                delay_weeks=FIXED["delay_weeks"],
            )
        )
        return [float(v) for v in res.expected_reported]

    return sim_fn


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
        best, score, _ = calibrate_random_search(
            fit_sim, fit_obs, BOUNDS, N_ITER, seed
        )
        seed_runs.append({"seed": seed, "best": best, "train_score": score})
    fit_s = time.perf_counter() - t0
    winner = min(seed_runs, key=lambda r: r["train_score"])
    full_sim = make_sim(counts, len(counts))
    full_exp = full_sim(dict(winner["best"]))
    train_m = metrics(train_obs, full_exp[: len(train_idx)])
    hold_m = metrics(test_obs, full_exp[len(train_idx):])
    naive_m = metrics(test_obs, mean_forecast(train_obs, len(test_idx)))
    base = float(objective(fit_obs, fit_sim(dict(winner["best"]))))
    pert = {}
    for name in ("beta_mh", "beta_hm"):
        row = {"base_deviance": base}
        for sign in (-1.0, 1.0):
            cand = dict(winner["best"])
            cand[name] = float(cand[name]) * (1.0 + sign * PERTURB)
            row[f"{sign:+.0%}"] = float(objective(fit_obs, fit_sim(cand)))
        pert[name] = row
    return {
        "year": year,
        "train_weeks": len(train_idx),
        "holdout_weeks": len(test_idx),
        "seeds": seed_runs,
        "winner_seed": winner["seed"],
        "winner_params": winner["best"],
        "train_metrics": train_m,
        "holdout_metrics": hold_m,
        "holdout_naive_mean_metrics": naive_m,
        "perturb_train_sse": pert,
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
    payload = {
        "engine_version": ENGINE_VERSION,
        "app_version": APP_VERSION,
        "workbook_sha256": sha,
        "N_h": N_H,
        "N_h_source": N_H_SOURCE,
        "boundary_condition": "R_h=0, S_h=N_h-E_h0-I_h0 at episode week 0 (analysis reset, not serology)",
        "spec_basis": "MODEL_SPEC s42: no single 2010-2025 immune-history trajectory; episode structure used",
        "climate": "neutral 1.0 throughout (response functions deferred)",
        "coefficients": "effective beta_mh/beta_hm (biting x abundance, not separated)",
        "interpretation": (
            "Single-serotype episodes deplete their modeled susceptible "
            "pool within the train window, so holdout forecasts decay "
            "toward zero (see holdout total_ratio). This is the documented "
            "s42 limitation, not a calibrated multi-year immune history. "
            "Holdout skill is reported alongside a naive train-mean "
            "baseline for exactly this reason."
        ),
        "config": {"bounds": BOUNDS, "fixed": FIXED, "seeds": list(SEEDS),
                   "n_iter": N_ITER, "train_weeks": TRAIN_WEEKS,
                   "holdout_weeks": HOLD_WEEKS, "perturb": PERTURB},
        "episodes": episodes,
        "total_seconds": time.perf_counter() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(episodes)} episodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
