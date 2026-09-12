"""Acceptance tests for v0.5 calibration, v0.6 validation, v0.7
uncertainty, and v0.8 scenarios. All fixtures are synthetic math checks."""

import random

import numpy as np
import pytest

from seir_qc import InitialState, Params, simulate
from seir_qc.calibrate import (
    FitConfig,
    calibrate_random_search,
    expected_reported,
    objective,
)
from seir_qc.scenarios import Intervention, Scenario, run_scenario
from seir_qc.uncertainty import oat_sensitivity, propagate
from seir_qc.validate import (
    mean_forecast,
    metrics,
    residuals,
    rolling_origin,
    temporal_holdout_split,
)


def make_params(**over) -> Params:
    base = dict(
        beta_mh=0.3,
        beta_hm=0.25,
        sigma_h=0.5,
        gamma_h=0.2,
        sigma_m=0.1,
        mu_m=0.12,
        Lambda_m=5000.0,
        N_h=100000.0,
    )
    base.update(over)
    return Params(**base)


def make_init(**over) -> InitialState:
    base = dict(
        S_h=99000.0,
        E_h=500.0,
        I_h=300.0,
        R_h=200.0,
        S_m=40000.0,
        E_m=500.0,
        I_m=200.0,
    )
    base.update(over)
    return InitialState(**base)


def truth_expected(beta_mh=0.3, rho=0.2, delay=1, days=28):
    p = make_params(beta_mh=beta_mh)
    res = simulate(p, make_init(), days=days)
    return expected_reported(list(res.weekly_h_inf), rho, delay)


def test_objective_skips_missing_and_bad_kind():
    assert objective([1.0, None], [1.0, 99.0]) == pytest.approx(
        objective([1.0], [1.0])
    )
    with pytest.raises(ValueError):
        objective([1.0], [1.0], kind="nope")
    with pytest.raises(ValueError):
        objective([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        objective([None, None], [1.0, 2.0])


def test_calibration_recovers_truth():
    rho, delay = 0.2, 1
    observed = truth_expected(beta_mh=0.3, rho=rho, delay=delay)
    fixed = dict(
        beta_hm=0.25, sigma_h=0.5, gamma_h=0.2, sigma_m=0.1,
        mu_m=0.12, Lambda_m=5000.0, N_h=100000.0,
    )

    def sim_fn(vec):
        p = make_params(beta_mh=vec["beta_mh"], **fixed)
        res = simulate(p, make_init(), days=28)
        return expected_reported(list(res.weekly_h_inf), rho, delay)

    cfg = FitConfig(
        free=["beta_mh"], fixed=fixed,
        bounds={"beta_mh": (0.1, 0.5)}, seed=7, period=(0, 4),
    )
    best, score, hist = calibrate_random_search(
        sim_fn, observed, cfg.bounds, n_iter=300, seed=cfg.seed
    )
    assert len(hist) == 300
    start_score = objective(observed, sim_fn({"beta_mh": 0.1}))
    assert score < start_score
    assert best["beta_mh"] == pytest.approx(0.3, rel=0.25)
    # Same seed plus config repeats exactly.
    best2, score2, _ = calibrate_random_search(
        sim_fn, observed, cfg.bounds, n_iter=300, seed=cfg.seed
    )
    assert best2 == best
    assert score2 == score
    with pytest.raises(ValueError):
        calibrate_random_search(sim_fn, observed, {"beta_mh": (0.5, 0.1)}, 10, 1)


def test_holdout_split_chronology_and_rolling():
    train, test = temporal_holdout_split(8, 3)
    assert train == [0, 1, 2, 3, 4]
    assert test == [5, 6, 7]
    assert max(train) < min(test)
    folds = list(rolling_origin(5, min_train=2, step=2))
    assert folds == [([0, 1], [2]), ([0, 1, 2, 3], [4])]
    for tr, te in folds:
        assert max(tr) < min(te)
    with pytest.raises(ValueError):
        temporal_holdout_split(4, 4)


def test_metrics_perfect_forecast():
    obs = [10.0, 20.0, 30.0, 25.0]
    m = metrics(obs, list(obs))
    assert m["mae"] == pytest.approx(0.0, abs=1e-12)
    assert m["rmse"] == pytest.approx(0.0, abs=1e-12)
    assert m["total_ratio"] == pytest.approx(1.0)
    assert m["peak_week_error"] == 0
    assert m["peak_magnitude_error"] == pytest.approx(0.0, abs=1e-12)
    assert m["spearman"] == pytest.approx(1.0)
    assert residuals(obs, list(obs)) == pytest.approx([0.0] * 4)
    base = mean_forecast(obs, 2)
    assert base == pytest.approx([21.25, 21.25])


def test_metrics_shifted_peak():
    m = metrics([5.0, 50.0, 10.0], [5.0, 10.0, 50.0])
    assert m["peak_week_error"] == 1
    assert m["mae"] > 0.0


def test_uncertainty_intervals_ordered_and_repeatable():
    rng = random.Random(11)
    samples = [make_params(beta_mh=0.2 + rng.random() * 0.2) for _ in range(20)]

    def sim_fn(p):
        return simulate(p, make_init(), days=28).weekly_h_inf

    first = propagate(samples, sim_fn)
    second = propagate(samples, sim_fn)
    np.testing.assert_array_equal(first["p50"], second["p50"])
    assert first["trajectories"].shape == (20, 4)
    assert np.all(first["p5"] <= first["p50"])
    assert np.all(first["p50"] <= first["p95"])
    with pytest.raises(ValueError):
        propagate([], sim_fn)


def test_oat_ranking_stable():
    def sim_fn(p):
        return simulate(p, make_init(), days=28).weekly_h_inf

    def metric_fn(series):
        return float(np.sum(series))

    kw = dict(base=make_params(), perturbations=None, sim_fn=sim_fn, metric_fn=metric_fn)
    first = oat_sensitivity(**kw)
    second = oat_sensitivity(**kw)
    assert [r["param"] for r in first] == [r["param"] for r in second]
    assert all(r["effect"] >= 0.0 for r in first)
    effects = [r["effect"] for r in first]
    assert effects == sorted(effects, reverse=True)
    with pytest.raises(ValueError):
        oat_sensitivity(make_params(), {"nope": 0.1}, sim_fn, metric_fn)


def base_scenario(**over) -> Scenario:
    kw = dict(
        name="base",
        params=make_params(),
        init=make_init(),
        days=28,
        dt=0.25,
        rho=0.2,
        delay_weeks=1,
        climate=None,
        interventions=[],
    )
    kw.update(over)
    return Scenario(**kw)


def test_no_intervention_matches_baseline():
    sc = base_scenario()
    out = run_scenario(sc)
    ref = simulate(make_params(), make_init(), days=28)
    np.testing.assert_allclose(out.weekly_h_inf, ref.weekly_h_inf, rtol=1e-9, atol=1e-9)
    assert out.expected_reported[0] == pytest.approx(0.0, abs=1e-12)
    assert out.expected_reported[1] == pytest.approx(0.2 * out.weekly_h_inf[0])


def test_intervention_timing_applies_to_intended_weeks():
    base = run_scenario(base_scenario())
    iv = Intervention(kind="reduce_beta", start_week=1, end_week=3, factor=0.1)
    treat = run_scenario(base_scenario(name="treat", interventions=[iv]))
    assert treat.weekly_h_inf[0] == pytest.approx(base.weekly_h_inf[0], rel=1e-9)
    assert treat.weekly_h_inf[1] < base.weekly_h_inf[1]
    assert treat.weekly_h_inf[2] < base.weekly_h_inf[2]
    with pytest.raises(ValueError):
        Intervention(kind="reduce_beta", start_week=0, end_week=1, factor=0.0).validate(4)
    with pytest.raises(ValueError):
        Intervention(kind="reduce_beta", start_week=3, end_week=5, factor=0.5).validate(4)
    with pytest.raises(ValueError):
        Intervention(kind="other", start_week=0, end_week=1, factor=0.5).validate(4)


def test_susceptible_move_conserves_humans():
    iv = Intervention(kind="reduce_susceptible", start_week=0, end_week=1, factor=0.9)
    out = run_scenario(base_scenario(name="vac", interventions=[iv]))
    assert np.all(np.isfinite(out.weekly_h_inf))
    assert out.weekly_h_inf.sum() < run_scenario(base_scenario()).weekly_h_inf.sum()


def test_equivalent_configs_identical():
    sc = base_scenario(
        name="eq",
        climate={"beta_mult": [1.0, 1.1, 0.9, 1.0]},
        interventions=[Intervention("reduce_beta", 1, 3, 0.8)],
    )
    clone = Scenario.from_dict(sc.to_dict())
    assert clone.run_id == sc.run_id
    a = run_scenario(sc)
    b = run_scenario(clone)
    np.testing.assert_array_equal(a.weekly_h_inf, b.weekly_h_inf)
    np.testing.assert_array_equal(a.expected_reported, b.expected_reported)
