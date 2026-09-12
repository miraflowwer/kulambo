"""v0.2 core conformance tests from docs/MODEL_SPEC.md.

Fixtures use explicit synthetic values only for math checks, not biology.
N_h = 100000 keeps counts large. Rates give R0 above 1 so the endemic run
moves visibly within 56 days. Latent periods of 2 days (human) and 10 days
(mosquito) plus a short mosquito life keep all flows active in the window.
"""

import math

import numpy as np
import pytest

from seir_qc import InitialState, Params, basic_reproduction_number, simulate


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
    # Small seed of infection in both species; humans sum to N_h exactly.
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


def compartments(res):
    return [res.S_h, res.E_h, res.I_h, res.R_h, res.S_m, res.E_m, res.I_m]


def test_states_nonnegative():
    res = simulate(make_params(), make_init(), days=56)
    for arr in compartments(res):
        assert np.all(np.isfinite(arr))
        assert arr.min() >= -1e-9


def test_human_population_conserved():
    p = make_params()
    res = simulate(p, make_init(), days=56)
    total = res.S_h + res.E_h + res.I_h + res.R_h
    np.testing.assert_allclose(total, p.N_h, rtol=1e-9, atol=1e-6)


def test_cumulative_counters_monotone():
    res = simulate(make_params(), make_init(), days=56)
    for cum in (res.cum_h_exp, res.cum_h_inf, res.cum_m_exp):
        assert np.all(np.isfinite(cum))
        assert cum[0] == 0.0
        assert np.all(np.diff(cum) >= -1e-9)


def test_disease_free_stays_clean():
    p = make_params()
    n_m_star = p.Lambda_m / p.mu_m
    init = InitialState(
        S_h=p.N_h, E_h=0.0, I_h=0.0, R_h=0.0, S_m=n_m_star, E_m=0.0, I_m=0.0
    )
    res = simulate(p, init, days=28)
    for arr in (res.E_h, res.I_h, res.E_m, res.I_m):
        np.testing.assert_allclose(arr, 0.0, atol=1e-9)
    np.testing.assert_allclose(res.S_h, p.N_h, rtol=1e-12, atol=1e-9)
    for cum in (res.cum_h_exp, res.cum_h_inf, res.cum_m_exp):
        np.testing.assert_allclose(cum, 0.0, atol=1e-12)


def test_beta_mh_zero_blocks_human_infections():
    p = make_params(beta_mh=0.0)
    # Infectious mosquitoes present, yet no human can be infected.
    init = make_init(S_h=99500.0, E_h=0.0, I_h=0.0, R_h=500.0, I_m=200.0)
    res = simulate(p, init, days=28)
    np.testing.assert_allclose(res.cum_h_exp, 0.0, atol=1e-12)
    np.testing.assert_allclose(res.E_h, 0.0, atol=1e-9)
    np.testing.assert_allclose(res.I_h, 0.0, atol=1e-9)
    np.testing.assert_allclose(res.S_h, init.S_h, rtol=1e-12, atol=1e-9)


def test_beta_hm_zero_blocks_mosquito_infections():
    p = make_params(beta_hm=0.0)
    # Infectious humans present, yet no mosquito can be infected.
    init = make_init(E_m=0.0, I_m=0.0)
    res = simulate(p, init, days=28)
    np.testing.assert_allclose(res.cum_m_exp, 0.0, atol=1e-12)
    np.testing.assert_allclose(res.E_m, 0.0, atol=1e-9)
    np.testing.assert_allclose(res.I_m, 0.0, atol=1e-9)


def test_mosquito_equilibrium_no_infection():
    p = make_params()
    n_m_star = p.Lambda_m / p.mu_m
    init = InitialState(
        S_h=p.N_h, E_h=0.0, I_h=0.0, R_h=0.0, S_m=n_m_star, E_m=0.0, I_m=0.0
    )
    res = simulate(p, init, days=28)
    n_m = res.S_m + res.E_m + res.I_m
    np.testing.assert_allclose(n_m, n_m_star, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(res.S_m, n_m_star, rtol=1e-9, atol=1e-6)


def test_exposed_mosquitoes_die_before_infectious():
    # No new mosquito infections, so only the first E_m cohort can progress.
    # With death rate mu_m > 0, only a share sigma/(sigma+mu) survives E.
    p = make_params(beta_hm=0.0)
    e0 = 1000.0
    init = InitialState(
        S_h=p.N_h - 10.0,
        E_h=0.0,
        I_h=10.0,
        R_h=0.0,
        S_m=p.Lambda_m / p.mu_m,
        E_m=e0,
        I_m=0.0,
    )
    res = simulate(p, init, days=60)
    # Peak infectious mosquitoes stay well below the first exposed cohort.
    assert res.I_m.max() < e0
    # Independent check: total E->I flow from the daily path stays below e0.
    progressed = float(np.trapezoid(p.sigma_m * res.E_m, res.times))
    assert 0.0 < progressed < e0
    # Cohort mostly gone by day 60 through progress plus death.
    assert res.E_m[-1] < 0.01 * e0


def test_infectious_mosquitoes_exit_only_via_mortality():
    # With E_m = 0 and no new infections, dI_m/dt = -mu_m * I_m exactly.
    p = make_params(beta_hm=0.0)
    i0 = 500.0
    n_m_star = p.Lambda_m / p.mu_m
    init = InitialState(
        S_h=p.N_h, E_h=0.0, I_h=0.0, R_h=0.0, S_m=n_m_star - i0, E_m=0.0, I_m=i0
    )
    res = simulate(p, init, days=28)
    np.testing.assert_allclose(res.E_m, 0.0, atol=1e-9)
    expected = i0 * np.exp(-p.mu_m * res.times)
    np.testing.assert_allclose(res.I_m, expected, rtol=1e-3, atol=1e-6)


def test_weekly_incidence_equals_flow_integral():
    res = simulate(make_params(), make_init(), days=28)
    # Exactness: weekly blocks are differences of cumulative counters.
    for weekly, cum in (
        (res.weekly_h_exp, res.cum_h_exp),
        (res.weekly_h_inf, res.cum_h_inf),
        (res.weekly_m_exp, res.cum_m_exp),
    ):
        assert len(weekly) == 4
        for w in range(4):
            assert weekly[w] == pytest.approx(cum[7 * (w + 1)] - cum[7 * w])
    # Counters track real flows: each week total is near the trapezoid
    # integral of the matching rate rebuilt from daily compartments.
    p = make_params()
    n = p.N_h
    j_h_exp = p.beta_mh * res.I_m * res.S_h / n
    j_h_inf = p.sigma_h * res.E_h
    j_m_exp = p.beta_hm * res.I_h * res.S_m / n
    for weekly, rate in (
        (res.weekly_h_exp, j_h_exp),
        (res.weekly_h_inf, j_h_inf),
        (res.weekly_m_exp, j_m_exp),
    ):
        trap = np.array(
            [np.trapezoid(rate[w * 7 : w * 7 + 8], dx=1.0) for w in range(4)]
        )
        np.testing.assert_allclose(weekly, trap, rtol=0.05, atol=0.5)


def test_dt_halving_stable():
    p = make_params()
    init = make_init()
    coarse = simulate(p, init, days=28, dt=0.5)
    fine = simulate(p, init, days=28, dt=0.25)
    for a, b in zip(compartments(coarse), compartments(fine)):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-6)
    for a, b in (
        (coarse.weekly_h_exp, fine.weekly_h_exp),
        (coarse.weekly_h_inf, fine.weekly_h_inf),
        (coarse.weekly_m_exp, fine.weekly_m_exp),
    ):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-6)


def test_r0_matches_spec():
    p = make_params()
    n_m_star = p.Lambda_m / p.mu_m
    expected = math.sqrt(
        p.beta_mh * p.beta_hm / (p.gamma_h * p.mu_m) * (n_m_star / p.N_h)
    ) * math.sqrt(p.sigma_m / (p.sigma_m + p.mu_m))
    assert basic_reproduction_number(p) == pytest.approx(expected)
    assert basic_reproduction_number(make_params(beta_mh=0.0)) == 0.0
    assert basic_reproduction_number(make_params(beta_hm=0.0)) == 0.0


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        make_params(beta_mh=-0.1)
    with pytest.raises(ValueError):
        make_params(sigma_h=0.0)
    with pytest.raises(ValueError):
        make_params(mu_m=0.0)
    with pytest.raises(ValueError):
        make_params(N_h=0.0)
    with pytest.raises(ValueError):
        InitialState(
            S_h=-1.0, E_h=0.0, I_h=0.0, R_h=0.0, S_m=1.0, E_m=0.0, I_m=0.0
        )
    with pytest.raises(ValueError):
        # Human states sum to 99999, not N_h = 100000.
        simulate(make_params(), make_init(S_h=98999.0), days=7)
    with pytest.raises(ValueError):
        simulate(make_params(), make_init(), days=0)
    with pytest.raises(ValueError):
        # dt = 0.3 does not split one day into equal steps.
        simulate(make_params(), make_init(), days=7, dt=0.3)


def test_deterministic_same_inputs():
    p = make_params()
    init = make_init()
    first = simulate(p, init, days=28)
    second = simulate(p, init, days=28)
    for a, b in zip(compartments(first), compartments(second)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(first.weekly_h_exp, second.weekly_h_exp)
