"""v0.4 climate forcing tests.

Fixtures use explicit synthetic values for math checks. No test needs
the source workbook.
"""

import numpy as np
import pytest

from seir_qc import InitialState, Params, simulate
from seir_qc.climate import (
    MULT_HI,
    MULT_LO,
    ClimateDriver,
    combined_multiplier,
    disable,
    rain_multiplier,
    simulate_with_climate,
    temp_multiplier,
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


def test_disabled_is_neutral():
    driver = disable()
    assert all(driver.get_multiplier(w) == 1.0 for w in range(10))
    assert ClimateDriver.constant().get_multiplier(3) == 1.0


def test_neutral_climate_matches_plain_sim():
    params, init = make_params(), make_init()
    plain = simulate(params, init, days=28)
    calm = simulate_with_climate(params, init, days=28, climate_weekly=None)
    for a, b in (
        (calm.S_h, plain.S_h),
        (calm.E_h, plain.E_h),
        (calm.I_h, plain.I_h),
        (calm.R_h, plain.R_h),
        (calm.S_m, plain.S_m),
        (calm.E_m, plain.E_m),
        (calm.I_m, plain.I_m),
        (calm.weekly_h_exp, plain.weekly_h_exp),
        (calm.weekly_h_inf, plain.weekly_h_inf),
    ):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)
    again = simulate_with_climate(params, init, days=28, climate_weekly=None)
    np.testing.assert_array_equal(again.S_h, calm.S_h)


def test_missing_is_neutral_not_zero():
    assert temp_multiplier(None) == 1.0
    assert rain_multiplier(None) == 1.0
    assert combined_multiplier(None, None) == 1.0
    assert combined_multiplier(None, 20.0) == pytest.approx(rain_multiplier(20.0))
    assert combined_multiplier(28.0, None) == pytest.approx(temp_multiplier(28.0))
    with pytest.raises(ValueError):
        temp_multiplier(None, "raise")
    with pytest.raises(ValueError):
        rain_multiplier(None, "raise")
    with pytest.raises(ValueError):
        combined_multiplier(None, None, "raise")


def test_rejects_bad_numbers():
    for bad in (float("nan"), float("inf"), float("-inf"), "hot", True):
        with pytest.raises(ValueError):
            temp_multiplier(bad)
        with pytest.raises(ValueError):
            rain_multiplier(bad)
    with pytest.raises(ValueError):
        rain_multiplier(-1.0)
    with pytest.raises(ValueError):
        temp_multiplier(28.0, "ignore")
    with pytest.raises(ValueError):
        ClimateDriver.constant(5.0)
    with pytest.raises(ValueError):
        ClimateDriver.from_multipliers([0.1])
    with pytest.raises(ValueError):
        ClimateDriver.constant(1.0).get_multiplier(-1)
    with pytest.raises(ValueError):
        ClimateDriver.constant(1.0).get_multiplier(1.5)


def test_temp_monotone_centered_bounded():
    assert temp_multiplier(28.0) == pytest.approx(1.0)
    assert temp_multiplier(24.0) < temp_multiplier(28.0) < temp_multiplier(32.0)
    for temp in (-30.0, 0.0, 20.0, 28.0, 37.0, 50.0):
        assert 0.5 <= temp_multiplier(temp) <= 1.5


def test_rain_monotone_saturating_bounded():
    assert rain_multiplier(0.0) == pytest.approx(0.7)
    assert rain_multiplier(10.0) < rain_multiplier(100.0)
    assert rain_multiplier(100.0) < rain_multiplier(500.0)
    for rain in (0.0, 5.0, 50.0, 200.0, 100000.0):
        assert 0.7 <= rain_multiplier(rain) <= 1.3


def test_combined_bounds_enforced():
    for temp, rain in ((45.0, 1000.0), (-30.0, 0.0), (28.0, 50.0), (20.0, 5.0)):
        assert MULT_LO <= combined_multiplier(temp, rain) <= MULT_HI
    hot_wet = combined_multiplier(40.0, 500.0)
    assert hot_wet == pytest.approx(
        min(MULT_HI, temp_multiplier(40.0) * rain_multiplier(500.0))
    )


def test_lag_uses_past_only():
    driver = ClimateDriver.from_multipliers([0.5, 1.5, 1.5, 1.5], lag_weeks=1)
    assert driver.get_multiplier(0) == 1.0
    assert driver.get_multiplier(1) == 0.5
    assert driver.get_multiplier(2) == 1.5
    with pytest.raises(ValueError):
        ClimateDriver.from_multipliers([1.0, 1.0], lag_weeks=-1)
    with pytest.raises(IndexError):
        ClimateDriver.from_multipliers([1.0]).get_multiplier(5)


def test_future_climate_does_not_change_past_weeks():
    params, init = make_params(), make_init()
    past_same_a = ClimateDriver.from_multipliers([1.2, 1.2, 0.4, 0.4])
    past_same_b = ClimateDriver.from_multipliers([1.2, 1.2, 1.8, 1.8])
    run_a = simulate_with_climate(params, init, days=28, climate_weekly=past_same_a)
    run_b = simulate_with_climate(params, init, days=28, climate_weekly=past_same_b)
    np.testing.assert_allclose(run_a.weekly_h_exp[:2], run_b.weekly_h_exp[:2])
    assert not np.allclose(run_a.weekly_h_exp[2:], run_b.weekly_h_exp[2:])
    lagged = ClimateDriver.from_multipliers([0.5, 0.5, 0.5, 0.5], lag_weeks=1)
    lagged_run = simulate_with_climate(params, init, days=14, climate_weekly=lagged)
    plain = simulate(params, init, days=7)
    np.testing.assert_allclose(lagged_run.weekly_h_exp[:1], plain.weekly_h_exp[:1])


def test_stronger_multiplier_gives_more_infections():
    params, init = make_params(), make_init()
    low = simulate_with_climate(params, init, days=28, climate_weekly=[0.5] * 4)
    high = simulate_with_climate(params, init, days=28, climate_weekly=[1.5] * 4)
    assert high.cum_h_exp[-1] > low.cum_h_exp[-1]
    assert high.R_h[-1] > low.R_h[-1]


def test_from_series_and_driver_checks():
    temps = [24.0, 28.0, 30.0, 26.0]
    rains = [5.0, 50.0, 200.0, 0.0]
    driver = ClimateDriver.from_series(temps, rains, lag_weeks=0)
    for week, (temp, rain) in enumerate(zip(temps, rains, strict=True)):
        assert driver.get_multiplier(week) == pytest.approx(
            combined_multiplier(temp, rain)
        )
    with pytest.raises(ValueError):
        ClimateDriver.from_series([28.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        ClimateDriver.from_series([], [])
    with pytest.raises(ValueError):
        simulate_with_climate(make_params(), make_init(), days=28,
                              climate_weekly=driver, lag_weeks=1)
    with pytest.raises(ValueError):
        simulate_with_climate(make_params(), make_init(), days=0,
                              climate_weekly=None)
