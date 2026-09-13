"""Regression tests for the single episode transmission identifiability
profile (v1.0 diagnostic). These tests lock the diagnostic math, the
reproducibility of the artifact, and the honest conclusion. They do not
change engine equations or the v1.0 validation gate.
"""

import importlib.util
import json
import math
from pathlib import Path

import pytest

import seir_qc
from seir_qc import (
    DEFAULT_FIXED,
    RATIO_SET,
    RHO_SCENARIOS,
    beta_values_from_product,
    classify_conclusion,
    evaluate_point,
    grid_values,
    naive_baseline,
    r0_for_transmission_product,
    r0_product_coefficient,
    summarize_profile,
    transmission_product_for_r0,
)
from seir_qc.model import basic_reproduction_number
from seir_qc.identify import make_params, run_product

ARTIFACT = (
    Path(__file__).resolve().parents[1]
    / "reference"
    / "qc_transmission_identifiability.json"
)
SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "profile_qc_transmission.py"
)

# A short synthetic episode with a clear single wave, used only for math
# checks. It is not a biological fixture.
SYNTHETIC = [
    2, 3, 5, 8, 12, 18, 26, 34, 42, 48, 50, 47, 40, 32, 25, 19,
    14, 10, 7, 5, 4, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
]


def _load_script_module():
    spec = importlib.util.spec_from_file_location("profile_qc_transmission_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_product_round_trips_through_r0():
    for r0 in (0.0, 0.25, 1.0, 1.5, 2.75):
        product = transmission_product_for_r0(r0, DEFAULT_FIXED)
        assert r0_for_transmission_product(product, DEFAULT_FIXED) == pytest.approx(r0)


def test_product_reproduces_engine_r0():
    product = transmission_product_for_r0(1.4, DEFAULT_FIXED)
    beta_mh, beta_hm = beta_values_from_product(product, 1.0)
    params = make_params(product, 1.0, DEFAULT_FIXED)
    assert params.beta_mh == pytest.approx(beta_mh)
    assert params.beta_hm == pytest.approx(beta_hm)
    # The analytic helper and the engine formula must agree.
    assert basic_reproduction_number(params) == pytest.approx(1.4, rel=1e-12)


def test_ratio_split_preserves_product_and_changes_individuals():
    product = 5.0
    for ratio in RATIO_SET:
        bmh, bhm = beta_values_from_product(product, ratio)
        assert bmh * bhm == pytest.approx(product)
        assert bmh / bhm == pytest.approx(ratio)
    # Different ratios give different individual values for one product.
    a = beta_values_from_product(product, 0.1)
    b = beta_values_from_product(product, 10.0)
    assert a != b
    assert a[0] * a[1] == pytest.approx(b[0] * b[1])


def test_bad_inputs_raise_loudly():
    with pytest.raises(ValueError):
        beta_values_from_product(-1.0, 1.0)
    with pytest.raises(ValueError):
        beta_values_from_product(1.0, 0.0)
    with pytest.raises(ValueError):
        beta_values_from_product(1.0, math.inf)
    with pytest.raises(ValueError):
        transmission_product_for_r0(-0.5, DEFAULT_FIXED)
    with pytest.raises(ValueError):
        r0_for_transmission_product(float("nan"), DEFAULT_FIXED)
    with pytest.raises(ValueError):
        r0_product_coefficient({**DEFAULT_FIXED, "gamma_h": 0.0})
    with pytest.raises(ValueError):
        grid_values(0.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        grid_values(1.0, 0.0, 0.1)


def test_rho_scenarios_are_fixed_evidence_values():
    assert RHO_SCENARIOS == {"overall_reporting": 0.05, "hospital_biased": 0.20}


def test_evaluate_point_records_shape_and_provenance_fields():
    row = evaluate_point(
        1.1, SYNTHETIC, RHO_SCENARIOS["overall_reporting"], DEFAULT_FIXED
    )
    for key in (
        "r0",
        "transmission_product",
        "beta_mh",
        "beta_hm",
        "fit_loss_poisson",
        "predicted_total",
        "observed_total",
        "total_ratio",
        "predicted_peak_value",
        "predicted_peak_week",
        "observed_peak_value",
        "observed_peak_week",
        "peak_week_error",
        "peak_magnitude_error",
        "min_susceptible_fraction",
        "max_infectious_mosquitoes",
        "infectious_mosquitoes_at_predicted_peak",
        "infectious_mosquitoes_final",
    ):
        assert key in row
    assert len(row["predicted_reported"]) == len(SYNTHETIC)
    assert row["r0"] == pytest.approx(1.1)
    assert row["beta_mh"] * row["beta_hm"] == pytest.approx(
        row["transmission_product"], rel=1e-6
    )
    assert 0.0 <= row["min_susceptible_fraction"] <= 1.0
    assert row["max_infectious_mosquitoes"] >= 0.0
    assert row["observed_peak_week"] == SYNTHETIC.index(max(SYNTHETIC)) + 1


def test_evaluate_point_is_reproducible():
    kwargs = dict(rho=RHO_SCENARIOS["overall_reporting"])
    a = evaluate_point(1.2, SYNTHETIC, fixed=DEFAULT_FIXED, **kwargs)
    b = evaluate_point(1.2, SYNTHETIC, fixed=DEFAULT_FIXED, **kwargs)
    assert a == b


def test_high_r0_can_raise_numerical_error_row_not_crash():
    # A very large coefficient makes the explicit step unstable. The
    # profile must record the rejection instead of raising to the caller.
    row = evaluate_point(
        60.0, SYNTHETIC, RHO_SCENARIOS["overall_reporting"], DEFAULT_FIXED
    )
    assert row["fit_loss_poisson"] is None
    assert row["numerical_error"]


def test_grid_values_are_inclusive_and_stable():
    grid = grid_values(0.1, 0.3, 0.05)
    assert grid == [0.1, 0.15, 0.2, 0.25, 0.3]
    assert len(grid_values(0.1, 3.0, 0.05)) == 59


def test_summarize_profile_detects_joint_scenario_shape():
    # A synthetic set of rows with one clear joint match.
    rows = [
        {"r0": 0.5, "fit_loss_poisson": 100.0, "total_ratio": 0.4,
         "peak_week_error": -10, "numerical_error": None},
        {"r0": 1.2, "fit_loss_poisson": 5.0, "total_ratio": 1.1,
         "peak_week_error": 1, "numerical_error": None},
        {"r0": 1.6, "fit_loss_poisson": 20.0, "total_ratio": 4.0,
         "peak_week_error": 20, "numerical_error": None},
    ]
    summary = summarize_profile(rows, naive_loss=50.0)
    assert summary["r0_above_one_joint_matches"] == 1
    assert summary["joint_match_r0_values"] == [1.2]
    assert summary["r0_above_one_matching_scale"] == 1
    assert summary["r0_above_one_matching_timing"] == 1
    # Both R0 above 1 points score better than the naive loss of 50.0.
    assert summary["r0_above_one_beating_naive_fit_loss"] == 2


def test_classify_conclusion_three_branches():
    super_case = [{
        "rho_scenario": "overall_reporting", "r0_above_one_joint_matches": 1,
        "r0_above_one_matching_scale": 1, "r0_above_one_matching_timing": 1,
    }]
    structural = [{
        "rho_scenario": "overall_reporting", "r0_above_one_joint_matches": 0,
        "r0_above_one_matching_scale": 2, "r0_above_one_matching_timing": 3,
    }]
    calibration = [{
        "rho_scenario": "overall_reporting", "r0_above_one_joint_matches": 0,
        "r0_above_one_matching_scale": 0, "r0_above_one_matching_timing": 0,
    }]
    assert classify_conclusion(super_case)["code"] == (
        "evidence_compatible_supercritical_solution"
    )
    assert classify_conclusion(super_case)["category_number"] == 3
    assert classify_conclusion(structural)["code"] == (
        "structural_model_data_incompatibility"
    )
    assert classify_conclusion(structural)["category_number"] == 2
    assert classify_conclusion(calibration)["code"] == (
        "calibration_identifiability_limitation"
    )
    assert classify_conclusion(calibration)["category_number"] == 1


def test_naive_baseline_is_a_constant_train_mean():
    base = naive_baseline(SYNTHETIC, 40, 12, 1)
    train = SYNTHETIC[:40]
    assert base["train_mean"] == pytest.approx(sum(train) / len(train))
    assert base["fit_loss_poisson"] is not None
    assert base["fit_loss_poisson"] >= 0.0
    assert base["holdout_mae"] >= 0.0


def test_select_representative_episodes_roles_and_uniqueness():
    mod = _load_script_module()
    rows = seir_qc.load_qc_weekly(
        Path(__file__).resolve().parents[1]
        / "data"
        / "aug2026-upri-noah-dengue-environmental-dataset-main"
        / "Dengue_Environmental Vars_Dataset.xlsx"
    )
    episodes = mod.select_representative_episodes(rows)
    roles = [e["selection_role"] for e in episodes]
    years = [e["year"] for e in episodes]
    assert len(years) == len(set(years))
    assert any("smallest" in r for r in roles)
    assert any("median" in r for r in roles)
    assert any("largest" in r for r in roles)
    assert any("latest peak" in r for r in roles)
    for item in episodes:
        assert item["observed_total"] > 0
        assert 1 <= item["observed_peak_week"] <= 52


def test_artifact_records_identifiability_evidence_and_honest_gate():
    payload = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert payload["profile_mode"] == "r0"
    assert payload["profile_quantity"] == "B = beta_mh * beta_hm (transmission product)"
    assert "not claimed to be separately identified" in payload[
        "identifiability_statement"
    ]
    assert payload["rho_scenarios"] == {"overall_reporting": 0.05, "hospital_biased": 0.20}
    assert "never optimized" in payload["rho_policy"]
    assert payload["gate_status"].startswith("FAIL")
    assert payload["fixed_assumptions"]["rates"]["sigma_h"] == pytest.approx(0.2)
    assert payload["fixed_assumptions"]["rates"]["N_h"] == pytest.approx(3084270.0)
    assert payload["grid"]["n_points"] == 59
    assert payload["beta_ratio_set"] == list(RATIO_SET)
    # The profile reaches R0 above 1, so it must leave the prior
    # exploratory coefficient box and say so.
    assert payload["prior_bounds_max_product"] == pytest.approx(0.36)
    assert payload["prior_bounds_max_r0"] < 1.0
    assert payload["r0_one_product"] > payload["prior_bounds_max_product"]
    assert "outside" in payload["prior_bounds_note"]
    assert payload["data_availability"]["serology"].startswith("absent")
    assert payload["data_availability"]["entomology"].startswith("absent")
    assert payload["conclusion"]["code"] in (
        "calibration_identifiability_limitation",
        "structural_model_data_incompatibility",
        "evidence_compatible_supercritical_solution",
    )
    assert payload["evidence_compatible_r0_above_one_solution"] == (
        payload["conclusion"]["joint_match_count"] > 0
    )


def test_artifact_profiles_are_complete_and_internally_consistent():
    payload = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert payload["profiles"], "artifact must hold at least one profile"
    for profile in payload["profiles"]:
        assert profile["rho"] == RHO_SCENARIOS[profile["rho_scenario"]]
        assert profile["naive_baseline"]["fit_loss_poisson"] is not None
        grid = profile["grid"]
        assert len(grid) == payload["grid"]["n_points"]
        assert [row["r0"] for row in grid] == sorted(row["r0"] for row in grid)
        observed = profile["observed"]["weekly"]
        assert len(observed) == 52
        for row in grid:
            assert len(row["predicted_reported"]) == len(observed)
            assert "observed_reported" not in row
            if row["fit_loss_poisson"] is None:
                assert row["numerical_error"]
                continue
            assert row["observed_total"] == pytest.approx(float(sum(observed)))
            assert row["total_ratio"] == pytest.approx(
                row["predicted_total"] / row["observed_total"],
                rel=1e-3, abs=1e-6,
            )
            assert row["peak_week_error"] == (
                row["predicted_peak_week"] - row["observed_peak_week"]
            )
            assert 0.0 <= row["min_susceptible_fraction"] <= 1.0
        # Bound contacts are recorded per row and counted in the summary.
        summary = profile["summary"]
        assert summary["beta_mh_outside_prior_bounds_count"] == sum(
            1 for row in grid if row["beta_mh_outside_prior_bounds"]
        )
        assert summary["beta_hm_outside_prior_bounds_count"] == sum(
            1 for row in grid if row["beta_hm_outside_prior_bounds"]
        )
        assert summary["beta_mh_outside_prior_bounds_count"] > 0
    # The ratio sensitivity check must include the documented ratio set.
    assert payload["ratio_sensitivity"]["ratio_set"] == list(RATIO_SET)
    assert len(payload["ratio_sensitivity"]["checks"]) == len(RATIO_SET)


def test_saved_artifact_conclusion_is_stable_under_recomputation():
    """Recompute one profile point from the artifact inputs and compare."""
    payload = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    profile = payload["profiles"][0]
    observed = profile["observed"]["weekly"]
    point = profile["grid"][0]
    recomputed = evaluate_point(
        point["r0"],
        observed,
        profile["rho"],
        DEFAULT_FIXED,
        ratio=profile["beta_ratio_convention"],
        seed_e0=payload["fixed_assumptions"]["seeds"]["E_h0"],
        seed_i0=payload["fixed_assumptions"]["seeds"]["I_h0"],
        dt=payload["fixed_assumptions"]["dt"],
        delay_weeks=payload["fixed_assumptions"]["delay_weeks"],
        fit_weeks=payload["fixed_assumptions"]["fit_weeks"],
    )
    assert recomputed == point
