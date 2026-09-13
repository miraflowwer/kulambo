"""Follow-up review regressions and NumericalError HTTP path."""

import dataclasses
import importlib.util
import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from seir_qc import (
    ENGINE_VERSION,
    ClimateDriver,
    Intervention,
    Scenario,
    run_scenario,
)
from seir_qc.interface import baseline_scenario, result_to_dict
from seir_qc.interface import scenario_with_driver
from seir_qc.scenarios import _check_climate
import seir_qc.server as server_module
from seir_qc.server import make_server
from seir_qc.simulate import MAX_DAYS, NumericalError, simulate


def _post(base, payload):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(base + "/api/v1/run", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def test_null_beta_mult_raises_not_disconnects():
    with pytest.raises(ValueError):
        _check_climate({"beta_mult": None}, 8)


def test_null_beta_mult_returns_structured_400():
    srv = make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        sc = baseline_scenario().to_dict()
        sc["climate"] = {"beta_mult": None}
        code, payload = _post(base, sc)
        assert code == 400
        assert "error" in payload
    finally:
        srv.shutdown()
        srv.server_close()


def test_numerical_error_returns_structured_400():
    srv = make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        sc = baseline_scenario().to_dict()
        sc["params"]["gamma_h"] = 3.0
        sc["params"]["beta_mh"] = 0.0
        sc["params"]["beta_hm"] = 0.0
        sc["init"] = {"S_h": 99999.0, "E_h": 0.0, "I_h": 1.0, "R_h": 0.0,
                      "S_m": 40000.0, "E_m": 0.0, "I_m": 0.0}
        sc["dt"] = 1.0
        sc["days"] = 7
        code, payload = _post(base, sc)
        assert code == 400
        assert "error" in payload
    finally:
        srv.shutdown()
        srv.server_close()


def test_unstable_grid_raises_numerical_error():
    from seir_qc import InitialState, Params

    p = Params(beta_mh=0.0, beta_hm=0.0, sigma_h=0.5, gamma_h=3.0,
               sigma_m=0.1, mu_m=0.12, Lambda_m=5000.0, N_h=100000.0)
    init = InitialState(S_h=99999.0, E_h=0.0, I_h=1.0, R_h=0.0,
                        S_m=40000.0, E_m=0.0, I_m=0.0)
    with pytest.raises(NumericalError):
        simulate(p, init, days=7, dt=1.0)


def test_scenario_enforces_max_duration():
    sc = baseline_scenario()
    too_long = ((int(MAX_DAYS) // 7) + 1) * 7
    bad = dataclasses.replace(sc, days=too_long)
    with pytest.raises(ValueError):
        bad.n_weeks()


def test_intervention_boundary_state_visible_at_event_day():
    sc = baseline_scenario()
    plain = run_scenario(sc)
    iv = Intervention(kind="reduce_susceptible", start_week=1, end_week=2, factor=0.5)
    moved = run_scenario(dataclasses.replace(sc, interventions=[iv]))
    assert moved.S_h[7] < 0.6 * plain.S_h[7]


def test_driver_meta_roundtrip_and_scenario_carry():
    d = ClimateDriver.from_multipliers([1.0, 1.1], lag_weeks=1, source="probe")
    m = d.meta()
    assert m["lag_weeks"] == 1 and m["source"] == "probe"
    assert m["bounds"] == [0.35, 1.95]
    assert ClimateDriver.from_dict(d.to_dict()) == d
    sc = dataclasses.replace(baseline_scenario(), days=14, climate=d)
    assert sc.climate["meta"]["source"] == "probe"
    assert sc.climate["beta_mult"] == [1.0, 1.0]


def test_driver_adapter_preserves_metadata_in_serialized_result():
    driver = ClimateDriver.from_multipliers(
        [1.0] * 8, lag_weeks=1, source="test-source"
    )
    result = result_to_dict(
        run_scenario(scenario_with_driver(baseline_scenario(), driver))
    )
    assert result["scenario"]["climate"]["meta"] == driver.meta()


def test_audit_hash_normalizes_crlf_split_at_chunk_boundary(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "audit_v0_1.py"
    spec = importlib.util.spec_from_file_location("audit_v0_1_for_test", path)
    audit = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(audit)

    ordinary = b"alpha\r\nbeta\r\ngamma\r\n"
    ordinary_crlf = tmp_path / "ordinary.csv"
    ordinary_lf = tmp_path / "ordinary-lf.csv"
    ordinary_crlf.write_bytes(ordinary)
    ordinary_lf.write_bytes(ordinary.replace(b"\r\n", b"\n"))
    assert audit.sha256(ordinary_crlf) == audit.sha256(ordinary_lf)

    boundary = b"x" * (1024 * 1024 - 1) + b"\r\nend\r\n"
    crlf = tmp_path / "boundary.csv"
    lf = tmp_path / "boundary-lf.csv"
    crlf.write_bytes(boundary)
    lf.write_bytes(boundary.replace(b"\r\n", b"\n"))
    assert audit.sha256(crlf) == audit.sha256(lf)


def test_observed_cache_uses_workbook_identity_and_rejects_missing(tmp_path):
    source = server_module._resolve_workbook(server_module._DEFAULT_WORKBOOK)
    first_path = tmp_path / "first.xlsx"
    second_path = tmp_path / "second.xlsx"
    shutil.copyfile(source, first_path)
    shutil.copyfile(source, second_path)

    from openpyxl import load_workbook

    book = load_workbook(second_path)
    try:
        sheet = book["QC Data"]
        sheet["C2"] = int(sheet["C2"].value or 0) + 1
        book.save(second_path)
    finally:
        book.close()

    server_module._obs_cache.clear()
    try:
        first = server_module._observed(str(first_path))
        second = server_module._observed(str(second_path))
        assert first is not second
        assert first["workbook"] != second["workbook"]
        assert first["sha256"] != second["sha256"]
        assert first["weeks"][0]["dc_qc"] != second["weeks"][0]["dc_qc"]

        book = load_workbook(first_path)
        try:
            sheet = book["QC Data"]
            sheet["C2"] = int(sheet["C2"].value or 0) + 2
            book.save(first_path)
        finally:
            book.close()
        changed = server_module._observed(str(first_path))
        assert changed["sha256"] != first["sha256"]
        assert changed["weeks"][0]["dc_qc"] != first["weeks"][0]["dc_qc"]

        with pytest.raises(FileNotFoundError):
            server_module._observed(str(tmp_path / "missing.xlsx"))
    finally:
        server_module._obs_cache.clear()


def test_fit_artifact_explains_failed_gate_without_susceptible_depletion():
    path = Path(__file__).resolve().parents[1] / "reference" / "qc_episodes_fit.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["gate_verdict"].startswith("FAIL:")
    assert "subcritical" in payload["interpretation"]
    assert "not with depletion of the susceptible pool" in payload["interpretation"]
    assert payload["diagnostics"]["winner_basic_reproduction_number_max"] < 1.0
    assert payload["diagnostics"]["winner_holdout_susceptible_fraction_min"] > 0.998
    assert all("trajectory_diagnostics" in episode for episode in payload["episodes"])


def test_episode_config_latent_period_and_r0_ceiling():
    path = Path(__file__).resolve().parents[1] / "scripts" / "fit_qc_episodes.py"
    spec = importlib.util.spec_from_file_location("fit_qc_episodes_for_test", path)
    fit = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(fit)
    # Evidence correction: 5.0 d infection to infectiousness proxy
    # (IIP-derived), not the prior fast 2.0 d value.
    assert fit.FIXED["sigma_h"] == pytest.approx(0.2)
    assert 1.0 / fit.FIXED["sigma_h"] == pytest.approx(5.0)
    assert fit.FIXED["gamma_h"] == pytest.approx(0.2)
    assert fit.FIXED["sigma_m"] == pytest.approx(0.1)
    assert fit.FIXED["mu_m"] == pytest.approx(0.12)
    # R0 ceiling regression: sigma_h cancels, so the configured beta
    # bounds stay subcritical under the fixed rates.
    assert fit._maximum_bound_r0() < 1.0
    lo, hi = fit.BOUNDS["beta_mh"][1], fit.BOUNDS["beta_hm"][1]
    assert lo * hi == pytest.approx(0.36)
    # Effective coefficients must not claim abundance lives inside beta;
    # abundance enters separately via Lambda_m/mu_m.
    assert "not inside beta" in fit.__doc__
    assert "abundance" in fit.__doc__


def test_result_dict_carries_engine_version_and_scenario():
    d = result_to_dict(run_scenario(baseline_scenario()))
    assert d["engine_version"] == ENGINE_VERSION
    assert d["scenario"]["params"]["N_h"] == 100000.0
    assert "beta_mh" in d["scenario"]["params"]
