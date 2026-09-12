"""Follow-up review regressions: F2/F3/F6/F7/F8 plus NumericalError HTTP path."""

import dataclasses
import json
import threading
import urllib.error
import urllib.request

import pytest

from seir_qc import (
    ENGINE_VERSION,
    ClimateDriver,
    Intervention,
    Scenario,
    run_scenario,
)
from seir_qc.interface import baseline_scenario, result_to_dict
from seir_qc.scenarios import _check_climate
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


def test_result_dict_carries_engine_version_and_scenario():
    d = result_to_dict(run_scenario(baseline_scenario()))
    assert d["engine_version"] == ENGINE_VERSION
    assert d["scenario"]["params"]["N_h"] == 100000.0
    assert "beta_mh" in d["scenario"]["params"]
