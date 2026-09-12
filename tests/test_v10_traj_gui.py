"""Trajectories in ScenarioResult plus GUI/API workflow coverage (B-004)."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np

from seir_qc import run_scenario, simulate
from seir_qc.interface import baseline_scenario, result_to_dict
from seir_qc.server import make_server


def test_trajectories_match_core_without_modifiers():
    sc = baseline_scenario()
    assert sc.climate is None and sc.interventions == []
    res = run_scenario(sc)
    core = simulate(sc.params, sc.init, days=sc.days, dt=sc.dt)
    assert res.times.shape == (sc.days + 1,)
    for k in ("S_h", "E_h", "I_h", "R_h", "S_m", "E_m", "I_m"):
        assert getattr(res, k).shape == (sc.days + 1,)
        assert np.allclose(getattr(res, k), getattr(core, k), rtol=1e-9)
    assert np.all(res.S_h + res.E_h + res.I_h + res.R_h - sc.params.N_h == 0) \
        or np.allclose(res.S_h + res.E_h + res.I_h + res.R_h, sc.params.N_h)


def test_result_dict_carries_trajectories():
    d = result_to_dict(run_scenario(baseline_scenario()))
    traj = d["trajectories"]
    assert len(traj["times"]) == d["days"] + 1
    assert len(traj["I_h"]) == d["days"] + 1
    json.dumps(d)  # serializable


def test_gui_served_with_workflows():
    srv = make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        html = urllib.request.urlopen(base + "/", timeout=15).read().decode()
        for token in ("bBase", "bRun", "bPin", "bCmp", "bDl", "plotH",
                      "plotM", "/api/v1/run", "/api/v1/baseline"):
            assert token in html
        body = json.dumps({"nope": 1}).encode()
        req = urllib.request.Request(base + "/api/v1/run", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=15)
            raise AssertionError("bad scenario must not return 200")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
