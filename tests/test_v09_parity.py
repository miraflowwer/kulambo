"""v0.9 parity: CLI, API, and lib resolve to same engine results."""

import inspect
import json
import threading
import urllib.request
from pathlib import Path

import pytest

from seir_qc import ClimateDriver, run_scenario
from seir_qc.cli import main as cli_main
from seir_qc.interface import (
    API_VERSION,
    baseline_scenario,
    driver_to_beta_mult,
    result_to_dict,
    run_dict,
    scenario_with_driver,
)
from seir_qc.server import make_server

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "examples" / "baseline.json"
REFERENCE = ROOT / "reference" / "baseline_56d.json"


def _close(a, b, tol=1e-9):
    assert len(a) == len(b)
    assert all(abs(x - y) <= tol for x, y in zip(a, b))


def test_reference_matches_lib():
    ref = json.loads(REFERENCE.read_text())
    got = result_to_dict(run_scenario(baseline_scenario()))
    assert ref["run_id"] == got["run_id"]
    _close(ref["weekly_h_inf"], got["weekly_h_inf"])
    _close(ref["expected_reported"], got["expected_reported"])


def test_cli_run_matches_lib(tmp_path, capsys):
    data = json.loads(BASELINE.read_text())
    want = run_dict(data)
    out = tmp_path / "out.json"
    assert cli_main(["run", str(BASELINE), "-o", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["run_id"] == want["run_id"]
    _close(got["expected_reported"], want["expected_reported"])


def test_cli_demo_matches_lib(capsys):
    assert cli_main(["demo"]) == 0
    got = json.loads(capsys.readouterr().out)
    want = result_to_dict(run_scenario(baseline_scenario()))
    assert got["run_id"] == want["run_id"]


def test_api_run_matches_lib():
    srv = make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        data = json.loads(BASELINE.read_text())
        body = json.dumps(data).encode()
        url = f"http://127.0.0.1:{srv.server_port}/api/v1/run"
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            got = json.loads(resp.read().decode())
        want = run_dict(data)
        assert got["api_version"] == API_VERSION == 1
        assert got["run_id"] == want["run_id"]
        _close(got["expected_reported"], want["expected_reported"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_server_defaults_to_loopback():
    sig = inspect.signature(make_server)
    assert sig.parameters["host"].default == "127.0.0.1"


def test_driver_adapter_feeds_scenario():
    sc = baseline_scenario()
    driver = ClimateDriver.constant(1.2)
    adapted = scenario_with_driver(sc, driver)
    assert adapted.climate == {
        "beta_mult": driver_to_beta_mult(driver, sc.n_weeks()),
        "meta": driver.meta(),
    }
    res = run_scenario(adapted)
    assert res.weekly_h_inf[0] > 0


def test_bad_scenario_fails_loudly():
    with pytest.raises(ValueError):
        run_dict({"name": "bad"})
    assert cli_main(["run", str(BASELINE) + ".missing"]) == 2
