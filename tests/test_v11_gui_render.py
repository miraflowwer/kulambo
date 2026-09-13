"""Rendered GUI comparison plus observed-context endpoint (F1, F5)."""

import json
import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path

import pytest

from seir_qc.server import make_server

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "src" / "seir_qc" / "gui" / "index.html"
CHECK = ROOT / "tests" / "gui_render_check.js"


def _node():
    return shutil.which("node") or r"C:\Program Files\nodejs\node.exe"


def test_gui_rendered_comparison_shared_scales():
    node = _node()
    if not Path(node).exists():
        pytest.skip("node unavailable for rendered GUI check")
    r = subprocess.run([node, str(CHECK), str(HTML)],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, f"node GUI check failed: {r.stderr[-2000:]}"
    assert "shared scale" in r.stdout


def test_gui_workflow_tokens_present():
    html = HTML.read_text(encoding="utf-8")
    for token in ("bOpen", "bSave", "bCancel", "bObs", "bAlign", "obsYear",
                  "obsWeek", "cfgFile", "plotO", "legO", "SYNTHETIC BASELINE",
                  "/api/v1/observed", "AbortController"):
        assert token in html


def test_observed_endpoint_serves_qc_weeks():
    srv = make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        with urllib.request.urlopen(base + "/api/v1/observed", timeout=60) as resp:
            j = json.loads(resp.read().decode())
        assert j["weeks"] and isinstance(j["weeks"], list)
        assert set(j["weeks"][0]) >= {"yr", "wn", "dc_qc", "flag_covid", "flag_plausibility"}
        assert isinstance(j.get("sha256"), str) and len(j["sha256"]) == 64
    finally:
        srv.shutdown()
        srv.server_close()
