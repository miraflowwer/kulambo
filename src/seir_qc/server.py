"""Loopback-only local API thin client of engine. No science here."""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .interface import API_VERSION, APP_VERSION, baseline_scenario, run_dict
from .simulate import ENGINE_VERSION

_GUI = Path(__file__).parent / "gui" / "index.html"
_MAX_BODY = 1_000_000
_DEFAULT_WORKBOOK = (
    "data/aug2026-upri-noah-dengue-environmental-dataset-main/"
    "Dengue_Environmental Vars_Dataset.xlsx"
)
_obs_lock = threading.Lock()
_obs_cache: dict[tuple[str, str], dict] = {}


def _resolve_workbook(given: str) -> Path:
    """Return the workbook path, trying cwd then the checkout root.

    The server is usually started from app/, while the workbook lives
    under the checkout root data/. Both layouts resolve; a missing file
    surfaces as a loud 503 from /api/v1/observed, never a crash.
    """
    direct = Path(given)
    if direct.is_file():
        return direct
    root = Path(__file__).parent.parent.parent.parent / given
    return root if root.is_file() else direct


def _observed(workbook: str) -> dict:
    """Return observed weeks cached by canonical path and current file hash.

    The file hash is computed before the cache lookup. Missing files therefore
    raise instead of returning another workbook's payload, and edits to an
    already loaded workbook invalidate its prior entry. At most one payload is
    retained per canonical path, so a changed source replaces its old entry.
    """
    from .data import load_qc_weekly, workbook_sha256

    path = _resolve_workbook(workbook).resolve()
    with _obs_lock:
        digest = workbook_sha256(path)
        key = (str(path), digest)
        if key in _obs_cache:
            return _obs_cache[key]
        rows = load_qc_weekly(path)
        payload = {
            "workbook": str(path),
            "sha256": digest,
            "weeks": [
                {
                    "yr": r["YR"],
                    "wn": r["WN"],
                    "dc_qc": r["DC_QC"],
                    "flag_covid": r["FLAG_COVID"],
                    "flag_plausibility": r["FLAG_PLAUSIBILITY"],
                }
                for r in rows
            ],
        }
        for old_key in tuple(_obs_cache):
            if old_key[0] == key[0] and old_key != key:
                del _obs_cache[old_key]
        _obs_cache[key] = payload
        return payload


class Handler(BaseHTTPRequestHandler):
    server_version = "seir-qc/1.0"

    def _send(self, code: int, payload: dict | str, ctype="application/json") -> None:
        if isinstance(payload, dict):
            body = json.dumps(payload, sort_keys=True).encode()
        elif isinstance(payload, str):
            body = payload.encode()
            ctype = "text/html; charset=utf-8"
        else:
            body = bytes(payload)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {
                "status": "ok",
                "api_version": API_VERSION,
                "app_version": APP_VERSION,
                "engine_version": ENGINE_VERSION,
            })
        elif self.path == "/api/v1/baseline":
            self._send(200, baseline_scenario().to_dict())
        elif self.path == "/api/v1/observed":
            try:
                self._send(200, _observed(self.server.workbook))
            except (OSError, ValueError) as exc:
                self._send(503, {"error": f"observed data unavailable: {exc}"})
        elif self.path in ("/", "/index.html"):
            try:
                self._send(200, _GUI.read_text(encoding="utf-8"), "text/html")
            except OSError:
                self._send(404, {"error": "gui not found"})
        else:
            self._send(404, {"error": f"unknown path {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/v1/run":
            self._send(404, {"error": f"unknown path {self.path}"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send(400, {"error": "bad Content-Length"})
            return
        if size < 2 or size > _MAX_BODY:
            self._send(400, {"error": "body size out of range"})
            return
        try:
            data = json.loads(self.rfile.read(size))
            self._send(200, run_dict(data))
        except (ValueError, KeyError) as exc:
            self._send(400, {"error": str(exc)})

    def log_message(self, *args) -> None:
        pass


def make_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    workbook: str = _DEFAULT_WORKBOOK,
) -> ThreadingHTTPServer:
    """Return server bound to host/port. Default host is loopback."""
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.workbook = workbook
    return srv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SEIR-QC local API (loopback)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workbook", default=_DEFAULT_WORKBOOK,
                    help="QC workbook for /api/v1/observed")
    args = ap.parse_args(argv)
    srv = make_server(args.host, args.port, args.workbook)
    print(f"seir-qc serving on http://{args.host}:{srv.server_port} (loopback)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
