"""Loopback-only local API thin client of engine. No science here."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .interface import API_VERSION, APP_VERSION, baseline_scenario, run_dict
from .simulate import ENGINE_VERSION

_GUI = Path(__file__).parent / "gui" / "index.html"
_MAX_BODY = 1_000_000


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


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Return server bound to host/port. Default host is loopback."""
    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SEIR-QC local API (loopback)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    srv = make_server(args.host, args.port)
    print(f"seir-qc serving on http://{args.host}:{srv.server_port} (loopback)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
