"""CLI thin client of engine. Resolves to same inputs as API/GUI."""

from __future__ import annotations

import argparse
import json
import sys

from .interface import baseline_scenario, result_to_dict, run_dict, scenario_from_dict
from .scenarios import run_scenario


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="seir-qc", description="SEIR-QC dengue engine CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="run scenario JSON file")
    p_run.add_argument("scenario", help="path to scenario JSON file")
    p_run.add_argument("-o", "--out", default=None, help="output JSON path (default stdout)")
    sub.add_parser("demo", help="run canonical 56-day baseline")
    p_serve = sub.add_parser("serve", help="start loopback API server")
    p_serve.add_argument("--host", default="127.0.0.1", help="bind host (default 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="port (default 8000)")
    return ap


def _emit(payload: dict, out: str | None) -> int:
    text = json.dumps(payload, indent=2, sort_keys=True)
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "demo":
            res = run_scenario(baseline_scenario())
            return _emit(result_to_dict(res), None)
        if args.cmd == "run":
            with open(args.scenario, encoding="utf-8") as fh:
                data = json.load(fh)
            scenario_from_dict(data)  # fail loudly before run
            return _emit(run_dict(data), args.out)
        if args.cmd == "serve":
            from .server import main as serve_main

            return serve_main(["--host", args.host, "--port", str(args.port)])
    except (ValueError, KeyError, OSError) as exc:
        print(f"seir-qc: error: {exc}", file=sys.stderr)
        return 2
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
