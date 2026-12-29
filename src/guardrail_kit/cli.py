"""Command line: ``guardrail-kit check`` and ``guardrail-kit serve``."""

from __future__ import annotations

import argparse
import json
import sys

from .core import Report
from .policy import Policy, PolicyError


def report_to_dict(report: Report) -> dict[str, object]:
    return {
        "action": report.action.name.lower(),
        "text": report.text,
        "findings": [
            {
                "guard": f.guard,
                "kind": f.kind,
                "action": f.action.name.lower(),
                "message": f.message,
                "score": f.score,
            }
            for f in report.findings
        ],
        "timings_ms": {name: round(ms, 3) for name, ms in report.timings_ms.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="guardrail-kit")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="check text; exit code 1 means blocked")
    check.add_argument("text", nargs="?", help="text to check (default: read stdin)")
    check.add_argument("--stage", choices=["input", "documents", "output"], default="input")
    serve = commands.add_parser("serve", help="run the HTTP API and playground")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    for command in (check, serve):
        command.add_argument("--policy", default="policies/default.yaml")
    args = parser.parse_args(argv)

    try:
        policy = Policy.from_file(args.policy)
    except (OSError, PolicyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.command == "serve":
        try:
            import uvicorn

            from .api import create_app
        except ImportError:
            print("error: install the server with 'guardrail-kit[api]'", file=sys.stderr)
            return 2
        uvicorn.run(create_app(policy), host=args.host, port=args.port)
        return 0

    text = args.text if args.text is not None else sys.stdin.read()
    report = getattr(policy, args.stage).run(text)
    print(json.dumps(report_to_dict(report), indent=2))
    return 1 if report.blocked else 0
