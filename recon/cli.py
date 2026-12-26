"""recon command-line interface (argparse root; extendable verbs)."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
from typing import Any, Callable, Sequence

from . import __version__, config
from .captures import format_captures_report, scan_captures, utc_now
from .doctor import format_doctor_report, parse_doctor_output, run_doctor
from .schemas import CapturesReport, DoctorReport


def _resolve_maybe_async(value: Any) -> Any:
    if inspect.isawaitable(value):
        return asyncio.run(value)
    return value


def register_doctor(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser("doctor", help="pre-flight check Spartan tools, MILo and inode quota")
    parser.add_argument("--json", action="store_true", dest="json", help="emit schema_version 1.0 JSON")
    parser.set_defaults(handler=cmd_doctor, command_name="doctor")
    return parser


def register_captures(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser("captures", help="list Rabati capture trees and prior runs")
    parser.add_argument("--refresh", action="store_true", help="bypass local cache with fresh one-shot SSH")
    parser.add_argument("--json", action="store_true", dest="json", help="emit schema_version 1.0 JSON")
    parser.set_defaults(handler=cmd_captures, command_name="captures")
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recon",
        description="Unified laptop-first photogrammetry CLI (zero Spartan daemons).",
    )
    parser.add_argument("--version", action="version", version=f"recon {__version__}")
    parser.add_argument("--json", action="store_true", dest="json_global", help="emit JSON")
    parser.add_argument("--verbose", action="store_true", help="verbose diagnostics")
    subparsers = parser.add_subparsers(dest="command", metavar="{doctor,captures}")
    register_doctor(subparsers)
    register_captures(subparsers)
    return parser


def _doctor_failure(exc: BaseException) -> DoctorReport:
    return parse_doctor_output(
        "",
        ssh_ok=False,
        error=f"{type(exc).__name__}: {exc}",
    )


def _captures_failure(exc: BaseException) -> CapturesReport:
    return CapturesReport(
        generated_utc=utc_now(),
        source="error",
        captures=[],
        error=f"{type(exc).__name__}: {exc}",
    )


def cmd_doctor(args: argparse.Namespace) -> int:
    try:
        report = _resolve_maybe_async(run_doctor())
    except Exception as exc:  # noqa: BLE001 - always emit valid JSON
        report = _doctor_failure(exc)
    want_json = bool(getattr(args, "json", False) or getattr(args, "json_global", False))
    if want_json:
        print(json.dumps(report.model_dump(mode="json"), indent=2))
    else:
        print(format_doctor_report(report))
    return 0 if report.overall_status != "FAIL" else 1


def cmd_captures(args: argparse.Namespace) -> int:
    try:
        report = _resolve_maybe_async(
            scan_captures(refresh=bool(getattr(args, "refresh", False)))
        )
    except Exception as exc:  # noqa: BLE001 - always emit valid JSON
        report = _captures_failure(exc)
    want_json = bool(getattr(args, "json", False) or getattr(args, "json_global", False))
    if want_json:
        print(json.dumps(report.model_dump(mode="json"), indent=2))
    else:
        print(format_captures_report(report))
    return 1 if report.error else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point: `recon doctor` and `recon captures`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] | None = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
