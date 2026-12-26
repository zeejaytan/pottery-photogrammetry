"""recon command-line interface (argparse root; extendable verbs)."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
from pathlib import Path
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


def _add_advanced_overrides(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plate",
        choices=list(config.PLATE_CHOICES),
        default="auto",
        help="seasonal plate / board scale mode (default: auto)",
    )
    parser.add_argument("--tag", default="default", help="run tag suffix (letters, digits, . _ -)")
    parser.add_argument(
        "--from",
        dest="from_stage",
        choices=["masks", "sfm", "mvs", "scale", "texture", "split", "patch", "qa"],
        default="masks",
        help="start stage (default: masks)",
    )
    parser.add_argument("--with-milo", action="store_true", dest="with_milo", help="append optional MILo 3DGS stage")
    parser.add_argument(
        "--with-colmap-mesh",
        action="store_true",
        dest="with_colmap_mesh",
        help="append optional COLMAP mesh stage",
    )
    parser.add_argument("--unmasked", action="store_true", help="baseline: skip SAM 3 masks")
    parser.add_argument("--ticket", default=None, help="explicit PR_SPARTAN_TICKET value (verbatim)")
    parser.add_argument(
        "--epipolar-error",
        type=float,
        default=float(config.DEFAULT_EPIPOLAR_ERROR),
        dest="epipolar_error",
        help="TwoViewGeometry.max_error in pixels (default: 4)",
    )
    parser.add_argument("--allow-bent", action="store_true", dest="allow_bent", help="override arc/bent gate only")
    parser.add_argument("--advanced", action="store_true", help="show/accept advanced overrides (no-op gate)")


def register_run(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "run",
        help="submit the reconciled photogrammetry route for a capture",
    )
    parser.add_argument("capture", help="capture path, e.g. 18062026/D05 or a top-level tree like A01")
    _add_advanced_overrides(parser)
    parser.add_argument("--dry-run", action="store_true", dest="dry_run", help="print the plan without submitting")
    parser.add_argument("--json", action="store_true", dest="json", help="emit schema_version 1.0 JSON")
    parser.add_argument("--verbose", action="store_true", dest="verbose", default=argparse.SUPPRESS)
    parser.set_defaults(handler=cmd_run, command_name="run")
    return parser


def register_resume(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "resume",
        help="resume a run from a verified stage (downstream stages only)",
    )
    parser.add_argument("run_id", help="existing run id under Photogrammetry/runs/")
    parser.add_argument(
        "--from",
        dest="from_stage",
        choices=["masks", "sfm", "mvs", "scale", "texture", "split", "patch", "qa"],
        default="masks",
        help="stage to resume from (default: masks)",
    )
    parser.add_argument("--capture", default=None, help="capture path (optional; read from run_summary when known)")
    parser.add_argument("--plate", choices=list(config.PLATE_CHOICES), default="auto")
    parser.add_argument("--with-milo", action="store_true", dest="with_milo")
    parser.add_argument("--with-colmap-mesh", action="store_true", dest="with_colmap_mesh")
    parser.add_argument("--unmasked", action="store_true")
    parser.add_argument("--ticket", default=None)
    parser.add_argument("--epipolar-error", type=float, default=float(config.DEFAULT_EPIPOLAR_ERROR), dest="epipolar_error")
    parser.add_argument("--allow-bent", action="store_true", dest="allow_bent")
    parser.add_argument("--dry-run", action="store_true", dest="dry_run", help="print the plan without submitting")
    parser.add_argument("--json", action="store_true", dest="json", help="emit schema_version 1.0 JSON")
    parser.add_argument("--verbose", action="store_true", dest="verbose", default=argparse.SUPPRESS)
    parser.set_defaults(handler=cmd_resume, command_name="resume")
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recon",
        description="Unified laptop-first photogrammetry CLI (zero Spartan daemons).",
    )
    parser.add_argument("--version", action="version", version=f"recon {__version__}")
    parser.add_argument("--json", action="store_true", dest="json_global", help="emit JSON")
    parser.add_argument("--dry-run", action="store_true", dest="dry_run_global", help="print plan; never submit")
    parser.add_argument("--verbose", action="store_true", help="verbose diagnostics")
    subparsers = parser.add_subparsers(dest="command", metavar="{doctor,captures,run,resume}")
    register_doctor(subparsers)
    register_captures(subparsers)
    register_run(subparsers)
    register_resume(subparsers)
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


def _want_json(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "json", False) or getattr(args, "json_global", False))


def _want_dry_run(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "dry_run", False) or getattr(args, "dry_run_global", False))


def _want_verbose(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "verbose", False))


def cmd_doctor(args: argparse.Namespace) -> int:
    try:
        report = _resolve_maybe_async(run_doctor())
    except Exception as exc:  # noqa: BLE001 - always emit valid JSON
        report = _doctor_failure(exc)
    if _want_json(args):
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
    if _want_json(args):
        print(json.dumps(report.model_dump(mode="json"), indent=2))
    else:
        print(format_captures_report(report))
    return 1 if report.error else 0


def _local_capture_for_run(run_id: str) -> str | None:
    """Read a fetched run's capture when present; never opens SSH."""
    candidates = [
        config.LOCAL_ARTIFACTS_ROOT / run_id / "out" / "run_summary.json",
        config.LOCAL_ARTIFACTS_ROOT / run_id / "run_summary.json",
    ]
    for path in candidates:
        try:
            doc = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        capture = doc.get("capture")
        if isinstance(capture, str) and capture:
            return capture
    return None


def _emit_plan(plan: Any, args: argparse.Namespace) -> None:
    from .runner import format_plan

    if _want_json(args):
        print(json.dumps(plan.model_dump(mode="json"), indent=2))
    else:
        print(format_plan(plan, verbose=_want_verbose(args)))


def _emit_error(args: argparse.Namespace, exc: BaseException, *, command: str) -> int:
    if _want_json(args):
        print(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "command": command,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                indent=2,
            )
        )
    else:
        print(f"recon {command}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 1


def cmd_run(args: argparse.Namespace) -> int:
    from . import runner

    dry_run = _want_dry_run(args)
    try:
        plan = runner.build_run_plan(
            getattr(args, "capture", ""),
            plate=getattr(args, "plate", "auto"),
            tag=getattr(args, "tag", "default"),
            from_stage=getattr(args, "from_stage", "masks"),
            with_milo=bool(getattr(args, "with_milo", False)),
            with_colmap_mesh=bool(getattr(args, "with_colmap_mesh", False)),
            unmasked=bool(getattr(args, "unmasked", False)),
            ticket=getattr(args, "ticket", None),
            epipolar_error=getattr(args, "epipolar_error", config.DEFAULT_EPIPOLAR_ERROR),
            allow_bent=bool(getattr(args, "allow_bent", False)),
            dry_run=dry_run,
        )
    except Exception as exc:  # noqa: BLE001 - always emit valid JSON
        return _emit_error(args, exc, command="run")
    if dry_run:
        _emit_plan(plan, args)
        return 0
    try:
        result = runner.submit_plan(plan)
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, exc, command="run")
    payload = {"schema_version": "1.0", "command": "run", **result}
    if _want_json(args):
        print(json.dumps(payload, indent=2))
    else:
        print(payload.get("stdout") or format_plan(plan))
    return 0 if result.get("ok") else 1


def cmd_resume(args: argparse.Namespace) -> int:
    from . import runner

    dry_run = _want_dry_run(args)
    run_id = getattr(args, "run_id", "")
    capture = getattr(args, "capture", None) or _local_capture_for_run(run_id)
    try:
        plan = runner.build_resume_plan(
            run_id,
            from_stage=getattr(args, "from_stage", "masks"),
            dry_run=dry_run,
            capture=capture,
            plate=getattr(args, "plate", "auto"),
            with_milo=bool(getattr(args, "with_milo", False)),
            with_colmap_mesh=bool(getattr(args, "with_colmap_mesh", False)),
            unmasked=bool(getattr(args, "unmasked", False)),
            ticket=getattr(args, "ticket", None),
            epipolar_error=getattr(args, "epipolar_error", config.DEFAULT_EPIPOLAR_ERROR),
            allow_bent=bool(getattr(args, "allow_bent", False)),
        )
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, exc, command="resume")
    if dry_run:
        _emit_plan(plan, args)
        return 0
    try:
        result = runner.submit_plan(plan)
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, exc, command="resume")
    payload = {"schema_version": "1.0", "command": "resume", **result}
    if _want_json(args):
        print(json.dumps(payload, indent=2))
    else:
        print(payload.get("stdout") or format_plan(plan))
    return 0 if result.get("ok") else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point: doctor, captures, run and resume."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] | None = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
