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
        choices=["masks", "sfm", "mvs", "scale", "texture", "split", "patch", "retexture", "qa"],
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
        choices=["masks", "sfm", "mvs", "scale", "texture", "split", "patch", "retexture", "qa"],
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


def register_status(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "status", help="show one run's live Slurm state and stage cards (defaults to latest)"
    )
    parser.add_argument("run_id", nargs="?", default=None, help="run id under Photogrammetry/runs/")
    parser.add_argument("--json", action="store_true", dest="json", help="emit schema_version 1.0 JSON")
    parser.set_defaults(handler=cmd_status, command_name="status")
    return parser


def register_fetch(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "fetch", help="fetch one run's out/ and sherd meshes into artifacts/recon/<run_id>/"
    )
    parser.add_argument("run_id", help="run id under Photogrammetry/runs/")
    parser.add_argument("--json", action="store_true", dest="json", help="emit schema_version 1.0 JSON")
    parser.set_defaults(handler=cmd_fetch, command_name="fetch")
    return parser


def register_review(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "review", help="inspect a fetched run, save local qa_review.json and opt-in sync"
    )
    parser.add_argument("run_id", help="run id under artifacts/recon/")
    parser.add_argument("--open-folder", action="store_true", dest="open_folder", help="open artifacts/recon/<run_id>/ in explorer.exe")
    parser.add_argument("--visual-qa", action="store_true", dest="visual_qa", help="stage a single/before-after view via stage_pair.py on demand")
    parser.add_argument("--sherd", default=None, help="sherd id for --visual-qa")
    parser.add_argument("--verdict", choices=["accept", "needs-rerun", "reject"], default=None)
    parser.add_argument("--note", default=None, help="human note for qa_review.json")
    parser.add_argument("--sherd-note", action="append", default=None, metavar="SHERD_ID=TEXT")
    parser.add_argument("--role-override", action="append", default=None, metavar="SHERD_ID=PLATE|SHERD")
    parser.add_argument("--sync-index", action="store_true", dest="sync_index", help="explicitly sync verdict and human_note to Spartan runs/index.tsv")
    parser.add_argument("--json", action="store_true", dest="json", help="emit schema_version 1.0 JSON")
    parser.set_defaults(handler=cmd_review, command_name="review")
    return parser


def register_isolate(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "isolate",
        help="isolate one winged/moved sherd, rematch with moved views, and optionally swap back",
    )
    parser.add_argument("run_id", help="parent run id under Photogrammetry/runs/")
    parser.add_argument("sherd_id", help="target sherd id, e.g. sherd_02")
    parser.add_argument("--exclude", default="", help="comma-separated hand-occluded frame names to exclude")
    parser.add_argument("--rotated", default="", help="comma-separated rotated frame names (auto-detected if omitted)")
    parser.add_argument("--no-swap", action="store_true", dest="no_swap", help="keep isolated output standalone (do not swap into parent)")
    parser.add_argument("--partition", choices=["auto", "gpu-a100-mig", "gpu-a100", "gpu-a100-short"], default="auto")
    parser.add_argument("--ticket", default=None, help="explicit PR_SPARTAN_TICKET value")
    parser.add_argument("--tag", default=None, help="run tag suffix")
    parser.add_argument("--dry-run", action="store_true", dest="dry_run", help="print plan without submitting")
    parser.add_argument("--json", action="store_true", dest="json", help="emit schema_version 1.0 JSON")
    parser.set_defaults(handler=cmd_isolate, command_name="isolate")
    return parser


def register_prune(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "prune",
        help="dry-run or remove disposable intermediates after conservator sign-off",
    )
    parser.add_argument("run_id", help="run id under Photogrammetry/runs/")
    parser.add_argument("--apply", action="store_true", help="delete whitelisted intermediates after writing prune_index.json")
    parser.add_argument("--force", action="store_true", help="bypass sign-off requirement (still checks active jobs and keepers)")
    parser.add_argument("--keep-dense", action="store_true", dest="keep_dense", help="keep scene_dense.ply, scene_dense_mesh.ply, and work/dense/*.dmap depth maps")
    parser.add_argument("--allow-untextured", action="store_true", dest="allow_untextured", help="allow pruning a run without work/textured_sherds/")
    parser.add_argument("--json", action="store_true", dest="json", help="emit schema_version 1.0 JSON")
    parser.set_defaults(handler=cmd_prune, command_name="prune")
    return parser


def register_ui(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "ui", help="launch the local-only web UI bound strictly to 127.0.0.1"
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="local port on 127.0.0.1 (default: 8765)"
    )
    parser.add_argument(
        "--no-open", action="store_true", dest="no_open", help="do not open the browser"
    )
    parser.set_defaults(handler=cmd_ui, command_name="ui")
    return parser


def cmd_ui(args: argparse.Namespace) -> int:
    from .ui import server as ui_server

    try:
        return int(
            ui_server.run_ui(
                port=int(getattr(args, "port", 8765)),
                no_open=bool(getattr(args, "no_open", False)),
            )
        )
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"recon ui: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recon",
        description="Unified laptop-first photogrammetry CLI (zero Spartan daemons).",
    )
    parser.add_argument("--version", action="version", version=f"recon {__version__}")
    parser.add_argument("--json", action="store_true", dest="json_global", help="emit JSON")
    parser.add_argument("--dry-run", action="store_true", dest="dry_run_global", help="print plan; never submit")
    parser.add_argument("--verbose", action="store_true", help="verbose diagnostics")
    subparsers = parser.add_subparsers(dest="command", metavar="{doctor,captures,run,resume,status,fetch,review,isolate,prune,ui}")
    register_doctor(subparsers)
    register_captures(subparsers)
    register_run(subparsers)
    register_resume(subparsers)
    register_status(subparsers)
    register_fetch(subparsers)
    register_review(subparsers)
    register_isolate(subparsers)
    register_prune(subparsers)
    register_ui(subparsers)
    return parser


def cmd_status(args: argparse.Namespace) -> int:
    from . import status as status_mod

    try:
        report = _resolve_maybe_async(status_mod.get_status(getattr(args, "run_id", None)))
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, exc, command="status")
    if _want_json(args):
        print(json.dumps(report.model_dump(mode="json"), indent=2))
    else:
        print(status_mod.format_status_report(report))
    if report.error and (not report.found or report.rate_limited):
        return 1
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    from . import fetch as fetch_mod

    try:
        result = _resolve_maybe_async(fetch_mod.fetch_run(getattr(args, "run_id", "")))
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, exc, command="fetch")
    if _want_json(args):
        print(json.dumps(result, indent=2))
    else:
        skipped = len(result.get("skipped") or [])
        print(
            f"fetched {result.get('run_id')} -> {result.get('dest')} "
            f"({result.get('file_count', 0)} files"
            + (f", skipped {skipped}" if skipped else "")
            + ")"
        )
    return 0 if result.get("ok") else 1


def _parse_key_value(
    raw: str,
    *,
    what: str,
    allowed: Sequence[str] | None = None,
) -> tuple[str, str]:
    if "=" not in raw:
        raise ValueError(f"{what} must be <key>=<value>; got {raw!r}")
    key, value = raw.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"{what} has an empty key: {raw!r}")
    if allowed is not None:
        value = value.strip().upper()
        if value not in allowed:
            raise ValueError(f"{what} for {key!r} must be one of {', '.join(allowed)}")
    return key, value


def cmd_review(args: argparse.Namespace) -> int:
    from . import review as review_mod

    run_id = getattr(args, "run_id", "")
    try:
        current = review_mod.load_review(run_id)
        changed = False
        if getattr(args, "verdict", None) is not None:
            current.verdict = args.verdict
            changed = True
        if getattr(args, "note", None) is not None:
            current.human_note = args.note
            changed = True
        for raw in getattr(args, "sherd_note", None) or []:
            key, value = _parse_key_value(raw, what="--sherd-note")
            current.sherd_notes[key] = value
            changed = True
        for raw in getattr(args, "role_override", None) or []:
            key, value = _parse_key_value(
                raw, what="--role-override", allowed=("PLATE", "SHERD")
            )
            current.role_overrides[key] = value
            changed = True
        if changed:
            current = review_mod.save_review(current)
        actions: dict[str, Any] = {"saved": changed}
        if getattr(args, "open_folder", False):
            actions["folder"] = review_mod.open_run_folder(run_id)
        if getattr(args, "visual_qa", False):
            actions["visual_qa"] = review_mod.stage_visual_qa(
                run_id, sherd=getattr(args, "sherd", None)
            )
        rc = 0
        if getattr(args, "sync_index", False):
            sync_result = review_mod.sync_verdict_to_index(run_id)
            actions["sync_index"] = sync_result
            if not sync_result.get("ok"):
                rc = 1
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, exc, command="review")
    payload = {
        "schema_version": "1.0",
        "run_id": run_id,
        "ok": rc == 0,
        "review": current.model_dump(mode="json"),
        "actions": actions,
    }
    if _want_json(args):
        print(json.dumps(payload, indent=2))
    else:
        lines = [
            f"recon review - {current.run_id}",
            f"verdict: {current.verdict or '(none)'}",
            f"note: {current.human_note}",
        ]
        if current.sherd_notes:
            for sid, note in current.sherd_notes.items():
                lines.append(f"sherd {sid}: {note}")
        if current.role_overrides:
            for sid, role in current.role_overrides.items():
                lines.append(f"role {sid}: {role}")
        if current.synced_to_index_utc:
            lines.append(f"synced_to_index_utc: {current.synced_to_index_utc}")
        if actions.get("folder"):
            lines.append(f"opened folder: {actions['folder']}")
        if actions.get("visual_qa"):
            vq = actions["visual_qa"]
            lines.append(f"visual-qa staged: {vq.get('desc')} (ok={vq.get('ok')})")
        if actions.get("sync_index"):
            sy = actions["sync_index"]
            lines.append(f"index sync: ok={sy.get('ok')} rc={sy.get('returncode')}")
            if not sy.get("ok") and sy.get("error"):
                lines.append(f"  {sy['error']}")
        print("\n".join(lines))
    return rc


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


def cmd_prune(args: argparse.Namespace) -> int:
    from . import prune as prune_mod

    try:
        result = prune_mod.prune_run(
            getattr(args, "run_id", ""),
            apply=bool(getattr(args, "apply", False)),
            force=bool(getattr(args, "force", False)),
            keep_dense=bool(getattr(args, "keep_dense", False)),
            allow_untextured=bool(getattr(args, "allow_untextured", False)),
        )
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, exc, command="prune")
    if _want_json(args):
        print(json.dumps(result, indent=2))
    else:
        print(prune_mod.format_prune_report(result))
    return 0 if result.get("ok") else 1


def cmd_isolate(args: argparse.Namespace) -> int:
    from . import isolate as iso_mod

    dry_run = _want_dry_run(args)
    try:
        plan = iso_mod.build_isolate_plan(
            getattr(args, "run_id", ""),
            getattr(args, "sherd_id", ""),
            exclude_frames=getattr(args, "exclude", ""),
            rotated_frames=getattr(args, "rotated", ""),
            swap_into_parent=not bool(getattr(args, "no_swap", False)),
            partition=getattr(args, "partition", "auto"),
            ticket=getattr(args, "ticket", None),
            tag=getattr(args, "tag", None),
        )
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, exc, command="isolate")
    if dry_run:
        if _want_json(args):
            print(json.dumps({"schema_version": "1.0", "command": "isolate", "dry_run": True, **plan.model_dump(mode="json")}, indent=2))
        else:
            print(iso_mod.format_isolate_plan(plan))
        return 0
    try:
        result = iso_mod.submit_isolate_plan(plan)
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, exc, command="isolate")
    payload = {"schema_version": "1.0", "command": "isolate", **result}
    if _want_json(args):
        print(json.dumps(payload, indent=2))
    else:
        print(payload.get("stdout") or iso_mod.format_isolate_plan(plan))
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
