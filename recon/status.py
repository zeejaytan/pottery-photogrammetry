"""Batched read-only recon status: live Slurm state + run records in one SSH call."""

from __future__ import annotations

import asyncio
import json
import shlex
from datetime import datetime, timezone
from typing import Any

from pydantic import Field

from . import config
from .schemas import RunSummary, StageState
from .ssh import SSHClient, SSHResult

STATUS_BEGIN = "RECON_STATUS_BEGIN"
STATUS_END = "RECON_STATUS_END"

STAGE_CARDS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("masks", "1. Masks", ("masks", "sam3")),
    ("sfm", "2. Camera solve", ("sfm", "sfm_mvs")),
    ("mvs", "3. Dense mesh", ("mvs",)),
    ("scale", "4. Scale", ("scale",)),
    ("post", "5. Texture / split / patch / QA", ("post", "texture", "split", "patch", "qa")),
)

_RUNNING_STATES = {
    "RUNNING", "COMPLETING", "CONFIGURING", "REQUEUED", "REQUEUE_HOLD",
    "RESIZING", "SUSPENDED", "STAGE_OUT", "SIGNALING", "SPECIAL_EXIT",
}
_FAILED_STATES = {
    "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
    "PREEMPTED", "BOOT_FAIL", "DEADLINE",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class StatusReport(RunSummary):
    """RunSummary with live Slurm state, inode quota and list metadata."""

    found: bool = False
    runs: list[str] = Field(default_factory=list)
    latest_run_id: str | None = None
    requested_run_id: str | None = None
    live_slurm: dict[str, dict[str, Any]] = Field(default_factory=dict)
    inode_quota_pct: float | None = None
    qa_manifest: dict[str, Any] | None = None
    error: str | None = None
    rate_limited: bool = False
    retry_after_s: float | None = None


def build_status_script(
    run_id: str | None = None,
    *,
    runs_dir: str | None = None,
    project_root: str | None = None,
) -> str:
    """One batched bash script collecting live Slurm, run JSON and inode quota."""
    if run_id is not None:
        run_id = config.validate_run_id(run_id)
    runs_dir = runs_dir if runs_dir is not None else config.RUNS_DIR
    project_root = project_root if project_root is not None else config.PROJECT_ROOT
    runs_q = shlex.quote(runs_dir)
    root_q = shlex.quote(project_root)
    req_q = shlex.quote(run_id or "")
    lines = [
        "#!/usr/bin/env bash",
        "# recon status - one batched read-only SSH probe; no writes on Spartan.",
        "set +e",
        f"PROJECT_ROOT={root_q}",
        f"RUNS_DIR={runs_q}",
        f"REQUESTED_RUN_ID={req_q}",
        "shopt -s nullglob",
        'RUN_NAMES=""',
        "RUN_COUNT=0",
        'LAST_RUN=""',
        'for d in "$RUNS_DIR"/*/; do',
        '  [ -d "$d" ] || continue',
        '  name=$(basename "$d")',
        '  RUN_NAMES="$RUN_NAMES$name',
        '"',
        '  RUN_COUNT=$((RUN_COUNT + 1))',
        '  LAST_RUN="$name"',
        "done",
        f"printf '{STATUS_BEGIN}\\n'",
        "printf 'RUNS_BEGIN\\n%s' \"$RUN_NAMES\"",
        "printf 'RUNS_END\\n'",
        'RUN_ID=""',
        'if [ -n "$REQUESTED_RUN_ID" ]; then',
        '  for d in "$RUNS_DIR"/*/; do',
        '    [ -d "$d" ] || continue',
        '    name=$(basename "$d")',
        '    if [ "$name" = "$REQUESTED_RUN_ID" ]; then RUN_ID="$name"; fi',
        "  done",
        "else",
        '  RUN_ID="$LAST_RUN"',
        "fi",
        'printf "RUN_ID=%s\\n" "$RUN_ID"',
        'if [ -n "$RUN_ID" ]; then',
        '  RUN_DIR="$RUNS_DIR/$RUN_ID"',
        '  printf "RUN_DIR=%s\\n" "$RUN_DIR"',
        '  SUMMARY="$RUN_DIR/out/run_summary.json"',
        '  if [ -f "$SUMMARY" ]; then',
        "    printf 'RUN_SUMMARY_BEGIN\\n'",
        '    cat "$SUMMARY"',
        "    printf '\\nRUN_SUMMARY_END\\n'",
        "  else",
        "    printf 'RUN_SUMMARY_BEGIN\\nRUN_SUMMARY_END\\n'",
        "  fi",
        '  QA="$RUN_DIR/out/qa_manifest.json"',
        '  if [ -f "$QA" ]; then',
        "    printf 'QA_MANIFEST_BEGIN\\n'",
        '    cat "$QA"',
        "    printf '\\nQA_MANIFEST_END\\n'",
        "  fi",
        '  IDS=""',
        '  if [ -f "$SUMMARY" ]; then',
        "    IDS=$(grep -o '\"job_id\"[[:space:]]*:[[:space:]]*\"[^\"]*\"' \"$SUMMARY\" 2>/dev/null | sed 's/.*\"\\([^\"]*\\)\"$/\\1/' | grep -v '^$' | sort -u | paste -sd, -)",
        "  fi",
        "  printf 'SQUEUE_BEGIN\\n'",
        '  if [ -n "$IDS" ]; then',
        "    squeue -h -o '%i|%T|%j' -j \"$IDS\" 2>/dev/null",
        "  else",
        "    squeue -h -o '%i|%T|%j' -u \"$USER\" 2>/dev/null | head -n 100",
        "  fi",
        "  printf 'SQUEUE_END\\n'",
        "  printf 'SACCT_BEGIN\\n'",
        '  if [ -n "$IDS" ]; then',
        "    sacct -n -P -o JobID,State,ExitCode,ElapsedRaw,Start,End -j \"$IDS\" 2>/dev/null",
        "  fi",
        "  printf 'SACCT_END\\n'",
        "fi",
        'QUOTA=$(df --output=ipcent "$PROJECT_ROOT" 2>/dev/null | tail -n +2 | head -n 1 | tr -cd "0-9.")',
        "printf 'INODE_BEGIN\\n%s\\nINODE_END\\n' \"$QUOTA\"",
        f"printf '{STATUS_END}\\n'",
    ]
    return "\n".join(lines) + "\n"


def _lines(stdout: str) -> list[str]:
    return (stdout or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()


def _section(lines: list[str], begin: str, end: str) -> list[str] | None:
    try:
        start = lines.index(begin)
    except ValueError:
        return None
    try:
        stop = lines.index(end, start + 1)
    except ValueError:
        return None
    return lines[start + 1 : stop]


def _parse_kv(line: str) -> tuple[str, str] | None:
    if "=" not in line:
        return None
    key, value = line.split("=", 1)
    return key.strip(), value.strip()


def _parse_runs_section(lines: list[str]) -> list[str] | None:
    runs = _section(lines, "RUNS_BEGIN", "RUNS_END")
    if runs is None:
        return None
    return [row.strip() for row in runs if row.strip()]


def _parse_squeue(text: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 2 or not parts[0].strip():
            continue
        job_id = parts[0].strip()
        state = parts[1].strip()
        rows[job_id] = {
            "job_id": job_id,
            "state": state,
            "job_name": parts[2].strip() if len(parts) > 2 else "",
            "source": "squeue",
        }
    return rows


def _parse_sacct(text: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) < 3:
            continue
        job_id = parts[0].strip()
        if not job_id:
            continue
        base = job_id.split(".", 1)[0]
        state = parts[1].strip()
        exit_code = parts[2].strip() if len(parts) > 2 else ""
        elapsed_raw = parts[3].strip() if len(parts) > 3 else ""
        start = parts[4].strip() if len(parts) > 4 else ""
        end = parts[5].strip() if len(parts) > 5 else ""
        elapsed: float | int | None = None
        try:
            if elapsed_raw not in ("", "Unknown"):
                value = float(elapsed_raw)
                elapsed = int(value) if value.is_integer() else value
        except ValueError:
            elapsed = None
        record = {
            "job_id": base,
            "state": state,
            "exit_code": exit_code,
            "elapsed_s": elapsed,
            "started_utc": start,
            "finished_utc": end,
            "source": "sacct",
        }
        if base not in rows or job_id == base:
            rows[base] = record
    return rows


def _is_completed_ok(stage: StageState | None) -> bool:
    if stage is None:
        return False
    upper = str(stage.state or "").upper().split()[0] if stage.state else ""
    if upper != "COMPLETED":
        return False
    return stage.exit_code in (None, 0, "0", "0:0", "")


def _apply_live_slurm(summary: RunSummary, live: dict[str, dict[str, Any]]) -> None:
    has_standalone_sfm_or_mvs = ("sfm" in summary.stages) or ("mvs" in summary.stages)
    for name, stage in summary.stages.items():
        if stage.job_id is None:
            continue
        jid = str(stage.job_id).strip()
        if not jid:
            continue
        entry = live.get(jid)
        if entry is None:
            continue
        state = str(entry.get("state", "")).strip()
        if state:
            stage.state = state
        if entry.get("exit_code") not in (None, "", "Unknown"):
            stage.exit_code = entry["exit_code"]
        if entry.get("elapsed_s") is not None:
            stage.elapsed_s = entry["elapsed_s"]

    any_running = False
    any_failed = False
    post_ok = _is_completed_ok(summary.stages.get("post")) and summary.overall_status in (
        "PASS", "WARN", "NEEDS_EYE",
    )
    mvs_ok = _is_completed_ok(summary.stages.get("mvs"))
    for name, stage in summary.stages.items():
        upper = str(stage.state or "").upper().split()[0] if stage.state else ""
        if upper in _RUNNING_STATES:
            any_running = True
            continue
        if upper not in _FAILED_STATES:
            continue
        # Superseded bundled sfm_mvs (e.g. cancelled after resuming standalone sfm/mvs).
        if name == "sfm_mvs" and has_standalone_sfm_or_mvs:
            continue
        # Pre-resume upstream sfm failure superseded by completed mvs/post.
        if name == "sfm" and (mvs_ok or post_ok):
            continue
        # Earlier failure already superseded by a completed post run.
        if post_ok and name != "post":
            continue
        any_failed = True

    if any_running:
        summary.overall_status = "RUNNING"
    elif any_failed and summary.overall_status not in ("FAILED", "CANCELLED"):
        summary.overall_status = "FAILED"


def parse_status_output(
    stdout: str,
    *,
    requested_run_id: str | None = None,
) -> StatusReport:
    """Parse the batched status script output into a StatusReport."""
    lines = _lines(stdout)
    if STATUS_BEGIN not in lines or STATUS_END not in lines:
        return StatusReport(
            run_id="",
            capture="",
            found=False,
            requested_run_id=requested_run_id,
            error="one-shot SSH probe returned no status markers",
        )
    runs = _parse_runs_section(lines) or []
    run_id = ""
    run_dir = ""
    for line in _section(lines, STATUS_BEGIN, STATUS_END) or []:
        kv = _parse_kv(line)
        if kv is None:
            continue
        if kv[0] == "RUN_ID":
            run_id = kv[1]
        elif kv[0] == "RUN_DIR":
            run_dir = kv[1]
    summary_lines = _section(lines, "RUN_SUMMARY_BEGIN", "RUN_SUMMARY_END")
    summary_text = "\n".join(summary_lines).strip() if summary_lines is not None else ""
    qa_lines = _section(lines, "QA_MANIFEST_BEGIN", "QA_MANIFEST_END")
    qa_text = "\n".join(qa_lines).strip() if qa_lines is not None else ""
    squeue_rows = _parse_squeue("\n".join(_section(lines, "SQUEUE_BEGIN", "SQUEUE_END") or []))
    sacct_rows = _parse_sacct("\n".join(_section(lines, "SACCT_BEGIN", "SACCT_END") or []))
    live: dict[str, dict[str, Any]] = {}
    for key, row in sacct_rows.items():
        live[key] = dict(row)
    for key, row in squeue_rows.items():
        merged = dict(live.get(key, {}))
        merged.update(row)
        if key in sacct_rows:
            merged["sacct_state"] = sacct_rows[key].get("state")
            merged["exit_code"] = sacct_rows[key].get("exit_code")
            merged["elapsed_s"] = sacct_rows[key].get("elapsed_s")
        live[key] = merged
    inode_text = "\n".join(_section(lines, "INODE_BEGIN", "INODE_END") or []).strip()
    inode_pct: float | None = None
    try:
        if inode_text:
            inode_pct = float(inode_text)
    except ValueError:
        inode_pct = None

    if not run_id:
        if requested_run_id:
            error = f"run {requested_run_id!r} was not found under Photogrammetry/runs/"
        elif not runs:
            error = None
        else:
            error = "no run selected"
        return StatusReport(
            run_id="",
            capture="",
            found=False,
            runs=runs,
            latest_run_id=runs[-1] if runs else None,
            requested_run_id=requested_run_id,
            live_slurm=live,
            inode_quota_pct=inode_pct,
            error=error,
        )
    if not summary_text:
        return StatusReport(
            run_id=run_id,
            capture="",
            found=False,
            runs=runs,
            latest_run_id=runs[-1] if runs else run_id,
            requested_run_id=requested_run_id,
            live_slurm=live,
            inode_quota_pct=inode_pct,
            error=f"run {run_id} has no out/run_summary.json",
        )
    try:
        summary = RunSummary.model_validate(json.loads(summary_text))
    except Exception as exc:  # noqa: BLE001 - clean error report
        return StatusReport(
            run_id=run_id,
            capture="",
            found=False,
            runs=runs,
            latest_run_id=runs[-1] if runs else run_id,
            requested_run_id=requested_run_id,
            live_slurm=live,
            inode_quota_pct=inode_pct,
            error=f"invalid out/run_summary.json: {type(exc).__name__}: {exc}",
        )
    _apply_live_slurm(summary, live)
    qa_doc: dict[str, Any] | None = None
    if qa_text:
        try:
            parsed_qa = json.loads(qa_text)
            if isinstance(parsed_qa, dict):
                qa_doc = parsed_qa
        except ValueError:
            qa_doc = None
    return StatusReport(
        **summary.model_dump(),
        found=True,
        runs=runs,
        latest_run_id=runs[-1] if runs else run_id,
        requested_run_id=requested_run_id,
        live_slurm=live,
        inode_quota_pct=inode_pct,
        qa_manifest=qa_doc,
    )


async def get_status(
    run_id: str | None = None,
    client: Any | None = None,
    *,
    runs_dir: str | None = None,
    project_root: str | None = None,
) -> StatusReport:
    """Fetch status for one run (or the latest run) in one batched SSH call."""
    if run_id is not None:
        run_id = config.validate_run_id(run_id)
    ssh = client or SSHClient()
    script = build_status_script(run_id, runs_dir=runs_dir, project_root=project_root)
    result: SSHResult = await ssh.run(script)
    if getattr(result, "rate_limited", False):
        return StatusReport(
            run_id=run_id or "",
            capture="",
            found=False,
            requested_run_id=run_id,
            error="rate_limited",
            rate_limited=True,
            retry_after_s=getattr(result, "retry_after_s", None),
        )
    report = parse_status_output(result.stdout or "", requested_run_id=run_id)
    if report.error and not report.found and STATUS_BEGIN not in (result.stdout or ""):
        detail = (
            (getattr(result, "stderr", "") or "").strip()
            or getattr(result, "error", None)
            or f"SSH exited {getattr(result, 'returncode', 'unknown')} with no status markers"
        )
        report.error = detail
    return report


def get_status_sync(run_id: str | None = None, client: Any | None = None, **kwargs: Any) -> StatusReport:
    return asyncio.run(get_status(run_id, client, **kwargs))


def build_list_runs_script(runs_dir: str | None = None) -> str:
    runs_dir = runs_dir if runs_dir is not None else config.RUNS_DIR
    runs_q = shlex.quote(runs_dir)
    return "\n".join([
        "#!/usr/bin/env bash",
        "set +e",
        f"RUNS_DIR={runs_q}",
        "shopt -s nullglob",
        "printf 'RECON_RUNS_BEGIN\\n'",
        'for d in "$RUNS_DIR"/*/; do',
        '  [ -d "$d" ] || continue',
        '  n=$(basename "$d"); printf "%s\\n" "$n"',
        "done",
        "printf 'RECON_RUNS_END\\n'",
    ]) + "\n"


async def list_runs(
    client: Any | None = None,
    *,
    runs_dir: str | None = None,
) -> list[str]:
    """List run directory names under Photogrammetry/runs/ in one SSH call."""
    ssh = client or SSHClient()
    result: SSHResult = await ssh.run(build_list_runs_script(runs_dir))
    lines = _lines(result.stdout or "")
    if "RECON_RUNS_BEGIN" in lines:
        names = _section(lines, "RECON_RUNS_BEGIN", "RECON_RUNS_END")
        if names is not None:
            return [row.strip() for row in names if row.strip()]
    if "RUNS_BEGIN" in lines:
        runs = _parse_runs_section(lines)
        if runs is not None:
            return runs
    if getattr(result, "ok", False):
        return [row.strip() for row in lines if row.strip()]
    return []


def list_runs_sync(client: Any | None = None, **kwargs: Any) -> list[str]:
    return asyncio.run(list_runs(client, **kwargs))


def _quota_line(pct: float | None) -> str:
    if pct is None:
        return "punim2657 inode quota: unknown (df --output=ipcent returned no number)"
    if pct >= config.QUOTA_FAIL_PCT:
        state = "HARD STOP"
    elif pct >= config.QUOTA_WARN_PCT:
        state = "WARN"
    else:
        state = "OK"
    return (
        f"punim2657 inode quota: {pct:.1f}% ({state}; "
        f"warn {config.QUOTA_WARN_PCT:.0f}%, hard stop {config.QUOTA_FAIL_PCT:.0f}%)"
    )


def format_status_report(report: StatusReport) -> str:
    """Plain-English status: five stage cards, scale provenance, defects, quota."""
    if not report.found:
        if report.error:
            return f"recon status - {report.error}"
        if not report.runs:
            return (
                "No runs found under Photogrammetry/runs/ on spartan yet. "
                "Submit one with: recon run <capture>"
            )
        return "No run selected. Known runs: " + ", ".join(report.runs)
    lines: list[str] = [
        f"recon status - {report.run_id}",
        f"capture: {report.capture or 'unknown'}   tag: {report.tag or 'unknown'}   "
        f"overall: {report.overall_status}",
    ]
    if report.updated_utc:
        lines.append(f"updated: {report.updated_utc}")
    lines.append("")
    lines.append("Progress:")
    for key, label, candidates in STAGE_CARDS:
        stage: StageState | None = None
        for candidate in candidates:
            if candidate in report.stages:
                stage = report.stages[candidate]
                break
        if stage is None and key == "mvs" and "sfm_mvs" in report.stages:
            combined = report.stages["sfm_mvs"]
            lines.append(
                f"  {label}: bundled with 2. Camera solve (sfm_mvs, state {combined.state})"
            )
            continue
        if stage is None:
            lines.append(f"  {label}: not started / not recorded")
            continue
        bits = [f"state {stage.state}", f"gate {stage.gate_status}"]
        if stage.job_id:
            bits.append(f"job {stage.job_id}")
        if stage.exit_code is not None:
            bits.append(f"exit {stage.exit_code}")
        if stage.elapsed_s is not None:
            bits.append(f"elapsed {stage.elapsed_s}s")
        lines.append(f"  {label}: " + ", ".join(bits))
        for msg in stage.gate_messages or []:
            lines.append(f"    - {msg}")
    lines.append("")
    lines.append("Scale provenance:")
    if report.scale is None:
        lines.append("  not recorded yet")
    else:
        s = report.scale
        lines.append(
            f"  mode: {s.mode}   accepted: {'yes' if s.accepted else 'no'}   "
            f"mm_per_unit: {s.mm_per_unit if s.mm_per_unit is not None else 'unknown'}"
        )
        if s.source:
            lines.append(f"  source: {s.source}")
        if s.caveat:
            lines.append(f"  caveat: {s.caveat}")
        if s.disagreement_pct is not None or s.sparse_rejected_pct is not None:
            lines.append(
                "  disagreement_pct: "
                + (f"{s.disagreement_pct:.2f}" if s.disagreement_pct is not None else "unknown")
                + "   sparse_rejected_pct: "
                + (f"{s.sparse_rejected_pct:.2f}" if s.sparse_rejected_pct is not None else "unknown")
            )
    lines.append("")
    d = report.defects
    lines.append("Defects:")
    lines.append(
        f"  components: {d.n_components} (plate: {d.n_plate_components}, sherds: {d.n_sherds})   "
        f"patch exit: {d.patch_exit_code}"
    )
    lines.append(
        f"  kept defects: {d.total_kept}   repaired: {d.total_repaired}   "
        f"failed: {d.total_failed}   rolled back: {d.total_rolled_back}   "
        f"skipped magenta: {d.total_skipped_magenta}"
    )
    lines.append(
        f"  non-watertight sherds: {d.n_non_watertight_sherds}   "
        f"duplicate-face sherds: {d.n_duplicate_face_sherds}"
    )
    lines.append("")
    lines.append(_quota_line(report.inode_quota_pct))
    return "\n".join(lines)


__all__ = [
    "STATUS_BEGIN", "STATUS_END", "StatusReport", "build_status_script",
    "build_list_runs_script", "parse_status_output", "get_status",
    "get_status_sync", "list_runs", "list_runs_sync", "format_status_report",
    "utc_now",
]
