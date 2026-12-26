"""`recon doctor`: one batched read-only SSH pre-flight check."""

from __future__ import annotations

import asyncio
import shlex
from datetime import datetime, timezone
from typing import Any

from . import config
from .schemas import DoctorCheck, DoctorReport
from .ssh import SSHClient, SSHResult

DOCTOR_BEGIN = "RECON_DOCTOR_BEGIN"
DOCTOR_END = "RECON_DOCTOR_END"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def expected_tool_paths(project_root: str = config.PROJECT_ROOT) -> dict[str, str]:
    """Required Spartan tool paths derived from the project root."""
    return {
        "colmap": f"{project_root}/tools/sfm-4.2.1/bin/colmap",
        "openmvs": f"{project_root}/tools/openmvs-2.4.0-colmap4.2.1/bin/OpenMVS",
        "openmvs_cpu_interface": (
            f"{project_root}/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/InterfaceCOLMAP"
        ),
        "openmvs_cpu_texture": (
            f"{project_root}/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/TextureMesh"
        ),
        "sam3_python": f"{project_root}/tools/sam3/bin/python",
        "pipeline_python": f"{project_root}/Photogrammetry/envs/pipeline/bin/python",
        "hf_cache": f"{project_root}/MILo/hf_cache/hub",
    }


TOOL_LABELS = {
    "colmap": "COLMAP sfm-4.2.1",
    "openmvs": "OpenMVS openmvs-2.4.0-colmap4.2.1",
    "openmvs_cpu_interface": "promoted CPU OpenMVS InterfaceCOLMAP",
    "openmvs_cpu_texture": "promoted CPU OpenMVS TextureMesh",
    "sam3_python": "SAM 3 python",
    "pipeline_python": "pipeline environment python",
    "hf_cache": "offline HF SAM 3 cache",
}


def build_doctor_script(
    project_root: str = config.PROJECT_ROOT,
    milo_min_commit: str = config.MILO_MIN_COMMIT,
) -> str:
    """Return the single bash script sent in one one-shot SSH call."""
    root = shlex.quote(project_root)
    min_commit = shlex.quote(milo_min_commit)
    lines = [
        "#!/usr/bin/env bash",
        "# recon doctor - read-only; one batched SSH call, no daemon.",
        "set +e",
        f"PROJECT_ROOT={root}",
        'ROOT="$PROJECT_ROOT/Photogrammetry"',
        'MILO_REPO="$PROJECT_ROOT/MILo/repo"',
        f"MILO_MIN_COMMIT={min_commit}",
        f"printf '{DOCTOR_BEGIN}\\n'",
        "clean=0",
        'if [ -d "$ROOT" ] && git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then',
        '  if [ -z "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ]; then clean=1; fi',
        "fi",
        "printf 'photogrammetry_clean=%s\\n' \"$clean\"",
        "milo_ok=0",
        'milo_sha=""',
        'if [ -d "$MILO_REPO" ] && git -C "$MILO_REPO" rev-parse --is-inside-work-tree >/dev/null 2>&1; then',
        '  milo_sha=$(git -C "$MILO_REPO" rev-parse HEAD 2>/dev/null)',
        '  if git -C "$MILO_REPO" merge-base --is-ancestor "$MILO_MIN_COMMIT" HEAD 2>/dev/null; then milo_ok=1; fi',
        "fi",
        "printf 'milo_ok=%s\\n' \"$milo_ok\"",
        "printf 'milo_sha=%s\\n' \"$milo_sha\"",
        'printf "colmap=%s\\n" "$([ -x "$PROJECT_ROOT/tools/sfm-4.2.1/bin/colmap" ] && echo 1 || echo 0)"',
        'printf "openmvs=%s\\n" "$([ -x "$PROJECT_ROOT/tools/openmvs-2.4.0-colmap4.2.1/bin/OpenMVS" ] && echo 1 || echo 0)"',
        'printf "openmvs_cpu_interface=%s\\n" "$([ -x "$PROJECT_ROOT/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/InterfaceCOLMAP" ] && echo 1 || echo 0)"',
        'printf "openmvs_cpu_texture=%s\\n" "$([ -x "$PROJECT_ROOT/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/TextureMesh" ] && echo 1 || echo 0)"',
        'printf "sam3_python=%s\\n" "$([ -x "$PROJECT_ROOT/tools/sam3/bin/python" ] && echo 1 || echo 0)"',
        'printf "pipeline_python=%s\\n" "$([ -x "$PROJECT_ROOT/Photogrammetry/envs/pipeline/bin/python" ] && echo 1 || echo 0)"',
        'printf "hf_cache=%s\\n" "$([ -d "$PROJECT_ROOT/MILo/hf_cache/hub" ] && echo 1 || echo 0)"',
        'quota=$(df --output=ipcent "$PROJECT_ROOT" 2>/dev/null | tail -n +2 | head -n 1 | tr -cd "0-9.")',
        'printf "inode_pct=%s\\n" "$quota"',
        f"printf '{DOCTOR_END}\\n'",
    ]
    return "\n".join(lines) + "\n"


def _extract_payload(stdout: str) -> dict[str, str] | None:
    lines = (stdout or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()
    try:
        begin = lines.index(DOCTOR_BEGIN)
        end = lines.index(DOCTOR_END, begin + 1)
    except ValueError:
        return None
    payload: dict[str, str] = {}
    for line in lines[begin + 1 : end]:
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        payload[key.strip()] = value.strip()
    return payload


def _overall(checks: list[DoctorCheck]) -> str:
    statuses = {check.status for check in checks}
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def parse_doctor_output(
    stdout: str,
    *,
    ssh_ok: bool = True,
    rate_limited: bool = False,
    retry_after_s: float | None = None,
    error: str | None = None,
    project_root: str = config.PROJECT_ROOT,
    checked_utc: str | None = None,
) -> DoctorReport:
    """Turn the batched remote probe output into a DoctorReport."""
    checks: list[DoctorCheck] = []
    payload = _extract_payload(stdout) if stdout else None
    if rate_limited:
        checks.append(
            DoctorCheck(
                name="ssh",
                status="FAIL",
                detail=(
                    "SSH rate limited (kex_exchange_identification); "
                    f"retry_after_s={retry_after_s}"
                ),
            )
        )
    elif payload is None or not ssh_ok:
        detail = error or "one-shot SSH probe returned no doctor markers"
        if rate_limited is False and retry_after_s is not None:
            detail = f"{detail}; retry_after_s={retry_after_s}"
        checks.append(
            DoctorCheck(name="ssh", status="FAIL", detail=detail)
        )
    else:
        checks.append(
            DoctorCheck(
                name="ssh",
                status="PASS",
                detail="one-shot SSH to spartan reachable",
            )
        )
        clean = payload.get("photogrammetry_clean") == "1"
        checks.append(
            DoctorCheck(
                name="photogrammetry_clean",
                status="PASS" if clean else "FAIL",
                detail=(
                    "Spartan Photogrammetry checkout is clean"
                    if clean
                    else "Spartan Photogrammetry checkout is dirty or missing"
                ),
            )
        )
        milo_ok = payload.get("milo_ok") == "1"
        milo_sha = payload.get("milo_sha", "")
        sha_display = milo_sha or "missing"
        checks.append(
            DoctorCheck(
                name="milo_commit",
                status="PASS" if milo_ok else "FAIL",
                detail=(
                    f"MILo/repo {sha_display} >= {config.MILO_MIN_COMMIT}"
                    if milo_ok
                    else f"MILo/repo commit {sha_display} does not include {config.MILO_MIN_COMMIT}"
                ),
                value=sha_display,
            )
        )
        paths = expected_tool_paths(project_root)
        for key, path in paths.items():
            present = payload.get(key) == "1"
            label = TOOL_LABELS[key]
            checks.append(
                DoctorCheck(
                    name=key,
                    status="PASS" if present else "FAIL",
                    detail=f"{label} at {path}" if present else f"missing {label} at {path}",
                    path=path,
                )
            )
        quota_raw = payload.get("inode_pct", "")
        pct: float | None = None
        try:
            pct = float(quota_raw) if quota_raw not in ("", None) else None
        except (TypeError, ValueError):
            pct = None
        if pct is None:
            checks.append(
                DoctorCheck(
                    name="inode_quota",
                    status="FAIL",
                    detail="could not read punim2657 inode usage from df --output=ipcent",
                )
            )
        elif pct >= config.QUOTA_FAIL_PCT:
            checks.append(
                DoctorCheck(
                    name="inode_quota",
                    status="FAIL",
                    detail=f"punim2657 inode use {pct:.1f}% >= {config.QUOTA_FAIL_PCT:.0f}% hard stop",
                    value=pct,
                )
            )
        elif pct >= config.QUOTA_WARN_PCT:
            checks.append(
                DoctorCheck(
                    name="inode_quota",
                    status="WARN",
                    detail=f"punim2657 inode use {pct:.1f}% >= {config.QUOTA_WARN_PCT:.0f}% warning",
                    value=pct,
                )
            )
        else:
            checks.append(
                DoctorCheck(
                    name="inode_quota",
                    status="PASS",
                    detail=f"punim2657 inode use {pct:.1f}%",
                    value=pct,
                )
            )
    return DoctorReport(
        checked_utc=checked_utc or utc_now(),
        overall_status=_overall(checks),
        ssh_ok=bool(payload is not None and ssh_ok and not rate_limited),
        checks=checks,
        rate_limited=rate_limited,
        retry_after_s=retry_after_s,
        error=error,
    )


async def run_doctor(
    client: SSHClient | None = None,
    *,
    project_root: str = config.PROJECT_ROOT,
) -> DoctorReport:
    """Run the batched doctor probe over one one-shot SSH call."""
    ssh = client or SSHClient()
    script = build_doctor_script(project_root)
    result = await ssh.run(script)
    return report_from_ssh_result(result, project_root=project_root)


def report_from_ssh_result(
    result: SSHResult,
    *,
    project_root: str = config.PROJECT_ROOT,
) -> DoctorReport:
    if getattr(result, "rate_limited", False):
        return parse_doctor_output(
            result.stdout or "",
            ssh_ok=False,
            rate_limited=True,
            retry_after_s=getattr(result, "retry_after_s", None),
            error="rate_limited",
            project_root=project_root,
        )
    payload = _extract_payload(result.stdout or "")
    if payload is not None:
        return parse_doctor_output(
            result.stdout,
            ssh_ok=True,
            project_root=project_root,
        )
    detail = (
        getattr(result, "stderr", "").strip()
        or getattr(result, "error", None)
        or f"SSH exited {getattr(result, 'returncode', 'unknown')} with no doctor markers"
    )
    return parse_doctor_output(
        result.stdout or "",
        ssh_ok=False,
        error=detail,
        project_root=project_root,
    )


def run_doctor_sync(
    client: SSHClient | None = None,
    *,
    project_root: str = config.PROJECT_ROOT,
) -> DoctorReport:
    return asyncio.run(run_doctor(client, project_root=project_root))


doctor = run_doctor
check_doctor = run_doctor


def format_doctor_report(report: DoctorReport) -> str:
    lines = [f"recon doctor - overall {report.overall_status}"]
    for check in report.checks:
        lines.append(f"{check.status:<4}  {check.name}: {check.detail}")
    return "\n".join(lines)


__all__ = [
    "DOCTOR_BEGIN", "DOCTOR_END", "build_doctor_script", "expected_tool_paths",
    "parse_doctor_output", "report_from_ssh_result", "run_doctor",
    "run_doctor_sync", "doctor", "check_doctor", "format_doctor_report", "utc_now",
]
