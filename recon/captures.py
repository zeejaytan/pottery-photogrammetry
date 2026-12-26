"""`recon captures`: read-only batched SSH scan with local disk cache."""

from __future__ import annotations

import asyncio
import json
import shlex
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config
from .schemas import CapturesReport, CaptureInfo, atomic_write_json
from .ssh import SSHClient, SSHResult

CAPTURES_BEGIN = "RECON_CAPTURES_BEGIN"
CAPTURES_END = "RECON_CAPTURES_END"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def detect_plate(capture: str) -> str:
    """Auto-detected plate by capture prefix; otherwise auto."""
    return config.detect_plate(capture)


def build_captures_script(
    data_root: str = config.DATA_ROOT,
    runs_dir: str = config.RUNS_DIR,
) -> str:
    """Return the single read-only bash scan sent over one one-shot SSH call."""
    root = shlex.quote(data_root)
    runs = shlex.quote(runs_dir)
    script = r'''#!/usr/bin/env bash
# recon captures - strictly read-only scan; no writes under Rabati2025.
set +e
DATA_ROOT=__DATA_ROOT__
RUNS_DIR=__RUNS_DIR__
shopt -s nullglob nocaseglob
printf "RECON_CAPTURES_BEGIN\n"
for top in "$DATA_ROOT"/*/; do
  [ -d "$top" ] || continue
  top_path="${top%/}"; top_name="${top_path##*/}"
  set -- "$top"*.jpg "$top"*.jpeg
  if [ "$#" -gt 0 ]; then printf "CAPTURE\t%s\t%s\n" "$top_name" "$#"; fi
  for sub in "$top"*/; do
    [ -d "$sub" ] || continue
    sub_path="${sub%/}"; sub_name="${sub_path##*/}"
    set -- "$sub"*.jpg "$sub"*.jpeg
    if [ "$#" -gt 0 ]; then printf "CAPTURE\t%s/%s\t%s\n" "$top_name" "$sub_name" "$#"; fi
  done
done
for run in "$RUNS_DIR"/*/; do
  [ -d "$run" ] || continue
  run_path="${run%/}"; runid="${run_path##*/}"
  cap=""
  if [ -f "$run/out/run_summary.json" ]; then
    cap=$(grep -o "\"capture\"[[:space:]]*:[[:space:]]*\"[^\"]*\"" "$run/out/run_summary.json" 2>/dev/null | head -n 1 | cut -d'"' -f4)
  fi
  if [ -z "$cap" ] && [ -f "$run/run.json" ]; then
    cap=$(grep -o "\"capture\"[[:space:]]*:[[:space:]]*\"[^\"]*\"" "$run/run.json" 2>/dev/null | head -n 1 | cut -d'"' -f4)
  fi
  if [ -n "$cap" ]; then printf "RUN\t%s\t%s\n" "$runid" "$cap"; fi
done
printf "RECON_CAPTURES_END\n"
'''
    return script.replace("__DATA_ROOT__", root).replace("__RUNS_DIR__", runs)


def _extract_lines(stdout: str) -> list[str] | None:
    lines = (stdout or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()
    try:
        begin = lines.index(CAPTURES_BEGIN)
        end = lines.index(CAPTURES_END, begin + 1)
    except ValueError:
        return None
    return lines[begin + 1 : end]


def parse_captures_output(stdout: str) -> dict[str, Any]:
    """Parse remote CAPTURE/RUN lines into capture rows and run matches."""
    rows = _extract_lines(stdout)
    captures: list[dict[str, Any]] = []
    runs: dict[str, list[str]] = {}
    if rows is not None:
        for line in rows:
            parts = line.split("\t")
            if len(parts) >= 3 and parts[0] == "CAPTURE":
                try:
                    count = int(parts[2])
                except ValueError:
                    count = 0
                captures.append(
                    {"capture": config.normalise_capture(parts[1]), "photo_count": count}
                )
            elif len(parts) >= 3 and parts[0] == "RUN":
                runid = parts[1].strip()
                capture = config.normalise_capture(parts[2])
                if runid and capture:
                    runs.setdefault(capture, []).append(runid)
    return {"captures": captures, "runs": runs, "complete": rows is not None}


def build_captures_report(
    captures: list[dict[str, Any]],
    runs: dict[str, list[str]],
    *,
    source: str = "ssh",
    cached: bool = False,
    generated_utc: str | None = None,
    error: str | None = None,
    rate_limited: bool = False,
    retry_after_s: float | None = None,
    data_root: str = config.DATA_ROOT,
) -> CapturesReport:
    infos: list[CaptureInfo] = []
    for row in captures:
        name = config.normalise_capture(row["capture"])
        parts = name.split("/")
        infos.append(
            CaptureInfo(
                capture=name,
                photo_count=int(row.get("photo_count", 0)),
                plate_guess=detect_plate(name),
                previous_runs=sorted(set(runs.get(name, []))),
                date=parts[0] if len(parts) > 1 else None,
                tree=parts[-1],
                path=f"{data_root}/{name}",
            )
        )
    infos.sort(key=lambda info: info.capture)
    return CapturesReport(
        generated_utc=generated_utc or utc_now(),
        source=source,
        cached=cached,
        captures=infos,
        rate_limited=rate_limited,
        retry_after_s=retry_after_s,
        error=error,
    )


def _cache_path(cache_dir: str | Path | None = None, cache_name: str | None = None) -> Path:
    directory = Path(cache_dir) if cache_dir is not None else config.get_cache_dir()
    name = cache_name or config.CAPTURES_CACHE_NAME
    filename = name if name.endswith(".json") else f"{name}.json"
    return directory / filename


def _read_cache(path: Path) -> CapturesReport | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        report = CapturesReport.model_validate(doc)
    except Exception:  # noqa: BLE001 - corrupt cache is ignored
        return None
    return report.model_copy(update={"source": "cache", "cached": True})


async def scan_captures(
    client: SSHClient | None = None,
    *,
    refresh: bool = False,
    cache_dir: str | Path | None = None,
    cache_name: str | None = None,
    data_root: str = config.DATA_ROOT,
    runs_dir: str = config.RUNS_DIR,
) -> CapturesReport:
    """List captures from cache unless --refresh or cache absent."""
    cache_path = _cache_path(cache_dir, cache_name)
    if not refresh:
        cached_report = _read_cache(cache_path)
        if cached_report is not None:
            return cached_report

    ssh = client or SSHClient(cache_dir=cache_dir)
    script = build_captures_script(data_root, runs_dir)
    result: SSHResult = await ssh.run(script)
    if getattr(result, "rate_limited", False):
        return CapturesReport(
            generated_utc=utc_now(),
            source="error",
            cached=False,
            captures=[],
            rate_limited=True,
            retry_after_s=getattr(result, "retry_after_s", None),
            error="rate_limited",
        )

    parsed = parse_captures_output(result.stdout or "")
    if not parsed["complete"]:
        detail = (
            (getattr(result, "stderr", "") or "").strip()
            or getattr(result, "error", None)
            or f"SSH exited {getattr(result, 'returncode', 'unknown')} with no captures markers"
        )
        return CapturesReport(
            generated_utc=utc_now(),
            source="error",
            cached=False,
            captures=[],
            error=detail,
        )

    report = build_captures_report(
        parsed["captures"],
        parsed["runs"],
        source="ssh",
        cached=False,
        data_root=data_root,
    )
    atomic_write_json(cache_path, report.model_dump(mode="json"))
    return report


def scan_captures_sync(
    client: SSHClient | None = None,
    **kwargs: Any,
) -> CapturesReport:
    return asyncio.run(scan_captures(client, **kwargs))


list_captures = scan_captures
run_captures = scan_captures


def format_captures_report(report: CapturesReport) -> str:
    lines: list[str] = []
    if report.error and not report.captures:
        lines.append(f"recon captures - {report.error}")
        if report.rate_limited and report.retry_after_s is not None:
            lines.append(f"SSH rate limited; retry after {report.retry_after_s:.0f} s")
        return "\n".join(lines)
    if not report.captures:
        lines.append("No captures found.")
    for info in report.captures:
        runs = ", ".join(info.previous_runs) if info.previous_runs else "none"
        lines.append(
            f"{info.capture}  {info.photo_count} photos  plate={info.plate_guess}  runs={runs}"
        )
    suffix = " (cached)" if report.cached else ""
    lines.append(f"{len(report.captures)} capture(s){suffix}")
    return "\n".join(lines)


__all__ = [
    "CAPTURES_BEGIN", "CAPTURES_END", "detect_plate", "build_captures_script",
    "parse_captures_output", "build_captures_report", "scan_captures",
    "scan_captures_sync", "list_captures", "run_captures",
    "format_captures_report",
]
