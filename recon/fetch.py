"""Single-connection tar-over-SSH fetch into artifacts/recon/<run_id>/."""

from __future__ import annotations

import io
import os
import re
import shlex
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping

from . import config
from .ssh import build_ssh_command, normalize_script

_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def build_fetch_script(
    run_id: str,
    *,
    runs_dir: str | None = None,
) -> str:
    """One remote bash script that streams the requested files as a tar archive."""
    run_id = config.validate_run_id(run_id)
    runs_dir = runs_dir if runs_dir is not None else config.RUNS_DIR
    runs_q = shlex.quote(runs_dir)
    run_q = shlex.quote(run_id)
    lines = [
        "#!/usr/bin/env bash",
        "# recon fetch - single-connection tar stream of out/ and sherd PLY/scale files.",
        "set -euo pipefail",
        f"RUNS_DIR={runs_q}",
        f"RUN_ID={run_q}",
        'RUN_DIR="$RUNS_DIR/$RUN_ID"',
        'if [ ! -d "$RUN_DIR" ]; then',
        '  echo "run not found: $RUN_ID" >&2',
        "  exit 4",
        "fi",
        'cd "$RUN_DIR"',
        "{",
        "  if [ -f out/run_summary.json ]; then printf '%s\\n' out/run_summary.json; fi",
        "  if [ -f out/qa_manifest.json ]; then printf '%s\\n' out/qa_manifest.json; fi",
        "  if [ -d out/records ]; then printf '%s\\n' out/records; fi",
        "  if [ -d out/renders ]; then printf '%s\\n' out/renders; fi",
        "  for d in work/patched work/split_sherds_mm; do",
        '    [ -d "$d" ] || continue',
        '    for f in "$d"/sherd_*; do',
        '      [ -f "$f" ] || continue',
        '      case "$f" in',
        "        *.ply|*.scale.json) printf '%s\\n' \"$f\" ;;",
        "      esac",
        "    done",
        "  done",
        '  if [ -d work/textured_sherds ]; then',
        '    for f in work/textured_sherds/*; do',
        '      [ -f "$f" ] || continue',
        '      case "$f" in',
        "        *.obj|*.mtl|*.jpg|*.png|*.scale.json) printf '%s\\n' \"$f\" ;;",
        "      esac",
        "    done",
        "  fi",
        "} | tar --exclude=qa_review.json -cf - -T -",
    ]
    return normalize_script("\n".join(lines) + "\n")


def _default_runner(script: str, *, host: str | None = None, timeout_s: float = 600.0) -> Any:
    return subprocess.run(
        build_ssh_command(host or config.SSH_HOST),
        input=script.encode("utf-8"),
        capture_output=True,
        timeout=timeout_s,
    )


def _normalise_run_result(raw: Any) -> tuple[int, bytes, str]:
    if raw is None:
        return 0, b"", ""
    if isinstance(raw, (bytes, bytearray)):
        return 0, bytes(raw), ""
    if isinstance(raw, str):
        return 0, raw.encode("latin-1", errors="replace"), ""
    if isinstance(raw, Mapping):
        rc = int(raw.get("returncode", raw.get("rc", 0)) or 0)
        out = raw.get("stdout", b"")
        err = raw.get("stderr", "")
        return rc, _as_bytes(out), _as_text(err)
    rc = int(getattr(raw, "returncode", 0) or 0)
    out = getattr(raw, "stdout", b"")
    err = getattr(raw, "stderr", "")
    return rc, _as_bytes(out), _as_text(err)


def _as_bytes(value: Any) -> bytes:
    if value is None:
        return b""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    return str(value).encode("latin-1", errors="replace")


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


def validate_tar_member(member: tarfile.TarInfo, dest_root: Path) -> Path:
    """Validate one tar member; return its destination path or raise ValueError."""
    name = member.name
    if not name or "\\x00" in name:
        raise ValueError(f"unsafe tar member name: {name!r}")
    if "\\\\" in name:
        raise ValueError(f"unsafe tar member with backslash: {name!r}")
    if name.startswith("/") or _DRIVE_RE.match(name) or PurePosixPath(name).is_absolute():
        raise ValueError(f"unsafe absolute tar member: {name!r}")
    parts = name.split("/")
    if any(part == ".." for part in parts):
        raise ValueError(f"unsafe traversal tar member: {name!r}")
    if member.issym() or member.islnk():
        raise ValueError(f"unsafe link tar member: {name!r}")
    if not (member.isreg() or member.isdir()):
        raise ValueError(f"unsafe special tar member: {name!r}")
    clean_parts = [part for part in parts if part not in ("", ".")]
    if not clean_parts:
        raise ValueError(f"unsafe empty tar member: {name!r}")
    root = dest_root.resolve()
    candidate = (root / Path(*clean_parts)).resolve(strict=False)
    try:
        common = os.path.commonpath([os.path.normcase(str(root)), os.path.normcase(str(candidate))])
    except ValueError as exc:
        raise ValueError(f"unsafe tar member {name!r}: outside target") from exc
    if common != os.path.normcase(str(root)):
        raise ValueError(f"unsafe tar member {name!r}: escapes target directory")
    return candidate


def extract_tar_bytes(
    data: bytes,
    dest_root: str | Path,
    *,
    skip_basenames: tuple[str, ...] = ("qa_review.json",),
) -> dict[str, Any]:
    """Validate every member first, then extract safely; skip qa_review.json."""
    root = Path(dest_root)
    try:
        tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:*")
    except (tarfile.TarError, EOFError) as exc:
        raise ValueError(f"invalid tar archive: {exc}") from exc
    with tf:
        members = tf.getmembers()
        if not members:
            raise ValueError("tar archive contains no members")
        validated: list[tuple[tarfile.TarInfo, Path, bool]] = []
        for member in members:
            dest = validate_tar_member(member, root)
            skip = dest.name in skip_basenames
            validated.append((member, dest, skip))
        root.mkdir(parents=True, exist_ok=True)
        extracted: list[str] = []
        skipped: list[str] = []
        for member, dest, skip in validated:
            rel = dest.relative_to(root.resolve()).as_posix()
            if skip:
                skipped.append(rel)
                continue
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = tf.extractfile(member)
            if source is None:
                raise ValueError(f"could not read tar member: {member.name!r}")
            with source, open(dest, "wb") as handle:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
            extracted.append(rel)
    return {
        "dest": str(root),
        "artifacts_dir": str(root),
        "extracted": extracted,
        "skipped": skipped,
        "file_count": len(extracted),
    }


def fetch_run(
    run_id: str,
    *,
    runner: Callable[[str], Any] | None = None,
    artifacts_root: str | Path | None = None,
    runs_dir: str | None = None,
    host: str | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Fetch one run over a single tar-over-SSH connection into artifacts/recon/<run_id>/."""
    run_id = config.validate_run_id(run_id)
    root = Path(artifacts_root) if artifacts_root is not None else config.LOCAL_ARTIFACTS_ROOT
    dest = root / run_id
    script = build_fetch_script(run_id, runs_dir=runs_dir)
    if runner is None:
        raw = _default_runner(script, host=host, timeout_s=timeout_s)
    else:
        raw = runner(script)
    rc, stdout, stderr = _normalise_run_result(raw)
    if rc != 0:
        detail = stderr.strip() or f"SSH tar stream exited {rc}"
        raise RuntimeError(f"recon fetch {run_id} failed: {detail}")
    if not stdout:
        raise RuntimeError(f"recon fetch {run_id} failed: empty tar stream")
    result = extract_tar_bytes(stdout, dest)
    result.update({
        "schema_version": "1.0",
        "run_id": run_id,
        "ok": True,
        "returncode": rc,
    })
    return result


__all__ = [
    "build_fetch_script", "validate_tar_member", "extract_tar_bytes",
    "fetch_run",
]
