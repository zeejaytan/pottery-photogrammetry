"""Local qa_review.json, folder/visual-qa launchers and opt-in index.tsv sync."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from . import config, schemas
from .fetch import _as_text, _normalise_run_result
from .schemas import QAReview, atomic_write_json
from .ssh import SSHClient, normalize_script

_ORIGINAL_ATOMIC_WRITE = atomic_write_json


def _atomic_write_json(path: Any, data: Any) -> Path:
    """Write through schemas.atomic_write_json while honouring a local patch too."""
    if atomic_write_json is not _ORIGINAL_ATOMIC_WRITE:
        return atomic_write_json(path, data)
    return schemas.atomic_write_json(path, data)

_ALLOWED_ROLES = ("PLATE", "SHERD")
_ALLOWED_VERDICTS = (None, "", "accept", "needs-rerun", "reject")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_note(note: str | None) -> str:
    """Replace tabs and newlines with spaces so TSV columns never shift."""
    if note is None:
        return ""
    text = str(note)
    return (
        text.replace("\r\n", " ")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("\t", " ")
    )


def _root(artifacts_root: str | Path | None) -> Path:
    return Path(artifacts_root) if artifacts_root is not None else config.LOCAL_ARTIFACTS_ROOT


def review_path(run_id: str, artifacts_root: str | Path | None = None) -> Path:
    run_id = config.validate_run_id(run_id)
    return _root(artifacts_root) / run_id / "qa_review.json"


def load_review(
    run_id: str,
    *,
    artifacts_root: str | Path | None = None,
) -> QAReview:
    """Load local qa_review.json, returning a clean default when absent."""
    run_id = config.validate_run_id(run_id)
    path = review_path(run_id, artifacts_root)
    if not path.is_file():
        return QAReview(run_id=run_id, updated_utc=utc_now())
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid qa_review.json for {run_id}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"invalid qa_review.json for {run_id}: expected object")
    doc.setdefault("run_id", run_id)
    return QAReview.model_validate(doc)


def _normalise_role_overrides(role_overrides: Mapping[str, Any] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, value in (role_overrides or {}).items():
        role = str(value).upper()
        if role not in _ALLOWED_ROLES:
            raise ValueError(f"role override for {key!r} must be PLATE or SHERD")
        result[str(key)] = role
    return result


def save_review(
    review: QAReview | Mapping[str, Any] | str,
    *,
    run_id: str | None = None,
    verdict: str | None = None,
    note: str | None = None,
    human_note: str | None = None,
    sherd_notes: Mapping[str, str] | None = None,
    role_overrides: Mapping[str, Any] | None = None,
    artifacts_root: str | Path | None = None,
) -> QAReview:
    """Atomically write qa_review.json; never touch synced_to_index_utc or stage visual-qa."""
    if isinstance(review, str):
        rid = config.validate_run_id(run_id or review)
        current = load_review(rid, artifacts_root=artifacts_root)
    elif isinstance(review, QAReview):
        rid = config.validate_run_id(run_id or review.run_id)
        current = review.model_copy(deep=True)
    elif isinstance(review, Mapping):
        rid = config.validate_run_id(str(run_id or review.get("run_id") or ""))
        payload = dict(review)
        payload.setdefault("run_id", rid)
        current = QAReview.model_validate(payload)
    else:
        raise TypeError("save_review expects a QAReview, mapping or run_id string")

    if verdict is not None:
        if verdict not in _ALLOWED_VERDICTS:
            raise ValueError(f"invalid verdict {verdict!r}")
        current.verdict = verdict  # type: ignore[assignment]
    if note is not None:
        current.human_note = str(note)
    if human_note is not None:
        current.human_note = str(human_note)
    if sherd_notes is not None:
        current.sherd_notes = {str(k): str(v) for k, v in sherd_notes.items()}
    if role_overrides is not None:
        current.role_overrides = _normalise_role_overrides(role_overrides)
    path = review_path(rid, artifacts_root)
    existing = None
    if path.is_file():
        try:
            existing = QAReview.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001 - overwritten below with a valid payload
            existing = None
    current.synced_to_index_utc = existing.synced_to_index_utc if existing is not None else None
    current.run_id = rid
    current.updated_utc = utc_now()
    _atomic_write_json(path, current.model_dump(mode="json"))
    return current


def _default_explorer_launcher(path: str) -> Any:
    return subprocess.Popen(["explorer.exe", path])


def open_run_folder(
    run_id: str,
    *,
    launcher: Callable[[str], Any] | None = None,
    artifacts_root: str | Path | None = None,
) -> str:
    """Open artifacts/recon/<run_id>/ in explorer.exe (launcher injectable for tests)."""
    run_id = config.validate_run_id(run_id)
    target = (_root(artifacts_root) / run_id).resolve()
    target.mkdir(parents=True, exist_ok=True)
    path_str = os.path.normpath(str(target))
    (launcher or _default_explorer_launcher)(path_str)
    return path_str


def _safe_token(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)


def _load_manifest(run_dir: Path) -> dict[str, Any] | None:
    for candidate in (run_dir / "out" / "qa_manifest.json", run_dir / "qa_manifest.json"):
        if candidate.is_file():
            try:
                doc = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if isinstance(doc, dict):
                return doc
    return None


def _resolve_local_file(run_dir: Path, candidate: str | None) -> Path | None:
    if not candidate:
        return None
    norm = str(candidate).replace("\\", "/")
    name = norm.rsplit("/", 1)[-1]
    direct = run_dir / norm
    if direct.is_file():
        return direct
    markers = ("/out/", "/work/")
    for marker in markers:
        idx = norm.rfind(marker)
        if idx >= 0:
            rel = norm[idx + 1:]
            p = run_dir / rel
            if p.is_file():
                return p
    if norm.startswith(("out/", "work/")) and (run_dir / norm).is_file():
        return run_dir / norm
    folders = [run_dir]
    if "split_sherds_mm" in norm:
        folders += [run_dir / "work" / "split_sherds_mm", run_dir / "work" / "patched"]
    elif "patched" in norm:
        folders += [run_dir / "work" / "patched", run_dir / "work" / "split_sherds_mm"]
    folders += [
        run_dir / "out",
        run_dir / "out" / "renders",
        run_dir / "work" / "patched",
        run_dir / "work" / "split_sherds_mm",
    ]
    for folder in folders:
        p = folder / name
        if p.is_file():
            return p
    if run_dir.is_dir():
        for p in run_dir.rglob(name):
            if p.is_file():
                return p
    return None


def _sidecar_for_side(run_dir: Path, scale_path: Path | None, run_id: str) -> dict[str, Any]:
    if scale_path is not None and scale_path.is_file():
        return {"basis": "file", "sidecar": str(scale_path.resolve())}
    return {
        "basis": "record",
        "fields": {
            "capture": "",
            "method": "recon fetch",
            "source": f"recon run {run_id} (no .scale.json sidecar found)",
        },
    }


def _write_pair_desc(visual_qa_root: Path, run_id: str, payload: dict[str, Any]) -> Path:
    path = visual_qa_root / "viewer" / "pairs" / (
        f"recon_{run_id}_{_safe_token(payload.pop('_token'))}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def stage_visual_qa(
    run_id: str,
    *,
    sherd: str | None = None,
    runner: Callable[[list[str]], Any] | None = None,
    artifacts_root: str | Path | None = None,
    visual_qa_root: str | Path | None = None,
    target_faces: int | None = 300000,
) -> dict[str, Any]:
    """On-demand stage_pair.py call for one sherd (before/after pair or single look)."""
    run_id = config.validate_run_id(run_id)
    run_dir = _root(artifacts_root) / run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(f"fetched run folder not found: {run_dir}")
    qa_root = Path(visual_qa_root) if visual_qa_root is not None else config.VISUAL_QA_ROOT
    manifest_doc = _load_manifest(run_dir)
    entry: dict[str, Any] = {}
    sherd_id = sherd
    if manifest_doc is not None:
        sherds = manifest_doc.get("sherds") or []
        if sherd is not None:
            matches = [
                item for item in sherds
                if isinstance(item, dict)
                and (
                    item.get("sherd_id") == sherd
                    or item.get("stem") == sherd
                )
            ]
            if not matches:
                raise ValueError(f"sherd {sherd!r} not found in qa_manifest.json for {run_id}")
            entry = matches[0]
        elif sherds:
            entry = next((item for item in sherds if isinstance(item, dict)), {})
        if not sherd_id:
            sherd_id = str(entry.get("sherd_id") or entry.get("stem") or "sherd")
    if not sherd_id:
        sherd_id = "scene"
    before = _resolve_local_file(run_dir, entry.get("before_ply"))
    patched = _resolve_local_file(run_dir, entry.get("patched_ply"))
    if before is None and patched is None:
        patched_candidates = sorted((run_dir / "work" / "patched").glob("sherd_*.ply")) if (run_dir / "work" / "patched").is_dir() else []
        before_candidates = sorted((run_dir / "work" / "split_sherds_mm").glob("sherd_*.ply")) if (run_dir / "work" / "split_sherds_mm").is_dir() else []
        if sherd and patched_candidates:
            matched = [p for p in patched_candidates if sherd in p.name]
            if matched:
                patched = matched[0]
        if sherd and before_candidates:
            matched = [p for p in before_candidates if sherd in p.name]
            if matched:
                before = matched[0]
        if before is None and patched is None:
            if patched_candidates:
                patched = patched_candidates[0]
            elif before_candidates:
                before = before_candidates[0]
    if before is None and patched is None:
        raise FileNotFoundError(f"no sherd PLY files found under {run_dir}")
    scale_path = _resolve_local_file(run_dir, entry.get("scale_json"))
    if scale_path is None:
        base = (patched or before)
        for cand in (
            base.with_suffix(base.suffix + ".scale.json"),
            base.with_name(base.stem + ".scale.json"),
        ):
            if cand.is_file():
                scale_path = cand
                break
    token = _safe_token(sherd_id)
    out_dir = run_dir / "visual-qa" / token
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = qa_root / "preview" / f"manifest_recon_{run_id}_{token}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    scale = _sidecar_for_side(run_dir, scale_path, run_id)
    scale_note = (
        f"scale from {scale_path.name}"
        if scale_path is not None
        else f"scale provenance not recorded locally for {run_id}"
    )
    capture = str((manifest_doc or {}).get("capture") or "")
    title = f"{sherd_id}: is the clamp patch clean?"[:70]
    created = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _rel(file_name: str) -> str:
        return os.path.relpath(out_dir / file_name, manifest_path.parent).replace(os.sep, "/")

    desc: dict[str, Any] = {
        "_token": token,
        "pair": title,
        "capture": f"recon run {run_id}" + (f" ({capture})" if capture else ""),
        "created": created,
        "manifest": str(manifest_path),
        "out_dir": str(out_dir),
        "scale_note": scale_note,
    }
    if before is not None and patched is not None and before != patched:
        desc.update({
            "frame_note": "before vs after clamp patch from the same run; side by side only",
            "resolution_floor": "browser preview (median edge {left} mm before, {right} mm after); inspect full meshes for patch seams",
            "left": {
                "src": str(before), "method": "Before clamp patch",
                "manifest_rel": _rel("preview_left.ply"), "scale": scale,
                "target_faces": target_faces,
            },
            "right": {
                "src": str(patched), "method": "After clamp patch (current)",
                "manifest_rel": _rel("preview_right.ply"), "scale": scale,
                "target_faces": target_faces,
            },
        })
    else:
        only = patched or before
        assert only is not None
        method = "After clamp patch (current)" if only == patched else "Before clamp patch"
        desc.update({
            "frame_note": "single look, no comparison - one mesh, nothing to align",
            "resolution_floor": "browser preview (median edge {single} mm); inspect the full mesh for patch seams",
            "single": {
                "src": str(only), "method": method,
                "manifest_rel": _rel("preview_single.ply"), "scale": scale,
                "target_faces": target_faces,
            },
        })
    desc_path = _write_pair_desc(qa_root, run_id, desc)
    stage_pair = qa_root / "viewer" / "stage_pair.py"
    command = [sys.executable, str(stage_pair), str(desc_path)]
    if runner is None:
        if not stage_pair.is_file():
            raise FileNotFoundError(f"stage_pair.py not found: {stage_pair}")
        raw: Any = subprocess.run(command, capture_output=True, text=True)
    else:
        raw = runner(command)
    rc, stdout, stderr = _normalise_run_result(raw)
    return {
        "schema_version": "1.0",
        "ok": rc == 0,
        "run_id": run_id,
        "sherd_id": sherd_id,
        "desc": str(desc_path),
        "manifest": str(manifest_path),
        "command": command,
        "returncode": rc,
        "stdout": _as_text(stdout) if not isinstance(stdout, str) else stdout,
        "stderr": stderr,
    }


_REMOTE_UPDATE_PY = r'''import os, stat, sys, tempfile
path, runid, verdict, note = sys.argv[1:5]
try:
    with open(path, "rb") as handle:
        data = handle.read()
except FileNotFoundError:
    sys.stderr.write("index.tsv not found: " + path + "\n")
    sys.exit(4)
lines = data.splitlines(keepends=True)
out = []
matches = 0
for line in lines:
    if line.endswith(b"\r\n"):
        body, ending = line[:-2], b"\r\n"
    elif line.endswith(b"\n") or line.endswith(b"\r"):
        body, ending = line[:-1], line[-1:]
    else:
        body, ending = line, b""
    parts = body.split(b"\t")
    if parts and parts[0].decode("utf-8", errors="surrogateescape") == runid:
        matches += 1
        if len(parts) < 4:
            sys.stderr.write("malformed index row for " + runid + "\n")
            sys.exit(5)
        parts = parts[:4] + [verdict.encode("utf-8"), note.encode("utf-8")] + parts[6:]
        body = b"\t".join(parts)
    out.append(body + ending)
if matches == 0:
    sys.stderr.write("run_id not found in index.tsv: " + runid + "\n")
    sys.exit(3)
if matches > 1:
    sys.stderr.write("duplicate run_id rows in index.tsv: " + runid + "\n")
    sys.exit(6)
new_data = b"".join(out)
directory = os.path.dirname(path) or "."
fd, tmp = tempfile.mkstemp(prefix=".index.tsv.", suffix=".tmp", dir=directory)
try:
    with os.fdopen(fd, "wb") as handle:
        handle.write(new_data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.chmod(tmp, stat.S_IMODE(os.stat(path).st_mode))
    except OSError:
        pass
    os.replace(tmp, path)
except BaseException:
    try:
        os.unlink(tmp)
    except OSError:
        pass
    raise
'''


def build_sync_script(
    run_id: str,
    verdict: str | None,
    human_note: str,
    *,
    index_path: str | None = None,
    lock_path: str | None = None,
) -> str:
    """One one-shot SSH script guarded by flock; updates only verdict and human_note."""
    run_id = config.validate_run_id(run_id)
    index_path = index_path if index_path is not None else config.INDEX_TSV
    lock_path = lock_path if lock_path is not None else config.INDEX_LOCK
    verdict_text = "" if verdict is None else str(verdict)
    if verdict_text not in _ALLOWED_VERDICTS:
        raise ValueError(f"invalid verdict {verdict_text!r}")
    note_text = sanitize_note(human_note)
    lines = [
        "#!/usr/bin/env bash",
        "# recon review --sync-index: flock-guarded in-place update of runs/index.tsv.",
        "set -euo pipefail",
        f"INDEX_PATH={shlex.quote(index_path)}",
        f"LOCK_PATH={shlex.quote(lock_path)}",
        "if [ ! -f \"$INDEX_PATH\" ]; then",
        "  echo \"index.tsv not found: $INDEX_PATH\" >&2",
        "  exit 4",
        "fi",
        "(",
        "  if command -v flock >/dev/null 2>&1; then",
        "    flock -w 30 9 || { echo \"could not lock $LOCK_PATH\" >&2; exit 75; }",
        "  fi",
        "  python3 - \"$INDEX_PATH\" " + shlex.quote(run_id) + " " + shlex.quote(verdict_text) + " " + shlex.quote(note_text) + " <<'PY'",
        _REMOTE_UPDATE_PY.rstrip("\n"),
        "PY",
        ") 9>>\"$LOCK_PATH\"",
    ]
    return normalize_script("\n".join(lines) + "\n")


def _run_sync_ssh(client: Any | None, host: str | None, script: str) -> Any:
    ssh = client or SSHClient(host=host or config.SSH_HOST)
    if hasattr(ssh, "run_sync"):
        return ssh.run_sync(script)
    if hasattr(ssh, "run"):
        raw = ssh.run(script)
        if inspect.isawaitable(raw):
            return asyncio.run(raw)
        return raw
    raise TypeError("SSH client has neither run_sync nor run")


def sync_verdict_to_index(
    run_id: str | QAReview | Mapping[str, Any],
    *,
    review: QAReview | None = None,
    verdict: str | None = None,
    human_note: str | None = None,
    client: Any | None = None,
    runner: Callable[[str], Any] | None = None,
    artifacts_root: str | Path | None = None,
    index_path: str | None = None,
    lock_path: str | None = None,
    host: str | None = None,
) -> dict[str, Any]:
    """Explicitly sync verdict + human_note to Spartan index.tsv; update local timestamp on rc 0."""
    base_review: QAReview | None = None
    if isinstance(run_id, QAReview):
        base_review = run_id
        run_id = run_id.run_id
    elif isinstance(run_id, Mapping):
        base_review = QAReview.model_validate(dict(run_id))
        run_id = str(run_id.get("run_id") or "")
    run_id = config.validate_run_id(run_id)
    if review is not None:
        current = review.model_copy(deep=True)
    elif base_review is not None:
        current = base_review.model_copy(deep=True)
    else:
        current = load_review(run_id, artifacts_root=artifacts_root)
    chosen_verdict = verdict if verdict is not None else current.verdict
    chosen_note = human_note if human_note is not None else current.human_note
    script = build_sync_script(
        run_id,
        chosen_verdict,
        chosen_note,
        index_path=index_path,
        lock_path=lock_path,
    )
    if runner is not None:
        raw = runner(script)
    else:
        raw = _run_sync_ssh(client, host, script)
    rc, stdout, stderr = _normalise_run_result(raw)
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id,
        "ok": rc == 0,
        "returncode": rc,
        "stdout": _as_text(stdout),
        "stderr": _as_text(stderr),
        "verdict": chosen_verdict or "",
        "human_note": sanitize_note(chosen_note),
        "synced_to_index_utc": None,
    }
    if rc != 0:
        result["error"] = (_as_text(stderr).strip() or f"index sync exited {rc}")
        return result
    synced_at = utc_now()
    path = review_path(run_id, artifacts_root)
    local = load_review(run_id, artifacts_root=artifacts_root)
    local.synced_to_index_utc = synced_at
    _atomic_write_json(path, local.model_dump(mode="json"))
    result["synced_to_index_utc"] = synced_at
    return result


__all__ = [
    "utc_now", "sanitize_note", "review_path", "load_review", "save_review",
    "open_run_folder", "stage_visual_qa", "build_sync_script",
    "sync_verdict_to_index",
]
