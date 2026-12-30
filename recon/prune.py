"""Explicit post-sign-off run pruning over one-shot SSH (Hard Rule 3 compliant).

Dry-run by default: reports exact reclaimable bytes and inodes without deleting anything.
With ``--apply``, refuses unless:
  1. the run is signed off (local ``qa_review.json`` ``verdict == "accept"``, Spartan
     ``runs/index.tsv`` ``verdict == "accept"``, or ``--force``),
  2. no job in ``out/records/recon_jobs.tsv`` is active in ``squeue``,
  3. keeper deliverables exist and read back cleanly, and
  4. ``out/records/prune_index.json`` has been written atomically and read back from disk.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import Any, Callable, Mapping

from . import config
from .fetch import _as_text, _normalise_run_result
from .ssh import build_ssh_command, normalize_script

# Whitelisted paths relative to $RUN_DIR. Everything else is strictly preserved.
DISPOSABLE_REL_PATHS: tuple[str, ...] = (
    "work/dense/images",
    "work/dense/masks",
    "work/masks",
    "work/texture_cpu_work",
    "work/sherd_texture_work",
    "work/texture_mm_final/refined_textured_source.obj",
    "work/database.db",
)

DISPOSABLE_DENSE_RELS: tuple[str, ...] = (
    "work/dense/scene_dense.ply",
    "work/dense/scene_dense_mesh.ply",
)

KEEPER_REL_PATHS: tuple[str, ...] = (
    "out",
    "work/patched",
    "work/textured_sherds",
    "work/split_sherds_mm",
    "work/mesh_mm",
    "work/dense/sparse",
    "work/dense/scene_refined_mesh.ply",
    "run.json",
    "logs",
    "keep",
    "scripts",
)

_REMOTE_PRUNE_PY = r'''import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

run_id = sys.argv[1]
runs_dir = Path(sys.argv[2])
index_path = Path(sys.argv[3])
apply_mode = sys.argv[4] == "1"
force_mode = sys.argv[5] == "1"
keep_dense = sys.argv[6] == "1"
local_accepted = sys.argv[7] == "1"

disposable_rels = [
    "work/dense/images",
    "work/dense/masks",
    "work/masks",
    "work/texture_cpu_work",
    "work/sherd_texture_work",
    "work/texture_mm_final/refined_textured_source.obj",
    "work/database.db",
]
if not keep_dense:
    disposable_rels += [
        "work/dense/scene_dense.ply",
        "work/dense/scene_dense_mesh.ply",
    ]

keeper_rels = [
    "out",
    "work/patched",
    "work/textured_sherds",
    "work/split_sherds_mm",
    "work/mesh_mm",
    "work/dense/sparse",
    "work/dense/scene_refined_mesh.ply",
    "run.json",
    "logs",
    "keep",
    "scripts",
]

run_dir = (runs_dir / run_id).resolve()
if not run_dir.is_dir():
    print(json.dumps({"ok": False, "error": f"run not found: {run_dir}", "applied": False}))
    sys.exit(4)

work_root = (run_dir / "work").resolve()


def path_stats(p: Path):
    if not p.exists() and not p.is_symlink():
        return None
    if p.is_symlink() or p.is_file():
        try:
            st = os.lstat(p)
            return int(st.st_size), 1
        except OSError:
            return 0, 1
    total_b = 0
    total_n = 0
    for root, dirs, files in os.walk(p, followlinks=False):
        total_n += 1
        for name in files:
            fp = os.path.join(root, name)
            try:
                st = os.lstat(fp)
                total_b += int(st.st_size)
                total_n += 1
            except OSError:
                pass
        for name in dirs:
            dp = os.path.join(root, name)
            if os.path.islink(dp):
                try:
                    st = os.lstat(dp)
                    total_b += int(st.st_size)
                    total_n += 1
                except OSError:
                    pass
    return total_b, total_n


def check_index_accepted():
    if not index_path.is_file():
        return False, "index.tsv missing"
    try:
        for line in index_path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split("\t")
            if parts and parts[0] == run_id:
                verdict = parts[4].strip() if len(parts) > 4 else ""
                return verdict == "accept", f"index.tsv verdict={verdict!r}"
    except OSError as exc:
        return False, f"index.tsv unreadable: {exc}"
    return False, "run_id not in index.tsv"


index_accepted, index_detail = check_index_accepted()
signoff_ok = bool(local_accepted or index_accepted or force_mode)
signoff_source = (
    "local qa_review.json" if local_accepted
    else "Spartan index.tsv" if index_accepted
    else "--force" if force_mode
    else "none"
)

# Active job check
active_jobs = []
jobs_tsv = run_dir / "out" / "records" / "recon_jobs.tsv"
if jobs_tsv.is_file():
    jids = []
    for line in jobs_tsv.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 2 and parts[1].isdigit():
            jids.append(parts[1])
    if jids:
        try:
            proc = subprocess.run(
                ["squeue", "-h", "-j", ",".join(jids), "-o", "%i %T"],
                capture_output=True, text=True, timeout=20,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                active_jobs = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        except Exception:
            pass

# Deliverable read-back check (Hard Rule 3)
keeper_errors = []
summary_path = run_dir / "out" / "run_summary.json"
qa_path = run_dir / "out" / "qa_manifest.json"
if not summary_path.is_file():
    keeper_errors.append("missing out/run_summary.json")
else:
    try:
        sdoc = json.loads(summary_path.read_text(encoding="utf-8"))
        if sdoc.get("overall_status") == "FAILED":
            keeper_errors.append("run_summary.json overall_status is FAILED")
    except Exception as exc:
        keeper_errors.append(f"invalid out/run_summary.json: {exc}")

if not qa_path.is_file():
    keeper_errors.append("missing out/qa_manifest.json")
else:
    try:
        json.loads(qa_path.read_text(encoding="utf-8"))
    except Exception as exc:
        keeper_errors.append(f"invalid out/qa_manifest.json: {exc}")

patched_dir = run_dir / "work" / "patched"
patched_plys = sorted(p for p in patched_dir.glob("sherd_*_patched.ply") if p.is_file() and p.stat().st_size > 0) if patched_dir.is_dir() else []
if not patched_plys:
    keeper_errors.append("no non-empty work/patched/sherd_*_patched.ply")
else:
    for ply in patched_plys:
        sc = ply.with_name(ply.stem + ".scale.json")
        if not sc.is_file() or sc.stat().st_size == 0:
            keeper_errors.append(f"missing scale sidecar for {ply.name}")

tex_dir = run_dir / "work" / "textured_sherds"
if tex_dir.is_dir():
    objs = sorted(p for p in tex_dir.glob("*.obj") if p.is_file() and p.stat().st_size > 0)
    mtls = sorted(p for p in tex_dir.glob("*.mtl") if p.is_file() and p.stat().st_size > 0)
    atlases = sorted(p for p in tex_dir.glob("atlas_*.jpg") if p.is_file() and p.stat().st_size > 0)
    if not objs:
        keeper_errors.append("work/textured_sherds exists but has no non-empty .obj")
    if not mtls:
        keeper_errors.append("work/textured_sherds exists but has no non-empty .mtl")
    if not atlases:
        keeper_errors.append("work/textured_sherds exists but has no non-empty atlas_*.jpg")

# Inventory disposable targets (stay strictly inside $RUN_DIR/work)
targets = []
reclaimable_bytes = 0
reclaimable_inodes = 0

dense_dir = run_dir / "work" / "dense"
dmaps = sorted(p for p in dense_dir.glob("*.dmap") if p.is_file()) if dense_dir.is_dir() else []
all_rel_candidates = list(disposable_rels) + [str(p.relative_to(run_dir)).replace("\\", "/") for p in dmaps]
seen_rel = set()
for rel in all_rel_candidates:
    if rel in seen_rel:
        continue
    seen_rel.add(rel)
    p = run_dir / rel
    st = path_stats(p)
    if st is None:
        continue
    try:
        resolved_parent = p.parent.resolve()
        if os.path.commonpath([str(work_root), str(resolved_parent)]) != str(work_root):
            continue
    except ValueError:
        continue
    b, n = st
    targets.append({"rel_path": rel, "bytes": b, "inodes": n})
    reclaimable_bytes += b
    reclaimable_inodes += n

keepers = []
for rel in keeper_rels:
    p = run_dir / rel
    st = path_stats(p)
    if st is not None:
        keepers.append({"rel_path": rel, "bytes": st[0], "inodes": st[1]})

before_st = path_stats(run_dir) or (0, 0)
report = {
    "schema_version": "1.0",
    "run_id": run_id,
    "run_dir": str(run_dir),
    "applied": False,
    "keep_dense": keep_dense,
    "signoff_ok": signoff_ok,
    "signoff_source": signoff_source,
    "index_detail": index_detail,
    "active_jobs": active_jobs,
    "keeper_errors": keeper_errors,
    "before_bytes": before_st[0],
    "before_inodes": before_st[1],
    "reclaimable_bytes": reclaimable_bytes,
    "reclaimable_inodes": reclaimable_inodes,
    "targets": targets,
    "keepers": keepers,
}

if not apply_mode:
    report["ok"] = True
    print(json.dumps(report, indent=2))
    sys.exit(0)

if not signoff_ok:
    report["ok"] = False
    report["error"] = "refused: run is not signed off (need verdict=='accept' in qa_review.json or index.tsv, or pass --force)"
    print(json.dumps(report, indent=2))
    sys.exit(10)

if active_jobs:
    report["ok"] = False
    report["error"] = "refused: active Slurm job(s) found for run: " + ", ".join(active_jobs)
    print(json.dumps(report, indent=2))
    sys.exit(11)

if keeper_errors:
    report["ok"] = False
    report["error"] = "refused: keeper deliverable verification failed: " + "; ".join(keeper_errors)
    print(json.dumps(report, indent=2))
    sys.exit(12)

# Hard Rule 3: write prune_index.json atomically and read it back BEFORE deleting anything.
records_dir = run_dir / "out" / "records"
records_dir.mkdir(parents=True, exist_ok=True)
prune_index_path = records_dir / "prune_index.json"
record = {
    "schema_version": "1.0",
    "run_id": run_id,
    "pruned_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "signoff_source": signoff_source,
    "keep_dense": keep_dense,
    "removed_targets": targets,
    "kept_paths": keepers,
    "planned_reclaim_bytes": reclaimable_bytes,
    "planned_reclaim_inodes": reclaimable_inodes,
}
fd, tmp_name = tempfile.mkstemp(prefix=".prune_index.", suffix=".tmp", dir=str(records_dir))
try:
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_name, prune_index_path)
except BaseException:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise

# Read back and verify record before any deletion.
readback = json.loads(prune_index_path.read_text(encoding="utf-8"))
if readback.get("run_id") != run_id or len(readback.get("removed_targets", [])) != len(targets):
    report["ok"] = False
    report["error"] = "refused: prune_index.json read-back verification failed"
    print(json.dumps(report, indent=2))
    sys.exit(13)

freed_bytes = 0
freed_inodes = 0
removed = []
errors = []
for item in targets:
    rel = item["rel_path"]
    p = run_dir / rel
    try:
        # Refuse anything outside $RUN_DIR/work.
        if os.path.commonpath([str(work_root), str(p.parent.resolve())]) != str(work_root):
            errors.append(f"refused outside work/: {rel}")
            continue
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
        else:
            continue
        freed_bytes += item["bytes"]
        freed_inodes += item["inodes"]
        removed.append(rel)
    except OSError as exc:
        errors.append(f"{rel}: {exc}")

after_st = path_stats(run_dir) or (0, 0)
report.update({
    "ok": not errors,
    "applied": True,
    "prune_index": str(prune_index_path),
    "freed_bytes": freed_bytes,
    "freed_inodes": freed_inodes,
    "removed": removed,
    "errors": errors,
    "after_bytes": after_st[0],
    "after_inodes": after_st[1],
})
print(json.dumps(report, indent=2))
sys.exit(0 if not errors else 14)
'''


def check_local_signoff(run_id: str, artifacts_root: str | Path | None = None) -> bool:
    """Return True if local artifacts/recon/<run_id>/qa_review.json has verdict == 'accept'."""
    run_id = config.validate_run_id(run_id)
    root = Path(artifacts_root) if artifacts_root is not None else config.LOCAL_ARTIFACTS_ROOT
    review_file = root / run_id / "qa_review.json"
    if not review_file.is_file():
        return False
    try:
        doc = json.loads(review_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("verdict") == "accept"


def build_prune_script(
    run_id: str,
    *,
    apply: bool = False,
    force: bool = False,
    keep_dense: bool = False,
    local_accepted: bool = False,
    runs_dir: str | None = None,
    index_path: str | None = None,
) -> str:
    """Build one one-shot SSH script that dry-runs or safely prunes one run."""
    run_id = config.validate_run_id(run_id)
    rdir = runs_dir if runs_dir is not None else config.RUNS_DIR
    ipath = index_path if index_path is not None else config.INDEX_TSV
    lines = [
        "#!/usr/bin/env bash",
        "# recon prune - Hard Rule 3 guarded post-sign-off cleanup.",
        "set -euo pipefail",
        "python3 - "
        + shlex.quote(run_id) + " "
        + shlex.quote(rdir) + " "
        + shlex.quote(ipath) + " "
        + ("1" if apply else "0") + " "
        + ("1" if force else "0") + " "
        + ("1" if keep_dense else "0") + " "
        + ("1" if local_accepted else "0")
        + " <<'PY'",
        _REMOTE_PRUNE_PY.rstrip("\n"),
        "PY",
    ]
    return normalize_script("\n".join(lines) + "\n")


def _default_runner(script: str, *, host: str | None = None, timeout_s: float = 120.0) -> Any:
    return subprocess.run(
        build_ssh_command(host or config.SSH_HOST),
        input=script.encode("utf-8"),
        capture_output=True,
        timeout=timeout_s,
    )


def prune_run(
    run_id: str,
    *,
    apply: bool = False,
    force: bool = False,
    keep_dense: bool = False,
    runner: Callable[[str], Any] | None = None,
    artifacts_root: str | Path | None = None,
    runs_dir: str | None = None,
    index_path: str | None = None,
    host: str | None = None,
) -> dict[str, Any]:
    """Dry-run (default) or safely prune disposable intermediates for one Spartan run."""
    run_id = config.validate_run_id(run_id)
    local_accepted = check_local_signoff(run_id, artifacts_root=artifacts_root)
    script = build_prune_script(
        run_id,
        apply=apply,
        force=force,
        keep_dense=keep_dense,
        local_accepted=local_accepted,
        runs_dir=runs_dir,
        index_path=index_path,
    )
    raw = (runner or (lambda s: _default_runner(s, host=host)))(script)
    rc, stdout, stderr = _normalise_run_result(raw)
    text = _as_text(stdout).strip()
    try:
        doc = json.loads(text) if text else {}
    except ValueError:
        doc = {
            "schema_version": "1.0",
            "run_id": run_id,
            "ok": False,
            "applied": False,
            "error": (_as_text(stderr).strip() or text or f"prune script exited {rc}"),
        }
    doc["returncode"] = rc
    if rc != 0:
        doc["ok"] = False
        if not doc.get("error"):
            doc["error"] = _as_text(stderr).strip() or f"prune exited {rc}"
    return doc


def _fmt_bytes(n: int | float) -> str:
    val = float(n or 0)
    if val >= 1024 ** 3:
        return f"{val / (1024 ** 3):.2f} GB"
    if val >= 1024 ** 2:
        return f"{val / (1024 ** 2):.1f} MB"
    if val >= 1024:
        return f"{val / 1024:.1f} KB"
    return f"{int(val)} B"


def format_prune_report(result: Mapping[str, Any]) -> str:
    mode = "APPLIED" if result.get("applied") else "DRY-RUN"
    rid = result.get("run_id", "")
    lines = [
        f"recon prune ({mode}) - {rid}",
        f"  sign-off: {'OK' if result.get('signoff_ok') else 'MISSING'} ({result.get('signoff_source', 'none')})",
    ]
    if result.get("active_jobs"):
        lines.append(f"  active jobs: {', '.join(result['active_jobs'])}")
    if result.get("keeper_errors"):
        lines.append(f"  keeper errors: {'; '.join(result['keeper_errors'])}")
    if result.get("error"):
        lines.append(f"  ERROR: {result['error']}")
    lines.append(
        f"  size before: {_fmt_bytes(result.get('before_bytes', 0))} ({result.get('before_inodes', 0)} inodes)"
    )
    if result.get("applied"):
        lines.append(
            f"  freed: {_fmt_bytes(result.get('freed_bytes', 0))} ({result.get('freed_inodes', 0)} inodes)"
        )
        lines.append(
            f"  size after: {_fmt_bytes(result.get('after_bytes', 0))} ({result.get('after_inodes', 0)} inodes)"
        )
        if result.get("prune_index"):
            lines.append(f"  record: {result['prune_index']}")
    else:
        lines.append(
            f"  reclaimable: {_fmt_bytes(result.get('reclaimable_bytes', 0))} "
            f"({result.get('reclaimable_inodes', 0)} inodes) across {len(result.get('targets') or [])} target(s)"
        )
    for t in result.get("targets") or []:
        lines.append(f"    - {t.get('rel_path')}: {_fmt_bytes(t.get('bytes', 0))}, {t.get('inodes', 0)} inodes")
    return "\n".join(lines)


__all__ = [
    "DISPOSABLE_REL_PATHS",
    "DISPOSABLE_DENSE_RELS",
    "KEEPER_REL_PATHS",
    "check_local_signoff",
    "build_prune_script",
    "prune_run",
    "format_prune_report",
]
