"""Explicit post-sign-off run pruning over one-shot SSH (Hard Rule 3 compliant).

Dry-run by default: reports exact reclaimable bytes and inodes without deleting anything.
With ``--apply``, refuses unless:
  1. the run is signed off (local ``qa_review.json`` ``verdict == "accept"``, Spartan
     ``runs/index.tsv`` ``verdict == "accept"``, or ``--force``),
  2. no job in ``out/records/recon_jobs.tsv`` or ``out/run_summary.json`` is active
     and both ``squeue`` and (when job IDs exist) ``sacct`` succeed (fail-closed),
  3. keeper deliverables exist and reopen cleanly (PLY headers, scale JSON, and — unless
     ``--allow-untextured`` — every sherd's OBJ, MTL, and decoded texture atlas), and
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
allow_untextured = sys.argv[8] == "1"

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

# Read run_summary.json early so we can also collect stage job IDs.
summary_path = run_dir / "out" / "run_summary.json"
summary_doc = None
summary_error = None
if not summary_path.is_file():
    summary_error = "missing out/run_summary.json"
else:
    try:
        summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(summary_doc, dict):
            summary_error = "invalid out/run_summary.json: top-level JSON is not an object"
            summary_doc = None
        elif summary_doc.get("overall_status") == "FAILED":
            summary_error = "run_summary.json overall_status is FAILED"
    except Exception as exc:
        summary_error = f"invalid out/run_summary.json: {exc}"

# Fail-closed Slurm verification (squeue + sacct when job IDs exist)
jids_set = set()
jobs_tsv = run_dir / "out" / "records" / "recon_jobs.tsv"
if jobs_tsv.is_file():
    for line in jobs_tsv.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 2 and parts[1].isdigit():
            jids_set.add(parts[1])
if isinstance(summary_doc, dict):
    stages = summary_doc.get("stages")
    if isinstance(stages, dict):
        for st_info in stages.values():
            if isinstance(st_info, dict):
                jid_val = st_info.get("job_id")
                if isinstance(jid_val, str) and jid_val.strip().isdigit():
                    jids_set.add(jid_val.strip())
                elif isinstance(jid_val, int):
                    jids_set.add(str(jid_val))

active_jobs = []
active_jobs_seen = set()
slurm_check_errors = []


def _record_active(entry: str):
    entry = entry.strip()
    if entry and entry not in active_jobs_seen:
        active_jobs_seen.add(entry)
        active_jobs.append(entry)


squeue_bin = shutil.which("squeue")
if squeue_bin is None:
    slurm_check_errors.append("squeue not found in PATH")
else:
    try:
        proc = subprocess.run(
            [squeue_bin, "-h", "--me", "-o", "%i %T %j %Z"],
            capture_output=True, text=True, timeout=20,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
            slurm_check_errors.append(f"squeue failed ({proc.returncode}): {detail}")
        else:
            run_dir_str = str(run_dir)
            for ln in proc.stdout.splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                parts = ln_s.split(None, 3)
                jid_tok = parts[0]
                jid_base = jid_tok.split("_", 1)[0].split(".", 1)[0]
                if jid_tok in jids_set or jid_base in jids_set or run_id in ln_s or run_dir_str in ln_s:
                    _record_active(ln_s)
    except Exception as exc:
        slurm_check_errors.append(f"squeue error: {exc}")

NON_TERMINAL_PREFIXES = (
    "PENDING",
    "RUNNING",
    "COMPLETING",
    "CONFIGURING",
    "RESIZING",
    "SUSPENDED",
    "REQUEUED",
    "STAGE_OUT",
)
if jids_set:
    sacct_bin = shutil.which("sacct")
    if sacct_bin is None:
        slurm_check_errors.append("sacct not found in PATH")
    else:
        try:
            proc = subprocess.run(
                [sacct_bin, "-n", "-X", "-P", "-j", ",".join(sorted(jids_set)), "-o", "JobID,State"],
                capture_output=True, text=True, timeout=20,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
                slurm_check_errors.append(f"sacct failed ({proc.returncode}): {detail}")
            else:
                for ln in proc.stdout.splitlines():
                    ln_s = ln.strip()
                    if not ln_s or "|" not in ln_s:
                        continue
                    jid_s, state_s = ln_s.split("|", 1)
                    state_up = state_s.strip().upper()
                    if any(state_up.startswith(pref) for pref in NON_TERMINAL_PREFIXES):
                        _record_active(f"{jid_s.strip()} {state_s.strip()}")
        except Exception as exc:
            slurm_check_errors.append(f"sacct error: {exc}")

# Deliverable read-back & reopen check (Hard Rule 3)
keeper_errors = []
if summary_error:
    keeper_errors.append(summary_error)

qa_path = run_dir / "out" / "qa_manifest.json"
plate_stems = set()
if not qa_path.is_file():
    keeper_errors.append("missing out/qa_manifest.json")
else:
    try:
        qa_doc = json.loads(qa_path.read_text(encoding="utf-8"))
        if isinstance(qa_doc, dict):
            for sh_info in qa_doc.get("sherds") or []:
                if isinstance(sh_info, dict) and sh_info.get("is_plate_guess") and sh_info.get("stem"):
                    plate_stems.add(str(sh_info["stem"]))
    except Exception as exc:
        keeper_errors.append(f"invalid out/qa_manifest.json: {exc}")

patched_dir = run_dir / "work" / "patched"
patched_plys = sorted(p for p in patched_dir.glob("sherd_*_patched.ply") if p.is_file() and p.stat().st_size > 0) if patched_dir.is_dir() else []
if not patched_plys:
    keeper_errors.append("no non-empty work/patched/sherd_*_patched.ply")
else:
    for ply in patched_plys:
        try:
            with ply.open("rb") as fh:
                header = fh.read(4096)
            if not header.startswith(b"ply") or b"end_header" not in header:
                keeper_errors.append(f"invalid PLY header in {ply.name}")
        except OSError as exc:
            keeper_errors.append(f"unreadable PLY {ply.name}: {exc}")
        sc = ply.with_name(ply.stem + ".scale.json")
        if not sc.is_file() or sc.stat().st_size == 0:
            keeper_errors.append(f"missing scale sidecar for {ply.name}")
        else:
            try:
                json.loads(sc.read_text(encoding="utf-8"))
            except Exception as exc:
                keeper_errors.append(f"invalid scale sidecar {sc.name}: {exc}")


def _is_within(root_dir: Path, target: Path) -> bool:
    try:
        return os.path.commonpath([str(root_dir.resolve()), str(target.resolve())]) == str(root_dir.resolve())
    except ValueError:
        return False


def _verify_image_file(img_path: Path):
    try:
        from PIL import Image  # type: ignore
    except ImportError:
        try:
            data = img_path.read_bytes()
        except OSError as exc:
            keeper_errors.append(f"unreadable texture image {img_path.name}: {exc}")
            return False
        if not data:
            keeper_errors.append(f"empty texture image {img_path.name}")
            return False
        sfx = img_path.suffix.lower()
        if sfx in (".jpg", ".jpeg"):
            if not data.startswith(b"\xff\xd8") or b"\xff\xd9" not in data[-64:]:
                keeper_errors.append(f"corrupt/truncated JPEG texture {img_path.name}")
                return False
        elif sfx == ".png":
            if not data.startswith(b"\x89PNG\r\n\x1a\n") or b"IEND" not in data[-32:]:
                keeper_errors.append(f"corrupt/truncated PNG texture {img_path.name}")
                return False
        else:
            keeper_errors.append(f"unsupported texture image format {img_path.name}")
            return False
        return True
    try:
        with Image.open(img_path) as im:
            im.load()
            w, h = im.size
            if w <= 0 or h <= 0:
                keeper_errors.append(f"zero-size texture image {img_path.name}: {w}x{h}")
                return False
    except Exception as exc:
        keeper_errors.append(f"failed decoding texture image {img_path.name}: {exc}")
        return False
    return True


verified_objs = 0
verified_mtls = 0
verified_atlases = 0
tex_dir = run_dir / "work" / "textured_sherds"
if not tex_dir.is_dir():
    if not allow_untextured:
        keeper_errors.append("missing work/textured_sherds directory (pass --allow-untextured to prune an untextured run)")
else:
    objs = sorted(p for p in tex_dir.glob("*.obj") if p.is_file() and p.stat().st_size > 0)
    mtls_present = sorted(p for p in tex_dir.glob("*.mtl") if p.is_file() and p.stat().st_size > 0)
    atlases_present = sorted(
        p for p in list(tex_dir.glob("*.jpg")) + list(tex_dir.glob("*.jpeg")) + list(tex_dir.glob("*.png"))
        if p.is_file() and p.stat().st_size > 0
    )
    if not objs:
        keeper_errors.append("work/textured_sherds has no non-empty .obj")
    if not mtls_present:
        keeper_errors.append("work/textured_sherds has no non-empty .mtl")

    # Every non-plate patched sherd stem must have matching .obj and .mtl
    for ply in patched_plys:
        stem = ply.stem
        base_stem = stem[:-8] if stem.endswith("_patched") else stem
        if base_stem in plate_stems or stem in plate_stems:
            continue
        exp_obj = tex_dir / f"{stem}.obj"
        exp_mtl = tex_dir / f"{stem}.mtl"
        if not exp_obj.is_file() or exp_obj.stat().st_size == 0:
            keeper_errors.append(f"missing textured OBJ for {stem}")
        if not exp_mtl.is_file() or exp_mtl.stat().st_size == 0:
            keeper_errors.append(f"missing textured MTL for {stem}")

    referenced_mtls = {}
    for obj in objs:
        try:
            has_v = False
            has_vt = False
            has_f = False
            obj_mtls = []
            with obj.open("r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    s = raw.strip()
                    if s.startswith("v "):
                        has_v = True
                    elif s.startswith("vt "):
                        has_vt = True
                    elif s.startswith("f "):
                        has_f = True
                    elif s.startswith("mtllib "):
                        ref = s.split(None, 1)[1].strip()
                        if ref:
                            obj_mtls.append(ref)
            ok_obj = True
            if not has_v:
                keeper_errors.append(f"textured OBJ missing vertices (v): {obj.name}")
                ok_obj = False
            if not has_vt:
                keeper_errors.append(f"textured OBJ missing UVs (vt): {obj.name}")
                ok_obj = False
            if not has_f:
                keeper_errors.append(f"textured OBJ missing faces (f): {obj.name}")
                ok_obj = False
            if not obj_mtls:
                keeper_errors.append(f"textured OBJ missing mtllib: {obj.name}")
                ok_obj = False
            for ref in obj_mtls:
                mp = tex_dir / ref
                if not _is_within(tex_dir, mp):
                    keeper_errors.append(f"textured OBJ {obj.name} mtllib escapes textured_sherds: {ref}")
                    ok_obj = False
                elif not mp.is_file() or mp.stat().st_size == 0:
                    keeper_errors.append(f"textured OBJ {obj.name} references missing/empty mtllib: {ref}")
                    ok_obj = False
                else:
                    referenced_mtls[mp.resolve()] = mp
            if ok_obj:
                verified_objs += 1
        except OSError as exc:
            keeper_errors.append(f"unreadable textured OBJ {obj.name}: {exc}")

    all_mtls_map = {p.resolve(): p for p in mtls_present}
    all_mtls_map.update(referenced_mtls)
    referenced_images = {}
    for mp in sorted(all_mtls_map.values(), key=lambda p: p.name):
        try:
            has_newmtl = False
            mtl_maps = []
            with mp.open("r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    s = raw.strip()
                    if s.startswith("newmtl "):
                        has_newmtl = True
                    elif s.startswith("map_Kd "):
                        ref = s.split(None, 1)[1].strip()
                        if ref:
                            mtl_maps.append(ref)
            ok_mtl = True
            if not has_newmtl:
                keeper_errors.append(f"textured MTL missing newmtl: {mp.name}")
                ok_mtl = False
            if not mtl_maps:
                keeper_errors.append(f"textured MTL missing map_Kd: {mp.name}")
                ok_mtl = False
            for ref in mtl_maps:
                ip = tex_dir / ref
                if not _is_within(tex_dir, ip):
                    keeper_errors.append(f"textured MTL {mp.name} map_Kd escapes textured_sherds: {ref}")
                    ok_mtl = False
                elif not ip.is_file() or ip.stat().st_size == 0:
                    keeper_errors.append(f"textured MTL {mp.name} references missing/empty map_Kd: {ref}")
                    ok_mtl = False
                else:
                    referenced_images[ip.resolve()] = ip
            if ok_mtl:
                verified_mtls += 1
        except OSError as exc:
            keeper_errors.append(f"unreadable textured MTL {mp.name}: {exc}")

    all_images_map = {p.resolve(): p for p in atlases_present}
    all_images_map.update(referenced_images)
    if not all_images_map:
        keeper_errors.append("work/textured_sherds has no non-empty .jpg/.png texture images")
    else:
        for ip in sorted(all_images_map.values(), key=lambda p: p.name):
            if _verify_image_file(ip):
                verified_atlases += 1

verified_deliverables = {
    "patched_plys": len(patched_plys),
    "textured_objs": verified_objs,
    "textured_mtls": verified_mtls,
    "textured_atlases": verified_atlases,
}

# Inventory disposable targets (stay strictly inside $RUN_DIR/work)
targets = []
reclaimable_bytes = 0
reclaimable_inodes = 0

dense_dir = run_dir / "work" / "dense"
existing_dmaps = sorted(p for p in dense_dir.glob("*.dmap") if p.is_file()) if dense_dir.is_dir() else []
dmaps = [] if keep_dense else existing_dmaps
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
keeper_seen = set()
keeper_candidates = list(keeper_rels)
if keep_dense:
    keeper_candidates += [
        "work/dense/scene_dense.ply",
        "work/dense/scene_dense_mesh.ply",
    ] + [str(p.relative_to(run_dir)).replace("\\", "/") for p in existing_dmaps]
for rel in keeper_candidates:
    if rel in keeper_seen:
        continue
    keeper_seen.add(rel)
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
    "allow_untextured": allow_untextured,
    "signoff_ok": signoff_ok,
    "signoff_source": signoff_source,
    "index_detail": index_detail,
    "active_jobs": active_jobs,
    "slurm_check_errors": slurm_check_errors,
    "keeper_errors": keeper_errors,
    "verified_deliverables": verified_deliverables,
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

if slurm_check_errors:
    report["ok"] = False
    report["error"] = "refused: Slurm verification failed (fail-closed): " + "; ".join(slurm_check_errors)
    print(json.dumps(report, indent=2))
    sys.exit(11)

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
    "allow_untextured": allow_untextured,
    "verified_deliverables": verified_deliverables,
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
    allow_untextured: bool = False,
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
        + ("1" if local_accepted else "0") + " "
        + ("1" if allow_untextured else "0")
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
    allow_untextured: bool = False,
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
        allow_untextured=allow_untextured,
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
    if result.get("slurm_check_errors"):
        lines.append(f"  slurm check errors: {'; '.join(result['slurm_check_errors'])}")
    if result.get("active_jobs"):
        lines.append(f"  active jobs: {', '.join(result['active_jobs'])}")
    if result.get("keeper_errors"):
        lines.append(f"  keeper errors: {'; '.join(result['keeper_errors'])}")
    vd = result.get("verified_deliverables")
    if isinstance(vd, Mapping):
        lines.append(
            "  verified deliverables: "
            f"{vd.get('patched_plys', 0)} ply, "
            f"{vd.get('textured_objs', 0)} obj, "
            f"{vd.get('textured_mtls', 0)} mtl, "
            f"{vd.get('textured_atlases', 0)} atlas"
        )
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
