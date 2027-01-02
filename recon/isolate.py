"""Reusable supplement step: isolate one moved/winged sherd and rematch.

Provides:
- Pure-Python helpers (locally unit-testable):
    * validate_sherd_id
    * trimmed_umeyama_similarity
    * detect_suspected_wing_mismatch
- Laptop-side orchestration (zero Spartan daemons):
    * IsolatePlan
    * build_isolate_plan (offline; zero SSH)
    * format_isolate_plan
    * submit_isolate_plan (one-shot SSH via new_run.sh + afterok dependency)
- Spartan-side worker entrypoint:
    * python -m recon.isolate --worker --parent-run <dir> --sherd <sherd_id> --stage {sfm,mvs_post,all}
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import sqlite3
import struct
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, Field

from . import config
from .schemas import SCHEMA_VERSION

SHERD_ID_RE = re.compile(r"^sherd_[0-9]+$")
FRAME_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
PARTITION_CHOICES = ("auto", "gpu-a100-mig", "gpu-a100", "gpu-a100-short")

NEW_RUN_SH_REMOTE = "/data/gpfs/projects/punim2657/agent/pr-workspace/scripts/new_run.sh"
CUDA_LIB_REMOTE = "/apps/easybuild-2022/easybuild/software/Core/CUDA/12.8.0/targets/x86_64-linux/lib"
SFM_DIR_REMOTE = "/data/gpfs/projects/punim2657/tools/sfm-4.2.1"
OPENMVS_BIN_REMOTE = "/data/gpfs/projects/punim2657/tools/openmvs-2.4.0-colmap4.2.1/bin/OpenMVS"
OPENMVS_CPU_BIN_REMOTE = "/data/gpfs/projects/punim2657/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin"
PIPELINE_PY_REMOTE = "/data/gpfs/projects/punim2657/Photogrammetry/envs/pipeline/bin/python"
PHOTOGRAMMETRY_REMOTE = "/data/gpfs/projects/punim2657/Photogrammetry"

LOCKED_TEXTURE_FLAGS = [
    "--empty-color", "16711935",
    "--ignore-mask-label", "0",
    "--global-seam-leveling", "0",
    "--local-seam-leveling", "0",
    "--decimate", "1",
    "--close-holes", "0",
    "--max-threads", "8",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_sherd_id(sherd_id: str) -> str:
    cleaned = str(sherd_id or "").strip()
    if not SHERD_ID_RE.match(cleaned):
        raise ValueError(f"invalid sherd_id {sherd_id!r}; expected e.g. 'sherd_02'")
    return cleaned


def _clean_frame_list(frames: Sequence[str] | str | None) -> list[str]:
    if not frames:
        return []
    raw_items: list[str]
    if isinstance(frames, str):
        raw_items = [tok.strip() for tok in frames.replace(";", ",").split(",")]
    else:
        raw_items = []
        for item in frames:
            for tok in str(item).replace(";", ",").split(","):
                raw_items.append(tok.strip())
    out: list[str] = []
    seen: set[str] = set()
    for name in raw_items:
        if not name:
            continue
        if not FRAME_NAME_RE.match(name) or ".." in name:
            raise ValueError(f"invalid frame name {name!r}")
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


# --------------------------------------------------------------------------- pure math & QA detection
def detect_suspected_wing_mismatch(
    sherd_stats: dict[str, Any] | None,
    patch_data: dict[str, Any] | None = None,
    *,
    before_stats: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Flag a non-plate sherd whose failure signature matches a moved-sherd wing fusion."""
    st = sherd_stats if isinstance(sherd_stats, dict) else {}
    pd = patch_data if isinstance(patch_data, dict) else {}
    watertight_after = bool(st.get("watertight", st.get("watertight_after", False)))
    if watertight_after:
        return False, None
    # A sherd that was already watertight before patching cannot be a wing mismatch
    # from capture/MVS; any post-patch non-manifold/open edges are patcher artifacts.
    if isinstance(before_stats, dict) and bool(before_stats.get("watertight", False)):
        return False, None
    nm = int(st.get("non_manifold_edges", 0) or 0)
    bnd = int(st.get("boundary_edges", 0) or 0)
    n_failed = int(pd.get("n_failed", pd.get("failed_defects", 0)) or 0)
    n_rolled = int(pd.get("n_rolled_back", 0) or 0)
    reasons: list[str] = []
    if nm >= 20:
        reasons.append(f"non_manifold_edges={nm}")
    if bnd >= 100:
        reasons.append(f"boundary_edges={bnd}")
    if n_failed >= 1 and n_rolled >= 1:
        reasons.append(f"failed={n_failed},rolled_back={n_rolled}")
    if reasons:
        return True, "; ".join(reasons)
    return False, None


def _umeyama_raw(src: Any, dst: Any) -> tuple[float, Any, Any]:
    import numpy as np  # noqa: PLC0415

    src = np.asarray(src, dtype=np.float64).reshape((-1, 3))
    dst = np.asarray(dst, dtype=np.float64).reshape((-1, 3))
    if len(src) < 3 or len(src) != len(dst):
        raise ValueError(f"Umeyama requires >=3 matched 3D points, got {len(src)} vs {len(dst)}")
    mu_x = src.mean(axis=0)
    mu_y = dst.mean(axis=0)
    xc = src - mu_x
    yc = dst - mu_y
    cov = (yc.T @ xc) / float(len(src))
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if float(np.linalg.det(U) * np.linalg.det(Vt)) < 0.0:
        d[2] = -1.0
    R = U @ np.diag(d) @ Vt
    var_x = float((xc * xc).sum() / float(len(src)))
    if var_x <= 1e-18:
        raise ValueError("degenerate source point cloud (zero variance)")
    s = float(np.sum(S * d) / var_x)
    t = mu_y - s * (R @ mu_x)
    return s, R, t


def trimmed_umeyama_similarity(
    src: Any,
    dst: Any,
    *,
    max_iters: int = 4,
    min_inlier_frac: float = 0.60,
    floor_mm: float = 15.0,
) -> dict[str, Any]:
    """Closed-form Umeyama similarity transform with iterative outlier trimming.

    Maps dst ~ s * (R @ src) + t.
    """
    import numpy as np  # noqa: PLC0415

    src_arr = np.asarray(src, dtype=np.float64).reshape((-1, 3))
    dst_arr = np.asarray(dst, dtype=np.float64).reshape((-1, 3))
    n_total = len(src_arr)
    if n_total < 3 or n_total != len(dst_arr):
        raise ValueError(f"trimmed_umeyama requires >=3 matched points, got {n_total} vs {len(dst_arr)}")

    s, R, t = _umeyama_raw(src_arr, dst_arr)
    raw_err = np.linalg.norm((s * (src_arr @ R.T)) + t - dst_arr, axis=1)
    raw_rms = float(np.sqrt(np.mean(raw_err ** 2)))

    inliers = np.ones(n_total, dtype=bool)
    min_keep = max(3, int(math.ceil(float(min_inlier_frac) * n_total)))
    for _ in range(int(max_iters)):
        pred = (s * (src_arr @ R.T)) + t
        err = np.linalg.norm(pred - dst_arr, axis=1)
        med = float(np.median(err[inliers]))
        thr = max(2.0 * med, float(floor_mm))
        cand = err <= thr
        if int(cand.sum()) < min_keep:
            order = np.argsort(err)
            cand = np.zeros(n_total, dtype=bool)
            cand[order[:min_keep]] = True
        if np.array_equal(cand, inliers):
            break
        inliers = cand
        s, R, t = _umeyama_raw(src_arr[inliers], dst_arr[inliers])

    si = src_arr[inliers]
    di = dst_arr[inliers]
    err_in = np.linalg.norm((s * (si @ R.T)) + t - di, axis=1)

    iqr_pct = 0.0
    if len(si) >= 4:
        rng = np.random.default_rng(42)
        sample_n = min(2000, len(si) * 10)
        ia = rng.integers(0, len(si), size=sample_n)
        ib = rng.integers(0, len(si), size=sample_n)
        ds = np.linalg.norm(si[ia] - si[ib], axis=1)
        dd_ = np.linalg.norm(di[ia] - di[ib], axis=1)
        good = ds > np.percentile(ds, 25)
        if np.any(good):
            ratios = dd_[good] / ds[good]
            med_r = float(np.median(ratios))
            if med_r > 1e-12:
                iqr_pct = float((np.percentile(ratios, 75) - np.percentile(ratios, 25)) / med_r * 100.0)

    return {
        "s": float(s),
        "R": R.tolist(),
        "t": t.tolist(),
        "n_total": int(n_total),
        "n_inliers": int(inliers.sum()),
        "raw_rms_mm": raw_rms,
        "trimmed_rms_mm": float(np.sqrt(np.mean(err_in ** 2))),
        "trimmed_median_mm": float(np.median(err_in)),
        "trimmed_p95_mm": float(np.percentile(err_in, 95)),
        "trimmed_max_mm": float(np.max(err_in)),
        "baseline_scale_iqr_pct": iqr_pct,
    }


# --------------------------------------------------------------------------- planning / dry-run / submit
class IsolatePlan(BaseModel):
    schema_version: str = SCHEMA_VERSION
    parent_run_id: str
    sherd_id: str
    tag: str
    ticket: str
    partition: str
    swap_into_parent: bool = True
    exclude_frames: list[str] = Field(default_factory=list)
    rotated_frames: list[str] = Field(default_factory=list)
    stage_a_script: str
    stage_b_script: str
    new_run_command: str
    notes: list[str] = Field(default_factory=list)


def _gpu_sbatch_lines(partition: str) -> tuple[str, list[str]]:
    chosen = "gpu-a100-mig" if partition == "auto" else partition
    if chosen == "gpu-a100-mig":
        return chosen, [
            "#SBATCH --partition=gpu-a100-mig",
            "#SBATCH --gres=gpu:1g.10gb:1",
            "#SBATCH --cpus-per-task=8",
            "#SBATCH --mem=160G",
            "#SBATCH --time=02:00:00",
        ]
    if chosen == "gpu-a100-short":
        return chosen, [
            "#SBATCH --partition=gpu-a100-short",
            "#SBATCH --gres=gpu:A100:1",
            "#SBATCH --cpus-per-task=8",
            "#SBATCH --mem=160G",
            "#SBATCH --time=03:00:00",
        ]
    return "gpu-a100", [
        "#SBATCH --partition=gpu-a100",
        "#SBATCH --gres=gpu:A100:1",
        "#SBATCH --cpus-per-task=16",
        "#SBATCH --mem=160G",
        "#SBATCH --time=04:00:00",
    ]


def build_isolate_plan(
    run_id: str,
    sherd_id: str,
    *,
    exclude_frames: Sequence[str] | str | None = None,
    rotated_frames: Sequence[str] | str | None = None,
    swap_into_parent: bool = True,
    partition: str = "auto",
    ticket: str | None = None,
    tag: str | None = None,
) -> IsolatePlan:
    """Build an offline 2-stage Spartan plan for isolating and rematching one sherd."""
    rid = config.validate_run_id(run_id)
    sid = validate_sherd_id(sherd_id)
    part = str(partition or "auto").strip().lower()
    if part not in PARTITION_CHOICES:
        raise ValueError(f"invalid partition {partition!r}; choose one of {PARTITION_CHOICES}")
    excludes = _clean_frame_list(exclude_frames)
    rotated = _clean_frame_list(rotated_frames)
    tag_clean = (tag or f"isolate-{sid.replace('_', '')}").strip()
    if not re.match(r"^[A-Za-z0-9._-]+$", tag_clean):
        raise ValueError(f"invalid tag {tag_clean!r}")
    ticket_val = (ticket or f"maintenance/isolate-{rid}-{sid}").strip()
    parent_dir = f"{PHOTOGRAMMETRY_REMOTE}/runs/{rid}"
    chosen_part, gpu_lines = _gpu_sbatch_lines(part)

    worker_args_common = [
        "--worker",
        "--parent-run", parent_dir,
        "--sherd", sid,
    ]
    if excludes:
        worker_args_common += ["--exclude", ",".join(excludes)]
    if rotated:
        worker_args_common += ["--rotated", ",".join(rotated)]

    stage_a_cmd = shlex.join([PIPELINE_PY_REMOTE, "-m", "recon.isolate", *worker_args_common, "--stage", "sfm"])
    stage_b_args = [*worker_args_common, "--stage", "mvs_post"]
    if swap_into_parent:
        stage_b_args.append("--swap-into-parent")
    stage_b_cmd = shlex.join([PIPELINE_PY_REMOTE, "-m", "recon.isolate", *stage_b_args])

    stage_a_script = "\n".join([
        "#!/bin/bash",
        f"#SBATCH --job-name=iso-{sid}-sfm",
        "#SBATCH --account=punim2657",
        "#SBATCH --partition=sapphire",
        "#SBATCH --cpus-per-task=16",
        "#SBATCH --mem=64G",
        "#SBATCH --time=01:00:00",
        "",
        "set -euo pipefail",
        ': "${RUN_DIR:?RUN_DIR must be exported by new_run.sh}"',
        f'PHOTOGRAMMETRY="{PHOTOGRAMMETRY_REMOTE}"',
        f'SFM_DIR="{SFM_DIR_REMOTE}"',
        f'CUDA_LIB="{CUDA_LIB_REMOTE}"',
        f'PIPELINE_PY="{PIPELINE_PY_REMOTE}"',
        "export PYTHONNOUSERSITE=1",
        'export COLMAP_TOOLS="$SFM_DIR"',
        'export PATH="$SFM_DIR/bin:$PATH"',
        'export PYTHON="$PIPELINE_PY"',
        'export LD_LIBRARY_PATH="$SFM_DIR/lib:$SFM_DIR/lib64:$CUDA_LIB:${LD_LIBRARY_PATH:-}"',
        'export PYTHONPATH="$PHOTOGRAMMETRY${PYTHONPATH:+:$PYTHONPATH}"',
        'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"',
        "",
        'echo "Starting recon isolate Stage A (masks+SfM+undistort) in $RUN_DIR"',
        stage_a_cmd,
        "",
    ])

    stage_b_script = "\n".join([
        "#!/bin/bash",
        f"#SBATCH --job-name=iso-{sid}-mvs",
        "#SBATCH --account=punim2657",
        *gpu_lines,
        "",
        "set -euo pipefail",
        ': "${RUN_DIR:?RUN_DIR must be exported by submit_isolate_plan}"',
        f'PHOTOGRAMMETRY="{PHOTOGRAMMETRY_REMOTE}"',
        f'SFM_DIR="{SFM_DIR_REMOTE}"',
        f'CUDA_LIB="{CUDA_LIB_REMOTE}"',
        f'PIPELINE_PY="{PIPELINE_PY_REMOTE}"',
        "export PYTHONNOUSERSITE=1",
        'export COLMAP_TOOLS="$SFM_DIR"',
        'export PATH="$SFM_DIR/bin:$PATH"',
        'export PYTHON="$PIPELINE_PY"',
        'export LD_LIBRARY_PATH="$SFM_DIR/lib:$SFM_DIR/lib64:$CUDA_LIB:${LD_LIBRARY_PATH:-}"',
        'export PYTHONPATH="$PHOTOGRAMMETRY${PYTHONPATH:+:$PYTHONPATH}"',
        'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"',
        "",
        'echo "Starting recon isolate Stage B (MVS+Refine+TrimUmeyama+Texture+Split+Patch) in $RUN_DIR"',
        stage_b_cmd,
        "",
    ])

    new_run_cmd = shlex.join([
        NEW_RUN_SH_REMOTE,
        PHOTOGRAMMETRY_REMOTE,
        PHOTOGRAMMETRY_REMOTE,
        "HEAD",
        tag_clean,
        "<stage_a.sbatch>",
        f"parent_run={rid}",
        f"sherd={sid}",
        f"ticket={ticket_val}",
    ])
    notes = [
        f"Stage A runs on sapphire (16 CPUs, 64G) with COLMAP_TOOLS={SFM_DIR_REMOTE}.",
        f"Stage B runs on {chosen_part} with afterok dependency; RefineMesh auto-switches to CPU (--cuda-device -2) when GPU VRAM < 16 GB.",
        "Swap-into-parent backs up original files under work/pre_isolate_backup/ and only runs if the isolated sherd is watertight with 0 non-manifold edges, 0 duplicate faces, and patch_rc=0."
        if swap_into_parent else "Swap-into-parent disabled (--no-swap); output stays in its own run directory.",
    ]
    return IsolatePlan(
        parent_run_id=rid,
        sherd_id=sid,
        tag=tag_clean,
        ticket=ticket_val,
        partition=chosen_part,
        swap_into_parent=bool(swap_into_parent),
        exclude_frames=excludes,
        rotated_frames=rotated,
        stage_a_script=stage_a_script,
        stage_b_script=stage_b_script,
        new_run_command=new_run_cmd,
        notes=notes,
    )


def format_isolate_plan(plan: IsolatePlan) -> str:
    lines = [
        f"recon isolate - {plan.parent_run_id} / {plan.sherd_id}",
        f"tag: {plan.tag}   partition(B): {plan.partition}   swap: {plan.swap_into_parent}",
        f"ticket: {plan.ticket}",
    ]
    if plan.exclude_frames:
        lines.append(f"exclude frames: {', '.join(plan.exclude_frames)}")
    if plan.rotated_frames:
        lines.append(f"rotated frames: {', '.join(plan.rotated_frames)}")
    else:
        lines.append("rotated frames: auto-detect (EXIF gap >15s / overhang >1.35x)")
    lines.append("notes:")
    for n in plan.notes:
        lines.append(f"  - {n}")
    lines.append("")
    lines.append("new_run.sh:")
    lines.append(f"  {plan.new_run_command}")
    return "\n".join(lines)


def submit_isolate_plan(plan: IsolatePlan, *, client: Any | None = None) -> dict[str, Any]:
    """Submit Stage A via new_run.sh and chain Stage B with afterok in one SSH call."""
    from .ssh import SSHClient  # noqa: PLC0415

    ssh = client if client is not None else SSHClient()
    marker_a = "__RECON_ISO_A_EOF__"
    marker_b = "__RECON_ISO_B_EOF__"
    script = "\n".join([
        "set -euo pipefail",
        'TMPDIR_ISO=$(mktemp -d /tmp/recon-iso.XXXXXX)',
        'trap \'rm -rf "$TMPDIR_ISO"\' EXIT',
        f"cat << '{marker_a}' > \"$TMPDIR_ISO/stage_a.sbatch\"",
        plan.stage_a_script.rstrip("\n"),
        marker_a,
        f"cat << '{marker_b}' > \"$TMPDIR_ISO/stage_b.sbatch\"",
        plan.stage_b_script.rstrip("\n"),
        marker_b,
        'chmod +x "$TMPDIR_ISO/stage_a.sbatch" "$TMPDIR_ISO/stage_b.sbatch"',
        f'OUT_A=$({shlex.quote(NEW_RUN_SH_REMOTE)} {shlex.quote(PHOTOGRAMMETRY_REMOTE)} {shlex.quote(PHOTOGRAMMETRY_REMOTE)} HEAD {shlex.quote(plan.tag)} "$TMPDIR_ISO/stage_a.sbatch" {shlex.quote("parent_run=" + plan.parent_run_id)} {shlex.quote("sherd=" + plan.sherd_id)} {shlex.quote("ticket=" + plan.ticket)})',
        'echo "$OUT_A"',
        'ISO_RUN_ID=$(echo "$OUT_A" | awk \'/new_run: .* submitted as job /{print $2; exit}\')',
        'JOB_A=$(echo "$OUT_A" | awk \'/new_run: .* submitted as job /{print $6; exit}\')',
        'test -n "$ISO_RUN_ID" && test -n "$JOB_A"',
        f'ISO_RUN_DIR="{PHOTOGRAMMETRY_REMOTE}/runs/$ISO_RUN_ID"',
        'cp "$TMPDIR_ISO/stage_b.sbatch" "$ISO_RUN_DIR/scripts/stage_b.sbatch"',
        f'JOB_B=$(cd "$ISO_RUN_DIR" && PR_SPARTAN_TICKET={shlex.quote(plan.ticket)} PR_SPARTAN_RUN="$ISO_RUN_DIR" sbatch --parsable --dependency=afterok:"$JOB_A" --export=ALL,RUN_DIR="$ISO_RUN_DIR" --output="$ISO_RUN_DIR/logs/iso-stageB-%j.out" "$ISO_RUN_DIR/scripts/stage_b.sbatch")',
        'echo "ISOLATE_RUN_ID=$ISO_RUN_ID"',
        'echo "JOB_A=$JOB_A"',
        'echo "JOB_B=$JOB_B"',
    ])
    res = ssh.run_sync(script)
    stdout = getattr(res, "stdout", "") or ""
    stderr = getattr(res, "stderr", "") or ""
    rc = int(getattr(res, "returncode", 1))
    rate_limited = bool(getattr(res, "rate_limited", False))
    iso_run_id = None
    job_a = None
    job_b = None
    for line in stdout.splitlines():
        if line.startswith("ISOLATE_RUN_ID="):
            iso_run_id = line.split("=", 1)[1].strip()
        elif line.startswith("JOB_A="):
            job_a = line.split("=", 1)[1].strip()
        elif line.startswith("JOB_B="):
            job_b = line.split("=", 1)[1].strip()
    return {
        "ok": rc == 0 and not rate_limited and bool(iso_run_id and job_a and job_b),
        "returncode": rc,
        "rate_limited": rate_limited,
        "retry_after_s": getattr(res, "retry_after_s", None),
        "parent_run_id": plan.parent_run_id,
        "sherd_id": plan.sherd_id,
        "isolate_run_id": iso_run_id,
        "job_a": job_a,
        "job_b": job_b,
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
    }


# --------------------------------------------------------------------------- Spartan-side worker
def _qvec2rotmat(qvec: Any) -> Any:
    import numpy as np  # noqa: PLC0415

    w, x, y, z = qvec
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def _read_cameras_bin(path: Path) -> dict[int, dict[str, Any]]:
    model_info = {
        0: ("SIMPLE_PINHOLE", 3),
        1: ("PINHOLE", 4),
        2: ("SIMPLE_RADIAL", 4),
        3: ("RADIAL", 5),
        4: ("OPENCV", 8),
    }
    cams: dict[int, dict[str, Any]] = {}
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, mid, w, h = struct.unpack("<IiQQ", f.read(24))
            mname, np_ = model_info[mid]
            params = struct.unpack(f"<{np_}d", f.read(8 * np_))
            cams[cid] = {"id": cid, "model": mname, "model_id": mid, "width": w, "height": h, "params": params}
    return cams


def _read_images_bin(path: Path) -> dict[str, dict[str, Any]]:
    import numpy as np  # noqa: PLC0415

    imgs: dict[str, dict[str, Any]] = {}
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            img_id = struct.unpack("<I", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            cid = struct.unpack("<I", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                b = f.read(1)
                if b == b"\x00":
                    break
                name_bytes.extend(b)
            name = name_bytes.decode("utf-8")
            num_pts = struct.unpack("<Q", f.read(8))[0]
            f.seek(num_pts * 24, 1)
            imgs[name] = {"id": img_id, "qvec": qvec, "tvec": tvec, "R": _qvec2rotmat(qvec), "camera_id": cid, "name": name}
    return imgs


def _project_simple_radial(pts_w: Any, R: Any, t: Any, params: tuple[float, ...]) -> tuple[Any, Any, Any, Any]:
    import numpy as np  # noqa: PLC0415

    f_px, cx, cy, k = params[0], params[1], params[2], params[3] if len(params) >= 4 else 0.0
    pc = pts_w @ R.T + t
    z = pc[:, 2]
    ok = z > 1e-4
    u = np.full(len(pts_w), -1.0, dtype=np.float64)
    v = np.full(len(pts_w), -1.0, dtype=np.float64)
    if np.any(ok):
        xn = pc[ok, 0] / z[ok]
        yn = pc[ok, 1] / z[ok]
        d = 1.0 + k * (xn * xn + yn * yn)
        u[ok] = f_px * d * xn + cx
        v[ok] = f_px * d * yn + cy
    return u, v, z, ok


def _detect_exif_gap_frames(jpgs: Sequence[Path], gap_s: float = 15.0) -> set[str]:
    """Identify a short block of frames separated by an EXIF DateTimeOriginal gap > gap_s."""
    from PIL import Image  # noqa: PLC0415

    timed: list[tuple[datetime, str]] = []
    for p in jpgs:
        try:
            with Image.open(p) as im:
                dt_str = im.getexif().get(36867) or im.getexif().get(306)
            if dt_str:
                dt = datetime.strptime(str(dt_str).strip(), "%Y:%m:%d %H:%M:%S")
                timed.append((dt, p.name))
        except Exception:  # noqa: BLE001
            continue
    if len(timed) < 10:
        return set()
    timed.sort(key=lambda item: item[0])
    # Split into contiguous time segments separated by > gap_s
    segs: list[list[str]] = [[timed[0][1]]]
    for i in range(1, len(timed)):
        if (timed[i][0] - timed[i - 1][0]).total_seconds() > gap_s:
            segs.append([timed[i][1]])
        else:
            segs[-1].append(timed[i][1])
    if len(segs) <= 1:
        return set()
    # Keep longest segment as settled; shorter segments (< 25% of total) are candidate rotated frames.
    longest_idx = max(range(len(segs)), key=lambda i: len(segs[i]))
    out: set[str] = set()
    for i, seg in enumerate(segs):
        if i != longest_idx and len(seg) <= max(20, int(0.25 * len(timed))):
            out.update(seg)
    return out


def _probe_gpu_vram_mb() -> int:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False, timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return int(float(proc.stdout.strip().splitlines()[0]))
    except Exception:  # noqa: BLE001
        pass
    return 0


def _mesh_health(V: Any, F: Any) -> dict[str, Any]:
    import trimesh  # noqa: PLC0415

    cnt: dict[tuple[int, int], int] = defaultdict(int)
    tris: set[tuple[int, int, int]] = set()
    dups = 0
    for a, b, c in F:
        ai, bi, ci = int(a), int(b), int(c)
        tk = tuple(sorted((ai, bi, ci)))
        if tk in tris:
            dups += 1
        tris.add(tk)
        for u, v in ((ai, bi), (bi, ci), (ci, ai)):
            k = (u, v) if u < v else (v, u)
            cnt[k] += 1
    bnd = sum(1 for v in cnt.values() if v == 1)
    nm = sum(1 for v in cnt.values() if v > 2)
    ext = (V.max(axis=0) - V.min(axis=0)).tolist() if len(V) else [0.0, 0.0, 0.0]
    area = float(trimesh.Trimesh(vertices=V, faces=F, process=False).area) if len(F) else 0.0
    return {
        "vertices": int(len(V)),
        "faces": int(len(F)),
        "boundary_edges": int(bnd),
        "non_manifold_edges": int(nm),
        "duplicate_faces": int(dups),
        "watertight": bool(bnd == 0 and nm == 0 and dups == 0 and len(F) > 0),
        "extent_mm": [float(x) for x in ext],
        "surface_area_mm2": area,
    }


def _env_with_ld(extra_dirs: Sequence[str]) -> dict[str, str]:
    env = dict(os.environ)
    parts = [d for d in extra_dirs if d]
    if env.get("LD_LIBRARY_PATH"):
        parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(parts)
    env["COLMAP_TOOLS"] = SFM_DIR_REMOTE
    env["PATH"] = f"{SFM_DIR_REMOTE}/bin:" + env.get("PATH", "")
    env["PYTHON"] = PIPELINE_PY_REMOTE
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = str(PHOTOGRAMMETRY_REMOTE) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _run_step(cmd: Sequence[str], label: str, *, env: dict[str, str], allow_codes: tuple[int, ...] = (0,)) -> int:
    print(f"\n=== {label} ===\n" + " ".join(cmd), flush=True)
    proc = subprocess.run(list(cmd), env=env, check=False)
    if proc.returncode not in allow_codes:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
    return int(proc.returncode)


def _transform_obj_verbatim(src: Path, dst: Path, s: float, R: Any, t: Any) -> int:
    import numpy as np  # noqa: PLC0415

    dst.parent.mkdir(parents=True, exist_ok=True)
    n_v = 0
    with src.open("r", encoding="utf-8", errors="replace") as fin, \
         dst.open("w", encoding="utf-8", newline="\n") as fout:
        for raw in fin:
            if raw.lstrip().startswith("v "):
                parts = raw.split()
                if len(parts) >= 4:
                    p = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
                    q = s * (R @ p) + t
                    fout.write(" ".join(["v", f"{q[0]:.9g}", f"{q[1]:.9g}", f"{q[2]:.9g}", *parts[4:]]) + "\n")
                    n_v += 1
                    continue
            fout.write(raw if raw.endswith("\n") else raw + "\n")
    return n_v


def _worker_main(args: argparse.Namespace) -> int:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import trimesh  # noqa: PLC0415
    from PIL import Image, ImageDraw  # noqa: PLC0415
    from pipeline.lib import hole_patch as hp  # noqa: PLC0415
    from . import postprocess  # noqa: PLC0415

    parent_run = Path(args.parent_run).resolve()
    sherd_id = validate_sherd_id(args.sherd)
    run_dir = Path(os.environ["RUN_DIR"]).resolve()
    work = run_dir / "work"
    out_dir = run_dir / "out"
    work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    exclude_set = set(_clean_frame_list(args.exclude))
    explicit_rot = set(_clean_frame_list(args.rotated))

    parent_summary = json.loads((parent_run / "out/run_summary.json").read_text(encoding="utf-8"))
    capture = str(parent_summary.get("capture") or "")
    raw_images = Path("/data/gpfs/projects/punim2657/Rabati2025") / capture
    scale_doc = json.loads((parent_run / "work/mesh_mm/scene_refined_mesh_mm.scale.json").read_text(encoding="utf-8"))
    mm_per_unit = float(scale_doc["mm_per_unit"])

    split_parent = parent_run / "work/split_sherds_mm"
    target_plys = sorted(split_parent.glob(f"{sherd_id}_comp*.ply"))
    if len(target_plys) != 1:
        raise RuntimeError(f"Expected 1 target PLY for {sherd_id} in {split_parent}, found {target_plys}")
    target_ply = target_plys[0]
    rigid_plys = sorted(p for p in split_parent.glob("sherd_*.ply") if p != target_ply)

    cams = _read_cameras_bin(parent_run / "work/sparse/0/cameras.bin")
    imgs_orig = _read_images_bin(parent_run / "work/sparse/0/images.bin")
    cam = next(iter(cams.values()))
    cam_params_str = ",".join(f"{x:.10g}" for x in cam["params"])

    colmap_env = _env_with_ld([f"{SFM_DIR_REMOTE}/lib", f"{SFM_DIR_REMOTE}/lib64", CUDA_LIB_REMOTE])
    mvs_env = _env_with_ld([OPENMVS_BIN_REMOTE, f"{SFM_DIR_REMOTE}/lib", f"{SFM_DIR_REMOTE}/lib64", CUDA_LIB_REMOTE])
    cpu_mvs_env = _env_with_ld([OPENMVS_CPU_BIN_REMOTE, f"{SFM_DIR_REMOTE}/lib", f"{SFM_DIR_REMOTE}/lib64", CUDA_LIB_REMOTE])

    dense = work / "dense"
    best_marker = work / "best_sparse_model.txt"
    rot_marker = work / "rotated_frames.json"

    if args.stage in ("sfm", "all"):
        raw_jpgs = sorted(p for p in raw_images.glob("*.JPG") if p.name not in exclude_set)
        rot_set = explicit_rot if explicit_rot else _detect_exif_gap_frames(raw_jpgs)
        rot_marker.write_text(json.dumps(sorted(rot_set), indent=2) + "\n", encoding="utf-8")

        pts_tgt = np.asarray(trimesh.load(str(target_ply), process=False).vertices, dtype=np.float64) / mm_per_unit
        pts_rig = np.vstack([
            np.asarray(trimesh.load(str(p), process=False).vertices, dtype=np.float64) / mm_per_unit
            for p in rigid_plys
        ]) if rigid_plys else np.zeros((0, 3), dtype=np.float64)

        img_dir = work / "images"
        mask_dir = work / "masks_colmap"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        raw_mask_dir = parent_run / "work/masks/masks_measure"
        W, H = int(cam["width"]), int(cam["height"])
        ds = 4
        ws, hs = W // ds, H // ds
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_tight = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        INF_VAL = np.float32(1e9)

        def _zbuf(pts: Any, R: Any, t: Any) -> Any:
            if len(pts) == 0:
                return np.full((hs, ws), INF_VAL, dtype=np.float32)
            u, v, z, ok = _project_simple_radial(pts, R, t, cam["params"])
            us = np.rint(u / ds).astype(np.int32)
            vs = np.rint(v / ds).astype(np.int32)
            valid = ok & (us >= 0) & (us < ws) & (vs >= 0) & (vs < hs)
            zb = np.full((hs, ws), np.inf, dtype=np.float32)
            if np.any(valid):
                np.minimum.at(zb, (vs[valid], us[valid]), z[valid].astype(np.float32))
            return cv2.erode(np.where(np.isfinite(zb), zb, INF_VAL), k_close)

        used: list[str] = []
        for jpg in raw_jpgs:
            name = jpg.name
            if name not in imgs_orig:
                continue
            rm = raw_mask_dir / f"{name}.png"
            if not rm.is_file():
                continue
            link = img_dir / name
            if not link.exists():
                os.symlink(str(jpg), str(link))
            R, t = imgs_orig[name]["R"], imgs_orig[name]["tvec"]
            z_tgt = _zbuf(pts_tgt, R, t)
            z_rig = _zbuf(pts_rig, R, t)
            raw_m = cv2.imread(str(rm), cv2.IMREAD_GRAYSCALE)
            if raw_m.shape != (H, W):
                raw_m = cv2.resize(raw_m, (W, H), interpolation=cv2.INTER_NEAREST)
            raw_bin = (raw_m > 127).astype(np.uint8)
            ncc, labels, stats, _ = cv2.connectedComponentsWithStats(raw_bin)

            # Check overhang for automatic moved-frame detection
            z_tight = cv2.erode(z_tgt, k_tight)
            has_tgt = z_tight < (INF_VAL * 0.5)
            rig_front = z_rig < (z_tight - np.float32(0.002))
            keep_full = (cv2.resize((has_tgt & ~rig_front).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0) & (raw_bin > 0)

            best_c, best_ov = -1, 0
            for cid in range(1, ncc):
                ov = int(np.count_nonzero(keep_full & (labels == cid)))
                if ov > best_ov:
                    best_ov = ov
                    best_c = cid
            overhang = (best_c > 0 and best_ov > 0 and float(stats[best_c, cv2.CC_STAT_AREA]) / float(best_ov) > 1.35)

            if name in rot_set or (not explicit_rot and overhang):
                rot_set.add(name)
                blob_full = (labels == best_c) if best_c > 0 else np.zeros((H, W), dtype=bool)
                vz = z_tgt[z_tgt < (INF_VAL * 0.5)]
                if len(vz) > 0:
                    front_full = cv2.resize((z_rig < np.float32(float(np.median(vz)) - 0.01)).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                    final_bool = blob_full & ~front_full
                else:
                    final_bool = blob_full
            else:
                allowed = np.zeros((H, W), dtype=bool)
                n_kept = 0
                for cid in range(1, ncc):
                    area_c = int(stats[cid, cv2.CC_STAT_AREA])
                    if area_c < 200:
                        continue
                    c_mask = (labels == cid)
                    ov = int(np.count_nonzero(keep_full & c_mask))
                    if ov / float(area_c) >= 0.20:
                        allowed |= c_mask
                        n_kept += 1
                if n_kept == 0 and best_c > 0:
                    allowed = (labels == best_c)
                final_bool = keep_full & allowed
            cv2.imwrite(str(mask_dir / f"{name}.png"), final_bool.astype(np.uint8) * 255)
            used.append(name)

        rot_marker.write_text(json.dumps(sorted(rot_set), indent=2) + "\n", encoding="utf-8")
        if len(used) < 30:
            raise RuntimeError(f"Too few usable images: {len(used)}")

        db_path = work / "database.db"
        if db_path.exists():
            db_path.unlink()
        sparse_dir = work / "sparse"
        if sparse_dir.exists():
            shutil.rmtree(sparse_dir)
        sparse_dir.mkdir(parents=True, exist_ok=True)

        _run_step([
            f"{SFM_DIR_REMOTE}/bin/colmap", "feature_extractor",
            "--database_path", str(db_path),
            "--image_path", str(img_dir),
            "--ImageReader.mask_path", str(mask_dir),
            "--ImageReader.single_camera", "1",
            "--ImageReader.camera_model", cam["model"],
            "--ImageReader.camera_params", cam_params_str,
            "--FeatureExtraction.use_gpu", "0",
            "--SiftExtraction.max_num_features", "8192",
            "--SiftExtraction.estimate_affine_shape", "1",
            "--SiftExtraction.domain_size_pooling", "1",
        ], "COLMAP feature_extractor (CPU affine+DSP)", env=colmap_env)

        _run_step([
            f"{SFM_DIR_REMOTE}/bin/colmap", "exhaustive_matcher",
            "--database_path", str(db_path),
            "--FeatureMatching.use_gpu", "0",
            "--FeatureMatching.guided_matching", "1",
        ], "COLMAP exhaustive_matcher (CPU guided)", env=colmap_env)

        _run_step([
            f"{SFM_DIR_REMOTE}/bin/colmap", "mapper",
            "--database_path", str(db_path),
            "--image_path", str(img_dir),
            "--output_path", str(sparse_dir),
            "--Mapper.abs_pose_min_inlier_ratio", "0.12",
            "--Mapper.abs_pose_min_num_inliers", "12",
            "--Mapper.init_min_tri_angle", "4",
        ], "COLMAP mapper", env=colmap_env)

        best_dir = max(
            (p for p in sparse_dir.iterdir() if p.is_dir() and (p / "images.bin").is_file()),
            key=lambda p: len(_read_images_bin(p / "images.bin")),
        )
        best_marker.write_text(best_dir.name + "\n", encoding="utf-8")

        if dense.exists():
            shutil.rmtree(dense)
        dense.mkdir(parents=True, exist_ok=True)
        _run_step([
            f"{SFM_DIR_REMOTE}/bin/colmap", "image_undistorter",
            "--image_path", str(img_dir),
            "--input_path", str(best_dir),
            "--output_path", str(dense),
            "--max_image_size", "6000",
        ], "COLMAP image_undistorter", env=colmap_env)
        _run_step([
            "bash", f"{PHOTOGRAMMETRY_REMOTE}/pipeline/bin/undistort_masks.sh",
            str(mask_dir), str(best_dir), str(dense), str(dense / "masks"), "6000",
        ], "undistort_masks.sh", env=colmap_env)
        # Single-sherd naming & dimension verification (skips whole-scene coverage floor).
        d_imgs = sorted(p for p in (dense / "images").iterdir() if p.is_file())
        d_msks = sorted(p for p in (dense / "masks/openmvs").glob("*.mask.png"))
        if len(d_imgs) != len(d_msks) or not d_imgs:
            raise RuntimeError(f"Undistorted mask count mismatch: {len(d_imgs)} imgs vs {len(d_msks)} masks")
        if args.stage == "sfm":
            return 0
    else:
        best_dir = work / "sparse" / best_marker.read_text(encoding="utf-8").strip()
        rot_set = set(json.loads(rot_marker.read_text(encoding="utf-8"))) if rot_marker.is_file() else explicit_rot

    # Stage B: OpenMVS Dense + Adaptive RefineMesh + Trimmed Umeyama + Texture + Split + Patch
    _run_step([
        f"{OPENMVS_BIN_REMOTE}/InterfaceCOLMAP",
        "-w", str(dense), "-i", str(dense), "-o", str(dense / "scene.mvs"),
        "--image-folder", str(dense / "images"),
    ], "OpenMVS InterfaceCOLMAP (GPU)", env=mvs_env)
    _run_step([
        f"{OPENMVS_BIN_REMOTE}/DensifyPointCloud",
        "-w", str(dense), "-i", str(dense / "scene.mvs"), "-o", str(dense / "scene_dense.mvs"),
        "--cuda-device", "0", "--resolution-level", "0",
        "--number-views", "8", "--number-views-fuse", "5",
        "--crop-to-roi", "0",
        "--mask-path", str(dense / "masks/openmvs") + "/", "--ignore-mask-label", "0",
    ], "OpenMVS DensifyPointCloud", env=mvs_env)
    _run_step([
        f"{OPENMVS_BIN_REMOTE}/ReconstructMesh",
        "-w", str(dense), "-i", str(dense / "scene_dense.mvs"),
        "-p", str(dense / "scene_dense.ply"), "-o", str(dense / "scene_dense_mesh.ply"),
        "--target-face-num", "10000000", "--crop-to-roi", "0",
    ], "OpenMVS ReconstructMesh", env=mvs_env)

    vram_mb = _probe_gpu_vram_mb()
    refine_cuda = "-2" if vram_mb < 16000 else "0"
    refine_cmd = [
        f"{OPENMVS_BIN_REMOTE}/RefineMesh",
        "-w", str(dense), "-i", str(dense / "scene_dense.mvs"),
        "-m", str(dense / "scene_dense_mesh.ply"), "-o", str(dense / "scene_refined_mesh.ply"),
        "--scales", "2", "--cuda-device", refine_cuda, "--decimate", "1",
    ]
    if refine_cuda == "-2":
        refine_cmd += ["--max-threads", str(os.environ.get("OMP_NUM_THREADS", "8"))]
    _run_step(refine_cmd, f"OpenMVS RefineMesh (cuda={refine_cuda}, vram={vram_mb}MB)", env=mvs_env)

    imgs_new = _read_images_bin(best_dir / "images.bin")
    common = sorted(n for n in imgs_new if n in imgs_orig and n not in rot_set)
    src_c = np.array([-imgs_new[n]["R"].T @ imgs_new[n]["tvec"] for n in common], dtype=np.float64)
    dst_c = np.array([(-imgs_orig[n]["R"].T @ imgs_orig[n]["tvec"]) * mm_per_unit for n in common], dtype=np.float64)
    tr = trimmed_umeyama_similarity(src_c, dst_c)
    s_mm = float(tr["s"])
    R_al = np.asarray(tr["R"], dtype=np.float64)
    t_mm = np.asarray(tr["t"], dtype=np.float64)

    mesh_mm_dir = work / "mesh_mm"
    mesh_mm_dir.mkdir(parents=True, exist_ok=True)
    ref_ply = dense / "scene_refined_mesh.ply"
    mm_ply = mesh_mm_dir / "scene_refined_mesh_mm.ply"
    tm = trimesh.load(str(ref_ply), process=False)
    tm.vertices = (s_mm * (np.asarray(tm.vertices, dtype=np.float64) @ R_al.T)) + t_mm
    tm.export(str(mm_ply))
    scale_sidecar = {
        "units": "millimetres",
        "mm_per_unit": 1.0,
        "source_mm_per_unit": s_mm,
        "capture": capture,
        "method": "isolated-rematch-trimmed-umeyama",
        "accepted": True,
        "source": f"Trimmed Umeyama to {parent_run.name} mm frame",
        "trimmed_alignment": tr,
    }
    (mesh_mm_dir / "scene_refined_mesh_mm.scale.json").write_text(json.dumps(scale_sidecar, indent=2) + "\n", encoding="utf-8")

    tex_work = work / "texture_cpu_work"
    tex_final = work / "texture_mm_final"
    tex_work.mkdir(parents=True, exist_ok=True)
    tex_final.mkdir(parents=True, exist_ok=True)
    postprocess._stage_texture_images(dense, tex_work / "images")
    _run_step([
        f"{OPENMVS_CPU_BIN_REMOTE}/InterfaceCOLMAP",
        "-w", str(tex_work), "-i", str(dense),
        "-o", str(tex_work / "cameras.mvs"),
        "--image-folder", str(tex_work / "images"), "--max-threads", "8",
    ], "OpenMVS InterfaceCOLMAP (CPU)", env=cpu_mvs_env)
    src_obj = tex_final / "refined_textured_source.obj"
    mm_obj = tex_final / "refined_textured_mm.obj"
    _run_step([
        f"{OPENMVS_CPU_BIN_REMOTE}/TextureMesh",
        "-w", str(tex_work), "-i", str(tex_work / "cameras.mvs"),
        "-m", str(ref_ply), "-o", str(src_obj), "--export-type", "obj",
        *LOCKED_TEXTURE_FLAGS,
    ], "OpenMVS TextureMesh (CPU locked flags)", env=cpu_mvs_env)
    _transform_obj_verbatim(src_obj, mm_obj, s_mm, R_al, t_mm)

    split_dir = work / "split_sherds_mm"
    patched_dir = work / "patched"
    if split_dir.exists():
        shutil.rmtree(split_dir)
    if patched_dir.exists():
        shutil.rmtree(patched_dir)
    _run_step([
        PIPELINE_PY_REMOTE, f"{PHOTOGRAMMETRY_REMOTE}/pipeline/bin/split_sherds.py",
        "--mesh", str(mm_ply), "--out", str(split_dir),
        "--no-bridge-break", "--min-faces", "5000", "--max-elongation", "25.0",
    ], "split_sherds.py", env=cpu_mvs_env)
    patch_rc = _run_step([
        PIPELINE_PY_REMOTE, f"{PHOTOGRAMMETRY_REMOTE}/pipeline/bin/patch_clamp_holes.py",
        "--in-dir", str(split_dir), "--out-dir", str(patched_dir),
        "--glob", "sherd_*.ply", "--mm-per-unit", "1.0",
        "--textured-obj", str(mm_obj), "--seed-mode", "auto",
        "--textured-mm-per-unit", "1.0",
        "--config", f"{PHOTOGRAMMETRY_REMOTE}/pipeline/config/pipeline_config.yaml",
    ], "patch_clamp_holes.py", env=cpu_mvs_env, allow_codes=(0, 3))

    patched_plys = sorted(p for p in patched_dir.glob("sherd_*_patched.ply") if p.is_file() and p.stat().st_size > 0)
    if not patched_plys:
        raise RuntimeError("No patched PLYs produced by isolated rematch")
    for p in sorted(dense.rglob("*.dmap")):
        p.unlink()

    primary_ply = max(patched_plys, key=lambda p: p.stat().st_size)
    primary_split = split_dir / primary_ply.name.replace("_patched.ply", ".ply")
    primary_json = primary_ply.with_suffix(".json")
    Vp, Fp, _, _ = hp.load_ply_with_attributes(primary_ply)
    health = _mesh_health(Vp, Fp)

    swapped = False
    if args.swap_into_parent:
        if health["watertight"] and health["non_manifold_edges"] == 0 and health["duplicate_faces"] == 0 and patch_rc == 0:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            bkp_dir = parent_run / "work/pre_isolate_backup" / f"{sherd_id}_{stamp}"
            bkp_dir.mkdir(parents=True, exist_ok=True)
            parent_stem = target_ply.stem
            for src in (
                parent_run / "work/split_sherds_mm" / f"{parent_stem}.ply",
                parent_run / "work/split_sherds_mm" / f"{parent_stem}.scale.json",
                parent_run / "work/patched" / f"{parent_stem}_patched.ply",
                parent_run / "work/patched" / f"{parent_stem}_patched.json",
                parent_run / "work/patched" / f"{parent_stem}_patched.scale.json",
            ):
                if src.is_file():
                    shutil.copy2(src, bkp_dir / src.name)
            shutil.copy2(primary_split, parent_run / "work/split_sherds_mm" / f"{parent_stem}.ply")
            shutil.copy2(primary_ply, parent_run / "work/patched" / f"{parent_stem}_patched.ply")
            (parent_run / "work/split_sherds_mm" / f"{parent_stem}.scale.json").write_text(json.dumps(scale_sidecar, indent=2) + "\n", encoding="utf-8")
            (parent_run / "work/patched" / f"{parent_stem}_patched.scale.json").write_text(json.dumps(scale_sidecar, indent=2) + "\n", encoding="utf-8")
            pdoc = json.loads(primary_json.read_text(encoding="utf-8")) if primary_json.is_file() else {}
            pdoc["input"] = str(parent_run / "work/split_sherds_mm" / f"{parent_stem}.ply")
            pdoc["output"] = str(parent_run / "work/patched" / f"{parent_stem}_patched.ply")
            pdoc["isolated_rematch"] = {"source_run": run_dir.name, "backup_dir": str(bkp_dir), "trimmed_alignment": tr}
            (parent_run / "work/patched" / f"{parent_stem}_patched.json").write_text(json.dumps(pdoc, indent=2) + "\n", encoding="utf-8")
            _run_step([
                PIPELINE_PY_REMOTE, "-m", "recon.postprocess",
                "--run-dir", str(parent_run), "--capture", capture, "--from", "qa",
                "--config", f"{PHOTOGRAMMETRY_REMOTE}/pipeline/config/pipeline_config.yaml",
            ], "recon.postprocess --from qa (parent)", env=cpu_mvs_env)
            swapped = True
        else:
            print(f"SKIP swap-into-parent: health={health}, patch_rc={patch_rc}", flush=True)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "parent_run": str(parent_run),
        "sherd_id": sherd_id,
        "isolate_run_dir": str(run_dir),
        "rotated_frames": sorted(rot_set),
        "alignment": tr,
        "refine_cuda_device": refine_cuda,
        "patch_exit_code": patch_rc,
        "health": health,
        "swapped_into_parent": swapped,
    }
    (out_dir / "isolate_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated sherd rematch worker.")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--parent-run", required=True)
    ap.add_argument("--sherd", required=True)
    ap.add_argument("--stage", choices=("sfm", "mvs_post", "all"), default="all")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--rotated", default="")
    ap.add_argument("--swap-into-parent", action="store_true")
    args = ap.parse_args(argv)
    if not args.worker:
        raise SystemExit("Use `recon isolate <run_id> <sherd_id>` from the laptop CLI.")
    return _worker_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
