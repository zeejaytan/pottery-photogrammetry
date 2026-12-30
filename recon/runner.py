"""Run plan builder, new_run.sh mapping and dry-run/submit/resume orchestration.

The laptop builds plans only; every Slurm job is submitted on Spartan through one
one-shot SSH call and new_run.sh (no daemon). Rabati2025/ is strictly read-only.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from . import config, gates, slurm
from .schemas import (
    GitProvenance,
    RunOptions,
    RunPaths,
    RunPlan,
    RunSummary,
    StagePlan,
    StageState,
    TicketRef,
)

STAGE_ORDER = ("masks", "sfm", "mvs", "scale", "texture", "split", "patch", "retexture", "qa")
FROM_STAGE_CHOICES = STAGE_ORDER
POST_STAGES = ("texture", "split", "patch", "retexture", "qa")

NEW_RUN_SH_REMOTE = "/data/gpfs/projects/punim2657/agent/pr-workspace/scripts/new_run.sh"
STAGING_REL = "runs/.staging"

LOCAL_DEFAULTS_COMMENT = [
    "# Locked reconciled defaults (Ticket 02 / spec section 4):",
    "#   SFM_MASK_SET=masks_measure, EPIPOLAR_ERROR=4, ALLOW_BENT=0 (strict turntable gate),",
    "#   HF_HUB_OFFLINE=1, HF_HUB_CACHE=$MILO/hf_cache/hub,",
    "#   OpenMVS crop_to_roi=0, decimate=1, masks via undistort_masks.sh,",
    "#   CPU TextureMesh: --empty-color 16711935 --ignore-mask-label 0",
    "#     --global-seam-leveling 0 --local-seam-leveling 0 --decimate 1",
    "#     --close-holes 0 --max-threads 8;",
    "#   split_sherds.py --no-bridge-break (--min-faces 5000 --max-elongation 25.0),",
    "#   patch_clamp_holes.py --textured-obj --seed-mode auto,",
    "#   openmvs.cleanup.remove_depth_maps after scale + refined-mesh verification.",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalise_capture(capture: str) -> str:
    return config.normalise_capture(capture)


def capture_slug(capture: str) -> str:
    cap = normalise_capture(capture)
    slug = cap.replace("/", "-")
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug


def ticket_for_capture(capture: str, ticket: str | None = None) -> str:
    if ticket:
        return ticket
    return f"maintenance/capture-{capture_slug(capture)}"


def capture_ticket_for_capture(capture: str) -> str:
    return f"capture/{capture_slug(capture)}"


def resolve_plate(capture: str, plate: str = "auto") -> str:
    plate = (plate or "auto").lower()
    if plate == "auto":
        detected = config.detect_plate(capture)
        if detected != "auto":
            return detected
        cap = normalise_capture(capture)
        parts = cap.split("/")
        if len(parts) > 1 and re.fullmatch(r"\d{8}", parts[0]):
            year = parts[0][-4:]
            if year == "2025":
                return "blue"
            if year == "2026":
                return "gray"
        return detected
    return plate


def _git_commit(repo_root: Path | None = None) -> str:
    root = str(repo_root or config.REPO_ROOT)
    try:
        proc = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def planned_run_id(tag: str, commit: str | None = None, now: datetime | None = None) -> str:
    dt = now or datetime.now()
    stamp = dt.strftime("%Y%m%d-%H%M")
    sha = commit if commit is not None else _git_commit()
    git7 = (sha or "0000000")[:7]
    return f"{stamp}_{git7}_{tag}"


def _validate_tag(tag: str) -> str:
    if not tag or not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        raise ValueError(f"tag {tag!r} must be letters, digits, dot, dash or underscore")
    return tag


def _cached_inode_pct() -> float | None:
    try:
        from .ssh import read_cache_json

        doc = read_cache_json(config.DOCTOR_CACHE_NAME)
    except Exception:
        doc = None
    if not isinstance(doc, dict):
        return None
    if isinstance(doc.get("inode_quota_pct"), (int, float)):
        return float(doc["inode_quota_pct"])
    for check in doc.get("checks", []) or []:
        if isinstance(check, dict) and check.get("name") == "inode_quota":
            value = check.get("value")
            if isinstance(value, (int, float)):
                return float(value)
    return None


def inode_quota_info(pct: float | None = None) -> dict[str, Any]:
    if pct is None:
        pct = _cached_inode_pct()
    result = gates.check_inode_quota(pct)
    return {
        "percent": pct,
        "status": result.status,
        "messages": list(result.messages),
        "warn_pct": gates.INODE_WARN_PCT,
        "hard_stop_pct": gates.INODE_FAIL_PCT,
        "enforced_by": "new_run.sh",
        "source": "cache" if pct is not None else "unknown",
    }


# --------------------------------------------------------------------------- script bodies
def _capture_assignment(capture: str) -> list[str]:
    if capture:
        return [f"CAPTURE={shlex.quote(capture)}"]
    return [
        'CAPTURE="${CAPTURE:-}"',
        'if [[ -z "$CAPTURE" ]]; then',
        '  CAPTURE=$("$PIPELINE_PY" - "$RUN_DIR/out/run_summary.json" <<\x27PY\x27',
        "import json, sys",
        "try:",
        "    print(json.load(open(sys.argv[1])).get(\x27capture\x27, \x27\x27))",
        "except Exception:",
        "    pass",
        "PY",
        ")",
        "fi",
    ]


def _preamble(
    capture: str,
    *,
    epipolar_error: float | int = config.DEFAULT_EPIPOLAR_ERROR,
    allow_bent: bool = False,
    unmasked: bool = False,
    mask_set: str = config.DEFAULT_MASK_SET,
    plate: str = "auto",
) -> list[str]:
    return [
        "set -euo pipefail",
        f"PROJECT_ROOT={config.PROJECT_ROOT}",
        'PHOTOGRAMMETRY="$PROJECT_ROOT/Photogrammetry"',
        'MILO="$PROJECT_ROOT/MILo"',
        'MILO_REPO="$MILO/repo"',
        'DATA_ROOT="$PROJECT_ROOT/Rabati2025"',
        'TOOLS="$PROJECT_ROOT/tools"',
        'SFM_DIR="$TOOLS/sfm-4.2.1"',
        'COLMAP="$SFM_DIR/bin/colmap"',
        'OPENMVS_BIN="$TOOLS/openmvs-2.4.0-colmap4.2.1/bin/OpenMVS"',
        'OPENMVS_CPU_BIN="$TOOLS/openmvs-2.4.0-colmap4.2.1-cpu/bin"',
        'PIPELINE_PY="$PHOTOGRAMMETRY/envs/pipeline/bin/python"',
        'SAM3_PY="$TOOLS/sam3/bin/python"',
        'CONFIG="$PHOTOGRAMMETRY/pipeline/config/pipeline_config.yaml"',
        f"MILO_MIN_COMMIT={config.MILO_MIN_COMMIT}",
        'git -C "$MILO_REPO" merge-base --is-ancestor "$MILO_MIN_COMMIT" HEAD 2>/dev/null || { echo "MILO/repo does not include $MILO_MIN_COMMIT" >&2; exit 1; }',
        f"SFM_MASK_SET={mask_set}",
        "export SFM_MASK_SET",
        f"EPIPOLAR_ERROR={epipolar_error}",
        "export EPIPOLAR_ERROR",
        f"ALLOW_BENT={1 if allow_bent else 0}",
        "export ALLOW_BENT",
        f"UNMASKED={1 if unmasked else 0}",
        "export UNMASKED",
        f"PLATE_MODE={plate}",
        "export PLATE_MODE",
        "export HF_HUB_OFFLINE=1",
        'export HF_HUB_CACHE="$MILO/hf_cache/hub"',
        "export OPENMVS_CROP_TO_ROI=0",
        "export OPENMVS_DECIMATE=1",
        "export PYTHONNOUSERSITE=1",
        'export COLMAP_TOOLS="$SFM_DIR"',
        'export PATH="$SFM_DIR/bin:$PATH"',
        'export PYTHON="$PIPELINE_PY"',
        'export LD_LIBRARY_PATH="$SFM_DIR/lib:$SFM_DIR/lib64:/apps/easybuild-2022/easybuild/software/Core/CUDA/12.8.0/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"',
        'export PYTHONPATH="$PHOTOGRAMMETRY${PYTHONPATH:+:$PYTHONPATH}"',
        ': "${RUN_DIR:?RUN_DIR must be exported by new_run.sh}"',
        'WORK="$RUN_DIR/work"',
        *_capture_assignment(capture),
        'IMAGES="$DATA_ROOT/$CAPTURE"',
        *(
            [
                line
                for line in LOCAL_DEFAULTS_COMMENT
                if "mask" not in line.lower() and "undistort" not in line.lower()
            ]
            if unmasked
            else LOCAL_DEFAULTS_COMMENT
        ),
    ]


def _mask_body(capture: str, *, mask_set: str = config.DEFAULT_MASK_SET) -> str:
    lines = [
        *_preamble(capture, mask_set=mask_set),
        'mkdir -p "$RUN_DIR/scripts" "$RUN_DIR/logs" "$RUN_DIR/work" "$RUN_DIR/out/records" "$RUN_DIR/keep"',
        '[[ -d "$IMAGES" ]] || { echo "No photographs at $IMAGES" >&2; exit 1; }',
        "N=$(find \"$IMAGES\" -maxdepth 1 -type f \\( -iname \x27*.jpg\x27 -o -iname \x27*.jpeg\x27 \\) | wc -l)",
        '"$PIPELINE_PY" -m recon.gates photos --dir "$IMAGES" || exit 1',
        "# SAM 3 strict binary masks into the run work dir (Rabati2025 stays read-only).",
        'mkdir -p "$WORK/masks"',
        '"$SAM3_PY" "$MILO_REPO/scripts/sam3_masks.py" \\',
        '  --capture "$CAPTURE" \\',
        '  --images "$IMAGES" --out "$WORK/masks" --overlay-every "${OVERLAY_EVERY:-20}"',
        'export PYTHONPATH="$PHOTOGRAMMETRY${PYTHONPATH:+:$PYTHONPATH}"',
        '"$PIPELINE_PY" -m recon.gates raw_masks \\',
        '  --masks "$WORK/masks/masks_object" --mask-set masks_object --expected "$N" \\',
        '  --masks-json "$WORK/masks/masks.json" || exit 1',
        '"$PIPELINE_PY" -m recon.gates raw_masks \\',
        f'  --masks "$WORK/masks/{mask_set}" --mask-set {mask_set} --expected "$N" \\',
        '  --masks-json "$WORK/masks/masks.json" || exit 1',
    ]
    return "\n".join(lines) + "\n"


def _sfm_commands(
    capture: str,
    *,
    mask_set: str = config.DEFAULT_MASK_SET,
    epipolar_error: float | int = config.DEFAULT_EPIPOLAR_ERROR,
    allow_bent: bool = False,
    unmasked: bool = False,
) -> list[str]:
    m = f"masks/{mask_set}"
    lines = [
        'mkdir -p "$WORK" "$WORK/out" "$RUN_DIR/out/records" "$RUN_DIR/logs"',
        '[[ -d "$IMAGES" ]] || { echo "No photographs at $IMAGES" >&2; exit 1; }',
        "N=$(find \"$IMAGES\" -maxdepth 1 -type f \\( -iname \x27*.jpg\x27 -o -iname \x27*.jpeg\x27 \\) | wc -l)",
        '"$PIPELINE_PY" -m recon.gates photos --dir "$IMAGES" || exit 1',
        'DB="$WORK/database.db"',
        'SPARSE="$WORK/sparse"',
        'mkdir -p "$SPARSE" "$WORK/dense"',
        'IMAGE_LIST="$WORK/images_list.txt"',
        'find "$IMAGES" -maxdepth 1 -type f \\( -iname \'*.jpg\' -o -iname \'*.jpeg\' \\) -printf \'%f\\n\' | sort > "$IMAGE_LIST"',
        f'MASK_PATH="$WORK/{m}"',
        'if [[ "$UNMASKED" != "1" ]]; then',
        '  [[ -d "$MASK_PATH" ]] || { echo "Raw mask set missing: $MASK_PATH" >&2; exit 1; }',
        '  "$PIPELINE_PY" "$PHOTOGRAMMETRY/pipeline/bin/check_masks.py" \\',
        '    --images "$IMAGES" --masks "$MASK_PATH" --naming colmap || exit 1',
        "  # Feature extraction: capped threads (MILo 2611ac9) and raw SAM 3 masks.",
        '  "$COLMAP" feature_extractor \\',
        '    --database_path "$DB" --image_path "$IMAGES" \\',
        '    --image_list_path "$IMAGE_LIST" \\',
        '    --ImageReader.single_camera 1 --ImageReader.mask_path "$MASK_PATH" \\',
        '    --FeatureExtraction.use_gpu 1 \\',
        '    --FeatureExtraction.num_threads "${SLURM_CPUS_PER_TASK:-8}" \\',
        '    --FeatureExtraction.max_image_size 4096 \\',
        '    --SiftExtraction.max_num_features 16000 \\',
        '    --SiftExtraction.domain_size_pooling 1 \\',
        '    --SiftExtraction.estimate_affine_shape 1',
        "else",
        '  "$COLMAP" feature_extractor \\',
        '    --database_path "$DB" --image_path "$IMAGES" \\',
        '    --image_list_path "$IMAGE_LIST" \\',
        '    --ImageReader.single_camera 1 \\',
        '    --FeatureExtraction.use_gpu 1 \\',
        '    --FeatureExtraction.num_threads "${SLURM_CPUS_PER_TASK:-8}" \\',
        '    --FeatureExtraction.max_image_size 4096 \\',
        '    --SiftExtraction.max_num_features 16000 \\',
        '    --SiftExtraction.domain_size_pooling 1 \\',
        '    --SiftExtraction.estimate_affine_shape 1',
        "fi",
        'if [[ "$UNMASKED" != "1" ]]; then',
        '  "$PIPELINE_PY" "$PHOTOGRAMMETRY/pipeline/bin/check_masks.py" \\',
        '    --images "$IMAGES" --masks "$MASK_PATH" --database "$DB" --naming colmap || exit 1',
        "fi",
        "# Incremental exhaustive matching with the reconciled epipolar error.",
        '"$COLMAP" exhaustive_matcher \\',
        '  --database_path "$DB" \\',
        '  --FeatureMatching.use_gpu 1 \\',
        '  --FeatureMatching.guided_matching 1 \\',
        '  --TwoViewGeometry.max_error "$EPIPOLAR_ERROR" \\',
        '  --TwoViewGeometry.compute_relative_pose 1',
        '"$COLMAP" mapper \\',
        '  --database_path "$DB" --image_path "$IMAGES" --output_path "$SPARSE" \\',
        '  --Mapper.multiple_models 1 \\',
        '  --Mapper.init_min_tri_angle 2.0 \\',
        '  --Mapper.abs_pose_min_num_inliers 15 \\',
        '  --Mapper.abs_pose_min_inlier_ratio 0.18 \\',
        '  --Mapper.ba_refine_principal_point 0 \\',
        '  --Mapper.num_threads "${SLURM_CPUS_PER_TASK:-8}"',
        "# Select the sparse model with the most registered images (not sorted()[0]).",
        "BEST=$(\"$PIPELINE_PY\" - \"$SPARSE\" <<\x27PY\x27",
        "import glob, os, struct, sys",
        "best, best_n = \x27\x27, -1",
        "for d in sorted(glob.glob(os.path.join(sys.argv[1], \x27*\x27))):",
        "    f = os.path.join(d, \x27images.bin\x27)",
        "    if not os.path.isfile(f):",
        "        continue",
        "    try:",
        "        with open(f, \x27rb\x27) as fh:",
        "            n = struct.unpack(\x27<Q\x27, fh.read(8))[0]",
        "    except Exception:",
        "        n = 0",
        "    if n > best_n:",
        "        best, best_n = d, n",
        "print(best)",
        "PY",
        ")",
        '[[ -n "$BEST" ]] || { echo "No sparse model was produced in $SPARSE" >&2; exit 1; }',
        'echo "$BEST" > "$WORK/sparse_best.txt"',
        "read -r REG PAIRS POINTS <<< \"$(\"$PIPELINE_PY\" - \"$BEST\" \"$DB\" <<\x27PY\x27",
        "import sqlite3, struct, sys",
        "def count8(path):",
        "    try:",
        "        with open(path, \x27rb\x27) as fh:",
        "            return struct.unpack(\x27<Q\x27, fh.read(8))[0]",
        "    except Exception:",
        "        return 0",
        "reg = count8(sys.argv[1] + \x27/images.bin\x27)",
        "pts = count8(sys.argv[1] + \x27/points3D.bin\x27)",
        "try:",
        "    con = sqlite3.connect(sys.argv[2])",
        "    pairs = con.execute(\x27select count(*) from two_view_geometries where rows>0\x27).fetchone()[0]",
        "    con.close()",
        "except Exception:",
        "    pairs = 0",
        "print(reg, pairs, pts)",
        "PY",
        ")\"",
        "# SfM + turntable arc/bent gate (strict unless --allow-bent).",
        'REF="$MILO_REPO/docs/reference/turntable-board-${CAPTURE//\\//-}.json"',
        'TLOG="$RUN_DIR/out/records/turntable.txt"',
        "HAS_BOARD=0",
        "BOARD_RC=0",
        "set +e",
        'if [[ -f "$REF" ]]; then',
        "  HAS_BOARD=1",
        '  "$PIPELINE_PY" "$MILO_REPO/scripts/check_turntable.py" --reference "$REF" "$BEST" > "$TLOG" 2>&1',
        "  BOARD_RC=$?",
        "else",
        '  "$PIPELINE_PY" "$MILO_REPO/scripts/check_turntable.py" "$BEST" > "$TLOG" 2>&1',
        "  BOARD_RC=$?",
        "fi",
        "set -e",
        'cat "$TLOG" || true',
        '"$PIPELINE_PY" -m recon.gates sfm \\',
        '  --registered "$REG" --total "$N" --verified-pairs "$PAIRS" --points3d "$POINTS" \\',
        '  --turntable-log "$TLOG" --board-rc "$BOARD_RC" --has-board "$HAS_BOARD" \\',
        '  --allow-bent "$ALLOW_BENT" || exit 1',
        "# Undistort photographs, then route masks ONLY through undistort_masks.sh.",
        'UNDIST_MAX="${UNDIST_MAX:-6000}"',
        'rm -rf "$WORK/dense"',
        'mkdir -p "$WORK/dense"',
        '"$COLMAP" image_undistorter \\',
        '  --image_path "$IMAGES" --input_path "$BEST" \\',
        '  --output_path "$WORK/dense" --max_image_size "$UNDIST_MAX"',
        'N_UND=$(find "$WORK/dense/images" -maxdepth 1 -type f | wc -l)',
        'if [[ "$UNMASKED" != "1" ]]; then',
        '  bash "$PHOTOGRAMMETRY/pipeline/bin/undistort_masks.sh" \\',
        '    "$MASK_PATH" "$BEST" "$WORK/dense" "$WORK/dense/masks" "$UNDIST_MAX"',
        '  "$PIPELINE_PY" -m recon.gates undistorted_masks \\',
        '    --masks "$WORK/dense/masks/openmvs" --images "$WORK/dense/images" \\',
        '    --expected "$N_UND" || exit 1',
        "fi",
    ]
    if unmasked:
        lines = _strip_masked_branches(lines)
    return lines


def _strip_masked_branches(lines: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line == 'if [[ "$UNMASKED" != "1" ]]; then':
            j = i + 1
            else_idx = None
            while j < len(lines) and lines[j] != "fi":
                if lines[j] == "else":
                    else_idx = j
                j += 1
            if else_idx is not None:
                out.extend(lines[else_idx + 1 : j])
            i = j + 1
            continue
        if line.startswith("MASK_PATH="):
            i += 1
            continue
        if line.startswith("# Undistort photographs"):
            out.append("# Undistort photographs.")
            i += 1
            continue
        out.append(line)
        i += 1
    return out


def _mvs_commands(unmasked: bool = False) -> list[str]:
    mask_setup = [] if unmasked else [
        "MASK_ARGS=()",
        'if [[ "$UNMASKED" != "1" ]]; then',
        '  MASK_ARGS=(--mask-path "$DENSE/masks/openmvs/" --ignore-mask-label 0)',
        "fi",
    ]
    densify_masks = "" if unmasked else ' "${MASK_ARGS[@]}"'
    return [
        "# OpenMVS dense/refine (crop_to_roi=0, decimate=1; no COLMAP stereo).",
        'DENSE="$WORK/dense"',
        '[[ -d "$DENSE/images" && -d "$DENSE/sparse" ]] || { echo "No undistorted workspace at $DENSE" >&2; exit 1; }',
        'export LD_LIBRARY_PATH="$OPENMVS_BIN:$SFM_DIR/lib:$SFM_DIR/lib64:${LD_LIBRARY_PATH:-}"',
        '"$OPENMVS_BIN/InterfaceCOLMAP" -w "$DENSE" -i "$DENSE" -o "$DENSE/scene.mvs" \\',
        '  --image-folder "$DENSE/images"',
        *mask_setup,
        '"$OPENMVS_BIN/DensifyPointCloud" -w "$DENSE" -i "$DENSE/scene.mvs" \\',
        '  -o "$DENSE/scene_dense.mvs" --cuda-device 0 \\',
        '  --resolution-level 0 --number-views 8 --number-views-fuse 5 \\',
        '  --crop-to-roi 0' + densify_masks,
        '"$OPENMVS_BIN/ReconstructMesh" -w "$DENSE" -i "$DENSE/scene_dense.mvs" \\',
        '  -p "$DENSE/scene_dense.ply" -o "$DENSE/scene_dense_mesh.ply" \\',
        '  --target-face-num 10000000 --crop-to-roi 0',
        '"$OPENMVS_BIN/RefineMesh" -w "$DENSE" -i "$DENSE/scene_dense.mvs" \\',
        '  -m "$DENSE/scene_dense_mesh.ply" -o "$DENSE/scene_refined_mesh.ply" \\',
        '  --scales 2 --cuda-device 0 --decimate 1',
        '"$PIPELINE_PY" -m recon.gates refined_mesh --path "$DENSE/scene_refined_mesh.ply" || exit 1',
    ]


def _sfm_body(
    capture: str,
    *,
    mask_set: str = config.DEFAULT_MASK_SET,
    epipolar_error: float | int = config.DEFAULT_EPIPOLAR_ERROR,
    allow_bent: bool = False,
    unmasked: bool = False,
    combined_mvs: bool = False,
) -> str:
    lines = _preamble(
        capture, epipolar_error=epipolar_error, allow_bent=allow_bent,
        unmasked=unmasked, mask_set=mask_set,
    )
    lines += [
        'mkdir -p "$RUN_DIR/scripts" "$RUN_DIR/logs" "$RUN_DIR/work" "$RUN_DIR/out/records" "$RUN_DIR/keep"',
    ]
    lines += _sfm_commands(
        capture, mask_set=mask_set, epipolar_error=epipolar_error,
        allow_bent=allow_bent, unmasked=unmasked,
    )
    if combined_mvs:
        lines += _mvs_commands(unmasked=unmasked)
    return "\n".join(lines) + "\n"


def _mvs_body(
    capture: str,
    *,
    mask_set: str = config.DEFAULT_MASK_SET,
    epipolar_error: float | int = config.DEFAULT_EPIPOLAR_ERROR,
    allow_bent: bool = False,
    unmasked: bool = False,
) -> str:
    lines = _preamble(
        capture, epipolar_error=epipolar_error, allow_bent=allow_bent,
        unmasked=unmasked, mask_set=mask_set,
    )
    lines += [
        'mkdir -p "$RUN_DIR/scripts" "$RUN_DIR/logs" "$RUN_DIR/work" "$RUN_DIR/out/records" "$RUN_DIR/keep"',
    ]
    lines += _mvs_commands(unmasked=unmasked)
    return "\n".join(lines) + "\n"


def _scale_body(
    capture: str,
    *,
    plate: str = "auto",
    mask_set: str = config.DEFAULT_MASK_SET,
    epipolar_error: float | int = config.DEFAULT_EPIPOLAR_ERROR,
    allow_bent: bool = False,
    unmasked: bool = False,
) -> str:
    lines = _preamble(
        capture, epipolar_error=epipolar_error, allow_bent=allow_bent,
        unmasked=unmasked, mask_set=mask_set, plate=plate,
    )
    lines += [
        'mkdir -p "$RUN_DIR/scripts" "$RUN_DIR/logs" "$RUN_DIR/work" "$RUN_DIR/out/records" "$RUN_DIR/keep"',
        'DENSE="$WORK/dense"',
        'OUT_DIR="$WORK/mesh_mm"',
        'OUT_MESH="$OUT_DIR/scene_refined_mesh_mm.ply"',
        'SCALE_JSON="$OUT_DIR/scene_refined_mesh_mm.scale.json"',
        'mkdir -p "$OUT_DIR" "$WORK/plate-scale"',
        '[[ -s "$DENSE/scene_refined_mesh.ply" ]] || { echo "Refined mesh missing" >&2; exit 1; }',
        'BOARD_REF="$MILO_REPO/docs/reference/turntable-board-${CAPTURE//\\//-}.json"',
        'if [[ "$PLATE_MODE" == "board" ]]; then',
        '  [[ -f "$BOARD_REF" ]] || { echo "No marker board reference at $BOARD_REF" >&2; exit 1; }',
        '  PYTHONPATH="$MILO_REPO/scripts:${PYTHONPATH:-}" "$PIPELINE_PY" "$MILO_REPO/scripts/scale_mesh.py" \\',
        '    --mesh "$DENSE/scene_refined_mesh.ply" --out "$OUT_MESH" \\',
        '    --board-reference "$BOARD_REF" --model "$DENSE/sparse" \\',
        '    --capture "$CAPTURE" --method scene_refined_mesh || exit 1',
        "else",
        "  # Plate scale reads the dense cloud directly (grey plates scale from scene_dense.ply).",
        '  PLATE_SCALE_DIR="$WORK/plate-scale-${SLURM_JOB_ID:-local}"',
        '  mkdir -p "$PLATE_SCALE_DIR"',
        '  PLATE_VIEWS=16; PLATE_SEG_SIDE=1600',
        '  if [[ "$PLATE_MODE" == "gray" ]]; then PLATE_VIEWS=32; PLATE_SEG_SIDE=2000; fi',
        '  PYTHONPATH="$MILO_REPO/scripts:${PYTHONPATH:-}" "$SAM3_PY" "$MILO_REPO/scripts/measure_base.py" \\',
        '    --capture "$CAPTURE" --plate "$PLATE_MODE" \\',
        '    --views "$PLATE_VIEWS" --seg-side "$PLATE_SEG_SIDE" \\',
        '    --dense "$DENSE" --cloud "$DENSE/scene_dense.ply" \\',
        '    --out "$PLATE_SCALE_DIR" --write-measurement-env || exit 1',
        '  PYTHONPATH="$MILO_REPO/scripts:${PYTHONPATH:-}" "$PIPELINE_PY" "$MILO_REPO/scripts/scale_mesh.py" \\',
        '    --mesh "$DENSE/scene_refined_mesh.ply" --out "$OUT_MESH" \\',
        '    --measurement "$PLATE_SCALE_DIR/base_measurement.json" \\',
        '    --capture "$CAPTURE" --method scene_refined_mesh || exit 1',
        "fi",
        '"$PIPELINE_PY" -m recon.gates metric_scale --path "$SCALE_JSON" || exit 1',
    ]
    return "\n".join(lines) + "\n"


def _post_body(
    capture: str,
    *,
    from_stage: str = "texture",
    mask_set: str = config.DEFAULT_MASK_SET,
    epipolar_error: float | int = config.DEFAULT_EPIPOLAR_ERROR,
    allow_bent: bool = False,
    unmasked: bool = False,
    plate: str = "auto",
) -> str:
    lines = _preamble(
        capture, epipolar_error=epipolar_error, allow_bent=allow_bent,
        unmasked=unmasked, mask_set=mask_set, plate=plate,
    )
    lines += [
        'mkdir -p "$RUN_DIR/scripts" "$RUN_DIR/logs" "$RUN_DIR/work" "$RUN_DIR/out/records" "$RUN_DIR/out/renders" "$RUN_DIR/keep"',
        'export PATH="$(dirname "$PIPELINE_PY"):$PATH"',
        'export PYTHONPATH="$PHOTOGRAMMETRY${PYTHONPATH:+:$PYTHONPATH}"',
        f"# post stage starts at: {from_stage}",
        "# post stage: texture -> split -> patch -> QA renders -> depth-map cleanup",
        "# CPU TextureMesh + split/patch defaults are locked in recon.postprocess.",
        "# openmvs.cleanup.remove_depth_maps runs after scale + refined-mesh verification.",
        f'python -m recon.postprocess --run-dir "$RUN_DIR" --capture "$CAPTURE" --from {from_stage}',
    ]
    return "\n".join(lines) + "\n"


def _colmap_mesh_body(
    capture: str,
    *,
    epipolar_error: float | int = config.DEFAULT_EPIPOLAR_ERROR,
    allow_bent: bool = False,
    unmasked: bool = False,
    mask_set: str = config.DEFAULT_MASK_SET,
) -> str:
    lines = _preamble(
        capture, epipolar_error=epipolar_error, allow_bent=allow_bent,
        unmasked=unmasked, mask_set=mask_set,
    )
    lines += [
        'mkdir -p "$RUN_DIR/scripts" "$RUN_DIR/logs" "$RUN_DIR/work" "$RUN_DIR/out/records" "$RUN_DIR/keep"',
        "# optional COLMAP mesh route: patch_match_stereo -> stereo_fusion -> delaunay/poisson",
        '"$PIPELINE_PY" "$PHOTOGRAMMETRY/pipeline/bin/run_colmap_mesh.py" \\',
        '  --work "$WORK" --config "$CONFIG"',
    ]
    return "\n".join(lines) + "\n"


def _milo_body(capture: str, *, mask_set: str = config.DEFAULT_MASK_SET) -> str:
    lines = _preamble(capture, mask_set=mask_set)
    lines += [
        'mkdir -p "$RUN_DIR/scripts" "$RUN_DIR/logs" "$RUN_DIR/work" "$RUN_DIR/out/records" "$RUN_DIR/keep"',
        "# optional MILo 3DGS stage via read-only MILo/repo >= 2611ac9",
        'MILO_ENTRY="$MILO_REPO/scripts/milo_prepare.py"',
        'if [[ ! -f "$MILO_ENTRY" ]]; then',
        '  echo "MILo prepare entrypoint not found at $MILO_ENTRY" >&2; exit 1',
        "fi",
        '"$PIPELINE_PY" "$MILO_ENTRY" --capture "$CAPTURE" --dense "$WORK/dense"',
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- plan construction
def _stage_plan(
    name: str,
    *,
    resource: str,
    script: str,
    depends_on: list[str],
    description: str,
) -> StagePlan:
    res = slurm.resources_for(resource)
    return StagePlan(
        name=name,
        job_key=resource,
        script=script,
        resource=resource,
        mem=res["mem"],
        time=res["time"],
        partition=res["partition"],
        cpus=res["cpus"],
        gpus=res["gpus"],
        depends_on=depends_on,
        description=description,
    )


def _stage_selection(
    from_stage: str,
    *,
    unmasked: bool,
    with_colmap_mesh: bool,
    with_milo: bool,
    kind: str = "run",
) -> list[tuple[str, str, str]]:
    """Return (stage_name, resource, description) in execution order."""
    stages: list[tuple[str, str, str]] = []
    start = from_stage if from_stage else "masks"
    if start not in STAGE_ORDER:
        raise ValueError(f"unknown stage {from_stage!r}; use one of {', '.join(STAGE_ORDER)}")

    include_masks = start == "masks" and not unmasked
    include_sfm_mvs = start == "masks"
    include_sfm = start == "sfm"
    include_mvs = start in ("sfm", "mvs")
    include_scale = start in ("masks", "sfm", "mvs", "scale")
    include_post = True

    if include_masks:
        stages.append(("masks", "sam3", "SAM 3 strict binary masks + raw mask gate"))
    if include_sfm_mvs:
        stages.append(("sfm_mvs", "sfm_mvs", "COLMAP SfM + turntable gate + OpenMVS dense/refine"))
    elif include_sfm:
        stages.append(("sfm", "sfm", "standalone COLMAP SfM + undistortion (resume)"))
    if include_mvs and start != "masks":
        stages.append(("mvs", "mvs", "standalone OpenMVS dense/refine (resume)"))
    if with_colmap_mesh and start in ("masks", "sfm", "mvs"):
        stages.append(("colmap_mesh", "colmap_mesh", "optional COLMAP mesh route"))
    if with_milo and start in ("masks", "sfm", "mvs"):
        stages.append(("milo", "milo", "optional MILo 3DGS stage"))
    if include_scale:
        stages.append(("scale", "scale", "metric scale (seasonal plate / board) + scale gate"))
    if include_post:
        stages.append(("post", "post", "texture + split + patch + QA + depth cleanup"))
    return stages


def _build_scripts_and_stages(
    capture: str,
    *,
    plate: str,
    from_stage: str,
    unmasked: bool,
    with_colmap_mesh: bool,
    with_milo: bool,
    epipolar_error: float | int,
    allow_bent: bool,
    kind: str = "run",
) -> tuple[list[StagePlan], dict[str, str], list[dict[str, Any]]]:
    selection = _stage_selection(
        from_stage, unmasked=unmasked, with_colmap_mesh=with_colmap_mesh,
        with_milo=with_milo, kind=kind,
    )
    scripts: dict[str, str] = {}
    stages: list[StagePlan] = []
    prev: str | None = None
    for name, resource, description in selection:
        script_name = f"{name}.sbatch"
        if name == "masks":
            body = _mask_body(capture, mask_set=config.DEFAULT_MASK_SET)
        elif name == "sfm_mvs":
            body = _sfm_body(
                capture, epipolar_error=epipolar_error, allow_bent=allow_bent,
                unmasked=unmasked, combined_mvs=True,
            )
        elif name == "sfm":
            body = _sfm_body(
                capture, epipolar_error=epipolar_error, allow_bent=allow_bent,
                unmasked=unmasked, combined_mvs=False,
            )
        elif name == "mvs":
            body = _mvs_body(
                capture, epipolar_error=epipolar_error, allow_bent=allow_bent,
                unmasked=unmasked,
            )
        elif name == "scale":
            body = _scale_body(
                capture, plate=plate, epipolar_error=epipolar_error,
                allow_bent=allow_bent, unmasked=unmasked,
            )
        elif name == "post":
            body = _post_body(
                capture, from_stage=from_stage if from_stage in POST_STAGES else "texture",
                epipolar_error=epipolar_error, allow_bent=allow_bent,
                unmasked=unmasked, plate=plate,
            )
        elif name == "colmap_mesh":
            body = _colmap_mesh_body(
                capture, epipolar_error=epipolar_error, allow_bent=allow_bent,
                unmasked=unmasked,
            )
        else:
            body = _milo_body(capture)
        scripts[script_name] = slurm.build_sbatch_script(
            resource, body, job_name=f"recon-{name.replace('_', '-')}"
        )
        existing = [s.name for s in stages]
        deps: list[str] = []
        if name == "scale":
            for candidate in ("sfm_mvs", "mvs", "sfm"):
                if candidate in existing:
                    deps = [candidate]
                    break
        elif name == "post":
            if "scale" in existing:
                deps = ["scale"]
            else:
                for candidate in ("sfm_mvs", "mvs", "sfm"):
                    if candidate in existing:
                        deps = [candidate]
                        break
        elif name in ("colmap_mesh", "milo"):
            for candidate in ("sfm_mvs", "mvs", "sfm"):
                if candidate in existing:
                    deps = [candidate]
                    break
        elif prev is not None:
            deps = [prev]
        stage = _stage_plan(
            name, resource=resource, script=script_name,
            depends_on=deps, description=description,
        )
        stages.append(stage)
        prev = name
    chain = [
        {
            "name": s.name,
            "job_key": s.job_key,
            "script": s.script,
            "mem": s.mem,
            "time": s.time,
            "partition": s.partition,
            "cpus": s.cpus,
            "gpus": s.gpus,
            "depends_on": list(s.depends_on),
        }
        for s in stages
    ]
    return stages, scripts, chain


def _summary_stages(stages: Sequence[StagePlan]) -> dict[str, StageState]:
    out: dict[str, StageState] = {}
    for stage in stages:
        out[stage.name] = StageState(
            state="PENDING",
            gate_status="PASS",
            gate_messages=[],
            artifacts=[],
        )
    return out


def _build_run_summary(
    *,
    run_id: str,
    capture: str,
    tag: str,
    plate: str,
    options: RunOptions,
    ticket: TicketRef,
    stages: Sequence[StagePlan],
    commit: str,
    now_utc: str,
) -> RunSummary:
    run_dir = f"{config.RUNS_DIR}/{run_id}"
    paths = RunPaths(
        run_dir=run_dir,
        work_dir=f"{run_dir}/work",
        images_dir=f"{config.DATA_ROOT}/{capture}" if capture else "",
        records_dir=f"{run_dir}/out/records",
        renders_dir=f"{run_dir}/out/renders",
        sherds_dir=f"{run_dir}/work/patched",
    )
    return RunSummary(
        schema_version="1.0",
        run_id=run_id,
        capture=capture,
        tag=tag,
        created_utc=now_utc,
        updated_utc=now_utc,
        overall_status="PENDING",
        git=GitProvenance(photogrammetry_commit=commit, milo_commit=""),
        ticket=ticket,
        paths=paths,
        options=options,
        stages=_summary_stages(stages),
    )


def _new_run_args(
    *,
    capture: str,
    plate: str,
    tag: str,
    staging_submit: str,
    ticket: str,
    options: RunOptions,
) -> list[str]:
    args = [
        config.REMOTE_ROOT,
        config.REMOTE_ROOT,
        "HEAD",
        tag,
        staging_submit,
        f"capture={capture}",
        f"plate={plate}",
        f"ticket={ticket}",
        f"from_stage={options.from_stage}",
    ]
    if options.with_milo:
        args.append("with_milo=1")
    if options.with_colmap_mesh:
        args.append("with_colmap_mesh=1")
    if options.unmasked:
        args.append("unmasked=1")
    if options.allow_bent:
        args.append("allow_bent=1")
    return args


def _shell_command(env: dict[str, str], argv: Sequence[str]) -> str:
    env_part = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    argv_part = " ".join(shlex.quote(a) for a in argv)
    return f"{env_part} {argv_part}".strip()


def build_submit_script(
    stages: Sequence[StagePlan],
    scripts: dict[str, str],
    *,
    summary: RunSummary | dict[str, Any] | None = None,
    script_dir_expr: str = '"$RUN_DIR/scripts"',
    archive_before_write: bool = False,
    stamp: str | None = None,
) -> str:
    """Build the controller sbatch that snapshots scripts and submits the chain."""
    lines = [
        "#!/usr/bin/env bash",
        "#SBATCH --job-name=recon-submit",
        "#SBATCH --account=punim2657",
        "#SBATCH --partition=sapphire",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=1",
        "#SBATCH --mem=2G",
        "#SBATCH --time=0:10:00",
        "# Generated by recon: materialises immutable stage scripts and submits the chain.",
        "set -euo pipefail",
        f"PROJECT_ROOT={config.PROJECT_ROOT}",
        'PHOTOGRAMMETRY="$PROJECT_ROOT/Photogrammetry"',
        'PIPELINE_PY="$PHOTOGRAMMETRY/envs/pipeline/bin/python"',
        ': "${RUN_DIR:?RUN_DIR must be exported by new_run.sh}"',
        'export PR_SPARTAN_RUN="$RUN_DIR"',
        'mkdir -p "$RUN_DIR/logs" "$RUN_DIR/work" "$RUN_DIR/out/records" "$RUN_DIR/out/renders" "$RUN_DIR/keep"',
        f"SCRIPT_DIR={script_dir_expr}",
        'mkdir -p "$SCRIPT_DIR"',
    ]
    if archive_before_write:
        arch_stamp = stamp or "resume"
        lines += [
            f'ARCHIVE_STAMP="{arch_stamp}"',
            'ARCHIVE_DIR="$RUN_DIR/out/archive/$ARCHIVE_STAMP"',
            'mkdir -p "$ARCHIVE_DIR"',
            'for f in run_summary.json qa_manifest.json; do',
            '  if [[ -f "$RUN_DIR/out/$f" ]]; then cp -p "$RUN_DIR/out/$f" "$ARCHIVE_DIR/$f"; fi',
            "done",
            'echo "archived prior out records to $ARCHIVE_DIR"',
        ]
    if summary is not None:
        summary_doc = summary.model_dump(mode="json") if isinstance(summary, RunSummary) else summary
        payload = json.dumps(summary_doc, indent=2, ensure_ascii=False)
        lines += [
            'cat > "$RUN_DIR/out/run_summary.json" <<\x27RECON_SUMMARY_EOF\x27',
            payload,
            "RECON_SUMMARY_EOF",
        ]
        run_json = {
            "runid": summary_doc.get("run_id", ""),
            "capture": summary_doc.get("capture", ""),
            "tag": summary_doc.get("tag", "default"),
            "commit": (summary_doc.get("git") or {}).get("photogrammetry_commit", ""),
            "ticket": summary_doc.get("ticket", {}),
            "options": summary_doc.get("options", {}),
            "created": summary_doc.get("created_utc", ""),
            "source": "recon",
        }
        lines += [
            'if [[ ! -f "$RUN_DIR/run.json" ]]; then',
            'cat > "$RUN_DIR/run.json" <<\x27RECON_RUN_JSON_EOF\x27',
            json.dumps(run_json, indent=2, ensure_ascii=False),
            "RECON_RUN_JSON_EOF",
            "fi",
        ]
    for index, stage in enumerate(stages):
        script_name = stage.script
        if script_name not in scripts:
            continue
        marker = f"RECON_STAGE_{index}_EOF"
        lines += [
            f'cat > "$SCRIPT_DIR/{script_name}" <<\x27{marker}\x27',
            scripts[script_name].rstrip("\n"),
            marker,
            f'chmod +x "$SCRIPT_DIR/{script_name}"',
        ]
    lines.append("# Submit the stage chain with afterok dependencies.")
    for stage in stages:
        var = "J_" + re.sub(r"[^A-Za-z0-9]", "_", stage.name).upper()
        dep_args = ""
        if stage.depends_on:
            deps = []
            for dep in stage.depends_on:
                dep_var = "J_" + re.sub(r"[^A-Za-z0-9]", "_", dep).upper()
                deps.append("$" + "{" + dep_var + "}")
            dep_args = ' --dependency="afterok:' + ":".join(deps) + '"'
        lines.append(
            f'{var}=$(sbatch --parsable --output="$RUN_DIR/logs/%x-%j.out"{dep_args} '
            f'--export="ALL,RUN_DIR=$RUN_DIR" "$SCRIPT_DIR/{stage.script}")'
        )
        lines.append(var + "=$" + "{" + var + "%%;*}")
        lines.append('echo "' + stage.name + ' $' + "{" + var + '}"')
    lines += [
        "{",
        '  printf "stage\\tjob_id\\n"',
    ]
    for stage in stages:
        var = "J_" + re.sub(r"[^A-Za-z0-9]", "_", stage.name).upper()
        lines.append('  printf "' + stage.name + '\\t%s\\n" "$' + "{" + var + '}"')
    lines += [
        '} > "$RUN_DIR/out/records/recon_jobs.tsv"',
        'if [[ -f "$RUN_DIR/out/run_summary.json" ]]; then',
        '  "$PIPELINE_PY" - "$RUN_DIR" <<\x27PY\x27',
        "import datetime, json, os, sys",
        "run_dir = sys.argv[1]",
        "path = os.path.join(run_dir, \x27out\x27, \x27run_summary.json\x27)",
        "try:",
        "    doc = json.load(open(path))",
        "except Exception:",
        "    doc = {}",
        "ids = {}",
        "tsv = os.path.join(run_dir, \x27out\x27, \x27records\x27, \x27recon_jobs.tsv\x27)",
        "for line in open(tsv):",
        "    parts = line.rstrip(\x27\\n\x27).split(\x27\\t\x27)",
        "    if len(parts) == 2 and parts[0] != \x27stage\x27:",
        "        ids[parts[0]] = parts[1]",
        "for stage, jid in ids.items():",
        "    entry = doc.setdefault(\x27stages\x27, {}).setdefault(stage, {})",
        "    entry[\x27job_id\x27] = jid",
        "    entry[\x27state\x27] = \x27PENDING\x27",
        "actual_id = os.path.basename(run_dir.rstrip(\x27/\x27))",
        "if actual_id:",
        "    doc[\x27run_id\x27] = actual_id",
        "    paths = doc.setdefault(\x27paths\x27, {})",
        "    paths[\x27run_dir\x27] = run_dir",
        "    paths[\x27work_dir\x27] = os.path.join(run_dir, \x27work\x27)",
        "    paths[\x27records_dir\x27] = os.path.join(run_dir, \x27out\x27, \x27records\x27)",
        "    paths[\x27renders_dir\x27] = os.path.join(run_dir, \x27out\x27, \x27renders\x27)",
        "    paths[\x27sherds_dir\x27] = os.path.join(run_dir, \x27work\x27, \x27patched\x27)",
        "doc[\x27updated_utc\x27] = datetime.datetime.now(datetime.timezone.utc).strftime(\x27%Y-%m-%dT%H:%M:%SZ\x27)",
        "tmp = path + \x27.tmp\x27",
        "with open(tmp, \x27w\x27) as fh:",
        "    json.dump(doc, fh, indent=2)",
        "    fh.write(\x27\\n\x27)",
        "os.replace(tmp, path)",
        "PY",
        "fi",
        'echo "recon chain submitted for $RUN_DIR"',
    ]
    return "\n".join(lines) + "\n"


def build_run_plan(
    capture: str,
    *,
    plate: str = "auto",
    tag: str = "default",
    from_stage: str = "masks",
    with_milo: bool = False,
    with_colmap_mesh: bool = False,
    unmasked: bool = False,
    ticket: str | None = None,
    epipolar_error: float | int = config.DEFAULT_EPIPOLAR_ERROR,
    allow_bent: bool = False,
    dry_run: bool = True,
    now: datetime | None = None,
    commit: str | None = None,
    run_id: str | None = None,
    inode_pct: float | None = None,
) -> RunPlan:
    """Build the complete, locally-validated run plan (no SSH calls)."""
    cap = normalise_capture(capture)
    if not cap:
        raise ValueError("capture path is empty")
    if plate not in config.PLATE_CHOICES:
        raise ValueError(f"plate must be one of {config.PLATE_CHOICES}")
    if from_stage not in FROM_STAGE_CHOICES:
        raise ValueError(f"from stage must be one of {FROM_STAGE_CHOICES}")
    _validate_tag(tag)
    resolved_plate = resolve_plate(cap, plate)
    options = RunOptions(
        plate=plate,  # type: ignore[arg-type]
        with_milo=bool(with_milo),
        with_colmap_mesh=bool(with_colmap_mesh),
        unmasked=bool(unmasked),
        epipolar_error=float(epipolar_error),
        allow_bent=bool(allow_bent),
        from_stage=from_stage,
    )
    sha = commit if commit is not None else _git_commit()
    dt = now or datetime.now()
    rid = run_id or planned_run_id(tag, commit=sha, now=dt)
    stages, scripts, chain = _build_scripts_and_stages(
        cap, plate=resolved_plate, from_stage=from_stage, unmasked=unmasked,
        with_colmap_mesh=with_colmap_mesh, with_milo=with_milo,
        epipolar_error=epipolar_error, allow_bent=allow_bent, kind="run",
    )
    ticket_ref = TicketRef(
        spartan_ticket=ticket_for_capture(cap, ticket),
        capture_ticket=capture_ticket_for_capture(cap),
    )
    now_utc = utc_now()
    summary = _build_run_summary(
        run_id=rid, capture=cap, tag=tag, plate=resolved_plate,
        options=options, ticket=ticket_ref, stages=stages,
        commit=sha, now_utc=now_utc,
    )
    staging_dir = f"{config.RUNS_DIR}/.staging/{rid}"
    staging_submit = f"{staging_dir}/submit.sbatch"
    new_run_args = _new_run_args(
        capture=cap, plate=resolved_plate, tag=tag,
        staging_submit=staging_submit, ticket=ticket_ref.spartan_ticket,
        options=options,
    )
    env = {"PR_SPARTAN_TICKET": ticket_ref.spartan_ticket, "PR_SPARTAN_RUN": f"{config.RUNS_DIR}/{rid}"}
    command = _shell_command(env, [NEW_RUN_SH_REMOTE, *new_run_args])
    submit_script = build_submit_script(stages, scripts, summary=summary)
    all_scripts = dict(scripts)
    all_scripts["submit.sbatch"] = submit_script
    table = slurm.resource_table()
    used_resources = {s.resource: table[s.resource] for s in stages if s.resource in table}
    quota = inode_quota_info(inode_pct)
    notes = [
        "Rabati2025/<capture>/ is strictly read-only; all outputs live under the new run directory.",
        "Dry-run made zero SSH calls and zero submissions." if dry_run else "",
        "Post stage calls python -m recon.postprocess (Ticket 10).",
    ]
    notes = [n for n in notes if n]
    return RunPlan(
        schema_version="1.0",
        kind="run",
        dry_run=dry_run,
        run_id=rid,
        capture=cap,
        tag=tag,
        plate=resolved_plate,
        plate_mode=resolved_plate,
        from_stage=from_stage,
        created_utc=now_utc,
        command=command,
        new_run_command=command,
        new_run_sh=command,
        new_run_args=new_run_args,
        submit_script=submit_script,
        new_run_script=submit_script,
        scripts=all_scripts,
        stage_scripts=scripts,
        stages=stages,
        stage_map={s.name: s for s in stages},
        slurm_chain=chain,
        slurm=chain,
        resources=table,
        resource_table=table,
        inode_quota=quota,
        inode_quota_pct=quota.get("percent"),
        ticket=ticket_ref,
        spartan_ticket=ticket_ref.spartan_ticket,
        capture_ticket=ticket_ref.capture_ticket,
        options=options,
        run_summary=summary,
        notes=notes,
    )


def build_resume_plan(
    run_id: str,
    *,
    from_stage: str = "masks",
    dry_run: bool = True,
    capture: str | None = None,
    plate: str = "auto",
    with_milo: bool = False,
    with_colmap_mesh: bool = False,
    unmasked: bool = False,
    ticket: str | None = None,
    epipolar_error: float | int = config.DEFAULT_EPIPOLAR_ERROR,
    allow_bent: bool = False,
    now: datetime | None = None,
) -> RunPlan:
    """Build a resume plan from <stage> onward, reusing existing work/ artefacts."""
    if not run_id or "/" in run_id or ".." in run_id:
        raise ValueError(f"invalid run_id {run_id!r}")
    if from_stage not in FROM_STAGE_CHOICES:
        raise ValueError(f"from stage must be one of {FROM_STAGE_CHOICES}")
    cap = normalise_capture(capture or "")
    resolved_plate = resolve_plate(cap, plate) if cap else plate
    dt = now or datetime.now()
    stamp = dt.strftime("%Y%m%d-%H%M%S")
    run_dir = f"{config.RUNS_DIR}/{run_id}"
    stages, scripts, chain = _build_scripts_and_stages(
        cap, plate=resolved_plate, from_stage=from_stage, unmasked=unmasked,
        with_colmap_mesh=with_colmap_mesh, with_milo=with_milo,
        epipolar_error=epipolar_error, allow_bent=allow_bent, kind="resume",
    )
    options = RunOptions(
        plate=plate if plate in config.PLATE_CHOICES else "auto",  # type: ignore[arg-type]
        with_milo=bool(with_milo),
        with_colmap_mesh=bool(with_colmap_mesh),
        unmasked=bool(unmasked),
        epipolar_error=float(epipolar_error),
        allow_bent=bool(allow_bent),
        from_stage=from_stage,
    )
    spartan_ticket = ticket_for_capture(cap, ticket) if cap else (ticket or "")
    ticket_ref = TicketRef(
        spartan_ticket=spartan_ticket,
        capture_ticket=capture_ticket_for_capture(cap) if cap else "",
    )
    archive_dir = f"{run_dir}/out/archive/{stamp}"
    script_dir = f"{run_dir}/scripts/resume_{stamp}"
    submit_script = build_submit_script(
        stages, scripts, summary=None,
        script_dir_expr=f'"{script_dir}"',
        archive_before_write=True, stamp=stamp,
    )
    all_scripts = dict(scripts)
    all_scripts["submit.sbatch"] = submit_script
    submit_path = f"{script_dir}/submit.sbatch"
    env = {"RUN_DIR": run_dir, "PR_SPARTAN_RUN": run_dir}
    if spartan_ticket:
        env["PR_SPARTAN_TICKET"] = spartan_ticket
    command = _shell_command(
        env,
        [
            "sbatch", "--parsable",
            f"--output={run_dir}/logs/%x-%j.out",
            submit_path,
        ],
    )
    table = slurm.resource_table()
    quota = inode_quota_info(None)
    summary = _build_run_summary(
        run_id=run_id, capture=cap, tag="resume", plate=resolved_plate,
        options=options, ticket=ticket_ref, stages=stages,
        commit="", now_utc=utc_now(),
    )
    return RunPlan(
        schema_version="1.0",
        kind="resume",
        dry_run=dry_run,
        run_id=run_id,
        capture=cap,
        tag="resume",
        plate=resolved_plate,
        plate_mode=resolved_plate,
        from_stage=from_stage,
        created_utc=utc_now(),
        command=command,
        new_run_command="",
        new_run_sh="",
        new_run_args=[],
        submit_script=submit_script,
        new_run_script=submit_script,
        scripts=all_scripts,
        stage_scripts=scripts,
        stages=stages,
        stage_map={s.name: s for s in stages},
        slurm_chain=chain,
        slurm=chain,
        resources=table,
        resource_table=table,
        inode_quota=quota,
        inode_quota_pct=quota.get("percent"),
        ticket=ticket_ref,
        spartan_ticket=ticket_ref.spartan_ticket,
        capture_ticket=ticket_ref.capture_ticket,
        options=options,
        run_summary=summary,
        archive_dir=archive_dir,
        script_dir=script_dir,
        notes=[
            f"Resume from {from_stage}; prior out/ records archived to {archive_dir}.",
            "Existing work/ artefacts are reused; only downstream stages are submitted.",
            "Dry-run made zero SSH calls and zero submissions." if dry_run else "",
        ],
    )


def plan_run(*args: Any, **kwargs: Any) -> RunPlan:
    return build_run_plan(*args, **kwargs)


def create_run_plan(*args: Any, **kwargs: Any) -> RunPlan:
    return build_run_plan(*args, **kwargs)


def plan_resume(*args: Any, **kwargs: Any) -> RunPlan:
    return build_resume_plan(*args, **kwargs)


def create_resume_plan(*args: Any, **kwargs: Any) -> RunPlan:
    return build_resume_plan(*args, **kwargs)


run_plan = build_run_plan
resume_plan = build_resume_plan
spartan_ticket_for_capture = pr_spartan_ticket = ticket_for_capture


def ticket_mapping(capture: str, ticket: str | None = None) -> dict[str, str]:
    return {
        "spartan_ticket": ticket_for_capture(capture, ticket),
        "capture_ticket": capture_ticket_for_capture(capture),
    }


def new_run_command(capture: RunPlan | str, **kwargs: Any) -> str:
    if isinstance(capture, RunPlan):
        return capture.command
    return build_run_plan(capture, **kwargs).command


build_new_run_command = generate_new_run_command = new_run_command


# --------------------------------------------------------------------------- remote submit
def build_bootstrap_script(plan: RunPlan) -> str:
    """One-shot SSH bootstrap that stages submit.sbatch and calls new_run.sh (or sbatch)."""
    submit_script = plan.scripts.get("submit.sbatch") or plan.submit_script
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"PROJECT_ROOT={config.PROJECT_ROOT}",
        'PHOTOGRAMMETRY="$PROJECT_ROOT/Photogrammetry"',
    ]
    if plan.kind == "resume":
        run_dir = f"{config.RUNS_DIR}/{plan.run_id}"
        script_dir = plan.script_dir or f"{run_dir}/scripts/resume_{plan.created_utc.replace(':', '').replace('-', '')}"
        lines += [
            f'export RUN_DIR="{run_dir}"',
            f'mkdir -p "{script_dir}"',
            f'cat > "{script_dir}/submit.sbatch" <<\x27RECON_SUBMIT_EOF\x27',
            submit_script.rstrip("\n"),
            "RECON_SUBMIT_EOF",
            f'export PR_SPARTAN_RUN="{run_dir}"',
        ]
        if plan.spartan_ticket:
            lines.append(f'export PR_SPARTAN_TICKET="{plan.spartan_ticket}"')
        lines += [
            'cd "$PROJECT_ROOT/agent/pr-workspace"',
            f'sbatch --parsable --output="{run_dir}/logs/%x-%j.out" "{script_dir}/submit.sbatch"',
        ]
    else:
        lines += [
            f'STAGING="$PROJECT_ROOT/Photogrammetry/{STAGING_REL}/{plan.run_id}"',
            'mkdir -p "$STAGING"',
            'cat > "$STAGING/submit.sbatch" <<\x27RECON_SUBMIT_EOF\x27',
            submit_script.rstrip("\n"),
            "RECON_SUBMIT_EOF",
            f'export PR_SPARTAN_TICKET="{plan.spartan_ticket}"',
            f'export PR_SPARTAN_RUN="{config.RUNS_DIR}/{plan.run_id}"',
            'cd "$PROJECT_ROOT/agent/pr-workspace"',
            "env PR_SPARTAN_TICKET=\"$PR_SPARTAN_TICKET\" PR_SPARTAN_RUN=\"$PR_SPARTAN_RUN\" \\",
            "  scripts/new_run.sh \\",
            f"  {shlex.quote(config.REMOTE_ROOT)} {shlex.quote(config.REMOTE_ROOT)} HEAD "
            f"{shlex.quote(plan.tag)} \"$STAGING/submit.sbatch\" \\",
            f"  capture={shlex.quote(plan.capture)} plate={shlex.quote(plan.plate)} "
            f"ticket={shlex.quote(plan.ticket.spartan_ticket)} from_stage={shlex.quote(plan.from_stage)}",
        ]
    return "\n".join(lines) + "\n"


def submit_plan(plan: RunPlan, client: Any | None = None) -> dict[str, Any]:
    """Submit a built plan over one one-shot SSH call (never called by --dry-run)."""
    from .ssh import SSHClient

    ssh = client or SSHClient()
    script = build_bootstrap_script(plan)
    result = ssh.run_sync(script) if hasattr(ssh, "run_sync") else None
    if result is None:
        raise RuntimeError("SSH client has no run_sync")
    return {
        "schema_version": "1.0",
        "ok": bool(getattr(result, "ok", False)),
        "returncode": getattr(result, "returncode", None),
        "stdout": getattr(result, "stdout", ""),
        "stderr": getattr(result, "stderr", ""),
        "error": getattr(result, "error", None),
        "run_id": plan.run_id,
    }


def format_plan(plan: RunPlan, *, verbose: bool = False) -> str:
    lines = [
        f"recon {plan.kind} - {plan.capture or plan.run_id}",
        f"run_id: {plan.run_id}",
        f"plate: {plan.plate}  from: {plan.from_stage}  dry_run: {plan.dry_run}",
        f"ticket: {plan.ticket.spartan_ticket}  capture_ticket: {plan.ticket.capture_ticket}",
        "",
        "command:",
        f"  {plan.command}",
        "",
        "Slurm chain:",
    ]
    for stage in plan.stages:
        deps = ",".join(stage.depends_on) or "-"
        lines.append(
            f"  {stage.name:<12} {stage.mem:<5} {stage.time:<9} {stage.partition:<18} "
            f"cpus={stage.cpus} gpus={stage.gpus} deps={deps} script={stage.script}"
        )
    lines.append("")
    lines.append(slurm.format_resource_table(plan.resource_table))
    quota = plan.inode_quota
    lines.append("")
    if quota.get("percent") is not None:
        lines.append(f"punim2657 inode quota: {quota['percent']}% ({quota.get('status')})")
    else:
        lines.append("punim2657 inode quota: unknown locally (new_run.sh enforces 95% stop)")
    if plan.archive_dir:
        lines.append(f"archive prior out/: {plan.archive_dir}")
    if verbose:
        lines.append("")
        lines.append("scripts:")
        for name, script in plan.scripts.items():
            lines.append(f"--- {name} ---")
            lines.append(script)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="recon run/resume planner (internal)")
    ap.add_argument("--capture")
    ap.add_argument("--from-stage", default="masks")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    plan = build_run_plan(args.capture or "", from_stage=args.from_stage)
    if args.json:
        print(plan.model_dump_json(indent=2))
    else:
        print(format_plan(plan))
    return 0


__all__ = [
    "STAGE_ORDER", "FROM_STAGE_CHOICES", "POST_STAGES", "NEW_RUN_SH_REMOTE",
    "capture_slug", "ticket_for_capture", "capture_ticket_for_capture",
    "resolve_plate", "planned_run_id", "build_run_plan", "build_resume_plan",
    "plan_run", "create_run_plan", "plan_resume", "create_resume_plan",
    "run_plan", "resume_plan", "ticket_mapping", "spartan_ticket_for_capture",
    "pr_spartan_ticket", "new_run_command", "build_new_run_command",
    "generate_new_run_command",
    "build_submit_script", "build_bootstrap_script", "submit_plan",
    "format_plan",
]


if __name__ == "__main__":
    raise SystemExit(main())
