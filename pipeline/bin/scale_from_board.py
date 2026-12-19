#!/usr/bin/env python3
"""Scale every mesh of a tree in millimetres from the turntable marker board.

Ported from MILo slurm/scale_from_board.slurm (the board path, not the plate cross-check).
Writes <mesh>_mm.ply + .scale.json beside each present mesh; an existing _mm.ply is left
alone. A refusal leaves the tree unscaled and exits 0 (best effort, never silent).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib.pipeline_utils import PipelineContext  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tree", required=True, help="Tree path relative to data_root or absolute")
    ap.add_argument("--config", default="pipeline/config/pipeline_config.yaml")
    ap.add_argument("--dense-subdir", default=None)
    args = ap.parse_args()

    context = PipelineContext.from_config_path(args.config)
    tree_dir = Path(args.tree)
    if not tree_dir.is_absolute():
        tree_dir = (context.data_root / tree_dir).resolve()
    work_dir = tree_dir / "work_colmap_openmvs"
    undistort_cfg = (context.config.get("colmap", {}) or {}).get("image_undistorter", {}) or {}
    dense_name = args.dense_subdir or undistort_cfg.get("output_path", "dense")
    dense = Path(dense_name)
    if not dense.is_absolute():
        dense = work_dir / dense
    model = dense / "sparse"

    ref_dir = Path((context.config.get("scale", {}) or {}).get(
        "reference_dir", "pipeline/config/reference"))
    if not ref_dir.is_absolute():
        cand = context.project_root / ref_dir
        if not cand.exists():
            cand = Path(__file__).resolve().parents[2] / ref_dir
        ref_dir = cand
    try:
        tree_id = str(tree_dir.resolve().relative_to(context.data_root.resolve())).replace("/", "-").replace("\\", "-")
    except ValueError:
        tree_id = f"{tree_dir.parent.name}-{tree_dir.name}"
    ref = ref_dir / f"turntable-board-{tree_id}.json"
    if not ref.is_file():
        print(f"No board reference at {ref}; this capture has no marker board.")
        return 0

    rc_any = 0
    scaled = 0
    for name in ("scene_refined_mesh.ply", "scene_dense_mesh.ply",
                 "colmap_delaunay_mesh.ply", "colmap_poisson_mesh.ply"):
        mesh = dense / name
        if not (mesh.is_file() and mesh.stat().st_size > 0):
            continue
        out = mesh.with_name(mesh.stem + "_mm.ply")
        if out.exists() and out.stat().st_size > 0:
            print(f"  {out.name} already exists -- leaving it alone")
            continue
        print(f"\n--- {mesh.name} ---")
        r = subprocess.run([
            sys.executable, str(Path(__file__).parent / "scale_mesh.py"),
            "--mesh", str(mesh), "--out", str(out),
            "--board-reference", str(ref), "--model", str(model),
            "--capture", tree_id, "--method", mesh.stem,
        ])
        if r.returncode == 0:
            scaled += 1
        else:
            rc_any = r.returncode
    if scaled == 0:
        print("  NOTHING SCALED. Either there are no meshes yet, or scale_mesh.py refused.")
    else:
        print(f"  {scaled} mesh(es) written in millimetres with header and .scale.json provenance.")
    # Rim-independent cross-check against the blue base plate; reported, never applied.
    bm = work_dir / "base_measurement.json"
    sides = sorted(dense.glob("*_mm.scale.json"))
    print("\n=== cross-check against the blue base plate (rim-independent) ===")
    if bm.is_file() and sides:
        subprocess.run([
            sys.executable, str(Path(__file__).parent / "board_plate_crosscheck.py"),
            "--base-measurement", str(bm), "--scale-sidecar", str(sides[0]),
        ])
    else:
        print("  no plate measurement to compare against -- rim-independent check skipped.")
    # A refusal is a valid result and the chain continues unscaled (MILo scale_from_board.slurm:163-165).
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
