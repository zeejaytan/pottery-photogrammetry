#!/usr/bin/env python3
"""COLMAP dense + mesh route on an undistorted workspace (MILo slurm/colmap_mesh.slurm).

patch_match_stereo -> stereo_fusion -> delaunay_mesher / poisson_mesher. Optional stage,
behind colmap_mesh.enabled in the config.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib.pipeline_utils import PipelineContext, PipelineError, run_command  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True, help="Tree work_colmap_openmvs directory")
    ap.add_argument("--config", default="pipeline/config/pipeline_config.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[COLMAP-MESH] %(message)s")
    logger = logging.getLogger("colmap_mesh")

    context = PipelineContext.from_config_path(args.config)
    work_dir = Path(args.work).resolve()
    colmap_cfg = context.config.get("colmap", {}) or {}
    env_cfg = context.config.get("environment", {}) or {}
    cm_cfg = context.config.get("colmap_mesh", {}) or {}
    colmap = env_cfg.get("colmap_executable", "colmap")
    undistort_cfg = colmap_cfg.get("image_undistorter", {}) or {}
    out_name = undistort_cfg.get("output_path", "dense")
    dense = Path(out_name)
    if not dense.is_absolute():
        dense = work_dir / dense
    if not (dense / "images").is_dir():
        raise PipelineError(f"No undistorted workspace at {dense}")

    # Turntable gate before meshing (MILo colmap_mesh.slurm:64-67).
    ref_dir = Path((colmap_cfg.get("turntable_check") or {}).get(
        "reference_dir", "pipeline/config/reference"))
    if not ref_dir.is_absolute():
        cand = context.project_root / ref_dir
        if not cand.exists():
            cand = Path(__file__).resolve().parents[2] / ref_dir
        ref_dir = cand
    tree_dir = work_dir.parent
    try:
        tree_id = str(tree_dir.resolve().relative_to(context.data_root.resolve())).replace("/", "-").replace("\\", "-")
    except ValueError:
        tree_id = f"{tree_dir.parent.name}-{tree_dir.name}"
    ref = ref_dir / f"turntable-board-{tree_id}.json"
    gate_cmd = [sys.executable, str(Path(__file__).parent / "check_turntable.py")]
    if ref.exists():
        gate_cmd += ["--reference", str(ref)]
    gate_cmd.append(str(dense / "sparse"))
    gate = run_command(gate_cmd, logger=logger, check=False)
    if gate.stdout:
        for line in gate.stdout.splitlines():
            logger.info("%s", line)
    if ref.exists() and gate.returncode != 0:
        raise PipelineError(f"Turntable check failed (status {gate.returncode}) on {dense}/sparse")
    if not ref.exists() and gate.returncode == 2:
        raise PipelineError("Turntable check says the dense workspace model is collapsed/bent")

    cache_gb = str(cm_cfg.get("cache_gb", 32))
    logger.info("patch-match stereo (cache %s GB)", cache_gb)
    run_command([
        colmap, "patch_match_stereo",
        "--workspace_path", str(dense), "--workspace_format", "COLMAP",
        "--PatchMatchStereo.geom_consistency", "true",
        "--PatchMatchStereo.cache_size", cache_gb,
        "--PatchMatchStereo.gpu_index", "0",
    ], logger=logger)

    n_img = len([p for p in (dense / "images").iterdir() if p.is_file()])
    n_depth = len(list((dense / "stereo" / "depth_maps").rglob("*.geometric.bin"))) \
        if (dense / "stereo" / "depth_maps").is_dir() else 0
    if n_depth < n_img:
        raise PipelineError(
            f"Only {n_depth} of {n_img} views have geometric depth maps; stereo did not "
            "finish (resubmit: COLMAP skips processed views)")

    logger.info("stereo fusion -> %s", dense / "fused.ply")
    fusion_cmd = [
        colmap, "stereo_fusion",
        "--workspace_path", str(dense), "--workspace_format", "COLMAP",
        "--input_type", "geometric", "--output_path", str(dense / "fused.ply"),
        "--StereoFusion.cache_size", cache_gb,
    ]
    masks_cfg = context.config.get("masks", {}) or {}
    if cm_cfg.get("use_surface_masks", True):
        mask_dir = dense / "masks" / "colmap"
        n_m = len(list(mask_dir.glob("*.png"))) if mask_dir.is_dir() else 0
        if masks_cfg.get("enabled", False) and n_m != n_img:
            raise PipelineError(
                f"Surface masks missing or incomplete for fusion: {mask_dir} has {n_m} "
                f"for {n_img} images")
        if n_m == n_img and n_m > 0:
            fusion_cmd.extend(["--StereoFusion.mask_path", str(mask_dir)])
            logger.info("fusing with %d surface masks", n_m)
        else:
            logger.info("no complete surface masks; fusing the whole workspace")
    run_command(fusion_cmd, logger=logger)
    if not (dense / "fused.ply").is_file() or (dense / "fused.ply").stat().st_size == 0:
        raise PipelineError(f"Fusion produced no fused cloud at {dense / 'fused.ply'}")

    logger.info("delaunay mesher")
    del_cmd = [
        colmap, "delaunay_mesher", "--input_path", str(dense), "--input_type", "dense",
        "--output_path", str(dense / "colmap_delaunay_mesh.ply"),
    ]
    if "delaunay_max_proj_dist" in cm_cfg:
        del_cmd += ["--DelaunayMeshing.max_proj_dist", str(cm_cfg["delaunay_max_proj_dist"])]
    run_command(del_cmd, logger=logger)

    logger.info("poisson mesher")
    pou_cmd = [
        colmap, "poisson_mesher", "--input_path", str(dense / "fused.ply"),
        "--output_path", str(dense / "colmap_poisson_mesh.ply"),
    ]
    if "poisson_depth" in cm_cfg:
        pou_cmd += ["--PoissonMeshing.depth", str(cm_cfg["poisson_depth"])]
    if "poisson_trim" in cm_cfg:
        pou_cmd += ["--PoissonMeshing.trim", str(cm_cfg["poisson_trim"])]
    run_command(pou_cmd, logger=logger)

    if not ((dense / "colmap_delaunay_mesh.ply").is_file()
            or (dense / "colmap_poisson_mesh.ply").is_file()):
        raise PipelineError("No COLMAP mesh was produced")
    logger.info("COLMAP dense/mesh route complete at %s", dense)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PipelineError as exc:
        logging.error("%s", exc)
        raise SystemExit(1)
