#!/usr/bin/env python3
"""
Execute the COLMAP SfM pipeline for a single pottery-tree folder.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import struct
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lib.pipeline_utils import (
    PipelineContext,
    PipelineError,
    colmap_option_prefixes,
    get_tree_workdir,
    run_command,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute COLMAP SfM pipeline.")
    parser.add_argument(
        "tree",
        help=(
            "Path to the pottery-tree directory. "
            "Relative paths are resolved against project.data_root."
        ),
    )
    parser.add_argument(
        "--config",
        default="pipeline/config/pipeline_config.yaml",
        help="Path to pipeline configuration file.",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Reuse existing COLMAP outputs instead of overwriting.",
    )
    parser.add_argument(
        "--rebuild-from-matching",
        action="store_true",
        help="Keep database if complete, but rebuild from matching stage onwards.",
    )
    parser.add_argument(
        "--mask-path",
        help="Path to masks directory (auto-detected if masks_user/ exists in work dir).",
    )
    parser.add_argument(
        "--export-sparse",
        action="store_true",
        help="Export sparse model to PLY/TXT for manual scale measurement after mapper.",
    )
    parser.add_argument(
        "--scale-aruco",
        action="store_true",
        help="Run ArUco marker-based scale measurement after mapper (interactive).",
    )
    return parser.parse_args()


def count_registered_images(model_dir: Path) -> int:
    images_bin = model_dir / "images.bin"
    if not images_bin.exists():
        return 0
    with images_bin.open("rb") as f:
        return struct.unpack("<Q", f.read(8))[0]



def count_db_feature_images(database_path: Path) -> int:
    """Images with stored keypoints, straight from the COLMAP database; 0 if unreadable."""
    try:
        import sqlite3
        con = sqlite3.connect(str(database_path))
        n = con.execute("select count(*) from keypoints where rows>0").fetchone()[0]
        con.close()
        return int(n)
    except Exception:
        return 0


def count_db_verified_pairs(database_path: Path) -> int:
    """Geometrically verified image pairs in the COLMAP database; 0 if unreadable."""
    try:
        import sqlite3
        con = sqlite3.connect(str(database_path))
        n = con.execute("select count(*) from two_view_geometries where rows>0").fetchone()[0]
        con.close()
        return int(n)
    except Exception:
        return 0


def remove_path(path: Path) -> None:
    if path.is_file() or path.is_symlink():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[COLMAP] %(message)s")
    logger = logging.getLogger("colmap")

    context = PipelineContext.from_config_path(args.config)
    tree_dir = Path(args.tree)
    if not tree_dir.is_absolute():
        tree_dir = (context.data_root / tree_dir).resolve()

    if not tree_dir.exists():
        raise PipelineError(f"Tree directory not found: {tree_dir}")

    colmap_cfg = context.config.get("colmap", {})
    env_cfg = context.config.get("environment", {})
    colmap_exec = env_cfg.get("colmap_executable", "colmap")
    opt = colmap_option_prefixes(colmap_exec)

    work_dir = get_tree_workdir(tree_dir)
    database_path = work_dir / colmap_cfg.get("database_name", "database.db")
    sparse_dir = work_dir / colmap_cfg.get("sparse_dir", "sparse")
    undistort_cfg = colmap_cfg.get("image_undistorter", {}) or {}

    workspace_cfg = undistort_cfg.get("output_path", "dense")
    workspace_path = Path(workspace_cfg)
    if not workspace_path.is_absolute():
        workspace_path = work_dir / workspace_path

    images_cfg = undistort_cfg.get("image_path")
    if images_cfg:
        images_path = Path(images_cfg)
        if not images_path.is_absolute():
            images_path = work_dir / images_path
    else:
        images_path = workspace_path / "images"

    dense_dir = workspace_path

    # Check for coded targets configuration
    target_cfg = context.config.get("coded_targets", {})
    use_coded_targets = target_cfg.get("enabled", False)

    # Fresh run deletes and rebuilds; keep-existing / rebuild-from-matching ask the database
    # what it contains rather than trusting the file exists (MILo reconstruct_group.slurm:221-304).
    fresh = not args.keep_existing and not args.rebuild_from_matching
    run_feature = True
    run_match = True
    if not fresh and database_path.exists():
        expected_images = len([
            f for f in tree_dir.iterdir()
            if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg")
        ])
        have_feat = count_db_feature_images(database_path)
        have_pairs = count_db_verified_pairs(database_path)
        logger.info("Database has %d/%d images with keypoints and %d verified pairs",
                    have_feat, expected_images, have_pairs)
        run_feature = have_feat < expected_images
        run_match = (have_pairs <= 0) or args.rebuild_from_matching
        if not run_feature and not run_match:
            logger.info("Keeping existing complete database and directories")
    else:
        fresh = True

    # Check for user-provided masks (from maskbuild), then SAM 3 masks_object.
    mask_cfg = context.config.get("masks", {}) or {}
    n_photos = len([
        f for f in tree_dir.iterdir()
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg")
    ])
    mask_path = None

    def _complete(d: Path) -> bool:
        return d.is_dir() and len(list(d.glob("*.png"))) == n_photos

    if args.mask_path:
        mask_path = Path(args.mask_path)
        if not mask_path.is_absolute():
            mask_path = work_dir / mask_path
        if not _complete(mask_path):
            raise PipelineError(
                f"Mask directory {mask_path} does not hold one PNG per photograph "
                f"({len(list(mask_path.glob('*.png')))} of {n_photos})")
        logger.info("Using user-specified masks: %s", mask_path)
    else:
        user_mask_dir = work_dir / "masks_user"
        sam3_mask_dir = work_dir / mask_cfg.get("object_set", "masks_object")
        if _complete(user_mask_dir):
            mask_path = user_mask_dir
            logger.info("Auto-detected complete user masks: %s", mask_path)
        elif _complete(sam3_mask_dir):
            mask_path = sam3_mask_dir
            logger.info("Auto-detected complete SAM 3 masks: %s", mask_path)
        elif mask_cfg.get("enabled", False) and run_feature:
            raise PipelineError(
                "masks.enabled is true but neither masks_user nor "
                f"{sam3_mask_dir.name} holds one PNG per photograph ({n_photos}); "
                "run the mask stage (pipeline/bin/run_masks.py) first")
        elif run_feature:
            logger.warning("No complete mask directory found; solving unmasked")

    if fresh:
        if database_path.exists():
            logger.info("Removing previous database at %s", database_path)
            remove_path(database_path)
        if sparse_dir.exists():
            logger.info("Removing previous sparse reconstruction at %s", sparse_dir)
            remove_path(sparse_dir)
        if dense_dir.exists():
            logger.info("Removing previous dense workspace at %s", dense_dir)
            remove_path(dense_dir)
        sparse_dir.mkdir(parents=True, exist_ok=True)
        dense_dir.mkdir(parents=True, exist_ok=True)
        images_path.mkdir(parents=True, exist_ok=True)
    else:
        sparse_dir.mkdir(parents=True, exist_ok=True)
        dense_dir.mkdir(parents=True, exist_ok=True)
        images_path.mkdir(parents=True, exist_ok=True)

    if run_feature:
        # Step 1: Feature Extraction
        feature_cfg = colmap_cfg.get("feature_extractor", {}) or {}
        num_threads_raw = feature_cfg.get("num_threads")
        if num_threads_raw is None:
            num_threads_raw = os.environ.get("SLURM_CPUS_PER_TASK")
        if num_threads_raw is None:
            num_threads_raw = "8"
        num_threads_text = str(num_threads_raw).strip()
        if (not (num_threads_text.isascii() and num_threads_text.isdigit())
                or int(num_threads_text) <= 0):
            raise PipelineError(
                "colmap.feature_extractor.num_threads must be a positive integer, "
                f"got {num_threads_raw!r}")
        num_threads = int(num_threads_text)
        feature_cmd = [
            colmap_exec,
            "feature_extractor",
            "--database_path",
            str(database_path),
            "--image_path",
            str(tree_dir),
        ]

        # Add mask path if available, after the precondition check
        if mask_path:
            run_command([
                sys.executable, str(Path(__file__).parent / "check_masks.py"),
                "--images", str(tree_dir), "--masks", str(mask_path), "--naming", "colmap",
            ], logger=logger)
            feature_cmd.extend(["--ImageReader.mask_path", str(mask_path)])

        # Single camera flag
        if "single_camera" in feature_cfg:
            feature_cmd.extend(
                ["--ImageReader.single_camera", str(feature_cfg["single_camera"])]
            )

        # GPU settings
        if "use_gpu" in feature_cfg:
            feature_cmd.extend(
                [f"--{opt['feature_generic']}.use_gpu", str(feature_cfg["use_gpu"])]
            )
        if "gpu_index" in feature_cfg:
            feature_cmd.extend(
                [f"--{opt['feature_generic']}.gpu_index", str(feature_cfg["gpu_index"])]
            )

        # Feature density settings
        if "max_image_size" in feature_cfg:
            feature_cmd.extend(
                [f"--{opt['feature_generic']}.max_image_size", str(feature_cfg["max_image_size"])]
            )
        feature_cmd.extend(
            [f"--{opt['feature_generic']}.num_threads", str(num_threads)]
        )
        if "max_num_features" in feature_cfg:
            feature_cmd.extend(
                [f"--{opt['feature_sift']}.max_num_features", str(feature_cfg["max_num_features"])]
            )
        if "domain_size_pooling" in feature_cfg:
            feature_cmd.extend(
                [f"--{opt['feature_sift']}.domain_size_pooling", str(feature_cfg["domain_size_pooling"])]
            )
        if "estimate_affine_shape" in feature_cfg:
            feature_cmd.extend(
                [f"--{opt['feature_sift']}.estimate_affine_shape",
                 str(feature_cfg["estimate_affine_shape"])]
            )

        # Optional threshold tuning
        if "sift_peak_threshold" in feature_cfg:
            feature_cmd.extend(
                [f"--{opt['feature_sift']}.peak_threshold", str(feature_cfg["sift_peak_threshold"])]
            )
        if "sift_edge_threshold" in feature_cfg:
            feature_cmd.extend(
                [f"--{opt['feature_sift']}.edge_threshold", str(feature_cfg["sift_edge_threshold"])]
            )

        logger.info("Running feature extraction...")
        logger.debug("PATH=%s", os.environ.get("PATH", ""))
        logger.debug("LD_LIBRARY_PATH=%s", os.environ.get("LD_LIBRARY_PATH", ""))
        run_command(feature_cmd, logger=logger)
        feats = count_db_feature_images(database_path)
        if feats < n_photos:
            raise PipelineError(
                f"Feature extraction produced keypoints for only {feats} of {n_photos} "
                f"photographs in {database_path}")
        logger.info("  images with keypoints: %d of %d", feats, n_photos)
        if mask_path:
            run_command([
                sys.executable, str(Path(__file__).parent / "check_masks.py"),
                "--images", str(tree_dir), "--masks", str(mask_path),
                "--database", str(database_path), "--naming", "colmap",
            ], logger=logger)

    # Step 1.5: Coded Target Detection (if enabled)
    pairs_file = None
    if use_coded_targets:
        logger.info("Coded targets enabled")

        targets_dir = work_dir / "coded_targets"
        pairs_file = targets_dir / "pairs.txt"

        if not pairs_file.exists():
            logger.info("Running coded target detection...")
            detect_cmd = [
                sys.executable,  # Use same Python interpreter
                str(Path(__file__).parent / "detect_coded_targets.py"),
                "--images", str(tree_dir),
                "--work", str(work_dir),
                "--config", str(args.config)
            ]
            try:
                run_command(detect_cmd, logger=logger)
            except Exception as e:
                logger.warning(f"Coded target detection failed: {e}")
                logger.warning("Falling back to exhaustive matching")
                use_coded_targets = False
                pairs_file = None
        else:
            logger.info(f"Using existing pairs file: {pairs_file}")

        # Verify pairs file exists and is not empty
        if pairs_file and pairs_file.exists():
            with pairs_file.open() as f:
                pair_count = sum(1 for line in f if line.strip())
            if pair_count == 0:
                logger.warning("Pairs file is empty, falling back to exhaustive matching")
                use_coded_targets = False
                pairs_file = None
            else:
                logger.info(f"Found {pair_count} image pairs from coded targets")
        else:
            logger.warning("No pairs file generated, falling back to exhaustive matching")
            use_coded_targets = False
            pairs_file = None

    # Step 2: Feature Matching (exhaustive or target-guided)
    if run_match:
        matcher_cfg = colmap_cfg.get("exhaustive_matcher", {}) or {}

        if use_coded_targets and pairs_file and pairs_file.exists():
            # Use coded-target guided matching with matches_importer
            logger.info("Using coded-target guided matching...")

            matcher_cmd = [
                colmap_exec,
                "matches_importer",
                "--database_path",
                str(database_path),
                "--match_list_path",
                str(pairs_file),
                "--match_type",
                "pairs",
            ]

            # GPU settings
            if "use_gpu" in matcher_cfg:
                matcher_cmd.extend(
                    [f"--{opt['matching_generic']}.use_gpu", str(matcher_cfg["use_gpu"])]
                )
            if "gpu_index" in matcher_cfg:
                matcher_cmd.extend(
                    [f"--{opt['matching_generic']}.gpu_index", str(matcher_cfg["gpu_index"])]
                )

            # Guided matching
            if "guided_matching" in matcher_cfg:
                matcher_cmd.extend(
                    [f"--{opt['matching_generic']}.guided_matching", str(matcher_cfg["guided_matching"])]
                )

            logger.info("Running matches_importer with pair list...")
            run_command(matcher_cmd, logger=logger)

        else:
            # Use exhaustive matcher for turntable captures (120-170 images)
            # This ensures cross-ring connections that sequential matching often misses
            matcher_cmd = [
                colmap_exec,
                "exhaustive_matcher",
                "--database_path",
                str(database_path),
            ]

            # GPU settings
            if "use_gpu" in matcher_cfg:
                matcher_cmd.extend(
                    [f"--{opt['matching_generic']}.use_gpu", str(matcher_cfg["use_gpu"])]
                )
            if "gpu_index" in matcher_cfg:
                matcher_cmd.extend(
                    [f"--{opt['matching_generic']}.gpu_index", str(matcher_cfg["gpu_index"])]
                )

            # Guided matching - critical for turntable stability across height rings
            if "guided_matching" in matcher_cfg:
                matcher_cmd.extend(
                    [f"--{opt['matching_generic']}.guided_matching", str(matcher_cfg["guided_matching"])]
                )

            # Threading
            if "num_workers" in matcher_cfg:
                matcher_cmd.extend(
                    [f"--{opt['matching_generic']}.num_threads", str(matcher_cfg["num_workers"])]
                )

            # High-resolution two-view geometry (MILo reconstruct_group.slurm:73-75,278-297):
            # epipolar error up to 10 and relative poses computed in the matcher.
            if "two_view_max_error" in matcher_cfg:
                matcher_cmd.extend(
                    ["--TwoViewGeometry.max_error", str(matcher_cfg["two_view_max_error"])]
                )
            if "compute_relative_pose" in matcher_cfg:
                matcher_cmd.extend(
                    ["--TwoViewGeometry.compute_relative_pose",
                     str(matcher_cfg["compute_relative_pose"])]
                )

            logger.info("Running exhaustive matcher with guided matching...")
            run_command(matcher_cmd, logger=logger)

        pairs = count_db_verified_pairs(database_path)
        if pairs <= 0:
            raise PipelineError(
                f"Matching produced no geometrically verified pairs in {database_path}")
        logger.info("  geometrically verified pairs: %d", pairs)

    # Step 3: Sparse Reconstruction with relaxed thresholds for turntable captures
    if not args.keep_existing or args.rebuild_from_matching:
        mapper_cfg = colmap_cfg.get("mapper", {}) or {}
        mapper_cmd = [
            colmap_exec,
            "mapper",
            "--database_path",
            str(database_path),
            "--image_path",
            str(tree_dir),
            "--output_path",
            str(sparse_dir),
        ]

        # Map config keys to COLMAP flags
        mapper_flags = {
            "multiple_models": "--Mapper.multiple_models",
            "init_min_tri_angle": "--Mapper.init_min_tri_angle",
            "abs_pose_min_num_inliers": "--Mapper.abs_pose_min_num_inliers",
            "abs_pose_min_inlier_ratio": "--Mapper.abs_pose_min_inlier_ratio",
            "ba_refine_focal_length": "--Mapper.ba_refine_focal_length",
            "ba_refine_principal_point": "--Mapper.ba_refine_principal_point",
            "ba_refine_extra_params": "--Mapper.ba_refine_extra_params",
            "min_num_matches": "--Mapper.min_num_matches",
            "triangulation_min_angle": "--Mapper.triangulation_min_angle",
            "max_extra_reproj_error": "--Mapper.max_extra_reproj_error",
            "max_reproj_error": "--Mapper.max_reproj_error",
            "num_threads": "--Mapper.num_threads",
        }

        for key, flag in mapper_flags.items():
            if key in mapper_cfg:
                mapper_cmd.extend([flag, str(mapper_cfg[key])])

        logger.info("Running sparse mapper with turntable-optimized thresholds...")
        run_command(mapper_cmd, logger=logger)

    mapped = [d for d in sparse_dir.iterdir() if d.is_dir() and (d / "images.bin").exists()]
    if not mapped:
        raise PipelineError(
            f"No sparse model with images.bin was produced at {sparse_dir}. "
            "Check COLMAP mapper output."
        )

    # Check for multiple models (indicates registration failure)
    model_dirs = sorted([d for d in sparse_dir.iterdir() if d.is_dir()])
    if len(model_dirs) > 1:
        allow_multiple = colmap_cfg.get("mapper", {}).get("multiple_models", 1)
        msg = (
            f"WARNING: Found {len(model_dirs)} separate COLMAP models in {sparse_dir}. "
            "This indicates that not all images were registered into a single reconstruction. "
            "This will likely result in duplicate or incomplete 3D models. "
            f"Models found: {[d.name for d in model_dirs]}. "
            "Consider: (1) lowering init_min_tri_angle, (2) lowering abs_pose_min_num_inliers, "
            "(3) increasing max_num_features, or (4) improving image overlap."
        )
        if allow_multiple == 0:
            raise PipelineError(
                f"{msg}\n"
                "Set 'colmap.mapper.multiple_models: 1' in config to allow multiple models "
                "(not recommended - fix registration instead)."
            )
        else:
            logger.warning(msg)

    # Directory names are creation order, not size: sparse/0 can be a 2-image model.
    model_counts = {d: count_registered_images(d) for d in model_dirs}
    for d in model_dirs:
        logger.info("  model %s: %d registered images", d.name, model_counts[d])
    model_dir = max(model_dirs, key=lambda d: model_counts[d])
    if len(model_dirs) > 1:
        logger.warning(
            "Using the model with the most registered images: %s (%d). Others are ignored.",
            model_dir.name, model_counts[model_dir],
        )

    total_photos = len([
        f for f in tree_dir.iterdir()
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg")
    ])
    registered = count_registered_images(model_dir)
    logger.info("registered %d of %d photographs in %s", registered, total_photos, model_dir.name)
    if registered < total_photos / 2:
        raise PipelineError(
            f"Fewer than half the photographs registered: {registered} of {total_photos} "
            f"in {model_dir}. Stopping: everything downstream would reconstruct only a "
            "fraction of the object.")

    # Turntable gate: arc/frame-order, and strict marker-board reference where one exists.
    tc_cfg = colmap_cfg.get("turntable_check", {}) or {}
    ref_dir = Path(tc_cfg.get("reference_dir", "pipeline/config/reference"))
    if not ref_dir.is_absolute():
        candidate = context.project_root / ref_dir
        if not candidate.exists():
            candidate = Path(__file__).resolve().parents[2] / ref_dir
        ref_dir = candidate
    try:
        tree_id = str(tree_dir.resolve().relative_to(context.data_root.resolve())).replace("/", "-").replace("\\", "-")
    except ValueError:
        tree_id = f"{tree_dir.parent.name}-{tree_dir.name}"
    ref_path = ref_dir / f"turntable-board-{tree_id}.json"
    gate_cmd = [sys.executable, str(Path(__file__).parent / "check_turntable.py")]
    if ref_path.exists():
        gate_cmd += ["--reference", str(ref_path)]
    gate_cmd.append(str(model_dir))
    gate = run_command(gate_cmd, logger=logger, check=False)
    if gate.stdout:
        for line in gate.stdout.splitlines():
            logger.info("%s", line)
    if ref_path.exists():
        if gate.returncode == 1:
            raise PipelineError(
                "The solve disagrees with the marker board. Stopping before the dense "
                f"stage (reference {ref_path}).")
        if gate.returncode != 0:
            raise PipelineError(
                f"The marker check did not run (status {gate.returncode}) for {ref_path}; "
                "a gate that was asked for and silently skipped is worse than no gate.")
    elif gate.returncode != 0:
        logger.warning(
            "No marker board reference for %s; camera-arc check ADVISORY (status %d).",
            tree_id, gate.returncode)

    # Step 3.5: Optional sparse export for manual scaling
    if args.export_sparse:
        logger.info("Exporting sparse model for scale measurement...")
        try:
            from lib.manual_scale import export_sparse_for_measurement

            export_paths = export_sparse_for_measurement(
                work_dir=work_dir,
                sparse_path=model_dir,
                colmap_exec=colmap_exec
            )

            logger.info(f"✓ Sparse exported to PLY: {export_paths['ply']}")
            logger.info("Follow manual scale workflow:")
            logger.info("  1. Copy PLY to laptop and measure TWO known distances")
            logger.info("  2. Edit work_dir/scale/measurement.env with measurements")
            logger.info("  3. Run: python pipeline/bin/scale_apply.py --work <work_dir>")
            logger.info("  4. Continue pipeline or use dense_scaled/ for OpenMVS")

        except Exception as e:
            logger.warning(f"Sparse export failed: {e}")

    # Step 3.5b: Optional ArUco scale measurement
    if args.scale_aruco:
        logger.info("Running ArUco marker-based scale measurement...")
        try:
            scale_aruco_cmd = [
                sys.executable,
                str(Path(__file__).parent / "scale_aruco.py"),
                "--work", str(work_dir),
                "--config", str(args.config),
                "--colmap", colmap_exec
            ]
            run_command(scale_aruco_cmd, logger=logger)
            logger.info("✓ ArUco scale measurement complete")
        except Exception as e:
            logger.warning(f"ArUco scale measurement failed: {e}")
            logger.warning("Continuing without scale")

    # Step 3.6: Check for scaled sparse and use if available
    scaled_sparse = work_dir / "sparse_scaled" / "0"
    scaled_dense = work_dir / "dense_scaled"

    if scaled_sparse.exists() and not scaled_dense.exists() and not args.keep_existing:
        logger.info("Found scaled sparse model, using it for undistortion")
        logger.info(f"  Using: {scaled_sparse}")
        model_dir = scaled_sparse
        dense_dir = scaled_dense
        logger.info(f"  Output will be: {dense_dir}")

    # Step 3.7: Model Alignment (if coded targets enabled)
    if use_coded_targets and not args.keep_existing:
        logger.info("Aligning sparse model to real-world scale...")

        try:
            from lib.target_alignment import align_sparse_model, create_alignment_report

            transform_info = align_sparse_model(
                sparse_dir=model_dir,
                work_dir=work_dir,
                config_path=Path(args.config),
                colmap_exec=colmap_exec
            )

            # Save transform info
            transform_file = work_dir / "alignment_transform.json"
            import json
            with transform_file.open("w") as f:
                json.dump(transform_info, f, indent=2)

            # Create alignment report
            create_alignment_report(transform_info, work_dir)

            logger.info(f"✓ Model aligned: {transform_info.get('method', 'unknown')}")
            if transform_info.get('scale_factor'):
                logger.info(f"  Scale factor: {transform_info['scale_factor']:.6f}")

        except Exception as e:
            logger.warning(f"Model alignment failed: {e}")
            logger.warning("Continuing without alignment")

    # Step 4: Image Undistortion
    # Note: If using scaled sparse, dense_dir will be dense_scaled/
    if not args.keep_existing or args.rebuild_from_matching:
        undistort_cmd = [
            colmap_exec,
            "image_undistorter",
            "--image_path",
            str(tree_dir),
            "--input_path",
            str(model_dir),
            "--output_path",
            str(dense_dir),
        ]

        if "max_image_size" in undistort_cfg:
            undistort_cmd.extend(
                ["--max_image_size", str(undistort_cfg["max_image_size"])]
            )
        logger.info("Running image undistorter...")
        run_command(undistort_cmd, logger=logger)
        undist_imgs = (
            len([p for p in (dense_dir / "images").iterdir() if p.is_file()])
            if (dense_dir / "images").is_dir() else 0)
        if undist_imgs < n_photos or not (dense_dir / "sparse").is_dir():
            raise PipelineError(
                f"Undistortion produced {undist_imgs} images and "
                f"{'a' if (dense_dir / 'sparse').is_dir() else 'no'} sparse directory "
                f"in {dense_dir} for {n_photos} photographs")
        # Push the surface mask set through the SAME undistortion, using the ORIGINAL
        # sparse model (never dense/sparse) and the same max_image_size as the images.
        mask_cfg = context.config.get("masks", {}) or {}
        if mask_cfg.get("enabled", False):
            src_masks = work_dir / mask_cfg.get("surface_set", "masks_measure")
            if not src_masks.is_dir():
                raise PipelineError(
                    f"Masks enabled but surface mask set is missing: {src_masks}; "
                    "run the mask stage first")
            max_size = str(undistort_cfg.get("max_image_size", 6000))
            env = dict(os.environ)
            env["PYTHON"] = sys.executable
            run_command([
                "bash", str(Path(__file__).parent / "undistort_masks.sh"),
                str(src_masks), str(model_dir), str(dense_dir),
                str(dense_dir / "masks"), max_size,
            ], logger=logger, env=env)

    logger.info("COLMAP pipeline complete for %s", tree_dir.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
