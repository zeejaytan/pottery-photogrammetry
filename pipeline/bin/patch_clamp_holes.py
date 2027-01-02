#!/usr/bin/env python3
"""CLI: repair clamp holes, protruding stubs and closed-over patches on split sherds.

Usage:
  patch_clamp_holes.py --in-dir <split_sherds> --out-dir <split_sherds>/patched \\
      --mm-per-unit <F> [--config pipeline/config/pipeline_config.yaml] \\
      [--colmap-sparse <dir>] [--masks-dir <dir>] [--colmap-mm-per-unit <F>]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import defect_detect as dd
from lib import hole_patch as hp
from lib.scale_sidecar import UNREADABLE, carry_sidecar, sidecar_state


REPORT_FIELDS = [
    "sherd", "defect_id", "kind", "outcome", "failed", "method",
    "n_surfaces", "surface_kind",
    "center_x_mm", "center_y_mm", "center_z_mm",
    "rim_vertices", "perimeter_mm", "span_mm",
    "n_vertices_removed", "n_faces_removed", "removed_area_mm2",
    "protrusion_extent_mm", "worst_height_removed_mm",
    "area_added_mm2", "inferred_edge_length_mm",
    "bulge_before_mm", "bulge_after_mm", "dip_mm",
    "repaired_smoothness_rms_mm", "surrounding_face_rms_mm",
    "large", "reason",
]

LIMIT_TYPES = {
    "group_spread_deg": float,
    "surface_split_deg": float,
    "max_hole_perimeter_mm": float,
    "large_span_mm": float,
    "max_bulge_mm": float,
    "rim_trim_mm": float,
    "edge_entry_tol_mm": float,
    "min_observed_views": int,
    "visibility_max_incidence_deg": float,
    "visibility_out_of_mask_frac": float,
    "visibility_max_views": int,
    "stub_concave_dihedral_deg": float,
    "stub_min_height_mm": float,
    "stub_min_vertices": int,
    "stub_max_area_frac": float,
    "stub_collar_mm": float,
    "closed_patch_min_vertices": int,
    "closed_patch_max_area_frac": float,
    "closed_patch_min_dev_mm": float,
    "closed_patch_rms_mult": float,
    "closed_patch_min_rms_mm": float,
    "smoothness_radius_mm": float,
    "seed_mode": str,
    "magenta_cluster_radius_mm": float,
    "magenta_min_seed_faces": int,
    "magenta_min_seed_faces_no_ref": int,
    "magenta_min_seed_span_mm": float,
    "magenta_max_seed_span_mm": float,
    "magenta_max_seed_elong": float,
    "magenta_max_seed_elong_bump": float,
    "magenta_elong_bump_min_height_mm": float,
    "magenta_min_bump_height_mm": float,
    "magenta_skirt_max_dist_mm": float,
    "magenta_skirt_min_height_mm": float,
    "magenta_skirt_max_fold_deg": float,
    "thin_fin_min_edge_mm": float,
    "thin_fin_edge_mult": float,
    "thin_fin_grow_edge_mm": float,
    "thin_fin_grow_edge_mult": float,
    "thin_fin_fold_deg": float,
    "thin_fin_min_faces": int,
    "thin_fin_min_area_mm2": float,
    "thin_fin_max_min_ndot": float,
    "thin_fin_max_thickness_mm": float,
    "thin_fin_min_aspect": float,
    "thin_fin_skirt_fold_deg": float,
    "thin_fin_skirt_edge_mm": float,
    "thin_fin_skirt_max_dist_mm": float,
    "thin_fin_collar_rings": int,
    "thin_fin_max_perimeter_mm": float,
}


def _default_config_path():
    return Path(__file__).resolve().parent.parent / "config" / "pipeline_config.yaml"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Patch clamp holes, stubs and closed patches.")
    ap.add_argument("--in-dir", required=True, help="Folder of split sherd PLYs.")
    ap.add_argument("--out-dir", required=True, help="Output folder (must differ from --in-dir).")
    ap.add_argument("--mm-per-unit", type=float, default=None,
                    help="Millimetres per split-mesh coordinate unit (required, finite, > 0).")
    ap.add_argument("--config", default=str(_default_config_path()),
                    help="Pipeline configuration YAML.")
    ap.add_argument("--glob", default="*.ply",
                    help="Filename glob pattern inside --in-dir (default: *.ply).")
    ap.add_argument("--colmap-sparse", default=None, help="COLMAP sparse model directory.")
    ap.add_argument("--masks-dir", default=None, help="Surface mask directory (masks_measure/openmvs).")
    ap.add_argument("--colmap-mm-per-unit", type=float, default=None,
                    help="Millimetres per COLMAP model unit (explicit frame conversion).")
    ap.add_argument("--seed-mode", dest="seed_mode", type=str,
                    choices=["auto", "texture_magenta", "visibility", "geometry"],
                    default=None, help="Override config seed_mode.")
    ap.add_argument("--textured-obj", default=None,
                    help="OpenMVS TextureMesh OBJ with magenta unseen triangles.")
    ap.add_argument("--textured-atlas", default=None,
                    help="Texture atlas image for --textured-obj (auto-discovered if omitted).")
    ap.add_argument("--textured-mm-per-unit", type=float, default=1.0,
                    help="Millimetres per textured-OBJ coordinate unit (default 1.0).")
    ap.add_argument("--fallback-fill-open-holes",
                    action=argparse.BooleanOptionalAction,
                    default=None,
                    help="Fill pre-existing open clamp holes with C1->C0 Liepa fallback when strict edge continuation fails.")
    ap.add_argument("--trim-thin-fins",
                    action=argparse.BooleanOptionalAction,
                    default=None,
                    help="Detect and trim folded double-sided coarse OpenMVS bridging fins before closing.")
    for key, typ in LIMIT_TYPES.items():
        if key == "seed_mode":
            continue
        arg = "--" + key.replace("_", "-")
        ap.add_argument(arg, dest="limit_" + key, type=typ, default=None,
                        help="Override config limit %s." % key)
    return ap.parse_args(argv)


def _load_cfg(config_path):
    p = Path(config_path)
    with open(p, "r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    section = doc.get("patch_clamp_holes") or {}
    return dict(section)


def _sidecar_mm_per_unit(in_ply):
    state, doc = sidecar_state(in_ply)
    if state == "present" and isinstance(doc, dict):
        val = doc.get("mm_per_unit")
        if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0:
            return float(val)
    return None


def main(argv=None):
    args = parse_args(argv)
    # Validate everything before creating anything in --out-dir.
    if args.mm_per_unit is None or not math.isfinite(args.mm_per_unit) or args.mm_per_unit <= 0:
        print("ERROR: --mm-per-unit is required and must be finite and positive", file=sys.stderr)
        return 2
    in_dir = Path(args.in_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    if os.path.normcase(str(in_dir)) == os.path.normcase(str(out_dir)):
        print("ERROR: --out-dir must not resolve to --in-dir (%s)" % in_dir, file=sys.stderr)
        return 2
    if not in_dir.is_dir():
        print("ERROR: --in-dir is not a directory: %s" % in_dir, file=sys.stderr)
        return 2
    if args.colmap_mm_per_unit is not None and (
        not math.isfinite(args.colmap_mm_per_unit) or args.colmap_mm_per_unit <= 0
    ):
        print("ERROR: --colmap-mm-per-unit must be finite and positive", file=sys.stderr)
        return 2
    try:
        cfg = _load_cfg(args.config)
    except Exception as exc:
        print("ERROR: cannot read config %s: %s" % (args.config, exc), file=sys.stderr)
        return 2
    for key in LIMIT_TYPES:
        if key == "seed_mode":
            val = getattr(args, "seed_mode", None)
        else:
            val = getattr(args, "limit_" + key, None)
        if val is not None:
            cfg[key] = val
    if args.fallback_fill_open_holes is not None:
        cfg["fallback_fill_open_holes"] = bool(args.fallback_fill_open_holes)
    if args.trim_thin_fins is not None:
        cfg["trim_thin_fins"] = bool(args.trim_thin_fins)
    # Fill defaults for any missing keys.
    for key, val in hp.DEFAULTS.items():
        if key not in cfg or cfg[key] is None:
            cfg[key] = val

    # Pre-output validation of textured inputs and seed mode.
    if args.textured_obj is not None and not Path(args.textured_obj).is_file():
        print("ERROR: --textured-obj is not an existing file: %s" % args.textured_obj, file=sys.stderr)
        return 2
    if args.textured_atlas is not None and not Path(args.textured_atlas).is_file():
        print("ERROR: --textured-atlas is not an existing file: %s" % args.textured_atlas, file=sys.stderr)
        return 2
    if (args.textured_mm_per_unit is None
            or not math.isfinite(float(args.textured_mm_per_unit))
            or float(args.textured_mm_per_unit) <= 0):
        print("ERROR: --textured-mm-per-unit must be finite and positive", file=sys.stderr)
        return 2
    req_mode = str(cfg.get("seed_mode", "auto")).strip().lower()
    if req_mode == "texture_magenta" and args.textured_obj is None:
        print("ERROR: --seed-mode texture_magenta requires --textured-obj", file=sys.stderr)
        return 2

    V_src = None
    F_src = None
    src_mag_mask = None
    src_dark_mask = None
    V_src_mm = None
    if args.textured_obj is not None:
        try:
            V_src, F_src, src_mag_mask, src_dark_mask = dd.extract_magenta_face_mask_from_textured_obj(
                args.textured_obj, atlas_path=args.textured_atlas, return_dark_rubber=True
            )
        except Exception as exc:
            print("ERROR: cannot read textured OBJ %s: %s" % (args.textured_obj, exc), file=sys.stderr)
            return 2
        V_src_mm = V_src * float(args.textured_mm_per_unit)

    out_dir.mkdir(parents=True, exist_ok=True)
    in_pls = sorted(in_dir.glob(args.glob))
    all_rows = []
    any_failed = False
    failed_messages = []
    for in_ply in in_pls:
        if not in_ply.is_file():
            continue
        try:
            V, F, vattrs, fattrs = hp.load_ply_with_attributes(in_ply)
        except Exception as exc:
            print("ERROR: cannot load %s: %s" % (in_ply, exc), file=sys.stderr)
            return 1
        existing_n_views = vattrs.get("n_views") if "n_views" in vattrs else None
        sidecar_mm = _sidecar_mm_per_unit(in_ply)
        mag_mask = None
        dark_rub_mask = None
        use_magenta = (
            req_mode == "texture_magenta"
            or (req_mode == "auto" and src_mag_mask is not None)
        )
        vis = None
        if use_magenta:
            mag_mask = dd.map_magenta_faces_to_mesh(
                V * float(args.mm_per_unit), F,
                V_src_mm, F_src, src_mag_mask,
            )
            if src_dark_mask is not None:
                dark_rub_mask = dd.map_magenta_faces_to_mesh(
                    V * float(args.mm_per_unit), F,
                    V_src_mm, F_src, src_dark_mask,
                )
        elif req_mode == "geometry":
            vis = None
        else:
            try:
                if existing_n_views is not None:
                    vis = dd.compute_visibility(V=V, F=F, existing_n_views=existing_n_views)
                elif args.colmap_sparse and args.masks_dir:
                    vis = dd.compute_visibility(
                        V=V, F=F,
                        colmap_sparse=args.colmap_sparse,
                        masks_dir=args.masks_dir,
                        mm_per_unit=float(args.mm_per_unit),
                        colmap_mm_per_unit=args.colmap_mm_per_unit,
                        sidecar_mm_per_unit=sidecar_mm,
                        visibility_max_incidence_deg=float(cfg["visibility_max_incidence_deg"]),
                        visibility_max_views=int(cfg["visibility_max_views"]),
                        min_observed_views=int(cfg["min_observed_views"]),
                    )
            except Exception as exc:
                print("ERROR: visibility failed for %s: %s" % (in_ply.name, exc), file=sys.stderr)
                return 1
        try:
            result = hp.repair_mesh(
                V, F,
                mm_per_unit=float(args.mm_per_unit),
                cfg=cfg,
                visibility_result=vis,
                input_path=str(in_ply),
                magenta_face_mask=mag_mask,
                dark_rubber_face_mask=dark_rub_mask,
            )
        except Exception as exc:
            print("ERROR: repair failed for %s: %s" % (in_ply.name, exc), file=sys.stderr)
            return 1
        stem = in_ply.stem
        out_ply = out_dir / (stem + "_patched.ply")
        out_json = out_dir / (stem + "_patched.json")
        try:
            hp.write_ply_with_attributes(
                out_ply, result["V"], result["F"],
                result["vertex_attrs"], result["face_attrs"],
            )
            hp.verify_written_ply(
                out_ply, len(result["V"]), len(result["F"]),
                check_n_views=("n_views" in result["vertex_attrs"]),
                expected_vertices=result["V"],
            )
        except Exception as exc:
            print("ERROR: writing/verifying %s failed: %s" % (out_ply, exc), file=sys.stderr)
            return 1
        # Carry the scale sidecar from the parent PLY when present.
        try:
            state, msg = carry_sidecar(
                in_ply, out_ply,
                "clamp-hole patch: holes, stubs and closed-over patches repaired",
            )
            if state == UNREADABLE:
                print("WARNING: %s: %s" % (in_ply.name, msg), file=sys.stderr)
        except Exception as exc:
            print("ERROR: sidecar carry failed for %s: %s" % (in_ply.name, exc), file=sys.stderr)
            return 1
        record = result["record"]
        record["input"] = str(in_ply)
        record["output"] = str(out_ply)
        record["mm_per_unit"] = float(args.mm_per_unit)
        record["mm_per_unit_source"] = "cli"
        try:
            with open(out_json, "w", encoding="utf-8") as fh:
                json.dump(record, fh, indent=2, sort_keys=False)
                fh.write("\n")
        except Exception as exc:
            print("ERROR: cannot write %s: %s" % (out_json, exc), file=sys.stderr)
            return 1
        rows = result.get("rows", [])
        all_rows.extend(rows)
        for d in record.get("defects", []):
            if d.get("failed"):
                any_failed = True
                failed_messages.append(
                    "FAILED %s defect %s (%s): %s"
                    % (in_ply.name, d.get("id"), d.get("kind"), d.get("outcome"))
                )
    csv_path = out_dir / "patch_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in REPORT_FIELDS})
    for line in failed_messages:
        print(line)
    if any_failed:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
