#!/usr/bin/env python3
"""Run the SAM 3 background-mask stage for one tree.

Ported from MILo slurm/sam3_masks.slurm (+ scripts/sam3_masks.py). Writes the solver and
surface mask sets beside each other in the tree's work directory:
  masks_object   sherds + rig + base + dial   (solving the cameras)
  masks_measure  sherds + blue base            (building the surface)
  masks_dial / masks_sherds variants
and masks.json, overlays/ from sam3_masks.py.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib.pipeline_utils import PipelineContext, PipelineError  # noqa: E402

EXT = {".jpg", ".jpeg"}


def photographs(tree_dir: Path) -> list[Path]:
    return sorted(p for p in tree_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in EXT)


def count_pngs(d: Path) -> int:
    return len(list(d.glob("*.png"))) if d.is_dir() else 0


def check_gate(work_dir: Path, mask_cfg: dict) -> None:
    """Per-capture coverage/confidence gate (MILo sam3_masks.slurm:66-89)."""
    mj = work_dir / "masks.json"
    if not mj.exists():
        raise PipelineError(f"Missing {mj}; mask builder did not write its record")
    rows = json.loads(mj.read_text())
    if not rows:
        raise PipelineError("masks.json is empty")
    cov = [100.0 * float(r["sherd_coverage"]) for r in rows]
    best = [float(r["sherd_best"]) for r in rows]
    med_cov, med_best = st.median(cov), st.median(best)
    lo = float(mask_cfg.get("min_coverage_pct", 1.5))
    hi = float(mask_cfg.get("max_coverage_pct", 15.0))
    min_best = float(mask_cfg.get("min_best_score", 0.6))
    print(f"[masks] sherd coverage median {med_cov:.1f}% (limits {lo}-{hi}%), "
          f"best score median {med_best:.3f} (floor {min_best})")
    if med_cov < lo or med_cov > hi:
        raise PipelineError(
            "COVERAGE IS UNLIKE THE TREES ALREADY CHECKED: median %.1f%% is outside "
            "%.1f-%.1f%%; re-sweep the prompt before using these masks"
            % (med_cov, lo, hi))
    if med_best < min_best:
        raise PipelineError(
            "CONFIDENCE IS LOW: median best score %.3f is below %.2f; re-sweep the prompt"
            % (med_best, min_best))
    print("[masks] coverage and confidence are in line with the trees already checked")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tree", required=True, help="Tree path relative to data_root or absolute")
    ap.add_argument("--config", default="pipeline/config/pipeline_config.yaml")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse an existing complete mask set; fail if it is not complete")
    ap.add_argument("--overlay-every", type=int, default=None)
    args = ap.parse_args()

    context = PipelineContext.from_config_path(args.config)
    tree_dir = Path(args.tree)
    if not tree_dir.is_absolute():
        tree_dir = (context.data_root / tree_dir).resolve()
    if not tree_dir.is_dir():
        raise PipelineError(f"Tree directory not found: {tree_dir}")

    mask_cfg = context.config.get("masks", {}) or {}
    if not mask_cfg.get("enabled", True):
        print("[masks] disabled in config; skipping")
        return 0

    photos = photographs(tree_dir)
    if not photos:
        raise PipelineError(f"No photographs in {tree_dir}")
    n = len(photos)
    work_dir = tree_dir / "work_colmap_openmvs"
    work_dir.mkdir(parents=True, exist_ok=True)

    obj_dir = work_dir / mask_cfg.get("object_set", "masks_object")
    surface_dir = work_dir / mask_cfg.get("surface_set", "masks_measure")

    # A complete user maskbuild set is the explicit override for the solver set.
    user_dir = work_dir / "masks_user"
    user_complete = count_pngs(user_dir) == n
    obj_complete = count_pngs(obj_dir) == n
    surface_complete = count_pngs(surface_dir) == n

    if args.reuse:
        if not obj_complete or not surface_complete:
            raise PipelineError(
                "--reuse: mask sets are not complete for the %d photographs: "
                "%s has %d, %s has %d"
                % (n, obj_dir.name, count_pngs(obj_dir), surface_dir.name,
                   count_pngs(surface_dir)))
        check_gate(work_dir, mask_cfg)
        print(f"[masks] reusing complete mask sets: {obj_dir.name}, {surface_dir.name} ({n} each)")
        return 0

    if user_complete and obj_complete and surface_complete:
        check_gate(work_dir, mask_cfg)
        print(f"[masks] complete mask sets already present ({n} each); reusing")
        return 0

    py = mask_cfg.get("sam3_env_bin_python")
    if not py:
        py = str(Path(mask_cfg.get("sam3_env", "/data/gpfs/projects/punim2657/tools/sam3"))
                 / "bin" / "python")
    script = Path(__file__).resolve().parent / "sam3_masks.py"
    cmd = [py, str(script), "--images", str(tree_dir), "--out", str(work_dir)]
    if args.overlay_every is not None:
        cmd += ["--overlay-every", str(args.overlay_every)]
    elif "overlay_every" in mask_cfg:
        cmd += ["--overlay-every", str(mask_cfg["overlay_every"])]
    if mask_cfg.get("model"):
        cmd += ["--model", str(mask_cfg["model"])]
    print("[masks] running:", " ".join(cmd))
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    subprocess.run(cmd, check=True, env=env)

    # Verification: one mask per photograph in both sets.
    for d in (obj_dir, surface_dir):
        got = count_pngs(d)
        if got != n:
            raise PipelineError(
                f"{d.name} has {got} masks for {n} photographs -- refusing to hand on a "
                "partial mask set")
    if user_complete:
        print(f"[masks] complete masks_user set present ({n}); solver uses masks_user")

    # Per-capture coverage/confidence gate (MILo sam3_masks.slurm:66-89).
    check_gate(work_dir, mask_cfg)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PipelineError as exc:
        print(f"[masks] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
