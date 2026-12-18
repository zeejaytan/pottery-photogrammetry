# 01: Count and classify the open holes on A03's split sherds

**What to build:** a measured answer to "how many open holes does a real cropped sherd carry,
how big are they in mm, and how many touch a break edge?", with a picture of every hole, before
any patch code is written. One small probe script and one Slurm job; no pipeline change.

**Answers:** U23

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

**Worker:** unassigned

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Input (read-only, on Spartan)

Capture `17062025/A03`, the correct (unbent) solve, two dense runs of the same photographs:

| Route | Mesh | Units |
|---|---|---|
| plain masks | `/data/gpfs/projects/punim2657/Rabati2025/17062025/A03/work_colmap_openmvs/dense_fixed/scene_refined_mesh.ply` | reconstruction units; `scene_refined_mm.scale.json` beside it gives `mm_per_unit` 373.733 (blue base top face 190 x 130 mm, ~1 % precision) |
| eroded masks | `.../A03/work_colmap_openmvs/dense_eroded/scene_refined_mesh.ply` | no scale record of its own |

Never write into either folder. All outputs go to a run directory (below).

## What to do

1. **Probe script** `scripts/experiments/hole_census.py`, run in
   `/data/gpfs/projects/punim2657/MILo/envs/milo` (trimesh 4.6.8, the same pin as
   `pipeline/requirements.txt`, plus PIL for the pictures; check `import scipy, PIL` there first
   and report if either is missing). For each sherd PLY in a folder, with
   `--mm-per-unit <float>` required, write one CSV row per boundary loop:
   - `sherd, loop_id, n_rim_vertices, perimeter_mm, largest_empty_circle_mm, area_estimate_mm2,
     flip_frac, near_fold_mm, centre_x_mm, centre_y_mm, centre_z_mm, is_outline`
   - `largest_empty_circle_mm`: diameter of the largest circle inside the rim polygon after
     projecting the rim onto its least-squares plane (scipy Voronoi of densely resampled rim
     points, keep vertices inside the polygon, largest distance to the rim, times 2).
   - `flip_frac`: share of rim vertices whose vertex normal is more than 90° from the mean rim
     normal.
   - `near_fold_mm`: distance from the nearest rim vertex to the nearest vertex whose steepest
     adjacent dihedral angle exceeds 60° (the definition in `scripts/experiments/render_fold.py`
     `vertex_fold_deg`), excluding fold vertices that are themselves on that rim.
   - `is_outline`: true for the loop with the longest perimeter when the sherd is an open
     surface (its own outline, not a hole).
   - Also write `<sherd>_loops.ply`: the sherd with rim vertices coloured red (outline blue),
     for CloudCompare.
2. **Split each mesh** with the existing `pipeline/bin/split_sherds.py` (default thresholds)
   into the run directory, after scaling a copy to mm. For the eroded run, first check it is in
   the same frame and units as the plain run: their bounding boxes must agree within 1 % on all
   three axes; if they do not, stop and report rather than reuse the factor.
3. **Run on a compute node**, not the login node: one CPU Slurm job, submitted through
   `scripts/remote/pull_and_sbatch.sh`, polled with `C:/PR/scripts/slurm_poll.sh <JOBID>` to a
   final state. Run directory `Photogrammetry/runs/<YYYYMMDD-HHMM>_<git7>_hole-census/`
   (`run.json`, `submit.sbatch`, `logs/`, `out/`).
4. **Renders, written by the same script:** one close-up per hole that is not an outline, and
   one whole-sherd view per sherd with every rim drawn. MILo's `scripts/render_mesh.py` draws
   whole meshes only, so copy its `view()` z-buffer splat (orthographic, shaded by normal; cite
   the source line in a comment) and use it here: for a close-up, keep the vertices within
   3x the hole's largest-empty-circle radius of its centre, look along the rim's mean normal,
   paint rim vertices red, and print `sherd, loop_id, largest_empty_circle_mm, flip_frac,
   near_fold_mm` and a 5 mm scale bar on the image. Fetch the CSVs and PNGs into
   `pottery-photogrammetry/artifacts/clamp-hole-patch/01/`.

## Acceptance

- [ ] `hole_census.csv` for both routes in the run's `out/`, and the run id written here.
- [ ] A worked check on one hole: perimeter and largest empty circle recomputed by hand from
      its rim vertices, written here with the numbers.
- [ ] Summary written here, per route: sherds, holes (outlines excluded), holes ≤ 8 mm, holes
      with `flip_frac` > 10 %, holes with `near_fold_mm` < 2 mm. No verdict on thresholds;
      the lead reads the renders and sets them in ticket 03.
- [ ] Final `sacct` State/ExitCode of every job recorded below.
- [ ] Code tickets: branch merged into main and pushed, no job still running from it,
      worktree removed, branch deleted locally and on GitHub

## Must not change

`pipeline/` (read and call only), anything under `Rabati2025/`, MILo's checkout.

## Comments
