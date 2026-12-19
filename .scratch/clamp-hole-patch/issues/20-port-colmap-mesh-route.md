# 20: Port the COLMAP dense + mesh route (third independent surface)

**What to build:** an optional COLMAP dense pipeline stage on the same undistorted workspace
and camera poses as OpenMVS: patch-match stereo (`geom_consistency true`) → stereo_fusion
writing `<dense>/fused.ply` under that exact name → delaunay_mesher and poisson_mesher, giving
`colmap_delaunay_mesh.ply` and `colmap_poisson_mesh.ply`. It is a third independent surface for
comparison and is off by default until run. Ported from ticket 02 row 19.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** medium 5

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/colmap_mesh.slurm:14-38` — the route and its defaults.
- `C:/PR/MILo/slurm/colmap_mesh.slurm:64-67` — turntable check before meshing.
- `C:/PR/MILo/slurm/colmap_mesh.slurm:71-87` — patch-match stereo, resumable; count geometric
  depth maps and fail if fewer than images.
- `C:/PR/MILo/slurm/colmap_mesh.slurm:89-115` — `fused.ply` exact filename and stereo_fusion;
  surface masks (`--StereoFusion.mask_path <dense>/masks/colmap`) when present (ticket 02
  row 08's COLMAP half).
- `C:/PR/MILo/slurm/colmap_mesh.slurm:121-137` — the two meshers (thresholds are tickets 21-22).

## Files

| File | Change |
|---|---|
| `pipeline/bin/run_colmap_mesh.py` | new: runs the sequence on `<work_dir>/<dense_subdir>`; checks `dense/images` exists; runs check_turntable (ticket 11) on `dense/sparse`; uses config `cache_gb` default 32; writes `fused.ply`, the two meshes; fails when the output mesh is absent |
| `pipeline/bin/pipeline_main.sh` | new stage after OpenMVS when `colmap_mesh.enabled` is true (default false); mark stage completion with its own key so resume skips it |
| `pipeline/config/pipeline_config.yaml` | `colmap_mesh:` section: `enabled: false`, `cache_gb: 32`, delaunay/poisson options from tickets 21-22, `use_surface_masks: true` |

## Edge cases

- The fused cloud MUST be `<dense>/fused.ply`; delaunay_mesher with `--input_type dense` reads
  it by convention and ignores another name.
- With fewer geometric depth maps than images, fail and say stereo did not finish; the work is
  resumable so a resubmit skips processed views.
- Surface masks are passed to stereo_fusion only when `<dense>/masks/colmap` exists; if masks
  are enabled but the directory is missing, fail rather than fusing the rig.
- With the stage disabled the pipeline is unchanged and no colmap_mesh output is touched.

## Must not change

Do not change the OpenMVS route or its outputs; do not modify the sparse model or undistorted
images; do not change the split stage.

## Acceptance

- [ ] On a test dense workspace, the stage writes `fused.ply` and both mesh files and they
  are non-empty; a mocked missing `fused.ply` fails naming the path.
- [ ] Depth-map shortfall fails with both counts.
- [ ] With `colmap_mesh.enabled: false` the pipeline runs exactly as before.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: added run_colmap_mesh.py (gate, stereo, depth count, fusion with masks and fused.ply, delaunay/poisson) and an optional Stage 2b in pipeline_main.sh behind colmap_mesh.enabled false; config added. py_compile/bash -n/yaml pass; no cluster run.
