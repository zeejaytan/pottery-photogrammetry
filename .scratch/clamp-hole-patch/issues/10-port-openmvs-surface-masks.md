# 10: Apply the surface masks to OpenMVS densification

**What to build:** OpenMVS `DensifyPointCloud` receives the undistorted `masks_measure` masks
so clamps, rod and dial are excluded from the surface before meshing; a missing or badly
named mask directory fails instead of running unmasked. Ported from ticket 02 row 08 (the
OpenMVS half; the COLMAP fusion half is part of ticket 20).

**Answers:** none

**Blocked by:** 07, 09 (the mask set and its undistortion)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/dense_from_model.slurm:93-129,135-140` — surface masks are a different
  set from the solve masks; `--mask-path "<dense>/masks/openmvs/"` (trailing slash is
  load-bearing) and `--ignore-mask-label 0` on DensifyPointCloud only; OpenMVS silently
  ignores a mask path that does not resolve.
- `C:/PR/MILo/slurm/colmap_mesh.slurm:95-112` — the matching COLMAP fusion mask helper.

## Files

| File | Change |
|---|---|
| `pipeline/bin/run_openmvs.py` | for DensifyPointCloud (lines 174-204), when masks are enabled add `--mask-path <dense_dir>/masks/openmvs/` (with trailing slash) and `--ignore-mask-label 0`; fail before densifying when the directory is absent or not one `*.mask.png` per undistorted image |
| `pipeline/config/pipeline_config.yaml` | `openmvs.masks.enabled: true` (or reuse `masks.enabled`) and the mask subdirectory name |
| `pipeline/bin/run_colmap.py` / ticket 09 helper | ensure `<dense_dir>/masks/openmvs/` is the output of ticket 09 (do not duplicate) |

## Edge cases

- The trailing slash in `--mask-path` and the OpenMVS name `<stem>.mask.png` are required;
  both are checked before running so a silent unmasked run cannot happen.
- Masks are passed to DensifyPointCloud only; ReconstructMesh and RefineMesh do not take
  them in the MILo route.
- A tree with masks disabled keeps the old command exactly.
- The count check uses the undistorted images in `dense/images`, not the original tree.

## Must not change

Do not add masks to ReconstructMesh or RefineMesh; do not change OpenMVS crop/decimate
(tickets 18, 19); do not run COLMAP fusion here.

## Acceptance

- [ ] The DensifyPointCloud command contains `--mask-path <dense>/masks/openmvs/` and
  `--ignore-mask-label 0` when masks are enabled.
- [ ] Missing directory, missing one mask, or a wrong-name mask fails before DensifyPointCloud
  starts.
- [ ] With masks disabled the command is byte-identical to before.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: run_openmvs.py checks dense/masks/openmvs completeness and passes --mask-path with trailing slash + --ignore-mask-label 0 to DensifyPointCloud only; config openmvs.masks added; run_colmap.py undistort-mask output root aligned to dense/masks. py_compile/yaml pass.
