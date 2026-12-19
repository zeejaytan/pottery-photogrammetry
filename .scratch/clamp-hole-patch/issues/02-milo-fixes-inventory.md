# 02: List the MILo fixes this pipeline still lacks

**What to build:** one table that says, for every fix MILo's working route has and this repo's
pipeline does not, where it is in MILo, whether this repo has it, and what carrying it back
would touch. The conservator's ruling (2026-12-18): the clamp-hole patch lives in
`pottery-photogrammetry`, "with anything MILo fixed be applied back to pottery-photogrammetry
too". The lead writes one port ticket per row from this table; this ticket ports nothing.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved
**Branch:** 02-milo-fixes-inventory, in C:/PR/worktrees/pottery-photogrammetry/02
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** small 3

**Hand-over:** Sonnet — read-only comparison of two checkouts, no code written, so not a
DeepSeek code ticket

## Where to read (laptop, read-only)

- MILo's working route, `C:/PR/MILo/scripts/run_tree.sh`, and every Slurm script it submits
  (`slurm/sam3_masks.slurm`, `reconstruct_group.slurm`, `dense_from_model.slurm`,
  `scale_from_board.slurm`, `measure_base.slurm`, `colmap_mesh.slurm`; `milo_prepare.slurm`
  only for anything that is not MILo training itself). The header comment of each file lists the faults it
  fixed; `reconstruct_group.slurm` numbers them.
- MILo helpers those scripts call: `scripts/scale_sidecar.py`, `scripts/crop_mesh.py`,
  `scripts/check_turntable.py`, `scripts/scale_mesh.py`, `scripts/board_scale.py`.
- This repo: `pipeline/bin/pipeline_main.sh`, `pipeline/bin/run_colmap.py`,
  `run_openmvs.py`, `split_sherds.py`, `scale_*.py`, `pipeline/config/pipeline_config.yaml`.
- Already carried back, list it as done: the mapper keeping several models and choosing the one
  with the most photos (commit `8a23311`).

## Acceptance

- [x] A table under `## Answer` with one row per fix: what it fixes (one plain sentence), MILo
      `file:line`, this repo's `file:line` or "absent", what a port would change here (files),
      and whether it affects the split sherds the patch step reads (units, crop, masks).
- [x] Every MILo `file:line` cited was opened and read at that line; no row from memory.
- [x] No verdict on what to port first; the lead orders the port tickets.

## Must not change

Anything. Read only, both checkouts.

## Answer

Each row is one fault or fix documented in the MILo working route (`scripts/run_tree.sh`, the
Slurm scripts it submits, and the helpers those scripts call). Paths are relative to
`C:/PR/MILo` in the MILo column and to `C:/PR/pottery-photogrammetry` in the repo column.
Three rows (01-03) are already done here and are listed as the ticket asks. "Affects split
sherds" says whether the fix changes the units, crop or masks of the meshes the clamp-patch
step reads; surface rows say "surface" because they change the geometry or edge fidelity of
those meshes rather than their units/crop/masks writ large.

| # | What it fixes | MILo `file:line` | This repo `file:line` or absent | A port would change here | Affects split sherds? |
|---|---|---|---|---|---|
| 01 | **Done (commit `8a23311`).** COLMAP stopped after its first sparse model, so a tree kept a fraction of its photographs. | `slurm/reconstruct_group.slurm:20-22,368` | `pipeline/config/pipeline_config.yaml:66`; `pipeline/bin/run_colmap.py:375-392` | Nothing (already carried back). | No (solve guard). |
| 02 | **Done (commit `8a23311`).** The mapper's model was chosen by directory name (`sparse/0`) rather than by how many photographs it registered. | `slurm/reconstruct_group.slurm:23-25,376-399` | `pipeline/bin/run_colmap.py:424-433` | Nothing (already carried back). | No (solve guard). |
| 03 | **Done here another way.** Pipeline bootstrap imported `yaml` before the environment modules that provide it. | `slurm/reconstruct_group.slurm:26` | `pipeline/bin/pipeline_main.sh:98-133`; `pipeline/bin/pipeline_python.sh:5-11`; `pipeline/config/pipeline_config.yaml:29` | Nothing (already fixed by the explicit `python_interpreter`). | No (environment). |
| 04 | Background masking is always run before SfM; on A02 unmasked, the turntable solve folded (262.1° arc vs 348.4° masked). | `scripts/run_tree.sh:9,18-27`; `slurm/sam3_masks.slurm:14-30` | Absent as an automatic stage: masks are optional user `maskbuild` files auto-detected in `pipeline/bin/run_colmap.py:163-178,191-193`; `pipeline/bin/pipeline_main.sh:238-283` has only COLMAP, OpenMVS, split. | `pipeline/bin/pipeline_main.sh`, `pipeline/config/pipeline_config.yaml`, `pipeline/bin/run_colmap.py`, new mask helper/script. | Yes — masks (solve stability; removes static backdrop). |
| 05 | Two mask sets: `masks_object` (whole rig) for the camera solve and `masks_measure` (sherds + blue base, no clamps/rod/dial) for the surface; a per-capture coverage/confidence gate rejects masks unlike the known trees (coverage median 1.5-15%, best score >= 0.6). | `slurm/sam3_masks.slurm:66-103`; `scripts/run_tree.sh:185-201` | Absent: one user mask set (`masks_user`) used only by COLMAP feature extraction (`pipeline/bin/run_colmap.py:191-193`); `pipeline/lib/maskbuild_phase2.py:79,165-198` writes only `masks_user`. | New mask stage and config, `pipeline/bin/run_openmvs.py`, `pipeline/bin/run_colmap.py`. | Yes — masks (drops clamps and rod from the surface). |
| 06 | Masks silently ignored: wrong filename/extension, wrong stored-pixel dimensions or EXIF-upright copies are caught before extraction, and keypoints stored in the database are checked against the mask after extraction (COLMAP names them `<image>.JPG.png`, extension kept). | `slurm/reconstruct_group.slurm:82-89,241-273`; `scripts/check_masks.py:1-28,40-56,153-215,252` | Absent: `pipeline/bin/run_colmap.py:176-178` only counts `*.png` files and line 193 passes `--ImageReader.mask_path`; no naming/dimension/content/keypoint check. `pipeline/lib/maskbuild_phase2.py:194-196` writes `Path(image_name).stem + ".png"`, the old `<stem>.png` form `check_masks.py:49-50` flags for COLMAP. | New `check_masks` helper, `pipeline/bin/run_colmap.py`; fix `maskbuild_phase2.py` mask filename. | Yes — masks. |
| 07 | Masks must be undistorted through the ORIGINAL sparse model with the same `max_image_size` as the images; using the dense workspace's undistorted model aborts on width mismatch (`3200 vs. 5568`). Writes both naming conventions (COLMAP keeps the extension, OpenMVS strips it) and verifies them against the undistorted images. | `scripts/undistort_masks.sh:5-31,43-66`; `slurm/dense_from_model.slurm:106-118`; `slurm/milo_prepare.slurm:79-91` | Absent: no mask undistortion in this repo (`pipeline/bin/run_colmap.py:516-535` undistorts images only; `maskbuild` projects masks on the original frames). | New undistort-mask helper, `pipeline/bin/run_colmap.py`, `pipeline/bin/run_openmvs.py`. | Yes — masks. |
| 08 | Surface masks were not applied to OpenMVS densification (`--mask-path` with trailing slash and `--ignore-mask-label 0`; OpenMVS silently ignores a bad path) or COLMAP fusion (`--StereoFusion.mask_path`), so clamps fused to the sherds. | `slurm/dense_from_model.slurm:93-129,135-140`; `slurm/colmap_mesh.slurm:95-112` | Absent: `pipeline/bin/run_openmvs.py:176-204,210-243` passes no mask argument; `pipeline/config/pipeline_config.yaml:75-93` has no mask option. | `pipeline/bin/run_openmvs.py`, `pipeline/config/pipeline_config.yaml`. | Yes — masks (directly removes clamp geometry before meshing). |
| 09 | A folded or bent turntable solve passes reprojection error, so a camera-arc and frame-order gate runs after SfM; with a marker-board reference it is strict (5° tolerance, any bad frame stops the job), uses exit codes 0/1/2/3, and self-tests that the gate can fail. | `scripts/check_turntable.py:1-26,36-59,494-512`; `slurm/reconstruct_group.slurm:446-513`; `slurm/dense_from_model.slurm:66-84`; `slurm/colmap_mesh.slurm:64-67`; `slurm/milo_prepare.slurm:44-53` | Absent: no turntable check in this repo (search finds "turntable" only in comments/config); `pipeline/bin/run_colmap.py:424-434` proceeds straight from model choice to export/undistort. | `pipeline/bin/run_colmap.py`, new `check_turntable` helper, config reference path. | Yes — solve guard (a bent solve produces duplicated/misplaced sherds; A03's bent solve is the documented example). |
| 10 | A solve that registered fewer than half the photographs stops the pipeline instead of meshing a fraction of the object. | `slurm/reconstruct_group.slurm:402-412` | Absent: `pipeline/bin/run_colmap.py:397-433` only requires some model and logs the model sizes. | `pipeline/bin/run_colmap.py`. | No (solve guard). |
| 11 | High-resolution two-view geometry: epipolar `max_error 10` and `compute_relative_pose 1` in exhaustive matching. | `slurm/reconstruct_group.slurm:73-75,278-297` | Absent: `pipeline/bin/run_colmap.py:328-358` passes only use_gpu, gpu_index, guided_matching, num_threads; `pipeline/config/pipeline_config.yaml:53-57`. | `pipeline/bin/run_colmap.py`, `pipeline/config/pipeline_config.yaml`. | No (SfM quality). |
| 12 | Affine-covariant SIFT (`estimate_affine_shape 1`) for sherds seen edge-on and foreshortened. | `slurm/reconstruct_group.slurm:76-81,259` | Absent: `pipeline/bin/run_colmap.py:202-233` has no affine-shape flag; `pipeline/config/pipeline_config.yaml:46-52`. | `pipeline/bin/run_colmap.py`, `pipeline/config/pipeline_config.yaml`. | No (SfM quality). |
| 13 | COLMAP 4.x split the CLI option names (`FeatureExtraction.*`, `FeatureMatching.*`, `SiftExtraction.*`, `SiftMatching.*`); the 3.9 names abort 4.1.1 and look like a crash. | `slurm/reconstruct_group.slurm:234-259,292-297` | Absent but current repo is pinned to `COLMAP/3.9-CUDA-11.7.0` (`pipeline/config/pipeline_config.yaml:40`) and uses the 3.9 names in `pipeline/bin/run_colmap.py:202-233,304-355`. | `pipeline/bin/run_colmap.py`, `pipeline/config/pipeline_config.yaml` only if COLMAP is upgraded to 4.x. | No (version compatibility). |
| 14 | COLMAP 4.1.1 segfaults in exit handlers after doing its work; MILo ignores the shutdown crash and judges by the produced artefacts. | `slurm/reconstruct_group.slurm:168-192`; `slurm/dense_from_model.slurm:47-55,159-161` | Absent: `pipeline/lib/pipeline_utils.py:107-112` raises on any non-zero exit; `pipeline/bin/run_colmap.py:238` calls it for feature extraction. | `pipeline/lib/pipeline_utils.py`, `pipeline/bin/run_colmap.py` (only relevant with COLMAP 4.x). | No (version compatibility). |
| 15 | Resume/extraction checks ask the database what it contains (images with features, verified pairs) instead of only testing that a file exists. | `slurm/reconstruct_group.slurm:221-231,261-273,299-304` | Partly absent: `--rebuild-from-matching` checks only image count in `pipeline/bin/run_colmap.py:124-145`; otherwise lines 148-158 delete and rebuild the database/sparse/dense workspace. | `pipeline/bin/run_colmap.py`. | No. |
| 16 | OpenMVS 2.4.0's default ROI crop discarded 5.9% of A01 dense points as clean cut-offs; `--crop-to-roi 0` on DensifyPointCloud and ReconstructMesh keeps the whole scene. | `slurm/reconstruct_group.slurm:58-67,542-556`; `slurm/dense_from_model.slurm:22-24,135-145` | Absent: `pipeline/bin/run_openmvs.py:176-204,210-243` passes no `--crop-to-roi`; `pipeline/config/pipeline_config.yaml:75-93` has no key. The build is not version-recorded here; `README.md:29` says OpenMVS 2.3+, so confirm the actual build version first. | `pipeline/bin/run_openmvs.py`, `pipeline/config/pipeline_config.yaml`. | Yes — crop (cuts the outer scene/rim). |
| 17 | RefineMesh's default `--decimate 0` (auto) discarded 63% of faces before refining, rounding off fracture edges and merging nearby sherd surfaces; `--decimate 1` disables it. | `slurm/reconstruct_group.slurm:68-72,558-562`; `slurm/dense_from_model.slurm:150-154` | Absent in practice: `pipeline/bin/run_openmvs.py:262-264` adds `--decimate` only when `refine.decimate` is set, and `pipeline/config/pipeline_config.yaml:94-102` does not set it. `README.md:90-95` says it runs with `--decimate 1`, which the code/config do not. | `pipeline/bin/run_openmvs.py`, `pipeline/config/pipeline_config.yaml`. | Yes — surface/edge fidelity (not units/crop/masks). |
| 18 | Working directory passed to every OpenMVS tool, because the scene file stores image paths relative to it. | `slurm/reconstruct_group.slurm:538-541` | Has the equivalent: `pipeline/bin/run_openmvs.py:172,204,243,283` runs every tool with `cwd=work_dir` (and `-w` on InterfaceCOLMAP at line 156-157). | Nothing. | No. |
| 19 | COLMAP's own dense+mesh route (patch-match stereo → fusion → Delaunay + Poisson) as a third independent surface; fused cloud must be named `fused.ply` because delaunay_mesher reads it by convention. | `slurm/colmap_mesh.slurm:14-38,89-93` | Absent: `pipeline/bin/pipeline_main.sh:238-283` has only COLMAP SfM, OpenMVS, split; no COLMAP dense-mesh script in `pipeline/bin/`. | `pipeline/bin/pipeline_main.sh`, new COLMAP mesh script and job, `pipeline/config/pipeline_config.yaml`. | Yes — surface (new optional mesh output; if ported). |
| 20 | DelaunayMeshing `max_proj_dist` default 20 merged 6.9M A01 points down to 270k vertices and made sherds lumpy; `5` gives 2.67M faces. | `slurm/colmap_mesh.slurm:117-124` | Absent (COLMAP dense route absent, `pipeline/bin/pipeline_main.sh:238-283`). | New COLMAP mesh script/config options. | Yes — surface (if ported). |
| 21 | PoissonMeshing depth default 13 gave 47.2M faces / 1.2 GB on A01; depth 11 gives 3.06M, and trim 12 removes Poisson's invented shell. | `slurm/colmap_mesh.slurm:127-137` | Absent (COLMAP dense route absent, `pipeline/bin/pipeline_main.sh:238-283`). | New COLMAP mesh script/config options. | Yes — surface (if ported). |
| 22 | Metric scale from the turntable marker board (16 coded targets, 40 mm lattice) preferred over the blue base plate; the scale-free ratio test shows the plate's clicked corner is wrong by 3.16%, and `board_scale.py` refuses to guess the printed pitch without `--pitch-nominal`, emitting a correction factor only then. | `scripts/board_scale.py:1-49,108-132,289-300,423-429`; `scripts/run_tree.sh:182-201`; `slurm/scale_from_board.slurm:13-36`; `scripts/scale_mesh.py:76-156` | Absent: repo has only manual scale, interactive ArUco scale and disabled coded-target config (`pipeline/config/pipeline_config.yaml:119-155`); no board reference or `board_scale` script in `docs/` or `pipeline/`. | New `board_scale` helper, new scale job/script, `pipeline/config/pipeline_config.yaml`. | Yes — units. |
| 23 | Scaling refuses when the solve disagrees with its marker board, when a reference belongs to another capture (frame names do not match), or when the reference has no `scale.correction_factor`. | `scripts/scale_mesh.py:93-127`; `slurm/scale_from_board.slurm:25-29` | Absent for boards: manual scale checks only that two measurements agree within 2% (`pipeline/lib/manual_scale.py:191-208`; `pipeline/config/pipeline_config.yaml:145`). | `pipeline/bin/scale_apply.py`, new mesh-scale script. | Yes — units. |
| 24 | `scale_mesh.py` writes a new millimetre mesh with the factor and provenance in the PLY header plus `<mesh>.scale.json` sidecar, streams the binary preserving extra vertex properties/layout, refuses a mesh already scaled (header comment, present sidecar, or damaged sidecar), and leaves the original untouched. | `scripts/scale_mesh.py:1-17,188-278`; `scripts/scale_sidecar.py:1-33,55-59,95-110`; `slurm/scale_from_board.slurm:66-102` | Absent: repo scales the sparse model with `model_transformer` (`pipeline/lib/manual_scale.py:225-258`), writes only text logs (`pipeline/lib/manual_scale.py:303-351`), and PLY exports go through trimesh (`pipeline/lib/mesh_io.py:32,61`), which drops header comments; no `.scale.json` writer exists. | New scale helper, `pipeline/lib/manual_scale.py`, `pipeline/bin/scale_apply.py`, `pipeline/bin/scale_aruco.py`, `pipeline/bin/scale_export.py`, config. | Yes — units. |
| 25 | A derived mesh (crop/split) keeps its parent's scale statement as a sidecar. Three states (present/absent/unreadable) are distinct; a damaged sidecar refuses before writing; provenance is carried, never invented; a stale sidecar beside an output is removed. | `scripts/scale_sidecar.py:161-240`; `scripts/crop_mesh.py:20-26,73-78,110-124` | Absent: `pipeline/bin/split_sherds.py:311-316` writes components through `pipeline/lib/mesh_splitter.py:267` and `pipeline/lib/mesh_io.py:61` (trimesh PLY, header comments dropped); manifest `pipeline/bin/split_sherds.py:81-99` records no units; no sidecar exists. | `pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/lib/mesh_io.py`, new `scale_sidecar` port. | Yes — units (split sherds currently lose any scale record). |
| 26 | Rim-independent cross-check of the board against the blue plate: 190 - 130 = 60 mm cancels the rim; reported, never applied. | `slurm/scale_from_board.slurm:31-36,104-160` | Absent: no plate measurement or board cross-check in `pipeline/bin/scale_*.py` or `pipeline/config/pipeline_config.yaml:139-155`. | New scale job/script, config. | Yes — units (check only). |
| 27 | Automatic blue-base-plate scale: SAM3 isolates the plate, both sparse and dense clouds are measured, a fit is refused unless the top face has the 1.462 aspect ratio (5% tolerance) and its two edge factors agree within 2%; best-effort exit 0 and measurement file written. | `scripts/measure_base.py:1-43,53-55,242-247`; `slurm/measure_base.slurm:18-22,46-67` | Absent: repo has only manual measurement and interactive ArUco (`pipeline/config/pipeline_config.yaml:139-155`; `pipeline/bin/scale_apply.py:1-24`; `pipeline/bin/scale_aruco.py:1-18`). | New plate-measure script/job, `pipeline/lib/manual_scale.py`, config. | Yes — units. |
| 28 | Crop a mesh to the union bounding box of reference meshes, keeping faces by centroid and refusing before writing when the overlap is tiny (frame mismatch) or the parent sidecar is unreadable; carries the sidecar. | `scripts/crop_mesh.py:1-26,73-99,110-124` | Absent: repo splits by connected components only (`pipeline/bin/split_sherds.py:251-267`); no crop tool. | New helper if cropped boxes are wanted for patches, plus `split_sherds` sidecar carry (row 25). | Yes — crop and units. |
| 29 | Orchestration guards: `--from` resume refuses unless its prerequisite is on disk, `--skip-masks` checks both mask sets exist for every photograph, and the script refuses to submit from a dirty Spartan checkout before pulling. | `scripts/run_tree.sh:29-39,96-106,113-143` | Absent as a route: `pipeline/bin/pipeline_main.sh:187-227` has per-stage resume flags but no `--from` prerequisite checks; `pipeline/bin/submit_single.sh:1-36` has no dirty-checkout check. | `pipeline/bin/pipeline_main.sh`, `pipeline/bin/submit_single.sh`, new orchestration script if adopted. | No (operating guard). |

## Comments

- 2026-12-19, T3 Code / OpenCode Go (`opencode-go/deepseek-v4.1-flash`): read-only comparison done;
  every MILo Slurm script and helper named in the ticket and every repo pipeline file named was
  opened and read at the cited lines. No file outside this ticket was changed. MILo's
  `milo_prepare.slurm` training-only comments were left out as instructed; its non-training
  fixes that are in the table are row 07 (shared mask undistortion on the original model) and
  row 09 (turntable check before training).
- `verified: git -C C:/PR/worktrees/pottery-photogrammetry/02 status --short -> only this ticket
  file modified (checked before commit)`.
- 2026-12-19: the lead's port tickets are issues 06-30, one per open row of the table
  (rows 01-03 done, row 18 equivalent present). 23 are resolved and merged (branch 06-port-sam3-mask-stage commit bcca9bf; ticket 13 merged later); 15 and 16 remain needs-info pending a decision to upgrade COLMAP from the pinned 3.9 to 4.x.
