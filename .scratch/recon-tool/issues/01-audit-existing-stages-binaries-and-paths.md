# 01: Audit existing stages, binaries, and hard-coded paths

**Answers:** U16

**Type:** research

**Status:** resolved

**Blocked by:** None

## Question

Catalog every stage, binary, script, config key, environment variable, and hard-coded path currently involved in running the modern photogrammetry route end to end across:

- `MILo/scripts/run_tree.sh` and `MILo/slurm/`
- `MILo/pipeline-releases/seasonal-plates-4a2563a/` (and `scale_sidecar.plate_for_capture`)
- `pottery-photogrammetry/pipeline/` (`pipeline_main.sh`, `pipeline_config.yaml`, `split_sherds.py`, `patch_clamp_holes.py`, `build_env.sh`)
- Ad-hoc run scripts (`04_post.py` / `04_post_flush.py` under `runs/20261225-*`)
- The CPU OpenMVS 2.4.0 `InterfaceCOLMAP` / `TextureMesh` build currently buried inside the December 20 `D01` run directory (`runs/20261220-1917_bd1f147_loc1103-runtree-D01-projectcache/texture-cpu-build-37361224/bin/`)

Deliver a concise inventory table identifying:
1. What should be promoted to `/data/gpfs/projects/punim2657/tools/` (with version/build metadata).
2. What should be consolidated into a single runner module inside `pottery-photogrammetry`.
3. What remains in `MILo` (and is invoked read-only when `--with-milo` or SAM 3 / plate scripts are needed).
4. Any duplicated or drifting switches (`masks_measure`, `EPIPOLAR_ERROR=4`, `--empty-color 16711935`, `--ignore-mask-label 0`, `--global-seam-leveling 0`, `--local-seam-leveling 0`, `--no-bridge-break`, `--textured-obj --seed-mode auto`) and where each currently lives.

## Answer

Read-only audit completed 2026-12-26 against laptop checkouts (`pottery-photogrammetry` `23c23ac` on `main`; `MILo` `82b2851` on `m7-alt-extractors`) and Spartan (`Photogrammetry` `f2cd852`; `MILo/repo` `2320f16` on `m7-alt-extractors`; `seasonal-plates-4a2563a` based on `488e0c2` / rev `4a2563a3`; `runs/20261225-*`; `/data/gpfs/projects/punim2657/tools/`).

> **Version skew:** Laptop `C:\PR\MILo` (`82b2851`) and Spartan `MILo/repo` (`2320f16`) are on **different revisions of `m7-alt-extractors`** (neither commit is visible in the other clone). `2320f16` defaults `run_tree.sh` to `SFM_MASK_SET=masks_measure`, `reconstruct_group.slurm` to `EPIPOLAR_ERROR=4` (incremental), and fails non-zero `check_turntable.py` unless `ALLOW_BENT=1`. Because `seasonal-plates-4a2563a/scripts/run_tree.sh` runs `git diff --quiet 488e0c2 -- slurm/reconstruct_group.slurm ...`, it **cannot currently run as an entrypoint** against `MILo/repo` at `2320f16`.

### Inventory Table

Roots: `P=/data/gpfs/projects/punim2657`, `PP=$P/Photogrammetry`, `ML=$P/MILo`, `T=$P/tools`, `SP=$ML/pipeline-releases/seasonal-plates-4a2563a`, `R25=$P/Rabati2025`, `A01R=$PP/runs/20261225-0222_f573ee2_a01-v2`, `SMK=$PP/runs/20261225-1600_7de3fe1_smoke-{M04,N01,D05}`.

| Stage / Role | Scripts & Binaries | Config Keys (`pipeline_config.yaml`) | Env Vars | Hard-Coded Paths |
|---|---|---|---|---|
| **Orchestration** | `ML/repo/scripts/run_tree.sh` (`2320f16`); `SP/scripts/run_tree.sh`; `PP/pipeline/bin/{pipeline_main,submit_single,slurm_array_job}.sh`; `SMK/scripts/deploy_smoke.sh` | `project.{root,data_root}`, `paths.log_dir`, `slurm.*`, `targets.*` | `TAG`, `SFM_MASK_SET`, `MILO_REPO`, `PIPELINE_PYTHON`, `PYTHON`, `PROJECT_ROOT{,_OVERRIDE}`, `PIPELINE_DIR{,_OVERRIDE}`, `CONFIG_PATH` | `$ML`, `$ML/repo`, `$ML/masks/$CAPTURE`, `$R25/$CAPTURE`, `$IMAGES/work_colmap_openmvs`, `$PP` (`18062026` lives under `$R25/18062026`, no `Rabati2026` dir); `run_tree.sh` needs clean git + `>=20` JPGs (`min_jpegs_per_tree: 10` in PP) |
| **Python envs** | `T/sam3/bin/python` (3.12.13, `torch 2.10.0+cu128`, `sam3 0.1.0`, `transformers 5.15.0`); `PP/envs/pipeline/bin/python` (3.9.25 via `build_env.sh` + `requirements.txt`: `cgal 6.0.1`, `trimesh 4.6.8`, `cv2 4.11.0.86`, `numpy 1.26.4`, `scipy 1.13.1`, `networkx 3.2.1`); `T/sfm/bin/python` (3.14.6); `T/sfm-4.2.1/bin/python` (3.11.18); `ML/envs/milo` | `environment.{python_interpreter,python_module,extra_modules,use_module_system}` (`GCC/11.3.0`, `OpenMPI/4.1.4`, `ICU/71.1`, `CUDA/12.8.0`) | `BASE_PYTHON`, `PIPELINE_PYTHON`, `PYTHONNOUSERSITE=1`, `PYTHONPATH` (filtered by `pipeline_python.sh` to drop `/apps/easybuild*`) | `$PP/envs/pipeline/bin/python`, `/usr/bin/python3`, `$ML/envs/milo`, `$PP/envs/{cgal_trial,pipeline.old-20261219-2306}` |
| **1. SAM 3 masks** | `ML/repo/slurm/sam3_masks.slurm` + `scripts/sam3_masks.py` (no `--capture`/grey); `SP/slurm/sam3_masks.slurm` + `scripts/sam3_masks.py` (blue/grey via `scale_sidecar.plate_for_capture`); `PP/pipeline/bin/{run_masks,sam3_masks}.py` (no grey, no `HF_HUB_*`); `SMK/scripts/00_sam3.sbatch` (+ strict `{0,255}` check) | `masks.{enabled,sam3_env,sam3_env_bin_python,model,object_set,surface_set,overlay_every,min_coverage_pct,max_coverage_pct,min_best_score}` | `MILO_REPO`, `OVERLAY_EVERY`, `HF_HUB_OFFLINE=1`, `HF_HUB_CACHE`, `PYTHONNOUSERSITE=1` | `$T/sam3`, `$ML/hf_cache/hub` (`models--facebook--sam3`), `$ML/masks/$CAPTURE/{masks_object,masks_measure,masks_sherds,masks_dial}`; `PP/run_masks.py` writes under `work_colmap_openmvs/` instead |
| **2. COLMAP SfM + arc gate** | `ML/repo/slurm/reconstruct_group.slurm` (`2320f16`); `PP/pipeline/bin/{run_colmap.sh,run_colmap.py,check_masks.py,check_turntable.py,undistort_masks.sh,binarize_masks.py}`; `A01R/scripts/01_sfm.sbatch`; `SMK/scripts/01_sfm.sbatch` (+ `make_ring_plot.py`, N01 board check); `T/sfm-4.2.1/bin/colmap` (`4.2.1`, `bd1fcf6`), legacy `T/sfm/bin/colmap` (`4.1.1`, `a0d785f`) | `environment.colmap_executable`, `colmap.{database_name,sparse_dir}`, `feature_extractor.*`, `exhaustive_matcher.{gpu_index,use_gpu,guided_matching,num_workers,two_view_max_error,compute_relative_pose}`, `mapper.*`, `turntable_check.{reference_dir,tolerance_deg}`, `image_undistorter.{image_path,output_path,max_image_size}` | `STAGE`, `MAPPER`, `EPIPOLAR_ERROR`, `AFFINE_SHAPE`, `MASK_PATH`, `FULL_RES`, `SOLVE_TAG`, `ALLOW_BENT`, `TURNTABLE_REFERENCE`, `SFM_ENV`, `COLMAP_TOOLS`, `OPENMVS_BIN`, `LD_LIBRARY_PATH` | `$T/sfm-4.2.1` (sbatch overrides), `$T/sfm` (default in `reconstruct_group.slurm` & `undistort_masks.sh`), `/apps/easybuild-2022/.../CUDA/12.8.0/targets/x86_64-linux/lib`, `$ML/repo/docs/reference/turntable-board-<date>-<tree>.json` (only `03072025-N01`, copied to `$PP/pipeline/config/reference/`) |
| **3. OpenMVS dense + refine** | `ML/repo/slurm/dense_from_model.slurm`; `PP/pipeline/bin/{run_openmvs.sh,run_openmvs.py,undistort_masks.sh,binarize_masks.py}`; `{A01R,SMK}/scripts/02_mvs.sbatch` (+ `openmvs_mask_verify.json`); CUDA bins `T/openmvs-2.4.0-colmap4.2.1/bin/OpenMVS/*` (`sfm-4.2.1` + `libcuda.so.1`), legacy `T/openmvs-2.4.0/bin/OpenMVS/*` (`sfm` + `libcuda.so.1`) | `environment.openmvs_bin_dir`, `openmvs.{cuda_device,masks.{enabled,subdir},interface.image_folder,densify.{resolution_level,number_views,number_views_fuse,crop_to_roi},reconstruct.{target_face_num,crop_to_roi},refine.{scales,decimate},cleanup.remove_depth_maps}` | `TAG`, `SURFACE_MASKS`, `MASK_SET`, `UNDIST_MAX`, `DENS_LEVEL`, `DENS_VIEWS`, `DENS_FUSE`, `TARGET_FACES`, `REFINE_SCALES`, `ALLOW_COLLAPSED`, `SFM_ENV`, `OPENMVS_BIN`, `COLMAP_TOOLS`, `LD_LIBRARY_PATH` | `$T/openmvs-2.4.0` (default in `dense_from_model.slurm`), `$T/openmvs-2.4.0-colmap4.2.1` (default in YAML & `02_mvs.sbatch`), `$ML/masks/$GROUP/masks_measure`, `$W/dense_$TAG` (MILo) vs `$W/dense` (PP) |
| **4. Scale (plate / board)** | `SP/slurm/measure_base.slurm` + `scripts/{measure_base,scale_mesh,scale_sidecar}.py` (`GREY_PLATE`, `plate_for_capture`, `--plate`, `--seg-side`, `--fuse-saved-depth`, `--reuse-plate-depth`, `APPLY_PLATE_SCALE`); `ML/repo/slurm/{measure_base,scale_from_board}.slurm`; `PP/pipeline/bin/{measure_base,scale_from_board,scale_mesh}.py` & `lib/scale_sidecar.py` (blue only); `{A01R,SMK}/scripts/03_scale.sbatch` | `scale.reference_dir`, `scale.measure_base.{views,sam3_env}`, `{manual_scale,aruco_scale,coded_targets}.*` (all disabled) | `MILO_REPO`, `PLATE_REFERENCE`, `APPLY_PLATE_SCALE`, `MEASUREMENT_WRITE_ENV`, `MEASUREMENT_OUT`, `VIEWS`, `SEG_SIDE`, `COLMAP_FOR_SCALE`, `PLATE_DEPTH_REPORT`, `SFM_ENV`, `HF_HUB_OFFLINE=1`, `HF_HUB_CACHE`, `OMP_NUM_THREADS` | `$SP`, `$T/sam3`, `$T/sfm`, `$ML/hf_cache/hub`, `$D/plate-scale-$SLURM_JOB_ID`, `$D/mesh_mm/*_mm.ply`, `$ML/base/$CAPTURE` |
| **5. CPU TextureMesh** | Buried build `$PP/runs/20261220-1917_bd1f147_loc1103-runtree-D01-projectcache/texture-cpu-build-37361224/bin/{InterfaceCOLMAP,TextureMesh}` (OpenMVS `2.4.0` `5811720`, `OpenMVS_USE_CUDA=OFF`, `OpenMP=ON`, `RPATH=$T/sfm-4.2.1/lib`, no `libcuda.so.1`); called only by `A01R/scripts/04_post{,_magfix,_polish,_flush}.py` & `SMK/scripts/04_post.py` | **None** | `OMP_NUM_THREADS`, `PYTHONDONTWRITEBYTECODE=1` | `CPU_BIN` hard-coded to Dec 20 D01 run; `TM_WORK=$DENSE/texture_cpu_work`, `TM_OUT=$DENSE/texture_mm_final` |
| **6. Split + patch + QA** | `PP/pipeline/bin/{split_sherds,split_and_validate,patch_clamp_holes}.py`; `PP/pipeline/lib/{hole_patch,defect_detect,cgal_fill,mesh_splitter,scale_sidecar}.py`; `A01R/scripts/{04_post*,04_dedup_sherd05}.py`, `SMK/scripts/{04_post,make_ring_plot}.py` | `mesh_splitter.*` (`enabled: false`), `validation.*`, `patch_clamp_holes.{enabled:true,mm_per_unit:null,seed_mode:auto,...}` (30+ thresholds) | `OMP_NUM_THREADS`, `PYTHONDONTWRITEBYTECODE=1` | `$PP/envs/pipeline/bin/python`, `$PP/pipeline/config/pipeline_config.yaml`, `$DENSE/split_sherds_mm/patched*`, `$RUN/out/{records*,renders*}` |
| **Optional: COLMAP mesh** | `ML/repo/slurm/colmap_mesh.slurm`; `PP/pipeline/bin/run_colmap_mesh.py` | `colmap_mesh.{enabled:false,cache_gb,use_surface_masks,delaunay_max_proj_dist,poisson_depth,poisson_trim}` | `CACHE_GB`, `DELAUNAY_PROJ_DIST`, `POISSON_DEPTH`, `POISSON_TRIM`, `SFM_ENV` | `$T/sfm` (default in slurm), `$D/masks/colmap`, `$D/fused.ply` |
| **Optional: MILo 3DGS** | `ML/repo/slurm/{milo_prepare,milo_train}.slurm` + `scripts/colmap_to_milo.py` | **None** | `SUBMIT_TRAINING`, `MASK_SET`, `SRC_MODEL_REL`, `UNDIST_MAX` | `$ML/envs/milo`, `$ML/data/$CAPTURE`, `$ML/output/$OUT_NAME`, `$ML/masks/$CAPTURE` |
| **Quota / run ledger** | `C:\PR\scripts\new_run.sh` (warn `80%`, stop `95%` inodes); `PP/runs/index.tsv` | None | None | Hard-coded `iuse` check in `new_run.sh`; no `00..04` sbatch invokes it |

### 1. Promote to `/data/gpfs/projects/punim2657/tools/`

Existing `$T/` contents: `openmvs-2.4.0/` (COLMAP 4.1.1, CUDA), `openmvs-2.4.0-colmap4.2.1/` (COLMAP 4.2.1, CUDA), `sam3/` (Python 3.12 + SAM 3), `sfm/` (4.1.1), `sfm-4.2.1/` (4.2.1), `src/` (`colmap`, `colmap-4.2.1`, `openMVS`, `openMVS_build`, `openMVS_build-c421`, `sam3`, `VCG`), `sam3.tar.gz`, `sfm.tar.gz`.

- **Copy (never move/delete) to `$T/openmvs-2.4.0-colmap4.2.1-cpu/bin/`:** `InterfaceCOLMAP` (`1,440,896 B`) + `TextureMesh` (`3,919,560 B`, **5.2 MB** total; optional `lib/*.a`, 14 MB) from `$PP/runs/20261220-1917_bd1f147_loc1103-runtree-D01-projectcache/texture-cpu-build-37361224/bin/`, plus `BUILD_INFO.txt`: OpenMVS `v2.4.0` (`5811720`), `Release`/`Ninja`, `OpenMVS_USE_CUDA=OFF`, `OpenMP=ON`, `CERES=OFF`, `BREAKPAD=OFF`, static OpenMVS libs, compiler `$T/sfm-4.2.1/bin/x86_64-conda-linux-gnu-g++`, `CMAKE_PREFIX_PATH=$T/sfm-4.2.1`, `OpenCV_DIR=$T/sfm-4.2.1/lib/cmake/opencv4`, `VCG_ROOT=$T/src/VCG`, `RPATH=$T/sfm-4.2.1/lib` (Boost `1.88.0`, OpenCV `413`, no `libcuda.so.1`, zero missing `ldd` libs). Keep Dec 20 run intact (Hard Rule 3).
- **Keep active:** `sfm-4.2.1/` (`4.2.1`, `bd1fcf6`), `openmvs-2.4.0-colmap4.2.1/` (`2.4.0`, `5811720`, CUDA ON), `sam3/` (`torch 2.10.0+cu128`, `sam3 0.1.0`, `transformers 5.15.0`). **Legacy fallback only:** `sfm/` (`4.1.1`), `openmvs-2.4.0/`.
- **Do not duplicate HF weights:** point `HF_HUB_CACHE=$ML/hf_cache/hub` with `HF_HUB_OFFLINE=1` to protect inode/disk quota.

### 2. Consolidate into One Runner Module in `pottery-photogrammetry`

One Spartan-side runner module (invoked one-shot via SSH + Slurm, zero daemons per Hard Rule 1) absorbing:
- **Orchestration & run layout:** replace `run_tree.sh`, `pipeline_main.sh`, `deploy_smoke.sh`, and `00..04.sbatch` with one `runs/<YYYYMMDD-HHMM>_<git7>_<tag>/` layout (`run.json`, `logs/job_status.log`, `out/{records,renders}/`), calling `new_run.sh`'s `80%`/`95%` inode stop (Hard Rule 4) and passing `SFM_ENV`, `OPENMVS_BIN`, `COLMAP_TOOLS`, and `LD_LIBRARY_PATH` from config.
- **Pre-stage gates:** raw SAM 3 strict `{0,255}` check (`00_sam3.sbatch`), undistorted OpenMVS `*.mask.png` strict `{0,255}` / `mid_px=0` / no all-255 or all-0 check (`02_mvs.sbatch`, `04_post*.py`), camera-ring plot (`make_ring_plot.py`), and `ALLOW_BENT=0` strict turntable gate (`reconstruct_group.slurm`).
- **Post-processing (replacing 5 copies of `04_post*.py`):** CPU `InterfaceCOLMAP` + `TextureMesh` (promoted `$T/openmvs-2.4.0-colmap4.2.1-cpu/bin/`), `scale_obj_preserve`, `split_sherds.py` (`--no-bridge-break`), `patch_clamp_holes.py` (`--textured-obj --seed-mode auto`), `patch_quality_metrics`, and QA renders. Parameterize output dirs (`magfix`/`polish`/`flush`), use `W`/`H` UV indexing (`7de3fe1`), and add `magenta_max_seed_elong_bump` + `magenta_elong_bump_min_height_mm` to `LIMIT_TYPES`.
- **Path & config unification:** reconcile `$W/masks_measure` + `$W/dense` (PP) vs `$ML/masks/$CAPTURE` + `$W/dense_masked` (ML); add `texture_mesh` block to `pipeline_config.yaml`; port or import `SP`'s `plate_for_capture`, `GREY_PLATE`, `HF_HUB_OFFLINE`, and grey-plate sizing (after Ticket 02).

### 3. Keep in `MILo` (Read-Only)

- **`--with-milo` 3DGS:** `ML/repo/slurm/{milo_prepare,milo_train}.slurm`, `scripts/colmap_to_milo.py`, `$ML/envs/milo`.
- **Read-only assets & interim pinned scripts:** `$ML/hf_cache/hub/models--facebook--sam3`, `$ML/repo/docs/reference/`, and pinned `SP` calls (`slurm/{sam3_masks,measure_base}.slurm`, `scripts/{sam3_masks,measure_base,scale_mesh,scale_sidecar}.py`) — not `SP/scripts/run_tree.sh` (broken `488e0c2` baseline check). Leave `ML/repo/slurm/{reconstruct_group,dense_from_model,colmap_mesh,scale_from_board}.slurm` untouched until parity.

### 4. Duplicated or Drifting Switches (17)

| Switch / Default | Values Observed | Where Each Lives |
|---|---|---|
| SfM mask set | `masks_measure` vs `masks_object` | `ML/repo` `2320f16` `run_tree.sh`, `{A01R,SMK}/01_sfm.sbatch` (`masks_measure`); laptop `MILo` `run_tree.sh`, `SP/run_tree.sh`, `PP/run_colmap.py:194` (`masks_object`). |
| `EPIPOLAR_ERROR` / `two_view_max_error` | `4` vs `10` | `ML/repo` `2320f16` `reconstruct_group.slurm:76-81` (`4` inc / `10` global), `{A01R,SMK}/01_sfm.sbatch` (`4`); laptop `MILo` `reconstruct_group.slurm:75` & `PP/pipeline_config.yaml:76` (`10`). |
| Turntable bent gate | Strict vs Advisory | `ML/repo` `2320f16` `reconstruct_group.slurm:517-531` (fails unless `ALLOW_BENT=1`); laptop `MILo` (`|| true`); `PP/run_colmap.py:552` (advisory); `dense_from_model`/`colmap_mesh.slurm` grep `COLLAPSED` only. |
| `--empty-color 16711935` | `16711935` (magenta) | Only `A01R/04_post*.py:642`, `SMK/04_post.py:603`. Absent in YAML, `run_openmvs.py`, `MILo`. |
| `--ignore-mask-label 0` | `0` | Hard-coded in `PP/run_openmvs.py:220`, `MILo/dense_from_model.slurm:117`, `A01R/04_post*.py:640`, `SMK/04_post.py:601`. |
| `--global-seam-leveling 0` / `--local-seam-leveling 0` | `0` / `0` | Only `A01R/04_post*.py:643-644`, `SMK/04_post.py:604-605` (with `--decimate 1 --close-holes 0 --max-threads 8`). |
| `--no-bridge-break` | Passed vs omitted | Passed in `A01R/04_post*.py:663`, `SMK/04_post.py:624`. Absent in YAML (`bridge_quantile: 0.995`) & `split_sherds.py` default. |
| `--textured-obj --seed-mode auto` | Passed vs silently dropped | YAML `:246` sets `seed_mode: auto`, but **`pipeline_main.sh:349` omits `--textured-obj`**. Passed only in `A01R/04_post*.py:694-697`, `SMK/04_post.py:655-658`. |
| `crop_to_roi` | `0` | YAML (`densify`/`reconstruct`), `reconstruct_group.slurm:67`, `dense_from_model.slurm:139,145`. |
| `decimate` | `1` (disabled) | YAML (`refine.decimate: 1`; `reconstruct.decimate` unset), `reconstruct_group.slurm:72`, `dense_from_model.slurm:153`, `A01R/SMK 04_post*.py:638` (TextureMesh). |
| COLMAP / OpenMVS build pair | `4.2.1` vs `4.1.1` | YAML `:42-44` & `{A01R,SMK}/{01,02}*.sbatch` (`sfm-4.2.1` + `openmvs-2.4.0-colmap4.2.1`); `MILo/repo/slurm/{reconstruct_group,dense_from_model,colmap_mesh}.slurm`, `SP/measure_base.slurm`, `PP/undistort_masks.sh:50` (`sfm` + `openmvs-2.4.0`). |
| Seasonal plate logic | `plate_for_capture` vs blue-only | Present in `SP/scripts/{scale_sidecar,sam3_masks,measure_base,scale_mesh}.py`; absent in `ML/repo/scripts/` and `PP/pipeline/{bin,lib}/`. |
| UV pixel indexing | `W`/`H` vs `W-1`/`H-1` | `A01R/04_post.py:159` (`W-1`); `A01R/04_post_{magfix,polish,flush}.py:159`, `SMK/04_post.py:151` (`W`, matching `7de3fe1`). |
| `HF_HUB_OFFLINE` / `HF_HUB_CACHE` | `1` / `$ML/hf_cache/hub` | Present in `ML/repo` & `SP` slurm wrappers; absent in `PP/run_masks.py` & `PP/sam3_masks.py`. |
| `min_jpegs_per_tree` / `UNDIST_MAX` / dense dir | `10` vs `20`; `6000` vs `3200`; `dense` vs `dense_masked` | `PP/pipeline_config.yaml` (`10`, `6000`, `dense/`) vs `ML/repo` (`20`, `3200`, `dense_masked/`). |
| Splitter script | `split_and_validate.py` vs `split_sherds.py` | `pipeline_main.sh:314` (`split_and_validate.py`, `min_vertices: 2000`, `validation_report.csv`); `04_post*.py` (`split_sherds.py`, `--min-faces 5000 --max-elongation 25.0 --no-bridge-break`, `manifest.{csv,json}`). |
| `patch_clamp_holes.py` CLI coverage | 2 YAML keys missing from CLI | YAML defines `magenta_max_seed_elong_bump: 4.0` and `magenta_elong_bump_min_height_mm: 0.8`; neither is in `LIMIT_TYPES`. |

## Comments
