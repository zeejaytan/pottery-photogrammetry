# 01: Audit existing stages, binaries, and hard-coded paths

**Answers:** U16

**Type:** research

**Status:** needs-triage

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

## Comments
