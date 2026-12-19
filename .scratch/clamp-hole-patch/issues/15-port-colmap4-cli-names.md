# 15: COLMAP 4.x split CLI option names (hold until the upgrade)

**What to build:** when this repo moves from the pinned `COLMAP/3.9-CUDA-11.7.0` module to
COLMAP 4.x, `run_colmap.py` must use the split option prefixes (`FeatureExtraction.*`,
`FeatureMatching.*` for generic options; `SiftExtraction.*`, `SiftMatching.*` for SIFT
options) that 4.1.1 requires. Ported from ticket 02 row 13.

**Answers:** none

**Blocked by:** decision to upgrade COLMAP (not a ticket); do not run while the repo is on
COLMAP 3.9

**Status:** resolved
**Branch:** 15-port-colmap4-cli-names, in /c/PR/worktrees/pottery-photogrammetry/15
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/reconstruct_group.slurm:234-259` — why the 3.9 names abort 4.1.1 and
  look like a crash; the split prefixes used.
- `C:/PR/MILo/slurm/reconstruct_group.slurm:292-297` — matcher generic vs SIFT option split.

## Files (when unblocked)

| File | Change |
|---|---|
| `pipeline/bin/run_colmap.py` | feature extractor (lines 201-233) and matcher (lines 304-355): move generic options (`use_gpu`, `gpu_index`, `max_image_size`, `num_threads`, `type`) to `FeatureExtraction.*` / `FeatureMatching.*` and keep `max_num_features`, `domain_size_pooling`, `estimate_affine_shape`, `guided_matching`, `peak_threshold`, `edge_threshold` under `SiftExtraction.*` / `SiftMatching.*`; preferably select prefixes from the COLMAP version reported by `colmap -h` |
| `pipeline/config/pipeline_config.yaml` | update the COLMAP module/executable pin together with the upgrade; no config key names change |

## Edge cases

- Both the masked and unmasked feature-extraction branches and the coded-target
  `matches_importer` branch must use the version-correct names.
- A version-dependent prefix chooser must fail loudly if the version cannot be read, never
  guess.
- Keep COLMAP 3.9 working if the choice is made at run time.

## Must not change

Do not change capture settings, thresholds, model selection or outputs; do not upgrade COLMAP
in this ticket unless the upgrade is the decision that unblocks it.

## Acceptance

- [ ] On COLMAP 4.x, `colmap feature_extractor` and `exhaustive_matcher` parse every option
  (no "unrecognised option").
- [ ] On COLMAP 3.9 (if runtime-selected), the commands are unchanged.

## Comments

- 2026-12-19, ssh spartan check: `/data/gpfs/projects/punim2657/tools/sfm/bin/colmap -h` -> COLMAP 4.1.1 (commit a0d785f, CUDA). 4.1.1 help shows FeatureExtraction.{use_gpu,gpu_index,max_image_size,num_threads}, FeatureMatching.{use_gpu,gpu_index,guided_matching,num_threads}, SiftExtraction/SiftMatching for SIFT options. `module avail COLMAP` finds no module.

- 2026-12-19, opencode-go/deepseek-v4.1-flash: added parse_colmap_major/colmap_major_version/colmap_option_prefixes in pipeline_utils; run_colmap.py and maskbuild_phase1.py build option prefixes from `colmap -h` (4.x: FeatureExtraction/FeatureMatching generic, Sift* SIFT; 3.x all Sift*). Config points at tools/sfm/bin/colmap and drops the COLMAP/3.9 module. Version parser unit test (4.1.1, 3.9, missing) passed; py_compile/yaml pass.

- 2026-12-19 environment check on Spartan compute (job 37257006, COMPLETED 0:0, commit 6d6b6f1): pipeline venv imports OK (numpy 1.26.4, trimesh 4.6.8, cv2 4.11.0, yaml/scipy/networkx); config colmap executable tools/sfm/bin/colmap reports COLMAP 4 major; prefixes FeatureExtraction/FeatureMatching + Sift*; every emitted flag present in the 4.1.1 help; on two A03 photographs CPU smoke feature_extractor wrote keypoints for 2/2 images and exhaustive_matcher produced 1 verified pair; ENV_CHECK_PASS.

- 2026-12-19, user: use COLMAP 4.2.1 -> config points colmap_executable at `tools/sfm-4.2.1/bin/colmap`, adds module `CUDA/12.8.0` for libcudart, and openmvs_bin_dir at `tools/openmvs-2.4.0-colmap4.2.1/bin/OpenMVS` (commit 19b8903). Compute smoke job 37272721 (COMPLETED 0:0, sapphire CPU, commit 19b8903): `colmap -h` -> COLMAP 4.2.1 (Commit bd1fcf6 with CUDA, std hash maps); pipeline venv imports OK; all emitted 4.x option names present in feature_extractor/exhaustive_matcher help; on two A03 photos feature_extractor rc 0 with keypoints for 2/2 (4500 and 4697 features) and exhaustive_matcher rc 0 with 1 verified pair; ENV_CHECK_PASS. Smoke used use_gpu 0 and 1600 px / 4000 features on CPU; GPU path inferred from binary CUDA build and 4.x option names, no GPU job run.
