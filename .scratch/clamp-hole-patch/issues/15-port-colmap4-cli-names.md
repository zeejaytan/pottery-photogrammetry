# 15: COLMAP 4.x split CLI option names (hold until the upgrade)

**What to build:** when this repo moves from the pinned `COLMAP/3.9-CUDA-11.7.0` module to
COLMAP 4.x, `run_colmap.py` must use the split option prefixes (`FeatureExtraction.*`,
`FeatureMatching.*` for generic options; `SiftExtraction.*`, `SiftMatching.*` for SIFT
options) that 4.1.1 requires. Ported from ticket 02 row 13.

**Answers:** none

**Blocked by:** decision to upgrade COLMAP (not a ticket); do not run while the repo is on
COLMAP 3.9

**Status:** ready-for-agent — user 2026-12-19: use the upgraded COLMAP and pin no version. Switch config to `/data/gpfs/projects/punim2657/tools/sfm/bin/colmap` (COLMAP 4.1.1 confirmed by `-h`), drop the Lmod `COLMAP/3.9` module, and make option prefixes version-detected at run time.

**Worker:** unassigned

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
