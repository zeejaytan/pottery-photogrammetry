# 13: Port high-resolution two-view geometry settings (`max_error 10`, `compute_relative_pose 1`)

**What to build:** exhaustive matching uses the epipolar error recommended for these
5568x3712 frames (`TwoViewGeometry.max_error 10`, configurable) and computes relative poses
in the matcher (`TwoViewGeometry.compute_relative_pose 1`). Ported from ticket 02 row 11.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved
**Branch:** 13-port-matching-epipolar, in /c/PR/worktrees/pottery-photogrammetry/13
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/reconstruct_group.slurm:73-75` — `EPIPOLAR_ERROR` default 10 (GLOMAP
  guide: 4 or 10 for high-resolution/blurry images; COLMAP default 4).
- `C:/PR/MILo/slurm/reconstruct_group.slurm:278-297` — exhaustive_matcher adds
  `--TwoViewGeometry.max_error 10` and `--TwoViewGeometry.compute_relative_pose 1`.

## Files

| File | Change |
|---|---|
| `pipeline/bin/run_colmap.py` | exhaustive matcher command (lines 328-358) adds the two flags from config; leave the coded-target `matches_importer` branch unchanged |
| `pipeline/config/pipeline_config.yaml` | under `colmap.exhaustive_matcher`: `two_view_max_error: 10`, `compute_relative_pose: 1` (with comments naming MILo and the default 4) |

## Edge cases

- Only the exhaustive matcher takes these flags; `matches_importer` for coded targets does
  not (do not add there).
- Config values are passed through; omitting them keeps the old command.
- Confirm the flags with the pinned COLMAP 3.9 as above before wiring; report the help output
  rather than assuming.

## Must not change

Do not change feature extraction, mapper thresholds, model selection or outputs. Do not
change the `max_error` default of any other matcher.

## Acceptance

- [ ] With both config keys set, the exhaustive_matcher command contains
  `--TwoViewGeometry.max_error 10` and `--TwoViewGeometry.compute_relative_pose 1` in that order.
- [ ] With the coded-target path active, `matches_importer` is unchanged.
- [ ] Pinned COLMAP 3.9 help output for both options is recorded on the ticket.


## Comments

- 2026-12-19, ssh spartan one-shot check: `colmap exhaustive_matcher -h` under module `COLMAP/3.9-CUDA-11.7.0` shows `--TwoViewGeometry.max_error arg (=4)` and `--TwoViewGeometry.compute_relative_pose arg (=0)`; both flags exist in the pinned build, so ticket is unblocked.

- 2026-12-19, opencode-go/deepseek-v4.1-flash: run_colmap.py exhaustive_matcher maps two_view_max_error -> --TwoViewGeometry.max_error and compute_relative_pose -> --TwoViewGeometry.compute_relative_pose; config sets 10 and 1. Confirmed flags on pinned COLMAP 3.9 help; py_compile/yaml pass.
