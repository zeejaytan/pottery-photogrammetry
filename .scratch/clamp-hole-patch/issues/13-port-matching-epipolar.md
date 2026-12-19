# 13: Port high-resolution two-view geometry settings (`max_error 10`, `compute_relative_pose 1`)

**What to build:** exhaustive matching uses the epipolar error recommended for these
5568x3712 frames (`TwoViewGeometry.max_error 10`, configurable) and computes relative poses
in the matcher (`TwoViewGeometry.compute_relative_pose 1`). Ported from ticket 02 row 11.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** needs-info — confirm the pinned COLMAP 3.9 build accepts
`--TwoViewGeometry.compute_relative_pose` (`colmap exhaustive_matcher -h` on Spartan); if it
does not, the flag is held until COLMAP 4.x (tickets 15-16) and only `max_error` is ported

**Worker:** unassigned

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
