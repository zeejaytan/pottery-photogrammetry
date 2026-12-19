# 16: COLMAP 4.x shutdown-crash tolerance (hold until the upgrade)

**What to build:** when the repo moves to COLMAP 4.1.1, a non-zero exit with status 139
(SIGSEGV) from COLMAP's shutdown handlers after the work is complete must not fail the stage;
the stage is judged by the artefacts it produced. Ported from ticket 02 row 14.

**Answers:** none

**Blocked by:** decision to upgrade COLMAP (ticket 15); do not run while on COLMAP 3.9

**Status:** resolved
**Branch:** 16-port-colmap4-exit-crash, in /c/PR/worktrees/pottery-photogrammetry/16
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/reconstruct_group.slurm:168-192` — `run_colmap` tolerates exit 139
  (and 139/128+11) and explains why; other non-zero statuses still fail.
- `C:/PR/MILo/slurm/dense_from_model.slurm:47-55,159-161` — judge by artefacts, make a job
  that produced nothing fail loudly.
- `C:/PR/MILo/slurm/colmap_mesh.slurm:12,76,80-87,113-115,125,138-143` — same pattern.

## Files (when unblocked)

| File | Change |
|---|---|
| `pipeline/lib/pipeline_utils.py` | allow a COLMAP-only exit status 139 (128+11) to be tolerated when artefacts are verified; keep raising on any other non-zero status; never tolerate 139 for non-COLMAP commands |
| `pipeline/bin/run_colmap.py` | after each COLMAP call, verify the artefact that call should produce (database keypoints/pairs, sparse model files, undistorted workspace) before treating the tolerated crash as success; fail naming the missing artefact otherwise |

## Edge cases

- A real crash early in a COLMAP step (before the artefact exists) must still fail.
- Only COLMAP binaries may use this tolerance; OpenMVS and pipeline scripts keep normal
  non-zero failure.
- `run_command` default behaviour must not change for any other caller.

## Must not change

Do not change COLMAP settings or output paths; do not change failure behaviour for
non-COLMAP commands.

## Acceptance

- [ ] A mocked COLMAP call returning 139 with the expected artefact written is treated as
  success; with the artefact missing it raises with the artefact named.
- [ ] A non-zero status other than 139 still raises.

## Comments

- 2026-12-19: upgraded COLMAP selected; shutdown SIGSEGV tolerance applies to colmap commands only, with artefact checks after each step.

- 2026-12-19, opencode-go/deepseek-v4.1-flash: run_command tolerates exit 139/-11 for colmap only (is_tolerated_colmap_segv) and logs the shutdown crash; run_colmap.py verifies artefacts after feature extraction (keypoint image count), matching (verified pairs > 0), mapper (model with images.bin) and undistortion (image/sparse counts). Unit test for tolerance helper + non-colmap 139 raise passed; py_compile pass.
