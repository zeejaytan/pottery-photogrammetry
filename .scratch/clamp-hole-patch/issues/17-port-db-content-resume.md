# 17: Resume checks ask the COLMAP database what it contains

**What to build:** when reusing an existing database, the pipeline checks the database's
content rather than trusting the file: it runs feature extraction only when fewer than every
photograph has keypoints, and runs matching only when there are no geometrically verified
pairs. A database left by a crashed run (keypoints for all images, zero matches) is repaired
instead of causing a silent failure or skipping a needed stage. Ported from ticket 02 row 15.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/reconstruct_group.slurm:221-231` — existence of `database.db` is not
  evidence it is usable; query images with features and verified pairs.
- `C:/PR/MILo/slurm/reconstruct_group.slurm:261-273` — feature count must cover every
  photograph after extraction.
- `C:/PR/MILo/slurm/reconstruct_group.slurm:299-304` — matching must produce > 0 verified
  pairs.

## Files

| File | Change |
|---|---|
| `pipeline/bin/run_colmap.py` | add small sqlite helpers (images with keypoints, verified two-view pairs) reading the existing database; use them for `--keep-existing` and `--rebuild-from-matching` instead of the image-count-only test (lines 124-145): skip feature extraction only when every photograph has keypoints, skip matching only when verified pairs > 0; run the missing stage on the existing database, never delete the database when it only needs matching |

## Edge cases

- Database missing or with no `keypoints`/`two_view_geometries` tables: treated as empty and
  rebuilt as today, not an unhandled sqlite error.
- `--keep-existing` must still skip a complete database; behaviour for a complete database
  is unchanged.
- A fresh run (no flags) keeps today's delete-and-rebuild behaviour.
- Verify `images` count covers the tree's photographs; report both numbers on failure.

## Must not change

Do not change feature extraction or matching options, mapper selection, model choice, or
output paths. Do not change `run_command`.

## Acceptance

- [ ] A database with all keypoints and zero verified pairs with `--keep-existing` runs only
  matching, not extraction, and not a full rebuild.
- [ ] A database with partial keypoints runs extraction.
- [ ] A missing database behaves as today.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: added sqlite keypoint/verified-pair counts and reworked run_colmap.py keep-existing/rebuild-from-matching to run only the missing stage. Synthetic DB and missing-DB helper test passed.
