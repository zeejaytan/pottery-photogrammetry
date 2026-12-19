# 08: Port `check_masks.py` and fix the `maskbuild` mask filename

**What to build:** masks are checked before extraction (one per photograph, correct COLMAP
name, same stored-pixel dimensions) and after extraction (keypoints stored in the database
must stay out of the black mask region). A mask set that COLMAP will silently ignore fails
loudly instead of costing a solve. Ported from ticket 02 row 06.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/reconstruct_group.slurm:82-89,241-273` — the precondition and effect
  checks around feature extraction.
- `C:/PR/MILo/repo/scripts/check_masks.py:1-28,40-56,153-215,252` — naming rules (COLMAP
  wants `<image filename>.png` with extension kept; OpenMVS wants `<stem>.mask.png`),
  stored-pixel dimension check, content check, and database keypoint check against the mask.

## Files

| File | Change |
|---|---|
| `pipeline/bin/check_masks.py` | new: port of MILo's checker with `--images`, `--masks`, optional `--database`, exit 0 pass / 1 fail; accepts COLMAP and OpenMVS naming rules and reports legacy forms |
| `pipeline/bin/run_colmap.py` | call the precondition check before feature extraction and the effect check with `--database` after extraction; fail the stage on non-zero |
| `pipeline/lib/maskbuild_phase2.py` | line 195 writes `Path(image_name).stem + ".png"` (the old `<stem>.png` form); write `<image filename>.png` with the extension kept |

## Edge cases

- Mask naming is chosen from the stored image filename, including `.JPG`/`.jpeg` case.
- Dimensions are read from the stored pixels (JPEG SOF header), never EXIF-upright size.
- The effect check compares keypoints inside the black region with the masked baseline
  fraction; a nonzero outside fraction means a mask was ignored, whatever the cause.
- No PIL in the runtime environment skips the content check with a printed note, never a
  silent pass of the whole check; naming/dimension checks still run.
- Missing `--database` runs only the precondition check.

## Must not change

Do not change mask generation; do not change the SfM settings. Do not introduce a dependency
not already in `pipeline/requirements.txt` (PIL/Pillow is allowed).

## Acceptance

- [ ] Wrong extension name, wrong dimension, and missing mask each fail with the file named.
- [ ] A database with keypoints in the black region fails the effect check.
- [ ] `maskbuild` writes the COLMAP-accepted `<image filename>.png` form.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: ported check_masks.py, wired pre/post checks into run_colmap.py, fixed maskbuild_phase2.py to write <image>.JPG.png. Synthetic naming/dimension test passed and bad-name set exited 1.
