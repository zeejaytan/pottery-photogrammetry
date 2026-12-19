# 09: Port `undistort_masks.sh` (masks through the original model, both naming forms)

**What to build:** masks made on the original photographs are pushed through the same
undistortion as the images, using the ORIGINAL sparse model and the same `max_image_size`,
and written under both dense-stage naming conventions (COLMAP keeps the extension, OpenMVS
strips it), verified against the undistorted images. Ported from ticket 02 row 07.

**Answers:** none

**Blocked by:** 07 (the surface mask set `masks_measure`)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** medium 5

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/repo/scripts/undistort_masks.sh:5-31,43-66` — why undistort rather than
  re-segment; which model (the original, not `dense/sparse`); width-mismatch failure
  (`3200 vs. 5568`); two naming conventions; `COLMAP_TOOLS` resolution in a batch job.
- `C:/PR/MILo/slurm/dense_from_model.slurm:106-118`; `C:/PR/MILo/slurm/milo_prepare.slurm:79-91`.

## Files

| File | Change |
|---|---|
| `pipeline/bin/undistort_masks.sh` | new: port of MILo's helper, arguments `<src-masks> <original-sparse-model> <dense-dir> <out-root> [max-image-size]`; writes `<out-root>/colmap/` and `<out-root>/openmvs/`; verifies both against `dense/images` before returning |
| `pipeline/bin/run_colmap.py` | after `image_undistorter` (lines 516-535), call the helper with the chosen original `model_dir`, `dense_dir`, source mask set from config and the SAME `max_image_size` used by the undistorter |
| `pipeline/config/pipeline_config.yaml` | mask source set and any `colmap` binary path, defaulting to the configured executable |

## Edge cases

- Passing `dense/sparse` instead of the original model aborts with a width mismatch; the
  original `model_dir` is the only input allowed.
- The `max_image_size` passed to the mask undistortion must equal the value used for the
  images; a mismatch makes mask and image dimensions differ and verification must fail.
- Missing `colmap` on a fresh batch job's PATH is resolved up front and named in an error
  before any staging copy runs.
- A mask set short of one mask per photograph refuses to start; verification compares names
  and dimensions for both output naming forms and fails on any mismatch.

## Must not change

Do not re-segment the undistorted images; do not alter the image undistortion itself; do not
touch geometry or splitting. OpenMVS mask application is ticket 10.

## Acceptance

- [ ] On a test dense workspace, `pipeline/bin/undistort_masks.sh` writes both
  `colmap/<image>.png` and `openmvs/<stem>.mask.png` with the undistorted image dimensions
  and verifies them.
- [ ] A wrong model (`dense/sparse`) or wrong `max_image_size` fails with the dimensions named.
- [ ] Missing colmap on PATH fails before writing masks.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: ported undistort_masks.sh + binarize_masks.py (self-contained under pipeline/bin), wired into run_colmap.py after image_undistorter using the original model, same max_image_size and PYTHON=sys.executable. bash -n and py_compile pass.
