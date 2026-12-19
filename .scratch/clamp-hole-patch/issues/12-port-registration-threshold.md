# 12: Stop when fewer than half the photographs registered

**What to build:** after COLMAP picks its best sparse model, the pipeline counts registered
photographs and refuses to continue if fewer than half the tree's photographs registered,
instead of meshing a reconstruction of a fraction of the object. Ported from ticket 02
row 10.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/reconstruct_group.slurm:402-412` — `registered $REG of $N photographs`;
  stops when `REG < N/2`.
- `C:/PR/MILo/slurm/reconstruct_group.slurm:126-127` — `N` is the count of `.jpg`/`.jpeg`
  files in the tree (case-insensitive).

## Files

| File | Change |
|---|---|
| `pipeline/bin/run_colmap.py` | after `model_dir = max(...)` (lines 424-433) call the existing `count_registered_images(model_dir)`; count the tree's photographs case-insensitively; raise `PipelineError` naming registered and total counts when registered < total/2; log the counts when it passes |

## Edge cases

- Use the same photograph count as the tree has image files (`.jpg`/`.jpeg`, any case, top
  level only, matching the pipeline's target extensions); a tree with 0 photographs already
  fails earlier.
- Exactly half (`N/2` with `N` even) passes (`-lt` semantics, not `<=`).
- On `--keep-existing`, the check still runs on the chosen existing model so a frozen bad
  model cannot slip through.
- Do not treat a missing `images.bin` as zero silently without naming the file in the error.

## Must not change

Do not change model selection, mapper settings, thresholds, or any outputs. No new file.

## Acceptance

- [ ] A model with fewer than half the photographs registered raises `PipelineError` with
  both numbers and stops before `image_undistorter`.
- [ ] A model at or above half continues normally.
- [ ] Checked on a real sparse model (e.g. A02 162/162 passes) and a synthetic short model.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: run_colmap.py counts tree photographs and registered images in the chosen model and raises PipelineError below half; py_compile passes.
