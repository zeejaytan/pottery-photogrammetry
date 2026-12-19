# 25: Port the marker-board scale path and its refusals in `scale_mesh.py`

**What to build:** `scale_mesh.py` can take its factor from the marker board reference and
sparse model (`--board-reference <json> --model <sparse> --capture <tree>`) using MILo's
`board_factor`: model-to-reference scale and the reference's `correction_factor` are both
applied, and scaling is REFUSED when the solve disagrees with its marker board, when the
reference belongs to another capture (frame names do not match) or when the reference has no
`scale.correction_factor`. Ported from ticket 02 row 23.

**Answers:** none

**Blocked by:** 11 (`check_turntable.compare_to_reference`), 24 (`scale_mesh.py`),
23 (board reference and `board_scale.py`)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** medium 5

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/scripts/scale_mesh.py:76-156` — `board_factor`: two corrections (model -> reference
  units via `check_turntable.compare_to_reference`, then reference units -> real mm via
  `scale.correction_factor`), refusal on `bad is None` (wrong reference), `bad` non-empty
  (solve disagrees with board), or missing correction factor; board header/sidecar provenance.
- `C:/PR/MILo/slurm/scale_from_board.slurm:25-29` — what the job refuses to do.

## Files

| File | Change |
|---|---|
| `pipeline/bin/scale_mesh.py` | add `--board-reference`, `--model` and the `board_factor` path (reusing `check_turntable.compare_to_reference` from ticket 11); when both `--measurement` and `--board-reference` are absent or both given, refuse with a clear message |
| `pipeline/bin/scale_mesh.py` | write MILo's board provenance comments/sidecar fields (`scale_source`, `scale_reference`, `scale_model_to_board`, `scale_board_correction`, `scale_alternative`, caveats, board_quality, n_frames) |
| `pipeline/bin/scale_from_board.py` (or a function in `scale_mesh.py`) | optional small CLI that finds `pipeline/config/reference/turntable-board-<date>-<tree>.json` and scales each present mesh (`scene_refined_mesh.ply`, `scene_dense_mesh.ply`, `colmap_delaunay_mesh.ply`, `colmap_poisson_mesh.ply`) to `<mesh>_mm.ply`, leaving existing `_mm.ply` alone |

## Edge cases

- A model whose frames are absent from the reference (renamed/wrong capture) refuses with
  the reference name and generation mismatch reason.
- A solve whose frames fail the 5° board tolerance refuses with MILo's "geometry is wrong, so
  its scale is wrong too" message; no output mesh is written.
- Missing `scale.correction_factor` refuses and points at `board_scale.py`; never assume
  correction 1.0.
- Existing `_mm.ply` is not overwritten (left alone with a message).
- `--board-reference` without `--model` refuses before reading the mesh.

## Must not change

Do not change the plate `--measurement` path, sidecar contract or double-scale guard from
ticket 24; do not change the sparse model or regenerate the dense workspace here.

## Acceptance

- [ ] With a valid reference+model the command produces `<mesh>_mm.ply` with both corrections
  applied (`factor = raw_mm * correction_factor`) and the board sidecar fields.
- [ ] Wrong capture, failed board tolerance, missing correction factor, and missing `--model`
  each refuse with no output written.
- [ ] Looping over several meshes leaves an existing `_mm.ply` untouched.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: scale_mesh.py already carries MILo board_factor refusals (wrong capture, board disagreement, missing correction_factor, missing --model); added scale_from_board.py wrapper that finds the reference, scales each present mesh to _mm.ply and leaves existing outputs. Smoke test on empty dense workspace exits 0.
