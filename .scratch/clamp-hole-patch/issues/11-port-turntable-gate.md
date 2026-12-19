# 11: Port the turntable gate (`check_turntable.py`)

**What to build:** after SfM chooses its model, the pipeline checks that the solve understood
the turntable turned: camera arc coverage, frame-order steps, and — where a marker-board
reference exists — each frame's rotation against the reference within 5°. With a reference
any bad frame stops the pipeline before the dense stage; without one the inferred check is
advisory but printed. Ported from ticket 02 row 09.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** medium 5

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/scripts/check_turntable.py:1-26,36-59,487-512` — arc/frame-order checks,
  `--reference` strict tolerance (`REFERENCE_TOL_DEG 5.0`, `REFERENCE_MAX_BAD 0`),
  `--self-test`, exit codes 0 pass / 1 board disagreement / 2 inferred fail / 3 too small to
  judge.
- `C:/PR/MILo/slurm/reconstruct_group.slurm:446-513` — strict stop with reference, advisory
  without; refuses if the scanning record says the marker must not be used.
- `C:/PR/MILo/slurm/dense_from_model.slurm:66-84`; `colmap_mesh.slurm:64-67`;
  `milo_prepare.slurm:44-53` — the same gate before each dense consumer.
- Reference data: `C:/PR/MILo/docs/reference/turntable-board-03072025-N01.json`.

## Files

| File | Change |
|---|---|
| `pipeline/bin/check_turntable.py` | new: port of MILo's checker (arc check, frame-order check, `--reference`, `--self-test`, exit statuses) |
| `pipeline/config/reference/` | new: copy the marker-board reference JSON(s) used by MILo (`turntable-board-<date>-<tree>.json`) |
| `pipeline/bin/run_colmap.py` | after choosing `model_dir` (lines 424-434) and before undistortion, run the gate with the reference if one exists for the tree; exit non-zero on status 1 or 3 (strict) and on status 2 when `--reference` was given; print advisory result when no reference |
| `pipeline/config/pipeline_config.yaml` | `colmap.turntable_check.reference_dir: pipeline/config/reference`, optional `tolerance_deg: 5.0` |

## Edge cases

- Reference filename is derived from the tree path (`17062025/A03` ->
  `turntable-board-17062025-A03.json`); no reference is not an error (advisory fallback), a
  reference that cannot be applied (wrong capture / renamed frames) exits 3 and stops.
- A reference is refused if the capture's scanning record marks markers unusable; do not add
  scanning-record plumbing beyond a simple `--reference` refusal if that record is unavailable
  in this repo (say so on the ticket).
- The gate reads binary COLMAP models; models too small to judge exit 3, not pass.
- The gate must not be `|| true`-wrapped for the strict path; the self-test proves it can fail.

## Must not change

Do not change the mapper or matching settings; do not change COLMAP output paths; no changes
to scale/split/patch code. Do not silently scale or rotate a model that fails.

## Acceptance

- [ ] A passing test model exits 0; a model folded or out of frame order exits 2 when
  advisory and non-zero when given a reference.
- [ ] A reference for the wrong capture exits 3 and names the frame mismatch.
- [ ] `--self-test --reference <json>` exits 0 with both pass and fail cases exercised.
- [ ] `run_colmap.py` stops before `image_undistorter` on a failing strict solve.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: ported check_turntable.py + reference JSON, wired strict/advisory gate into run_colmap.py before undistortion with config turntable_check. Self-test PASSED; py_compile/yaml pass.
