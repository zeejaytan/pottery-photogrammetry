# 23: Port marker-board scale analysis (`board_scale.py`)

**What to build:** the turntable marker board becomes the preferred metric ruler in this repo:
`pipeline/bin/board_scale.py` measures the 16 coded targets' lattice pitch and the base
plate's ratio test, refuses to guess the printed pitch without `--pitch-nominal`, and emits a
correction factor only when it has one. The board reference JSON(s) used by MILo are copied
into this repo. Ported from ticket 02 row 22.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** medium 5

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/scripts/board_scale.py:1-49,108-132,289-300,405-465` — the base plate's
  clicked corner is wrong by 3.16 % (scale-free ratio test), the board's lattice pitch is
  measured with +/-0.036 % precision, shear is unexplained and left open, and the script
  refuses to guess the nominal pitch.
- `C:/PR/MILo/scripts/run_tree.sh:182-201` — board preferred where a reference exists,
  plate fallback, refusals leave the tree in arbitrary units.
- `C:/PR/MILo/slurm/scale_from_board.slurm:13-36,48-54` — reference path and refusal when no
  board reference exists.
- Reference data: `C:/PR/MILo/docs/reference/turntable-board-03072025-N01.json`.

## Files

| File | Change |
|---|---|
| `pipeline/bin/board_scale.py` | new: port of MILo's script, self-contained, runnable with the pipeline venv (numpy only as in MILo) |
| `pipeline/config/reference/` | new: copy the board reference JSON(s) from `C:/PR/MILo/docs/reference/` |
| `pipeline/config/pipeline_config.yaml` | `scale.reference_dir: pipeline/config/reference` |

## Edge cases

- Without `--pitch-nominal`, print the SCALE UNVERIFIED message and return no factor;
  never invent the printed pitch.
- The ratio test prints the measured vs nominal edge ratio and corner angle; the base plate
  must not be used to arbitrate the board.
- A reference with no `scale.correction_factor` is reported as unusable for scaling (ticket
  25 uses the refusal).
- Keep the output messages' exact facts (pitch measured, residual, correction percentage and
  its spread); they are the provenance the conservator reads.

## Must not change

Do not change existing manual/ArUco scale behaviour; do not add the mesh-scaling writer here
(ticket 24) or the board refusal path (ticket 25).

## Acceptance

- [ ] Running on `turntable-board-03072025-N01.json` with the reference JSON reproduces the
  ratio-test and pitch numbers recorded in MILo's notes.
- [ ] Without `--pitch-nominal` no correction factor is printed and the exit status is the
  documented unverified result.
- [ ] With `--pitch-nominal 40` it prints the correction and the dot-to-dot spread.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: ported board_scale.py, copied N01 board reference JSON to pipeline/config/reference, added scale.reference_dir config. Ran board_scale.py with --pitch-nominal 40 on N01: pitch 40.5570 mm (0.036%), correction -1.37 to -1.21%; py_compile pass.
