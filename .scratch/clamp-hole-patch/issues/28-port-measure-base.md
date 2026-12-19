# 28: Port automatic blue-base-plate measurement (`measure_base.py`)

**What to build:** where no marker board reference exists, the blue base plate is measured
automatically in both the sparse and dense clouds to give a scale factor, and the measurement
is refused unless the top face has the 1.462 aspect ratio (5 % tolerance) and the long and
short edge factors agree within 2 %. SAM 3 finds the plate (prompt "blue board"); colour
isolation is not used. Ported from ticket 02 row 27.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** medium 5

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/scripts/measure_base.py:1-43,53-55,219-247,280-347` — why colour failed (blue
  clamp knobs; aspect 1.66/1.95/2.50 vs 1.462 and 13-29 % scale disagreement), SAM 3 "blue
  board" (one region, 0.94), aspect and edge agreement checks, sparse+dense cross-check
  catching a duplicated plate (A03), choosing the fit whose own two edges agree best, and
  rejection naming which cloud failed.
- `C:/PR/MILo/slurm/measure_base.slurm:18-22,46-67` — best-effort, never silent: a refusal
  leaves the tree in arbitrary units and exits 0; `--views 16 --write-measurement-env`.

## Files

| File | Change |
|---|---|
| `pipeline/bin/measure_base.py` | new: port of MILo's script, imported/run with the pipeline venv calling the sam3 environment (`/data/gpfs/projects/punim2657/tools/sam3`) for SAM 3 as MILo does; CLI `--dense --cloud --out --views --dense-only --write-measurement-env` |
| `pipeline/config/pipeline_config.yaml` | `scale.measure_base:` `views: 16`, `sam3_env`, output dir name |
| `pipeline/lib/manual_scale.py` | verify the written `measurement.env` keys (`d1_real_m`, `d1_rec_units`, `d2_real_m`, `d2_rec_units`) match `read_measurement_file` (lines 89-136); if MILo writes a different format, adapt only the writer side |

## Edge cases

- A dense cloud with the plate built twice at an angle (A03) must be reported as the two
  clouds disagreeing, not averaged; the accepted factor comes from the passing fit whose own
  edges agree best.
- Aspect outside `1.462 +/- 5 %` or edge disagreement >= 2 % rejects the fit; `accepted` false;
  no measurement file is written for a rejected fit.
- `--dense-only` skips the sparse cross-check and says so; default runs both.
- Missing plate / no dense cloud / no sparse model fails naming the missing input.
- `--write-measurement-env` is only written on an accepted measurement; rejection prints the
  render paths and leaves the tree unscaled.

## Must not change

Do not change existing manual/ArUco scale application to the sparse model; do not apply the
scale to any mesh here; do not add board logic (tickets 23, 25).

## Acceptance

- [ ] On a known plate test cloud the measured mm/unit matches the known factor within the
  script's own tolerance and both sparse and dense entries are reported.
- [ ] A synthetic wrong-aspect region and a >2 % edge disagreement are both rejected with the
  failing numbers printed and no accepted measurement file.
- [ ] Rejected measurement leaves exit status 0 when driven like the Slurm job (best effort),
  with the reason visible.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: ported measure_base.py and its look_at_cloud.read_ply helper; CLI help ok, py_compile passes. measurement.env keys match lib/manual_scale.read_measurement_file. Full run needs the sam3 env on Spartan (not run here).
