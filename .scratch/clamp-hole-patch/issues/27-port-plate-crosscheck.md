# 27: Port the rim-independent board-vs-plate cross-check

**What to build:** after the marker board has set the scale, a report compares it against the
blue base plate measured in the same tree using the rim-independent difference
`190 - 130 = 60 mm` (the rim adds the same amount to both edges and cancels): prints the
board's applied mm/unit, each cloud's absolute and rim-free reading with % vs board, and the
reading guide. Reported only; never applied to any mesh. Ported from ticket 02 row 26.

**Answers:** none

**Blocked by:** 23 (board scale/reference), 25 (board-scaled meshes with sidecars),
28 (plate measurement JSON)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/scale_from_board.slurm:31-36` — why the subtraction cancels the rim and
  why noise is amplified about tenfold.
- `C:/PR/MILo/slurm/scale_from_board.slurm:104-160` — the cross-check code (BM
  `base_measurement.json`, SJ `*_mm.scale.json`), n/a when `long_units <= short_units`,
  skip message when no plate measurement; report only.

## Files

| File | Change |
|---|---|
| `pipeline/bin/board_plate_crosscheck.py` | new: takes `--base-measurement base_measurement.json` and `--scale-sidecar <mesh>_mm.scale.json`; prints and returns the table exactly as MILo's inline Python does |
| `pipeline/bin/scale_from_board.py` (from ticket 25) | call the cross-check at the end when both files exist; skip with MILo's message when the plate measurement is absent; exit 0 regardless (refusal is a valid result) |

## Edge cases

- `long_units <= short_units` prints `n/a (long <= short)` and does not divide by zero or
  negative.
- Missing plate measurement prints the skip message; the board reading stands alone.
- Values are read from the files; nothing is recomputed from meshes and nothing is applied.
- Both readings (absolute and rim-free) and their signed % vs board are printed; the guide
  text from MILo (absolute sits below board on a tray; rim-free moves back up) is kept.

## Must not change

Do not change the applied scale factor, sidecars, meshes, or `measure_base.py` output.

## Acceptance

- [ ] With a synthetic board sidecar and plate measurement the printed table has the board
  value, absolute and rim-free readings and their percentages, matching independent arithmetic.
- [ ] `long_units <= short_units` gives `n/a`; missing files give the skip message and exit 0.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: added board_plate_crosscheck.py and hooked it into scale_from_board.py; synthetic measurement test printed absolute/rim-free %, n/a for long<=short, and exit 0.
