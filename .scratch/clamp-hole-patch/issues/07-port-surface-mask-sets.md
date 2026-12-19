# 07: Port the surface mask set (`masks_measure`) and its coverage gate

**What to build:** the mask stage writes two roles from the same SAM 3 run: `masks_object`
sherds + rig + base + dial for solving cameras, and `masks_measure` sherds + blue base only
(no clamps, rod or dial) for building the surface. A capture whose mask coverage or confidence
looks unlike the known trees stops the stage. Ported from ticket 02 row 05.

**Answers:** none

**Blocked by:** 06 (the mask stage)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** medium 5

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/sam3_masks.slurm:66-103` — coverage/confidence gate (median coverage
  1.5–15 %, median best score >= 0.6) and the output sets: `masks_object`, `masks_measure`,
  `masks_dial`, `masks_sherds`.
- `C:/PR/MILo/scripts/run_tree.sh:185-201` — why masks_measure is the surface ruler.

## Files

| File | Change |
|---|---|
| `pipeline/bin/sam3_masks.py` | write `masks_object` and `masks_measure` on every run; keep the existing prompt sweep/overlay output |
| `pipeline/bin/run_masks.py` | fail unless both sets have one mask per photograph; run the coverage/confidence gate over the mask records |
| `pipeline/config/pipeline_config.yaml` | `masks.surface_set: masks_measure`; gate thresholds (1.5, 15, 0.6) as config values with MILo's defaults |
| `pipeline/bin/run_colmap.py` | keep using `masks_object` (or complete `masks_user`) for the SfM solve |

## Edge cases

- Coverage gate fails (prints the median and asks for a prompt re-sweep) instead of writing a
  set to hand on; this is a refused result, not a warning.
- The two sets differ only in what they keep; both are produced from the same SAM 3 run and
  must have identical file names and dimensions.
- `masks_measure` still includes the blue base plate, because the scale step needs it.
- A tree with a dense material (coverage outside the range) stops and names the prompt.

## Must not change

Do not drop the `masks_object` set or break the `masks_user` override. Applying masks to the
OpenMVS surface is ticket 10; undistortion is ticket 09.

## Acceptance

- [ ] One run writes both sets with equal counts and dimensions.
- [ ] A synthetic masks.json outside the coverage/confidence limits exits non-zero and writes
  no hand-over marker.
- [ ] `masks_measure` excludes clamps/rod/dial and includes sherds + base.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: sam3_masks.py writes masks_object/masks_measure/masks_dial/masks_sherds; run_masks.py checks both sets against photo count and runs the coverage/confidence gate on fresh and reused sets. Synthetic bad-coverage gate failed, good gate passed.
