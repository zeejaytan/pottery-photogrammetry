# 06: Port MILo's unconditional background-mask stage (SAM 3)

**What to build:** every tree runs background masks before SfM, as the first stage of the
pipeline (MILo `scripts/run_tree.sh:9,18-27`). Masks are written for every photograph and
passed to COLMAP feature extraction by default; a missing or short mask set stops the pipeline
rather than silently solving unmasked. Ported from ticket 02 row 04.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved
**Branch:** 06-port-sam3-mask-stage, in /c/PR/worktrees/pottery-photogrammetry/06
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** medium 5

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/scripts/run_tree.sh:9,18-27` — masking is unconditional because unmasked A02
  folded (262.1° vs 348.4° camera arc).
- `C:/PR/MILo/slurm/sam3_masks.slurm:14-30,53-89` — activation, run, count check.
- `C:/PR/MILo/repo/scripts/sam3_masks.py` — the mask builder and prompt (`clay fragment`;
  "pottery", "ceramic" and "sherd" score zero on this material).

## Files

| File | Change |
|---|---|
| `pipeline/bin/sam3_masks.py` | new: port of MILo's mask builder, self-contained in this repo (no path into `C:/PR/MILo` or `/data/.../MILo/repo`) |
| `pipeline/bin/run_masks.py` | new: CLI wrapper called by the pipeline; runs SAM 3 in `/data/gpfs/projects/punim2657/tools/sam3` (env path in config), writes masks and `masks.json`, refuses unless one mask per photograph |
| `pipeline/bin/pipeline_main.sh` | add a mask stage before Stage 1 COLMAP; `--skip-masks` option to reuse an existing complete set |
| `pipeline/bin/run_colmap.py` | when masks are enabled, use `work_dir/masks_user` if a complete user set exists, else `work_dir/masks_object`; pass `--ImageReader.mask_path`; refuse when neither is complete |
| `pipeline/config/pipeline_config.yaml` | new `masks:` section: `enabled: true`, `sam3_env`, `prompt: clay fragment`, output directory names |

## Edge cases

- Masks are named `<image filename>.png` with the extension KEPT (`A03_0001.JPG` ->
  `A03_0001.JPG.png`); a wrong name is silently ignored by COLMAP.
- Mask count must equal the photograph count; a photograph added or removed since masks were
  made fails the stage.
- Mask pixel dimensions must equal the stored image dimensions (not EXIF-upright dimensions);
  a mask built from an upright copy is 90 degrees out.
- A complete `masks_user` set from `maskbuild.py` remains usable as an explicit user
  override; no other path may silently run unmasked while `masks.enabled` is true.
- `--skip-masks` checks the set is complete for the current photographs before reusing it.

## Must not change

No change to geometry, splitting, scaling or patching; masks affect feature extraction only
in this ticket. Mask verification (ticket 08), the surface-mask sets (ticket 07) and mask
undistortion (ticket 09) are separate tickets.

## Acceptance

- [ ] A fresh tree runs the mask stage before COLMAP and COLMAP receives the mask path.
- [ ] A mask set missing one photograph or one mask makes the pipeline fail with the count
  difference named; no unmasked solve proceeds.
- [ ] Existing `masks_user` sets keep working; no path into the MILo checkout is used at run
  time.
- [ ] Unit check exercises the real mask naming/dimension rule on a small synthetic image set.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: ported SAM 3 mask builder, run_masks.py stage, mask selection in run_colmap.py, config masks:; tested disabled skip and incomplete --reuse refusal; yaml load and py_compile pass.
