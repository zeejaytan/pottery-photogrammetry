# 02: List the MILo fixes this pipeline still lacks

**What to build:** one table that says, for every fix MILo's working route has and this repo's
pipeline does not, where it is in MILo, whether this repo has it, and what carrying it back
would touch. The conservator's ruling (2026-12-18): the clamp-hole patch lives in
`pottery-photogrammetry`, "with anything MILo fixed be applied back to pottery-photogrammetry
too". The lead writes one port ticket per row from this table; this ticket ports nothing.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** in-progress
**Working in:** T3 Code / OpenCode Go (2026-12-19) (2026-12-19)
**Branch:** 02-milo-fixes-inventory, in /mnt/c/PR/worktrees/pottery-photogrammetry/02
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** small 3

**Hand-over:** Sonnet — read-only comparison of two checkouts, no code written, so not a
DeepSeek code ticket

## Where to read (laptop, read-only)

- MILo's working route, `C:/PR/MILo/scripts/run_tree.sh`, and every Slurm script it submits
  (`slurm/sam3_masks.slurm`, `reconstruct_group.slurm`, `dense_from_model.slurm`,
  `scale_from_board.slurm`, `measure_base.slurm`, `colmap_mesh.slurm`; `milo_prepare.slurm`
  only for anything that is not MILo training itself). The header comment of each file lists the faults it
  fixed; `reconstruct_group.slurm` numbers them.
- MILo helpers those scripts call: `scripts/scale_sidecar.py`, `scripts/crop_mesh.py`,
  `scripts/check_turntable.py`, `scripts/scale_mesh.py`, `scripts/board_scale.py`.
- This repo: `pipeline/bin/pipeline_main.sh`, `pipeline/bin/run_colmap.py`,
  `run_openmvs.py`, `split_sherds.py`, `scale_*.py`, `pipeline/config/pipeline_config.yaml`.
- Already carried back, list it as done: the mapper keeping several models and choosing the one
  with the most photos (commit `8a23311`).

## Acceptance

- [ ] A table under `## Answer` with one row per fix: what it fixes (one plain sentence), MILo
      `file:line`, this repo's `file:line` or "absent", what a port would change here (files),
      and whether it affects the split sherds the patch step reads (units, crop, masks).
- [ ] Every MILo `file:line` cited was opened and read at that line; no row from memory.
- [ ] No verdict on what to port first; the lead orders the port tickets.

## Must not change

Anything. Read only, both checkouts.

## Comments
