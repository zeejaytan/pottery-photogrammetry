# 30: Port the route orchestration guards (`--from` prerequisites, mask reuse count, dirty checkout)

**What to build:** the repo's own entry points refuse the failures MILo's `run_tree.sh`
hardened against: a resume point starts only when its prerequisite is on disk, reusing masks
checks both mask sets are complete for every photograph, and submitting from a Spartan
checkout with uncommitted changes under `pipeline/` or `scripts/` refuses before any pull or
job. Ported from ticket 02 row 29.

**Answers:** none

**Blocked by:** 06, 07 (the mask stage and its two sets, for the mask reuse check)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/scripts/run_tree.sh:29-39,113-143` — `--from <stage>` submits/runs everything
  after it; each resume point checks its prerequisite on disk before starting, and
  `--skip-masks` counts both mask sets against the photographs.
- `C:/PR/MILo/scripts/run_tree.sh:96-106` — dirty Spartan checkout check before `git pull
  --ff-only`: a blocked pull means jobs would run stale code.

## Files

| File | Change |
|---|---|
| `pipeline/bin/pipeline_main.sh` | add `--from <stage>` with stage names matching the pipeline (`masks`, `colmap`, `openmvs`, `split`; plus optional later stages if present); before running from a stage check its prerequisite on disk and exit 1 naming the missing path (COLMAP/OpenMVS need a sparse model and dense workspace; openmvs needs the dense images+sparse; split needs `scene_refined_mesh.ply`); `--skip-masks` counts both `masks_object` and `masks_measure` PNGs against the tree's photograph count and exits 1 naming counts on mismatch |
| `scripts/remote/pull_and_sbatch.sh` | before `git pull --ff-only`, check `git status --porcelain -- pipeline scripts` on Spartan and refuse with the dirty file list if non-empty; stop if `git pull --ff-only` fails |
| `pipeline/bin/submit_single.sh` | optional same pre-flight check if it is ever run on Spartan directly (no behavioral change to the Slurm directives) |

## Edge cases

- `--from` stage names are validated before anything runs; an unknown stage exits 2 with the
  list, like MILo.
- A resume from a stage with its prerequisite missing must fail in seconds, before any
  compute-heavy command; never silently treat a missing prerequisite as empty.
- Mask count compares both sets and names `masks_object`/`masks_measure` counts and the
  photograph count separately.
- The dirty check checks the specific tracked dirs (`pipeline/`, `scripts/`) and prints
  `git status --short` output; it does not refuse on unrelated untracked files elsewhere.

## Must not change

Do not change which stages exist beyond the `--from` selector; do not alter Slurm resource
lines, config paths, or stage behaviour when run normally without flags.

## Acceptance

- [ ] `--from openmvs` with no dense workspace exits 1 naming the missing path before
  launching any stage; with the prerequisite present it runs only that stage and later.
- [ ] `--skip-masks` with one set short of the photo count exits 1 with both counts.
- [ ] `pull_and_sbatch.sh` on a simulated dirty checkout refuses before `git pull`/`sbatch`;
  a clean checkout proceeds.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: pipeline_main.sh adds --from with stage list and on-disk prerequisite checks (photos, dense workspace, refined mesh); --skip-masks reuse counts checked in run_masks.py; pull_and_sbatch.sh and submit_single.sh refuse dirty pipeline/scripts checkout before pull/submit. bash -n passes for all three; unknown --from exits 2.
