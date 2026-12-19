# 19: Port RefineMesh `--decimate 1` (disable auto decimation before refining)

**What to build:** RefineMesh runs with `--decimate 1` so OpenMVS's default auto decimation
(`0`, which discarded 63 % of faces on A01 before refining, rounding fracture edges and merging
nearby sherd surfaces) never runs. Ported from ticket 02 row 17.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/reconstruct_group.slurm:68-72,558-562` — what auto decimation did and
  `--decimate 1`.
- `C:/PR/MILo/slurm/dense_from_model.slurm:150-154` — the working route's refine command.

## Files

| File | Change |
|---|---|
| `pipeline/config/pipeline_config.yaml` | under `openmvs.refine` add `decimate: 1` with the comment naming default 0 auto and the A01 evidence |
| `pipeline/bin/run_openmvs.py` | lines 262-264 already pass `--decimate` when the key exists; no logic change expected, confirm it lands in the RefineMesh command |
| `README.md` | line 90-95 says RefineMesh runs with `--decimate 1` while the config did not set it; make the README and shipped config agree |

## Edge cases

- The flag must be `1` (disabled), not omitted; OpenMVS default `0` is the fault.
- ReconstructMesh also has an older `decimate` key (lines 232-233); do not set that one here
  unless it already exists (leave default behaviour for ReconstructMesh).
- `regularity_weight` and `smooth` stay at their defaults (AGENTS.md rule).

## Must not change

Do not change `scales`, `regularity_weight`, `max_face_area`, ReconstructMesh options, or
any output names.

## Acceptance

- [ ] The RefineMesh command with the shipped config contains `--decimate 1`.
- [ ] Removing `openmvs.refine.decimate` from the config omits the flag.
- [ ] README no longer claims a flag the shipped config does not pass.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: added openmvs.refine.decimate: 1 so run_openmvs.py passes --decimate 1 (it already maps the key); README claim now matches config. yaml pass.
