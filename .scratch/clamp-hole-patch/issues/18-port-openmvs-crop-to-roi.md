# 18: Port OpenMVS `--crop-to-roi 0` (keep the whole scene)

**What to build:** DensifyPointCloud and ReconstructMesh run with `--crop-to-roi 0` so
OpenMVS 2.4.0's estimated ROI box does not discard the outer edge of the scene as clean
cut-offs (A01 lost 5.9 % of dense points, 325,114 of 5,485,616). Ported from ticket 02 row 16.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/reconstruct_group.slurm:58-67,542-556` — why ROI cropping is wrong for
  this rig and both flags.
- `C:/PR/MILo/slurm/dense_from_model.slurm:22-24,135-145` — same flags in the working route.

## Files

| File | Change |
|---|---|
| `pipeline/bin/run_openmvs.py` | DensifyPointCloud (lines 176-204) and ReconstructMesh (lines 210-243) add `--crop-to-roi <value>` from config |
| `pipeline/config/pipeline_config.yaml` | `openmvs.densify.crop_to_roi: 0`, `openmvs.reconstruct.crop_to_roi: 0` with the A01 evidence in a comment |

## Edge cases

- Confirm the pinned OpenMVS build accepts `--crop-to-roi` before relying on it (MILo notes
  the option is new in 2.4.0 and this repo's build version is not recorded; `README.md:29`
  says 2.3+). Run `<binary>/DensifyPointCloud -h` on Spartan and record the line on the
  ticket; if the build lacks the option, stop and report rather than dropping the flag.
- When the config key is absent, do not add the flag (older builds keep working); the shipped
  config sets 0.
- RefineMesh does not take `--crop-to-roi` in the MILo route; leave it unchanged.

## Must not change

Do not change decimation (ticket 19), mask arguments (ticket 10), resolution/view settings,
RefineMesh options, or outputs names.

## Acceptance

- [ ] With the shipped config the densify and reconstruct commands contain `--crop-to-roi 0`
  and RefineMesh is unchanged.
- [ ] Removing the config keys produces the old commands byte-for-byte.
- [ ] Pinned OpenMVS help output for the option is recorded on the ticket.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: run_openmvs.py passes --crop-to-roi from densify/reconstruct config; shipped config sets 0 on both; RefineMesh unchanged. py_compile/yaml pass; build flag support not checked on Spartan (no cluster call).
