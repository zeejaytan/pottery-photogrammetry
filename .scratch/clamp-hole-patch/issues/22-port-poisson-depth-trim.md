# 22: Port PoissonMeshing `depth 11` and `trim 12`

**What to build:** the COLMAP Poisson mesher uses `--PoissonMeshing.depth 11` and
`--PoissonMeshing.trim 12` instead of COLMAP's default depth 13 (47.2M faces / 1.2 GB on
A01 from 6.9M points; depth 11 gives 3.06M), with trim dropping the surface Poisson invents
over space it never saw. Ported from ticket 02 row 21.

**Answers:** none

**Blocked by:** 20 (the COLMAP dense route)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/colmap_mesh.slurm:127-137` — octree depth and trim values and why;
  COLMAP's own FAQ states the trim direction backwards.

## Files

| File | Change |
|---|---|
| `pipeline/bin/run_colmap_mesh.py` | poisson_mesher command adds `--PoissonMeshing.depth <value>` and `--PoissonMeshing.trim <value>` |
| `pipeline/config/pipeline_config.yaml` | under `colmap_mesh:` add `poisson_depth: 11`, `poisson_trim: 12` with the A01 comment |

## Edge cases

- Both keys are passed through from config; when absent the flags are omitted.
- Trim only discards low-density surface; do not substitute an absolute distance.
- Output filename stays `colmap_poisson_mesh.ply`.

## Must not change

Do not change Delaunay settings (ticket 21), stereo/fusion settings, or the OpenMVS route.

## Acceptance

- [ ] With the shipped config the poisson_mesher command contains
  `--PoissonMeshing.depth 11` and `--PoissonMeshing.trim 12`.
- [ ] Removing either key omits that flag only.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: colmap_mesh.poisson_depth: 11 and poisson_trim: 12 added; run_colmap_mesh.py passes both flags when present. yaml pass.
