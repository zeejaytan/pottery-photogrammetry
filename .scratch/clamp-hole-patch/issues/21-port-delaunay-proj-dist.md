# 21: Port DelaunayMeshing `max_proj_dist 5`

**What to build:** the COLMAP Delaunay mesher uses `--DelaunayMeshing.max_proj_dist 5`
instead of COLMAP's default 20, which collapsed 6.9M A01 fused points to 270k vertices and
made the sherds lumpy; 5 gives 2.67M faces, comparable to the other methods. Ported from
ticket 02 row 20.

**Answers:** none

**Blocked by:** 20 (the COLMAP dense route)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/colmap_mesh.slurm:117-124` — `max_proj_dist` is a merge radius in
  pixels; default 20 collapsed points on A01, 5 gives 2.67M faces; below 5 gains little.

## Files

| File | Change |
|---|---|
| `pipeline/bin/run_colmap_mesh.py` | delaunay_mesher command adds `--DelaunayMeshing.max_proj_dist <value>` |
| `pipeline/config/pipeline_config.yaml` | under `colmap_mesh:` add `delaunay_max_proj_dist: 5` with the A01 comment |

## Edge cases

- Value is passed through from config; if the key is absent do not add the flag.
- Do not run `max_proj_dist` as a distance in mm; it is pixels.
- Do not change the output filename `colmap_delaunay_mesh.ply`.

## Must not change

Do not change Poisson settings (ticket 22), stereo/fusion settings, or the OpenMVS route.

## Acceptance

- [ ] With the shipped config the delaunay_mesher command contains
  `--DelaunayMeshing.max_proj_dist 5`.
- [ ] Removing the key omits the flag.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: colmap_mesh.delaunay_max_proj_dist: 5 added; run_colmap_mesh.py passes --DelaunayMeshing.max_proj_dist from the key and omits it when absent. yaml/py_compile pass.
