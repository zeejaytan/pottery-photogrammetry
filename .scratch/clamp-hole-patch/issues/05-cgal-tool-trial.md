# 05: Tool trial — CGAL's hole fill from the pipeline's Python 3.9 on Spartan

**What to build:** a yes/no answer, with numbers, to "can the pipeline call CGAL's
`triangulate_refine_and_fair_hole` on Spartan and get back which faces and vertices it added?",
before ticket 03 is rewritten around it (`../spec.md`, "Method and tool"). No pipeline change.

**Answers:** U23

**Blocked by:** None (can start immediately)

**Status:** resolved
**Branch:** 05-cgal-tool-trial, in /c/PR/worktrees/pottery-photogrammetry/05
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Route A first: the `cgal` Python bindings

- Build a throwaway venv on the system Python 3.9 at
  `/data/gpfs/projects/punim2657/Photogrammetry/envs/cgal_trial` (never under `$HOME`, never
  the pipeline's own `envs/pipeline`). The newest CPython 3.9 Linux wheel is
  `cgal==6.0.1.post202410241521` (cgal 6.2.1 needs Python ≥ 3.11); install it with the pins
  from `pipeline/requirements.txt`.
- Script `scripts/experiments/cgal_fill_trial.py`: an icosphere of radius 40 mm
  (subdivisions 5), a hole about 6 mm across cut by removing faces; load it as a CGAL
  `Polyhedron_3`; call `triangulate_refine_and_fair_hole` with `fairing_continuity` 1 (the
  binding's signature is in `SWIG_CGAL/Polygon_mesh_processing/CGAL_Polygon_mesh_processing.i`
  of https://github.com/CGAL/cgal-swig-bindings; open issue #282 reports argument errors, so
  try the documented signature first and report every error verbatim); write the result to PLY.
- Report: did it run; the number of faces and vertices it says it added; whether those match
  the difference in counts; the largest distance of an added vertex from the true sphere, and
  whether any lies outside it, in mm; run time.
- **The three part-by-part calls ticket 03 needs for holes over an edge**, each tried and
  reported the same way (runs or not, error text verbatim): `triangulate_hole_polyline` on a
  given closed list of points (half the hole's rim plus a straight line of points across it),
  returning triangles; `refine` on those faces (density control factor √2), returning the
  new faces and vertices; `fair` on a named set of vertices with `fairing_continuity` 1, all
  others held fixed. Ticket 03 is designed around these; if any is missing from the bindings,
  say which.

## Route B only if A fails: MeshRepair command line

- Build https://github.com/ssh4net/MeshRepair at commit `0b3ee48` against conda-forge
  `cgal-cpp` and `eigen`, with the conda package cache under
  `/data/gpfs/projects/punim2657/Photogrammetry/conda_pkgs` (never `~/.conda`). Run
  `meshrepair in.ply out.ply --continuity 1 --holes_only` on the same sphere and report the same
  numbers. MeshRepair has no part-by-part calls; if route B is the one that works, say so, and
  the lead decides between a small C++ program on the same CGAL build and another route.

## How to run

On a compute node (one small CPU Slurm job, or a held allocation), never the login node, except
`pip install` itself, which Spartan's Python page allows on the login node. Run directory
`Photogrammetry/runs/<YYYYMMDD-HHMM>_<git7>_cgal-trial/`. Poll each job with
`C:/PR/scripts/slurm_poll.sh <JOBID>` to a final state.

## Acceptance

- [x] Which route worked (or that neither did), with the error text for any that failed.
      **Route A worked** (`cgal==6.0.1.post202410241521` on Spartan system Python 3.9.25 at
      `/data/gpfs/projects/punim2657/Photogrammetry/envs/cgal_trial`). All 4 calls ran natively
      in `< 1 ms` each; Route B not needed.
- [x] The numbers above, for the route that worked, and the run id.
      Run `20261219-2103_8a3f468_cgal-trial-v3` (commit `8a3f468`, job `37275215`):
      cut sphere r=40.0 mm, 10,235 vertices (7 unconnected dropped), 20,452 faces, 1 simple
      loop (16 rim vertices, span 6.137 mm).
      - `triangulate_refine_and_fair_hole(P, h, facet_out, vertex_out, sqrt(2), 1)`: `ran=True`,
        `0.880 ms`, reported 22 faces / 4 vertices (matches actual delta 22 / 4),
        `orig_vertices_unchanged=True` (`orig_max_move_mm=7.60e-11 mm` from OFF round-trip),
        `max_abs_radial_error_mm=0.003747 mm`, `max_outward_mm=-0.000718 mm`,
        `any_outside_sphere=False`.
      - `triangulate_hole_polyline(points, triangles_out)`: `ran=True`, `0.391 ms`, 16 points ->
        14 triangles.
      - `refine(P, patch_faces, facet_out, vertex_out, sqrt(2))`: `ran=True`, `0.038 ms`,
        0 new faces/vertices on the 6 mm `triangulate_hole` patch (note: upstream
        `cgal-swig-bindings` 5-arg wrapper passes `fairing_continuity` instead of
        `density_control_factor`; 4-arg `refine(P, flist, outf, outv)` uses CGAL default
        `sqrt(2)`).
      - `fair(P, target_vertices, 1)`: `ran=True`, `0.118 ms`, 4 targets moved `0.097243 mm`,
        `non_target_max_move_mm=0.0 mm`.
- [x] Final `sacct` State/ExitCode of every job recorded below.
      - `37274745` (`20261219-2044_8234f3a_cgal-trial`, `cascade`): `FAILED 139:0` (`00:00:03`,
        `spartan-bm022`) — 7 unconnected vertices crashed `Polyhedron_incremental_builder_3`;
        fixed in `8cb4fae`.
      - `37275123` (`20261219-2058_8cb4fae_cgal-trial-v2`, `sapphire`): `FAILED 139:0`
        (`00:00:05`, `spartan-bm176`) — `Polyhedron_3.border_halfedges()` without
        `normalize_border()`; fixed in `8a3f468`.
      - `37275215` (`20261219-2103_8a3f468_cgal-trial-v3`, `sapphire`): `COMPLETED 0:0`
        (`00:00:04`, `spartan-bm162`).
- [x] Code tickets: branch merged into main and pushed, no job still running from it,
      worktree removed, branch deleted locally and on GitHub

## Must not change

`pipeline/` and `pipeline/requirements.txt` (adding `cgal` there is a separate commit followed by
`scripts/experiments/env_parity.slurm`, after the conservator agrees the method).

## Comments

2026-12-19 worker write-back (scaffolding complete; no Spartan run, no commit):

- Files created under `scripts/experiments/`: `cgal_fill_trial.py`, `build_cgal_trial_env.sh`,
  `cgal_fill_trial.slurm`, `build_meshrepair_route_b.sh`, `cgal_route_b_trial.slurm`,
  `test_cgal_fill_trial.py`.
- Verification run from `C:/PR/worktrees/pottery-photogrammetry/05`:
  - `python -m unittest discover -s scripts/experiments -p test_cgal_fill_trial.py -v`
    -> `Ran 12 tests in 11.761s` / `OK` (exit 0).
  - `bash -n` on all four `.sh`/`.slurm` scripts -> no syntax errors (exit 0).
  - `git status --short` lists only the six new untracked files above;
    `git diff -- pipeline/` is empty.
- Not run by the worker: Spartan SSH, `build_cgal_trial_env.sh`, any Slurm submission,
  `build_meshrepair_route_b.sh`, or commit/push. The lead runs the environment build and
  the registered Route A job; Route B remains the fallback.

**End state:** ready

- 2026-12-19 lead verification:
  `verified: trial_results_37275215.json & sacct -X -j 37275215 -> COMPLETED 0:0, all 4 Route A calls ran=True`.
  Artifacts fetched to `pottery-photogrammetry/artifacts/clamp-hole-patch/05/`.
  Traps passed forward to ticket 03: compact unreferenced vertices before `Polyhedron_3`,
  iterate `P.halfedges()` with `h.is_border()`, keep original numpy `V` directly (no OFF
  round-trip drift), and call 4-arg `refine(P, flist, outf, outv)`.

