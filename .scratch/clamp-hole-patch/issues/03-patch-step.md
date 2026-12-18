# 03: Patch step — fill every hole, carry scanned edges across, mark `origin` = 1, write the record

**What to build:** a pipeline step that reads every split sherd and closes **every** open hole,
including holes that run over a break edge or through the wall. Each surface the hole touches is
continued smoothly across it, and where two meet, the edge inside the hole copies the shape of
the scanned edge on either side of it: as sharp or as worn as the sherd's own edge, nothing
invented. It writes a new PLY in which every vertex and triangle carries
`origin` (0 scanned, 1 patched), and a JSON record of what was added. The split sherd is never
changed. Spec: `../spec.md` (decisions 2, 3 and 7 as corrected by the conservator on 2026-12-18).

**Answers:** U23

**Blocked by:** 01 (its census confirms the surface-grouping angles and the 150 mm outline
length on real holes), 05 (whether CGAL's hole fill runs from the pipeline's Python)

**Status:** needs-info — method under the conservator's review (`../spec.md`, "Method and
tool", 2026-12-18). If agreed, steps 4-6 below (triangulate, refine, fair) are replaced by
CGAL's `triangulate_refine_and_fair_hole` with `fairing_continuity` 1, applied to each part of
the hole after it is split along the interpolated edge line (Wang et al. 2012 structure). Then
the lead rewrites this ticket, writes the hidden check, and sets `ready-for-agent`

**Worker:** unassigned

**Budget:** large 8

**Hand-over:** DeepSeek — hidden check written by the lead after ticket 01, kept outside the
worktree (never shown to the worker)

## Files

| File | Change |
|---|---|
| `pipeline/lib/hole_patch.py` | new: the algorithm below, no CLI |
| `pipeline/bin/patch_clamp_holes.py` | new: CLI over a folder of sherd PLYs |
| `pipeline/tests/test_hole_patch.py` | new: `unittest` tests on synthetic meshes (no pytest in the env) |
| `pipeline/config/pipeline_config.yaml` | add a `patch_clamp_holes:` section, `enabled: false` |
| `pipeline/bin/pipeline_main.sh` | after Stage 3 (split), run the step only when enabled |

Python 3.9 with numpy, scipy and trimesh as pinned in `pipeline/requirements.txt`. **No new
dependency.** The two MIT Liepa implementations may be read for the triangulation and
refinement and adapted with a comment naming the source:
https://github.com/russelmann/hole-filling-liepa, https://github.com/kentechx/hole-filling.

## Limits (config values, defaults; ticket 01 may change them before dispatch)

| Key | Default | Meaning |
|---|---|---|
| `group_spread_deg` | 45.0 | a normal group is accepted when every member is within this of the group mean |
| `surface_split_deg` | 60.0 | two groups are separate surfaces when their means differ by more than this |
| `max_hole_perimeter_mm` | 150.0 | a longer loop is the outline of an open sheet: listed as `outline`, not filled |
| `large_span_mm` | 8.0 | holes with a larger span get the `large` flag (filled anyway) |
| `max_bulge_mm` | 0.1 | no patched vertex ends more than this outside any fitted surface |

## The algorithm (`hole_patch.py`), in order

1. **Load** with `trimesh.load(path, process=False)`: processing merges and reorders vertices,
   and the original vertices must keep their order and values exactly. If
   `mesh.is_winding_consistent` is false, every hole is `failed: inconsistent-winding` and
   nothing is added, because "outside" is then undefined.
2. **Find rims:** boundary edges are edges used by exactly one face; chain them into loops.
   A vertex with more than two boundary edges: split the loops at it so each loop is simple
   (each visit of the vertex closes one loop). A loop longer than `max_hole_perimeter_mm` is
   `outline`, listed and not filled.
3. **Surfaces round the hole:** the two rings of real vertices around the rim (rim neighbours,
   then theirs), rim included. Group their unit vertex normals with k-means for k = 1, 2, 3
   (fixed seed); take the smallest k where every member is within `group_spread_deg` of its
   group mean, then merge groups whose means are within `surface_split_deg`. If no k up to 3
   meets the spread rule: `failed: surfaces-unclear`. Result: `n_surfaces` 1 (`face`),
   2 (`edge`) or 3 (`through-wall`). For each surface `j`: outward direction `n_j` (normalised
   group mean) and a quadric `w = a u² + b uv + c v² + d u + e v + f` least-squares fitted to
   its group, in a frame with `n_j` as the third axis. Also record each surface's RMS residual
   (its scan noise, used by ticket 04).
4. **Triangulate in 3D** (Liepa 2003 §3.1): minimum-weight triangulation of the rim polygon by
   dynamic programming over rim vertices, weight = (largest dihedral angle with neighbours,
   then area), lexicographic. Not a planar projection: a hole that wraps an edge folds over
   itself in any single plane. A rim of more than 400 vertices is first decimated for the DP
   only (every second vertex as a guide, all rim vertices kept in the final faces).
5. **Refine** (Liepa §3.2): centroid insertion with density factor √2 to the mean edge length
   of the ring, plus edge flips that improve the Delaunay criterion, never splitting or flipping
   a rim edge. Orient the new triangles consistently with their real neighbours.
6. **Fair** (Liepa §3.3): bi-Laplace with the uniform umbrella operator over patch + two rings,
   interior patch vertices unknown, rim and both rings fixed (`scipy.sparse.linalg.spsolve`).
   For `n_surfaces` = 1, this is the shape; go to step 8.
7. **Carry the scanned edge across** (`n_surfaces` ≥ 2). The edge inside the hole must follow
   the sherd's own edge on either side of it, as sharp or as worn as that edge is: never
   sharpened, never rounded by a rule (conservator, 2026-12-18: "not sharper or rounded off, it
   should follow rest of the sherds, don't invent anything").
   - **Envelope.** For each interior patch vertex `p`, project it onto every surface quadric
     along that surface's `n_j`. The sherd is the solid on the inner side of every surface near
     the hole, so take the projection that lies inside (not outside by more than 1e-6 mm) all
     the other surfaces; when several qualify, the one closest to `p`. Call it `e(p)` and label
     `p` with that surface. The two surfaces of each edge meet along their intersection curve
     `C` (Newton steps on the two quadric equations).
   - **Where the edge enters the hole.** For each pair of adjacent surfaces, the rim vertices
     where the ring's normal group changes from one to the other: two entry points per edge
     crossing (an `edge` hole has two, a `through-wall` hole four). If `C` passes more than
     0.5 mm from the scanned edge at either entry point (the ring vertices there with the
     steepest dihedral angle), the surfaces do not continue cleanly: `failed: edge-does-not-continue`.
   - **The scanned edge's profile, either side.** On each side of the hole, take the ring
     vertices within 3 mm of `C` and within 5 mm of that entry point. For each, its distance `s`
     from `C` (measured along the surface) and its depth `d` below the envelope (how far inside
     the two fitted surfaces it sits). Bin by `s` at 0.25 mm and take the median `d` per bin:
     this is the edge's profile there, `d_A(s)` and `d_B(s)`. A sharp edge gives `d` ≈ 0 at
     every `s`; a worn one gives a depth that falls to 0 a few mm from `C`. No profile is assumed.
   - **Apply it.** For each patch vertex within 3 mm of `C`: `t` = its fraction along `C`
     from entry A to entry B; depth = `(1 − t) d_A(s) + t d_B(s)`; move it from `e(p)` inward by
     that depth, along the bisector of the two surfaces' `n_j`. Every other patch vertex stays
     at `e(p)`. Nothing else shapes the edge: no snapping, no smoothing after this step.
   - Vertices within 0.5 mm of `C` are the **inferred edge**; record its length in mm.
8. **No bulge:** for each new vertex and each surface, the signed offset `s` along `n_j` from
   that surface. Record the largest `s` over all (`bulge_before_mm`). A vertex with
   `s > max_bulge_mm` for some surface moves back along that `n_j` to exactly `max_bulge_mm`.
   Record the largest after (`bulge_after_mm`, never above the limit) and the deepest inward
   offset from its own surface (`dip_mm`, reported, not limited).
9. **Write** original vertices then new ones, original faces then new ones;
   `vertex_attributes["origin"]` and `face_attributes["origin"]` as `uint8` (0 original, 1 new),
   and `vertex_attributes["inferred_edge"]` as `uint8` (1 on the inferred edge, else 0). Export
   binary PLY. **Re-load the written file** and fail loudly if `origin` or `inferred_edge` is missing
   or its counts differ: a silently dropped marking is the one failure this step must never have.
10. **Record** `sherd_NNN_patched.json` per mesh (fields in `../spec.md`, "Record file"), one
    entry per loop. A mesh with no holes still gets its PLY (all `origin` 0) and a record with
    zero patches, so every sherd has one.

## CLI (`patch_clamp_holes.py`)

`patch_clamp_holes.py --in-dir <split_sherds> --out-dir <split_sherds>/patched --mm-per-unit <F>
[--config pipeline/config/pipeline_config.yaml]`. Writes `<stem>_patched.ply`,
`<stem>_patched.json` per sherd and `patch_report.csv` (one row per loop) in `--out-dir`, and
prints one line per `failed` hole. Exits non-zero, writing nothing, when `--mm-per-unit` is
missing or not positive, or when `--out-dir` resolves to `--in-dir`. Exits 3 after writing
everything when any hole `failed`, so a failure cannot pass unseen. Command-line limits override
the config.

## Pipeline wiring

`pipeline_config.yaml`: a `patch_clamp_holes:` section with `enabled: false`, `mm_per_unit:
null` and the five limits. `pipeline_main.sh`: after Stage 3, when `enabled` is true, run the
CLI on the split folder; if `mm_per_unit` is null, the stage fails with a message saying why;
exit 3 fails the stage. With `enabled: false` the pipeline's behaviour and outputs are unchanged.

## Tests (`pipeline/tests/test_hole_patch.py`, run with `python -m unittest discover -s pipeline/tests`)

Synthetic meshes, mm-per-unit 1:

- **face hole:** sphere of radius 40 (`trimesh.creation.icosphere(subdivisions=5)` scaled), a
  hole about 4 mm across cut by removing faces: `patched`, `face`; the loop is gone; every new
  vertex within 0.1 mm outside the true sphere; original vertex array byte-identical;
- **large face hole:** the same sphere, a hole about 20 mm across: `patched`, `large` flag;
  every new vertex within 0.1 mm outside the true sphere;
- **sharp edge hole:** a closed slab 60 x 40 x 8 (box, subdivided to ~0.5 mm edges), a hole
  about 12 mm across cut over one long edge: `patched`, `edge`, two surfaces; every new vertex
  within 0.2 mm of the true box surface, so the patched edge is as sharp as the box's;
- **worn edge hole:** the same slab with that long edge rounded to a 1.5 mm radius
  (fillet) before the hole is cut: every new vertex within 0.2 mm of the true rounded surface,
  so the patched edge is rounded to the same radius, no sharper and no rounder;
- **edge that changes along its length:** the fillet radius running from 0.5 mm on one side
  of the hole to 2.0 mm on the other: every new vertex within 0.2 mm of the true surface
  (the profile is interpolated between the two sides, not taken from one);
- **through-wall hole:** the sharp slab, a notch about 15 mm across cut through the 8 mm wall
  at one edge (removing faces of both large faces and the edge face between them): `patched`,
  `through-wall`, three surfaces; both edges within 0.2 mm of the true ones;
- **open sheet:** a sphere cap: its outline is `outline`, never filled;
- `origin` and `inferred_edge` survive write and re-load on vertices and faces, with counts equal to
  what was added; the input file's bytes unchanged;
- the CLI refuses a missing `--mm-per-unit` and `--out-dir` equal to `--in-dir`, and exits 3
  when a hole fails (force one with a non-manifold rim fixture that cannot be split).

## Must not change

`pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt`,
every other stage's behaviour; with `enabled: false` the pipeline's outputs stay byte-identical.

## Acceptance

- [ ] The tests above pass; output pasted here.
- [ ] The lead's hidden check passes.
- [ ] Code tickets: branch merged into main and pushed, no job still running from it,
      worktree removed, branch deleted locally and on GitHub

## Comments
