# 03: Repair step — fill holes, remove stubs, repair closed patches, mark `origin` = 1

**What to build:** a pipeline step that reads every split sherd and repairs **every clamp
defect**, not only open holes, so the surface is smooth like the rest of the sherd's face
(spec decision 1, amended 2026-12-19). Holes on one face are filled with CGAL's Liepa fill.
Holes over an edge are split along a line joining the scanned edge either side (Wang et al.
2012), each part is filled the same way, and the edge's cross-section measured on the scanned
edge either side is carried across: as sharp or as worn as the sherd's own edge, nothing
invented. **Also in scope:** remove protruding **clamp stubs** (spikes/horns/ridges standing
proud of the face, back to clean clay, continuing the face across) and repair **closed-over
clamp patches** (no open boundary; clamp areas the mesher closed into a hump, dent or
irregular patch so the face continues smoothly like the rest of the sherd). Those two parts
are not yet detailed in the algorithm below; their detector and repair are to be added from
ticket 01's inventory before this ticket is dispatched. Every added or replacement vertex and
triangle carries `origin` = 1 in a new PLY, with a JSON record that also records removed stub
geometry. The split sherd is never changed. Spec: `../spec.md` (decisions 1–4, 7–8 and
"Method and tool", agreed by the conservator 2026-12-19).

**Answers:** U23

**Blocked by:** 05 (which route reaches CGAL on Spartan, and whether the three part-by-part
calls exist)

**Status:** needs-info — method agreed 2026-12-19; ticket 01 inventory landed (no real open
clamp holes on OpenMVS; 26 stub clusters up to 35 mm; 11 carved-rim closed patches measured).
Waiting on ticket 05 and the lead's stub/closed-patch detector design for the amended scope;
the lead then fills in the "CGAL route" line and limits, writes the hidden check, and sets
`ready-for-agent`

**Worker:** unassigned

**Budget:** large 8

**Hand-over:** DeepSeek — hidden check written by the lead after tickets 01 and 05, kept
outside the worktree (never shown to the worker)

**CGAL route:** _to be filled in from ticket 05 (the `cgal` Python bindings at
6.0.1.post202410241521 in the pipeline venv, or a small C++ program on conda-forge `cgal-cpp`)_

## Files

| File | Change |
|---|---|
| `pipeline/lib/hole_patch.py` | new: the algorithm below, no CLI |
| `pipeline/lib/cgal_fill.py` | new: the only module that touches CGAL; four functions, below |
| `pipeline/bin/patch_clamp_holes.py` | new: CLI over a folder of sherd PLYs |
| `pipeline/tests/test_hole_patch.py` | new: `unittest` tests on synthetic meshes (no pytest in the env) |
| `pipeline/config/pipeline_config.yaml` | add a `patch_clamp_holes:` section, `enabled: false` |
| `pipeline/bin/pipeline_main.sh` | after Stage 3 (split), run the step only when enabled |
| `pipeline/requirements.txt` | add `cgal` at the version ticket 05 used, **in its own commit**, then run `scripts/experiments/env_parity.slurm` |

## `cgal_fill.py` — the CGAL seam

Everything else works on numpy arrays (vertices `(n,3)` float64, faces `(m,3)` int64), so the
route can change without touching the algorithm.

- `fill_hole(V, F, loop, continuity=1)` → `(V2, F2, new_vertex_ids, new_face_ids)`:
  `triangulate_refine_and_fair_hole` on that boundary loop.
- `fill_polyline(points)` → triangles over a closed list of 3D points:
  `triangulate_hole_polyline`.
- `refine(V, F, face_ids, density=sqrt(2))` → `(V2, F2, new_vertex_ids, new_face_ids)`.
- `fair(V, F, vertex_ids, continuity=1)` → `V2`: only the named vertices move.

Each converts arrays to a CGAL mesh and back, and checks on return that original vertices are
unchanged and in the same order; if not, it raises.

## Limits (config values, defaults; tickets 01 and 05 may change them before dispatch)

| Key | Default | Meaning |
|---|---|---|
| `group_spread_deg` | 45.0 | a normal group is accepted when every member is within this of the group mean |
| `surface_split_deg` | 60.0 | two groups are separate surfaces when their means differ by more than this |
| `max_hole_perimeter_mm` | 150.0 | a longer loop is the outline of an open sheet: listed as `outline`, not filled |
| `large_span_mm` | 8.0 | holes with a larger span get the `large` flag (filled anyway) |
| `max_bulge_mm` | 0.1 | no patched vertex ends more than this outside any fitted surface |
| `rim_trim_mm` | 0.0 | width of clamp-blended surface removed round each rim before filling (Rummel 2024); set from ticket 01's renders |
| `edge_entry_tol_mm` | 0.5 | how far the two surfaces' meeting line may pass from the scanned edge at an entry point |

## The algorithm (`hole_patch.py`), in order

1. **Load** with `trimesh.load(path, process=False)`: processing merges and reorders vertices,
   and the original vertices must keep their order and values exactly. If
   `mesh.is_winding_consistent` is false, every hole is `failed: inconsistent-winding` and
   nothing is added.
2. **Find rims and defects:** boundary edges are edges used by exactly one face; chain them
   into loops. A vertex with more than two boundary edges: split the loops at it so each is
   simple. A loop longer than `max_hole_perimeter_mm` is `outline`, listed and not filled.
   Stubs and closed-over clamp patches have no boundary loop and are found separately (spec
   decision 1; detector to be specified from ticket 01).
3. **Rim trim** (only if `rim_trim_mm` > 0): remove the faces with any vertex within
   `rim_trim_mm` of the rim, measured along the surface; the removed faces and vertices are
   recorded in the JSON (count and area) and the loop is re-found. Removed scanned surface is
   replaced by patch like the rest of the hole and marked `origin` = 1.
4. **Surfaces round the hole:** the two rings of real vertices around the rim (rim
   neighbours, then theirs), rim included. Group their unit vertex normals with k-means for
   k = 1, 2, 3 (fixed seed); take the smallest k where every member is within
   `group_spread_deg` of its group mean, then merge groups whose means are within
   `surface_split_deg`. No k up to 3 meets the rule: `failed: surfaces-unclear`. Result:
   `n_surfaces` 1 (`face`), 2 (`edge`) or 3 (`through-wall`). For each surface `j`: outward
   direction `n_j` (normalised group mean), a quadric
   `w = a u² + b uv + c v² + d u + e v + f` least-squares fitted to its group in a frame with
   `n_j` as the third axis, and its RMS residual (that surface's scan noise, used by ticket 04).
5. **Face hole** (`n_surfaces` = 1): `cgal_fill.fill_hole(..., continuity=1)`. Go to step 8.
6. **Edge hole** (`n_surfaces` ≥ 2) — split along the edge line, fill each part.
   - **Entry points.** For each pair of adjacent surfaces, the rim vertices where the ring's
     normal group changes from one to the other: two per edge crossing (an `edge` hole has two,
     a `through-wall` hole four, paired by which two surfaces they separate).
   - **Scanned edge either side.** At each entry point, the run of ring vertices with the
     steepest dihedral angle (as `scripts/experiments/render_fold.py` `vertex_fold_deg`)
     within 3 mm outside the hole; fit a line to it for the edge's direction there.
   - **Check it continues.** The two surfaces' quadrics meet along a curve; if that curve passes
     more than `edge_entry_tol_mm` from the scanned edge at either entry point:
     `failed: edge-does-not-continue`.
   - **Edge line across the hole** (Wang et al. 2012, cubic spline): a cubic Hermite curve
     from one entry point to its pair, with the two fitted directions as tangents (scaled to
     the distance between the points), sampled at the ring's mean edge length.
   - **Split and fill.** The edge line cuts the rim into parts (two for `edge`, three for
     `through-wall`). Each part's closed outline is its rim run plus the edge line(s).
     `fill_polyline` each outline, append the triangles, then `refine` the new faces, then
     `fair` the new interior vertices with `continuity=1`, keeping the rim, both real rings and
     the edge-line vertices fixed. Fill the parts in order, so each later part's outline shares
     the edge-line vertices already placed.
7. **Carry the edge's cross-section** (`n_surfaces` ≥ 2), so the edge inside the hole is as
   sharp or as worn as the sherd's own edge either side (conservator, 2026-12-18: "not sharper
   or rounded off, it should follow rest of the sherds, don't invent anything"):
   - On each side, the ring vertices within 3 mm of the edge line's extension and within 5 mm
     of the entry point. For each, its distance `s` from the edge (along the surface) and its
     depth `d` below the corner formed by the two fitted quadrics. Bin `s` at 0.25 mm and take
     the median `d` per bin: the profiles `d_A(s)` and `d_B(s)`. A sharp edge gives `d` ≈ 0; a
     worn one a depth that falls to 0 a few mm from the edge. No profile is assumed.
   - For each patch vertex within 3 mm of the edge line: `t` = its fraction along the line from
     A to B; depth = `(1 − t) d_A(s) + t d_B(s)`; move it inward by that depth along the
     bisector of the two surfaces' `n_j`. Edge-line vertices move too (at `s` = 0). No snapping
     or smoothing after this.
   - Patch vertices within 0.5 mm of the edge line after this step are the **inferred edge**;
     record its length in mm.
8. **No bulge:** for each new vertex and each surface, the signed offset `s` along `n_j` from
   that surface. Record the largest over all (`bulge_before_mm`). A vertex with
   `s > max_bulge_mm` for some surface moves back along that `n_j` to exactly `max_bulge_mm`.
   Record the largest after (`bulge_after_mm`, never above the limit) and the deepest inward
   offset from its own surface (`dip_mm`, reported, not limited).
9. **Write** original vertices then new ones, original faces then new ones (faces removed by
   the rim trim dropped, their vertices kept so indices do not move);
   `vertex_attributes["origin"]` and `face_attributes["origin"]` as `uint8` (0 original, 1 new),
   `vertex_attributes["inferred_edge"]` as `uint8` (1 on the inferred edge, else 0). Export
   binary PLY. **Re-load the written file** and fail loudly if `origin` or `inferred_edge` is
   missing or its counts differ: a silently dropped marking is the one failure this step must
   never have.
10. **Record** `sherd_NNN_patched.json` per mesh (fields in `../spec.md`, "Record file"), one
    entry per loop, with the method per hole (`cgal-liepa` or `cgal-liepa-split-edge`). A mesh
    with no holes still gets its PLY (all `origin` 0) and a record with zero patches.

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
null` and the limits. `pipeline_main.sh`: after Stage 3, when `enabled` is true, run the CLI on
the split folder; `mm_per_unit` null fails the stage with a message saying why; exit 3 fails the
stage. With `enabled: false` the pipeline's behaviour and outputs are unchanged.

## Tests (`pipeline/tests/test_hole_patch.py`, run with `python -m unittest discover -s pipeline/tests`)

Synthetic meshes, mm-per-unit 1:

- **face hole:** sphere of radius 40 (`trimesh.creation.icosphere(subdivisions=5)` scaled), a
  hole about 4 mm across cut by removing faces: `patched`, `face`; the loop is gone; every new
  vertex within 0.1 mm outside the true sphere; original vertex array byte-identical;
- **large face hole:** the same sphere, a hole about 20 mm across: `patched`, `large`; every new
  vertex within 0.1 mm outside the true sphere;
- **sharp edge hole:** a closed slab 60 x 40 x 8 (box, subdivided to ~0.5 mm edges), a hole
  about 12 mm across cut over one long edge: `patched`, `edge`, two surfaces; every new vertex
  within 0.2 mm of the true box surface;
- **worn edge hole:** the same slab with that edge rounded to a 1.5 mm radius before the hole is
  cut: every new vertex within 0.2 mm of the true rounded surface;
- **edge whose wear changes:** the rounding running from 0.5 mm on one side of the hole to 2.0 mm
  on the other: every new vertex within 0.2 mm of the true surface;
- **through-wall hole:** the sharp slab, a notch about 15 mm across cut through the 8 mm wall
  at one edge: `patched`, `through-wall`, three surfaces; both edges within 0.2 mm of the true
  ones;
- **open sheet:** a sphere cap: its outline is `outline`, never filled;
- `origin` and `inferred_edge` survive write and re-load, with counts equal to what was added;
  the input file's bytes unchanged;
- the CLI refuses a missing `--mm-per-unit` and `--out-dir` equal to `--in-dir`, and exits 3
  when a hole fails (a non-manifold rim fixture that cannot be split).

## Must not change

`pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, every other stage's behaviour;
with `enabled: false` the pipeline's outputs stay byte-identical. `requirements.txt` changes only
in its own commit, as above.

## Acceptance

- [ ] The tests above pass; output pasted here.
- [ ] The lead's hidden check passes.
- [ ] `env_parity.slurm` after the requirements commit: final `sacct` State/ExitCode here.
- [ ] Code tickets: branch merged into main and pushed, no job still running from it,
      worktree removed, branch deleted locally and on GitHub

## Comments
