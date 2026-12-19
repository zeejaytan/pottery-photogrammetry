# 03: Repair step — fill holes, remove stubs, repair closed patches, mark `origin` = 1

**What to build:** a pipeline step that reads every split sherd and repairs every clamp defect so the surface is smooth like the rest of the face (spec decision 1, amended 2026-12-19). Face holes use CGAL Liepa fill; edge holes are split along a curve joining the scanned edge either side (Wang et al. 2012), filled per part, and given the measured cross-section. Protruding **clamp stubs** and **closed-over clamp patches** funnel into the same repair core via hybrid visibility+geometry detection (conservator, 2026-12-19): camera + `masks_measure` visibility in the pipeline (catches smooth `< 0.1 mm` closed patches and stubs), plus geometric fallback for standalone PLYs. Added/replacement geometry gets `origin` = 1 in a new PLY; JSON records removed stub geometry; inputs are never modified. Spec: `../spec.md`.

**Answers:** U23

**Blocked by:** None (tickets 01 and 05 resolved)

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-19)
**Branch:** 03-patch-step, in /c/PR/worktrees/pottery-photogrammetry/03
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** large 8

**Hand-over:** DeepSeek — hidden check written by the lead after tickets 01 and 05, kept
outside the worktree (never shown to the worker)

**CGAL route:** Route A — `cgal` SWIG Python bindings (`cgal==6.0.1.post202410241521` on Spartan Python 3.9, verified in ticket 05 job `37275215`; laptop Python 3.13 uses `cgal>=6.2.1` with the same API). Four verified traps for `cgal_fill.py`: (1) compact unreferenced vertices before building `Polyhedron_3` (unconnected vertices crash `Polyhedron_incremental_builder_3`); (2) iterate `P.halfedges()` with `h.is_border()` (never unnormalized `P.border_halfedges()`); (3) keep surviving original vertex coords directly from input numpy `V` rather than OFF round-trip (`~7.6e-11` mm drift); (4) call 4-arg `refine(P, flist, outf, outv)` (5-arg wrapper bug in `cgal-swig-bindings` passes `fairing_continuity`; 4-arg uses CGAL default `sqrt(2)`).

## Files

| File | Change |
|---|---|
| `pipeline/lib/defect_detect.py` | new: multi-view visibility projection and geometric stub + closed-patch detectors, no CLI |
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
| `group_spread_deg` | 45.0 | normal group accepted when all members lie within this of mean |
| `surface_split_deg` | 60.0 | two groups are separate surfaces if means differ by more than this |
| `max_hole_perimeter_mm` | 150.0 | longer loop is an open-sheet `outline`, not filled |
| `large_span_mm` | 8.0 | larger holes/stubs get `large` flag (repaired anyway) |
| `max_bulge_mm` | 0.1 | max outward offset of any patched vertex above any fitted surface |
| `rim_trim_mm` | 0.0 | width trimmed round each rim before filling (Rummel 2024) |
| `edge_entry_tol_mm` | 0.5 | max gap between quadric intersection curve and scanned edge at entry |
| `min_observed_views` | 3 | min unoccluded in-mask views (within `visibility_max_incidence_deg`) |
| `visibility_max_incidence_deg` | 70.0 | grazing looks beyond 70° ignored |
| `visibility_out_of_mask_frac` | 0.5 | min out-of-mask fraction (unoccluded views) to seed stubs |
| `visibility_max_views` | 0 | `0` = all views; positive N subsamples evenly |
| `stub_concave_dihedral_deg` | 25.0 | concave crease seed for stub collars (convex edges ignored) |
| `stub_min_height_mm` | 1.5 | min height above outer quadric (A03 stubs 2.8–35.3 mm; clay p90 RMS 0.33) |
| `stub_min_vertices` | 15 | min vertices per stub cluster (smallest A03 cluster 29) |
| `stub_max_area_frac` | 0.15 | guard: max fraction of sherd area per stub |
| `stub_collar_mm` | 0.5 | collar expansion step until height above outer quadric < 0.3 mm |
| `closed_patch_min_vertices` | 10 | min vertices per closed-patch region |
| `closed_patch_max_area_frac` | 0.20 | guard: max fraction of sherd area per closed patch |
| `closed_patch_min_dev_mm` | 0.5 | geo fallback: min |dev| from 6–12 mm annulus quadric |
| `closed_patch_rms_mult` | 3.5 | geo fallback: 3 mm plane-fit RMS multiple of sherd median |
| `closed_patch_min_rms_mm` | 0.5 | geo fallback: RMS floor (excluding fold vertices > 35°) |
| `smoothness_radius_mm` | 3.0 | plane-fit radius for Decision 4 smoothness check |

## The algorithm (`hole_patch.py`), in order

1. **Load** with `trimesh.load(path, process=False)`: processing merges and reorders vertices,
   and the original vertices must keep their order and values exactly. If
   `mesh.is_winding_consistent` is false, every hole is `failed: inconsistent-winding` and
   nothing is added.
2. **Find rims and defects:** boundary edges are edges used by exactly one face; chain them
   into loops. A vertex with more than two boundary edges: split the loops at it so each is
   simple. A loop longer than `max_hole_perimeter_mm` is `outline`, listed and not filled.
   - **2a. Visibility (`defect_detect.compute_visibility`, optional):** reuse existing
     `vertex_attributes["n_views"]` if present on the PLY; otherwise, if `--colmap-sparse` and
     `--masks-dir` are supplied, load cameras and poses (reusing `pipeline/lib/colmap_io.py`
     for TXT models and supporting BIN COLMAP models; scaling coordinates into the COLMAP
     frame explicitly via `--colmap-mm-per-unit` or the sidecar so there is no silent frame
     mismatch), and run occluded z-buffer/ray visibility against `masks_measure` with the
     `visibility_max_incidence_deg` (70°) incidence check to compute `n_views` (`uint8`,
     saturated at 255) and `out_of_mask_frac`. Sanity floor: fail loudly if median
     `n_views < min_observed_views` when cameras and masks were supplied.
   - **2b. Stub detection (`defect_detect.detect_stubs`):** seed from
     `out_of_mask_frac >= visibility_out_of_mask_frac` (when visibility is available) AND
     geometry-only seeds: (i) concave-collar edges where `dot(n_a, c_b - c_a) > 0` and dihedral
     `>= stub_concave_dihedral_deg` (convex break edges have `dot < 0` and are never seeded),
     taking smaller separated components with collar perimeter `<= max_hole_perimeter_mm` and
     `area_frac <= stub_max_area_frac`; (ii) smooth-base protrusions on non-fold vertices
     (`vertex_fold_deg <= 35°`) standing `>= stub_min_height_mm` above a robust 6–12 mm annulus
     quadric. Expand outward by `stub_collar_mm` until height above the outer 2-ring quadric
     drops below 0.3 mm, verify `n_vertices >= stub_min_vertices` and
     `worst_height_removed_mm >= stub_min_height_mm` (or visibility-seeded), and record
     `n_vertices_removed`, `n_faces_removed`, `removed_area_mm2`, `protrusion_extent_mm`,
     `worst_height_removed_mm` and `large` (`protrusion_extent_mm > large_span_mm`).
   - **2c. Closed-patch detection (`defect_detect.detect_closed_patches`):** on faces not
     already excised as stubs: when `n_views` is available, connected components with
     `n_views < min_observed_views` (`n_vertices >= closed_patch_min_vertices`,
     `area_frac <= closed_patch_max_area_frac`) are accepted even when geometric deviation is
     `< 0.1 mm`; when `n_views` is absent, geometry-only fallback flags non-fold
     (`vertex_fold_deg <= 35°`) connected patches where `|deviation| >= closed_patch_min_dev_mm`
     OR local 3 mm plane-fit RMS `>= max(closed_patch_rms_mult * sherd_median_rms,
     closed_patch_min_rms_mm)`, expanded by 1 ring to clean clay.
   - **2d. Excision and unified loop repair:** delete excised stub and closed-patch faces,
     merge touching defect loops cleanly (primary kind precedence `stub` > `closed-patch` >
     `hole`), and pass every resulting boundary loop through Steps 3–8 identically.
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
9. **Write:** when zero faces were removed (open holes only, `rim_trim_mm == 0`), keep all
   original vertices in exact 1:1 order and byte-identical coordinates, followed by new
   vertices. When faces were removed (stub, closed-patch, or `rim_trim_mm > 0`), drop
   unreferenced vertices so no floating ghost stub points remain, keeping every surviving
   scanned vertex byte-identical in its original relative order (`origin` = 0), followed by
   new vertices (`origin` = 1) (conservator, 2026-12-19). Write original faces then new ones
   (removed faces dropped); `vertex_attributes["origin"]` and `face_attributes["origin"]` as
   `uint8` (0 original, 1 new), `vertex_attributes["inferred_edge"]` as `uint8` (1 on the
   inferred edge, else 0), and `vertex_attributes["n_views"]` as `uint8` when computed or
   present on input. Export binary PLY. **Re-load the written file** and fail loudly if
   `origin`, `inferred_edge` (or `n_views` when written) is missing or its counts differ: a
   silently dropped marking is the one failure this step must never have. Carry `.scale.json`
   onto the output PLY via `pipeline/lib/scale_sidecar.carry_sidecar` when present.
10. **Record** `sherd_NNN_patched.json` per mesh (fields in `../spec.md`, "Record file"), one
    entry per defect, including per-defect `repaired_smoothness_rms_mm` and
    `surrounding_face_rms_mm` (`smoothness_radius_mm` plane-fit RMS), removed stub stats, and
    the method per defect (`cgal-liepa`, `cgal-liepa-split-edge`, stub trim, closed-patch
    fairing). A mesh with no defects still gets its PLY (all `origin` 0) and a record with zero
    defects.

## CLI (`patch_clamp_holes.py`)

`patch_clamp_holes.py --in-dir <split_sherds> --out-dir <split_sherds>/patched --mm-per-unit <F>
[--config pipeline/config/pipeline_config.yaml] [--colmap-sparse <dir>] [--masks-dir <dir>]
[--colmap-mm-per-unit <F>]`. Writes `<stem>_patched.ply`,
`<stem>_patched.json` per sherd and `patch_report.csv` (one row per defect/loop) in `--out-dir`,
and prints one line per `failed` defect. Exits non-zero, writing nothing, when `--mm-per-unit`
is missing or not positive, or when `--out-dir` resolves to `--in-dir`. Exits 3 after writing
everything when any defect `failed`, so a failure cannot pass unseen. Command-line limits
override the config.

## Pipeline wiring

`pipeline_config.yaml`: a `patch_clamp_holes:` section with `enabled: false`, `mm_per_unit:
null` and the limits. `pipeline_main.sh`: after Stage 3, when `enabled` is true, run the CLI on
the split folder, passing `--colmap-sparse "${WORK_DIR}/dense/sparse"` and `--masks-dir
"${WORK_DIR}/dense/masks/openmvs"` when present; `mm_per_unit` null fails the stage with a
message saying why; exit 3 fails the stage. With `enabled: false` the pipeline's behaviour and
outputs are unchanged.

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
- **face stub:** r=40 mm sphere with a fused 12 mm protruding cone/cylinder: detected, excised
  with 0 unreferenced stub vertices remaining, refilled within 0.1 mm outside the true sphere,
  `large` flag set, removed stats recorded in JSON;
- **edge stub:** 60 x 40 x 8 slab with a fused stub on a long edge: detected, excised, refilled
  as a 2-surface `edge` within 0.2 mm of the true surface;
- **clean sharp-edge non-regression:** 60 x 40 x 8 slab with no defects: 0 stubs, 0 closed
  patches, all `origin` = 0, original vertices preserved 1:1;
- **smooth closed patch (visibility-driven):** r=40 mm sphere with `n_views` = 0 on a 6 mm disk
  and 0.00 mm geometric deviation: detected as `closed-patch`, refilled, `origin` = 1, bulge
  <= 0.1 mm;
- **bumpy closed patch (geometry-only fallback):** r=40 mm sphere with a 2.0 mm outward bump
  and no `n_views`: detected as `closed-patch`, refilled within 0.1 mm outside the true sphere;
- **visibility occlusion test:** synthetic pinhole camera + binary mask masking out a 6 mm
  disk: `n_views` == 0 inside the masked disk and on the occluded back hemisphere, `n_views` >= 3
  on the visible unmasked hemisphere;
- the CLI refuses a missing `--mm-per-unit` and `--out-dir` equal to `--in-dir`, and exits 3
  when a hole fails (a non-manifold rim fixture that cannot be split).

## Must not change

`pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt` (the lead adds `cgal==6.0.1.post202410241521` in its own commit and runs `scripts/experiments/env_parity.slurm` after review), and every other stage's behaviour; with `enabled: false` the pipeline's outputs stay byte-identical.

## Acceptance

- [ ] The tests above pass; output pasted here.
- [ ] The lead's hidden check passes.
- [ ] `env_parity.slurm` after the requirements commit: final `sacct` State/ExitCode here.
- [ ] Code tickets: branch merged into main and pushed, no job still running from it,
      worktree removed, branch deleted locally and on GitHub

## Comments

- 2026-12-19: Conservator confirmed hybrid visibility+geometry detection (pipeline camera+`masks_measure`, standalone geometric fallback) and dropping unreferenced vertices from excised stubs/patches/rim trims (surviving vertices byte-identical in relative order; 1:1 indices when zero faces removed). Added `defect_detect.py`, limits, Steps 2a–2d, Steps 9–10 updates, CLI flags, and six synthetic tests. Waiting only on ticket 05's CGAL route.

- 2026-12-19 worker report (no commit/push/SSH/Slurm):
  - Files created: `pipeline/lib/cgal_fill.py`, `pipeline/lib/defect_detect.py`,
    `pipeline/lib/hole_patch.py`, `pipeline/bin/patch_clamp_holes.py`,
    `pipeline/tests/test_hole_patch.py`.
  - Files changed: `pipeline/config/pipeline_config.yaml` (`patch_clamp_holes:` with
    `enabled: false`, `mm_per_unit: null` and all 22 limits),
    `pipeline/bin/pipeline_main.sh` (Stage 3b after Stage 3, enabled-only, dense sparse +
    openmvs masks when present, null mm_per_unit and exit-3 failures fail the stage).
  - Verification:
    `python -m unittest discover -s C:/PR/worktrees/pottery-photogrammetry/03/pipeline/tests -p test_hole_patch.py -v`
    -> `Ran 19 tests in 103.135s` / `OK` (exit 0).
    `bash -n pipeline/bin/pipeline_main.sh` -> exit 0.
    `yaml.safe_load(pipeline/config/pipeline_config.yaml)` parsed `patch_clamp_holes`
    with 24 keys (`enabled: false`, `mm_per_unit: None`).
    `git status --short -- pipeline/bin/split_sherds.py pipeline/lib/mesh_splitter.py pipeline/requirements.txt`
    -> empty; protected files unchanged. `git status --short -- pipeline/` shows only the
    two modified allowed files above and the five new files under `pipeline/`.
  - Added `test_cli_exit_3_on_non_manifold_rim` (non-manifold edge fixture) as well as
    the inconsistent-winding failure test; detection uses full-geometry robust
    verification fits, `stub_collar_mm` expansion, and the configured 1.5 mm
    smooth-base height floor.
  - Note: on local trimesh 4.6.13 extra PLY properties are exposed through
    `mesh.metadata["_ply_raw"]` (not `vertex_attributes`); our loader reads that raw
    structure and the suite verifies `origin`/`inferred_edge`/`n_views` as `uint8` with
    exact counts after re-load.

**End state:** ready
