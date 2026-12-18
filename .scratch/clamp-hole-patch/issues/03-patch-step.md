# 03: Patch step — fill small face holes, mark them `origin` = 1, write the record

**What to build:** a pipeline step that reads every split sherd, closes each open hole that is
small (largest empty circle ≤ 8 mm) and lies wholly inside one face, with a smooth surface that
carries the surrounding curve across, and writes a new PLY in which every vertex and triangle
carries `origin` (0 scanned, 1 patched), plus a JSON record of what was added and what was left
open and why. The split sherd is never changed. Spec: `../spec.md`.

**Answers:** U23

**Blocked by:** 01 (its census confirms the break-edge limits and how often triangulation would
fail on real rims, before the hidden check is written)

**Status:** needs-info — waiting on ticket 01's census; the lead then confirms or changes the
four limits below, writes the hidden check, and sets `ready-for-agent`

**Worker:** unassigned

**Budget:** medium 5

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
dependency.**

## Limits (config values, defaults; ticket 01 may change them before dispatch)

| Key | Default | Meaning |
|---|---|---|
| `max_circle_mm` | 8.0 | patch only if the largest empty circle inside the rim is at most this |
| `max_flip_frac` | 0.10 | leave open if more than this share of rim vertex normals are > 90° from the mean rim normal |
| `min_fold_distance_mm` | 2.0 | leave open if a fold vertex (steepest adjacent dihedral > `fold_deg`) lies closer than this to the rim |
| `fold_deg` | 60.0 | fold definition, as `scripts/experiments/render_fold.py` `vertex_fold_deg` |
| `max_bulge_mm` | 0.1 | no patched vertex ends more than this outside the fitted surface |

## The algorithm (`hole_patch.py`), in order

1. **Load** with `trimesh.load(path, process=False)`: processing merges and reorders vertices,
   and the original vertices must keep their order and values exactly. Refuse the mesh
   (`left-open: inconsistent-winding` on every hole, nothing added) when
   `mesh.is_winding_consistent` is false, because "outside" is then undefined.
2. **Find rims:** boundary edges are edges used by exactly one face; chain them into loops.
   A vertex with more than two boundary edges makes every loop through it
   `left-open: rim-not-simple`.
3. **Per loop, in mm** (`mm_per_unit` times mesh units):
   - fit the rim's least-squares plane; project the rim into it; if the projected polygon
     self-intersects, `left-open: rim-not-simple`;
   - largest empty circle: resample the projected rim at 0.1 mm, take scipy `Voronoi`
     vertices inside the polygon, diameter = 2 x the largest distance to the rim. Over
     `max_circle_mm`: `left-open: too-large` (this also catches the outline of an open sherd);
   - `flip_frac` over `max_flip_frac`, or a fold vertex nearer than `min_fold_distance_mm`
     (fold vertices on the rim itself excluded): `left-open: touches-break`.
4. **Ring and reference surface:** the two rings of real vertices around the rim (rim
   neighbours, then theirs). Outward direction `n` = normalised mean of their vertex normals.
   In a frame with `n` as the third axis, least-squares fit the quadric
   `w = a u² + b uv + c v² + d u + e v + f` to rim + ring vertices.
5. **Triangulate:** interior points on a hexagonal grid at spacing = mean rim edge length,
   kept only if inside the projected polygon and at least half a spacing from the rim. scipy
   `Delaunay` on rim + interior points in 2D; keep triangles whose centroid is inside the
   polygon. If any rim edge is missing from the kept triangles (Delaunay is not constrained),
   `left-open: triangulation-failed` and add nothing. Orient the new triangles so their normals
   agree with `n`.
6. **Lift and fair:** start interior points on the quadric. Then solve the bi-Laplace equation
   with the uniform umbrella operator over patch + two rings, interior patch vertices unknown,
   rim and both rings fixed (Liepa 2003; `scipy.sparse.linalg.spsolve`).
7. **No bulge:** for each new vertex, signed offset `s` from the quadric along `n`. Record the
   largest `s` (`bulge_before_mm`). Any vertex with `s > max_bulge_mm` moves back along `n` to
   exactly `max_bulge_mm`. Record the largest `s` after (`bulge_after_mm`, never above the limit)
   and the deepest inward `s` (`dip_mm`, reported, not limited).
8. **Write** original vertices then new ones, original faces then new ones;
   `vertex_attributes["origin"]` and `face_attributes["origin"]` as `uint8` (0 original, 1 new);
   export binary PLY. **Re-load the written file** and fail loudly if `origin` is missing or its
   counts differ: a silently dropped marking is the one failure this step must never have.
9. **Record** `sherd_NNN_patched.json` per mesh (fields in `../spec.md`, "Record file"), one
   entry per loop, including every left-open loop with its reason. A mesh with no holes still
   gets its PLY (all `origin` 0) and a record with zero patches, so every sherd has one.

## CLI (`patch_clamp_holes.py`)

`patch_clamp_holes.py --in-dir <split_sherds> --out-dir <split_sherds>/patched --mm-per-unit <F>
[--config pipeline/config/pipeline_config.yaml]`. Writes `<stem>_patched.ply`,
`<stem>_patched.json` per sherd and `patch_report.csv` (one row per loop) in `--out-dir`.
Exits non-zero, writing nothing, when `--mm-per-unit` is missing or not positive, or when
`--out-dir` resolves to `--in-dir`. Command-line limits override the config.

## Pipeline wiring

`pipeline_config.yaml`: a `patch_clamp_holes:` section with `enabled: false`, `mm_per_unit:
null` and the five limits. `pipeline_main.sh`: after Stage 3, when `enabled` is true, run the
CLI on the split folder; if `mm_per_unit` is null, the stage fails with a message saying why.
With `enabled: false` the pipeline's behaviour and outputs are unchanged.

## Tests (`pipeline/tests/test_hole_patch.py`, run with `python -m unittest discover -s pipeline/tests`)

Synthetic meshes, mm-per-unit 1:

- sphere of radius 40 (`trimesh.creation.icosphere(subdivisions=5)` scaled) with a hole of
  about 4 mm cut by removing faces: patched; loop count drops by one; every new vertex within
  0.1 mm outside the true sphere; original vertex array byte-identical;
- the same sphere with a hole of about 10 mm: `left-open: too-large`, nothing added;
- a hole cut across a cube's edge (subdivided box): `left-open: touches-break`;
- an open sheet (a sphere cap): its outline is `left-open: too-large`, never patched;
- `origin` survives write and re-load on vertices and faces, with counts equal to what was
  added; the input file's bytes unchanged;
- the CLI refuses a missing `--mm-per-unit` and `--out-dir` equal to `--in-dir`.

## Must not change

`pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt`,
every other stage's behaviour; with `enabled: false` the pipeline's outputs stay byte-identical.

## Acceptance

- [ ] The tests above pass; output pasted here.
- [ ] The lead's hidden check passes.
- [ ] Code tickets: branch merged into main and pushed, no job still running from it,
      worktree removed, branch deleted locally and on GitHub

## Comments
