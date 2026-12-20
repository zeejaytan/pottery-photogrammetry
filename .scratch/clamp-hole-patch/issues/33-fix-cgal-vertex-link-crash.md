# 33: Fix CGAL non-manifold vertex-link crash (`disconnected facet complexes`)

**What to build:** split non-manifold pinch vertices (vertices with `> 1` disconnected facet fans) only inside the temporary CGAL `Polyhedron_3` representation used by `fill_hole`, `refine`, and `fair`, and enforce vertex-link connectedness inside `_validate_halfedge_mesh` before writing any OFF file to CGAL. Map all output indices back to the caller's exact original `V` / `F` indices while keeping `patch_clamp_holes.enabled: false` and all 27 existing tests passing.

**Answers:** U23

**Blocked by:** None (Ticket 32 merged)

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-20)
**Branch:** 33-fix-cgal-vertex-link-crash, in /c/PR/worktrees/pottery-photogrammetry/33
**Worker:** DeepSeek

**Budget:** medium 5

**Hand-over:** DeepSeek V4.1 Flash on OpenCode Go (`dsh-opencode-go/deepseek-v4.1-flash`)

## Fault reproduced on real meshes (2026-12-20, Ticket 04 Spartan v4 run `37306795`)

- On `patch-val-a03-v4` (job `37306795`), `real_a03_plain_patch.log` logged:
  `CGAL::Polyhedron_incremental_builder_3<HDS>::add_vertex_to_facet(): input error: disconnected facet complexes at vertex ...`
  `involved facets are: ... (closed cycle) and.`
- This caused `CGAL vertex count 0 != ... after loading` on `sherd_01` and `sherd_03`, and a SIGSEGV (`FAILED 139:0`) inside CGAL on `sherd_04`.
- Root cause: `cgal_fill._validate_halfedge_mesh` only checks edge-manifoldness (`<= 2` faces per undirected edge, no duplicate directed halfedges, no degenerate triangles), NOT vertex-link connectedness. When excision or filling one of two touching holes leaves a vertex whose incident faces split into `>= 2` disconnected facet fans (for instance, a closed cycle plus an extra open fan), CGAL `Polyhedron_3(off)` rejects or crashes on the OFF file.

## Allowed files (strict)

Modify **only** these 3 files inside the worktree:
1. `pipeline/lib/cgal_fill.py`
2. `pipeline/tests/test_hole_patch.py`
3. `.scratch/clamp-hole-patch/issues/33-fix-cgal-vertex-link-crash.md` (append `## Comments` write-back only)

## Exact design

### 1. `pipeline/lib/cgal_fill.py` — edge & vertex-link validation

Split validation into focused helpers:
- `_validate_edge_manifold(Fused)`: performs the existing degenerate-triangle, duplicate-directed-halfedge, and undirected-edge-count `<= 2` checks; raises `CGALFillError("non-manifold-or-inconsistent-halfedge")`.
- `_vertex_face_fans(Fused)`: builds `v_faces[v]` and undirected `edge_faces[(min(u, w), max(u, w))]` from `Fused`. For each vertex `v` with `>= 2` incident faces, runs BFS/DFS over `v_faces[v]` where two faces incident to `v` are adjacent iff they share an edge incident to `v`. Returns dict `{v: [fan_0, fan_1, ...]}` ordered deterministically by smallest face index in each fan, with `fan_0` holding the smallest face index (and each fan's face indices sorted).
- `_validate_vertex_links(Fused)`: calls `_vertex_face_fans(Fused)` and raises `CGALFillError("non-manifold-vertex-link")` if any vertex has `len(fans) > 1`.
- `_validate_halfedge_mesh(Fused)`: calls `_validate_edge_manifold(Fused)` then `_validate_vertex_links(Fused)`. Because `_build_polyhedron` calls `_validate_halfedge_mesh`, CGAL `Polyhedron_3(off)` can NEVER receive a mesh with disconnected facet complexes.

### 2. `pipeline/lib/cgal_fill.py` — temporary vertex splitting & loop remap

Add two helpers:
- `_split_nonmanifold_vertices(Vused, Fused)`:
  - Calls `_validate_edge_manifold(Fused)` first.
  - If `len(Fused) == 0`, returns `(Vused.copy(), Fused.copy(), np.arange(len(Vused), dtype=np.int64), set())`.
  - Computes `fans_by_v = _vertex_face_fans(Fused)`.
  - Starts from `V_man = Vused.copy()`, `F_man = Fused.copy()`, `split_parent = list(range(len(Vused)))`, `split_orig = set()`, and `extra_verts = []`.
  - For every vertex `v` in sorted order where `len(fans_by_v[v]) > 1`:
    - Adds `v` to `split_orig`.
    - Keeps `fans_by_v[v][0]` using vertex `v`.
    - For each `fan` in `fans_by_v[v][1:]`:
      - Allocates `new_v = len(split_parent)`, appends `Vused[v]` to `extra_verts`, appends `v` to `split_parent`.
      - For each `fi` in `fan`: replaces every corner `k` in `F_man[fi]` where `Fused[fi, k] == v` with `new_v`.
  - If `extra_verts`, stacks `extra_verts` onto `V_man` (`float64`, shape `(-1, 3)`).
  - Returns `(V_man, F_man, np.asarray(split_parent, dtype=np.int64), split_orig)`.
- `_remap_loop_to_manifold(Fused, F_man, loop_c)`:
  - Builds undirected `edge_faces` from `Fused`.
  - For each cyclic edge `(u, v)` along `loop_c` (length `n`):
    - Looks up `fs = edge_faces.get((min(u, v), max(u, v)), [])`. If `len(fs) != 1`, returns `None`.
    - In `fi = fs[0]`, reads `(u_m, v_m)` from `F_man[fi]` at the corners where `Fused[fi]` equals `u` and `v`.
    - Stores `(u_m, v_m)` in `edge_man_ends[i]`.
  - For every `i` in `range(n)`: verifies `edge_man_ends[(i - 1) % n][1] == edge_man_ends[i][0]`. If any vertex disagrees (a bowtie pinch vertex on this loop whose previous and next loop edges belong to different fans), returns `None`.
  - Builds `loop_man = [edge_man_ends[i][0] for i in range(n)]`.
  - Verifies `len(set(loop_man)) == n`; otherwise returns `None`.
  - Returns `loop_man` (list of ints in `0..len(V_man)-1`).

### 3. `pipeline/lib/cgal_fill.py` — wire into `fill_hole`, `_fill_hole_polyline_fallback`, `refine`, `fair`

- **`fill_hole(V, F, loop, continuity=1)`**:
  - After `_compact(V, F)` and checking `loop_c >= 0`:
    - Call `V_man, F_man, split_parent, _split_orig = _split_nonmanifold_vertices(Vused, Fused)`.
    - Call `loop_man = _remap_loop_to_manifold(Fused, F_man, loop_c)`.
    - If `loop_man is None`, immediately return `_fill_hole_polyline_fallback(V, F, Vused, Fused, keep, loop, loop_c, continuity=continuity)`.
    - Otherwise build `P = _build_polyhedron(Polyhedron_3, V_man, F_man, td, "in")`, verify `len(v_handles) == len(V_man)` and `Voff0` matches `V_man` within `1e-9`.
    - Build `loop_handles = [v_handles[int(ci)] for ci in loop_man]`; find `h_border` (keeping the fallback to `_fill_hole_polyline_fallback` if `"no CGAL border halfedge matches the requested loop"`).
    - After `pmp.triangulate_refine_and_fair_hole`, verify `len(v_handles2) >= len(V_man)`, `_verify_originals_unchanged(V_man, Voff)`, and `set(v_handles2[: len(V_man)]).issuperset(set(v_handles))`.
    - Build `new_handle_to_offset = {vh: idx for idx, vh in enumerate(new_handles)}`.
    - Map output vertex ids via:
      - `if vh in old_set: return int(keep[int(split_parent[vindex0[vh]])])`
      - `return int(len(V) + new_handle_to_offset[vh])`
    - Keep original `V` and original `F` verbatim (`V2[:len(V)] == V`, `F2[:len(F)] == F`).
- **`_fill_hole_polyline_fallback(...)`**:
  - Change `_validate_halfedge_mesh(F_work)` to `_validate_edge_manifold(F_work)` so an unrelated distant pinch vertex does not abort fallback before `refine`/`fair` split it safely.
- **`refine(V, F, face_ids, density=math.sqrt(2.0))`**:
  - After `_compact(V, F)`, call `V_man, F_man, split_parent, _split_orig = _split_nonmanifold_vertices(Vused, Fused)`.
  - Build `P = _build_polyhedron(Polyhedron_3, V_man, F_man, td, "in")`; check `len(v_handles) == len(V_man)` and `Voff0` matches `V_man` within `1e-9`.
  - Keep `selected = [facets_before[i] for i in face_ids]` (valid because `F_man` preserves exact row order of `Fused`/`F`).
  - Verify `_verify_originals_unchanged(V_man, Voff)`.
  - Build `new_handle_to_offset = {vh: idx for idx, vh in enumerate(new_handles)}`.
  - Map `out_vid(vh)` via `int(keep[int(split_parent[vindex0[vh]])])` for `vh in old_set`, and `int(len(V) + new_handle_to_offset[vh])` for new handles.
- **`fair(V, F, vertex_ids, continuity=1)`**:
  - After `_compact(V, F)` and computing `target_comp`:
    - Call `V_man, F_man, split_parent, split_orig = _split_nonmanifold_vertices(Vused, Fused)`.
    - If `any(ci in split_orig for ci in target_comp)`: raise `CGALFillError("non-manifold-fair-target")`.
    - Build `P = _build_polyhedron(Polyhedron_3, V_man, F_man, td, "in")`; check `len(v_handles) == len(V_man)` and `Voff0` matches `V_man` within `1e-9`.
    - `targets = [v_handles[ci] for ci in sorted(target_comp)]`.
    - After `pmp.fair(P, targets, int(continuity))`, verify all non-target vertices in `range(len(V_man))` stayed within `1e-9` of `V_man[non_target]`, and write `V2[int(keep[ci])] = Voff[vindex[v_handles[ci]]]`.

Note: because `v_handles` is verified against `V_man` order right after loading, `vindex0[vh]` reliably identifies the exact compact-manifold vertex index even if `P.vertices()` order ever changes after mutation (it does not hurt to verify `vindex0` is also consistent with `old_set`). Keep Python 3.9+ compatibility and do NOT import `PIL`/`Pillow` or `rtree`.

### 4. `pipeline/tests/test_hole_patch.py` — 3 new offline regression tests

Keep all 27 existing tests passing and add:
1. `test_cgal_validate_rejects_disconnected_vertex_complex`: two closed tetrahedra sharing 1 vertex (all edges manifold, vertex link disconnected) -> `_validate_halfedge_mesh` raises `CGALFillError` containing `"non-manifold-vertex-link"`.
2. `test_cgal_fill_refine_fair_with_distant_pinch_vertex`: open hole on one side of a sphere + disconnected-fan pinch vertex (`(closed cycle) + extra fan`) attached to an unrelated vertex on the opposite side -> `fill_hole`, `refine`, and `fair` all succeed without CGAL error, preserving original `V` verbatim; and calling `fair` directly on the pinch vertex itself raises `CGALFillError("non-manifold-fair-target")`.
3. `test_sequential_holes_closed_cycle_plus_open_fan`: mesh with a shared vertex between a closed-ring hole and an adjacent open hole (reproducing job `37306795` where filling hole 1 leaves `(closed cycle) + <open fan>` at the shared vertex) -> `repair_mesh` repairs both holes cleanly (`failed_defects == 0`, 0 boundary loops, original `V` preserved verbatim).

## Must not change

`pipeline/config/pipeline_config.yaml` (`enabled` must remain `false`), `pipeline/lib/hole_patch.py`, `pipeline/lib/defect_detect.py`, `pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt`, `scripts/experiments/`. No commit, push, SSH, or Slurm.

## Acceptance

- [ ] All 27 existing + 3 new tests pass (`python -m unittest discover -s pipeline/tests -v`).
- [ ] Compliance table and full test summary recorded in `## Comments`.
- [ ] Branch merged into `main`, pushed, worktree closed cleanly.
- [ ] Ticket 04 Spartan validation re-run against the fixed code.

## Comments
