# 31: Fix real-mesh faults in Ticket 03 repair code (curved-sherd stub runaway, rollback crash, edge-fill halfedge collision)

**What to build:** targeted fixes for the three real-mesh faults surfaced by Ticket 04's Spartan runs (`37284812`, `37285386`, `37285387`) in Ticket 03's `pipeline/lib/` modules, keeping `patch_clamp_holes.enabled: false` and all 19 existing Ticket 03 tests passing.

**Answers:** U23

**Blocked by:** None

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-20)
**Branch:** 31-fix-real-mesh-repair-faults, in /c/PR/worktrees/pottery-photogrammetry/31
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** medium 5

**Hand-over:** DeepSeek V4.1 Flash on OpenCode Go (`dsh-opencode-go/deepseek-v4.1-flash`) — hidden acceptance check written by lead outside worktree

## Faults reproduced on real meshes (2026-12-20)

1. **`Pot_C_Piece_01` (job `37285387`, `FAILED 3:0`):** without `n_views`, `defect_detect.detect_stubs` removed **4,028 of 23,114 faces (17.4% of the sherd)** and **2,063 of 11,875 vertices** as two giant `"stub"` regions (`perimeter 327.0 mm / height 42.0 mm` and `perimeter 353.5 mm / height 23.4 mm`), both becoming `outcome: outline` (`perimeter-too-long`) with 0 repaired defects.
2. **Real A03 `sherd_01.ply` (jobs `37284812`, `37285386`, `FAILED 1:0`):** CGAL rejected a duplicate shared halfedge during edge-fill (`facet 58099 shares a halfedge from vertex 15434 to vertex 28954 with facet 855`), and `_finish_failed` (`pipeline/lib/hole_patch.py:1262`) then committed mutated `Fd` without `Vd`, crashing with `IndexError: index 44883 is out of bounds for axis 0 with size 44883`.
3. **Real A03 `sherd_01.ply` Test 1 (job `37285386`):** without `n_views`, `defect_detect.detect_stubs` fired on real sherd 1 and failed with `surfaces-unclear`.

## Exact fixes

### 1. `pipeline/lib/defect_detect.py` — stop geometry-only stub/closed-patch runaway on curved thin-walled sherds

- **`_reference_frame_for_region`:**
  - Exclude all `seed_vertices` and their 1-ring neighbours from the reference annulus points (accept optional `adj=None` and `fold=None` parameters).
  - Select surrounding non-seed vertices around the seed boundary (`1.0..12.0 mm` from the seed boundary vertices, falling back to `1.0..20.0 mm` if `< 12` points), filtered to same-side clean clay: `dot(normals[v], avg_n) >= 0.5` AND `fold[v] <= 35.0` (so thin curved walls never grab opposite faces or break edges).
  - Require the robust quadric fit on those clean same-side surrounding vertices to achieve `inlier_frac >= 0.70` and `rms <= 0.60` mm; return `None` otherwise. Record `"fit_ok": True` on valid fits.
- **`_grow_region`:**
  - Accept pre-built `tree=None` (avoid rebuilding `cKDTree(V)` per seed).
  - Bound expansion tightly to the seed neighbourhood: only consider non-seed vertices within Euclidean distance `<= max(4.0, 6.0 * collar_mm)` of the nearest seed vertex (or `<= seed_radius + max(4.0, 6.0 * collar_mm)` from the seed centroid) whose height above `ref` is `>= 0.3 mm`, so a local quadric fitted to a 4–12 mm patch cannot walk 70 mm across a curved vessel wall.
- **`_region_boundary_perimeter(V, F, face_indices)`:**
  - New helper computing total length (mm) of edges shared by exactly 1 face in `face_indices` and 1 face outside `face_indices` (or single-incident boundary edges of the excised set).
- **`detect_stubs`:**
  - Reject any stub candidate whose `_region_boundary_perimeter(V, F, face_indices) > float(max_hole_perimeter_mm)` (never excise a region whose resulting hole would be rejected as an `outline`).
  - For geometric seeds (`not visibility_seeded`):
    - Reject immediately if `ref is None` (keep the zero-coefficient flat plane fallback ONLY for `visibility_seeded` stubs).
    - Measure `seed_heights = heights_all[seed_arr]` on the seed vertices themselves: require `float(np.max(seed_heights)) >= float(stub_min_height_mm)` AND `float(np.median(seed_heights)) >= 0.35 * float(stub_min_height_mm)`.
    - Keep existing `stub_min_vertices`, `stub_max_area_frac`, and `worst_h / lateral_radius >= 0.9` checks.
- **`detect_closed_patches`:**
  - Accept `max_hole_perimeter_mm=150.0` (wired from `hole_patch.py` via `cfg["max_hole_perimeter_mm"]`).
  - In the geometry-only fallback, also reject any candidate whose `_region_boundary_perimeter(V, F, face_idx) > float(max_hole_perimeter_mm)`.

### 2. `pipeline/lib/hole_patch.py` — safe `_finish_failed` rollback

- Immediately after the Step 3 `rim_trim_mm` block (before `try:` around line 1313), snapshot `Fd_pre_fill = Fd.copy()` and `face_origin_pre_fill = face_origin_d.copy()`.
- Inside `_finish_failed`, commit ONLY `Fw = Fd_pre_fill` and `face_origin = face_origin_pre_fill` (never mutated `Fd` / `face_origin_d` from partial face/edge fill).
- Assert `len(Fw) == 0 or int(Fw.max()) < len(Vw)` after rollback.
- Pass `max_hole_perimeter_mm=float(cfg["max_hole_perimeter_mm"])` when calling `dd.detect_closed_patches`.

### 3. `pipeline/lib/hole_patch.py` & `pipeline/lib/cgal_fill.py` — prevent duplicate halfedge / non-manifold collisions

- **`hole_patch.py` `_orient_patch_faces(F_existing, T)`:**
  - Count orientation agreement ONLY against **boundary edges of `F_existing`** (undirected edges used by exactly 1 face in `F_existing`), never interior edges.
- **`hole_patch.py` `_resolve_patch_edge_collisions(Vd, Fd, T_global, outline)`:**
  - Call in Step 6 edge-fill right after `T_global = _orient_patch_faces(Fd, T_global)` and BEFORE appending `T_global` to `Fd`.
  - Drop any degenerate triangles (`a == b or b == c or c == a`) from `T_global`.
  - For any undirected edge `(u, v)` in `T_global` that is an **interior diagonal of `T_global`** (not an edge of the current part's `outline`) AND already exists in `Fd` (either `>= 2` incident faces or any directed halfedge collision `(u, v)`), split that edge cleanly by appending a midpoint vertex `m = 0.5 * (Vd[u] + Vd[v])` to `Vd` and replacing each triangle in `T_global` touching `(u, v)` with two triangles through `m` (preserving winding and adding `m` to `defect_new_vertices`), iterating until no interior diagonal collides with `Fd`.
  - Verify `np.vstack([Fd, T_global])` has no edge with `> 2` incident faces and no duplicate directed halfedge `(u, v)`; if a boundary collision still remains, raise `RuntimeError("non-manifold-patch-edge")` so `_finish_failed` rolls back cleanly to `Fd_pre_fill`.
- **`cgal_fill.py` `_build_polyhedron`:**
  - Before writing OFF and calling `Polyhedron_3(off)`, validate `Fused` in pure numpy/Python: no degenerate triangles (`a == b or b == c or c == a`), no undirected edge with `> 2` incident faces, and no duplicate directed halfedge `(u, v)`. Raise `CGALFillError("non-manifold-or-inconsistent-halfedge")` cleanly before CGAL touches OFF.

### 4. `pipeline/tests/test_hole_patch.py` — 4 new offline regression tests

Keep all 19 existing tests passing, and add:
1. `test_curved_thin_sherd_no_false_stubs_and_fills_gap`: curved thin-walled shell (`R=85 mm`, thickness `6 mm`, ~110×90 mm span, mild interior noise, 14 mm open interior hole, NO `n_views`): `detect_stubs` removes 0 faces, `repair_mesh` repairs the open hole cleanly (`removed_faces_total == 0`, `failed_defects == 0`, watertight).
2. `test_curved_thin_sherd_real_stub_still_detected`: same curved shell with a real 10 mm protruding clamp stub -> `detect_stubs` catches and repairs only the stub (`perimeter <= 150 mm`, `failed_defects == 0`).
3. `test_finish_failed_rollback_no_index_error`: monkeypatch `cg.refine` to raise `CGALFillError("boom")` during an edge-hole repair -> `repair_mesh` does not raise `IndexError`, `F_out.max() < len(V_out)`, returns `failed=True` with `failed_defects >= 1`.
4. `test_edge_fill_colliding_interior_diagonal_and_cgal_precheck`: pinched edge-hole where two non-adjacent rim vertices share an existing interior edge in `Fd` -> midpoint split resolves collision cleanly (`failed_defects == 0`); plus `_build_polyhedron` / `fill_hole` raises `CGALFillError` on a synthetic duplicate-halfedge mesh.

## Must not change

`pipeline/config/pipeline_config.yaml` (`enabled` must remain `false`), `pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt`, `scripts/experiments/`. No commit, push, SSH, or Slurm.

## Acceptance

- [ ] All 19 existing + 4 new tests pass (`python -m unittest discover -s pipeline/tests -v`).
- [ ] Lead's hidden acceptance check passes (`accept.py` exit 0).
- [ ] Branch merged into `main`, pushed, worktree closed cleanly.
- [ ] Ticket 04 Spartan validation jobs re-run against the fixed code.

## Comments
