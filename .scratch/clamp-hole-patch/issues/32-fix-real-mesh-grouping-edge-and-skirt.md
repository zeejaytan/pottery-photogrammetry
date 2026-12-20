# 32: Robust surface grouping, edge-entry smoothing, pinch-loop CGAL fill, and closed-patch hump skirt

**What to build:** targeted fixes for the four real-mesh bottlenecks surfaced by Ticket 04's Spartan v3 runs (`37291580` across 10 real A03 sherds and `37291598` on `Pot_C_Piece_01`), keeping `patch_clamp_holes.enabled: false` and all 23 existing tests passing.

**Answers:** U23

**Blocked by:** None (Ticket 31 merged)

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-20)
**Branch:** 32-fix-real-mesh-grouping-edge-and-skirt, in /c/PR/worktrees/pottery-photogrammetry/32
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** medium 5

**Hand-over:** DeepSeek V4.1 Flash on OpenCode Go (`dsh-opencode-go/deepseek-v4.1-flash`) — hidden acceptance check written by lead outside worktree

## Faults reproduced on real meshes (2026-12-20, post-Ticket 31)

1. **`surfaces-unclear` (dominant blocker):**
   - `Pot_C_Piece_01` (job `37291598`): 3/3 remaining real scan gaps (`102 mm`, `118 mm`, `45 mm` perimeters) failed `surfaces-unclear`.
   - Test 1 `hole_edge` (job `37291580`): 39/44 failed `surfaces-unclear`.
   - Real A03 plain (job `37291580`): 36/54 failures were `surfaces-unclear`.
   - Cause: `group_surfaces` requires 100% of every vertex normal in the 2-ring band (`~300–900` vertices) to lie within `45°` of its cluster mean (`k ≤ 3`).
2. **`edge-entry-unclear`:** 10/54 real A03 failures and stray `hole_face` edge-entry failures caused by single-edge normal flicker along the rim or a second surface touching only ring 2.
3. **`no CGAL border halfedge matches the requested loop`:** 8/54 real A03 failures when pinch/bowtie vertices cause CGAL's border cycle to walk a combined figure-8 longer than `len(loop)` (or stale loops after an earlier defect/trim).
4. **Geometry-only closed-patch hump skirt:** on Test 1 `synthetic_closed_patch` (`+2.5 mm` Gaussian hump, no `n_views`), stopping before the skirt left shoulders of `0.18–1.06 mm` median (`0.33–1.73 mm` p95).

## Exact fixes

### 1. `pipeline/lib/hole_patch.py` — robust `group_surfaces`

- Keep the strict pass first (`for k in (1, 2, 3): max(angs) < group_spread_deg - 1e-6`) so clean synthetic meshes keep exact current behaviour (e.g. a sharp 90° box edge still selects `k=2`, never `k=1`).
- If strict fails for all `k in (1, 2, 3)`, run a **robust pass** for `k in (1, 2, 3)`:
  - Require each non-empty cluster to contain at least `max(3, int(0.05 * n_members))` vertices (so k-means cannot spend a cluster on 1–2 outlier normals).
  - Require for every non-empty cluster `j` that `float(np.percentile(angs, 90)) < float(group_spread_deg) - 1e-6`, AND overall fraction of ring vertices within `group_spread_deg` of their assigned cluster mean is `>= 0.90`.
  - Take the smallest `k in (1, 2, 3)` passing that robust rule (only raise `surfaces-unclear` if no `k` up to 3 passes).
- After merging clusters within `surface_split_deg`, when fitting each surface quadric (`fit_quadric_surface`), exclude outlier ring vertices whose normal deviates `> group_spread_deg` from the final group mean `g["normal"]` (when at least 6 inlier vertices remain in that group), so outlier rim normals do not corrupt the quadric fit or `rms_mm`.

### 2. `pipeline/lib/hole_patch.py` — cyclic smoothing for `rim_edge_labels` + face-fill fallback

- Add module-level helper `_smooth_rim_edge_labels(labels, min_run_frac=0.05)` operating cyclically on `rim_edge_labels` (length `k`):
  - Count transitions `(i, a, b)` where `a != b` and group by unordered pair `(min(a, b), max(a, b))`. If `transitions` is non-empty and every pair already has `len(trs) == 2`, return `list(labels)` unchanged.
  - Otherwise, iteratively absorb the shortest contiguous cyclic run of length `< max(2, int(round(min_run_frac * k)))` into its neighbouring run (preferring the neighbour that borders it on both sides when identical, else the longer neighbour), stopping as soon as all remaining pairs have `len(trs) == 2` or only 1 distinct label remains.
  - If after smoothing a pair still has `> 2` transitions (e.g., 4+ alternating runs), iteratively merge the shortest run whose removal reduces transition count while preserving every present surface label, up to `k` iterations.
- In Step 6 (right after building `rim_edge_labels` and calling `_smooth_rim_edge_labels`):
  - If `transitions` is empty (only 1 surface label exists along the actual rim — meaning the second surface only touched ring 2, not the hole rim), fall back cleanly to Step 5 face fill (`cg.fill_hole` with the single dominant rim surface) instead of raising `edge-entry-unclear`.

### 3. `pipeline/lib/hole_patch.py` & `pipeline/lib/cgal_fill.py` — pinch/bowtie boundary loops and stale loops

- In `hole_patch.py` (at the top of the `for loop in loops:` iteration): verify whether the consecutive edges of `loop` are still single-incident boundary edges of current `Fw`. If zero edges remain boundary edges (already closed by an earlier defect), skip cleanly; if partially altered, re-match to the current boundary loop in `find_boundary_loops(Fw)` sharing the most vertices.
- In `cgal_fill.py` (`fill_hole`):
  - Try `_border_halfedge_for_loop(P, loop_handles)` -> `pmp.triangulate_refine_and_fair_hole` as today.
  - If `_border_halfedge_for_loop` raises `CGALFillError("no CGAL border halfedge matches the requested loop")`: verify all `n` edges of `loop` exist as single-incident boundary edges in `Fused`, then fall back inside `fill_hole` to CGAL's own `fill_polyline` + `refine` + `fair`:
    - Call `fill_polyline(Vused[loop_c])` -> orient new triangles consistently with boundary edges of `Fused`, drop degenerate triangles, split any colliding interior diagonal at its midpoint so `Fused + T` stays manifold, append to `Fused`, call CGAL `refine` on the new faces, and call CGAL `fair` (`continuity=continuity`) on the newly added interior vertices (keeping all original + rim vertices fixed).
    - Verify original vertices are unchanged and in exact order before returning `(V2, F2, new_vertex_ids, new_face_ids)`.

### 4. `pipeline/lib/defect_detect.py` — geometry-only closed-patch hump skirt expansion

- In `detect_closed_patches` geometry-only fallback: before the final 1-ring expansion, fit a clean surrounding reference quadric via `_reference_frame_for_region(V, normals, tree, comp_set, normals, adj=adj_keep, fold=fold)`.
- If `ref is not None`, expand `expanded` across `adj_keep` (bounded within Euclidean distance `<= 4.0 mm` of `comp_set` and staying on `vertex_has_nonstub` and `fold <= 35.0`) to include any connected skirt vertex with `abs(height_above_ref) >= 0.15 mm`, then apply 1 final ring on `adj_keep` so the cut lands on clean clay; keep the existing `area_frac <= closed_patch_max_area_frac` and `_region_boundary_perimeter <= max_hole_perimeter_mm` guards.

### 5. `pipeline/tests/test_hole_patch.py` — 4 new offline regression tests

Keep all 23 existing tests passing and add:
1. `test_group_surfaces_tolerates_noisy_rim_outliers`: 1-surface curved hole and 2-surface edge hole with ~5% noisy outlier ring normals (`>55°` off mean) still classify cleanly as 1 and 2 surfaces; sharp 90° edge still classifies as 2 surfaces (never collapses to 1).
2. `test_edge_entry_smoothing_and_face_fallback`: (a) `_smooth_rim_edge_labels` collapses noisy 1-edge flicker `[0,0,0,0,1,0,1,1,1,1]` to 2 transitions; (b) a hole where ring 2 has a second surface but all rim edges belong to surface 0 falls back cleanly to face fill (`failed_defects == 0`).
3. `test_pinch_vertex_bowtie_loops_repaired`: two open face holes sharing a single bowtie/pinch vertex (4 boundary edges at one vertex) both repair cleanly via `repair_mesh` (`failed_defects == 0`, 0 boundary loops, original vertices preserved).
4. `test_geometry_closed_patch_hump_skirt_repaired`: smooth `+2.5 mm` Gaussian hump (10 mm diameter, no `n_views`) on an `r=40 mm` sphere repairs cleanly with `max_abs_radial_error <= 0.18 mm` (skirt shoulder removed).

## Must not change

`pipeline/config/pipeline_config.yaml` (`enabled` must remain `false`), `pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt`, `scripts/experiments/`. No commit, push, SSH, or Slurm.

## Acceptance

- [ ] All 23 existing + 4 new tests pass (`python -m unittest discover -s pipeline/tests -v`).
- [ ] Lead's hidden acceptance check passes (`accept.py` exit 0).
- [ ] Branch merged into `main`, pushed, worktree closed cleanly.
- [ ] Ticket 04 Spartan validation jobs re-run against the fixed code.

## Comments
