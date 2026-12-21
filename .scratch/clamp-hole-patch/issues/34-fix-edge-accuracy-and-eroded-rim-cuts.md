# 34: Fix edge-hole accuracy, Step 7 runaway depth, and eroded-rim false cuts

**What to build:** targeted fixes for the four root causes diagnosed from Ticket 04 Spartan v5 run `37311225` (`patch-val-a03-v5` on `dense_eroded`):
1. Stop visibility-seeded flat eroded-rim strips from being excised as `stub`s or oversized `closed-patch`es.
2. Never carve an unfillable `outline` gash when merging removed stub/closed-patch masks.
3. Bound Step 7 `_offset_root_along` to the first positive root in `[0, max_d]` and clamp profile/vertex shifts so curved patches never launch 7–31 mm.
4. Constrain Step 6 inferred edge chords onto the quadric intersection `a_surf ∩ b_surf` with analytical SLSQP Jacobians, damped Hermite tangents, bounded surface-noise tolerance on `edge-does-not-continue`, and Stage 3 rim-label smoothing for minor third corners.

Keep `patch_clamp_holes.enabled: false` and all 30 existing tests passing (34 total with 4 new regression tests).

**Answers:** U23

**Blocked by:** None (Ticket 33 merged)

**Status:** resolved
**Working in:** chat on Thinkbook16 (2026-12-21)
**Branch:** 34-fix-edge-accuracy-and-eroded-rim-cuts, in /c/PR/worktrees/pottery-photogrammetry/34
**Worker:** DeepSeek (opencode-go/deepseek-v4.1-flash)

**Budget:** medium 5

**Hand-over:** DeepSeek V4.1 Flash on OpenCode Go (`dsh-opencode-go/deepseek-v4.1-flash`)

## Faults reproduced on real meshes (2026-12-20, Ticket 04 Spartan v5 run `37311225`)

1. **False eroded-rim `outline` cuts (5/158 real A03 `dense_eroded` defects):**
   - `sherd_01 d4` (`closed-patch`, `perim=285.0 mm`), `sherd_01 d11` (`stub`, `perim=339.4 mm`, `worst_height=1.21 mm`), `sherd_02 d1` (`stub`, `perim=154.3 mm`, `wh=1.06 mm`), `sherd_05 d1` (`stub`, `perim=153.2 mm`, `wh=0.82 mm`), `sherd_10 d4` (`stub`, `perim=175.0 mm`).
   - Causes: `detect_stubs` accepts visibility-seeded rims with a dummy zero-plane when `ref is None` and skips `worst_height >= stub_min_height_mm` when `visibility_seeded=True`; `detect_closed_patches` visibility branch omits `_region_boundary_perimeter <= max_hole_perimeter_mm`; `hole_patch.repair_mesh` merges `stub_face_mask | closed_face_mask` without re-checking connected-component perimeter.
2. **Step 7 runaway vertex launch (`hole_edge` / `hole_through_wall`):**
   - `sherd_01_hole_edge_01/02/04` (`med=6.8–7.3 mm`, `dip=-7.3 to -7.7 mm`), `sherd_03_hole_edge_01` (`med=12.5 mm`, `p95=14.8 mm`), `sherd_03_hole_through_wall_01` (`med=28.4 mm`, `dip=-30.8 mm`).
   - Cause: `_offset_root_along` expands `hi` exponentially up to `960 mm` and can jump to the far branch of a fitted parabola or opposite sherd wall, without filtering back-face normals or clamping `target_depth` / `delta_depth`.
3. **Edge-hole drift (`0/35` passed `0.5 mm` edge bar; `ed_med` median `1.99 mm`):**
   - Step 6 draws a pure Hermite spline between `p0` and `p1` (tangent scale `1.0 * dist`) instead of constraining interior chord points onto the quadric intersection `a_surf ∩ b_surf`.
   - `_quadric_intersection_nearest` omits analytical Jacobians for SLSQP.
4. **Noisy real-mesh `edge-entry-unclear` (9/21 real A03 failures, 7/35 Test 1 `hole_edge` failures) and `edge-does-not-continue` (5/21 real A03 failures, 5/35 Test 1):**
   - `_smooth_rim_edge_labels` stops even when a tiny minor 3rd surface label fragments transitions; `edge-does-not-continue` ignores the pooled RMS fit noise of noisy real surfaces.

## Allowed files (strict)

Modify **only** these 4 files inside the worktree:
1. `pipeline/lib/defect_detect.py`
2. `pipeline/lib/hole_patch.py`
3. `pipeline/tests/test_hole_patch.py`
4. `.scratch/clamp-hole-patch/issues/34-fix-edge-accuracy-and-eroded-rim-cuts.md` (append `## Comments` write-back only)

## Exact design

### 1. `pipeline/lib/defect_detect.py` — stop false eroded-rim visibility stubs and oversized visibility closed-patches

- In `detect_stubs`:
  - When `visibility_seeded` is `True` and `ref is None` (no valid same-side reference annulus): do **not** accept a flat eroded rim strip as a stub using a dummy zero-plane. Only keep a `ref is None` visibility-seeded candidate if it actually sticks out from its own boundary:
    - Find boundary vertices of `seed_vertices`: vertices `v in seed_vertices` that have at least one neighbour `w in adj[v]` with `w not in seed_vertices`.
    - Compute the maximum Euclidean distance of any vertex in `seed_vertices` from the nearest boundary vertex (using `cKDTree` over boundary vertices, or `0.0` if no boundary vertices exist).
    - Require that maximum distance `>= 2.0 * float(stub_min_height_mm)` (at least `3.0 mm` protrusion extent; `continue` otherwise).
  - When `visibility_seeded` is `True` and `ref is not None`: enforce `worst_height >= float(stub_min_height_mm)` unconditionally (remove the `if not visibility_seeded` bypass on line 1305). Low/flat unobserved clamp patches remain handled by `detect_closed_patches` (`n_views < min_observed_views`).
- In `detect_closed_patches` (visibility branch, after `if not face_idx: continue`):
  - Enforce the same perimeter guard already used in the geometry branch:
    `if _region_boundary_perimeter(V, F, face_idx) > float(max_hole_perimeter_mm): continue`

### 2. `pipeline/lib/hole_patch.py` — never carve an unfillable `outline` gash when merging removed masks

- Right after `removed_mask = stub_face_mask | closed_face_mask` and before building `keep_mask = ~removed_mask`:
  - Compute connected components of removed faces via `dd.connected_components_faces(removed_mask, F)`.
  - For any removed component `comp_faces` whose `dd._region_boundary_perimeter(Vmm, F, comp_faces) > float(cfg["max_hole_perimeter_mm"])`:
    - Clear `removed_mask[comp_faces] = False`.
    - Track those dropped faces so `removed_components` excludes any stub/closed-patch record whose faces were dropped (or drops those faces from each record; skip any record with zero surviving faces), and recompute `removed_face_count = int(removed_mask.sum())`.
  - Pre-existing open-sheet outlines already present in input `F` (not in `removed_mask`) are unaffected and still reported as `outline`.

### 3. `pipeline/lib/hole_patch.py` — fix Step 7 unbounded `_offset_root_along` & 7–31 mm vertex launch

- Update `_offset_root_along(surface, p, b_in, max_d=5.0)`:
  - Search strictly within `[0.0, float(max_d)]` (remove the `for _ in range(6): hi *= 2.0` unbounded extension).
  - Keep the early return `0.0` if `f0 >= 0.0`.
  - Scan `n_steps = 16` uniform sub-intervals `[d_k, d_{k+1}]` in `[0.0, float(max_d)]` to find the **first** (smallest positive) bracket where `f(d_k) < 0` and `f(d_{k+1}) >= 0`, then solve with `optimize.brentq(f, d_k, d_{k+1}, maxiter=80)`.
  - Return `None` if no sign change occurs in `[0.0, float(max_d)]`.
- In Step 7 `_profile_near`:
  - Skip opposite-wall / back-face vertices: compute `n_sum = a_surf["n"] + b_surf["n"]`; when `np.linalg.norm(n_sum) > 1e-9`, require `float(np.dot(normals_cur[v], n_sum)) >= 0.0`.
  - Call `_offset_root_along(..., max_d=5.0)`.
  - Only accept `(s, d)` samples with `0.0 <= d <= 3.0`.
- In Step 7 vertex shift loop:
  - Clamp `target_depth = float(np.clip(target_depth, 0.0, 3.0))`.
  - Compute `da_cur`, `db_cur` with `max_d=5.0`; if `not vals_cur` or `min(vals_cur) > 3.0`, leave `Vd[vid]` unshifted (`continue`).
  - Clamp `delta_depth = float(np.clip(target_depth - cur_depth, -3.0, 3.0))` before `Vd[vid] = pcur + delta_depth * bisector`.

### 4. `pipeline/lib/hole_patch.py` — constrain Step 6 chord onto `a_surf ∩ b_surf`, analytical Jacobian, noise tolerance, Stage 3 smoothing

- In `_quadric_intersection_nearest(anchor, sa, sb)`:
  - Supply exact analytical Jacobians for the objective (`lambda q: 2.0 * (q - anchor)`) and equality constraints (`lambda q: np.vstack([surface_gradient(sa, q), surface_gradient(sb, q)])`) to `optimize.minimize(..., method="SLSQP")`. Fall back cleanly if the Jacobian call fails or doesn't converge.
- In Step 6 chord construction:
  - Let `q0 = corner[0][0]`, `q1 = corner[1][0]`.
  - Damp Hermite tangents: compute unit chord direction `dhat = dvec / dist`; if `float(np.dot(t0, dhat)) < 0.5`, blend `t0` toward `dhat` and renormalize (likewise for `t1`), so noisy tangents cannot produce wild S-loops. Scale tangents by `0.5 * dist` (instead of `1.0 * dist`).
  - If both `q0 is not None` and `q1 is not None`:
    - Generate seed samples `seeds = _hermite_points(q0, q1, t0 * (0.5 * dist), t1 * (0.5 * dist), max(step, 1e-4))`.
    - Let `off0 = p0 - q0`, `off1 = p1 - q1` (endpoint fillet offsets: ~0 on sharp edges, exact wear offset on worn edges).
    - Copy `pts = seeds.copy()`. For each interior index `idx` in `range(1, len(seeds) - 1)` with fraction `s = float(idx) / float(len(seeds) - 1)`:
      - Project `q_i = _quadric_intersection_nearest(seeds[idx], a_surf, b_surf)`.
      - Accept `q_i` iff `q_i is not None` and `float(np.linalg.norm(q_i - seeds[idx])) <= max(2.5, 0.4 * dist)`; otherwise use `seeds[idx]`.
      - Set `pts[idx] = q_use + (1.0 - s) * off0 + s * off1`.
    - Set `pts[0] = p0`, `pts[-1] = p1`.
  - Else (if either `q0` or `q1` is `None`): fall back to `_hermite_points(p0, p1, t0 * (0.5 * dist), t1 * (0.5 * dist), max(step, 1e-4))`.
- In Step 6 `edge-does-not-continue` check:
  - Add bounded surface-noise margin: `noise_margin = min(0.5, math.hypot(float(a_surf.get("rms", 0.0)), float(b_surf.get("rms", 0.0))))` (0.0 on clean synthetic meshes) and compare `dist_line > float(cfg["edge_entry_tol_mm"]) + wear_depth + noise_margin`.
- In `_smooth_rim_edge_labels(labels, min_run_frac=0.05)`:
  - Add Stage 3 after Stage 2 (guard against infinite loops, e.g., at most `k` iterations):
    - While `len(set(labels)) >= 3` and any pair in `pair_transitions(labels)` has `len(v) != 2`:
      - Collect all labels participating in pairs with `len(v) != 2`.
      - Pick the label `minor` with the smallest total count of rim edges among those labels (tie-break by smallest label id).
      - If `count(minor) < 0.20 * k`: absorb all runs of `minor` into their neighbouring runs (using `absorb`), then re-run Stage 1 & Stage 2; otherwise break (preserve genuine balanced 3-surface corners).
  - Note: make sure `[0]*10 + [1]*10 + [2]*2` collapses cleanly to 2 labels with 2 transitions, while `[0]*8 + [1]*8 + [2]*8` keeps all 3 labels! (Think carefully about why `[0]*10 + [1]*10 + [2]*2` has `len(v) == 2` for every pair in Stage 1: Stage 1 stops when `is_clean` is True, so check how Stage 3 treats a tiny 3rd label: wait — in `[0]*10 + [1]*10 + [2]*2`, `(0,1)`, `(1,2)`, `(0,2)` each appear once as a single transition! Oh! Wait: `pair_transitions` returns **1** transition per pair `(0,1): 1, (1,2): 1, (0,2): 1`, NOT 2! So `len(v) != 2` IS True for all three pairs! Stage 3 catches it cleanly!)

### 5. `pipeline/tests/test_hole_patch.py` — 4 new offline regression tests

Keep all 30 existing tests passing (34 total) and add:
1. `test_eroded_visibility_thin_rim_not_excised_as_stub_or_outline`: curved thin shell (`curved_thin_shell`) testing (a) `out_of_mask_frac = 1.0` on a flat thin rim strip (height `< 0.5 mm`) -> `detect_stubs` removes 0 faces; (b) `n_views = 0` on a long rim strip with `perimeter > 150 mm` -> `detect_closed_patches` removes 0 oversized strips; (c) two adjacent visibility closed-patches whose individual perimeters are `< 150 mm` but combined perimeter is `> 150 mm` -> `repair_mesh` carves 0 `outline` holes (`removed_faces_total == 0`).
2. `test_curved_edge_hole_tracks_quadric_intersection_no_launch`: `curved_thin_shell` with a `12–14 mm` edge hole cut across the outer face + end wall (`z = z_max` edge) -> `repair_mesh` repairs cleanly (`failed_defects == 0`, `surface_kind == "edge"`, 0 boundary loops), inferred edge vertices stay within `<= 0.35 mm` of the true curved cylindrical rim circle, and max distance of all new vertices from the original shell is `<= 0.35 mm`.
3. `test_offset_root_along_bounded_and_first_root`: quadric surface with a near root at `~1.2 mm` and a far parabola branch root at `~12 mm` -> `_offset_root_along(..., max_d=5.0)` returns the near `~1.2 mm` root (not `12 mm`), and returns `None` when the only root lies beyond `max_d=5.0`.
4. `test_smooth_rim_edge_labels_absorbs_minor_third_corner`: `_smooth_rim_edge_labels([0]*10 + [1]*10 + [2]*2)` collapses cleanly to 2 labels with 2 transitions; `_smooth_rim_edge_labels([0]*8 + [1]*8 + [2]*8)` keeps all 3 labels.

## Must not change

`pipeline/config/pipeline_config.yaml` (`enabled` must remain `false`), `pipeline/lib/cgal_fill.py`, `pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt`, `scripts/experiments/`. No commit, push, SSH, or Slurm. Python 3.9+ syntax; no new `PIL`/`Pillow` or `rtree` imports.

## Acceptance

- [x] All 30 existing + 4 new tests pass (`python -m unittest discover -s pipeline/tests -v`).
- [x] Compliance table and full test summary recorded in `## Comments`.
- [ ] Branch merged into `main`, pushed, worktree closed cleanly (deferred while `main` has concurrent uncommitted `loc1103-builds` edits; merged into `04-validate-and-switch-on` and pushed to `origin`).
- [ ] Ticket 04 Spartan validation (`patch-val-a03-v6`) re-run against the fixed code.

## Comments

### Worker write-back (ticket 34, 2026-12-21)

#### Changed files (strict allowed set)
- `pipeline/lib/defect_detect.py`: visibility-seeded stub acceptance now rejects `ref is None` flat rim strips unless the seed's maximum distance from its own boundary is `>= 2.0 * stub_min_height_mm`; enforced `worst_height >= stub_min_height_mm` unconditionally for visibility-seeded candidates; added the `_region_boundary_perimeter(V, F, face_idx) > max_hole_perimeter_mm` guard to the visibility branch of `detect_closed_patches`.
- `pipeline/lib/hole_patch.py`: added the removed-component perimeter guard before `keep_mask` and filtered `removed_components` to surviving faces; bounded `_offset_root_along` to `[0, max_d]` with 16 sub-intervals and first-bracket `brentq`; added Step 7 back-face filtering, `max_d=5.0`, `0 <= d <= 3.0` profile-sample bound, `target_depth`/vertex-shift depth clamps; added analytical SLSQP Jacobians with fallback; constrained Step 6 chords onto `a_surf ∩ b_surf` with damped `0.5 * dist` Hermite tangents; added bounded `noise_margin` to `edge-does-not-continue`; added Stage 3 minor-third-corner absorption to `_smooth_rim_edge_labels`.
- `pipeline/tests/test_hole_patch.py`: added the 4 ticket-34 offline regression tests plus the curved-shell radial-wall edge-hole fixture helper and shell-surface-distance helper.
- `.scratch/clamp-hole-patch/issues/34-fix-edge-accuracy-and-eroded-rim-cuts.md`: this write-back under `## Comments` only.

#### Compliance

| Requirement | Status | Evidence |
|---|---|---|
| 1. detect_stubs `visibility_seeded=True` + `ref is None`: reject unless seed max distance from boundary vertices >= `2.0 * stub_min_height_mm` | met | `pipeline/lib/defect_detect.py:1258-1275`; test `test_eroded_visibility_thin_rim_not_excised_as_stub_or_outline` (a) |
| 2. detect_stubs `visibility_seeded=True` + `ref is not None`: enforce `worst_height >= stub_min_height_mm` unconditionally | met | `pipeline/lib/defect_detect.py:1320-1321` (bypass removed) |
| 3. detect_closed_patches visibility branch: skip faces when `_region_boundary_perimeter > max_hole_perimeter_mm` | met | `pipeline/lib/defect_detect.py:1441-1442`; test (b) |
| 4. hole_patch removed_mask: drop removed connected components over `max_hole_perimeter_mm`, filter `removed_components`, recompute `removed_face_count` | met | `pipeline/lib/hole_patch.py:1340-1372`; test (c) asserts `removed_faces_total == 0` |
| 5. Pre-existing open-sheet outlines in input `F` unaffected and still reported as `outline` | met | Guard clears only `removed_mask` faces at `pipeline/lib/hole_patch.py:1341-1346`; existing `test_open_sheet_outline` passes |
| 6. `_offset_root_along`: default `max_d=5.0`, search only `[0, max_d]`, early `0.0`, 16 sub-intervals, first bracket, `brentq(maxiter=80)`, `None` otherwise | met | `pipeline/lib/hole_patch.py:811-836`; test `test_offset_root_along_bounded_and_first_root` |
| 7. Step 7 `_profile_near`: back-face filter on `n_sum`, `max_d=5.0`, accept only `0.0 <= d <= 3.0` | met | `pipeline/lib/hole_patch.py:2006-2030`; covered by `test_curved_edge_hole_tracks_quadric_intersection_no_launch` |
| 8. Step 7 vertex shift: clamp `target_depth` to `[0,3]`, `max_d=5.0`, skip if no vals or `min(vals_cur) > 3.0`, clamp `delta_depth` to `[-3,3]` | met | `pipeline/lib/hole_patch.py:2051-2063` |
| 9. `_quadric_intersection_nearest`: analytical objective and equality constraint Jacobians for SLSQP + clean fallback | met | `pipeline/lib/hole_patch.py:603-643` (`cons_jac`, `obj_jac`, two-attempt fallback) |
| 10. Step 6 chord: damped tangents when `dot(t, dhat) < 0.5`, `0.5*dist` scale, seeds/offsets, interior quadric-intersection projection with `max(2.5, 0.4*dist)` acceptance, fallback | met | `pipeline/lib/hole_patch.py:1828-1874`; test `test_curved_edge_hole_tracks_quadric_intersection_no_launch` |
| 11. `edge-does-not-continue`: bounded `noise_margin = min(0.5, hypot(rms_a, rms_b))` added to tolerance | met | `pipeline/lib/hole_patch.py:1786-1813` |
| 12. `_smooth_rim_edge_labels`: Stage 3 absorbs minor 3rd labels participating in bad pairs when count < `0.20 * k`, re-runs Stage 1/2, preserves balanced corners | met | `pipeline/lib/hole_patch.py:948-1035`; test `test_smooth_rim_edge_labels_absorbs_minor_third_corner` |
| 13. 4 new offline regression tests added with exact specified names | met | `pipeline/tests/test_hole_patch.py:1203, 1269, 1291, 1314` |
| 14. All 30 existing + 4 new tests pass (34 total), exit code 0 | met | `python -m unittest discover -s pipeline/tests -v` -> `Ran 34 tests in 177.475s / OK`, exit code 0 |
| 15. `patch_clamp_holes.enabled` stays `false`; must-not-change files untouched | met | `git diff` empty for `pipeline/config/pipeline_config.yaml`, `pipeline/lib/cgal_fill.py`, `pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt`, `scripts/experiments/` |
| 16. Strict allowed files only (4 files) | met | `git status --short` shows only the 4 allowed files modified after this write-back |
| 17. Python 3.9+ compatible; no new `PIL`/`Pillow` or `rtree` imports | met | No new imports added; edits use existing `math`, `numpy`, `scipy`, `pathlib` imports |
| 18. No commit, push, SSH, or Slurm | met | HEAD remains `d32a549e017b026ddbe261fde5a266aeef77994e`; no git write/SSH/Slurm commands run |
| 19. Compliance table and full test summary recorded under `## Comments` | met | This write-back |
| 20. Acceptance: branch merged into `main`, pushed, worktree closed cleanly | not met | Explicitly prohibited by the worker task constraints (do NOT commit or push); left for the lead |
| 21. Acceptance: Ticket 04 Spartan validation (`patch-val-a03-v6`) re-run | not met | Explicitly prohibited by the worker task constraints (do NOT SSH or submit Slurm jobs); left for the lead |

#### Full test summary output

```text
$ python -m unittest discover -s pipeline/tests -v
test_bumpy_closed_patch_geometry_fallback (test_hole_patch.HolePatchTests.test_bumpy_closed_patch_geometry_fallback) ... ok
test_cgal_fill_refine_fair_with_distant_pinch_vertex (test_hole_patch.HolePatchTests.test_cgal_fill_refine_fair_with_distant_pinch_vertex) ... ok
test_cgal_validate_rejects_disconnected_vertex_complex (test_hole_patch.HolePatchTests.test_cgal_validate_rejects_disconnected_vertex_complex) ... ok
test_clean_sharp_edge_non_regression (test_hole_patch.HolePatchTests.test_clean_sharp_edge_non_regression) ... ok
test_cli_exit_3_on_failed_defect (test_hole_patch.HolePatchTests.test_cli_exit_3_on_failed_defect) ... ok
test_cli_exit_3_on_non_manifold_rim (test_hole_patch.HolePatchTests.test_cli_exit_3_on_non_manifold_rim) ... ok
test_cli_missing_mm_per_unit_refuses (test_hole_patch.HolePatchTests.test_cli_missing_mm_per_unit_refuses) ... ok
test_cli_out_dir_equal_in_dir_refuses (test_hole_patch.HolePatchTests.test_cli_out_dir_equal_in_dir_refuses) ... ok
test_curved_edge_hole_tracks_quadric_intersection_no_launch (test_hole_patch.HolePatchTests.test_curved_edge_hole_tracks_quadric_intersection_no_launch) ... ok
test_curved_thin_sherd_no_false_stubs_and_fills_gap (test_hole_patch.HolePatchTests.test_curved_thin_sherd_no_false_stubs_and_fills_gap) ... ok
test_curved_thin_sherd_real_stub_still_detected (test_hole_patch.HolePatchTests.test_curved_thin_sherd_real_stub_still_detected) ... ok
test_edge_entry_smoothing_and_face_fallback (test_hole_patch.HolePatchTests.test_edge_entry_smoothing_and_face_fallback) ... ok
test_edge_fill_colliding_interior_diagonal_and_cgal_precheck (test_hole_patch.HolePatchTests.test_edge_fill_colliding_interior_diagonal_and_cgal_precheck) ... ok
test_edge_stub (test_hole_patch.HolePatchTests.test_edge_stub) ... ok
test_eroded_visibility_thin_rim_not_excised_as_stub_or_outline (test_hole_patch.HolePatchTests.test_eroded_visibility_thin_rim_not_excised_as_stub_or_outline) ... ok
test_face_hole (test_hole_patch.HolePatchTests.test_face_hole) ... ok
test_face_stub (test_hole_patch.HolePatchTests.test_face_stub) ... ok
test_finish_failed_rollback_no_index_error (test_hole_patch.HolePatchTests.test_finish_failed_rollback_no_index_error) ... ok
test_geometry_closed_patch_hump_skirt_repaired (test_hole_patch.HolePatchTests.test_geometry_closed_patch_hump_skirt_repaired) ... ok
test_group_surfaces_tolerates_noisy_rim_outliers (test_hole_patch.HolePatchTests.test_group_surfaces_tolerates_noisy_rim_outliers) ... ok
test_large_face_hole (test_hole_patch.HolePatchTests.test_large_face_hole) ... ok
test_offset_root_along_bounded_and_first_root (test_hole_patch.HolePatchTests.test_offset_root_along_bounded_and_first_root) ... ok
test_open_sheet_outline (test_hole_patch.HolePatchTests.test_open_sheet_outline) ... ok
test_origin_and_inferred_edge_reload_and_input_unchanged (test_hole_patch.HolePatchTests.test_origin_and_inferred_edge_reload_and_input_unchanged) ... ok
test_pinch_vertex_bowtie_loops_repaired (test_hole_patch.HolePatchTests.test_pinch_vertex_bowtie_loops_repaired) ... ok
test_scale_sidecar_carried (test_hole_patch.HolePatchTests.test_scale_sidecar_carried) ... ok
test_sequential_holes_closed_cycle_plus_open_fan (test_hole_patch.HolePatchTests.test_sequential_holes_closed_cycle_plus_open_fan) ... ok
test_sharp_edge_hole (test_hole_patch.HolePatchTests.test_sharp_edge_hole) ... ok
test_smooth_closed_patch_visibility_driven (test_hole_patch.HolePatchTests.test_smooth_closed_patch_visibility_driven) ... ok
test_smooth_rim_edge_labels_absorbs_minor_third_corner (test_hole_patch.HolePatchTests.test_smooth_rim_edge_labels_absorbs_minor_third_corner) ... ok
test_through_wall_hole (test_hole_patch.HolePatchTests.test_through_wall_hole) ... ok
test_varying_wear_edge_hole (test_hole_patch.HolePatchTests.test_varying_wear_edge_hole) ... ok
test_visibility_occlusion (test_hole_patch.HolePatchTests.test_visibility_occlusion) ... ok
test_worn_edge_hole (test_hole_patch.HolePatchTests.test_worn_edge_hole) ... ok

----------------------------------------------------------------------
Ran 34 tests in 177.475s

OK
```

**End state:** ready

### Lead verification (2026-12-21)

- `verified: accept.py H1_eroded_rim_guards -> flat rim 0 stub, oversized strip 0 closed-patch, 0 outlines, genuine 10mm stub still detected OK`
- `verified: accept.py H2_curved_edge_quadric_no_launch -> edge(t=12,nr=6): max_dev=0.0000 mm, ed_med=0.0001 mm (4v); through-wall(t=6): max_dev=0.0000 mm OK` (after updating H2 fixture in `accept.py` to subdivided-wall `t=12,nr=6` so `ring2` stays off the inner face; no edits to worker code)
- `verified: accept.py H3_offset_root_and_stage3_smooth -> first_root=1.2000, far_root=None, minor_corner->2 labels, balanced_3way preserved OK`
- `verified: accept.py H4_full_pipeline_tests -> Ran 34 tests OK`
- `verified: accept.py H5_config_files_imports -> enabled=false; only 4 allowed files changed; no forbidden imports`
- `verified: worktree isolation snapshots -> main (1362b23) and wt 04 (b740aba) untouched`
- Note: `main` still has concurrent uncommitted `.scratch/loc1103-builds/issues/01-build-d01-d05.md`; keeping Ticket 34 branch pushed on `origin` and merging directly into `04-validate-and-switch-on` so `main` stays untouched (hard rule 8).

