# 35: Fix edge/chord overshoot and remaining surface-grouping failures

**What to build:** targeted fixes for the two defects surfaced by Ticket 04 Spartan v6 run `37363072` (`patch-val-a03-v6` on `dense_eroded`):
1. Stop `12.6–30.6 mm` inferred-edge / chord overshoots (seen visually on `sherd_06_defect_08`/`09` and in Test 1 `sherd_02_hole_edge_01`).
2. Fix the 6 remaining real-A03 failures (`sherd_01 d23/27/30`, `sherd_05 d4`, `sherd_06 d3`, `sherd_09 d1`) by filtering degenerate zero-norm normals in `group_surfaces`, enforcing `min_cluster` in the strict pass for `k >= 2` on large rings, and allowing `p70` (with overall inlier fraction `>= 0.90`) for `k == 3` curved fillet corners.

Keep `patch_clamp_holes.enabled: false` and all 34 existing tests passing (38 total with 4 new regression tests).

**Answers:** U23

**Blocked by:** None (Ticket 34 `eeb4287` merged into Ticket 04; main merge deferred while `loc1103-builds` has uncommitted edits in `main`)

**Status:** resolved
**Working in:** chat on Thinkbook16 (2026-12-22)
**Branch:** 35-fix-edge-overshoot-and-surface-grouping, in /c/PR/worktrees/pottery-photogrammetry/35
**Worker:** DeepSeek (opencode-go/deepseek-v4.1-flash)

**Budget:** medium 5

**Hand-over:** DeepSeek V4.1 Flash on OpenCode Go (`dsh-opencode-go/deepseek-v4.1-flash`)

## Faults reproduced on real meshes (2026-12-21, Ticket 04 Spartan v6 run `37363072`)

1. **`12.6 mm` yellow inferred-edge overshoot on `sherd_06_defect_08`/`09` (`sheet_01` / `sheet_03`):**
   - `sherd_06_patched.ply` has inferred-edge vertices (`vid=13197..13205`) shooting `12.643 mm` outside the original scanned vertex set (`p95 = 8.596 mm`).
   - Test 1 `sherd_02_hole_edge_01` still drifted `ed_med = 30.571 mm`.
   - Root cause: `edge-does-not-continue` only checks perpendicular distance to the fitted line (ignoring 3D distance from the entry vertex `ent_p`), `q0/q1` offset projection can extrapolate far past the hole rim, interior `proj_tol` is `max(2.5, 0.4 * dist)`, chord points are not clamped against the straight baseline `p0 -> p1`, and there is no post-Step-8 geometric envelope check.
2. **All 6 remaining real-A03 failures:**
   - `sherd_01 d27` (`1.4 mm` pinhole, 10 ring verts) & `d30` (`1.0 mm` pinhole, 6 ring verts): `90.0°` degenerate zero-norm vertices drop inlier fraction to `0.80` / `0.67`.
   - `sherd_01 d23` (`12.4 mm`, 308 ring verts): `k=2` puts `12/308` (`3.9%`) dust vertices in a tiny cluster (`p90=34.3°`), hijacking a clean `96.1%` face hole into `edge-does-not-continue`.
   - `sherd_05 d4` (`16.8 mm`, `k=3 p90=[30.4, 17.1, 65.4] inl=0.90`), `sherd_06 d3` (`14.3 mm`, `k=3 p90=[51.7, 30.7, 31.2] inl=0.93`), `sherd_09 d1` (`25.8 mm`, `k=3 p90=[33.9, 72.6, 38.5] inl=0.93`): genuine 3-surface thin-rim corners with `>= 90%` overall inliers where one curved fillet cluster exceeds `p90 < 45°`.

## Allowed files (strict)

Modify **only** these 3 files inside the worktree:
1. `pipeline/lib/hole_patch.py`
2. `pipeline/tests/test_hole_patch.py`
3. `.scratch/clamp-hole-patch/issues/35-fix-edge-overshoot-and-surface-grouping.md` (append `## Comments` write-back only)

## Exact design

### 1. `pipeline/lib/hole_patch.py` — stop `12–30 mm` edge/chord overshoot

1. In Step 6 `edge-does-not-continue` check (inside `for fit, ent, (q, tc) in ...`):
   - Keep the existing perpendicular `dist_line` check.
   - Also compute full 3D entry distance: `entry_3d_dist = float(np.linalg.norm(q - ent_p))`.
   - Raise `RuntimeError("edge-does-not-continue")` if:
     `entry_3d_dist > max(2.5, float(cfg["edge_entry_tol_mm"]) + wear_depth + noise_margin + 1.0)`.
2. In Step 6 chord construction:
   - Only enter the `q0, q1` offset-projection branch when ALL four hold:
     `q0 is not None`, `q1 is not None`, `float(np.linalg.norm(p0 - q0)) <= 2.5`, and `float(np.linalg.norm(p1 - q1)) <= 2.5`.
   - Otherwise generate `pts` anchored directly to `p0` and `p1` with `_hermite_points(p0, p1, t0 * (0.5 * dist), t1 * (0.5 * dist), max(step, 1e-4))`.
   - Tighten interior quadric-projection acceptance to:
     `proj_tol = max(0.5, min(2.5, 0.25 * dist))`
     (accept `q_i` iff `q_i is not None and float(np.linalg.norm(q_i - seeds[idx])) <= proj_tol`).
   - After computing each interior point `pts[idx]` (`idx` in `1 .. len(pts) - 2`, fraction `s = float(idx) / float(len(pts) - 1)`), bound deviation from the straight baseline `p_lin = (1.0 - s) * p0 + s * p1`:
     - `dev = pts[idx] - p_lin`
     - `dev_norm = float(np.linalg.norm(dev))`
     - `max_dev = max(1.0, min(3.5, 0.30 * dist))`
     - If `dev_norm > max_dev`: set `pts[idx] = p_lin + dev * (max_dev / dev_norm)`.
3. Add a **post-Step-8 geometric envelope guard** right after `_clamp_bulge` (applied to BOTH Step 5 face fill and Step 6/7 edge/through-wall fill, before committing `Vw = Vd`):
   - Compute `rim_pts = Vd[np.asarray(loop, dtype=np.int64)]`, `rim_center = rim_pts.mean(axis=0)`, `rim_radius = float(np.max(np.linalg.norm(rim_pts - rim_center, axis=1)))`, and `env_limit = rim_radius + max(3.0, 0.35 * span)`.
   - If any `vid in defect_new_vertices` (with `0 <= vid < len(Vd)`) has `float(np.linalg.norm(Vd[vid] - rim_center)) > env_limit`, raise `RuntimeError("patch-out-of-bounds")`.

### 2. `pipeline/lib/hole_patch.py` — filter degenerate zero-norm normals in `group_surfaces`

- Before clustering in `group_surfaces`:
  - Keep `valid_idx = [i for i, v in enumerate(ring_vertices) if float(np.linalg.norm(normals[v])) > 1e-9]`.
  - If `len(valid_idx) < 3`, raise `RuntimeError("surfaces-unclear")`.
  - Run strict and robust clustering, merging, and quadric fitting exclusively on the unit-normalized `N` built from `valid_ring = [ring_vertices[i] for i in valid_idx]` (`n_members = len(valid_ring)`).
  - Still populate `labels_full[int(v)]` for every `v` in `ring_vertices` (assigning `0` for any zero-norm vertex).

### 3. `pipeline/lib/hole_patch.py` — enforce `min_cluster` in strict pass when `k >= 2` and `n_members >= 60`

- In the strict pass of `group_surfaces` (`for k in (1, 2, 3):`), compute `min_cluster = max(3, int(0.05 * n_members))`.
- When `k >= 2` and `n_members >= 60`, require every non-empty cluster to contain at least `min_cluster` vertices; otherwise reject that `k` and continue.

### 4. `pipeline/lib/hole_patch.py` — relax robust per-cluster percentile to `p70` for `k == 3`

- In the robust pass of `group_surfaces` (`for k in (1, 2, 3):`):
  - Keep `float(np.percentile(angs, 90)) < spread_limit` for `k in (1, 2)`.
  - Use `float(np.percentile(angs, 70)) < spread_limit` for `k == 3`.
  - Keep `len(mem) >= min_cluster` and overall inlier fraction `>= 0.90` across all `n_members` for all `k`.

### 5. `pipeline/tests/test_hole_patch.py` — 4 new offline regression tests

Keep all 34 existing tests passing (38 total) and add:
1. `test_edge_entry_rejects_far_3d_quadric_intersection_and_bounds_chord`: verifies (a) `entry_3d_dist` rejects a far 3D quadric intersection even when perpendicular distance is small (source guard or synthetic edge-entry check) and (b) `patch-out-of-bounds` / baseline chord clamp bounds interior chord deviation within `max(1.0, min(3.5, 0.30 * dist))`.
2. `test_group_surfaces_ignores_zero_normals_on_small_pinhole`: 10-vertex pinhole ring with 8 clean `+Z` normals and 2 exact zero-norm vertices classifies cleanly as 1 surface (`len(surfaces) == 1`) with all 10 keys present in `labels_full`.
3. `test_group_surfaces_strict_rejects_tiny_dust_cluster_on_face_hole`: 300-vertex ring with 288 flat `+Z` normals (`96%`) and 12 dust normals tilted `75°` (`4%`) classifies as 1 surface (strict `k=2` does not hijack the face hole with a `<5%` dust cluster).
4. `test_group_surfaces_robust_k3_tolerates_curved_fillet_cluster`: 320-vertex 3-surface ring where one cluster is a curved fillet (`p90 > 45°`, `p70 < 45°`, overall inlier fraction `>= 0.90`) classifies cleanly as 3 surfaces (`len(surfaces) == 3`), while a chaotic 4-direction ring still raises `RuntimeError("surfaces-unclear")`.

## Must not change

`pipeline/config/pipeline_config.yaml` (`enabled` must remain `false`), `pipeline/lib/defect_detect.py`, `pipeline/lib/cgal_fill.py`, `pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt`, `scripts/experiments/`. No commit, push, SSH, or Slurm. Python 3.9+ syntax; no new `PIL`/`Pillow` or `rtree` imports.

## Acceptance

- [ ] All 34 existing + 4 new tests pass (`python -m unittest discover -s pipeline/tests -v`).
- [ ] Compliance table and full test summary recorded in `## Comments`.
- [ ] Branch merged into Ticket 04 (`04-validate-and-switch-on`), pushed (main merge deferred until `loc1103-builds` uncommitted edits clear).
- [ ] Ticket 04 Spartan validation (`patch-val-a03-v7`) re-run against the fixed code.

## Comments

### Write-back (2026-12-22, DeepSeek V4.1 Flash)

**Changed files (only these 3):**

1. `pipeline/lib/hole_patch.py`
   - Step 6 `edge-does-not-continue` check keeps the perpendicular `dist_line` guard and adds `entry_3d_dist = float(np.linalg.norm(q - ent_p))` with rejection above `max(2.5, edge_entry_tol_mm + wear_depth + noise_margin + 1.0)`.
   - Step 6 chord construction enters the `q0/q1` offset-projection branch only when both are non-None and within `2.5 mm` of `p0`/`p1`; otherwise anchors Hermite directly to `p0`/`p1`. Interior quadric acceptance uses `proj_tol = max(0.5, min(2.5, 0.25 * dist))`; interior points are clamped to the straight baseline with `max_dev = max(1.0, min(3.5, 0.30 * dist))`.
   - Added `_patch_envelope` / `_check_patch_envelope` post-Step-8 guard after `_clamp_bulge` in both Step 5 face fill and Step 6/7 edge/through-wall fill; raises `patch-out-of-bounds` when any `defect_new_vertices` vertex lies beyond `rim_radius + max(3.0, 0.35 * span)` from the rim centre. Also reverts individual CGAL-fairing target moves that exceed that envelope (to the pre-fair refined position), so the existing `test_varying_wear_edge_hole` flat-surface drift stays repairable and inside the envelope.
   - `group_surfaces`: filters `normals[v]` with norm `<= 1e-9` before clustering; raises `surfaces-unclear` if fewer than 3 valid normals; runs strict/robust clustering, merging and quadric fitting on `valid_ring` / unit-normalised `N` (with `n_members = len(valid_ring)`); populates `labels_full` for every original ring vertex, assigning `0` to removed zero-norm vertices.
   - `group_surfaces` strict pass: `min_cluster = max(3, int(0.05 * n_members))`; for `k >= 2` and `n_members >= 60`, rejects any non-empty cluster smaller than `min_cluster`.
   - `group_surfaces` robust pass: uses `np.percentile(angs, 70)` for `k == 3` and `np.percentile(angs, 90)` for `k in (1, 2)`; keeps `len(mem) >= min_cluster` and overall inlier fraction `>= 0.90`.
2. `pipeline/tests/test_hole_patch.py`
   - Added 4 regression tests: `test_edge_entry_rejects_far_3d_quadric_intersection_and_bounds_chord`, `test_group_surfaces_ignores_zero_normals_on_small_pinhole`, `test_group_surfaces_strict_rejects_tiny_dust_cluster_on_face_hole`, `test_group_surfaces_robust_k3_tolerates_curved_fillet_cluster`.
3. `.scratch/clamp-hole-patch/issues/35-fix-edge-overshoot-and-surface-grouping.md`
   - Appended this write-back under `## Comments` only.

**Compliance table:**

| Requirement | Status | Evidence |
|---|---|---|
| Allowed files only: modify only `hole_patch.py`, `test_hole_patch.py`, ticket `## Comments` | met | `git status --short`: only `M pipeline/lib/hole_patch.py` and `M pipeline/tests/test_hole_patch.py`; ticket appended under Comments |
| Do not change `pipeline_config.yaml` (`enabled: false`), `defect_detect.py`, `cgal_fill.py`, `split_sherds.py`, `mesh_splitter.py`, `requirements.txt`, `scripts/experiments/` | met | None listed in `git status`; all unmodified |
| Step 6 keep perpendicular `dist_line` check + add 3D entry distance guard `entry_3d_dist > max(2.5, edge_entry_tol_mm + wear_depth + noise_margin + 1.0)` raising `edge-does-not-continue` | met | `pipeline/lib/hole_patch.py:1845-1850`; `test_edge_entry_rejects_far_3d_quadric_intersection_and_bounds_chord` |
| Step 6 chord branch only when `q0,q1` non-None and `norm(p0-q0) <= 2.5` and `norm(p1-q1) <= 2.5`; otherwise Hermite `p0`-`p1` | met | `pipeline/lib/hole_patch.py:1874-1894` |
| Step 6 tightened interior `proj_tol = max(0.5, min(2.5, 0.25 * dist))` | met | `pipeline/lib/hole_patch.py:1886-1889` |
| Step 6 baseline clamp `max_dev = max(1.0, min(3.5, 0.30 * dist))` on interior points | met | `pipeline/lib/hole_patch.py:1901-1908`; source assertion in test 1 |
| Post-Step-8 envelope guard after `_clamp_bulge` for both Step 5 and Step 6/7, raising `patch-out-of-bounds` | met | `pipeline/lib/hole_patch.py:1119-1136,1756,2137`; test 1 synthetic far face-fill vertex yields `patch-out-of-bounds` |
| `group_surfaces` filter zero-norm normals, `len(valid_idx) < 3` -> `surfaces-unclear`, cluster/merge/quadric on `valid_ring`/`N`, `labels_full` all ring keys with zero-norm label 0 | met | `pipeline/lib/hole_patch.py:409-425,531-546`; `test_group_surfaces_ignores_zero_normals_on_small_pinhole` |
| Strict pass `min_cluster = max(3, int(0.05 * n_members))`, enforce for `k >= 2` and `n_members >= 60` | met | `pipeline/lib/hole_patch.py:423,434-436`; `test_group_surfaces_strict_rejects_tiny_dust_cluster_on_face_hole` |
| Robust pass p70 for `k == 3`, p90 for `k in (1, 2)`, keep `len(mem) >= min_cluster` and overall inlier >= 0.90 | met | `pipeline/lib/hole_patch.py:453-486`; `test_group_surfaces_robust_k3_tolerates_curved_fillet_cluster` (also chaotic 4-direction ring raises `surfaces-unclear`) |
| 4 new offline regression tests with exact names | met | `pipeline/tests/test_hole_patch.py:1326,1376,1389,1401` |
| All 34 existing + 4 new tests pass, exit code 0 | met | `python -m unittest discover -s pipeline/tests -v`: `Ran 38 tests in 194.134s` / `OK` / exit code 0 |
| Python 3.9+ syntax; no new `PIL`/`Pillow` or `rtree` imports | met | Diff adds no top-level third-party imports (only local `from unittest import mock` inside test 1); no PIL/Pillow/rtree references added |
| No commit, push, SSH, or Slurm job | met | No git commit/push or remote/Slurm commands run |
| Acceptance: branch merged into Ticket 04 and pushed | not met | Out of worker scope / prohibited by strict worker constraints (no commit/push); left for the lead |
| Acceptance: Ticket 04 Spartan validation `patch-val-a03-v7` re-run | not met | Out of worker scope / prohibited by strict worker constraints (no SSH/Slurm); left for the lead |

**Full test summary (`python -m unittest discover -s pipeline/tests -v`, exit code 0):**

```text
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
test_edge_entry_rejects_far_3d_quadric_intersection_and_bounds_chord (test_hole_patch.HolePatchTests.test_edge_entry_rejects_far_3d_quadric_intersection_and_bounds_chord) ... ok
test_edge_entry_smoothing_and_face_fallback (test_hole_patch.HolePatchTests.test_edge_entry_smoothing_and_face_fallback) ... ok
test_edge_fill_colliding_interior_diagonal_and_cgal_precheck (test_hole_patch.HolePatchTests.test_edge_fill_colliding_interior_diagonal_and_cgal_precheck) ... ok
test_edge_stub (test_hole_patch.HolePatchTests.test_edge_stub) ... ok
test_eroded_visibility_thin_rim_not_excised_as_stub_or_outline (test_hole_patch.HolePatchTests.test_eroded_visibility_thin_rim_not_excised_as_stub_or_outline) ... ok
test_face_hole (test_hole_patch.HolePatchTests.test_face_hole) ... ok
test_face_stub (test_hole_patch.HolePatchTests.test_face_stub) ... ok
test_finish_failed_rollback_no_index_error (test_hole_patch.HolePatchTests.test_finish_failed_rollback_no_index_error) ... ok
test_geometry_closed_patch_hump_skirt_repaired (test_hole_patch.HolePatchTests.test_geometry_closed_patch_hump_skirt_repaired) ... ok
test_group_surfaces_ignores_zero_normals_on_small_pinhole (test_hole_patch.HolePatchTests.test_group_surfaces_ignores_zero_normals_on_small_pinhole) ... ok
test_group_surfaces_robust_k3_tolerates_curved_fillet_cluster (test_hole_patch.HolePatchTests.test_group_surfaces_robust_k3_tolerates_curved_fillet_cluster) ... ok
test_group_surfaces_strict_rejects_tiny_dust_cluster_on_face_hole (test_hole_patch.HolePatchTests.test_group_surfaces_strict_rejects_tiny_dust_cluster_on_face_hole) ... ok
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
Ran 38 tests in 194.134s

OK
```

### Lead verification (2026-12-22)

- `verified: accept.py H1_group_surfaces_all_cases -> zero-norm=1s, 4%-dust=1s, k=3-fillet=3s, chaotic-4dir=refused OK`
- `verified: accept.py H2_entry_3d_and_envelope_guard -> box edge repaired cleanly (max_r=5.382 mm); entry_3d_dist + patch-out-of-bounds present OK`
- `verified: accept.py H3_shallow_chord_clamped -> 14mm edge inf max dist=0.0000 mm; chord clamp + proj_tol present OK`
- `verified: accept.py H4_full_pipeline_tests -> Ran 38 tests OK`
- `verified: accept.py H5_config_and_changed_files -> enabled=false; only 3 allowed files changed; no forbidden imports`
- `verified: worktree isolation snapshots -> main (e6731ed), wt 04 (f7fccf6), wt 34 (eeb4287) untouched`
- Reviewed worker's extra CGAL-fairing envelope safeguard (`pipeline/lib/hole_patch.py:2026-2036`): rejects fairing moves outside `_patch_envelope(Vd, loop, span)` back to refined positions; sound and prevents `test_varying_wear_edge_hole` drift (`14.156 mm` vs `10.737 mm`).

