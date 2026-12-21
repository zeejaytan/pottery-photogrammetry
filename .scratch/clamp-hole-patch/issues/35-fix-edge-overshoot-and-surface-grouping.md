# 35: Fix edge/chord overshoot and remaining surface-grouping failures

**What to build:** targeted fixes for the two defects surfaced by Ticket 04 Spartan v6 run `37363072` (`patch-val-a03-v6` on `dense_eroded`):
1. Stop `12.6–30.6 mm` inferred-edge / chord overshoots (seen visually on `sherd_06_defect_08`/`09` and in Test 1 `sherd_02_hole_edge_01`).
2. Fix the 6 remaining real-A03 failures (`sherd_01 d23/27/30`, `sherd_05 d4`, `sherd_06 d3`, `sherd_09 d1`) by filtering degenerate zero-norm normals in `group_surfaces`, enforcing `min_cluster` in the strict pass for `k >= 2` on large rings, and allowing `p70` (with overall inlier fraction `>= 0.90`) for `k == 3` curved fillet corners.

Keep `patch_clamp_holes.enabled: false` and all 34 existing tests passing (38 total with 4 new regression tests).

**Answers:** U23

**Blocked by:** None (Ticket 34 `eeb4287` merged into Ticket 04; main merge deferred while `loc1103-builds` has uncommitted edits in `main`)

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-22)
**Branch:** 35-fix-edge-overshoot-and-surface-grouping, in /c/PR/worktrees/pottery-photogrammetry/35
**Worker:** DeepSeek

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
