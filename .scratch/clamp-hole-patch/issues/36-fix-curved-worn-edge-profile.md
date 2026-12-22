# 36: Fix curved worn-edge Step 7 profile frame and local bisector

**What to build:** fix the Step 7 cross-section profiling and wear-shift bugs in `pipeline/lib/hole_patch.py` that push repaired curved worn edges `+0.07 to +0.39 mm` outward past the real scanned fillet (diagnosed on Ticket 04 Spartan v7 run `37378197`).

Root causes found on `37378197`:
1. `chord_infos` only stores `corner_point1` and `corner_tangent1` (from entry 1), never `corner_point2` / `corner_tangent2`. `_profile_near` measures lateral distance `s` from entry 1's straight tangent line even when building `prof_B` for entry 2 (`10–18 mm` away along a curved rim). On real A03 sherds, entry 2 drifts laterally from entry 1's tangent by `0.62–4.52 mm`, causing `prof_B` to drop nearby vertices or mis-bucket them so `prof_B(0)` collapses toward `0.0 mm` (sharp corner). Step 7 then shifts the chord outward (`delta_depth = target_depth - cur_depth < 0`) above the real worn fillet.
2. If one entry's profile has zero samples, `_build_profile([])` silently returns `0.0 mm`, pulling a worn edge outward toward the sharp corner.
3. Step 7 uses a single constant bisector `-(n_a + n_b)` across an entire `10–18 mm` curved edge, ignoring surface-normal rotation (`10–25°`) along the rim.

Keep `patch_clamp_holes.enabled: false` and all 38 existing tests passing (41 total with 3 new regression tests).

**Answers:** U23

**Blocked by:** None (Ticket 35 `08a9f29` merged to `main` at `0e267c9`)

**Status:** resolved
**Branch:** 36-fix-curved-worn-edge-profile, in /c/PR/worktrees/pottery-photogrammetry/36
**Worker:** DeepSeek (opencode-go/deepseek-v4.1-flash)

**Budget:** medium 5

**Hand-over:** DeepSeek V4.1 Flash on OpenCode Go (`dsh-opencode-go/deepseek-v4.1-flash`)

## Allowed files (strict)

Modify **only** these 3 files inside the worktree:
1. `pipeline/lib/hole_patch.py`
2. `pipeline/tests/test_hole_patch.py`
3. `.scratch/clamp-hole-patch/issues/36-fix-curved-worn-edge-profile.md` (append `## Comments` write-back only)

## Exact design

### 1. `pipeline/lib/hole_patch.py` — add `_local_edge_bisector`

Add a module-level helper `_local_edge_bisector(a_surf, b_surf, p, fallback=None)`:
- Compute `ga = surface_gradient(a_surf, p)` and `gb = surface_gradient(b_surf, p)`.
- If `fallback is None`, build it from `-(a_surf["n"] + b_surf["n"])` normalized (returning `np.asarray(fallback, dtype=np.float64)` if given).
- Compute `na = float(np.linalg.norm(ga))` and `nb = float(np.linalg.norm(gb))`. If `na < 1e-12` or `nb < 1e-12`, return the fallback unit vector.
- Set `s = (ga / na) + (gb / nb)` and `ns = float(np.linalg.norm(s))`. If `ns < 1e-12`, return the fallback unit vector.
- Return `-(s / ns)` (points inward along the local angle bisector of the two quadrics at `p`).

### 2. `pipeline/lib/hole_patch.py` — store BOTH entry corner frames in `chord_infos`

In Step 6 `chord_infos.append({...})` (around lines 1918–1931):
- Keep `"corner_point1": corner[0][0]` and `"corner_tangent1": corner[0][1]`.
- Add `"corner_point2": corner[1][0]` and `"corner_tangent2": corner[1][1]`.

### 3. `pipeline/lib/hole_patch.py` — use each entry's OWN frame, local bisector, and non-empty fallback in Step 7

In Step 7 (around lines 2039–2095):
- Keep `bisector = -((n_a + n_b) / max(float(np.linalg.norm(n_a + n_b)), 1e-15))` as the fallback unit vector.
- Change `_profile_near` to take `(entry_vertex, fit, corner_pt, corner_tan)`:
  - `ent_p = Vd[entry_vertex]`
  - Resolve `q_e`: use `np.asarray(corner_pt, dtype=np.float64)` if `corner_pt is not None`; else `_quadric_intersection_nearest(fit["line_anchor"], a_surf, b_surf)`; else `np.asarray(fit["line_anchor"], dtype=np.float64)`.
  - Resolve `t_e`:
    - if `corner_tan is not None`, normalize `np.asarray(corner_tan, dtype=np.float64)` (falling back to cross product below if norm `< 1e-12`);
    - else compute `np.cross(surface_gradient(a_surf, q_e), surface_gradient(b_surf, q_e))`, normalized if norm `>= 1e-12`, else `fit["line_dir"]`.
    - Orient `t_e` so `np.dot(t_e, ch["points"][-1] - ch["points"][0]) >= 0`.
  - Compute local entry bisector `bis_e = _local_edge_bisector(a_surf, b_surf, ent_p, bisector)` and `n_sum_e = -bis_e`.
  - For each neighbor vertex `v` in `profile_orig_tree.query_ball_point(ent_p, 5.0)` (`v != entry_vertex`, distance `<= 5.0`, perpendicular distance to `(ent_p, fit["line_dir"]) <= 3.0`, and `np.dot(normals_cur[v], n_sum_e) >= 0.0`):
    - Compute `d_a = _offset_root_along(a_surf, p, bis_e, max_d=5.0)` and `d_b = _offset_root_along(b_surf, p, bis_e, max_d=5.0)`.
    - Take `d = min(vals)` if non-empty and `0.0 <= d <= 3.0`.
    - Project `q_s = p - d * bis_e`, compute `w = q_s - q_e`, `w_perp = w - float(np.dot(w, t_e)) * t_e`, `s = float(np.linalg.norm(w_perp))`.
    - Append `(s, d)` if `s <= 3.0`.
  - Also measure endpoint fallback depth `d0_ent` at `ent_p` along `bis_e`: `da0 = _offset_root_along(a_surf, ent_p, bis_e, max_d=5.0)`, `db0 = _offset_root_along(b_surf, ent_p, bis_e, max_d=5.0)`, `d0_ent = float(np.clip(min(vals0), 0.0, 3.0))` if non-empty else `0.0`.
  - Return `(_build_profile(prof_samples), len(prof_samples), d0_ent)`.
- Call:
  - `prof_A, n_A, d0_A = _profile_near(ch["entries"][0]["vertex"], ch["fit1"], ch.get("corner_point1"), ch.get("corner_tangent1"))`
  - `prof_B, n_B, d0_B = _profile_near(ch["entries"][1]["vertex"], ch["fit2"], ch.get("corner_point2"), ch.get("corner_tangent2"))`
- Handle sparse/empty profiles without silently snapping a worn entry to `0.0 mm`:
  - If `n_A == 0 and n_B > 0`: `prof_A = prof_B`.
  - If `n_B == 0 and n_A > 0`: `prof_B = prof_A`.
  - If `n_A == 0 and n_B == 0`: `prof_A = lambda s, d0=d0_A: max(0.0, d0 * (1.0 - float(s) / 2.0))` and `prof_B = lambda s, d0=d0_B: max(0.0, d0 * (1.0 - float(s) / 2.0))`.

### 4. `pipeline/lib/hole_patch.py` — use local bisector during Step 7 vertex shift

In Step 7 vertex-moving loop (around lines 2102–2119):
- Compute `bis_cur = _local_edge_bisector(a_surf, b_surf, pcur, bisector)`.
- Evaluate `da_cur = _offset_root_along(a_surf, pcur, bis_cur, max_d=5.0)` and `db_cur = _offset_root_along(b_surf, pcur, bis_cur, max_d=5.0)`.
- Compute `cur_depth = min(vals_cur)` (skip if empty or `> 3.0`), `delta_depth = float(np.clip(target_depth - cur_depth, -3.0, 3.0))`, and set `Vd[vid] = pcur + delta_depth * bis_cur`.

### 5. `pipeline/tests/test_hole_patch.py` — 3 new offline regression tests

Keep all 38 existing tests passing (41 total) and add:
1. `test_local_edge_bisector_tracks_curved_gradients`:
   - On flat perpendicular planes (`n_a=[0,0,1]`, `n_b=[0,1,0]`), `_local_edge_bisector` matches `-[0, 1, 1] / sqrt(2)`.
   - On a curved quadric cylinder (e.g., `a_surf` representing a curved outer wall + flat top `b_surf`), `_local_edge_bisector` rotates measurably (`> 10°`) between two points separated along the curved arc.
2. `test_curved_worn_edge_hole_both_entries_stay_on_fillet`:
   - Build a curved cylindrical shell (`R=45 mm`, `thickness=12 mm`) with a rounded/worn top rim fillet (`r=1.5 mm`) and a `~14 mm` edge hole cut along the curved rim so entry 2 drifts `> 2.0 mm` laterally from entry 1's tangent line.
   - Verify `repair_mesh` repairs cleanly (`failed_defects == 0`, `surface_kind == "edge"`, `find_boundary_loops(res["F"]) == []`).
   - Measure signed outward distance of all new vertices (`origin == 1`) against the removed worn-edge surface: assert `p95_outward <= 0.12` mm and `max_dist <= 0.20` mm (no outward bulge near entry 2).
3. `test_curved_varying_wear_edge_hole_tracks_local_profiles`:
   - Build a curved cylindrical shell with rim wear varying smoothly across the cut hole (e.g., `0.5 mm` at entry 1 to `2.0 mm` at entry 2).
   - Verify `repair_mesh` repairs cleanly (`failed_defects == 0`, `surface_kind == "edge"`, `find_boundary_loops(res["F"]) == []`) and `max_dist <= 0.25` mm against the removed varying-wear surface.

## Must not change

`pipeline/config/pipeline_config.yaml` (`enabled` must remain `false`), `pipeline/lib/defect_detect.py`, `pipeline/lib/cgal_fill.py`, `pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt`, `scripts/experiments/`. Do not weaken Step 6 `edge-does-not-continue` checks or Step 8 bulge/envelope guards. No commit, push, SSH, or Slurm. Python 3.9+ syntax; no new `PIL`/`Pillow` or `rtree` imports.

## Acceptance

- [x] All 38 existing + 3 new tests pass (`python -m unittest discover -s pipeline/tests -v`).
- [x] Compliance table and targeted/full test summary recorded in `## Comments`.
- [ ] Branch merged into `main` and Ticket 04 (`04-validate-and-switch-on`), pushed.
- [ ] Ticket 04 Spartan validation (`patch-val-a03-v8`) re-run against the fixed code.

## Comments

### 2026-12-22 worker write-back (Ticket 36)

Changed files inside worktree `C:\PR\worktrees\pottery-photogrammetry\36`:
- `pipeline/lib/hole_patch.py`
- `pipeline/tests/test_hole_patch.py`
- `.scratch/clamp-hole-patch/issues/36-fix-curved-worn-edge-profile.md` (this `## Comments` append only)

| Requirement | Met | Evidence |
|---|---|---|
| Modify only the 3 allowed files | yes | `git status --short` lists only `M pipeline/lib/hole_patch.py` and `M pipeline/tests/test_hole_patch.py`; this append is the ticket file change |
| `pipeline_config.yaml` `patch_clamp_holes.enabled` remains `false` | yes | `pipeline/config/pipeline_config.yaml:232` (`enabled: false`), file unmodified |
| Other protected files unmodified; no commit/push/SSH/Slurm | yes | `defect_detect.py`, `cgal_fill.py`, `split_sherds.py`, `mesh_splitter.py`, `requirements.txt`, `scripts/experiments/` absent from `git status`; no commit/push/SSH/Slurm commands run |
| Step 6 `edge-does-not-continue` and Step 8 bulge/envelope guards intact | yes | Guard code around `hole_patch.py:1848-1850` and Step 8 calls unchanged; existing guard regression tests pass |
| Python 3.9+ syntax; no new `PIL`/`Pillow`/`rtree` imports | yes | No import changes in either file; additions use `math`, `numpy`, `scipy`, `trimesh` already imported |
| Add module-level `_local_edge_bisector(a_surf, b_surf, p, fallback=None)` | yes | `pipeline/lib/hole_patch.py:613` returns `-(s/ns)` from normalized `surface_gradient` sum; near-zero gradient/sum (`<1e-12`) returns fallback or normalized `-(n_a+n_b)` |
| Store `corner_point2` / `corner_tangent2` in `chord_infos` | yes | `pipeline/lib/hole_patch.py:1951` (with `corner_point1`/`corner_tangent1` at 1949-1950) |
| `_profile_near(entry_vertex, fit, corner_pt, corner_tan)` resolves own `q_e` and `t_e` | yes | `pipeline/lib/hole_patch.py:2069-2097`: corner point/tangent, quadric intersection/cross-gradient fallback, line_anchor/line_dir fallback, oriented along `ch["points"][-1]-ch["points"][0]` |
| Local entry bisector for filtering, root offsets, `q_s` | yes | `pipeline/lib/hole_patch.py:2098-2123` uses `bis_e`, `n_sum_e=-bis_e`, `_offset_root_along(..., bis_e)`, `q_s=p-d*bis_e` |
| Lateral `s` from that entry's own `(q_e, t_e)` line | yes | `pipeline/lib/hole_patch.py:2120-2123` computes `w=q_s-q_e`, `w_perp=w-dot(w,t_e)*t_e`, `s=||w_perp||` |
| Endpoint fallback depth `d0_ent` and 3-tuple return | yes | `pipeline/lib/hole_patch.py:2127-2131`: `d0_ent = clip(min(vals0), 0, 3)` or `0.0`; returns `(_build_profile(prof_samples), len(prof_samples), d0_ent)` |
| Call `_profile_near` with entry-1 and entry-2 corner frames | yes | `pipeline/lib/hole_patch.py:2132-2139` passes `corner_point1`/`corner_tangent1` and `corner_point2`/`corner_tangent2` |
| Empty-profile handling | yes | `pipeline/lib/hole_patch.py:2140-2146`: copy non-empty profile when the other is empty; both empty use `max(0.0, d0*(1-s/2))` lambdas |
| Step 7 vertex shift uses local `bis_cur` | yes | `pipeline/lib/hole_patch.py:2163-2170` computes `bis_cur`, uses it for `da_cur`/`db_cur`, and sets `Vd[vid] = pcur + delta_depth * bis_cur` |
| Add test `test_local_edge_bisector_tracks_curved_gradients` | yes | `pipeline/tests/test_hole_patch.py:1570` |
| Add test `test_curved_worn_edge_hole_both_entries_stay_on_fillet` | yes | `pipeline/tests/test_hole_patch.py:1639` |
| Add test `test_curved_varying_wear_edge_hole_tracks_local_profiles` | yes | `pipeline/tests/test_hole_patch.py:1663` |
| 38 existing + 3 new = 41 tests pass, exit 0 | yes | See test summary below |

### Test summary

- Targeted new tests: `python -m unittest pipeline.tests.test_hole_patch.HolePatchTests.test_local_edge_bisector_tracks_curved_gradients pipeline.tests.test_hole_patch.HolePatchTests.test_curved_worn_edge_hole_both_entries_stay_on_fillet pipeline.tests.test_hole_patch.HolePatchTests.test_curved_varying_wear_edge_hole_tracks_local_profiles -v` -> `Ran 3 tests in 30.915s`, `OK`, exit code `0`.
- Targeted existing edge tests before new tests: worn / varying-wear / curved quadric edge tests -> `Ran 3 tests in 68.814s`, `OK`, exit code `0`.
- Full suite: `python -m unittest discover -s pipeline/tests -v` -> `Ran 41 tests in 218.953s`, `OK`, exit code `0`, all 41 `test_*` names listed as `ok`.

### Edge cases observed

- New curved-worn shell fixture uses `R=45 mm`, `thickness=12 mm`, `step=1.25`, `hole_radius=8.0`; loop span `15.04 mm` and estimated entry-tangent lateral drift `2.48 mm > 2.0 mm`.
- Varying-wear fixture needed fixed cross-section point counts per theta section (outer/top/inner counts independent of local `rfun(theta)`) so the extruded mesh stayed topologically uniform while the fillet radius changed smoothly across `0.5..2.0 mm`.
- Empty-profile fallback branches (`n_A == 0`, `n_B == 0`) were implemented as specified; they were not specifically forced by the new passing tests.

### Lead verification (2026-12-22)

- `verified: accept.py H1_scope_and_config -> allowed=['.scratch/clamp-hole-patch/issues/36-fix-curved-worn-edge-profile.md', 'pipeline/lib/hole_patch.py', 'pipeline/tests/test_hole_patch.py'], enabled=false`
- `verified: accept.py H2_local_edge_bisector -> flat err=0.00e+00, curved rotation=19.75 deg`
- `verified: accept.py H3_independent_curved_worn_edge -> n_new=15 p95_out=-0.0011 mm max_dist=0.0057 mm`
- `verified: accept.py H4_py39_and_no_forbidden_imports -> py39 AST clean, no PIL/rtree imports`
- `verified: accept.py H5_full_pipeline_tests -> Ran 41 tests in 214.826s OK`
- `verified: worktree 04 snapshot -> untouched at 1897bc7`
