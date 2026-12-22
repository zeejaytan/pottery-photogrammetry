# 37: Integrate `texture_magenta` clamp-seed mode with automatic fallback

**What to build:** promote the verified magenta-seeded clamp detector from the D01/D04/D05/A03 prototypes into `pipeline/` as `seed_mode: auto` (using `texture_magenta` whenever a textured OBJ with OpenMVS `--empty-color 16711935` is supplied, and falling back cleanly to `visibility` or `geometry` otherwise). Keep `patch_clamp_holes.enabled: false` and all 41 existing tests passing (45 total with 4 new regression tests).

Evidence motivating this change (Spartan `srun` jobs `37444315`, `37446046` on 22 real sherds):
- **A03 `dense_eroded` (10 sherds):** cuts edits by **92%** vs the 36-view visibility detector (`7` spots vs `93`; `sherd_01`: `1` vs `38`), touching `0.00%–3.71%` of each sherd.
- **D01/D04/D05 (12 sherds):** `27/28` (`96%`) repaired cleanly (`0` CGAL errors), with wheel-thrown grooves (`43.2 mm`, `30.8 mm`) and thin break ridges (`elong=3.19`) protected.
- **Grazed-bump fix caught by eye on A03:** `A03_sherd_02` (`4f`, `span=1.4 mm`, `|h|max=5.35 mm`) and `A03_sherd_04` (`3f`, `span=4.4 mm`, `|h|max=0.90 mm`) still had small real clamp bumps grazed by 1 oblique view so their magenta flecks were `< 5` faces. Single-linkage clustering within `4.0 mm` with `min_seed_faces=2` gated by `|h_ref| >= 0.35 mm` when a surrounding reference wall exists (`ref is not None`), while requiring `min_seed_faces_no_ref=8` and `min_seed_span_mm=5.0` when `ref is None`, catches grazed face bumps without admitting tiny crease specks like `D04_sherd_01`.

**Answers:** U23

**Blocked by:** None (Ticket 36 `0346787` merged to `main`)

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-23)
**Branch:** 37-integrate-texture-magenta-seeding, in /c/PR/worktrees/pottery-photogrammetry/37
**Worker:** DeepSeek (opencode-go/deepseek-v4.1-flash)

**Budget:** medium 5

**Hand-over:** DeepSeek V4.1 Flash on OpenCode Go (`dsh-opencode-go/deepseek-v4.1-flash`)

## Allowed files (strict)

Modify **only** these 6 files inside the worktree:
1. `pipeline/lib/defect_detect.py`
2. `pipeline/lib/hole_patch.py`
3. `pipeline/bin/patch_clamp_holes.py`
4. `pipeline/config/pipeline_config.yaml` (add new keys under `patch_clamp_holes` ONLY; **`enabled` MUST remain `false`**)
5. `pipeline/tests/test_hole_patch.py`
6. `.scratch/clamp-hole-patch/issues/37-integrate-texture-magenta-seeding.md` (append `## Comments` write-back only)

## Exact design

### 1. `pipeline/lib/defect_detect.py` — extract, map, and detect magenta-seeded clamp patches

Add three public functions (pure `numpy` / `scipy.spatial.cKDTree` / `cv2`; NO `PIL`/`Pillow` or `rtree`):

1. `extract_magenta_face_mask_from_textured_obj(obj_path, atlas_path=None, b_min=180, r_min=180, g_max=80)`:
   - Parse `obj_path` (`v`, `vt`, `f`, handling `v`, `v/vt`, `v/vt/vn`, `v//vn`, and fan-triangulating polygons with `> 3` vertices). Convert 1-based OBJ indices to 0-based (supporting negative relative indices is optional; standard positive indices required).
   - If `atlas_path is None`, look inside `Path(obj_path).parent` for `sorted(glob("*map_Kd*.jpg")) + sorted(glob("*map_Kd*.png"))`; if empty, fall back to `sorted(glob("*.jpg")) + sorted(glob("*.png"))`. Raise `FileNotFoundError` if none found.
   - Load the atlas via `cv2.imread(str(atlas_path), cv2.IMREAD_COLOR)`. Raise `RuntimeError` if `None`.
   - For each triangle with all 3 valid UV indices (`>= 0`): sample the centroid UV pixel `xs = clip(round(u * (W - 1)), 0, W - 1)`, `ys = clip(round((1.0 - v) * (H - 1)), 0, H - 1)` in BGR order, and flag `(B > b_min) & (R > r_min) & (G < g_max)`. Faces lacking valid UVs are `False`.
   - Return `(V, F, mag_face_mask)` where `V` is `(N, 3)` `float64`, `F` is `(M, 3)` `int64`, and `mag_face_mask` is `(M,)` `bool`.

2. `map_magenta_faces_to_mesh(V_target, F_target, V_src, F_src, src_mag_mask, tol_mm=0.5)`:
   - Convert inputs cleanly; if `len(F_target) == 0`, `len(F_src) == 0`, or `not np.any(src_mag_mask)`, return `np.zeros(len(F_target), dtype=bool)`.
   - Compute source magenta face centroids `src_c = V_src[F_src[src_mag_mask]].mean(axis=1)` and target face centroids `tgt_c = V_target[F_target].mean(axis=1)`.
   - Build `cKDTree(src_c)`, query nearest distance `d, _ = tree.query(tgt_c, k=1)`, and return `d <= float(tol_mm)`.

3. `detect_magenta_seeded_patches(V, F, magenta_face_mask, *, vertex_normals=None, vertex_fold_deg=None, cluster_radius_mm=4.0, min_seed_faces=2, min_seed_faces_no_ref=8, min_seed_span_mm=5.0, max_seed_span_mm=25.0, max_seed_elong=2.8, min_bump_height_mm=0.35, skirt_max_dist_mm=3.5, skirt_min_height_mm=0.20, skirt_max_fold_deg=35.0, max_area_frac=0.15, max_hole_perimeter_mm=150.0, large_span_mm=8.0)`:
   - Validate `magenta_face_mask` length equals `len(F)` (raise `ValueError` otherwise).
   - Compute `normals`, `fold`, `adj`, `areas`, `total_area`, `tree = cKDTree(V)`.
   - Initialize standard result dict: `{"face_mask": bool[nf], "vertices_mask": bool[nv], "patches": [], "skipped": [], "mode": "texture_magenta"}`.
   - Single-linkage cluster centroids of magenta faces within `cluster_radius_mm` using `cKDTree.query_ball_tree` + BFS. Sort clusters largest-first.
   - Ignore clusters with `< int(min_seed_faces)`.
   - For each remaining cluster `cl`:
     - `seed_v_set = set(int(v) for v in F[cl].ravel())`, `seed_arr = sorted array`, `pts_seed = V[seed_arr]`.
     - `span_seed = float(np.linalg.norm(pts_seed.max(axis=0) - pts_seed.min(axis=0)))`.
     - PCA elongation: `P = pts_seed - pts_seed.mean(axis=0)`, `ev = np.sort(np.linalg.eigvalsh((P.T @ P) / max(len(P), 1)))`, `elong = math.sqrt(max(float(ev[-1]), 1e-12) / max(float(ev[-2]), 1e-12))` (if `len(P) >= 3`, else `1.0`).
     - Fit surrounding reference quadric: `ref = _reference_frame_for_region(V, normals, tree, seed_v_set, normals, adj=adj, fold=fold)`.
     - If `ref is not None`, compute `h_ref = _height_above_reference(V, ref)` and `h_abs_max = float(np.max(np.abs(h_ref[seed_arr])))`. Else `h_ref = None`, `h_abs_max = float("nan")`.
     - Apply the two-case seed filter (record every skipped cluster in `result["skipped"]` as `{"reason", "seed_faces", "span_seed_mm", "elong", "h_abs_max_mm", "has_ref", "center_mm"}`):
       - If `span_seed > float(max_seed_span_mm)` -> skip `"seed-too-long"`.
       - Else if `elong > float(max_seed_elong)` -> skip `"elongated"`.
       - Else if `ref is not None`:
         - If `h_abs_max < float(min_bump_height_mm)` -> skip `"flat-no-bump"`.
       - Else (`ref is None`):
         - If `len(cl) < int(min_seed_faces_no_ref)` -> skip `"no-ref-small"`.
         - Else if `span_seed < float(min_seed_span_mm)` -> skip `"seed-too-small"`.
     - Collar/skirt expansion for kept seeds:
       - `expanded_v = set(seed_v_set)`.
       - If `h_ref is not None`, BFS into `adj` while `(fold <= float(skirt_max_fold_deg)) & (np.abs(h_ref) >= float(skirt_min_height_mm)) & (d_seed <= float(skirt_max_dist_mm))` (where `d_seed` is distance to nearest point in `pts_seed`).
       - Add 1 final clean vertex ring around `expanded_v` via `adj`.
       - `face_idx = _region_face_positions(F, expanded_v)`.
       - Check `area_frac = area / total_area <= float(max_area_frac)` (else skip `"area-too-large"`) and `_region_boundary_perimeter(V, F, face_idx) <= float(max_hole_perimeter_mm)` (else skip `"perimeter-too-long"`).
       - Append standard patch record with `id`, `seed="texture_magenta"`, `vertices=expanded_v`, `face_indices=face_idx`, `n_vertices_removed`, `n_faces_removed`, `removed_area_mm2`, `center_mm`, `worst_deviation_mm` (`h_abs_max` if finite else `0.0`), `protrusion_extent_mm`, `large=bool(ext > float(large_span_mm))`, `area_frac`, `span_seed_mm`, `elong`, `h_abs_max_mm` (None if non-finite).
       - Update `result["face_mask"]` and `result["vertices_mask"]`.

### 2. `pipeline/lib/hole_patch.py` and `pipeline/config/pipeline_config.yaml`

Add these defaults to `hole_patch.DEFAULTS` and under `patch_clamp_holes:` in `pipeline/config/pipeline_config.yaml` (keeping `enabled: false`):
- `seed_mode: "auto"` (allowed values: `"auto"`, `"texture_magenta"`, `"visibility"`, `"geometry"`)
- `magenta_cluster_radius_mm: 4.0`
- `magenta_min_seed_faces: 2`
- `magenta_min_seed_faces_no_ref: 8`
- `magenta_min_seed_span_mm: 5.0`
- `magenta_max_seed_span_mm: 25.0`
- `magenta_max_seed_elong: 2.8`
- `magenta_min_bump_height_mm: 0.35`
- `magenta_skirt_max_dist_mm: 3.5`
- `magenta_skirt_min_height_mm: 0.20`
- `magenta_skirt_max_fold_deg: 35.0`

In `hole_patch.repair_mesh(...)`:
- Add optional keyword parameter `magenta_face_mask=None`.
- Resolve `req_mode = str(cfg.get("seed_mode", "auto")).strip().lower()`. Raise `ValueError` if not in `("auto", "texture_magenta", "visibility", "geometry")`.
- Determine effective mode:
  - `"texture_magenta"` if `req_mode == "texture_magenta"` or (`req_mode == "auto"` and `magenta_face_mask is not None`).
    - Raise `ValueError("seed_mode=texture_magenta requires magenta_face_mask")` if `magenta_face_mask is None`.
    - Do NOT compute visibility (skip `dd.compute_visibility` when `req_mode == "texture_magenta"` or `magenta_face_mask is not None`).
    - Skip `detect_stubs` and `detect_closed_patches`: set empty `stub_res = {"face_mask": np.zeros(len(F), dtype=bool), "vertices_mask": np.zeros(n_orig, dtype=bool), "stubs": [], "mode": "texture_magenta"}` and call `closed_res = dd.detect_magenta_seeded_patches(Vmm, F, magenta_face_mask, vertex_normals=normals_in, vertex_fold_deg=fold_in, ...)`.
    - Store `record["seed_mode"] = "texture_magenta"` and `record["skipped_magenta_seeds"] = closed_res["skipped"]`.
    - Open holes already present in `F` are still detected and filled normally in Step 4–8.
  - `"geometry"` if `req_mode == "geometry"` or (`req_mode == "auto"` and `vis is None` and `n_views is None`).
    - When `req_mode == "geometry"`, force `n_views = None` and `out_of_mask = None` so `detect_stubs` / `detect_closed_patches` run geometry-only even if visibility inputs were supplied.
    - Store `record["seed_mode"] = "geometry"`.
  - `"visibility"` otherwise (existing Step 2 behavior unchanged).
    - Store `record["seed_mode"] = "visibility"`.

### 3. `pipeline/bin/patch_clamp_holes.py`

- Add CLI arguments:
  - `--seed-mode` (`choices=["auto", "texture_magenta", "visibility", "geometry"]`, default `None` so config value applies unless overridden)
  - `--textured-obj` (default `None`)
  - `--textured-atlas` (default `None`)
  - `--textured-mm-per-unit` (`type=float`, default `1.0`)
- Add `seed_mode` (`str`) and all 10 `magenta_*` keys (correct `int`/`float` types) to `LIMIT_TYPES` so config/CLI overrides work uniformly.
- Before creating `--out-dir`:
  - If `--textured-obj` is given and is not an existing file, print error and return `2`.
  - If `--textured-atlas` is given and is not an existing file, print error and return `2`.
  - If `--textured-mm-per-unit` is not finite or `<= 0`, print error and return `2`.
  - If effective `cfg["seed_mode"] == "texture_magenta"` and `--textured-obj` is `None`, print error and return `2`.
- When `--textured-obj` is provided, extract `(V_src, F_src, src_mag_mask)` **once** before iterating sherds, scale `V_src_mm = V_src * float(args.textured_mm_per_unit)`.
- Inside the sherd loop:
  - Determine if magenta will be used (`req_mode == "texture_magenta"` or (`req_mode == "auto"` and `src_mag_mask is not None`)).
  - If yes: compute `mag_mask = dd.map_magenta_faces_to_mesh(V * float(args.mm_per_unit), F, V_src_mm, F_src, src_mag_mask)` and **skip** `dd.compute_visibility(...)`.
  - If `req_mode == "geometry"`: **skip** `dd.compute_visibility(...)`.
  - Pass `magenta_face_mask=mag_mask` to `hp.repair_mesh(...)`.

### 4. `pipeline/tests/test_hole_patch.py` — 4 new offline regression tests (41 → 45 total)

Add exact test methods:
1. `test_magenta_seeded_extract_and_map_to_split_sherd`:
   - Writes a synthetic textured OBJ + PNG atlas (clay BGR `(140, 170, 200)` everywhere except pure magenta `(255, 0, 255)` on a small face patch).
   - Verifies `extract_magenta_face_mask_from_textured_obj` finds the exact magenta faces and `map_magenta_faces_to_mesh` maps them cleanly onto a translated/split sherd copy (`mm_per_unit` scaling included).
2. `test_magenta_seeded_catches_grazed_bump_and_skips_flat_or_crease`:
   - Curved/flat slab with: (a) a real `+1.8 mm` face bump whose magenta seed is only **3 faces** (grazed by 1 oblique view), (b) a flat 3-face magenta speck (`|h| < 0.1 mm`), and (c) a 4-face magenta crease speck with `ref is None` (mocked or placed on a sharp corner/edge).
   - Verifies `detect_magenta_seeded_patches` / `repair_mesh(..., magenta_face_mask=...)` keeps ONLY the 3-face grazed bump, records `flat-no-bump` and `no-ref-small` in `skipped_magenta_seeds`, repairs the bump cleanly (`failed_defects == 0`), and leaves the rest of the slab untouched.
3. `test_magenta_seeded_skips_elongated_groove_and_preserves_rest`:
   - Slab with a `30 mm` elongated magenta strip (groove) AND a compact `~10 mm` round magenta bump (`+1.5 mm`).
   - Verifies the elongated strip is skipped (`seed-too-long` or `elongated`), the compact bump is repaired (`seed_mode == "texture_magenta"`), and `> 90%` of original faces remain untouched.
4. `test_cli_textured_obj_auto_uses_magenta_mode_and_fallback_geometry`:
   - Runs `patch_clamp_holes.py` on a sherd with a bump:
     - With `--textured-obj`: exit 0, output JSON records `seed_mode == "texture_magenta"` and `skipped_magenta_seeds` key is present, visibility is skipped (`visibility_source` absent/None).
     - Without `--textured-obj` (and no COLMAP/masks): exit 0, output JSON records `seed_mode == "geometry"`.
     - With `--seed-mode texture_magenta` and no `--textured-obj`: exit 2.

## Must not change

`pipeline/config/pipeline_config.yaml` (`enabled` MUST remain `false`), `pipeline/lib/cgal_fill.py`, `pipeline/bin/split_sherds.py`, `pipeline/lib/mesh_splitter.py`, `pipeline/requirements.txt`, `scripts/experiments/`. Do NOT weaken Step 6 `edge-does-not-continue` checks, Step 7 local entry frame/bisector, or Step 8 bulge/envelope guards. No commit, push, SSH, or Slurm. Python 3.9+ syntax only; no new `PIL`/`Pillow` or `rtree` imports.

## Acceptance

- [ ] All 41 existing + 4 new tests pass (`python -m unittest discover -s pipeline/tests -v`).
- [ ] Compliance table and full test summary recorded in `## Comments`.
- [ ] Branch merged into `main` and Ticket 04 (`04-validate-and-switch-on`), pushed.
- [ ] End-to-end A03 `dense_eroded` verification run via `patch_clamp_holes.py --textured-obj` confirming `sherd_02` and `sherd_04` grazed bumps are caught and smoothed with no over-editing.

## Comments
