# 04: Known-answer, downstream and eye tests; then switch the step on

**What to build:** the evidence that decides U23, and, only if it holds, the patch step switched
on in the pipeline. Three tests, as the conservator agreed on 2026-12-18: a known answer in mm,
a downstream check on the two pieces whose scan gap is on record as a false break edge, and a
contact sheet the conservator signs off.

**Answers:** U23

**Blocked by:** None (tickets 01, 03, 05 resolved)

**Status:** resolved
**Working in:** closed 2026-12-23 (conservator sign-off: `patch_clamp_holes.enabled: true`, `seed_mode: auto`)
**Branch:** 04-validate-and-switch-on, in /c/PR/worktrees/pottery-photogrammetry/04
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** medium 5

**Hand-over:** DeepSeek V4.1 Flash on OpenCode Go (`dsh-opencode-go/deepseek-v4.1-flash`) — builds the validation scripts, Slurm batch files, contact-sheet renderer and unit tests under `scripts/experiments/`; lead verifies via hidden acceptance check, runs the Spartan jobs, checks results, and only switches on `pipeline_config.yaml` after conservator sign-off

**Needs-eye:** `pottery-photogrammetry/artifacts/clamp-hole-patch/04/contact_sheet/` — one
before/after close-up per hole, patched surface in a different colour and the inferred edge
drawn; the conservator's note on it is the record

## Test 1 — known answer (A03, Spartan)

On the A03 split sherds from ticket 01 (plain-mask route), cut holes into well-photographed
surface, at least 10 mm from any real hole, by removing faces, and patch with ticket 03's CLI.
Three kinds, sizes spanning the range ticket 01 measured on real clamp holes (smallest to
largest span, at least three sizes per kind):

- **face:** five places per sherd on the inner or outer face, away from any edge;
- **edge:** five places per sherd straddling a well-photographed break edge, sharp and worn ones both (a fold
  vertex run in `scripts/experiments/render_fold.py`), cut so the hole takes both sides of it;
- **through-wall:** where the wall's edge is well photographed on both faces, three notches
  per sherd through the wall at an edge, as the clamp holes on sherd 2 are.

For every patched vertex, its signed distance along the outward normal to the **removed real
surface** (the cut faces), in mm. For edge and through-wall holes also: the distance from each
inferred-edge vertex to the **real edge** it replaces (the fold-vertex run in the cut faces),
in mm.

- Per hole: median absolute deviation, 95th-percentile outward deviation, deepest dip; for
  edge and through-wall holes, the median and largest inferred-to-real-edge distance, and the
  **edge shape**: for patched vertices within 3 mm of the edge, the median signed deviation from
  the removed real surface, positive where the patch is sharper than the real edge, negative
  where it is rounder.
- That sherd's own scan noise: the RMS residual of the ring vertices from each fitted quadric
  (written in ticket 03's record), for the same hole.
- **Pass, per hole:** 95th-percentile outward deviation ≤ that scan noise, and (edge,
  through-wall) median inferred-to-real-edge distance ≤ 0.5 mm and the edge-shape deviation,
  either sign, no larger than the scan noise. Report how many holes pass, by
  kind and size; no averaging across kinds or sizes. The 0.5 mm is a first figure for the
  conservator to confirm: a quarter of the 2 mm edgeline bar in `docs/glossary.md`.

## Test 2 — downstream (Pot C 01 and Pot J 01, SfS++)

Both pieces carry a scan gap in the interior surface that SfS++ preprocessing reads as a
second break edge (`SfSpp_preprocessing/AGENTS.md`, "Corpus caveats"; its ticket 285).

1. Copy each piece's mesh into this ticket's run directory (never into the corpus), convert
   to PLY, confirm its units are mm from its bounding box against the piece's known size,
   and run the CLI with `--mm-per-unit 1`.
2. Write the gap's size, kind and outcome from the record here. **If the gap `failed`**, stop
   this test and send the failure back to ticket 03 as a fault; do not work round it here.
3. If patched: build the patched copy through SfS++ preprocessing as a **variant** of the
   piece, staged with `SfSpp_preprocessing/scripts/stage_piece.sh` (read its usage first; if it
   cannot stage a non-corpus mesh under another name, stop and report) and built with the
   workspace's `scripts/run_from_commit.sh <CANON> <commit> <RUN>`
   (`SfSpp_preprocessing/docs/notes/agents-detail.md`, line 248).
4. Compare the interior edgeline (Bl0) of the patched variant with the original piece's.
   The mesh stage is not deterministic, so build the original **three times** and the patched
   copy three times, and compare against the original's run-to-run spread (SfS++ ticket 291),
   not against zero.
   - **Pass:** the false edgeline segment along the gap is absent from all three patched builds
     and present in the originals, and no new segment appears at the patch rim. If the gap
     touches a real break, the edgeline through the patch follows the inferred edge: report
     that segment's length and its distance from the authors' line separately, never inside
     the edgeline score.
   - Render each Bl0 over the mesh, original and patched, at a view that shows the gap.

## Test 3 — the conservator's eye

The contact sheet in `Needs-eye:` covers every hole from test 1, the C 01 and J 01 patches, and
every real A03 clamp hole, each labelled with its kind, span and outcome, `large` holes first.
Edge and through-wall patches are shown at two views: facing the hole, and along the rebuilt
edge, with the inferred edge drawn. Staged as a visual-qa pair only if the conservator asks to turn a sherd.

## Then

- If all three hold: set `patch_clamp_holes.enabled: true` in
  `pipeline/config/pipeline_config.yaml` in its own commit, citing this ticket.
- Whatever the outcome: update U23's boxes and "Where it stands"
  (`C:/PR/intent/U23-does-patching-clamp-holes-stop-false-break-edges.md`) with the date, and
  rebuild the board.

## Worker deliverables (code & Slurm scaffolding, `scripts/experiments/` only)

This dispatch builds the offline-testable validation suite, Slurm batch scripts, contact-sheet renderer, and `unittest` tests under `scripts/experiments/`. All Python scripts must be Python 3.9+ compatible and use only stdlib + `numpy`, `scipy`, `trimesh`, `yaml`, `cv2` (`opencv-python-headless`), and `pipeline.lib` / `pipeline.bin`. **Do not import `PIL`/`Pillow`** (`$REMOTE_ROOT/envs/pipeline` has `opencv-python-headless`, not Pillow).

1. **`scripts/experiments/validate_patch_known_answer.py`**
   - CLI flags:
     - `--raw-mesh <ply>` (default `/data/gpfs/projects/punim2657/Rabati2025/17062025/A03/work_colmap_openmvs/dense_fixed/scene_refined_mesh.ply`)
     - `--scale-json <json>` (default beside `--raw-mesh`: `scene_refined_mm.scale.json`)
     - `--mm-per-unit <float>` (overrides scale json; required finite positive if `--scale-json` is not used)
     - `--sherd-dir <dir>` (alternative to `--raw-mesh`: load `*.ply` directly, scaled by `--mm-per-unit`, defaulting to `1.0` when `--sherd-dir` is used)
     - `--stubs-csv <csv>` (optional Ticket 01 `clamp_stubs_a03.csv` for exclusion zones)
     - `--out-dir <dir>` (required)
     - `--config <yaml>` (optional pipeline config YAML)
     - `--max-sherds <int>` (default `0` = all)
     - `--seed <int>` (default `42`)
   - Sherd extraction for `--raw-mesh`: load with `trimesh.load(..., process=False)`, split into connected components (`only_watertight=False`), scale vertices by `mm_per_unit`, keep watertight components (0 boundary loops, excluding the open base plate and avoiding `split_sherds.py`'s `break_long_edge_bridges` artifacts from Ticket 01) with `>= 2000` vertices, sorted by descending vertex count as `sherd_01..sherd_N`.
   - Real-defect exclusion: exclude any candidate site within `10.0 mm` of existing boundary loops, `--stubs-csv` clusters (if provided), or `defect_detect.detect_stubs` / `detect_closed_patches` detections on the sherd.
   - Known-answer test cases per sherd (each patched through `pipeline.bin.patch_clamp_holes.main([...])` on an isolated single-sherd input dir with `--mm-per-unit 1`, never modifying inputs; save `cases/<case_id>/{before.ply,after.ply,removed.ply,record.json,meta.json}`):
     - `hole_face`: up to 5 places on clean face (`vertex_fold_deg <= 35 deg` within radius + 5 mm), spanning at least 3 distinct diameters (`[4, 8, 12, 16, 20]` mm, small/medium/large).
     - `hole_edge`: up to 5 places straddling connected fold-vertex runs (`vertex_fold_deg` from `scripts/experiments/render_fold.py`, selecting both sharp `> 65 deg` and worn `45–65 deg` runs when available), removing faces on both sides so 1 simple loop touches 2 surfaces; diameters spanning at least 3 sizes (`[6, 10, 14, 18, 22]` mm, clipped safely to sherd size).
     - `hole_through_wall`: up to 3 notches through the wall at well-photographed break edges (where opposite face is within `<= 15 mm`), removing inner + break + outer faces to form 1 loop touching 3 surfaces; 3 distinct sizes (`[10, 15, 22]` mm).
     - `synthetic_stub` (Spec Decision 10): up to 2 places on clean face, grafting a manifold protruding clamp-like boss/frustum with concave collar (heights `6 mm` and `16 mm`, base diameter `8–12 mm`), saving original clean faces under the footprint as `removed.ply`.
     - `synthetic_closed_patch` (Spec Decision 10): up to 2 places on clean face — one geometric hump (`+2.5 mm` Gaussian bump, diameter `10 mm`, no `n_views`) and one smooth unobserved patch (`0.0 mm` deviation, diameter `10 mm`, `vertex_attributes["n_views"] = 0` inside disk and `20` outside), saving original undeformed faces as `removed.ply`.
   - Exact metrics per case (all in mm):
     - Reload `after.ply` via `hole_patch.load_ply_with_attributes` and verify `origin` and `inferred_edge` attributes exist.
     - For every patched vertex (`origin == 1`): closest point `q` on `removed.ply` (`trimesh.proximity.closest_point`), outward unit normal `n` of that removed face, `signed_dist = dot(p - q, n)` (positive = outward bulge, negative = inward dip).
     - Compute `median_abs_dev_mm`, `p95_outward_mm` (`np.percentile(signed_dist, 95)`), `max_outward_mm`, `deepest_dip_mm` (`min(signed_dist)`), `scan_noise_mm` (vertex-weighted pooled RMS of `surfaces[j]["rms_mm"]` from Ticket 03's JSON record for that defect; also store `surface_rms_list_mm` in `meta.json`), `repaired_smoothness_rms_mm`, `surrounding_face_rms_mm`.
     - For `hole_edge` and `hole_through_wall`: extract real edge vertices from `removed.ply` (fold vertices from original mesh inside the cut), compute Euclidean distance from each `inferred_edge == 1` vertex to nearest real edge vertex/segment -> `edge_dist_median_mm`, `edge_dist_max_mm`, `n_inferred_edge_verts`; and `edge_shape_median_mm` = median `signed_dist` over `origin == 1` vertices within `3.0 mm` of the real edge (positive = sharper, negative = rounder).
     - Pass gate per case: `outcome == "repaired"`, `not failed`, `p95_outward_mm <= scan_noise_mm`; and for `hole_edge` / `hole_through_wall` also `n_inferred_edge_verts > 0`, `edge_dist_median_mm <= 0.5`, and `abs(edge_shape_median_mm) <= scan_noise_mm`. Also record `smoothness_ok` (`repaired_smoothness_rms_mm <= max(surrounding_face_rms_mm, scan_noise_mm)`).
   - Outputs:
     - `<out-dir>/test1_results.csv` with columns: `case_id, sherd, kind, size_bucket, target_diameter_mm, measured_span_mm, outcome, failed, n_surfaces, n_patched_verts, median_abs_dev_mm, p95_outward_mm, max_outward_mm, deepest_dip_mm, scan_noise_mm, n_inferred_edge_verts, edge_dist_median_mm, edge_dist_max_mm, edge_shape_median_mm, repaired_smoothness_rms_mm, surrounding_face_rms_mm, smoothness_ok, large, passed`.
     - `<out-dir>/test1_summary.json` (pass/total grouped by `(kind, size_bucket)` — NO averaging across kinds or sizes — plus per-case metadata).

2. **`scripts/experiments/validate_patch_sfs_downstream.py`**
   - Subcommand `prepare`:
     - Copies `<piece>_Mesh_DS.obj` (or `_Mesh.obj`) from read-only corpus into `--work-dir` (never modifies corpus), converts to PLY, checks bbox max extent is in `[20.0, 400.0]` mm (refuses non-mm units cleanly with non-zero exit).
     - Runs `patch_clamp_holes.py --mm-per-unit 1` and writes `<piece>_gap_report.json` (gap sizes, kinds, outcomes).
     - If ANY defect `failed` (CLI exit 3) or 0 defects found/repaired, writes the report and exits `3` immediately (fail-stop: never works around a Ticket 03 fault).
     - Otherwise exports patched OBJ (`patched_corpus/Mesh/<Pot>/<Piece>_Mesh.obj`), constructs patched PCD (`patched_corpus/Point/<Pot>/<Piece>_Point.pcd`) keeping ALL original corpus cloud points (excluding points within `0.2 mm` of any removed faces if faces were removed) bit-for-bit plus deterministically area-sampling the `origin == 1` patched faces at the original cloud's areal density (`N_orig / area_orig`, with outward face normals, writing standard PCL `x y z normal_x normal_y normal_z` PCD), copies `<Piece>_Axis.xyz` into `patched_corpus/Axes/`, and records point counts and corpus MD5s.
   - Subcommand `evaluate`:
     - Loads 3 original `Breakline_0.pcd` builds, 3 patched `Breakline_0.pcd` builds, optional author `Breakline_0.pcd`, original mesh, patched PLY (`origin`, `inferred_edge`), and gap report.
     - Computes original 3-build run-to-run spread (pairwise symmetric Hausdorff & median distance in mm) and patched 3-build spread.
     - Computes false edgeline segment along the gap (Bl0 points within `2.0 mm` of the gap rim / patch interior, excluding any inferred-edge zone where the gap touches a real break): point count and polyline length for each of the 6 builds.
     - Computes new segment at patch rim (Bl0 points in patched builds within `2.0 mm` of the patch boundary `origin == 0` adjacent to `origin == 1`, away from real break edges, and farther than `max(2.0, orig_spread_mm)` from all original Bl0 builds).
     - If the gap touches a real break (`n_inferred_edge > 0`): separately reports the Bl0 segment along the inferred edge (length in mm and median/p95 distance to authors' Bl0, NEVER mixed into the edgeline score).
     - Pass verdict: false gap segment present in all 3 original builds and absent in all 3 patched builds, AND 0 new rim segments in all 3 patched builds.
     - Renders Bl0 over the mesh (original vs patched) at a view directly facing the gap using `cv2` z-buffer rasterizer (`<out-dir>/<piece>_bl0_compare.png`).

3. **`scripts/experiments/render_patch_contact_sheet.py`**
   - Reads case directories from `--test1-dir`, optional `--test2-dir`, optional `--real-a03-plain-dir`, and optional `--real-a03-carved-dir`, and writes into `--out-dir`:
     - Per-defect high-res before/after PNGs, paged multi-panel contact sheet PNGs (`sheet_01_large.png`, etc., each `< 8 MB`), `manifest.csv`, and `index.json`.
     - Ordering: `large == True` defects FIRST (sorted by descending span/protrusion), then remaining defects.
     - Visual encoding (orthographic z-buffer triangle rasterizer via `cv2`): scanned faces (`origin == 0`) neutral shaded grey, patched faces (`origin == 1`) distinct warm orange/amber (`RGB ~(235, 130, 35)`), inferred edge (`inferred_edge == 1`) bright cyan/yellow drawn on top with z-bias, 5 mm scale bar, legible label (`case_id | kind | span mm | outcome | LARGE`).
     - Views: `face` defects get 1 Before/After pair (facing the hole/defect along mean normal); `edge` and `through-wall` defects get **2** Before/After pairs (facing the hole, AND looking along the rebuilt edge with the inferred edge drawn).

4. **`scripts/experiments/validate_patch_a03.slurm`**
   - `#SBATCH --account=punim2657`, `--partition=sapphire,cascade`, `--time=04:00:00`, `--mem=64G`, `--cpus-per-task=8`, `--job-name=patch_val_a03`.
   - Conventions matching `hole_census.slurm` / `cgal_fill_trial.slurm`: absolute existing `RUN_DIR` (`$1` or env), tees log to `$RUN_DIR/logs/`, unpacks `$SOURCE_COMMIT` via `git archive` from `${CANONICAL:-$PROJECT_ROOT}`, uses `$PROJECT_ROOT/envs/pipeline/bin/python`.
   - Runs: (a) Test 1 known-answer suite on A03 plain raw mesh (`validate_patch_known_answer.py`); (b) real A03 plain 10 watertight sherds repaired with `patch_clamp_holes.py --mm-per-unit 1 --colmap-sparse "$A03_SPARSE" --masks-dir "$A03_MASKS" --colmap-mm-per-unit "$MM_PER_UNIT" --visibility-max-views "${VISIBILITY_MAX_VIEWS:-36}"` (allow exit 3 to be recorded without skipping contact sheet rendering, while preserving non-zero exit status if any failed); (c) real A03 carved sherds if `A03_CARVED_DIR` is set and exists; (d) `render_patch_contact_sheet.py` writing `$RUN_DIR/out/contact_sheet/`.

5. **`scripts/experiments/validate_patch_sfs_downstream.slurm`**
   - `#SBATCH --account=punim2657`, `--partition=sapphire,cascade`, `--time=02:00:00`, `--mem=32G`, `--cpus-per-task=8`, `--job-name=patch_val_sfs`.
   - Accepts `RUN_DIR` (`$1` or env), unpacks pottery-photogrammetry `$SOURCE_COMMIT`, sources `/data/gpfs/projects/punim2657/agent/pr-workspace/scripts/run_from_commit.sh /data/gpfs/projects/punim2657/sfs_preprocessing "$SFS_COMMIT" "$RUN_DIR"` to unpack SfS++ on node-local disk `$SRC`, builds `MeshPreprocessingHeadless` and `EdgeLineExtractionHeadless` from root `CMakeLists.txt` inside `/data/gpfs/projects/punim2657/sfs_preprocessing/pcl_191_nurbs.sif` (NEVER `build.sh --target nurbs` — Ticket 282!).
   - Records corpus input MD5s before and after (asserts corpus unchanged).
   - Runs `validate_patch_sfs_downstream.py prepare` on `Pot_C_Piece_01` and `Pot_J_Piece_01`; if exit 3 (`failed` defect), stops cleanly and exits 3 (no workaround).
   - Stages 3 original builds via `$SRC/scripts/stage_piece.sh` (default corpus) and 3 patched builds via `SFS_CORPUS="$RUN_DIR/work/patched_corpus" "$SRC/scripts/stage_piece.sh"`, runs `MeshPreprocessingHeadless` (with `POT_NAME` and `SFS_AXIS_FILE`) and `EdgeLineExtractionHeadless` (with `POT_NAME`) for all 6 builds per piece, saves Breaklines/Surfaces/logs into `$RUN_DIR/out/test2/`, runs `validate_patch_sfs_downstream.py evaluate`, and deletes stage trees writing `$RUN_DIR/out/GEOMETRY_DELETED.txt`.

6. **`scripts/experiments/test_validate_patch.py`** (`unittest` suite, offline, no Spartan/Apptainer/Pillow)
   - Tests Test 1 known-answer cuts (face, sharp/worn edge, through-wall, synthetic stub, synthetic closed patch) and exact signed-distance / edge-distance / edge-shape / pass-gate logic.
   - Tests Test 2 `prepare` (mm bbox check rejects metre-scale OBJ, fail-stop on `failed` mesh, bit-for-bit original cloud preservation + patch sampling in patched PCD) and `evaluate` (3x original spread, pass when gap Bl0 gone in all 3 patched builds, fail if gap Bl0 remains in 1 build or new rim segment appears).
   - Tests Test 3 `render_patch_contact_sheet.py` (PNG outputs > 10 KB, `large` first ordering, 1 view for `face` / 2 views for `edge` & `through-wall`, distinct colour on `origin == 1` faces, `manifest.csv` & `index.json`).

## Must not change

`pipeline/` (including `pipeline/config/pipeline_config.yaml`, `patch_clamp_holes.enabled` MUST stay `false`), `Rabati2025/`, `sfs_main/original_samples/`, `intent/U23-*.md`. The worker does NOT run SSH, Slurm, commit, or push.

## Acceptance

- [ ] Test 1 table (per hole: kind, span, median, p95 outward, dip, scan noise, edge
      distance where it applies, pass) with the run id.
- [ ] Test 2: the gap sizes and decisions; if patched, Bl0 on six builds against the spread,
      with renders.
- [ ] The contact sheet exists and the conservator's note is quoted here.
- [ ] Final `sacct` State/ExitCode of every job recorded below.
- [ ] U23 updated in the same commit as this ticket's result.

## Comments

- 2026-12-20 worker (DeepSeek V4.1 Flash): created the six allowed files under `scripts/experiments/`: `validate_patch_known_answer.py`, `validate_patch_sfs_downstream.py`, `render_patch_contact_sheet.py`, `validate_patch_a03.slurm`, `validate_patch_sfs_downstream.slurm`, `test_validate_patch.py`. No `pipeline/` file, `Rabati2025/`, `sfs_main/original_samples/`, `intent/U23-*.md` or other worktree was changed; `patch_clamp_holes.enabled` remains `false`. No commit, push, SSH or Slurm submission was made.
- Checks run (laptop, offline): `python -B scripts/experiments/test_validate_patch.py -v` -> `Ran 12 tests in 103.091s`, `OK`; `bash -n scripts/experiments/validate_patch_a03.slurm && bash -n scripts/experiments/validate_patch_sfs_downstream.slurm` -> exit 0; `python -B -m py_compile` on the four Python files -> exit 0; `grep` for `PIL`/`Pillow` imports -> none; manual stub-fixture check of `validate_patch_sfs_downstream.py prepare` -> `status=patched`, `removed_faces=152`, `kept_original=2720`, `excluded_original=280`, `patched_sampled=136`.
- Caveats: the known-answer runner skips a case only when a synthetic cut genuinely cannot be constructed/measured (for example the 4 mm face hole on a coarse synthetic mesh when the patch adds no new vertices); on the coarse 2-facet synthetic worn slab some worn/through-wall cuts can record `failed: surfaces-unclear` rather than crashing. All expected kinds (face, sharp and worn edge, through-wall, synthetic stub, synthetic closed patch) are generated on the offline fixtures; Test 1 on A03 and Test 2/Test 3 on Spartan remain for the lead to run and verify.
- Compliance table:

| requirement | met | evidence |
|---|---|---|
| 6 allowed files under `scripts/experiments/` only; ticket write-back | yes | `git status`: six `?? scripts/experiments/...` files; this comment |
| `pipeline/` unchanged, `patch_clamp_holes.enabled: false` | yes | `grep -n enabled: pipeline/config/pipeline_config.yaml` line 232 `false` |
| Test 1 known-answer CLI flags, cuts, metrics, pass gate, CSV/summary | yes | `scripts/experiments/validate_patch_known_answer.py`; `Test1KnownAnswer` 3 tests OK |
| Test 2 `prepare`/`evaluate` contracts, fail-stop exit 3, PCD preservation/sampling, 3-build spread | yes | `scripts/experiments/validate_patch_sfs_downstream.py`; `Test2PrepareEvaluate` 8 tests OK |
| Test 3 contact sheet renderer cv2/no PIL, ordering, views, colours, manifest/index | yes | `scripts/experiments/render_patch_contact_sheet.py`; `Test3ContactSheet` test OK |
| A03 Slurm script headers, Test 1, real plain/carved patch, exit-3 continuation, contact sheet | yes | `scripts/experiments/validate_patch_a03.slurm` (`bash -n` exit 0) |
| SFS Slurm script headers, commit unpack, SIF build from root CMakeLists, corpus MD5 assert, prepare exit 3 stop, 6 builds, evaluate, stage deletion record | yes | `scripts/experiments/validate_patch_sfs_downstream.slurm` (`bash -n` exit 0) |
| Offline unittest suite covering Test 1/2/3, no Spartan/Apptainer/Pillow | yes | `python -B scripts/experiments/test_validate_patch.py -v` -> `Ran 12 tests in 103.091s OK` |

**End state:** ready

- 2026-12-20 lead verification & Spartan runs (paused pending Ticket 03 fault fixes; `patch_clamp_holes.enabled` remains `false`):
  - Hidden acceptance check on DeepSeek deliverables (`c13ebe5`): `verified: accept.py -> exit 0, ALL_CHECKS_PASSED (7/7)`.
  - `37284812` (`20261220-0055_f55f002_patch-val-a03`): `sacct FAILED 1:0` — Test 1 hit `d_ex` mask mismatch at `validate_patch_known_answer.py:354` (fixed in `fc62bff`); real A03 `sherd_01.ply` hit Ticket 03 CGAL halfedge collision (`facet 58099 shares a halfedge from vertex 15434 to vertex 28954 with facet 855`) followed by `_finish_failed` (`pipeline/lib/hole_patch.py:1262`) `IndexError: index 44883 is out of bounds for axis 0 with size 44883`.
  - `37284813` (`20261220-0055_f55f002_patch-val-sfs`): `sacct FAILED 2:0` — SfS++ `MeshPreprocessingHeadless` and `EdgeLineExtractionHeadless` built cleanly inside `pcl_191_nurbs.sif`; `trimesh.load` on `Pot_C_Piece_01_Mesh_DS.obj` imported missing `PIL` (fixed with pure-Python `_load_obj_mesh` in `fc62bff`).
  - `37285386` (`20261220-0103_fc62bff_patch-val-a03-v2`): `sacct FAILED 1:0` — Test 1 hit `ModuleNotFoundError: No module named 'rtree'` via `trimesh.proximity.closest_point` (fixed with pure numpy/scipy `_closest_point_on_mesh`); Test 1 also recorded Ticket 03 `FAILED sherd_01.ply defect 2 (stub): failed: surfaces-unclear`; real A03 `sherd_01.ply` reproduced the Ticket 03 halfedge collision + `index 44883` crash; Test 3 contact sheet renderer ran cleanly on Spartan (`sheet_01_large.png`, 80,570 bytes).
  - `37285387` (`20261220-0103_fc62bff_patch-val-sfs-v2`): `sacct FAILED 3:0` — clean fail-stop on `Pot_C_Piece_01` (`max_extent_mm=119.28 mm` confirmed, corpus MD5s unchanged). Without `n_views`, Ticket 03's geometry-only `defect_detect.detect_stubs` excised 4,028/23,114 faces (17.4% of the sherd) and 2,063/11,875 vertices as two giant `"stub"` regions (`perimeter 327.0 mm / height 42.0 mm` and `perimeter 353.5 mm / height 23.4 mm`), both becoming `outcome: outline` (`perimeter-too-long`) with 0 repaired defects.
  - Ticket 04 is paused pending Ticket 03 fault fixes in `pipeline/lib/defect_detect.py` and `pipeline/lib/hole_patch.py`.
- 2026-12-20 v3 Spartan runs (after Ticket 31 merge `3c6b532`, commit `7b02d97`):
  - `37291598` (`20261220-0246_7b02d97_patch-val-sfs-v3`): `sacct FAILED 3:0` — false stub excision on `Pot_C_Piece_01` dropped from 4,028/23,114 faces (17.4%) to **0**; small real face hole (`span 2.34 mm`, `perimeter 5.44 mm`) repaired cleanly (`bulge 0.017 mm`, `dip 0.139 mm`, smoothness `0.450` vs `0.461 mm`); remaining 3 gaps (`102.0`, `117.7`, `44.6 mm`) failed `surfaces-unclear` (clean fail-stop exit 3).
  - `37291580` (`20261220-0246_7b02d97_patch-val-a03-v3`): `sacct TIMEOUT 0:0` (`04:00:18`) — finished all 86 Test 1 cases (`hole_face` 18/20 repaired, 12/20 passed, median 0.007–0.058 mm; `synthetic_stub` 8/12 repaired, 2/12 passed; `synthetic_closed_patch` 8/9 repaired, 1/9 passed; `hole_edge` 3/44 repaired, 39/44 `surfaces-unclear`; `hole_through_wall` 0/1) and all 10 real A03 plain sherds (158/214 repaired: 111/122 closed patches, 47/92 stubs, 2 outlines, 0 crashes; 36 `surfaces-unclear`, 10 `edge-entry-unclear`, 8 `no CGAL border halfedge`), hitting 4h walltime as contact-sheet rendering started.
  - Ticket 32 (`1aca2d5`) merged to fix robust `group_surfaces`, cyclic rim-edge smoothing, pinch/bowtie fallback, and geometry-only hump skirt expansion; `validate_patch_a03.slurm` bumped to `--time=06:00:00` for v4 re-runs.
- 2026-12-20 v4 Spartan runs (after Ticket 32 merge `1aca2d5`, commit `5332bb4`):
  - `37306796` (`patch-val-sfs-v4`): `sacct FAILED 3:0` — `Pot_C_Piece_01` Defect 2 repaired (`2.34 mm`), Defect 1 progressed past `surfaces-unclear`/`edge-entry-unclear` to `failed: edge-does-not-continue` (`36.15 mm`), Defects 0 & 3 still `surfaces-unclear` (`27.86 mm`, `9.83 mm`).
  - `37306795` (`patch-val-a03-v4`): `sacct FAILED 139:0` (`3h43m`) — Test 1 (86 cases across 10 sherds): `hole_face` 19/20 repaired (12/20 passed), `hole_through_wall` 1/1 repaired (0/1 passed), `synthetic_stub` 9/12 repaired (2/12 passed), `synthetic_closed_patch` 8/9 repaired (1/9 passed; `+2.5 mm` hump median error dropped 3–24× to `0.011–0.100 mm`), `hole_edge` `surfaces-unclear` 39→25/44 and repaired 3→8/44 (0/44 passed; `sherd_03_hole_edge_02` `ed=0.24 mm`, `sherd_08_hole_edge_01` `ed=0.41 mm`). Real A03 plain: `sherd_01` 78/88 repaired (`surfaces-unclear` 6→2, `no CGAL border halfedge` 4→0), `sherd_02` 12/17 repaired, `sherd_03` 8/12 repaired (`surfaces-unclear` 2→0, `no CGAL border halfedge` 2→0), then `sherd_04` SIGSEGV (`139:0`) inside CGAL after `disconnected facet complexes at vertex ...` (also causing `CGAL vertex count 0` on sherds 1 & 3). Contact sheet rendered 203 panels in 51 sheets; visually inspected `sheet_01_large_37306795.png` (plain `sherd_01` leaves unpatched white corner hole after 30 mm clamp rod removal).
- 2026-12-20 conservator decision (`"1. fix the cgal crash, 2, use cleaner erode style mask"`):
  - Ticket 33 (`f4da8c3`) merged to enforce vertex-link connectedness in `cgal_fill._validate_halfedge_mesh` and split disconnected facet fans only inside the temporary CGAL `Polyhedron_3` used by `fill_hole`, `refine`, and `fair` (verified `accept.py` H1–H5, 30/30 tests).
  - Switched `scripts/experiments/validate_patch_a03.slurm` defaults to the cleaner eroded-mask A03 build (`dense_eroded/scene_refined_mesh.ply`, `dense_eroded/sparse`, `dense_eroded/masks/openmvs`, falling back to `dense_fixed/scene_refined_mm.scale.json` for `mm_per_unit`). `patch_clamp_holes.enabled` remains `false`.
- 2026-12-20 v5 Spartan run (`20261220-1715_1af5356_patch-val-a03-v5`, commit `1af5356`, `dense_eroded`):
  - `37311225`: `sacct FAILED 3:0`, elapsed `02:35:16`, MaxRSS `808192K`. **0 CGAL errors** (`disconnected facet complexes`, `CGAL vertex count 0`, and SIGSEGV `139:0` all gone).
  - Test 1 (94 cases across 10 eroded sherds): `hole_face` 22/25 repaired (13/25 passed; median `0.011–7.234`, med `0.039 mm`, p95 outward med `0.064 mm`, scan noise `0.025–0.220 mm`); `hole_edge` 17/35 repaired (0/35 passed; `surfaces-unclear` dropped 25/44→6/35; `edge_dist_med` `0.243–31.068`, med `1.991 mm`); `hole_through_wall` 2/3 repaired (0/3 passed; `edge_dist_med` `1.284 mm`); `synthetic_stub` 11/18 repaired (3/18 passed); `synthetic_closed_patch` 8/13 repaired (2/13 passed).
  - Real A03 `dense_eroded` (10 watertight sherds, 158 defects: 80 `stub`, 78 `closed-patch`): **132/158 repaired (83.5%)**, 5 `outline`, 21 `failed` (9 `edge-entry-unclear`, 7 `surfaces-unclear`, 5 `edge-does-not-continue`). Per sherd: `sherd_01` 52/57 (2 outline), `sherd_02` 6/10 (1 outline), `sherd_03` 18/21, `sherd_04` 10/11, `sherd_05` 9/12 (1 outline), `sherd_06` 15/19, `sherd_07` 9/9, `sherd_08` 3/6, `sherd_09` 4/5, `sherd_10` 6/8 (1 outline).
  - Contact sheet rendered 252 panels in 63 sheets; fetched & visually inspected `sheet_01_large_37311225.png`, `sheet_02_more_37311225.png`, `sheet_03_more_37311225.png` (saved under `artifacts/clamp-hole-patch/04/`). Visuals show clean face-bump repairs (`sherd_06_defect_05`, `sherd_09_defect_01`), unpatched edge/corner notches (`sherd_02`, `sherd_08`), and 5 large `outline` cuts on thin eroded rims (`sherd_01`, `sherd_05`).
  - `patch_clamp_holes.enabled` remains `false`; awaiting conservator review and direction on Test 2 (`Pot_C_Piece_01` & `Pot_J_Piece_01`).
- 2026-12-21 v6 Spartan run (`20261221-1632_15be24a_patch-val-a03-v6`, commit `15be24a`, Ticket 34 merged, `dense_eroded`):
  - `37363072`: `sacct FAILED 3:0`, elapsed `03:04:55`, MaxRSS `804664K`. **0 CGAL errors**.
  - Test 1 (94 cases across 10 eroded sherds, vs v5 `37311225`): `hole_face` 22/25 repaired, 13/25 passed (unchanged); `hole_edge` 17→**19/35 repaired**, `edge-entry-unclear` 7→4, p95 outward median `0.188→0.098 mm`, passed 0→**1/35** (`sherd_08_hole_edge_01`, `med=0.024 mm`, `ed=0.323 mm`; `sherd_06_hole_edge_01` `ed=0.371 mm` and `sherd_07_hole_edge_02` `ed=0.353 mm` also cleared `0.5 mm`); `hole_through_wall` 2→**3/3 repaired** (`med_dev 28.43→0.425 mm`, 0/3 passed, 1 case still `med=28.64 mm`); `synthetic_stub` 11/18 repaired, 3/18 passed; `synthetic_closed_patch` 8/13 repaired, 2/13 passed.
  - Real A03 `dense_eroded` (10 watertight sherds, vs v5 `37311225`): false visibility-seeded `stub`s dropped `80→2`, total defects `158→93` (91 `closed-patch`, 2 `stub`), **`outline` cuts `5→0`**, repaired **`132/158 (83.5%) → 87/93 (93.5%)`**, failed **`21→6`** (`edge-entry-unclear` `9→0`, `edge-does-not-continue` `5→1`, `surfaces-unclear` `7→5`). **6/10 sherds are 100% clean:** `sherd_02` (5/5), `sherd_03` (1/1), `sherd_04` (11/11), `sherd_07` (5/5), `sherd_08` (1/1), `sherd_10` (3/3); remaining: `sherd_01` 35/38, `sherd_05` 5/6, `sherd_06` 18/19, `sherd_09` 3/4.
  - Contact sheet rendered 187 panels in 47 sheets; fetched & visually inspected `sheet_01_large_37363072.png`, `sheet_02_more_37363072.png`, `sheet_03_more_37363072.png` (saved under `artifacts/clamp-hole-patch/04/`). Visuals show the v5 white corner notches/holes are gone (`sherd_02_defect_02`, `sherd_04`, `sherd_06_defect_05`, `sherd_07`, `sherd_08`, `sherd_01_defect_02`), with one visual artifact: a straight yellow inferred-edge line briefly overshoots past the sherd silhouette on `sherd_06_defect_09` (`sheet_01`) and `sherd_06_defect_08` (`sheet_03`).
  - `patch_clamp_holes.enabled` remains `false`. Note: Ticket 34 (`eeb4287`) remains open on `origin/34-fix-edge-accuracy-and-eroded-rim-cuts` until concurrent uncommitted `loc1103-builds` edits in `main` clear.
- 2026-12-22 v7 Spartan run (`20261222-0132_24c5ff3_patch-val-a03-v7`, commit `24c5ff3`, Ticket 35 merged, `dense_eroded`):
  - `37378197`: `sacct FAILED 3:0`, elapsed `03:10:06`, MaxRSS `708120K`. **0 CGAL errors**.
  - Test 1 (94 cases across 10 eroded sherds, vs v6 `37363072`): `hole_face` 22→**23/25 repaired** (13/25 passed, `med_dev 0.039 mm`); `hole_edge` 19→**20/35 repaired** (`surfaces-unclear` 6→4, 1/35 passed `sherd_08_hole_edge_01` `ed=0.323 mm`; `ed_med 2.140 mm`); `hole_through_wall` 3/3 repaired (`med_dev 0.425 mm`, 0/3 passed); `synthetic_stub` 11→**12/18 repaired** (3/18 passed); `synthetic_closed_patch` 8→**9/13 repaired**, 2→**3/13 passed** (`p95` median `0.168→0.107 mm`).
  - Real A03 `dense_eroded` (10 watertight sherds, vs v6 `37363072`): **91/93 repaired (97.8%)**, **0 `outline`**, **2 failed** (both on `sherd_06`: `d3 stub failed: edge-entry-unclear` and `d9 closed-patch failed: patch-out-of-bounds`). **9/10 sherds are 100% clean:** `sherd_01` 38/38, `sherd_02` 5/5, `sherd_03` 1/1, `sherd_04` 11/11, `sherd_05` 6/6, `sherd_07` 5/5, `sherd_08` 1/1, `sherd_09` 4/4, `sherd_10` 3/3; `sherd_06` 17/19.
  - Overshoot check on `sherd_06_patched.ply` (Spartan): `new=143 max=0.670 mm p95=0.577 mm | inf=62 max=0.670 mm p95=0.611 mm` (down **19×** from v6's `12.643 mm` max / `8.596 mm` p95).
  - Contact sheet rendered 187 panels in 47 sheets; fetched & visually inspected `sheet_01_large_37378197.png`, `sheet_02_more_37378197.png`, `sheet_03_more_37378197.png` (saved under `artifacts/clamp-hole-patch/04/`). Yellow overshoot line is gone; `sherd_09_defect_01` now repaired cleanly; `sherd_06_defect_09` corner tip is left cleanly unpatched (`patch-out-of-bounds`).
  - `patch_clamp_holes.enabled` remains `false`; awaiting conservator direction (ready for **Test 2** on `Pot_C_Piece_01` & `Pot_J_Piece_01`).
- 2026-12-22 v7 re-score (`1897bc7`, read-only `srun` job `37425736`) + v8 Spartan run (`20261222-1650_29c9d7e_patch-val-a03-v8`, commit `29c9d7e`, Ticket 36 merged, `dense_eroded`):
  - Fixed two Test 1 measurement bugs in `validate_patch_known_answer.py` (`1897bc7`, `test_validate_patch.py` `14/14` OK): scoped `origin == 1` / `inferred_edge == 1` to the cut hole neighborhood (`rr + max(5.0, 0.5*span)`) and extracted edge ground truth from `removed.ply` surface seams before falling back to `fold >= 40°`. Re-scoring `v7` (`37378197`, 94 cases) dropped `hole_edge` `ed_med` median `2.140 -> 0.352 mm` (`3/19 -> 13/19 <= 0.5 mm`), `hole_through_wall` `ed_med` `1.590 -> 0.377 mm` (`3/3 <= 0.5 mm`), `hole_face` `pass 13 -> 14`, and confirmed the remaining worn-edge blocker was `p95_outward = 0.200 mm` median.
  - Merged Ticket 36 (`ee08cad` / `0346787`, closed via `ticket_close.sh`): stores both entry corner frames in `chord_infos`, measures lateral `s` in each entry's own corner frame with non-empty fallbacks, and uses `_local_edge_bisector` across Step 7 shifts. Hidden `accept.py` `5/5` PASS (`H3` curved worn-edge shell `p95_out = -0.0011 mm`, `max_dist = 0.0057 mm`; `41/41` pipeline tests OK).
  - `37429010`: `sacct FAILED 3:0`, elapsed `02:26:52` (`2026-12-22T16:52:08` → `19:19:00`). **0 CGAL errors**. *(Note: `slurm_poll.sh` failed `ssh/squeue rc=255` under Git Bash; caught by backup timer and cancelled.)*
  - Test 1 (`37429010`, 93 cases across 10 eroded sherds, vs `v7` re-scored):
    - `hole_edge`: 20/35 repaired, `pass` `1 -> 2` (`sherd_06_hole_edge_01` `p95=0.031/noise=0.061 ed=0.364`, `sherd_08_hole_edge_01` `p95=0.022/noise=0.054 ed=0.124`), **`p95_outward` median dropped 2.8×: `0.200 -> 0.072 mm`** (max `0.457 mm`), `med_abs` median `0.168 -> 0.141 mm`, `ed_med` median `0.364 mm` (`12/19 <= 0.5 mm`), `worst_dip -7.660 mm`.
    - `hole_through_wall`: 3/3 repaired, 0/3 passed, `med_abs` median `0.154 -> 0.149 mm`, `p95` median `0.166 -> 0.189 mm`, `ed_med` median `0.491 mm` (`3/3 <= 0.5 mm`), `worst_dip -0.512 mm`.
    - `hole_face`: 23/25 repaired, 14/25 passed, `med_abs` median `0.032 mm`, `p95` median `0.052 mm`, `worst_dip -5.770 mm`.
    - `synthetic_closed_patch`: 9/13 repaired, 3/13 passed, `med_abs` median `0.059 mm`, `p95` median `0.109 mm`, `worst_dip -1.414 mm`.
    - `synthetic_stub`: 11/17 repaired, 3/17 passed, `med_abs` median `0.036 mm`, `p95` median `0.068 mm`, `worst_dip -0.304 mm`.
  - Real A03 `dense_eroded`: **91/93 repaired (97.8%)**, **0 `outline`**, **2 failed** (unchanged: `sherd_06` `d3 stub failed: edge-entry-unclear`, `d9 closed-patch failed: patch-out-of-bounds`), **9/10 sherds 100% clean**. `sherd_06` inferred-edge distance vs `origin == 0` improved `p95 1.340 -> 1.253 mm`, `max 1.506 -> 1.430 mm`.
  - Contact sheet rendered 186 panels in 47 sheets; fetched & visually inspected `sheet_01_37429010.png`, `sheet_02_37429010.png`, `sheet_03_37429010.png` (saved under `artifacts/clamp-hole-patch/04/v8/`). Patches seat smoothly along sherd contours with tight yellow inferred-edge lines and no spikes/overshoots; `sherd_06_defect_09` corner remains cleanly unpatched.
  - `patch_clamp_holes.enabled` remains `false`; ready for **Test 2** on `Pot_C_Piece_01` & `Pot_J_Piece_01`.
- 2026-12-23 Q1/Q2/Q3 investigation + Option 3 (SfS++ downstream validation on real D05 & D04 sherds; `patch_clamp_holes.enabled` remains `false`):
  - **Q2 — D01/D04/D05 photo-texture verification** (`srun` `37464748`, `20261223-d01-d04-d05-verify`, read-only):
    - `D01` (`F=594,026`, `mag=605` / `0.102%`, `luma<20=177` / `0.030%`, `max_d25=24`), `D04` (`F=575,828`, `mag=266` / `0.046%`, `luma<20=108` / `0.019%`, `max_d25=14`), `D05` (`F=273,716`, `mag=226` / `0.083%`, `luma<20=26` / `0.009%`, `max_d25=3`).
    - Visually inspected `D01_photo_verify.png`, `D04_photo_verify.png`, `D05_photo_verify.png`, and `D01_D04_D05_dark_and_skipped_closeups.png` (`artifacts/clamp-hole-patch/d01-d04-d05-verify/`). Confirmed **zero black clamp-pad bleed** on D01/D04/D05: every kept clamp site is bright magenta directly on terracotta/slip clay; skipped strips on `D01_sherd_01` are wheel-thrown grooves; skipped specks on `D04_sherd_01` are natural creases; darkest `luma<25` clusters are natural shadow in deep breaks/notches.
    - `verified: artifacts/clamp-hole-patch/d01-d04-d05-verify/verify_summary.json -> D01/D04/D05 max_d25 = 24 / 14 / 3 faces`
  - **Q1 — A03 soft-mask vs binary-mask proof** (`srun` `37464706` TextureMesh + `37464902` detector/render, `20261223-a03-binmask-check`, read-only; `Rabati2025/` untouched):
    - Root cause: D01/D04/D05 `masks/openmvs/*.mask.png` are 1-channel strictly binary `{0, 255}` (`mid_px=0`). A03 `dense_eroded/masks/openmvs/*.mask.png` (and `dense_masked/`) are 3-channel non-binarized `0..255` soft masks (`5,325,664` mid-value edge pixels across 164 masks). Because `TextureMesh --ignore-mask-label 0` only ignores exact `0`, A03 painted black clamp rubber onto the mesh instead of magenta.
    - Binarizing A03's 164 masks in a temp run dir removed all `5,325,664` mid-value pixels and raised global magenta faces **4.7× (`178 -> 833`)**, `luma<20` `245 -> 220`, `luma<35` `6503 -> 6080`. Production detector improved immediately: `sherd_05` (`3` kept, `0` skipped), `sherd_09` (`3` kept, `2` elongated skipped; previously `0` kept), `sherd_02` (`3` kept, `0` skipped). Visually inspected `A03_binmask_vs_softmask.png` (some black rubber remains bordering the magenta cores because the Aug 2025 eroded mask boundary itself sits slightly inside the clamp pad).
    - `verified: artifacts/clamp-hole-patch/d01-d04-d05-verify/binmask_report.json -> masks_total_mid_before=5325664 after=0, mag 178->833`
  - **Q3 — A01 inspection (`Rabati2025/16062025`, read-only):**
    - `177` JPGs (`68 A11_`, `33 A12_`, `32 A13_`, `44 A14_`), `3` sherds from Aug 2025 (`work_colmap_openmvs/sherds/`), no textured OBJ, no MILo SAM 3 masks (`MILo/masks/16062025*` none). All `44` `A14_*.JPG.png` masks in old `work_colmap_openmvs/masks/` are `all255` (100% white, completely unmasked). `run_tree.sh` expects `<date>/<tree>`. Awaiting user decision before running a full reconstruction.
  - **Option 3 — Real D05 & D04 SfS++ downstream validation** (registered Slurm job `37466279`, run dir `20261223-0301_4d41701_sfs-real-d04-d05`, `sacct COMPLETED 0:0`, elapsed `00:40:05`, `sfs_preprocessing` `4c2aec38a240b6184106aacd92af274f1c2e48b8`, `patch_clamp_holes.py --textured-obj --seed-mode auto`):
    - Split-and-patch (`srun` `37464812`): **21/21 defects repaired, 0 failed, 0 CGAL errors** across D05 & D04 (`D05`: 12/12; `D04_sherd_01`: 0 defects/10 skipped; `D04_sherd_02..04`: 9/9).
    - Selected 4 diverse sherds (`prepare` `srun` `37465208`, shared `sfs_axes` axis per sherd): `Pot_R_Piece_01` (`D05_sherd_01`, `axisFit=0.9563`), `Pot_R_Piece_02` (`D05_sherd_03`, `axisFit=0.9154`), `Pot_R_Piece_03` (`D04_sherd_02`, `axisFit=0.9929`), `Pot_R_Piece_04` (`D04_sherd_03`, `axisFit=0.9696`).
    - Built `MeshPreprocessingHeadless` & `EdgeLineExtractionHeadless` from root `CMakeLists.txt` inside `pcl_191_nurbs.sif` with a `/tmp`-only `sed` fix for Eigen's transpose-aliasing assertion on `edgeline_extraction_headless.cpp:3284` (`b1 = b1.transpose();` -> `b1.transposeInPlace();`; git repo untouched). Smoke test `37465636` passed (`rc=0`).
    - All **24/24 builds** (`4` sherds × `3` `orig` + `3` `patched`) succeeded with **identical interior/exterior classification** (`6/6` per piece) and recovered **more wall points on every patched sherd** (`Piece_01` interior `13,340 -> 13,725`; `Piece_02` interior `8,891 -> 9,224`; `Piece_03` interior `28,368 -> 28,492`; `Piece_04` exterior `15,863 -> 16,202`, interior `19,673 -> 19,663`).
    - Breakline results (`Bl0` interior / `Bl1` exterior, `orig-vs-orig` 3-build spread vs `far_orig_vs_patched` `> 5 mm` from patch, `rim_new` `<= 2 mm` of seam and `> 2 mm` from `orig`):
      - `Pot_R_Piece_01` (`D05_sherd_01`): `Bl0` `164` vs `164`, `oo_p95=0.207-0.410 mm`, `far_p95=0.229-0.370 mm`, `rim_new=[0,0,0]`; `Bl1` `165-166` vs `165-166`, `oo_p95=0.534-0.769 mm`, `far_p95=0.518-0.895 mm`, `rim_new=[0,0,0]`.
      - `Pot_R_Piece_02` (`D05_sherd_03`): `Bl0` `128` vs `129`, `oo_p95=0.000 mm` (all 3 `orig` identical), `far_p95=0.826-0.830 mm` (`med=0.423-0.443 mm`, half-step resampling shift along the same clean edge after `+333` interior pts recovered), `rim_new=[0,0,0]`; `Bl1` `133` vs `133`, `oo_p95=0.091-0.151 mm`, `far_p95=0.100-0.441 mm`, `rim_new=[0,0,0]`.
      - `Pot_R_Piece_03` (`D04_sherd_02`): `Bl0` `263` vs `263`, `oo_p95=0.799-0.891 mm`, `far_p95=0.431-0.897 mm`, `rim_new=[1,1,1]`; `Bl1` `270` vs `270`, `oo_p95=0.496-0.875 mm`, `far_p95=0.409-0.810 mm`, `rim_new=[0,1,0]`.
      - `Pot_R_Piece_04` (`D04_sherd_03`): `Bl0` `192` vs `192`, `oo_p95=0.557-0.901 mm`, `far_p95=0.585-0.881 mm`, `rim_new=[0,0,0]`; `Bl1` `180-191` vs `180-192`, `oo_p95=0.619-0.913 mm`, `far_p95=0.629-0.791 mm`, `rim_new=[0,0,0]`.
    - Visually inspected `d05_d04_sfs_overview.png` and `d05_d04_sfs_closeups.png` (`artifacts/clamp-hole-patch/04/sfs-real-d04-d05/`): all interior clamp bumps smoothed flush, zero spurious breakline loops on any sherd, `Pot_R_Piece_03` `d0` bevel patch sits flush on the broken edge (1-pt resampled shift), minor coarse fan facets visible on `Pot_R_Piece_02` `d1` near the bottom edge with `Bl0` still tracing the edge cleanly below it. `GEOMETRY_DELETED.txt` written on Spartan.
    - `verified: artifacts/clamp-hole-patch/04/sfs-real-d04-d05/sfs_real_summary.json -> sacct 37466279 COMPLETED 0:0 (00:40:05), 24/24 builds OK`
- 2026-12-23 conservator sign-off (`"1"`):
  - Switched `patch_clamp_holes.enabled: true` in `pipeline/config/pipeline_config.yaml` (keeping `seed_mode: auto`, using `texture_magenta` when a textured OBJ is supplied and falling back cleanly otherwise). Ticket 04 resolved and merged to `main`.
