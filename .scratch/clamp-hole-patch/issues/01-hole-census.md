# 01: Inventory clamp defects on A03's split sherds: open holes, stubs, closed-over patches

**What to build:** a measured inventory of the clamp defects on A03's split sherds — open
holes, protruding clamp stubs and closed-over clamp patches — with sizes, locations and a
picture of each defect, before any repair code is written. Shows whether real clamp holes
exist in the pipeline meshes, gives ticket 03 the real range of stub sizes and closed-patch
relief to test against, and checks the surface-grouping rule on real rims. Spec decision 1
amended the scope on 2026-12-19 (not just open holes). No pipeline change.

**Answers:** U23

**Blocked by:** None (can start immediately)

**Status:** resolved
**Worker:** opencode-go/deepseek-v4.1-flash


**Budget:** small 3

**Hand-over:** DeepSeek V4.1 Flash on OpenCode Go (`opencode-go/deepseek-v4.1-flash`).

## Input (read-only, on Spartan)

Capture `17062025/A03`, the correct (unbent) solve, two dense runs of the same photographs:

| Route | Mesh | Units |
|---|---|---|
| plain masks | `/data/gpfs/projects/punim2657/Rabati2025/17062025/A03/work_colmap_openmvs/dense_fixed/scene_refined_mesh.ply` | reconstruction units; `scene_refined_mm.scale.json` beside it gives `mm_per_unit` 373.733 (blue base top face 190 x 130 mm, ~1 % precision) |
| eroded masks | `.../A03/work_colmap_openmvs/dense_eroded/scene_refined_mesh.ply` | no scale record of its own |

Never write into either folder. All outputs go to a run directory (below).

## What to do

1. **Probe script** `scripts/experiments/hole_census.py`, run in
   `/data/gpfs/projects/punim2657/MILo/envs/milo` (trimesh 4.6.8, the same pin as
   `pipeline/requirements.txt`, plus PIL for the pictures; check `import scipy, PIL` there first
   and report if either is missing). For each sherd PLY in a folder, with
   `--mm-per-unit <float>` required, write one CSV row per boundary loop:
   - `sherd, loop_id, n_rim_vertices, perimeter_mm, span_mm, largest_empty_circle_mm,
     area_estimate_mm2, flip_frac, near_fold_mm, n_surfaces, group_means_deg, centre_x_mm,
     centre_y_mm, centre_z_mm, is_outline`
   - `span_mm`: largest distance between two rim vertices.
   - `n_surfaces` and `group_means_deg`: the grouping rule of ticket 03 step 3 (k-means on the
     unit normals of the rim and two rings, k = 1-3, members within 45° of their group mean,
     groups merged when their means are within 60°), and the angles between the group means.
   - `largest_empty_circle_mm`: diameter of the largest circle inside the rim polygon after
     projecting the rim onto its least-squares plane (scipy Voronoi of densely resampled rim
     points, keep vertices inside the polygon, largest distance to the rim, times 2).
   - `flip_frac`: share of rim vertices whose vertex normal is more than 90° from the mean rim
     normal.
   - `near_fold_mm`: distance from the nearest rim vertex to the nearest vertex whose steepest
     adjacent dihedral angle exceeds 60° (the definition in `scripts/experiments/render_fold.py`
     `vertex_fold_deg`), excluding fold vertices that are themselves on that rim.
   - `is_outline`: true for the loop with the longest perimeter when the sherd is an open
     surface (its own outline, not a hole).
   - Also write `<sherd>_loops.ply`: the sherd with rim vertices coloured red (outline blue),
     for CloudCompare.
2. **Split each mesh** with the existing `pipeline/bin/split_sherds.py` (default thresholds)
   into the run directory, after scaling a copy to mm. For the eroded run, first check it is in
   the same frame and units as the plain run: their bounding boxes must agree within 1 % on all
   three axes; if they do not, stop and report rather than reuse the factor.
3. **Run on a compute node**, not the login node: one CPU Slurm job, submitted through
   `scripts/remote/pull_and_sbatch.sh`, polled with `C:/PR/scripts/slurm_poll.sh <JOBID>` to a
   final state. Run directory `Photogrammetry/runs/<YYYYMMDD-HHMM>_<git7>_hole-census/`
   (`run.json`, `submit.sbatch`, `logs/`, `out/`).
4. **Renders, written by the same script:** one close-up per hole that is not an outline, and
   one whole-sherd view per sherd with every rim drawn. MILo's `scripts/render_mesh.py` draws
   whole meshes only, so copy its `view()` z-buffer splat (orthographic, shaded by normal; cite
   the source line in a comment) and use it here: for a close-up, keep the vertices within
   3x the hole's largest-empty-circle radius of its centre, look along the rim's mean normal,
   paint rim vertices red and colour the ring vertices by their normal group, and print
   `sherd, loop_id, span_mm, n_surfaces, flip_frac` and a 5 mm scale bar on the image. Light
   the close-ups so the surface reads: the earlier A03 close-ups of small holes came out nearly
   black (`sherd_2_hole_closeups.png`, holes 2 and 3). Fetch the CSVs and PNGs into
   `pottery-photogrammetry/artifacts/clamp-hole-patch/01/`.

## Acceptance

- [x] `hole_census.csv` for both routes in the run's `out/`, and the run id written here.
- [x] A worked check on one hole: perimeter and largest empty circle recomputed independently from
      its rim vertices, written here with the numbers.
- [x] A cross-check against the one earlier measurement: A03 sherd 2's holes 0 and 1 had
      perimeters 100.8 and 60.7 mm and 44 % and 1 % of rim normals opposed (MILo
      `artifacts/A03_metric/_hole_closeup.py`, on the carved route's `sherd_2_clean.ply`). Find
      the same holes here (by position) and give both sets of numbers; they are different
      meshes, so a difference is reported, not fixed. Result in "Carved-route cross-check":
      the first rim reproduces 100.81 mm / 44.39 %; the 60.7 mm / 1 % baseline is not
      reproduced by either current mesh (nearest are 56.97 plain / 69.92 eroded).
- [x] Summary written here, per route: split components, candidate holes (outlines excluded), and how many have 1,
      2 and 3 surfaces, with the span range of each group. No verdict on thresholds; the lead
      reads the renders, checks the grouping by eye, and sets the limits in ticket 03.
- [x] Raw A03 meshes checked before the split's bridge cut: **0 open clamp holes** on the
      ten plain and ten eroded sherds (all watertight; only the base plate has an open
      outline). `split_sherds.py` `break_long_edge_bridges` removed 5,762 plain / 4,593
      eroded faces and made the census loops; the candidate counts are split artifacts.
- [x] Clamp-defect inventory delivered in
      `pottery-photogrammetry/artifacts/clamp-hole-patch/01-lead/`:
      `clamp_stubs_a03.csv` (26 stub clusters, all 10 sherds), `clamp_stubs_contact.png`
      and `clamp_stubs_overview.png`; `clamp_closed_patches_a03.csv` (11 carved-rim
      closed-patch locations on 3 sherds) with `openmvs_clamp_plain_vs_eroded_sherd{1,2,3}.png`.
- [x] Final `sacct` State/ExitCode of every job recorded below.
- [ ] Code tickets: branch merged into main and pushed, no job still running from it,
      worktree removed, branch deleted locally and on GitHub

## Must not change

`pipeline/` (read and call only), anything under `Rabati2025/`, MILo's checkout.

## Comments

- 2026-12-19: The worker returned `ready` with the census script and CPU batch file only.
  The lead corrected the scale-bar framing, made missing outputs fail visibly, and pinned
  registered runs to their recorded commit and named plain-route scale sidecar.
  `verified: check_hole_census.py -> exit 0, two analytic scales, five invalid scales, input
  unchanged`; `bash -n scripts/experiments/hole_census.slurm` exited 0.
  The Spartan sidecar reports 373.733325 mm/unit from the dense reconstruction's blue base.
  This verifies the probe on known geometry, not the A03 census.
- Registered Spartan job `37238010`, run `20261219-0149_d43363c_hole-census`, on commit
  `d43363c`. The registry requires the physical working-area name:
  `Photogrammetry/.scratch/clamp-hole-patch/issues/01-hole-census.md`. The first submission
  attempt (`20261219-0148_d43363c_hole-census`) was refused before reaching Slurm because it
  used the laptop repo name; it has no job ID and no run index row. `verified: sacct -X -j
  37238010 -> COMPLETED 0:0`. The maximum endpoint shift was 0.41% of the plain axis extent
  (x), below the 1% gate.

### A03 read-out — candidate openings, not verified clamp holes

| Route | Split components | Outlines | Other rims | 1 surface (span mm) | 2 surfaces | 3 surfaces | Unresolved |
|---|---:|---:|---:|---|---|---|---|
| Plain | 11 | 2 | 109 | 28 (1.92–6.30) | 7 (2.00–15.72) | 4 (2.17–5.30) | 70 (1.88–32.54) |
| Eroded | 11 | 2 | 92 | 53 (1.28–32.94) | 25 (1.48–13.50) | 2 (9.03–16.38) | 12 (9.23–33.68) |

`verified: check_render_inventory.py -> 22 whole-component views and 201 close-ups,
one for each row not flagged outline; split manifests agree on retained component counts.`
Pictures: `pottery-photogrammetry/artifacts/clamp-hole-patch/01/{plain,eroded}_sherds.png`
and `{plain,eroded}_largest_openings.png`. The plate is visibly still present in component
01 on both routes (13 plain and 5 eroded candidate rims). Some large red loops follow
reconstruction remnants that stick out beyond the sherd; the plain view of component 03,
loop 1 is an example. The default split removes faces at long edges; input face counts
minus the sums over **all** components in `split/manifest.json` are 5,762 plain and
4,593 eroded. This shows some input faces were removed before the census, not which
particular rims were created by that operation. The outline and grouping rules cannot on
their own select real clamp holes or identify clean clay for a trim. No patch dimensions or
trim width are adopted from the raw totals.

**Worked rim check:** on eroded component 03 loop 0, the 81 rim edges sum to 69.920745 mm
around. An independent 0.025 mm grid search inside the best-fit projection finds an
8.9330 mm circle diameter, versus 8.9409 mm in the CSV (difference 0.0079 mm). The first
spot-check allocation, `37238198` (`FAILED 1:0`), could not recover the census rim
with a greedy boundary walk at junctions. The second, `37238232` (`COMPLETED 0:0`),
used the census's ordered rim but independently recomputed both measures.
`verified: keep/rim_spot_v2.txt -> 81, 69.9207448685, 8.9330123953, 8.94090289`.

**Carved-route cross-check:** in the named archived sherd 2 PLY, the first two rims by
vertex count reproduce 100.81 mm / 44.39% opposed and 50.67 mm / 11.34% opposed.
The second does not reproduce the ticket's 60.7 mm / 1% baseline; neither of the other
two rims matches it. Both carved centres point to component `sherd_03_comp002` in the
new routes. Around the first centre, the plain route has several rims (the nearest is
6.86 mm away, 19.31 mm perimeter / 0%; the large visibly irregular rim is 12.03 mm away,
79.81 mm / 24.64%). The eroded route also has multiple rims there (the nearest is 4.57 mm
away, 9.20 mm / 0%; another is 4.95 mm away, 43.40 mm / 0%). This does not establish a
one-to-one match. Around the second *recomputed* centre the nearest plain rim is 2.57 mm
away, 56.97 mm / 4.08% (loop 2); the nearest eroded rim is 2.40 mm away, 69.92 mm / 0%
(loop 0). Both are unresolved by the grouping rule. Do not equate either to the quoted
60.7 mm reference.

**Raw input check and batch search (2026-12-19).** The censused meshes are the output
of `split_sherds.py` after its `break_long_edge_bridges` step (drops faces on edges above
the 99.5th percentile). Checked the raw inputs before that step:

- `A03 dense_fixed/scene_refined_mesh.ply` (373.733325 mm/unit): 16 components, 11 with
  >=500 vertices. All ten sherds are watertight with 0 boundary loops; only the base
  plate has one open outline loop (perimeter 648.3 mm, span 229.7 mm). Applying
  `break_long_edge_bridges(quantile=0.995)` to that raw mesh makes all 11 large
  components non-watertight; the census's 111 loops (109 non-outline + 2 outlines) are
  split artifacts, not clamp holes. The split removed 5,762 faces before the census.
- `A03 dense_eroded` raw: same ten watertight sherds (0 loops) and one open plate outline.
- The masking step the conservator remembered is real: MILo
  `slurm/dense_from_model.slurm` commit `d0a440a` (2026-08-17) masks the dense surface to
  `masks_measure` (sherds + blue base, clamps/rod/dial dropped). Verified by IoU against
  `masks_measure`: A03 `dense_fixed` (padded) and `dense_eroded`, A04 `dense_masked`, and
  N01 `dense_incremental` all used it (`scene_refined_mesh_mm.scale.json` says "surface
  masked to sherds+base"). `masks_user` for A04/N01 is that same set; A02's
  `dense_masked` has no mask dir and is one fused 624 mm component.
- None of those masked OpenMVS surfaces has open clamp holes: A04 `dense_masked` (10
  sherds watertight, plate outline 648.4 mm) and N01 `scene_refined_mesh_mm` / chosen
  `dense_test_scaled46_fuse5_mm` (10 sherds watertight, plate outline 656-669 mm) close
  the clamp area over exactly like A03. Switching capture does not give open holes.
- The only batch with actual open clamp holes is the A03 MILo carved route
  (`silhouette_filter.py` / `carve_milo.slurm`, run only on A03_nomask with
  `A03_dilated/masks_sherds`): `A03_metric/clean/sherd_{1,2,3}_clean.ply` hold the 11
  openings on 3 sherds already recorded in the glossary; A04's local carved artifact has
  holes too but is the worst capture and mixes two photo series; A02's carved artifact is
  only the one SH6 sherd, not a batch.

**OpenMVS surface check (2026-12-19).** The sherd face itself is smooth: local 3 mm
plane-fit RMS median **0.13 mm** (p90 0.33) on plain `openmvs_refined_mm.ply` and **0.12**
(p90 0.29) on eroded. But the plain mesh is not clean: **6,415 of 204,884 vertices (3.13%)**
sit more than 2 mm from the eroded surface, in **26 clusters** (>=20 vertices) across the
ten sherds; per-sherd largest protrusion is 13.1-35.3 mm. On the 11 carved clamp rims the
plain surface inside the rim stands from a quadratic fitted to its surrounding ring by a
median **-2.95 to +12.55 mm** (patch RMS 0.07-13.61 mm; extreme residuals -14.5 and
+16.3 mm on sherd 3 hole 0) — real protruding stubs/ridges, not a flat patch. The eroded
mesh is spike-free: its closed clamp patches are smooth and near the surrounding quadric
(median residual -0.28 to +1.50 mm), though a few edge-wrapping rims spread to -2.44..+1.87
mm; random open-face patches give median RMS 0.36-0.78 mm. So plain needs stub removal and
patch work; eroded needs no stub cut but still invents a gentle closed-over patch and
already loses 0.6-0.9 mm of break edge by construction. Pictures:
`pottery-photogrammetry/artifacts/clamp-hole-patch/01-lead/openmvs_clamp_plain_vs_eroded_sherd{1,2,3}.png`
(plain left of each pair, eroded right; red = carved clamp rim).

### Clamp-defect inventory (2026-12-19) — ticket 01 result

The census's open rims on the pipeline split sherds are the split's own long-edge cuts,
not clamp holes; the raw masked meshes are closed over. Under spec decision 1 the inventory
covers stubs and closed-over patches too.

- **Open holes:** none on raw A03 OpenMVS plain or eroded — all ten sherds watertight in
  each; only the base plate has one outline loop. The carved MILo route remains the only
  place with real openings: 11 on 3 clean sherds (already listed above).
- **Stubs (all ten sherds):** 26 clusters (>=20 vertices more than 2 mm from the eroded
  mesh); 6,358 vertices in those clusters, 6,415 / 204,884 plain vertices >2 mm total
  (3.13%). Per-sherd largest protrusion 13.1–35.3 mm; overall 35.3 mm on sherd 7
  (`sherd_08_comp007`). Full per-cluster rows in `clamp_stubs_a03.csv`; every cluster
  rendered in `clamp_stubs_contact.png`; whole-sherd locations in
  `clamp_stubs_overview.png`.

  | sherd (split id) | stub clusters | cluster vertices | max protrusion mm |
  |---|---:|---:|---:|
  | 1 `sherd_02_comp001` | 2 | 981 | 29.96 |
  | 2 `sherd_03_comp002` | 3 | 978 | 26.45 |
  | 3 `sherd_04_comp003` | 2 | 742 | 26.59 |
  | 4 `sherd_05_comp004` | 3 | 559 | 13.15 |
  | 5 `sherd_06_comp005` | 3 | 686 | 16.93 |
  | 6 `sherd_07_comp006` | 3 | 594 | 13.14 |
  | 7 `sherd_08_comp007` | 2 | 718 | 35.30 |
  | 8 `sherd_09_comp008` | 2 | 427 | 13.85 |
  | 9 `sherd_10_comp009` | 4 | 416 | 15.12 |
  | 10 `sherd_11_comp010` | 2 | 257 | 13.06 |

- **Closed-over clamp patches:** measured at the 11 carved-rim clamp locations on sherds
  1–3 (the only independently located clamp boundaries). On plain, the surface inside
  each rim departs from the quadratic fitted to its surrounding ring by a median
  **-2.95 to +12.55 mm** (patch RMS 0.07–13.61 mm; extremes **-14.5 / +16.3 mm** on sherd
  3 patch 0). On eroded, the closed patch is smooth and close to the surrounding face:
  median **-0.28 to +1.50 mm**; ordinary face rims ring RMS 0.20–0.66 mm, and the two
  edge-wrapping rims spread to about **-2.44 / +1.87 mm** (p05/p95); random open-face
  patches give median RMS 0.36–0.78 mm. Per-patch rows in
  `clamp_closed_patches_a03.csv`; pictures `openmvs_clamp_plain_vs_eroded_sherd{1,2,3}.png`
  (plain left vs eroded right, red = carved rim). The other seven sherds have stubs but no
  independent carved boundary, so their hidden clamp footprints still need ticket 03's
  detector (spec default "Finding stubs and closed-over clamp patches").
- `verified: inventory_clamp_defects.py -> clamp_stubs_a03.csv 26 rows across 10 sherds,
  clamp_closed_patches_a03.csv 11 rows; both PNGs read back`. Branch `01-hole-census`
  contains the census probe and these records; ticket 03's range for tests is the stub
  table plus the 11 closed-patch relief rows.
