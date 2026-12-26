# 02: Fold in smoke-test findings from M04, N01, and D05

**Answers:** U16

**Type:** research

**Status:** resolved

**Blocked by:** None

## Question

Once the three queued Spartan smoke-test chains finish, record every cross-season edge case, gate outcome, runtime, memory peak, and failure mode that the unified `recon` tool must handle automatically (or surface clearly to the conservator):

- `03072025/M04` (2025 static marker strips beside turntable, `markers_usable: false`, blue plate, never reconstructed before): Slurm jobs `37606215`..`37606219`
- `03072025/N01` (2025 circular marker disc beneath blue plate, `markers_usable: true`): Slurm jobs `37606220`..`37606224`
- `18062026/D05` (2026 light-box rig, grey metal plate, marker disc, joining fragments): Slurm jobs `37606225`..`37606229`

Specifically document:
1. Auto-detection rules validated across 2025 blue plate vs 2026 grey plate, static strips vs turntable marker disc, and top-level vs `<date>/<tree>` capture paths.
2. Any mask, turntable arc-gate, scale-sidecar, magenta-texture, split-sherd, or clamp-hole-patch edge cases (including `sherd_02`-style 1-triangle self-caps or rollback outcomes).
3. Actual per-stage wall times, GPU/CPU/RAM usage, and disk footprints so the tool's Slurm resource defaults and ETA displays match reality.

## Answer

**Outcome:** All three smoke-test captures (`03072025/M04`, `03072025/N01`, `18062026/D05`) plus the clean follow-up rerun (`18062026/D05_tidy20261226`) completed end to end (`COMPLETED 0:0`), producing **24/24 real clay sherds watertight** (`10/10` on `M04`, `10/10` on `N01`, `4/4` on `D05` and `D05-tidy`). No stage needed a hand-edited mesh. The smoke tests surfaced four concrete pipeline bugs—three already fixed in `MILo` (`d1c64b4`, `a35aba8`, `2611ac9`) and one (`is_plate_guess` for grey plates) plus a `run_colmap.py` thread-cap mirror queued for `recon` Stage 3.

Weight: **2** 2025 blue-plate captures (`M04`, `N01`; 10 sherds each), **1** 2026 grey-plate capture (`D05` and its clean `D05_tidy20261226` rerun; 4 sherds), and a **16-frame** SAM 3 prompt sweep across **3** 2026 captures (`D05`/`D01`/`D04`). `M04` and `N01` share the same 2025 studio rig; `D05` is the first full end-to-end 2026 light-box run, so cross-season grey-plate variance across more pots remains to be watched in production.

### 1. Run Summary & Auto-Detection Validation

| Run ID | Capture / plate / markers | Photos | Arc / sparse pts / max gap / max step (jumps >30°) | Scale (`mm/unit`, dense pts, aspect, edge gap, cross) | Components & sherds | Patch & magenta stats (`kept/rep/fail/rb`, `skip_mag`, `dark25`) | Self-caps `<1 mm` | Dup faces (`trimesh`) |
|---|---|---|---|---|---|---|---|---|
| `20261225-1600_7de3fe1_smoke-M04` | `03072025/M04_smoke20261225` (`blue`, static strips, `markers_usable: false`) | 120 | `347.57°` / `56,290` / `12.43°` / `20.05°` (`0`) | `385.08` (`568,582`, `1.446`, `1.09%`; sparse rej `350.44`, `10.98%`; cross `9.42%`) | `11` (`1` plate + `10/10` sherds `wt=True`, `tex_faces=637,993`, `mag=959`) | `patch_rc=3`, `kept=33` (plate `2/1/0/0`; sherds `31/27/4/4`: `sherd_02` id1 `19.89 mm` `edge-not-found`, `sherd_03` id3 `23.62 mm`, `sherd_09` id0 `41.37 mm`, `sherd_11` id0 `13.54 mm` `edge-does-not-continue`), `skip_mag=21`, `dark25=446` | 3 (`sherd_03` `0.76`, `sherd_09` `0.44`, `sherd_10` `0.44 mm`) | `sherd_09`: 1, `sherd_10`: 1 (others 0) |
| `20261225-1600_7de3fe1_smoke-N01` | `03072025/N01_smoke20261225` (`blue`, disc, `markers_usable: true`) | 119 | `350.63°` / `74,591` / `9.37°` / `21.67°` (`0`); board ref `rc=0`: angle med `0.00°`/p90 `0.01°`/worst `0.02°`, pos med `0.3 mm`/worst `1 mm` | `379.54` (`461,577`, `1.444`, `1.20%`; sparse rej `334.74`, `9.31%`; cross `12.54%`); board `388.19` (`uncorr 393.60`, `corr 0.9863`), **plate−board = `-2.229%`** | `11` (`1` plate + `10/10` sherds `wt=True`, `tex_faces=862,452`, `mag=1,276`) | `patch_rc=3`, `kept=38` (plate `2/1/0/0`; sherds `36/35/1/1`: `sherd_08` id1 `24.65 mm` `edge-does-not-continue`), `skip_mag=27`, `dark25=859` | 6 (`sherd_03` `0.64`, `sherd_04` `0.92`, `sherd_06` `0.48`/`0.77`, `sherd_10` `0.66`/`0.31 mm`) | `sherd_03`: 1, `sherd_06`: 1, `sherd_10`: 1 (others 0) |
| `20261225-1600_7de3fe1_smoke-D05` | `18062026/D05_smoke20261225` (`gray`, old `"gray metal plate"` @`0.30`) | 160 | `350.05°` / `84,227` / `9.95°` / `15.81°` (`0`) | `435.34` (`562,514`, `1.439`, `1.53%`; sparse rej `433.55`, `2.34%`; cross `0.41%`) | `7` (plate+disc + `4/4` sherds `wt=True` + **2 stray grey clamp bossheads `sherd_06`/`sherd_07`**, `tex_faces=740,035`, `mag=1,593`) | `patch_rc=3`, `kept=17`, `skip_mag=46`, `dark25=17` (all 4 sherds clean; bossheads safely refused) | 0 | 0 on all 7 |
| `20261226-1700_a35aba8_d05-tidy` | `18062026/D05_tidy20261226` (`gray`, `a35aba8` `"rectangular metal plate"` @`0.50` top-1 + `2611ac9` thread cap) | 160 | `349.48°` / `102,586` / `10.52°` / `16.27°` (`0`) | `437.64` (`504,217`, `1.446`, `1.05%`; sparse rej `427.54`, `3.09%`; cross `2.33%`) | `5` (**1 clean plate + `4/4` sherds `wt=True`, 0 stray clamps**, `tex_faces=528,629`, `mag=345`) | `patch_rc=0`, `kept=13` (plate `sherd_01`: `2/1/0/0`, `wt=False`; 4 sherds: `11/11/0/0`), `skip_mag=15`, `dark25=3` | 0 | 0 on all 5 |

**Raw SAM 3 mask checks** (all passed with `errors=[]`, `total_mid_px=0`, `all0=[]`, `all255=[]`):
- `M04`: `masks_object` `15.87–30.15%` (med `23.24%`), `masks_measure` `1.72–9.22%` (`4.67%`), `masks_sherds` `1.57–3.16%` (`2.26%`).
- `N01`: `masks_object` `16.79–31.88%` (`25.97%`), `masks_measure` `2.99–8.95%` (`5.92%`), `masks_sherds` `2.48–5.37%` (`3.79%`).
- `D05`: `masks_object` `10.04–23.75%` (`15.19%`), `masks_measure` `1.08–9.97%` (`3.75%`), `masks_sherds` `0.96–4.83%` (`1.29%`).
- `D05-tidy` OpenMVS binary mask gate: `160/160`, `mid_px=0`, `1.1–5.88%` (med `2.92%`), `milo_commit=a35aba8`, `errors=[]`.

**`MILo` consolidation landed during smoke testing (superseding Ticket 01's `2320f16` + `seasonal-plates-4a2563a` split):**
Spartan `MILo/repo` is now at **`2611ac9`** on `m7-alt-extractors`:
- **`d1c64b4`** (merged `4a2563a` into `2320f16`): unifies 2025 blue + 2026 grey seasonal plate handling with `SFM_MASK_SET=masks_measure`, `EPIPOLAR_ERROR=4`, strict bent gate; fixes `run_tree.sh --from scale` fallback; updates `check_masks.py` to mask-aware floors (**`0.50%`** for surface/measure masks `masks_measure`/`masks_sherds`/`masks_dial`/`masks/colmap`/`masks/openmvs`, **`2.00%`** for `masks_object`; still hard-fails `0%`, `>99.9%`, non-binary pixels; `test_check_masks.py` 8/8 OK). **`recon` now targets unified `MILo/repo >= 2611ac9` instead of stitching `seasonal-plates-4a2563a`.**
- **`a35aba8`**: replaces `"gray metal plate"` @`0.30` (all instances) with `"rectangular metal plate"` @`0.50` (top-1 instance, `max_n=1`) for `plate=='gray'`. On the 16-frame sweep across `D05`/`D01`/`D04` (job `37643811`), recall rose `13/16 → 14/16` and median score rose `0.611 → 0.803`, eliminating circular turntable disc and clamp bosshead false positives (`14/14` unit tests OK).
- **`2611ac9`**: adds `--FeatureExtraction.num_threads "${SLURM_CPUS_PER_TASK:-8}"` in `slurm/reconstruct_group.slurm` to cap COLMAP CPU Covariant SIFT memory spikes on high-core nodes.

**Auto-detection rules confirmed for `recon`:**
1. **Capture path:** accept both top-level (`<tree>`) and `<date>/<tree>` under read-only `Rabati2025/`; record canonical `capture_rel` and `PR_SPARTAN_TICKET=maintenance/capture-<date>-<tree>` (Ticket 03).
2. **Plate & rig:** `scale_sidecar.plate_for_capture` cleanly routes `03072025/* → blue` and `18062026/* → gray` (`--plate blue|grey|board` overrides). Both static side strips (`M04`, `markers_usable: false`) and turntable discs (`N01`, `markers_usable: true`, `plate−board = -2.229%`) pass the arc gate cleanly (`347.57°–350.63°`, `0` jumps >30°).
3. **Grey-plate SAM 3 prompt:** require `MILo >= a35aba8` (`"rectangular metal plate"` @`0.50` top-1) so bossheads and the round disc are not pulled into `masks_measure`.

### 2. Failures Encountered & Required `recon` Fixes / Handoff Gates

| Job ID | Stage / run | Outcome | Claim / root cause | Fix & `recon` rule |
|---|---|---|---|---|
| `37606226` | `smk-d05-sfm` | `FAILED 1:0` (`3 s`) | **Measurement broken:** `check_masks.py` hardcoded a `2.0%` floor, rejecting valid wide-shot `1.3%` `masks_measure` frames. | Fixed in `MILo` `d1c64b4` (`0.50%` floor for surface/measure masks). Enforce `MILo >= d1c64b4` in `recon doctor`. |
| `37639865` | `smk-d05-mvs2` | `FAILED 1:0` (`18 s`) | **Stage boundary bug:** raw `colmap image_undistorter` passed `*.JPG.png` without stripping `.png`, leaving `0` masks. | **Never invoke raw `image_undistorter` on SAM 3 masks.** Always route through `undistort_masks.sh` (strips `.png`, binarizes, runs mask-aware `check_masks.py`). |
| `37641583` | `smk-d05-mvs3` | `CANCELLED` (`01:14:11`) | **Unnecessary stage:** OpenMVS finished in ~10 min; cancelled during slow COLMAP `patch_match_stereo`. | **Grey plate scales directly from OpenMVS `scene_dense.ply`:** proved on `37642705` (`3m29s`, `0.41%` cross-cloud) and `37644390` (`31s` H100, `2.33%` cross-cloud). Skip COLMAP `patch_match_stereo` in default route. |
| `37644205`, `37644265` | `d05-tidy` `sfm-mvs` | `OUT_OF_MEMORY 0:125` (`67.1 GB` @ `64G`; `125.8 GB` @ `120G`) | **Resource runaway:** uncapped COLMAP CPU Covariant SIFT spawned 64 threads on H100. | Fixed in `MILo` `2611ac9` (`--FeatureExtraction.num_threads`), dropping `37644389` `MaxRSS` to **`20.5 GiB` (`21.5 GB` decimal)**. **Mirror this thread cap in `pottery-photogrammetry/pipeline/bin/run_colmap.py` and `recon`.** |

**Additional edge cases to encode in `recon` Stage 3:**
- **Fix `is_plate_guess` for 2026 grey plates:** `D05_tidy_mesh_summary.json` misclassified the grey plate `sherd_01_comp000` (`mean_bgr=[196.1, 195.0, 189.9]`, `extent_mm=[45.01, 210.97, 156.29]`, `wt=False`) as `is_plate_guess: false, role_guess: "SHERD"` because the heuristic only checked blue colour. Add neutral-grey ~`190×130 mm` open-bottom base-plate detection (keep `role_guess` editable in `qa_review.json` / UI).
- **Duplicate faces & `<1 mm` 1-triangle self-caps:** `M04` had 2 sherds with `1` duplicate face (`sherd_09`, `sherd_10`) and 3 self-caps `<1 mm` (`0.44–0.76 mm`); `N01` had 3 sherds with `1` duplicate face (`sherd_03`, `sherd_06`, `sherd_10`) and 6 self-caps `<1 mm` (`0.31–0.92 mm`); `D05-tidy` had `0` of both. Keep Ticket 03's `duplicate_faces > 0 → WARN/NEEDS_EYE` badge so micro-artifacts are surfaced without blocking clean sherds. All 5 sherd rollbacks (`M04`: 4, `N01`: 1) stayed watertight (`wt=True`).
- **Sparse vs dense scale gap:** `M04`/`N01` show `9.3–11.0%` sparse-vs-dense scale rejection (`9.42%`/`12.54%` cross-cloud), whereas `D05`/`D05-tidy` show `2.3–3.1%` (`0.41%`/`2.33%` cross-cloud). Keep dense `scene_dense.ply` as the primary scale source and record sparse-rejected & cross-cloud percentages in `run_summary.json` for QA transparency.
- **Note on `patch_rc=3`:** `patch_clamp_holes.py` returns exit code `3` when any sherd hole rolls back cleanly (even though all sherds remain watertight, as in `M04`, `N01`, and `D05`). `recon` must treat `rc=0` as `PASS` and `rc=3` as `WARN`/`NEEDS_EYE` (not a fatal stage crash), reserving non-`{0,3}` codes for hard failures.

### 3. Measured Wall Times, `MaxRSS`, Disk Footprints & Tightened Slurm Defaults

| Run | `sam3` | `sfm` | `mvs` | `sfm+mvs` | `scale` | `post` | Total compute |
|---|---|---|---|---|---|---|---|
| `M04` | `37606215` `00:07:18` (`7.3 GiB`) | `37606216` `00:09:38` (`81.2 GiB` uncapped) | `37606217` `00:08:25` (`12.3 GiB`) | — | `37606218` `00:03:39` (`4.8 GiB`) | `37606219` `00:16:50` (`4.2 GiB`) | **45m50s** |
| `N01` | `37606220` `00:07:12` (`7.4 GiB`) | `37606221` `00:10:22` (`81.2 GiB` uncapped) | `37606222` `00:09:10` (`12.2 GiB`) | — | `37606223` `00:01:59` (`4.7 GiB`) | `37606224` `00:17:52` (`4.7 GiB`) | **46m35s** |
| `D05` (retry chain) | `37606225` `00:05:56` (`5.7 GiB`) | `37639864` `00:48:08` (`81.3 GiB` uncapped) | *(combined in retry)* | — | `37642705` `00:03:29` (`4.8 GiB`) | `37642990` `00:13:17` (`5.3 GiB`) | ~81m (incl. ~10m MVS) |
| `D05-tidy` (H100+cascade) | `37644160` `00:03:43` (`5.8 GiB`) | — | — | `37644389` `00:17:59` (**`20.5 GiB` capped**) | `37644390` `00:00:31` (`5.0 GiB`) | `37644391` `00:11:43` (`4.8 GiB`) | **33m56s** |

**Disk footprints (`du -sh`):**
- `runs/<runid>/` (logs, summaries, small QA renders): **`16–30 MB`**
- `MILo/masks/` (3 mask sets + checks): **`35–42 MB`**
- `work_colmap_openmvs/`: **`14 GB`** (`M04`, `N01`), **`18 GB`** (`D05-tidy`), **`44 GB`** (`D05` with aborted COLMAP `patch_match_stereo` depth/normal maps). Enabling `openmvs.cleanup.remove_depth_maps` after scale + mesh verification reclaims most of the `14–18 GB` per run.

**Recommended `recon` Slurm defaults** (tightening walltimes cut `gpu-a100-short` backfill wait by ~14 h during `D05-tidy` iteration):

| Stage | Memory | Walltime | Notes |
|---|---|---|---|
| `sam3` | `32G` | `0:35:00` | Peak observed `7.4 GiB`, `3m43s–7m18s` |
| `sfm` (with `num_threads` cap) | `64G` | `1:30:00` | Peak capped `20.5 GiB`; keep `2×` headroom for larger photo sets |
| `mvs` (OpenMVS only, no COLMAP stereo) | `48G` | `1:00:00` | Peak observed `12.3 GiB`, `8m25s–10m` |
| `sfm+mvs` (combined option) | `64G` | `2:00:00` | `D05-tidy` finished in `17m59s` at `20.5 GiB` |
| `scale` | `32G` | `0:30:00` | Peak observed `5.0 GiB`, `31s–3m39s` |
| `post` (texture + split + patch + QA) | `32G` | `0:45:00` | Peak observed `5.3 GiB`, `11m43s–17m52s` |

## Comments
