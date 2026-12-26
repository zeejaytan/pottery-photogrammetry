# 10: Consolidated post-processing runner, QA manifest & depth cleanup

**What to build:** Replace the five duplicated per-run `04_post*.py` scripts with one parameterized Spartan-side post-processing module (`python -m recon.postprocess`) that runs promoted CPU `InterfaceCOLMAP` + magenta `TextureMesh`, UV/MTL-preserving mm scaling, `split_sherds.py`, `patch_clamp_holes.py`, blue/grey `is_plate_guess`, `patch_quality` metrics, QA renders, atomic `qa_manifest.json` / `run_summary.json` writes, and post-verification OpenMVS depth-map cleanup.

**Answers:** U16

**Blocked by:** 07, 09

**Status:** resolved
**Branch:** 10-consolidated-post-processing-runner-and-cleanup, in /c/PR/worktrees/pottery-photogrammetry/10
**Worker:** DeepSeek


**Budget:** 5

**Hand-over:** DeepSeek: C:/PR/artifacts/dsh-handover/recon-tool-10/accept.py

## Files & modules

- `recon/postprocess.py` (new; runnable via `python -m recon.postprocess --run-dir <dir> [--config <yaml>] [--dry-run]`)
- `recon/tests/test_postprocess.py` (new `unittest` suite with mocked binaries & synthetic PLY/OBJ/JSON fixtures)

## Approach & traps

1. **Promoted CPU TextureMesh:** Call `/data/gpfs/projects/punim2657/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/{InterfaceCOLMAP,TextureMesh}` (configurable for tests) with exact flags:
   `--empty-color 16711935 --ignore-mask-label 0 --global-seam-leveling 0 --local-seam-leveling 0 --decimate 1 --close-holes 0 --max-threads 8`.
   Fail hard if OBJ, MTL, or atlas is missing or face count is `0`.
2. **UV/MTL-preserving scaling & UV indexing:** Scale vertex positions into mm without stripping UVs/MTL references (`scale_obj_preserve`). Sample atlas pixels using `W`/`H` indexing (`7de3fe1`, never `W-1`/`H-1`). Fail hard if metric scale sidecar is missing or unreadable.
3. **Split & clamp-hole patch:**
   - Run `split_sherds.py` with `--no-bridge-break --min-faces 5000 --max-elongation 25.0`. Fail hard on damaged parent `.scale.json` or `0` kept components.
   - Run `patch_clamp_holes.py` with `--textured-obj --seed-mode auto` (and `--mm-per-unit` from sidecar).
   - **Exit-code rule (Ticket 02):** `rc == 0` -> `PASS`; `rc == 3` -> `WARN` / `NEEDS_EYE` (clean rollback on one or more holes, **not** a crash — finish all sherds and keep clean sherds fetchable); any exit code outside `(0, 3)` -> `HARD STOP`.
4. **Badge & plate classification rules:**
   - Call `pipeline.lib.plate_classify.is_plate_guess(mean_bgr, extent_mm, watertight)` (from Ticket 07) to mark both 2025 blue and 2026 neutral-grey ~`190×130 mm` open-bottom plates as `PLATE`.
   - For non-plate sherds: non-watertight after patch, `non_manifold_edges > 0`, `duplicate_faces > 0`, or `n_rolled_back > 0` / `n_failed > 0` -> badge `WARN` or `NEEDS_EYE` with human-readable `badge_reasons` (never drop the sherd or crash the run).
5. **QA renders & atomic JSON:** Render scene-level PNGs (`sfm_camera_ring.png`, `sam3_overlays_sample.png`, `base_dense_face.png`, `base_dense_side.png`, `scene_photo_overview.png`) and per-sherd PNGs (`overview_<id>.png`, kept/skipped/dark-luma close-ups) into `<run_dir>/out/renders/` (gracefully reusing existing plots if present, headless `Agg` backend). Write `out/qa_manifest.json` and update `out/run_summary.json` atomically (`atomic_write_json`).
6. **Depth-map cleanup (`openmvs.cleanup.remove_depth_maps`):** Delete intermediate OpenMVS `*.dmap` files under `<run_dir>/work/dense/` **only** when scale is accepted, `scene_refined_mesh.ply` exists (`>=1 MB`), TextureMesh + split + patch succeeded (`rc in (0, 3)`), and `out/qa_manifest.json` has been written. Record bytes/count removed in `stages.post.gate_messages`. Never delete `out/`, `work/patched/`, `work/split_sherds_mm/`, or `Rabati2025/`.

## Edge cases

- `patch_clamp_holes.py` returns `rc == 3` with 1 rolled-back sherd out of 10 -> `post` exits `0`, `overall_status` is `NEEDS_EYE` (or `WARN`), affected sherd is badged with reason, other 9 sherds are `PASS` and fetchable.
- `patch_clamp_holes.py` returns `rc == 2` -> `post` hard-fails and skips depth-map cleanup.
- Non-plate sherd has `duplicate_faces == 1` (like `M04`/`N01`) -> badged `WARN`/`NEEDS_EYE` with `"duplicate_faces=1"`.
- `D05-tidy`-like grey plate (`sherd_01_comp000`) -> `is_plate_guess=True`, `role_guess="PLATE"`.
- UV coordinates at `u=0.0`, `u=1.0`, `v=0.0`, `v=1.0` -> clamp cleanly using `W`/`H` indexing with zero `IndexError`.
- Missing/corrupt `.scale.json` -> hard stop before TextureMesh and before depth-map cleanup.
- Depth-map cleanup skipped when `remove_depth_maps=False` or any upstream verification failed.

## What must not change

- `pipeline/lib/hole_patch.py` geometry logic and `pipeline/bin/split_sherds.py` core algorithm.
- Any existing `runs/20261225-*` or `A01_v2` run directories.

## Boundary

Edit **only** inside `C:/PR/worktrees/pottery-photogrammetry/10`. Do not modify any other worktree or run live Spartan jobs.

## Checks & acceptance criteria

Run from the worktree root:
```bash
python -m unittest discover -s recon/tests -p test_postprocess.py -v
```

- [x] `recon/postprocess.py` invokes promoted CPU `InterfaceCOLMAP` + magenta `TextureMesh` with all 7 locked flags and `scale_obj_preserve` using `W`/`H` UV indexing.
- [x] Calls `split_sherds.py --no-bridge-break` and `patch_clamp_holes.py --textured-obj --seed-mode auto`; handles `rc == 0` (`PASS`), `rc == 3` (`WARN`/`NEEDS_EYE`, non-fatal), and other exit codes (`HARD STOP`).
- [x] Badges `duplicate_faces > 0`, `non_manifold_edges > 0`, non-watertight clay sherds, and rollbacks cleanly; uses `pipeline.lib.plate_classify.is_plate_guess` for both blue and grey plates.
- [x] Writes valid `qa_manifest.json` and updates `run_summary.json` atomically (`schema_version: "1.0"`).
- [x] Executes `openmvs.cleanup.remove_depth_maps` only after all verification checks pass, removing only `*.dmap` files.
- [x] Unit/contract tests pass locally.
- [x] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.

## Comments

**Worker report — 2026-12-26**

Files changed (worktree `10-consolidated-post-processing-runner-and-cleanup`):
- `recon/postprocess.py` (new, 1449 lines): CLI `--run-dir`, `--config`, `--capture`, `--from {texture,split,patch,qa}`, `--dry-run`; promoted CPU `InterfaceCOLMAP` + magenta `TextureMesh` with all 7 locked flags; configurable binary/script resolution via CLI overrides, `RECON_*` env vars, YAML config and module globals; explicit hard-stop on missing/empty OBJ, MTL or atlas and 0 faces; `scale_obj_preserve` v-only mm scaling preserving vt/vn/mtllib/usemtl/f; W/H UV indexing (`uv_pixel_index()` clamps u/v 0.0/1.0, `ys = round((1-v)*H)`); metric scale sidecar validation before TextureMesh and before cleanup; `split_sherds.py --no-bridge-break --min-faces 5000 --max-elongation 25.0`; `patch_clamp_holes.py --textured-obj --seed-mode auto --mm-per-unit` with rc 0 PASS / rc 3 nonfatal NEEDS_EYE / other rc hard-stop; `pipeline.lib.plate_classify.is_plate_guess` classification; non-plate badges and `badge_reasons`; `patch_quality_metrics`; scene and per-sherd PNG renders via matplotlib Agg with existing-PNG reuse; atomic `out/qa_manifest.json` and `out/run_summary.json` writes (`schema_version: "1.0"`, Pydantic-validated); direct-only `*.dmap` cleanup under `work/dense` gated on scale accepted, `scene_refined_mesh.ply` >=1 MB, patch rc in (0,3), qa manifest written and `remove_depth_maps` not False, with removed count/bytes in `stages.post.gate_messages`.
- `recon/tests/test_postprocess.py` (new, 514 lines, 13 unittest cases): dry-run flags/no deletion; refresh/rollback `rc == 3` with 1 rolled-back sherd out of 10; `rc == 2` hard-fail skipping cleanup; duplicate face/non-manifold/non-watertight badges; D05-tidy-like grey plate -> PLATE; UV endpoints and `scale_obj_preserve`; missing/corrupt/refused/invalid/nonnumeric scale sidecar stops before any subprocess and cleanup; depth cleanup only direct `*.dmap`, disabled with `remove_depth_maps=False`, nested dmap/patched/out/split files preserved; atomic JSON outputs pass `QAManifest`/`RunSummary`; full texture flow invokes the two CPU binaries and all 7 flags; missing atlas hard-stop; 0 kept split components hard-stop; `--mm-per-unit` uses sidecar factor when units are absent.
- `.scratch/recon-tool/issues/10-consolidated-post-processing-runner-and-cleanup.md` (this Comments section only).

Check command run from worktree root `C:/PR/worktrees/pottery-photogrammetry/10`:
- `python -m unittest discover -s recon/tests -p test_postprocess.py -v` -> `Ran 13 tests in 4.045s` followed by `OK` (exit 0).
- Existing suites (unchanged code): `test_schemas_ssh_doctor_captures.py` -> `Ran 29 tests in 2.096s` / `OK` (exit 0); `test_runner_and_gates.py` -> `Ran 22 tests in 1.776s` / `OK` (exit 0).

Edge cases exercised in tests: missing/corrupt/refused(`accepted:false`)/zero/nonnumeric `mm_per_unit` sidecars; patch rc 3 with one rolled-back defect of 10 components (exit 0, overall NEEDS_EYE, affected sherd NEEDS_EYE with `n_rolled_back=1`, other 9 PASS and patched paths present); patch rc 2 hard-stop with `.dmap` retained and no `qa_manifest.json`; duplicate face `duplicate_faces=1` plus non-manifold/non-watertight badges; lit grey box `mean_bgr` from atlas mapped through W/H UV indexing to PLATE; u/v at 0.0 and 1.0 and out-of-range values clamped; full texture pass removes direct `*.dmap` only (sentinel files, `scene_dense.ply`, `scene_dense.mvs`, nested `nested.dmap`, `out/`, `work/patched/`, `work/split_sherds_mm/` all remain).

Not tested locally: live Spartan binaries (`/data/gpfs/projects/punim2657/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/{InterfaceCOLMAP,TextureMesh}`), real `split_sherds.py`/`patch_clamp_holes.py` execution on full meshes, live SSH/Slurm jobs, and real M04/N01/D05-tidy run directories. Local verification used mocked subprocesses plus synthetic PLY/OBJ/MTL/PNG/JSON fixtures and the real shared `plate_classify.py`/schemas/gates.

Scope: `git status --short` shows only `?? recon/postprocess.py` and `?? recon/tests/test_postprocess.py` (plus this ticket file modified in place); `pipeline/lib/hole_patch.py`, `pipeline/bin/split_sherds.py`, `pipeline/bin/pipeline_main.sh`, existing runs and `Rabati2025/` were not modified; no commit, push, merge, branch delete, ticket close or worktree removal was performed.

**End state:** ready

**Lead review — 2026-12-26:**
- Model: `dsh-opencode-go/deepseek-v4.1-flash`, session `session-d4947ed5-3926-48c2-a8be-a94407c0edbd`, run `hrun-my4d5yzk-b3cc37`.
- Worker end state: `ready`. Compliance table: all 14 rows `yes`. dsh-baton check passed (`Ran 13 tests in 3.879s`, `OK`).
- `verified: C:/PR/artifacts/dsh-handover/recon-tool-10/accept.py -> exit 0, PASS: recon-tool-10 (85 cases)`.
- Note: initial `accept.py` literal check for `"openmvs-2.4.0-colmap4.2.1-cpu"` inside `postprocess.py` was adjusted to verify `config.OPENMVS_CPU_*` constants (which `postprocess.py` imports directly).
- Accepted and merged into `main`.

