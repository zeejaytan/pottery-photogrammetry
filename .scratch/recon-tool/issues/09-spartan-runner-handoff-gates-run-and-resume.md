# 09: Spartan runner, U16 handoff gates, recon run (--dry-run) & recon resume

**What to build:** Single Spartan-side runner and U16 handoff-gate module wired to `recon run <capture>` and `recon resume <run_id> --from <stage>`. Supports zero-flag defaults, `--dry-run`, `--json`, and all `--advanced` overrides, emits self-contained non-destructive `Photogrammetry/runs/<YYYYMMDD-HHMM>_<git7>_<tag>/` scripts calling `new_run.sh`, enforces every Ticket 02/03/06 handoff gate, and passes Seam 1 `--dry-run` parity tests.

**Answers:** U16

**Blocked by:** 07, 08

**Status:** resolved
**Branch:** 09-spartan-runner-handoff-gates-run-and-resume, in /c/PR/worktrees/pottery-photogrammetry/09
**Worker:** DeepSeek


**Budget:** 8

**Hand-over:** DeepSeek: C:/PR/artifacts/dsh-handover/recon-tool-09/accept.py

## Files & modules

- `recon/gates.py` (all U16 pre-stage & post-stage handoff checks returning structured `(status, messages)`)
- `recon/slurm.py` (tightened Slurm resource table & sbatch script builder)
- `recon/runner.py` (run plan builder, `new_run.sh` command generator, `PR_SPARTAN_TICKET` mapping, dry-run/submit/resume orchestration)
- `recon/cli.py` (register `run` and `resume` verbs and global `--dry-run`, `--json`, `--verbose`)
- `recon/tests/test_runner_and_gates.py` (new Seam 1 `unittest` suite)

## Approach & traps

1. **Reconciled default route (all 17 switches + Ticket 02 fixes):**
   - `SFM_MASK_SET=masks_measure`, `EPIPOLAR_ERROR=4` (incremental), strict turntable bent gate (`ALLOW_BENT=0` unless `--allow-bent`), `--FeatureExtraction.num_threads` capped to `${SLURM_CPUS_PER_TASK:-8}`, `HF_HUB_OFFLINE=1`, `HF_HUB_CACHE=$MILO/hf_cache/hub`.
   - Always route masks through `undistort_masks.sh` (**never** pass raw `*.JPG.png` to `colmap image_undistorter`).
   - OpenMVS `crop_to_roi=0`, `decimate=1`; **skip COLMAP `patch_match_stereo`** in the default route (grey-plate scales directly from OpenMVS `scene_dense.ply`).
   - Target unified `MILo/repo >= 2611ac9` (never `seasonal-plates-4a2563a`).
   - `post` stage invokes `python -m recon.postprocess` (implemented in Ticket 10).
2. **Tightened Slurm defaults (`recon/slurm.py`):**
   - `sam3`: `32G / 0:35:00`
   - Default combined `sfm_mvs`: `64G / 2:00:00` (avoids queuing twice for a GPU)
   - Standalone `sfm` (resume): `64G / 1:30:00`
   - Standalone `mvs` (`resume --from mvs`, OpenMVS only): `48G / 1:00:00`
   - `scale`: `32G / 0:30:00`
   - `post`: `32G / 0:45:00`
   - Optional `--with-colmap-mesh` and `--with-milo` append optional stage jobs only when requested.
3. **Non-destructive layout & `spartan_closeout.py` compatibility:**
   - Capture dir `/data/gpfs/projects/punim2657/Rabati2025/<capture>/` is strictly read-only (never create hardlinks or outputs inside it).
   - Run dir `Photogrammetry/runs/<YYYYMMDD-HHMM>_<git7>_<tag>/{run.json,submit.sbatch,scripts/,logs/,work/,out/,keep/}`.
   - Always route submit through `new_run.sh` (Hard Rule 4 `95%` inode stop) exporting `PR_SPARTAN_RUN=<RUN_DIR>` and `PR_SPARTAN_TICKET=maintenance/capture-<date>-<tree>` (recording `"capture_ticket": "capture/<date>-<tree>"` in `run_summary.json`). For top-level `<tree>`, normalize slug cleanly as `maintenance/capture-<tree>`. If `--ticket <path>` is passed explicitly, pass it verbatim.
4. **U16 gates (`recon/gates.py`):**
   - Inode quota: `>=80%` `WARN`, `>=95%` `HARD STOP`.
   - Photo input: missing dir or `<10` JPGs `HARD STOP`; `10..19` JPGs `WARN`.
   - Raw SAM 3 masks (`d1c64b4`): `count != N`, bad shape/dtype, `mid_px > 0`, any `all-0` or `all-255` frame, median coverage `<0.50%` for surface/measure masks (`masks_measure`, `masks_sherds`, `masks_dial`, `masks/colmap`, `masks/openmvs`) or `<2.00%` for `masks_object`, or `>99.9%`, or median best score `<0.6` -> `HARD STOP`.
   - SfM + turntable arc gate: `<50%` registered, `0` verified pairs, `0` 3D points, board ref mismatch, or `COLLAPSED`/`BENT` -> `HARD STOP` (`--allow-bent` overrides arc/bent only).
   - Undistorted OpenMVS masks: `count != N_undist`, dim mismatch, non-uint8/non-2D, `mid_px > 0`, any `all-0`/`all-255` -> `HARD STOP`.
   - OpenMVS refined mesh: missing or `<1 MB` -> `HARD STOP`.
   - Metric scale: refused or missing/unreadable `.scale.json` -> `HARD STOP`.
5. **CLI flags:** `recon run <capture>` accepts `--plate auto|blue|gray|board`, `--tag <slug>`, `--from masks|sfm|mvs|scale|texture|split|patch|qa`, `--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--ticket <path>`, `--epipolar-error <px>`, `--allow-bent`, `--dry-run`, `--json`, `--verbose`. `recon resume <run_id> --from <stage>` builds the sub-plan from `<stage>` onward using existing `work/` artefacts without overwriting prior `out/` records (archives or timestamps superseded records cleanly).

## Edge cases

- `18062026/D05` auto-detects `plate="gray"`, skips COLMAP `patch_match_stereo`, emits `PR_SPARTAN_TICKET=maintenance/capture-18062026-D05` and `"capture_ticket": "capture/18062026-D05"`.
- `03072025/N01` auto-detects `plate="blue"` and keeps board ref check enabled.
- Top-level `A01` normalizes without double dashes or trailing slashes.
- `recon run 16062025/A01 --dry-run` makes zero submission calls and returns exact `new_run.sh` + Slurm chain + resource table + inode quota.
- `recon resume <run_id> --from mvs` emits standalone `mvs` at `48G / 1:00:00` (not combined `sfm_mvs`).
- `masks_measure` with median `1.29%` (like `D05`) PASSES (`>=0.50%`), while `masks_object` with median `1.29%` HARD STOPS (`<2.00%`).
- Generated `sbatch` scripts never contain raw `colmap image_undistorter` mask flags without `undistort_masks.sh`, and never invoke `seasonal-plates-4a2563a`.

## What must not change

- `Rabati2025/` stays strictly read-only.
- `pipeline/bin/pipeline_main.sh`, `C:/PR/MILo/scripts/run_tree.sh`, and `C:/PR/scripts/spartan_closeout.py` remain untouched.

## Boundary

Edit **only** inside `C:/PR/worktrees/pottery-photogrammetry/09`. Do not submit live Spartan jobs.

## Checks & acceptance criteria

Run from the worktree root:
```bash
python -m unittest discover -s recon/tests -p test_runner_and_gates.py -v
python -m unittest discover -s recon/tests -p test_schemas_ssh_doctor_captures.py -v
```

- [x] `recon run --dry-run [--json]` produces valid `RunPlan` + `run_summary.json` (`schema_version: "1.0"`) for 2025 blue, 2026 grey, top-level `<tree>`, and `--advanced` combinations (`--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--plate`, `--allow-bent`, `--ticket`).
- [x] Generated Slurm scripts enforce all 17 reconciled switches, `--FeatureExtraction.num_threads`, `undistort_masks.sh`, skip COLMAP `patch_match_stereo`, use tightened resource defaults, and route through `new_run.sh` with `PR_SPARTAN_TICKET=maintenance/capture-...`.
- [x] `recon resume <run_id> --from <stage>` emits only downstream stages with standalone `sfm`/`mvs` resources when applicable and preserves prior `out/` records.
- [x] `recon/gates.py` passes `d1c64b4` `0.50%` surface/measure and `2.00%` object floors, hard-stops `mid_px > 0`, `all-0`/`all-255`, `<10` JPGs, `>=95%` inodes, bent/collapsed arc (unless `--allow-bent`), `<1 MB` refined mesh, and scale refusal.
- [x] All unit/parity tests pass locally.
- [x] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.

## Comments

**Worker report (2026-12-26, branch 09-spartan-runner-handoff-gates-run-and-resume):**

Files/functions changed inside C:/PR/worktrees/pottery-photogrammetry/09:
- `recon/gates.py` (new): `GateResult`, `check_inode_quota`, `check_photo_input`, `check_raw_sam_masks`, `check_undistorted_masks`, `check_sfm_gate`, `check_refined_mesh`, `check_metric_scale`, `check_repo_and_tools`, `check_texture_output`, `check_split_output`, `check_patch_result`, `main` CLI, plus aliases used by callers/tests.
- `recon/slurm.py` (new): tightened `SLURM_DEFAULTS` (sam3 32G/0:35:00, sfm_mvs 64G/2:00:00, sfm 64G/1:30:00, mvs 48G/1:00:00, scale 32G/0:30:00, post 32G/0:45:00; optional colmap_mesh/milo entries), `resource_table`, `resources_for`, `build_sbatch_header`, `build_sbatch_script`, `format_resource_table`.
- `recon/runner.py` (new): `capture_slug`, `ticket_for_capture`, `capture_ticket_for_capture`, `resolve_plate` (03072025/18062026 via config plus DDMM2025 -> blue, DDMM2026 -> gray), `planned_run_id`, `build_run_plan`, `build_resume_plan`, `_build_scripts_and_stages`, `_mask_body`, `_sfm_body`, `_mvs_body`, `_scale_body`, `_post_body`, `_colmap_mesh_body`, `_milo_body`, `build_submit_script`, `build_bootstrap_script`, `submit_plan`, `format_plan`; aliases `plan_run`, `create_run_plan`, `plan_resume`, `create_resume_plan`, `new_run_command`, `ticket_mapping`.
- `recon/cli.py`: registered `run` (capture, `--plate`, `--tag`, `--from`, `--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--ticket`, `--epipolar-error`, `--allow-bent`, `--dry-run`, `--json`, `--verbose`) and `resume` (run_id, `--from`, `--dry-run`, `--json`, `--verbose`, optional capture/plate/ticket overrides); added global `--dry-run`; `doctor` and `captures` handlers left unchanged.
- `recon/schemas.py`: added `StagePlan` and `RunPlan` models (`schema_version` literal "1.0", plan/summary/scripts/stages/slurm_chain/resources/inode_quota/ticket fields); existing schemas unchanged.
- `recon/tests/test_runner_and_gates.py` (new): 21 unittest cases covering gates, resources, plan/CLI parity, resume and bash -n.

Test commands and final lines:
- `cd C:/PR/worktrees/pottery-photogrammetry/09 && python -m unittest discover -s recon/tests -p test_runner_and_gates.py -v` -> `Ran 21 tests in 5.567s` followed by `OK`.
- `cd C:/PR/worktrees/pottery-photogrammetry/09 && python -m unittest discover -s recon/tests -p test_schemas_ssh_doctor_captures.py -v` -> `Ran 29 tests in 0.236s` followed by `OK`.

Observed dry-run facts (from local CLI/plan calls):
- `recon run 18062026/D05 --dry-run --json`: plate `gray`, stages `masks/sfm_mvs/scale/post`, ticket `maintenance/capture-18062026-D05`, capture_ticket `capture/18062026-D05`.
- `recon run 03072025/N01 --dry-run --json`: plate `blue`.
- `recon run 16062025/A01 --dry-run --json`: plate `blue`.
- `recon run A01 --dry-run --json`: plate `auto`, ticket `maintenance/capture-A01` (no double dashes).
- Default generated stage scripts contain `undistort_masks.sh`, `--FeatureExtraction.num_threads "${SLURM_CPUS_PER_TASK:-8}"`, `SFM_MASK_SET=masks_measure`, `EPIPOLAR_ERROR=4`, `ALLOW_BENT=0`, `HF_HUB_OFFLINE=1`, `HF_HUB_CACHE="$MILO/hf_cache/hub"`, `--crop-to-roi 0`, `--decimate 1`, `python -m recon.postprocess --from texture`, `--empty-color 16711935`, `--no-bridge-break`, `--textured-obj`, `2611ac9`; default plan JSON/scripts contain neither `seasonal-plates-4a2563a` nor `patch_match_stereo`.
- Optional `--with-milo --with-colmap-mesh --ticket maintenance/custom-purpose` adds `colmap_mesh.sbatch` and `milo.sbatch`; the colmap_mesh script contains `patch_match_stereo`; explicit ticket appears verbatim.
- `recon resume <run_id> --from mvs --dry-run --json`: stages `mvs/scale/post`, mvs mem/time `48G/1:00:00`, no `sfm_mvs.sbatch`, command uses `sbatch` with no `new_run.sh`, submit script archives prior out/ to `out/archive/<stamp>/`.
- `recon resume <run_id> --from sfm`: stages `sfm/mvs/scale/post`, sfm `64G/1:30:00`, mvs `48G/1:00:00`.
- Dry-run CLI test mocked `runner.submit_plan`, `ssh.SSHClient.run` and `ssh.SSHClient.run_sync` and observed 0 calls.
- `bash -n` returned 0 for every generated script in the test suite (default, optional+unmasked, resume).

Anything not done / limits:
- No live Spartan jobs submitted; no live SSH calls made by dry-run; no post-processing run (`recon.postprocess` belongs to Ticket 10 and is not present in this worktree).
- Optional `milo` stage script points at `$MILO_REPO/scripts/milo_prepare.py`; that Spartan entrypoint was not exercised or verified.
- `pipeline/bin/pipeline_main.sh`, `C:/PR/MILo`, `C:/PR/scripts/spartan_closeout.py` and `Rabati2025/` were not edited; `config.detect_plate`/`captures` behaviour was kept unchanged (existing test `16062025/A01 -> auto` still passes), with DDMM2025/2026 date routing added in `runner.resolve_plate`.
- No commit, push, merge, ticket close or worktree removal was performed.

Audit follow-up fixes (2026-12-26):
- `runner.build_submit_script` now defines `PROJECT_ROOT`, `PHOTOGRAMMETRY` and `PIPELINE_PY` in submit.sbatch, and writes a fallback `run.json` when new_run.sh did not create one.
- `runner._preamble` now exports `MILO_MIN_COMMIT=2611ac9` and checks `git -C "$MILO_REPO" merge-base --is-ancestor "$MILO_MIN_COMMIT" HEAD` before each stage.
- `gates.check_metric_scale` now hard-stops a readable JSON object with no positive `mm_per_unit`; `gates.check_split_output` now hard-stops an explicitly supplied missing parent `.scale.json`; `gates.check_repo_and_tools` can evaluate MILo ancestry from `milo_repo` or explicit `milo_ancestor`.
- Added tests for the empty scale sidecar, sidecar without `accepted`, missing split parent sidecar, and submit-script `PIPELINE_PY`/`run.json`/MILo assertions; removed two no-op assertions.
- Final rerun lines: `test_runner_and_gates.py` -> `Ran 21 tests in 5.799s` / `OK`; `test_schemas_ssh_doctor_captures.py` -> `Ran 29 tests in 0.240s` / `OK`.

Second audit follow-up fixes (2026-12-26):
- Resume bootstrap now emits `export RUN_DIR="<run_dir>"`; the resume plan command now carries `RUN_DIR=<run_dir>` in its environment.
- `gates.check_repo_and_tools` now hard-stops an unverifiable lone `milo_sha` instead of silently passing; added tests for `milo_sha` below/at the minimum, `milo_ancestor=False`, resume `RUN_DIR` export and CLI `--allow-bent --epipolar-error 10` overrides.
- Final rerun lines: `test_runner_and_gates.py` -> `Ran 22 tests in 5.571s` / `OK`; `test_schemas_ssh_doctor_captures.py` -> `Ran 29 tests in 0.263s` / `OK`.

**End state:** ready

**Lead review — 2026-12-26:**
- Model: `dsh-opencode-go/deepseek-v4.1-flash`, session `session-a9935e66-7b8c-4a32-8d62-b466dfeebdb8`, run `hrun-my4b3k4r-f796dd`.
- Worker end state: `ready`. Compliance table: all rows `yes`. dsh-baton checks passed (`22/22` + `29/29` OK).
- `verified: C:/PR/artifacts/dsh-handover/recon-tool-09/accept.py -> exit 0, PASS: recon-tool-09 (72 cases)`.
- Follow-up note: double-check optional `--with-milo` entrypoint (`$MILO_REPO/scripts/milo_prepare.py` vs `MILo/repo/slurm/{milo_prepare,milo_train}.slurm` from Ticket 01) before live `--with-milo` use.
- Accepted and merged into `main`.
