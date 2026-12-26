# 09: Spartan runner, U16 handoff gates, recon run (--dry-run) & recon resume

**What to build:** Single Spartan-side runner and U16 handoff-gate module wired to `recon run <capture>` and `recon resume <run_id> --from <stage>`. Supports zero-flag defaults, `--dry-run`, `--json`, and all `--advanced` overrides, emits self-contained non-destructive `Photogrammetry/runs/<YYYYMMDD-HHMM>_<git7>_<tag>/` scripts calling `new_run.sh`, enforces every Ticket 02/03/06 handoff gate, and passes Seam 1 `--dry-run` parity tests.

**Answers:** U16

**Blocked by:** 07, 08

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-26)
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

- [ ] `recon run --dry-run [--json]` produces valid `RunPlan` + `run_summary.json` (`schema_version: "1.0"`) for 2025 blue, 2026 grey, top-level `<tree>`, and `--advanced` combinations (`--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--plate`, `--allow-bent`, `--ticket`).
- [ ] Generated Slurm scripts enforce all 17 reconciled switches, `--FeatureExtraction.num_threads`, `undistort_masks.sh`, skip COLMAP `patch_match_stereo`, use tightened resource defaults, and route through `new_run.sh` with `PR_SPARTAN_TICKET=maintenance/capture-...`.
- [ ] `recon resume <run_id> --from <stage>` emits only downstream stages with standalone `sfm`/`mvs` resources when applicable and preserves prior `out/` records.
- [ ] `recon/gates.py` passes `d1c64b4` `0.50%` surface/measure and `2.00%` object floors, hard-stops `mid_px > 0`, `all-0`/`all-255`, `<10` JPGs, `>=95%` inodes, bent/collapsed arc (unless `--allow-bent`), `<1 MB` refined mesh, and scale refusal.
- [ ] All unit/parity tests pass locally.
- [ ] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.

## Comments
