# 13: Promote CPU OpenMVS, live blue+grey validation, eye-check & U16 write-back

**What to build:** Complete Seams 2 and 3 of `spec.md` on Spartan and the laptop: copy the verified CPU OpenMVS `2.4.0` binary into `/data/gpfs/projects/punim2657/tools/`, verify `recon doctor` is green, run **1 blue-plate (2025)** capture and **1 grey-plate (2026)** capture end to end through zero-flag `recon run`, inspect both fetched QA galleries live with the conservator in `recon ui` (plus optional `visual-qa` staging check), and close the loop back into `C:/PR/intent/U16-shortest-route-to-one-reassembled-pot.md`.

**Answers:** U16

**Blocked by:** 10, 11, 12

**Status:** ready-for-agent

**Worker:** unassigned

**Budget:** 5

**Hand-over:** Lead — Spartan binary promotion, live Slurm runs, and conservator eye-check (Seams 2 & 3)

## Steps & acceptance criteria

1. **Promote CPU OpenMVS `2.4.0` (one-time copy, never move/delete — Hard Rule 3):**
   - Copy `InterfaceCOLMAP` and `TextureMesh` (`5.2 MB` total, `OpenMVS_USE_CUDA=OFF`, `OpenMP=ON`, `RPATH=tools/sfm-4.2.1/lib`) from `/data/gpfs/projects/punim2657/Photogrammetry/runs/20261220-1917_bd1f147_loc1103-runtree-D01-projectcache/texture-cpu-build-37361224/bin/` to `/data/gpfs/projects/punim2657/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/`.
   - Write `BUILD_INFO.txt` recording version (`v2.4.0`, `5811720`), compiler/build flags, and source run path.
   - Verify `ldd` shows zero missing libraries and no `libcuda.so.1` dependency; confirm the original Dec 20 `D01` run directory remains intact.
2. **Pull & pre-flight check:**
   - Fast-forward pull `main` on Spartan (`git pull --ff-only`; never edit/commit on Spartan — Hard Rule 2).
   - Install editably on laptop (`pip install -e C:/PR/pottery-photogrammetry`) and run `recon doctor` — confirm all checks pass (`MILo/repo >= 2611ac9`, promoted CPU OpenMVS, `sfm-4.2.1`, `openmvs-2.4.0-colmap4.2.1`, `sam3`, `envs/pipeline`, HF cache, `punim2657` inode quota `<95%`).
3. **Seam 2 — Live Spartan end-to-end runs (zero flags):**
   - Submit **1 blue-plate (2025)** capture via `recon run <date>/<tree>` and **1 grey-plate (2026)** capture via `recon run <date>/<tree>`.
   - Watch every Slurm job to a final state (`sacct` `State` / `ExitCode` and per-stage wall times recorded in `run_summary.json`).
   - Verify all U16 handoff gates passed (strict binary masks, `d1c64b4` floors, turntable arc/bent gate, scale accepted, clay sherds watertight, `is_plate_guess` correctly marks both blue and grey base plates, and `openmvs.cleanup.remove_depth_maps` reclaimed `*.dmap` files without touching `out/` or `work/patched/`).
4. **Seam 3 — Rendered QA gallery & conservator eye-check:**
   - Run `recon fetch <run_id>` on both completed runs.
   - Open `recon ui` (`scripts/recon-ui.ps1`), review both QA galleries live with the conservator (`FAIL`/`NEEDS_EYE`/`WARN` first, separated base plates, lightbox close-ups), save local `qa_review.json` verdicts/notes, test explicit opt-in sync to Spartan `runs/index.tsv` (verifying only `verdict` + `human_note` changed for the matching rows), and spot-check on-demand `stage_pair.py` staging into `C:/PR/visual-qa/`.
5. **Stage 7 — Close the loop back into `U16`:**
   - Record both run IDs, `sacct` states, per-stage wall times, and conservator eye-check verdicts in `C:/PR/intent/U16-shortest-route-to-one-reassembled-pot.md` (and note v1 parity achieved for future v2 deprecation planning).
   - Run `python C:/PR/scripts/check_intent_links.py` and confirm 0 errors and 0 warnings on `recon-tool`.

- [ ] CPU OpenMVS `2.4.0` (`5811720`) copied to `tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/` with `BUILD_INFO.txt`, clean `ldd`, and Dec 20 run untouched.
- [ ] `recon doctor` passes on laptop against live Spartan (`MILo >= 2611ac9`, quota `<95%`).
- [ ] 1 blue-plate (2025) capture passes end to end through zero-flag `recon run` with `sacct` & wall times recorded and depth maps cleaned.
- [ ] 1 grey-plate (2026) capture passes end to end through zero-flag `recon run` with `is_plate_guess=True` on the grey plate, `sacct` & wall times recorded, and depth maps cleaned.
- [ ] Both runs fetched via `recon fetch`, visually witnessed with conservator in `recon ui`, local `qa_review.json` saved, opt-in `runs/index.tsv` sync verified, and on-demand `visual-qa` staging spot-checked.
- [ ] `U16` updated with run IDs, wall times, and conservator eye-check verdicts; `check_intent_links.py` reports 0 errors and 0 warnings on `recon-tool`.

## Comments
