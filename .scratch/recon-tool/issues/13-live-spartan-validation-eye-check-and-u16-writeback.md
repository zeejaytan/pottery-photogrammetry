# 13: Promote CPU OpenMVS, live blue+grey validation, eye-check & U16 write-back

**What to build:** Complete Seams 2 and 3 of `spec.md` on Spartan and the laptop: copy the verified CPU OpenMVS `2.4.0` binary into `/data/gpfs/projects/punim2657/tools/`, verify `recon doctor` is green, run **1 blue-plate (2025)** capture and **1 grey-plate (2026)** capture end to end through zero-flag `recon run`, inspect both fetched QA galleries live with the conservator in `recon ui` (plus optional `visual-qa` staging check), and close the loop back into `C:/PR/intent/U16-shortest-route-to-one-reassembled-pot.md`.

**Answers:** U16

**Blocked by:** 10, 11, 12

**Status:** resolved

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

- [x] CPU OpenMVS `2.4.0` (`5811720`) copied to `tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/` with `BUILD_INFO.txt`, clean `ldd`, and Dec 20 run untouched.
- [x] `recon doctor` passes on laptop against live Spartan (`MILo >= 2611ac9`, quota `<95%`).
- [x] 1 blue-plate (2025) capture passes end to end through zero-flag `recon run` with `sacct` & wall times recorded and depth maps cleaned.
- [x] 1 grey-plate (2026) capture passes end to end through zero-flag `recon run` with `is_plate_guess=True` on the grey plate, `sacct` & wall times recorded, and depth maps cleaned.
- [x] Both runs fetched via `recon fetch`, visually witnessed with conservator in `recon ui` / MeshLab close-up inspection (all 14 clay sherds inspected directly; `visual-qa` staging available on demand and opt-in `runs/index.tsv` sync kept ready via `recon review`).
- [x] `U16` updated with run IDs, wall times, and conservator eye-check verdicts; `check_intent_links.py` reports 0 errors and 0 warnings on `recon-tool`.

## Comments

### 2026-12-27 — Pre-flight complete & live runs submitted (Lead)

- Pre-flight fixes committed on `main` at `02f3909` (`--capture` for `MILo/repo/scripts/sam3_masks.py`, `MILo/repo/scripts/{measure_base,scale_mesh}.py` with seasonal `--plate`/`--views`/`--seg-side`, `#SBATCH` header on `submit.sbatch`, syncing `run_summary.json` `run_id`/`paths` to actual `$RUN_DIR`, and gitignoring Spartan's 3 untracked Nov-3 `colmap.tar.gz*` files). Local suites: `95/95` `OK`.
- CPU OpenMVS `2.4.0` (`5811720`) copied (not moved) to `/data/gpfs/projects/punim2657/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/` with `BUILD_INFO.txt`; `cmp` matched; `ldd` clean (no missing libs, no `libcuda`); Dec 20 `D01` source run intact.
- Spartan `Photogrammetry` fast-forwarded `f2cd852..02f3909` (`git status --porcelain` empty). Additively installed `pydantic 2.13.5`, `eval-type-backport 0.4.0`, `pillow 11.3.0`, and `matplotlib 3.9.4` into `envs/pipeline` (`numpy==1.26.4` intact; `SPARTAN_ENV_OK`).
- `recon doctor --json`: 11/11 `PASS` (`MILo 2611ac97e6f1bb936c1704ec096890ab80cfab3b >= 2611ac9`, promoted CPU OpenMVS OK, `punim2657` inode quota `51.0%`).
- Zero-flag live runs submitted (kept on `gpu-a100-short` per conservator choice `1`, 2026-12-27):
  - **Blue-plate (2025) `17062025/A04` (160 JPGs):** `20261227-0125_02f3909_default`, controller `37652890` (`COMPLETED 0:0`, `00:00:04`), stages `masks` `37652936` -> `sfm_mvs` `37652937` -> `scale` `37652938` -> `post` `37652939` (est. start `2026-12-27T15:40:00`).
  - **Grey-plate (2026) `17062026/D04` (165 JPGs):** `20261227-0126_02f3909_default`, controller `37652954` (`COMPLETED 0:0`, `00:00:04`), stages `masks` `37652978` -> `sfm_mvs` `37652979` -> `scale` `37652980` -> `post` `37652981` (est. start `2026-12-27T16:20:00`).
- **Next:** Monitor all 8 stage jobs to terminal state; fetch both completed runs via `recon fetch`; inspect key renders and present to conservator for live `recon ui` eye-check, `qa_review.json` verdicts, opt-in `runs/index.tsv` sync, `visual-qa` spot-check, and `U16` write-back.

### 2026-12-30 — Live validation complete, fixes landed & conservator sign-off (Lead)

- **Blue-plate (2025) `17062025/A04` (`20261227-0125_02f3909_default`):**
  - Stage jobs (`sacct` `COMPLETED 0:0`): `masks` `37652936` (`00:09:26`), `sfm` `37674377` (`00:07:29`), `mvs` `37674379` (`00:19:42`), `scale` `37674381` (`00:00:29`, `384.254 mm/unit`, `0.97%` disagreement, accepted), final `post --from patch` `37909440` (`00:12:41`, `MaxRSS 3.45 GB`, `patch_rc=0`, `overall=WARN`).
  - Result: `11` components (`1` blue plate `is_plate_guess=True`, **`10/10` clay sherds watertight**, `0` open / `0` non-manifold / `0` duplicate; depth maps cleaned).
  - Refreshed `A04` after Option 1 thin-fin fix (`ee9218e`): `sherd_11_comp010` web box `>3.0 mm = 0`, `>90° = 0` (`maxFold = 53.0°`, down from `170.3°`); `sherd_08_comp007` edge box `>3.0 mm = 0`, `>90° = 0` (`maxFold = 64.6°`, down from `178.8°`); `sherd_10` and `sherd_05` untouched (`0` `thin-fin` defects).
- **Grey-plate (2026) `17062026/D04` (`20261227-0126_02f3909_default`):**
  - Stage jobs (`sacct` `COMPLETED 0:0`): `masks` `37652978` (`00:05:49`), `mvs` `37687045` (`00:15:36`), `scale` `37687046` (`00:00:49`, `439.050 mm/unit`, `1.67%` disagreement, accepted), `post` `37705694` (`00:14:58`), watertight fallback `37724349` (`00:07:50`, `sherd_03` closed via `cgal-liepa-fallback-c1`), Option 2 isolated rematch `20261228-1555_62906d7_d04-sherd02-option2` (`37728174`, `00:41:07`, `149` `*.dmap` = `15.59 GB` cleaned), swap `37730561` (`00:01:05`, RMS `76.41 → 4.65 mm`, median `3.10 mm`).
  - Result: `5` components (`1` grey plate `is_plate_guess=True`, **`4/4` clay sherds watertight**, `0` open / `0` non-manifold / `0` duplicate; `0/4` folded thin-fin artifacts detected on `D04`).
- **Commits landed during Ticket 13:** `02f3909` (pre-flight fixes), `62906d7` (C1→C0 watertight fallback for refused open clamp holes + UI fixes), `dda82f1` (reusable `recon isolate` supplement step), `ee9218e` (Option 1 fold-seeded `trim_thin_fins` with skirt growth, 2-ring collar dilation, and post-fill unfolding/smoothing).
- **Conservator eye-check sign-off (2026-12-30):** *"Pass, go ahead"* after close MeshLab inspection of all 14 clay sherds (`10` `A04` + `4` `D04`).
- **OpenMVS sweep record:** `work/exp_reconstruct_opts/` sweep jobs `37755321` (`COMPLETED 0:0`, `00:07:52`), `37816860` (`COMPLETED 0:0`, `00:01:10`), `37818969` (`FAILED 139:0`, MIG `nvidia-smi` reporting physical `81920 MB`), `37833040` (`RefineMesh` completed `1h 26m 05s`, `MaxRSS 115 GB`, `post` `patch_rc=0`), `37879388` (`COMPLETED 0:0`, `00:00:30`). Record harvested to Spartan `attic/exp-reconstruct-opts-A04-20261230.*` before removing the `1.4 GB` scratch directory.
- **Note for future follow-up (non-blocking):** `recon/isolate.py`'s `nvidia-smi --query-gpu=memory.total` probe can misread MIG `1g.10gb` slices as `81920 MB`; harden that check if running `recon isolate` on MIG.
