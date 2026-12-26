# 06: Readiness gate before locking Stage 3 spec

**Answers:** U16

**Type:** grilling

**Status:** resolved

**Blocked by:** 01, 02, 03, 04, 05

## Question

Verify the route is completely clear before invoking Stage 3 (`/to-spec`):

1. All cross-season edge cases and resource numbers from `M04`, `N01`, and `D05` (ticket 02) are folded into the CLI contract, handoff gates, and UI defaults.
2. Conservator feedback on the `A01_v2` prototype (ticket 05) is resolved.
3. No unowned fog remains for v1: confirm what belongs in v1 vs deferred to v2 (e.g., batch queue concurrency, packaging/installer, retiring `run_tree.sh` and `pipeline_main.sh`, agent skill wrapper format).
4. Confirm exact test/verification seams for Stage 3 (`to-spec`) — including a dry-run parity test, a real Spartan capture test, and a rendered QA gallery review.

## Answer

**Gate verdict:** **GO for Stage 3 (`/to-spec`).** All Wayfinder Stage 2 tickets (`01`–`06`) are resolved, Ticket 02's smoke-test deltas are folded into the shared CLI/schema/UI contract, the conservator approved the `A01_v2` prototype, v1 vs v2 scope is locked, and all three Stage 3 verification seams are agreed. No unowned fog remains for v1.

### 1. Ticket 02 Deltas Folded Into Stage 3 (`spec.md`)

- **Unified `MILo` target:** Require `MILo/repo >= 2611ac9` in `recon doctor` and record it in `run_summary.json` (superseding Ticket 01/03's separate `seasonal-plates-4a2563a` overlay).
- **Mask-aware coverage floors (`d1c64b4`):** Update Ticket 03's raw-mask gate from `1.5–15.0%` to **`0.50%` floor** for surface/measure masks (`masks_measure`, `masks_sherds`, `masks_dial`, `masks/colmap`, `masks/openmvs`) and **`2.00%` floor** for `masks_object`, still hard-failing `0%`, `>99.9%`, and `mid_px > 0`.
- **Mandatory mask & grey-plate rules:**
  - Always route masks through `undistort_masks.sh` (never raw `colmap image_undistorter` on `*.JPG.png`).
  - Skip slow COLMAP `patch_match_stereo` in the default route — grey-plate captures scale directly from OpenMVS `scene_dense.ply`.
  - Mirror `MILo` `2611ac9`'s `--FeatureExtraction.num_threads` cap in `pottery-photogrammetry/pipeline/bin/run_colmap.py` and `recon`.
  - Add neutral-grey ~`190×130 mm` open-bottom base-plate detection to `is_plate_guess` (keeping `role_guess` editable in `qa_review.json` / UI).
- **Defect & patch exit-code handling:** Treat `patch_clamp_holes.py` `rc=3` as `WARN`/`NEEDS_EYE` (not a fatal crash); keep `duplicate_faces > 0 → WARN/NEEDS_EYE`.
- **Tightened Slurm defaults, cleanup & `doctor`:**
  - `sam3`: `32G / 0:35:00`
  - Default combined `sfm+mvs`: `64G / 2:00:00` (avoids queuing twice for a GPU; `recon resume --from mvs` uses `48G / 1:00:00`, standalone `sfm` uses `64G / 1:30:00`)
  - `scale`: `32G / 0:30:00`
  - `post`: `32G / 0:45:00`
  - Enable `openmvs.cleanup.remove_depth_maps` after scale + mesh verification to reclaim most of the `14–18 GB` per run.
  - `recon doctor` checks the promoted `/data/gpfs/projects/punim2657/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/` binary alongside `MILo/repo >= 2611ac9`.

### 2. Prototype Feedback (Ticket 05)

Confirmed resolved on 2026-12-26. The conservator reviewed the throwaway `artifacts/recon-tool-proto/` web UI and CLI dry-run live on real `A01_v2` data (*"it looks functional for now"*), with no simplifications, removals, or additions requested before writing Stage 3 `spec.md`.

### 3. v1 vs v2 Scope Lock (decided 2026-12-26)

| Area | Locked in v1 | Deferred to v2 |
|---|---|---|
| **Multi-capture batch runs** | Single capture per `recon run` (manual submits, pre-flight `punim2657` inode-quota checked) | Multi-capture batch queue & concurrency caps |
| **Laptop installation & launcher** | Editable install (`pip install -e C:/PR/pottery-photogrammetry`) exposing `recon` on PATH + thin PowerShell launcher (`recon-ui.ps1`) for one-click web UI | — |
| **Legacy scripts cutover** | Keep `MILo/scripts/run_tree.sh` and `pipeline/bin/pipeline_main.sh` untouched | Deprecate or turn into thin wrappers only after `recon` proves parity on real captures |
| **Agent skill wrapper** | One thin skill (`SKILL.md`) invoking `recon <verb> --json` and delegating flag reference to `recon --help` (zero duplicated flag docs) | — |

### 4. Stage 3 (`spec.md`) Verification Seams

All three seams are required before calling v1 done:

1. **Seam 1 — Local unit/contract & `--dry-run` parity tests:** Validate JSON schemas (`run_summary.json`, `qa_manifest.json`, `qa_review.json`), `--dry-run` command/Slurm parity across blue/grey/`--advanced` modes, `run_colmap.py` `--FeatureExtraction.num_threads` cap, grey-plate `is_plate_guess` detection, local artifact path-traversal guard, and SSH `asyncio.Lock` / cooldown / backoff behavior.
2. **Seam 2 — Live Spartan end-to-end runs:** Execute **1 blue-plate (2025)** capture + **1 grey-plate (2026)** capture through `recon run`, passing all U16 handoff gates (strict binary masks, arc/bent gate, scale accepted, watertight clay sherds, and `openmvs` depth-map cleanup verified).
3. **Seam 3 — Rendered QA gallery & eye-check:** Review fetched renders in `recon ui` (flat-picture QA gallery, `FAIL`/`NEEDS_EYE`/`WARN` first, local `qa_review.json` verdict + explicit opt-in `runs/index.tsv` sync) plus an optional on-demand `visual-qa` (`stage_pair.py`) staging check.

### 5. Readiness Summary

- Tickets `01`–`06` are all `resolved`.
- Next step: run Stage 3 (`/to-spec`) to write `pottery-photogrammetry/.scratch/recon-tool/spec.md`.

## Comments
