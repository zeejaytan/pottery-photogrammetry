# Recon Tool — Unified Photogrammetry CLI & Local Web UI (v1 Specification)

**Answers:** U16

**Status:** ready-for-agent

**Prior work searched:** GitHub "colmap openmvs local web UI slurm", "Meshroom WebODM COLMAP GUI". Found: https://github.com/yeicor/colmap-openmvs-app (local COLMAP+OpenMVS web app, no Slurm/SAM3/clamp-patch), https://github.com/alicevision/meshroom (desktop node-graph GUI, AliceVision engine), https://github.com/OpenDroneMap/WebODM (Docker aerial-drone web UI), https://github.com/14931236/runjob (Slurm command wrapper); locally checked `C:/PR/visual-qa` (shared `viser` 3D eye-instrument), `C:/PR/MILo/scripts/run_tree.sh`, and `C:/PR/pottery-photogrammetry/pipeline/bin/pipeline_main.sh`. None covers our Spartan Slurm + SAM 3 strict binary mask + seasonal plate scale + magenta TextureMesh + clamp-hole patch + Hard Rule 1 (no Spartan daemon) workflow.

**Related:** [map.md](map.md), Stage 2 decision tickets [01](issues/01-audit-existing-stages-binaries-and-paths.md), [02](issues/02-fold-in-smoke-test-findings-m04-n01-d05.md), [03](issues/03-decide-cli-verbs-run-schema-and-handoff-gates.md), [04](issues/04-decide-local-web-ui-stack-and-qa-workflow.md), [05](issues/05-prototype-local-web-ui-and-cli-dry-run.md), [06](issues/06-readiness-gate-before-to-spec.md); `C:/PR/intent/U16-shortest-route-to-one-reassembled-pot.md`; `C:/PR/docs/agents/visual-qa.md`; `C:/PR/AGENTS.md` Hard Rules 1–12.

---

## Problem Statement

Running the modern Rabati photogrammetry route today requires stitching together `MILo/scripts/run_tree.sh`, `pottery-photogrammetry/pipeline/bin/pipeline_main.sh`, five copied per-run `04_post*.py` scripts, and a CPU-only OpenMVS `TextureMesh` binary buried inside a December 20 run directory. Seventeen switches have drifted across checkouts (`masks_measure` vs `masks_object`, `EPIPOLAR_ERROR=4` vs `10`, strict vs advisory turntable bent gate, missing `--textured-obj`, `sfm` 4.1.1 vs `sfm-4.2.1`, missing `--FeatureExtraction.num_threads` cap, seasonal blue/grey plate routing, UV indexing). Every submission also depends on manual SSH/Slurm commands, ad-hoc hardlink staging, hand-checked logs, and separate local file fetching before the conservator can inspect watertightness, clamp-hole patches, or scale provenance.

## Solution

Build `recon` v1 inside `pottery-photogrammetry`: a laptop-first CLI, a local web UI (`recon ui` on `127.0.0.1:8765`), and one thin agent skill (`SKILL.md`), all sharing one Python backend, Pydantic `schema_version: "1.0"` contract, and a single Spartan-side runner module. With **zero remembered flags**, `recon run <date>/<tree>` submits the full reconciled modern route through one-shot SSH and Slurm (zero Spartan daemons, Hard Rule 1), enforces strict U16 handoff gates at every stage boundary, keeps `Rabati2025/` strictly read-only, fetches renders and patched sherds in one tar stream, and lets the conservator inspect every sherd in a flat-picture QA gallery (`FAIL`/`NEEDS_EYE`/`WARN` first) with one-click MeshLab folder open, optional `visual-qa` 3D staging, and local `qa_review.json` verdicts (plus explicit opt-in sync to Spartan `runs/index.tsv`).

---

## User Stories

1. As a conservator, I want to run `recon run <date>/<tree>` with zero flags, so that every capture uses the verified modern photogrammetry route without memorizing switches.
2. As a conservator, I want both `<tree>` and `<date>/<tree>` capture paths accepted under read-only `Rabati2025/`, so that older top-level and newer season-dated folders work identically.
3. As a conservator, I want `recon captures` to list Rabati 2025/2026 photo trees with photo counts, auto-detected season/plate (`blue` vs `gray`), and previous run badges, so that I know what is ready and what has already run.
4. As a conservator, I want `recon doctor` to verify laptop SSH, Spartan tool paths (including the promoted CPU OpenMVS binary and `MILo/repo >= 2611ac9`), offline HF SAM 3 cache, and `punim2657` inode quota before I submit, so that broken environments fail in seconds rather than inside a queued job.
5. As a conservator, I want `recon run <capture> --dry-run` (and the UI Dry-run preview) to print the exact `new_run.sh` command, Slurm job chain, resource requests, and current inode quota without submitting, so that I can sanity-check compute spend first.
6. As a conservator, I want seasonal plate selection (`2025 blue`, `2026 gray`, `board`) auto-detected with `--plate` override in Advanced options, so that cross-season captures scale accurately by default.
7. As a conservator, I want every stage to enforce U16 handoff gates automatically (strict `{0, 255}` masks with `mid_px=0`, mask-aware coverage floors, turntable arc/bent check, scale refusal hard stop, `95%` inode quota stop), so that broken intermediate artefacts never silently produce wrong-scaled meshes.
8. As a conservator, I want valid wide-shot `masks_measure` frames down to `0.50%` coverage accepted while `0%`, `>99.9%`, and non-binary pixels are still hard-stopped, so that valid 2026 light-box captures are never falsely rejected.
9. As a conservator, I want grey-plate captures to scale directly from OpenMVS `scene_dense.ply` without running slow COLMAP `patch_match_stereo`, so that jobs stay under ~35 minutes instead of burning extra GPU hours.
10. As a conservator, I want COLMAP feature extraction capped via `--FeatureExtraction.num_threads` so that high-core GPU nodes stay around ~21.5 GB RSS instead of hitting 125.8 GB OOM kills.
11. As a conservator, I want every run stored in its own non-destructive `Photogrammetry/runs/<YYYYMMDD-HHMM>_<git7>_<tag>/` directory with `Rabati2025/` read-only, so that source photographs and prior runs are never overwritten.
12. As a conservator, I want `openmvs.cleanup.remove_depth_maps` executed automatically after scale and refined-mesh verification, so that finished runs reclaim most of their `14–18 GB` intermediate footprint on `punim2657`.
13. As a conservator, I want `recon resume <run_id> --from <stage>` to restart from any verified stage using existing `work/` artefacts without overwriting prior `out/` records, so that recovering a single failed stage does not waste earlier GPU work.
14. As a conservator, I want optional stages (`--with-milo`, `--with-colmap-mesh`, `--unmasked`) and explicit overrides (`--plate`, `--tag`, `--from`, `--ticket`, `--epipolar-error`, `--allow-bent`) tucked behind `--advanced` / a collapsible Advanced UI drawer, so that daily defaults stay uncluttered.
15. As a conservator, I want plain-English `recon status` and five live stage cards in `recon ui` (`1. Masks`, `2. Camera solve`, `3. Dense mesh`, `4. Scale`, `5. Texture / split / patch / QA`), so that I can tell where a run stands without reading Slurm codes.
16. As a conservator, I want a manual Refresh button by default and an opt-in `>=60 s` auto-refresh that only polls while a job is active and the browser tab is visible, so that status checks never trigger Spartan SSH rate limits.
17. As a conservator, I want `recon fetch <run_id>` (and the UI Fetch button) to stream `out/`, renders, and patched/unpatched `sherd_*.ply` + `.scale.json` sidecars in a single tar-over-SSH connection into gitignored `artifacts/recon/<run_id>/`, so that downloads are fast and resilient on Windows OpenSSH.
18. As a conservator, I want `patch_clamp_holes.py` exit code `3` (clean rollback on one or more holes) and `duplicate_faces > 0` surfaced as `WARN`/`NEEDS_EYE` badges rather than crashing the run, so that every clean sherd stays usable while problem sherds are flagged for my eye.
19. As a conservator, I want the QA gallery sorted with `FAIL` / `NEEDS_EYE` / `WARN` sherds first and base-plate components (both 2025 blue and 2026 neutral-grey ~`190×130 mm` open-bottom plates) clearly separated, so that I review real problem sherds before anything else.
20. As a conservator, I want zoomable lightbox views of the camera ring, SAM 3 overlays, plate fit, scene overview, and per-sherd overview / kept magenta / skipped magenta / dark-luma close-ups, so that I can verify surface and patch quality visually before trusting numbers.
21. As a conservator, I want one-click **Open folder (MeshLab)** and on-demand **Stage in visual-qa** actions for any fetched run, so that I can inspect geometry in 3D when a flat picture is not enough.
22. As a conservator, I want my eye-check verdict (`accept` / `needs-rerun` / `reject`), run note, and per-sherd notes saved immediately to local `qa_review.json` (surviving offline work and re-fetches), with an explicit opt-in button to sync `verdict` and `human_note` to Spartan `runs/index.tsv`.
23. As a conservator, I want `recon` installed via `pip install -e C:/PR/pottery-photogrammetry` with a thin `recon-ui.ps1` launcher, so that I can launch the CLI from any PowerShell window or open the local web UI in one click.
24. As an operator, I want `recon` to pass `PR_SPARTAN_TICKET=maintenance/capture-<date>-<tree>` to `new_run.sh` (or explicit `--ticket <path>`) while recording `"capture_ticket": "capture/<date>-<tree>"` in `run_summary.json`, so that every job satisfies `spartan_closeout.py` validation without modifying shared closeout hooks.
25. As an AI agent, I want `--json` on every read/dry-run/submit verb returning the exact `schema_version: "1.0"` contract, so that I consume structured state without scraping prose or logs.
26. As an AI agent, I want one thin `SKILL.md` wrapper that invokes `recon <verb> --json` and points to `recon --help`, so that agent usage stays synchronized with the CLI with zero duplicated flag documentation.
27. As an operator, I want legacy `MILo/scripts/run_tree.sh` and `pipeline/bin/pipeline_main.sh` left untouched during v1, so that existing workflows remain safe fallback references until `recon` proves parity on real captures.

---

## Implementation Decisions

### 1. Package, Module Architecture & Ownership
- Owned inside `pottery-photogrammetry` and installed editably on the laptop (`pip install -e C:/PR/pottery-photogrammetry`), exposing the `recon` console script on `PATH`, plus a thin PowerShell launcher (`recon-ui.ps1`) for one-click web UI startup.
- One shared Pydantic schema module defines `run_summary.json`, `qa_manifest.json`, `qa_review.json`, and doctor/capture payloads consumed identically by the CLI, FastAPI backend, and tests.
- One Spartan-side runner + post-processing module inside `pottery-photogrammetry` replaces `deploy_smoke.sh`, ad-hoc `00..04.sbatch`, and the five duplicated `04_post*.py` copies, executed strictly via one-shot SSH + `sbatch` (zero daemons, Hard Rule 1).
- `MILo/repo` (required at **`>= 2611ac9`** on `m7-alt-extractors`) is a read-only dependency providing SAM 3 scripts, seasonal plate logic (`d1c64b4`, `a35aba8`), thread-cap reference (`2611ac9`), offline HF SAM 3 cache, and optional `--with-milo` 3DGS slurm scripts. The separate `seasonal-plates-4a2563a` overlay is superseded and never invoked as an entrypoint.
- `MILo/scripts/run_tree.sh` and `pipeline/bin/pipeline_main.sh` remain **untouched** in v1.
- One thin agent skill (`SKILL.md`) invokes `recon <verb> --json` and delegates flag reference to `recon --help` (no duplicated option tables).

### 2. Spartan Binary Promotion & Tool Paths
- Perform a one-time **copy** (never move or delete, Hard Rule 3) of the verified CPU-only OpenMVS `2.4.0` (`5811720`, `OpenMVS_USE_CUDA=OFF`, `OpenMP=ON`, `RPATH` bound to `sfm-4.2.1/lib`, zero `libcuda.so.1` dependency) binaries `InterfaceCOLMAP` and `TextureMesh` (`5.2 MB` total) plus a `BUILD_INFO.txt` provenance record into `/data/gpfs/projects/punim2657/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/`. Leave the original December 20 `D01` run directory intact.
- Active tool stack enforced by `recon doctor`: `sfm-4.2.1` (`bd1fcf6`), `openmvs-2.4.0-colmap4.2.1` (CUDA), promoted `openmvs-2.4.0-colmap4.2.1-cpu`, `sam3`, `envs/pipeline`, `MILo/repo >= 2611ac9`, and read-only `HF_HUB_CACHE` (`HF_HUB_OFFLINE=1`). Do not duplicate HF model weights.

### 3. CLI Surface (`recon`)
- **Eight verbs:** `run <capture>`, `status [run_id]`, `fetch <run_id>`, `resume <run_id> --from <stage>`, `review <run_id> [--visual-qa [--sherd <id>]]`, `captures`, `doctor`, and `ui [--port 8765] [--no-open]`.
- **Global flags:** `--json`, `--dry-run`, `--verbose`.
- **`--advanced` / override flags:** `--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--plate auto|blue|gray|board`, `--tag <slug>`, `--from masks|sfm|mvs|scale|texture|split|patch|qa`, `--ticket <path>`, `--epipolar-error <px>`, `--allow-bent`.
- **Default route (zero flags):** `SAM 3 strict binary masks → COLMAP SfM + strict arc/bent gate → OpenMVS dense/refine (no COLMAP patch_match_stereo) → auto-detected seasonal plate/board scale → CPU magenta TextureMesh → split sherds → clamp-hole patch → topology + visual QA renders → depth-map cleanup`.

### 4. Reconciled Default Switches & Ticket 02 Fixes
All 17 drifting switches from Ticket 01 plus the Ticket 02 smoke-test fixes are locked in one config source:
- **SfM & masks:** `SFM_MASK_SET=masks_measure`, `EPIPOLAR_ERROR=4` (incremental), strict turntable bent gate (`ALLOW_BENT=0` unless `--allow-bent`), `--FeatureExtraction.num_threads` mirrored from `MILo` `2611ac9` into both `pottery-photogrammetry/pipeline/bin/run_colmap.py` and the `recon` runner, and `HF_HUB_OFFLINE=1` + shared `HF_HUB_CACHE`.
- **Undistortion & OpenMVS:** Always route masks through `undistort_masks.sh` (strips `.png`, binarizes, runs mask-aware `check_masks.py`) — **never** pass raw `*.JPG.png` to `colmap image_undistorter`. Set `crop_to_roi=0` and `decimate=1`. Skip slow COLMAP `patch_match_stereo` in the default route. Enable `openmvs.cleanup.remove_depth_maps` after scale and refined-mesh verification.
- **Scale & plate detection:** Route via `scale_sidecar.plate_for_capture` (`03072025/* → blue`, `18062026/* → gray`, overrideable via `--plate`). Grey-plate captures scale directly from OpenMVS `scene_dense.ply`. Require `MILo >= a35aba8` (`"rectangular metal plate"` @`0.50`, top-1) for `plate == "gray"`.
- **CPU TextureMesh & post-processing:** Pass `--empty-color 16711935 --ignore-mask-label 0 --global-seam-leveling 0 --local-seam-leveling 0 --decimate 1 --close-holes 0 --max-threads 8`; use `W`/`H` UV pixel indexing (`7de3fe1`); preserve UV/MTL during metric scaling (`scale_obj_preserve`).
- **Split & clamp-hole patch:** Use `split_sherds.py` with `--no-bridge-break` (`--min-faces 5000 --max-elongation 25.0`), and `patch_clamp_holes.py` with `--textured-obj --seed-mode auto`. Wire the two missing YAML keys (`magenta_max_seed_elong_bump`, `magenta_elong_bump_min_height_mm`) into `LIMIT_TYPES`.
- **Grey-plate `is_plate_guess`:** Extend the base-plate heuristic beyond blue colour to detect neutral-grey ~`190×130 mm` open-bottom base plates (observed `D05-tidy` `sherd_01_comp000`: `mean_bgr=[196.1, 195.0, 189.9]`, `extent_mm=[45.01, 210.97, 156.29]`, `wt=False`). Keep `role_guess` editable in `qa_review.json` / UI.

### 5. Structured JSON Contract (`schema_version: "1.0"`)
Both `out/run_summary.json` and `out/qa_manifest.json` are written atomically (temp file + rename) on every stage transition. Schemas below are trimmed decision shapes validated in the Ticket 05 prototype:

**`out/run_summary.json`:**
```json
{
  "schema_version": "1.0",
  "run_id": "20261226-1400_abcdef1_default",
  "capture": "16062025/A01",
  "tag": "default",
  "created_utc": "2026-12-26T03:00:00Z",
  "updated_utc": "2026-12-26T06:15:00Z",
  "overall_status": "PASS | RUNNING | PENDING | WARN | NEEDS_EYE | FAILED | CANCELLED",
  "git": { "photogrammetry_commit": "abcdef1...", "milo_commit": "2611ac9..." },
  "ticket": { "spartan_ticket": "maintenance/capture-16062025-A01", "capture_ticket": "capture/16062025-A01" },
  "paths": { "run_dir": "...", "work_dir": "...", "images_dir": "...", "records_dir": "...", "renders_dir": "...", "sherds_dir": "..." },
  "options": { "plate": "auto", "with_milo": false, "with_colmap_mesh": false, "unmasked": false, "epipolar_error": 4, "allow_bent": false, "from_stage": "masks" },
  "stages": {
    "masks": { "job_id": "...", "state": "COMPLETED", "exit_code": "0:0", "started_utc": "...", "finished_utc": "...", "elapsed_s": 438, "gate_status": "PASS", "gate_messages": [], "artifacts": [] },
    "sfm_mvs": { "...": "default combined stage; standalone sfm/mvs used when resuming" },
    "scale": { "...": "same shape" },
    "post": { "...": "texture, split, patch, qa, depth cleanup" }
  },
  "scale": { "mode": "blue | gray | board", "accepted": true, "mm_per_unit": 394.945145, "source": "blue base plate", "caveat": "...", "disagreement_pct": 0.4, "sparse_rejected_pct": 7.16, "sidecar_path": "..." },
  "defects": { "patch_exit_code": 0, "n_components": 11, "n_sherds": 10, "n_plate_components": 1, "total_kept": 31, "total_repaired": 30, "total_failed": 0, "total_rolled_back": 0, "total_skipped_magenta": 25, "n_non_watertight_sherds": 0, "n_duplicate_face_sherds": 0 }
}
```
Optional stage keys `colmap_mesh` and `milo` appear in `stages` only when enabled.

**`out/qa_manifest.json`:**
```json
{
  "schema_version": "1.0",
  "run_id": "...",
  "capture": "16062025/A01",
  "overall_badge": "PASS | WARN | NEEDS_EYE | FAIL",
  "scene_renders": { "camera_ring": "...", "sam3_overlays": "...", "plate_fit": ["..."], "scene_photo_overview": "..." },
  "sherds": [
    {
      "sherd_id": "sherd_02", "stem": "sherd_02_comp001", "is_plate_guess": false, "role_guess": "SHERD | PLATE",
      "badge": "PASS | WARN | NEEDS_EYE | FAIL", "badge_reasons": [],
      "before_ply": "...", "patched_ply": "...", "scale_json": "...", "patch_json": "...",
      "vertices_before": 0, "faces_before": 0, "vertices_after": 0, "faces_after": 0,
      "watertight_before": false, "watertight_after": true, "non_manifold_edges": 0, "duplicate_faces": 0,
      "extent_mm": [0.0, 0.0, 0.0], "seed_mode": "texture_magenta", "mag_faces": 0,
      "n_kept_defects": 0, "n_repaired": 0, "n_failed": 0, "n_rolled_back": 0,
      "patch_quality": { "interior_vertices": 0, "chord_vertices": 0, "new_edge_med_mm": 0.0, "new_edge_p90_mm": 0.0, "new_edge_max_mm": 0.0, "fold120_chord": 0, "fold120_away": 0, "dihedral_p90_chord_deg": 0.0, "dihedral_p90_away_deg": 0.0 },
      "renders": { "overview": "...", "kept_closeups": [], "skipped_closeups": [], "dark_luma_closeups": [] }
    }
  ],
  "visual_qa_bundle": null
}
```

**Local `artifacts/recon/<run_id>/qa_review.json`** (never overwritten by `fetch`):
```json
{
  "schema_version": "1.0",
  "run_id": "...",
  "verdict": "accept | needs-rerun | reject",
  "human_note": "",
  "sherd_notes": { "sherd_02": "check rim cap in MeshLab" },
  "role_overrides": {},
  "updated_utc": "...",
  "synced_to_index_utc": null
}
```

### 6. U16 Stage-to-Stage Handoff Gates

| Boundary / Gate | Action | Condition | Override |
|---|---|---|---|
| Pre-submit inode quota (`punim2657`) | `WARN` / `HARD STOP` | `>=80%` WARN; `>=95%` HARD STOP (`new_run.sh`, Hard Rule 4) | None |
| Pre-submit repo & tools | `HARD STOP` | Dirty Spartan checkout, `MILo/repo < 2611ac9`, or missing `sfm-4.2.1`, `openmvs-2.4.0-colmap4.2.1`, promoted `openmvs-2.4.0-colmap4.2.1-cpu`, `sam3`, `envs/pipeline`, or HF cache | None |
| Photo input | `HARD STOP` / `WARN` | Missing dir or `<10` JPGs → HARD STOP; `10..19` JPGs → WARN | None |
| Raw SAM 3 masks (`d1c64b4`) | `HARD STOP` | `count != N`, bad shape/dtype, `mid_px > 0`, any `all-0` or `all-255` frame, median coverage `<0.50%` for surface/measure masks (`masks_measure`, `masks_sherds`, `masks_dial`, `masks/colmap`, `masks/openmvs`) or `<2.00%` for `masks_object`, or `>99.9%`, or median best score `<0.6` | Re-sweep prompt |
| SfM + turntable arc gate | `HARD STOP` | `<50%` registered, `0` verified pairs, `0` 3D points, board ref mismatch, or `COLLAPSED`/`BENT` | `--allow-bent` (arc/bent only) |
| Undistorted OpenMVS masks | `HARD STOP` | `count != N_undist`, dim mismatch, non-uint8/non-2D, `mid_px > 0`, or any `all-0`/`all-255` frame | None |
| OpenMVS refined mesh | `HARD STOP` | Missing or `<1 MB` `scene_refined_mesh.ply` | None |
| Metric scale (plate / board) | `HARD STOP` | Scale refused or `.scale.json` missing/unreadable (stops before TextureMesh/split/patch) | Inspect renders; rerun `--from scale` or `--plate` |
| CPU TextureMesh | `HARD STOP` | Missing OBJ/MTL/atlas, `0` faces, or failed UV/MTL-preserving mm scaling | None |
| Split sherds | `HARD STOP` | Damaged parent `.scale.json` or `0` kept components | None |
| Clamp patch crash | `HARD STOP` | `patch_clamp_holes.py` exits outside `(0, 3)` | None |
| Clamp patch rollback & topology | `WARN` / `NEEDS_EYE` | `rc == 3`, any rolled-back defect, non-watertight non-plate sherd, `non_manifold_edges > 0`, or `duplicate_faces > 0` (finishes all sherds; keeps clean sherds fetchable) | Manual review (`recon review` / UI) |

### 7. Non-Destructive Run Layout, Slurm Defaults & Job Registry
- `Rabati2025/<date>/<tree>/` stays strictly read-only (zero hardlink staging folders created inside it).
- Self-contained run tree under `Photogrammetry/runs/<YYYYMMDD-HHMM>_<git7>_<tag>/`: `run.json`, `submit.sbatch`, `scripts/` (immutable snapshot), `logs/`, `work/` (intermediates: `masks/`, `database.db`, `sparse/`, `dense/`, `plate-scale-<jobid>/`, `mesh_mm/`, `texture_cpu_work/`, `texture_mm_final/`, `split_sherds_mm/`, `patched/`), `out/` (`run_summary.json`, `qa_manifest.json`, `records/`, `renders/`), `keep/`.
- Every submit goes through `new_run.sh` (enforcing the `95%` inode stop and appending to `Photogrammetry/runs/index.tsv`), exporting `PR_SPARTAN_RUN=<RUN_DIR>` and `PR_SPARTAN_TICKET=maintenance/capture-<date>-<tree>` (satisfying `spartan_closeout.py:374-415` without changing the shared shim; explicit `--ticket <path>` overrides verbatim).
- **Tightened Slurm defaults** (from Ticket 02 `MaxRSS` & wall-time measurements):
  - `sam3`: `32G / 0:35:00`
  - Default combined `sfm+mvs`: `64G / 2:00:00` (avoids queuing twice for a GPU)
  - Standalone `sfm` (resume): `64G / 1:30:00`
  - Standalone `mvs` (`recon resume --from mvs`, OpenMVS only): `48G / 1:00:00`
  - `scale`: `32G / 0:30:00`
  - `post` (texture + split + patch + QA + depth cleanup): `32G / 0:45:00`

### 8. Local Web UI (`recon ui`) & SSH Resilience
- **Stack:** FastAPI + `uvicorn` bound strictly to `127.0.0.1:8765` (configurable `--port`, `--no-open`), serving static HTML/CSS/vanilla JS (zero Node/npm build step; clean Windows PowerShell launch and `Ctrl+C` exit).
- **Four views:** (1) Captures & Run (zero-switch default button, collapsible Advanced drawer, dry-run preview); (2) Run Status (5 plain-English stage cards, scale provenance, defect totals, manual Refresh + opt-in `>=60 s` active/visible auto-refresh); (3) Before/After QA Gallery (flat-picture first per `docs/agents/visual-qa.md`, scene strip, `FAIL`/`NEEDS_EYE`/`WARN` first, separated base plate, lightbox close-ups, Fetch / Open folder / on-demand `stage_pair.py` / local `qa_review.json` + opt-in `runs/index.tsv` sync); (4) CLI Preview (`--dry-run`, plain-English `status`, `status --json`).
- **REST API:** `GET /api/doctor`, `GET /api/captures`, `POST /api/captures/refresh`, `GET /api/runs`, `GET /api/runs/{run_id}`, `POST /api/runs/dry-run`, `POST /api/runs`, `POST /api/runs/{run_id}/refresh`, `POST /api/runs/{run_id}/resume`, `POST /api/runs/{run_id}/fetch`, `POST /api/runs/{run_id}/open-folder`, `POST /api/runs/{run_id}/stage-visual-qa`, `PUT /api/runs/{run_id}/review`, `POST /api/runs/{run_id}/sync-verdict`, and path-traversal-guarded `GET /artifacts/{run_id}/{path}`.
- **SSH resilience (Windows OpenSSH `9.5p2` lacks ControlMaster):** single batched `ssh spartan 'bash -s'` per refresh (`squeue`, `sacct`, JSON records, `df --output=ipcent`); tar-over-SSH streaming for `fetch`; single `asyncio.Lock` serializing outbound SSH with `3 s` minimum cooldown; local cache under `artifacts/recon/.cache/`; exponential backoff (`15 s → 30 s → 60 s → 120 s`) on `kex_exchange_identification` with UI banner; opt-in `runs/index.tsv` verdict sync guarded by `flock` on `Photogrammetry/runs/.index.lock`.

---

## Testing Decisions

Tests assert **external behavior and contracts** (CLI stdout/exit codes, JSON schemas, HTTP status codes, gate pass/refuse decisions, physical mesh metrics, rendered QA pictures), not internal helper structure. Prior art: `pipeline/tests/test_hole_patch.py` (`unittest` + subprocess CLI assertions) and the Ticket 05 prototype smoke checks (HTTP routes, traversal `404`, JSON assertions).

All three verification seams agreed in Ticket 06 are required before calling v1 done:

1. **Seam 1 — Local unit/contract & `--dry-run` parity tests:**
   - Pydantic schema validation for `run_summary.json`, `qa_manifest.json`, and `qa_review.json` (including atomic write and `fetch` preserving `qa_review.json`).
   - `--dry-run` command/Slurm parity across 2025 blue, 2026 grey, `<tree>` vs `<date>/<tree>`, `--from <stage>`, and `--advanced` flags (`--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--plate`, `--allow-bent`, `--ticket`), confirming exact `new_run.sh`, tightened Slurm resources, and `PR_SPARTAN_TICKET=maintenance/capture-<date>-<tree>`.
   - Gate unit tests: `d1c64b4` mask-aware floors (`0.50%` surface/measure vs `2.00%` object, `mid_px > 0`, `all-0`/`all-255`), `patch_rc=3 → WARN/NEEDS_EYE`, `duplicate_faces > 0 → WARN/NEEDS_EYE`, scale refusal hard stop.
   - Ticket 02 regression tests: `run_colmap.py` emits `--FeatureExtraction.num_threads`; grey-plate `is_plate_guess` classifies `D05-tidy`-like neutral-grey ~`190×130 mm` open-bottom plate as `PLATE` while leaving clay sherds as `SHERD`; `LIMIT_TYPES` accepts the two previously unwired YAML keys.
   - FastAPI UI contract tests (`TestClient`): all REST endpoints, path-traversal `404` outside `artifacts/recon/<run_id>/`, and SSH `asyncio.Lock` / `3 s` cooldown / backoff state transitions via mocked SSH runner.
2. **Seam 2 — Live Spartan end-to-end runs:**
   - Promote CPU OpenMVS `2.4.0` (`5811720`) to `/data/gpfs/projects/punim2657/tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/` and confirm `recon doctor` passes.
   - Submit **1 blue-plate (2025)** capture and **1 grey-plate (2026)** capture through `recon run` (zero flags), verifying every U16 handoff gate passes, real clay sherds come out watertight, `openmvs.cleanup.remove_depth_maps` ran cleanly, and `sacct` `State`/`ExitCode` + wall times are recorded in `run_summary.json`.
3. **Seam 3 — Rendered QA gallery & eye-check:**
   - Fetch both live runs with `recon fetch`, open them in `recon ui`, confirm `FAIL`/`NEEDS_EYE`/`WARN` sorting and separated base-plate cards (blue and grey), inspect rendered overviews and close-ups, save local `qa_review.json` verdicts, verify opt-in `runs/index.tsv` sync, and spot-check on-demand `stage_pair.py` staging into `C:/PR/visual-qa/`.

---

## Out of Scope

**Deferred to v2:**
- Multi-capture batch queue UX, concurrency caps, and aggregate `punim2657` file-quota guardrails.
- Deprecating or turning `MILo/scripts/run_tree.sh`, `pipeline/bin/pipeline_main.sh`, or ad-hoc `04_post.py` scripts into thin wrappers (done only after v1 proves parity on real captures).
- Native `capture/` prefix support in shared `C:/PR/scripts/spartan_closeout.py`.

**Permanent exclusions:**
- Any persistent daemon, runner, web server, watcher, or always-on connection on Spartan (Hard Rule 1).
- Modifying core reconstruction/patching algorithms (COLMAP, OpenMVS, SAM 3, `hole_patch.py` geometry logic).
- Cloud hosting, remote multi-user authentication, or public deployment.
- Downstream sherd reassembly (SfS++, GARF, TORA, agent assembly).

---

## Further Notes

- **Hard Rules:** All work obeys `C:/PR/AGENTS.md` Hard Rules 1–12 (no Spartan daemon, Spartan pull-only, nothing deleted without a read-back record, `95%` inode stop stays, heavy data never in git, no secrets, never edit over uncommitted work, no force-push).
- **Stage 4 tickets & staffing pass (2026-12-26):** Sliced into 7 vertical tickets under `issues/` (`07`–`13`). No repeating cross-ticket lane is needed; tickets are one-shot hand-overs:
  - `07`–`12` (local code + unit/mocked-SSH tests): `DeepSeek` (DSH Baton) with a per-ticket hidden acceptance check under `C:/PR/artifacts/dsh-handover/recon-tool-<NN>/accept.py` written before each hand-over (`07` & `08` open at the frontier in parallel).
  - `13` (CPU OpenMVS copy, 1 blue + 1 grey live Spartan capture, `recon ui` conservator eye-check, `U16` write-back): `Lead` (Seams 2 & 3).
- **Closing the loop:** Once Seams 1–3 pass on the 1 blue-plate and 1 grey-plate live Spartan captures, record the run IDs, wall times, and conservator eye-check verdict back into `C:/PR/intent/U16-shortest-route-to-one-reassembled-pot.md`.
