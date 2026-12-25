# 03: Decide CLI verbs, run schema, and stage handoff gates

**Answers:** U16

**Type:** grilling

**Status:** resolved

**Blocked by:** 01

## Question

Decide the unified contract shared by the laptop CLI, agent skill wrapper, and local web UI:

1. **CLI command surface & naming:** Exact command name (e.g. `recon`) and verbs (`run`, `status`, `fetch`, `resume`, `review`, `list`/`captures`, `doctor`), default behavior (zero remembered flags), and `--advanced` / override flags (`--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--plate blue|grey|board`, `--tag`, `--from`, `--dry-run`, `--json`).
2. **Structured run & QA contract:** Exact JSON schema for `run_summary.json` (run id, git commits for `pottery-photogrammetry` and `MILo`, job IDs, stage states, scale provenance, defect counts, topology checks) and `qa_manifest.json` (overview + close-up renders, pass/warn/fail badges, `sherd_*.ply` paths) so CLI, agents, and web UI read one source of truth.
3. **Stage-to-stage handoff gates (U16):** Which checks refuse to proceed vs warn (photo count & naming, strict 1-ch `{0, 255}` binary masks with `mid_px=0` and no all-255/all-0 frames, turntable arc gate, seasonal plate/board scale acceptance, watertight/manifold check, duplicate-face check, `95%` punim2657 file-quota stop).
4. **Non-destructive run layout & Spartan job registry:** How each run maps to `<working area>/runs/<YYYYMMDD-HHMM>_<git7>_<tag>/`, how outputs avoid overwriting existing `work_colmap_openmvs/`, and how `PR_SPARTAN_TICKET` / `PR_SPARTAN_RUN` are passed cleanly.

## Answer

Decided with the conservator on 2026-12-26. This contract is the single source of truth shared by the laptop CLI (`recon`), the agent skill wrapper, and the local web UI (`localhost`).

### 1. CLI Command Surface (`recon`)

**Default route (zero remembered flags):** `recon run <date>/<tree>` submits:

`SAM 3 strict binary masks → COLMAP SfM (masks_measure, epipolar=4 px, strict arc/bent gate) → OpenMVS dense/refine (crop_to_roi=0, decimate=1) → auto-detected seasonal plate/board scale → CPU magenta TextureMesh → split sherds (--no-bridge-break) → clamp-hole patch (--textured-obj --seed-mode auto) → topology + visual QA renders`

| Verb | Purpose |
|---|---|
| `recon run <capture>` | Submit the full default route for `<date>/<tree>` (non-destructive) via `new_run.sh` + one-shot SSH. |
| `recon status [run_id]` | Show stage progress, Slurm job states, scale acceptance, and defect badges (latest run if omitted). |
| `recon fetch <run_id>` | Download `run_summary.json`, `qa_manifest.json`, QA renders, and clean/patched `sherd_*.ply` + `.scale.json` sidecars to `artifacts/`. |
| `recon resume <run_id> --from <stage>` | Re-run from `<stage>` onward using existing verified `work/` artefacts without overwriting prior `out/` records. |
| `recon review <run_id>` | Open the fetched QA gallery locally, or stage a pair/sherd into `C:/PR/visual-qa/` (`--visual-qa [--sherd <id>]`). |
| `recon captures` | List Rabati 2025/2026 photo trees, photo counts, detected season/plate, and previous runs (cached one-shot SSH). |
| `recon doctor` | Pre-flight check: laptop SSH, Spartan tool paths (`sfm-4.2.1`, `openmvs-2.4.0-colmap4.2.1`, promoted `openmvs-2.4.0-colmap4.2.1-cpu`, `sam3`, `envs/pipeline`), HF cache, and punim2657 quota. |
| `recon ui` | Launch the local laptop web UI on `localhost` backed by the same Python package and JSON contract. |

**Global flags:** `--json` (machine-readable output matching the schemas below), `--dry-run` (run local/Spartan pre-flight and print exact `new_run.sh` / Slurm jobs without submitting), `--verbose`.

**`--advanced` / override flags:** `--with-milo` (optional 3DGS via read-only `MILo`), `--with-colmap-mesh` (optional Delaunay/Poisson), `--unmasked` (baseline comparison only), `--plate auto|blue|gray|board`, `--tag <slug>`, `--from masks|sfm|mvs|scale|texture|split|patch|qa`, `--ticket <path>` (explicit research ticket for `PR_SPARTAN_TICKET`), `--epipolar-error <px>`, `--allow-bent` (explicit override of the strict turntable bent gate).

### 2. Structured Run & QA JSON Contract (`schema_version: "1.0"`)

Both files live under `<RUN_DIR>/out/` and are written atomically (temp file + rename) whenever a stage transitions or finishes.

#### `out/run_summary.json`

```json
{
  "schema_version": "1.0",
  "run_id": "20261226-1400_abcdef1_default",
  "capture": "16062025/A01",
  "tag": "default",
  "created_utc": "2026-12-26T03:00:00Z",
  "updated_utc": "2026-12-26T06:15:00Z",
  "overall_status": "PASS | RUNNING | PENDING | WARN | NEEDS_EYE | FAILED | CANCELLED",
  "git": {
    "photogrammetry_commit": "abcdef1...",
    "milo_commit": "2320f16...",
    "seasonal_plates_rev": "4a2563a3..."
  },
  "ticket": {
    "spartan_ticket": "maintenance/capture-16062025-A01",
    "capture_ticket": "capture/16062025-A01"
  },
  "paths": {
    "run_dir": "/data/gpfs/projects/punim2657/Photogrammetry/runs/<run_id>",
    "work_dir": "<run_dir>/work",
    "images_dir": "/data/gpfs/projects/punim2657/Rabati2025/16062025/A01",
    "records_dir": "<run_dir>/out/records",
    "renders_dir": "<run_dir>/out/renders",
    "sherds_dir": "<run_dir>/work/patched"
  },
  "options": { "plate": "auto", "with_milo": false, "with_colmap_mesh": false, "unmasked": false, "epipolar_error": 4, "allow_bent": false, "from_stage": "masks" },
  "stages": {
    "masks":  { "job_id": "37700001", "state": "COMPLETED", "exit_code": "0:0", "started_utc": "...", "finished_utc": "...", "elapsed_s": 438, "gate_status": "PASS", "gate_messages": [], "artifacts": [] },
    "sfm":    { "...": "same schema" },
    "mvs":    { "...": "same schema" },
    "scale":  { "...": "same schema" },
    "post":   { "...": "same schema (texture, split, patch, qa)" }
  },
  "scale": {
    "mode": "blue | gray | board",
    "accepted": true,
    "mm_per_unit": 394.945145,
    "source": "blue base plate",
    "caveat": "...",
    "disagreement_pct": 0.4,
    "sidecar_path": "<run_dir>/work/mesh_mm/scene_refined_mesh_mm.scale.json"
  },
  "defects": {
    "patch_exit_code": 0,
    "n_components": 11,
    "n_sherds": 10,
    "n_plate_components": 1,
    "total_kept": 31,
    "total_repaired": 30,
    "total_failed": 0,
    "total_rolled_back": 0,
    "total_skipped_magenta": 25,
    "n_non_watertight_sherds": 0,
    "n_duplicate_face_sherds": 0
  }
}
```

Optional stage keys `colmap_mesh` and `milo` are included inside `stages` only when `--with-colmap-mesh` or `--with-milo` is set.

#### `out/qa_manifest.json`

Aligned with existing `a01v2_mesh_summary.json` fields so the CLI, agents, and local web UI read one structure without re-parsing logs:

```json
{
  "schema_version": "1.0",
  "run_id": "20261226-1400_abcdef1_default",
  "capture": "16062025/A01",
  "overall_badge": "PASS | WARN | NEEDS_EYE | FAIL",
  "scene_renders": {
    "camera_ring": "out/renders/sfm_camera_ring.png",
    "sam3_overlays": "out/renders/sam3_overlays_sample.png",
    "plate_fit": ["out/renders/base_dense_face.png", "out/renders/base_dense_side.png"],
    "scene_photo_overview": "out/renders/scene_photo_overview.png"
  },
  "sherds": [
    {
      "sherd_id": "sherd_02",
      "stem": "sherd_02_comp001",
      "is_plate_guess": false,
      "badge": "PASS | WARN | NEEDS_EYE | FAIL",
      "badge_reasons": [],
      "before_ply": "work/split_sherds_mm/sherd_02_comp001.ply",
      "patched_ply": "work/patched/sherd_02_comp001_patched.ply",
      "scale_json": "work/patched/sherd_02_comp001_patched.scale.json",
      "patch_json": "work/patched/sherd_02_comp001_patched.json",
      "vertices_before": 0, "faces_before": 0,
      "vertices_after": 0,  "faces_after": 0,
      "watertight_before": false, "watertight_after": true,
      "non_manifold_edges": 0, "duplicate_faces": 0,
      "extent_mm": [0.0, 0.0, 0.0],
      "seed_mode": "texture_magenta",
      "mag_faces": 0,
      "n_kept_defects": 0, "n_repaired": 0, "n_failed": 0, "n_rolled_back": 0,
      "patch_quality": { "interior_vertices": 0, "chord_vertices": 0, "new_edge_med_mm": 0.0, "new_edge_p90_mm": 0.0, "new_edge_max_mm": 0.0, "fold120_chord": 0, "fold120_away": 0, "dihedral_p90_chord_deg": 0.0, "dihedral_p90_away_deg": 0.0 },
      "renders": {
        "overview": "out/renders/overview_sherd_02.png",
        "kept_closeups": [],
        "skipped_closeups": [],
        "dark_luma_closeups": []
      }
    }
  ],
  "visual_qa_bundle": null
}
```

### 3. Stage-to-Stage Handoff Gates (`U16`)

Every gate records its status and reason in `run_summary.json` under `stages.<stage>.gate_messages`.

| Boundary / Gate | Action | Refusal / Warning Condition | Override |
|---|---|---|---|
| Pre-submit inode quota (`punim2657`) | `WARN` / `HARD STOP` | `>=80%` WARN; `>=95%` HARD STOP (`new_run.sh`, Hard Rule 4). | **None** |
| Pre-submit repo & tools | `HARD STOP` | Dirty Spartan checkout, or missing `sfm-4.2.1`, `openmvs-2.4.0-colmap4.2.1`, promoted `openmvs-2.4.0-colmap4.2.1-cpu`, `sam3`, `envs/pipeline`, or HF SAM 3 cache. | None |
| Photo input | `HARD STOP` / `WARN` | Missing dir or `<10` JPGs → HARD STOP; `10..19` JPGs → WARN. | None |
| Raw SAM 3 masks | `HARD STOP` | `count != N`, bad shape/dtype, `mid_px > 0`, any `all-0` or `all-255` frame in `masks_object`/`masks_measure`, median coverage outside `1.5–15.0%`, or median best score `<0.6`. | Re-sweep prompt |
| SfM + turntable arc gate | `HARD STOP` | `<50%` registered, `0` verified pairs, `0` 3D points, board ref mismatch, or `COLLAPSED`/`BENT`. | `--allow-bent` (arc/bent only) |
| Undistorted OpenMVS masks | `HARD STOP` | `count != N_undist`, dim mismatch, non-uint8/non-2D, `mid_px > 0`, or any `all-255`/`all-0` frame. | None |
| OpenMVS refined mesh | `HARD STOP` | Missing or `<1 MB` `scene_refined_mesh.ply`. | None |
| Metric scale (plate / board) | `HARD STOP` | Scale refused or `.scale.json` missing/unreadable — stops before TextureMesh/split/patch. | Inspect renders; rerun `--from scale` or `--plate` |
| CPU TextureMesh | `HARD STOP` | Missing OBJ/MTL/atlas, `0` faces, or failed UV/MTL-preserving mm scaling. | None |
| Split sherds | `HARD STOP` | Damaged parent `.scale.json` or `0` kept components. | None |
| Clamp patch crash | `HARD STOP` | `patch_clamp_holes.py` exits outside `(0, 3)`. | None |
| Clamp patch rollback & topology | `WARN` / `NEEDS_EYE` | `patch_clamp_holes.py` `rc == 3`, any rolled-back defect, non-watertight non-plate sherd, `non_manifold_edges > 0`, or `duplicate_faces > 0`. Finishes all sherds, badges affected sherd(s) and run, and keeps clean sherds fetchable. | Manual review (`recon review`) |

### 4. Non-Destructive Run Layout & Spartan Job Registry

- **Photo archive stays strictly read-only:** `/data/gpfs/projects/punim2657/Rabati2025/<date>/<tree>/` is never written to, and no hardlink staging folders (like `A01_v2` or `M04_smoke20261225`) are created there.
- **Self-contained run tree:**
  ```text
  /data/gpfs/projects/punim2657/Photogrammetry/runs/<YYYYMMDD-HHMM>_<git7>_<tag>/
    run.json                 # written by new_run.sh
    submit.sbatch            # exact entrypoint submitted
    scripts/                 # immutable snapshot of generated stage scripts
    logs/                    # Slurm logs + job_status.log
    work/                    # all intermediates (disposable after closeout)
      masks/  database.db  sparse/  dense/
      plate-scale-<jobid>/  mesh_mm/
      texture_cpu_work/  texture_mm_final/
      split_sherds_mm/  patched/
    out/                     # kept record
      run_summary.json  qa_manifest.json
      records/  renders/
    keep/
  ```
- **Job registry & `PR_SPARTAN_*`:** Every submit runs through `scripts/new_run.sh` (which enforces the `95%` inode stop and appends to `Photogrammetry/runs/index.tsv`), exporting `PR_SPARTAN_RUN=<RUN_DIR>`.
  - **Compatibility note (`C:\PR\scripts\spartan_closeout.py:374-415`):** `read_ticket_value()` only accepts `maintenance/<named-purpose>` or `<project>/.scratch/<effort>/issues/<n>-<slug>.md` — passing a bare `capture/<date>-<tree>` raises `CloseoutError`. In v1 (zero changes to the shared shim), everyday runs pass `PR_SPARTAN_TICKET=maintenance/capture-<date>-<tree>` to `new_run.sh` / `spartan-sbatch` and record `"capture_ticket": "capture/<date>-<tree>"` in `run_summary.json`. Explicit `--ticket <path>` passes that research ticket verbatim. A future optional update to `spartan_closeout.py` may allow a native `capture/` prefix.

## Comments
