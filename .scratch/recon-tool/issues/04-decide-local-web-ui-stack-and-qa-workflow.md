# 04: Decide local web UI stack and QA review workflow

**Answers:** U16

**Type:** grilling

**Status:** resolved

**Blocked by:** None

## Question

Decide the architecture and conservator-facing UX of the local web UI (`localhost`) built alongside the CLI from day one:

1. **Stack & lifecycle:** Minimal, maintainable laptop-only stack (e.g. Python FastAPI/stdlib server + lightweight HTML/JS/CSS vs React/Vite) launched via `recon ui` on `localhost`, with zero external hosting and clean Windows PowerShell compatibility.
2. **Core screens & flows:**
   - Capture browser (Rabati 2025/2026 trees, photo count, previous runs, detected season/plate badge).
   - Run submission form: clean zero-switch default button + collapsible **Advanced** drawer (`--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--plate`, `--tag`, `--from`, dry-run preview showing exact Slurm jobs before submitting).
   - Live run status dashboard: plain-English stage cards (`masks → sfm → mvs → scale → texture/split/patch → QA`), updated via **on-demand / throttled one-shot SSH** (`squeue`/`sacct` + status JSON, obeying Hard Rule 1: zero daemon on Spartan and respectful of Spartan SSH rate limits).
   - Before/after QA gallery: photo-textured and grey-clay overviews + close-ups of every kept/skipped magenta spot, pass/warn/fail badges, one-click **Fetch sherds**, **Open folder for MeshLab**, and optional **Stage in visual-qa** (`C:/PR/visual-qa/`) for 3D orbit/overlay inspection.
3. **SSH resilience:** Single-connection multiplexing / tar streaming / caching so browsing captures and refreshing status never triggers Spartan `kex_exchange_identification` rate-limit resets.

## Answer

Decided with the conservator on 2026-12-26. Built alongside the `recon` CLI from day one, strictly on the laptop (`127.0.0.1`), reading and writing the same `schema_version: "1.0"` JSON contract settled in Ticket 03.

### 1. Stack & Lifecycle (`recon ui`)

- **Backend:** Python **FastAPI + `uvicorn`** bound strictly to `127.0.0.1:8765` (configurable `--port`, `--no-open`). Verified installed on laptop Python `3.13.2` (`fastapi`, `uvicorn`, `pydantic`, `pyyaml`). Shares the exact Pydantic schemas and runner helpers with the `recon` CLI inside `pottery-photogrammetry`.
- **Frontend:** Clean static HTML/CSS/vanilla JS served by FastAPI — **zero Node/npm build step**, works directly from Windows PowerShell, opens the default browser automatically, and exits cleanly on `Ctrl+C`.
- **Local REST API:**
  - `GET /api/doctor` — laptop SSH, Spartan tool paths, HF cache, and `punim2657` quota status.
  - `GET /api/captures` / `POST /api/captures/refresh` — serve cached capture list or refresh via one-shot SSH.
  - `GET /api/runs` / `GET /api/runs/{run_id}` — list runs and return combined `run_summary.json`, `qa_manifest.json`, and local `qa_review.json`.
  - `POST /api/runs/dry-run` / `POST /api/runs` — preview exact `new_run.sh` / Slurm jobs & inode quota, then submit.
  - `POST /api/runs/{run_id}/refresh` / `POST /api/runs/{run_id}/resume` — batched one-shot SSH status update or `--from <stage>` resume.
  - `POST /api/runs/{run_id}/fetch` — tar-over-SSH stream of `out/`, `qa_manifest.json`, renders, and clean/patched `sherd_*.ply` + `.scale.json` sidecars into `artifacts/recon/<run_id>/`.
  - `POST /api/runs/{run_id}/open-folder` — open `artifacts/recon/<run_id>/` in Windows Explorer (`explorer.exe`) for MeshLab.
  - `POST /api/runs/{run_id}/stage-visual-qa` — on-demand staging into `C:/PR/visual-qa/` via `visual-qa/viewer/stage_pair.py`.
  - `PUT /api/runs/{run_id}/review` / `POST /api/runs/{run_id}/sync-verdict` — save local `qa_review.json`; explicit opt-in write to Spartan `Photogrammetry/runs/index.tsv`.
  - `GET /artifacts/{run_id}/{path}` — read-only local static mount scoped strictly inside `artifacts/recon/<run_id>/` (path-traversal guarded).

### 2. Core Screens & Flows

1. **Capture browser:** Rabati 2025/2026 trees, photo count, auto-detected season/plate badge (`2025 blue`, `2026 gray`, `board`), previous run badges, instant client-side search/filter, and manual **Refresh captures** button.
2. **Run submission form:** One zero-switch primary button (**Run default pipeline**) plus a collapsible **Advanced** drawer exposing Ticket 03's overrides (`--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--plate auto|blue|gray|board`, `--tag`, `--from`, `--ticket`, `--epipolar-error`, `--allow-bent`). Always offers a **Dry-run preview** showing the exact `new_run.sh` invocation, Slurm job chain, and `punim2657` inode quota before submitting.
3. **Live run status dashboard:** Five plain-English stage cards (`1. Masks`, `2. Camera solve`, `3. Dense mesh`, `4. Scale`, `5. Texture / split / patch / QA`, plus optional `COLMAP mesh` and `MILo 3DGS` cards when enabled), showing Slurm job ID, state, elapsed time, gate status/messages, scale provenance (factor + caveat + disagreement), and defect totals.
4. **Before/after QA gallery (flat-picture first, per `docs/agents/visual-qa.md`):**
   - **Scene strip:** camera ring plot, SAM 3 overlay sample, plate fit renders, and full-scene photo-textured overview.
   - **Per-sherd cards:** sorted with **`FAIL` / `NEEDS_EYE` / `WARN` first** and `is_plate_guess` components clearly labelled and visually separated. Shows before/after vertex/face counts, watertight/non-manifold/duplicate-face badges, kept/repaired/failed/rolled-back defect counts, and clickable lightbox close-ups (overview, kept magenta close-ups, skipped magenta close-ups, dark `luma<25` clusters).
   - **Action bar:** one-click **Fetch sherds**, **Open folder (MeshLab)**, and on-demand **Stage in visual-qa** (invokes `stage_pair.py` for side-by-side before/after or `single:` view; never overlays two candidate versions in the same space, never auto-stages unasked, and replaces the prior round's pairs when re-staging).

### 3. Conservator Verdict & Notes (`qa_review.json`)

Each run stores local eye-check state at `artifacts/recon/<run_id>/qa_review.json` (works offline, never overwritten by `fetch`):

```json
{
  "schema_version": "1.0",
  "run_id": "20261226-1400_abcdef1_default",
  "verdict": "accept | needs-rerun | reject",
  "human_note": "",
  "sherd_notes": { "sherd_02": "check rim cap in MeshLab" },
  "updated_utc": "2026-12-26T07:00:00Z",
  "synced_to_index_utc": null
}
```

- Writing `verdict` + `human_note` saves locally immediately.
- An explicit opt-in **"Sync verdict to Spartan `runs/index.tsv`"** button pushes those two columns into the matching `runid` row via a single one-shot SSH call guarded by `flock` on `Photogrammetry/runs/.index.lock` (never automatic; never touches any other column or row).

### 4. SSH Resilience & Hard Rule 1 Compliance

- **No daemon on Spartan (Hard Rule 1):** Zero persistent processes, servers, watchers, or always-on connections on Spartan.
- **Verified laptop SSH constraint:** `OpenSSH_for_Windows_9.5p2` reports `controlmaster false` / `controlpersist no` (no Unix-socket ControlMaster multiplexing on Windows OpenSSH). Therefore resilience relies on minimizing and serializing connections:
  - **One batched SSH call per refresh:** `ssh spartan 'bash -s'` collects `squeue`, `sacct`, `run_summary.json`, `qa_manifest.json` (if updated), and `df --output=ipcent` in a single connection.
  - **Tar-over-SSH streaming for `fetch`:** One SSH connection streams all requested records/renders/PLYs as a tarball extracted locally (never one `scp` per file).
  - **Manual Refresh by default + opt-in auto-refresh:** Auto-refresh is **OFF** by default; when toggled on, it polls at **`>=60 s`**, only while at least one job is `PENDING`/`RUNNING` **and** `document.visibilityState === "visible"`.
  - **Serialized lock, cache, and backoff:** A single `asyncio.Lock` serializes all outbound SSH calls with a `3 s` minimum cooldown between calls, local disk caching under `artifacts/recon/.cache/` (so browsing captures and inspecting fetched galleries make zero SSH calls), and exponential backoff (`15 s → 30 s → 60 s → 120 s`) on `kex_exchange_identification` rate-limit resets with a clear UI banner.

## Comments
