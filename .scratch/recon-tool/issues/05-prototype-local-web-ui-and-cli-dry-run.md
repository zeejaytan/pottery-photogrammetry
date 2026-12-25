# 05: Prototype local web UI and CLI dry-run on A01_v2 data

**Answers:** U16

**Type:** prototype

**Status:** resolved

**Blocked by:** 03, 04

## Question

Build a cheap, throwaway prototype under `pottery-photogrammetry/artifacts/recon-tool-proto/` (gitignored, never merged as production code) using real fetched `A01_v2` records and renders (`artifacts/clamp-hole-patch/a01-v2/`):

1. A clickable local web UI mockup showing a capture list, default vs Advanced run drawer (mock submit), 5-stage progress cards, and the real `A01_v2` before/after QA gallery with watertight/manifold badges (`10/10` sherds, `sherd_05` rollback dedup result, `sherd_02` note).
2. Sample CLI output for `recon run --dry-run`, `recon status --json`, and plain-English `recon status` so both human ergonomics and agent consumption can be judged together.

**Stop/feedback bar:** Conservator reviews the prototype and notes what to simplify, drop, or add before locking the Stage 3 spec.

## Answer

Throwaway prototype built and verified on 2026-12-26 under gitignored `pottery-photogrammetry/artifacts/recon-tool-proto/` (never merged as production code).

### What was built

- **Local web UI (`http://127.0.0.1:8765`):** `server.py` (FastAPI + `uvicorn`, local mock — zero Spartan SSH or Slurm submissions), `proto_data.py` (dynamic `schema_version: "1.0"` builder), and static vanilla frontend `static/{index.html,style.css,app.js}` covering 4 views:
  1. **Captures & Run:** `16062025/A01` (177 photos), `03072025/M04`, `03072025/N01`, `18062026/D05` with auto-detected `2025 blue` / `2026 gray` / `board ref` pills, zero-switch default button, collapsible **Advanced** drawer, and live dry-run preview (`new_run.sh` + Slurm chain + `95%` inode-quota stop).
  2. **Run Status:** `A01_v2` completed run plus the three observed `M04`/`N01`/`D05` smoke-test runs (SAM 3 completed `0:0`, SfM→post pending), 5 plain-English stage cards, manual Refresh default + opt-in 60 s auto-refresh toggle, scale provenance (`394.945 mm/unit`, dense blue plate accepted, `0.66%` edge disagreement, sparse rejected `7.16%`), and defect summary.
  3. **QA Gallery (`A01_v2`):** Real renders served directly from `artifacts/clamp-hole-patch/a01-v2/{renders_flush,renders_flush_dedup}/` with zoomable lightbox (scene strip + overview/kept/skipped/dark/dedup sheets), per-sherd cards sorted **`NEEDS_EYE` first** (`sherd_02`: rollback id 2 `23.1 mm` `edge-does-not-continue` + repaired `0.44 mm` 1-triangle self-cap id 3; `sherd_05`: rollback id 3 `23.9 mm` `edge-does-not-continue` + verified `f2cd852` dedup fix from `95,047` faces / `145` dup faces → `94,902` faces / `0` dup faces, `watertight=True`), 8 `PASS` sherds (`10/10` sherds watertight, `0` duplicate faces), Blue Base Plate (`sherd_01`) separated last, **Open folder (MeshLab)**, **Preview visual-qa**, and local `qa_review.json` verdict/notes + mock `runs/index.tsv` sync.
  4. **CLI Preview:** Side-by-side `recon run 16062025/A01 --dry-run`, plain-English `recon status`, and `recon status --json` (`schema_version: "1.0"`).
- **CLI samples:** `sample_cli.py` + `cli_samples.md` (8,177 bytes).

### Verification

- `sample_cli.py` passed JSON contract assertions (`schema_version == "1.0"`, `n_sherds == 10`, `n_non_watertight_sherds == 0`, `n_duplicate_face_sherds == 0`).
- Smoke check returned HTTP `200` on all 11 `GET` routes (including real `renders_flush` & `renders_flush_dedup` PNGs) and `POST /api/runs/dry-run` (`18062026/D05` → `gray`, `6` jobs with `--with-colmap-mesh`); path-traversal probe returned `404`.
- `git status` confirmed zero files under `artifacts/` are tracked.

### Conservator feedback (2026-12-26)

Reviewed live on `http://127.0.0.1:8765`: *"it looks functional for now"* — accepted with no required simplifications, removals, or additions before Stage 3 (`/to-spec`). Remaining blocker before Ticket 06 / Stage 3 is Ticket 02 (`M04`/`N01`/`D05` smoke tests finishing).

## Comments
