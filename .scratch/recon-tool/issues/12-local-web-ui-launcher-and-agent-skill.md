# 12: Local web UI (recon ui), PowerShell launcher & thin agent SKILL.md

**What to build:** Production laptop-only web UI (`recon ui` on `127.0.0.1:8765`) built with FastAPI + static HTML/CSS/vanilla JS (zero Node build), a one-click Windows PowerShell launcher (`scripts/recon-ui.ps1`), and one thin agent skill (`skills/recon/SKILL.md`) invoking `recon <verb> --json` with zero duplicated flag tables.

**Answers:** U16

**Blocked by:** 08, 09, 11

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-26)
**Branch:** 12-local-web-ui-launcher-and-agent-skill, in /c/PR/worktrees/pottery-photogrammetry/12
**Worker:** DeepSeek


**Budget:** 8

**Hand-over:** DeepSeek: C:/PR/artifacts/dsh-handover/recon-tool-12/accept.py

## Files & modules

- `recon/ui/__init__.py`
- `recon/ui/server.py` (`create_app(...)` FastAPI factory with injectable SSH/service deps for testing)
- `recon/ui/static/index.html`
- `recon/ui/static/style.css`
- `recon/ui/static/app.js`
- `recon/cli.py` (register `ui [--port 8765] [--no-open]`)
- `scripts/recon-ui.ps1` (thin one-click Windows PowerShell launcher)
- `skills/recon/SKILL.md` (thin agent skill delegating flags to `recon --help`)
- `recon/tests/test_ui_api.py` (FastAPI `TestClient` suite)

## Approach & traps

1. **Strict local binding & lifecycle:** Bind `uvicorn` strictly to `127.0.0.1` (default port `8765`, configurable `--port`, `--no-open` skips `webbrowser.open`), exiting cleanly on `Ctrl+C`. Zero Node/npm build step; zero external CDN dependencies (must work offline).
2. **All REST endpoints (`spec.md` §8):**
   - `GET /api/doctor`
   - `GET /api/captures`, `POST /api/captures/refresh`
   - `GET /api/runs`, `GET /api/runs/{run_id}`
   - `POST /api/runs/dry-run`, `POST /api/runs`
   - `POST /api/runs/{run_id}/refresh`, `POST /api/runs/{run_id}/resume`
   - `POST /api/runs/{run_id}/fetch`, `POST /api/runs/{run_id}/open-folder`, `POST /api/runs/{run_id}/stage-visual-qa`
   - `PUT /api/runs/{run_id}/review`, `POST /api/runs/{run_id}/sync-verdict`
   - `GET /artifacts/{run_id}/{path:path}` — resolve strictly inside `artifacts/recon/<run_id>/`; reject `..`, drive letters, backslashes escaping root, symlinks escaping root, and unknown `run_id` with HTTP **`404`**.
3. **Four UI views (vanilla JS, matching Ticket 04 & approved Ticket 05 prototype):**
   - **Captures & Run:** Rabati 2025/2026 capture list, photo counts, `2025 blue` / `2026 gray` badges, search/filter, manual Refresh button, zero-switch primary **Run default pipeline** button, collapsible **Advanced** drawer (`--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--plate`, `--tag`, `--from`, `--ticket`, `--epipolar-error`, `--allow-bent`), and **Dry-run preview**.
   - **Run Status:** 5 plain-English stage cards (`1. Masks`, `2. Camera solve`, `3. Dense mesh`, `4. Scale`, `5. Texture / split / patch / QA`, plus optional `COLMAP mesh` / `MILo 3DGS` cards when enabled), scale provenance, defect totals, manual Refresh **by default**, opt-in **`>=60 s`** auto-refresh active **only** while a job is `PENDING`/`RUNNING` **and** `document.visibilityState === "visible"`, and a visible rate-limit backoff banner when `retry_after_s` is returned.
   - **Before/After QA Gallery:** Flat-picture first (`docs/agents/visual-qa.md`), scene strip (camera ring, SAM 3 overlays, plate fit, scene overview), per-sherd cards sorted **`FAIL` / `NEEDS_EYE` / `WARN` first** with base-plate components (`is_plate_guess` or `role_overrides`) clearly separated last, zoomable lightbox (overview, kept/skipped magenta, dark-luma close-ups), **Fetch sherds**, **Open folder (MeshLab)**, **Stage in visual-qa**, local `qa_review.json` verdict/notes editor, and explicit opt-in **"Sync verdict to Spartan `runs/index.tsv`"** button.
   - **CLI Preview:** Side-by-side preview of `recon run --dry-run`, plain-English `recon status`, and `recon status --json`.
4. **Thin launcher & skill:**
   - `scripts/recon-ui.ps1`: launches `recon ui` cleanly from Windows PowerShell (with clear message if `recon` is not yet installed via `pip install -e`).
   - `skills/recon/SKILL.md`: short frontmatter + workflow rules instructing agents to call `recon <verb> --json`, use `--dry-run` before live submits, and check `recon --help` for flags (never duplicate the full option table).

## Edge cases

- Path traversal probes (`../`, `%2e%2e/`, absolute path, backslash traversal) on `/artifacts/{run_id}/{path}` and `{run_id}` API routes -> HTTP `404` / `400`.
- Rate-limited SSH response (`kex_exchange_identification`) -> API returns structured backoff info (`retry_after_s`), UI shows banner instead of hanging or crashing.
- Auto-refresh checkbox OFF by default; when ON, stops polling if tab is hidden or no job is `PENDING`/`RUNNING`.
- `PUT /api/runs/{run_id}/review` saves local `qa_review.json` without calling `sync-verdict`.
- `GET /` serves `index.html`; static JS/CSS load cleanly with HTTP `200` and zero console errors.

## What must not change

- Throwaway `artifacts/recon-tool-proto/` (do not edit or commit anything under `artifacts/`).
- No external hosting, no authentication layer, no binding to `0.0.0.0`.
- No Spartan daemon or background watcher.

## Boundary

Edit **only** inside `C:/PR/worktrees/pottery-photogrammetry/12`. Do not leave any background server running when checks finish.

## Checks & acceptance criteria

Run from the worktree root:
```bash
python -m unittest discover -s recon/tests -p test_ui_api.py -v
```

- [ ] `recon ui [--port 8765] [--no-open]` binds strictly to `127.0.0.1` and serves static HTML/CSS/vanilla JS (zero Node build, zero CDN deps).
- [ ] All REST endpoints listed in `spec.md` §8 work via FastAPI `TestClient` with mocked SSH/service deps.
- [ ] Path-traversal probes on `/artifacts/{run_id}/{path}` return HTTP `404`.
- [ ] Rate-limit backoff (`retry_after_s`), manual Refresh default, opt-in `>=60 s` active/visible auto-refresh, `FAIL`/`NEEDS_EYE`/`WARN`-first sorting, separated base plates, and explicit opt-in `sync-verdict` are implemented and verified.
- [ ] `scripts/recon-ui.ps1` and thin `skills/recon/SKILL.md` exist (no duplicated CLI flag table in `SKILL.md`).
- [ ] `test_ui_api.py` passes locally.
- [ ] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.

## Comments
