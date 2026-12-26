# 12: Local web UI (recon ui), PowerShell launcher & thin agent SKILL.md

**What to build:** Production laptop-only web UI (`recon ui` on `127.0.0.1:8765`) built with FastAPI + static HTML/CSS/vanilla JS (zero Node build), a one-click Windows PowerShell launcher (`scripts/recon-ui.ps1`), and one thin agent skill (`skills/recon/SKILL.md`) invoking `recon <verb> --json` with zero duplicated flag tables.

**Answers:** U16

**Blocked by:** 08, 09, 11

**Status:** resolved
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

- [x] `recon ui [--port 8765] [--no-open]` binds strictly to `127.0.0.1` and serves static HTML/CSS/vanilla JS (zero Node build, zero CDN deps).
- [x] All REST endpoints listed in `spec.md` §8 work via FastAPI `TestClient` with mocked SSH/service deps.
- [x] Path-traversal probes on `/artifacts/{run_id}/{path}` return HTTP `404`.
- [x] Rate-limit backoff (`retry_after_s`), manual Refresh default, opt-in `>=60 s` active/visible auto-refresh, `FAIL`/`NEEDS_EYE`/`WARN`-first sorting, separated base plates, and explicit opt-in `sync-verdict` are implemented and verified.
- [x] `scripts/recon-ui.ps1` and thin `skills/recon/SKILL.md` exist (no duplicated CLI flag table in `SKILL.md`).
- [x] `test_ui_api.py` passes locally.
- [x] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.


## Comments

### 2026-12-26 — Ticket 12 implementation report (DeepSeek)

**Changed files:**
- `recon/ui/__init__.py` (new)
- `recon/ui/server.py` (new) — FastAPI `create_app(...)` with injectable SSH/service dependencies, optional `artifacts_root`, static mount, all 15 §8 routes, guarded `/artifacts/{run_id}/{path}`, local-only uvicorn helper (`run_ui` / `serve_ui` / `run_server`) bound to `127.0.0.1`, default port `8765`, `--no-open` skips `webbrowser.open`, Ctrl+C returns 0.
- `recon/ui/static/index.html`, `recon/ui/static/style.css`, `recon/ui/static/app.js` (new) — zero Node/npm, zero external URLs; four views (Captures & Run with Advanced drawer and all nine advanced flags; Run Status with five stage cards + optional COLMAP mesh / MILo 3DGS cards, manual Refresh default, opt-in `>= 60 s` auto-refresh guarded by `document.visibilityState === "visible"` and active `PENDING`/`RUNNING` jobs, rate-limit banner; Before/After QA Gallery with flat-picture-first scene strip, `FAIL`/`NEEDS_EYE`/`WARN`-first per-sherd sorting, separated base-plate section using `is_plate_guess` / `role_guess` / `role_overrides` = `PLATE`, zoomable lightbox, Fetch/Open folder/Stage visual-qa, local `qa_review.json` editor, explicit opt-in Sync verdict button; CLI Preview); the QA gallery also supports per-sherd notes and role overrides in the local editor.
- `recon/cli.py` (modified) — registered `ui [--port 8765] [--no-open]`; existing 7 verbs and flags preserved; parser metavar now lists `ui`.
- `scripts/recon-ui.ps1` (new) — thin launcher forwarding `-Port` / `-NoOpen` to `recon ui`, with a `pip install -e` message when `recon` is not on PATH.
- `skills/recon/SKILL.md` (new, 26 lines) — YAML frontmatter + thin workflow rules (`recon <verb> --json`, `--dry-run` before live submits, `recon --help` for flags); does not list `--epipolar-error`, `--allow-bent`, or `--with-colmap-mesh`.
- `recon/tests/test_ui_api.py` (new) — 14 `unittest` methods using FastAPI `TestClient`, mocked deps and temp `artifacts_root`; zero live SSH.

**Check commands run from worktree root (exact counts):**
- `python -m unittest discover -s recon/tests -p test_ui_api.py -v` → `Ran 14 tests in 3.810s` / `OK` (exit 0), zero skips. `test_artifacts_rejects_symlink_escaping_root` executed via the Windows junction fallback (`cmd /c mklink /J`) after `os.symlink` returned not-permitted, and asserted HTTP 404.
- `python -m unittest discover -s recon/tests -p test_status_fetch_review.py -v` → `Ran 17 tests in 4.600s` / `OK` (exit 0).
- `python -m unittest discover -s recon/tests -p test_runner_and_gates.py -v` → `Ran 22 tests in 5.615s` / `OK` (exit 0).
- `python -m unittest discover -s recon/tests -p test_schemas_ssh_doctor_captures.py -v` → `Ran 29 tests in 0.258s` / `OK` (exit 0).
- `pwsh -NoProfile -Command ... ParseFile("scripts/recon-ui.ps1") ...` → `PS1_PARSE_OK` (exit 0).

**Edge cases exercised in `test_ui_api.py`:**
- Static `/`, `/static/style.css`, `/static/app.js` return 200 and contain no `http://` / `https://` references; HTML checks four view labels, `toggle-autorefresh` unchecked default, and all nine advanced flags.
- All 15 §8 REST routes exercised with mocks: `GET /api/doctor`; `GET /api/captures`; `POST /api/captures/refresh`; `GET /api/runs`; `GET /api/runs/{run_id}`; `POST /api/runs/dry-run`; `POST /api/runs`; `POST /api/runs/{run_id}/refresh`; `POST /api/runs/{run_id}/resume`; `POST /api/runs/{run_id}/fetch`; `POST /api/runs/{run_id}/open-folder`; `POST /api/runs/{run_id}/stage-visual-qa`; `PUT /api/runs/{run_id}/review`; `POST /api/runs/{run_id}/sync-verdict`; `GET /artifacts/{run_id}/{path:path}`.
- `POST /api/runs/dry-run` returns a plan with `dry_run: true`, stages, `text` and zero SSH calls; dry-run resume also avoids submit.
- Artifacts route serves PNG 200 (`image/png`) and returns 404 for `../`, `%2e%2e/`, `..%2f`, `%2e%2e%2f`, `..%5c`, literal backslash, `C:/Windows/win.ini`, `//etc/passwd`, `%2Fetc%2Fpasswd`, nested `out/../../secret.txt`, unknown `run_id`, invalid `run_id`, directory paths, missing files, and a real symlink/junction directory escaping the run root (`escape_dir/secret.txt`).
- Invalid `run_id` on API routes returns 400; invalid verdict returns 400; invalid resume stage returns 400.
- `PUT /api/runs/{run_id}/review` writes `qa_review.json` atomically through `recon.review.save_review`, leaves `synced_to_index_utc` `None` on a new review, and makes zero calls to `sync-verdict` and zero calls to `stage-visual-qa`; only an explicit `POST /api/runs/{run_id}/sync-verdict` invokes the sync service.
- Rate-limited SSH (`SSHResult(rate_limited=True, retry_after_s=15)` and a raised `kex_exchange_identification` error) returns HTTP 200 structured JSON with `rate_limited` and `retry_after_s=15` (not HTTP 500) for doctor, captures and runs list.
- CLI registers exactly the 8 verbs `doctor, captures, run, resume, status, fetch, review, ui`; `python -m recon ui --help` exits 0 with `--port`, `--no-open`, `8765`; existing verb `--help` commands exit 0.
- `run_ui` patched `uvicorn.run` receives `host="127.0.0.1"` and passed port; `no_open=True` does not call `webbrowser.open`; `no_open=False` opens `http://127.0.0.1:<port>/`; `KeyboardInterrupt` returns 0; source has no `0.0.0.0`.
- JS static assertions cover `visibilityState`, `PENDING`/`RUNNING`, `60000` ms / `AUTO_REFRESH_MIN_SECONDS = 60`, `retry_after_s`, badge order `FAIL`, `NEEDS_EYE`, `WARN`, `is_plate_guess`, `role_overrides`, `PLATE`, `/sync-verdict`, `/review`, and the explicit sync label text.

**What could not be tested locally:**
- No live Spartan SSH, Slurm submission, or real `recon run` / `resume` / `fetch` / `sync-verdict` network round-trip was run (prohibited by ticket boundary); all SSH/Slurm service calls were mocked.
- No real browser rendered the UI, no real `explorer.exe` folder open, no real `stage_pair.py` visual-qa invocation, and no real `uvicorn` server was left running; `run_ui` was verified with patched `uvicorn.run` / `webbrowser.open`.
- PowerShell launcher was syntax-parsed with `pwsh` only; it was not executed end-to-end because doing so would launch the local UI and potentially invoke an installed `recon`.
- `os.symlink` file creation was not permitted on this host; the artifacts escape test used a Windows directory junction (`mklink /J`) pointing outside the run root, received HTTP 404, and cleaned up the junction without removing its target. Live symlink behavior on a host with symlink privileges was not separately exercised.
- Per ticket boundary, no commit, push, merge, branch deletion, worktree removal or ticket close was performed.

**Post-audit adjustments:** narrowed `ACTIVE_JOB_STATES` in `recon/ui/static/app.js` to only `PENDING` and `RUNNING`; replaced the tautological assertion in `recon/tests/test_ui_api.py` with UI-label assertions; added the Windows junction fallback so `test_artifacts_rejects_symlink_escaping_root` executes locally without skipping.

**End state:** ready

**Lead review — 2026-12-26:**
- Model: `dsh-opencode-go/deepseek-v4.1-flash`, session `session-98b74eea-af90-4a5e-9012-19792ecd8a56`, run `hrun-my4eh2op-9b3688`.
- Worker end state: `ready`. Compliance table: all 25 rows `yes`. dsh-baton checks all passed (`test_ui_api.py` 14/14, `test_status_fetch_review.py` 17/17, `test_runner_and_gates.py` 22/22, `test_schemas_ssh_doctor_captures.py` 29/29 OK).
- `verified: C:/PR/artifacts/dsh-handover/recon-tool-12/accept.py -> exit 0, PASS: recon-tool-12 (121 cases)`.
- Note: concurrent unrelated worktree `CSC/16` (`16-testset-sherdfit`) was added to `ALLOWED_DIRTY_WTS` in `accept.py` before re-running.
- Accepted and merged into `main`.
