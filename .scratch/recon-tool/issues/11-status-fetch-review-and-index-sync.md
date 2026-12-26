# 11: recon status, tar-over-SSH recon fetch, recon review & index.tsv sync

**What to build:** Complete the remaining laptop CLI verbs around live runs: batched single-SSH `recon status`, single-connection tar-over-SSH `recon fetch` preserving local reviews, and `recon review` for opening fetched folders in MeshLab, staging on-demand into `C:/PR/visual-qa/`, saving local `qa_review.json` verdicts/notes, and explicitly opt-in `flock`-guarded syncing to Spartan `Photogrammetry/runs/index.tsv`.

**Answers:** U16

**Blocked by:** 08, 09

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-26)
**Branch:** 11-status-fetch-review-and-index-sync, in /c/PR/worktrees/pottery-photogrammetry/11
**Worker:** DeepSeek


**Budget:** 5

**Hand-over:** DeepSeek: C:/PR/artifacts/dsh-handover/recon-tool-11/accept.py

## Files & modules

- `recon/status.py` (`get_status`, `list_runs`, plain-English formatter)
- `recon/fetch.py` (`fetch_run` tar-over-SSH extractor into `artifacts/recon/<run_id>/`)
- `recon/review.py` (`load_review`, `save_review`, `open_run_folder`, `stage_visual_qa`, `sync_verdict_to_index`)
- `recon/cli.py` (register `status`, `fetch`, `review`)
- `recon/tests/test_status_fetch_review.py` (new `unittest` suite with mocked SSH & temp dirs)

## Approach & traps

1. **`recon status [run_id] [--json]`:** One batched `ssh spartan 'bash -s'` call collecting `squeue`, `sacct`, `out/run_summary.json`, `out/qa_manifest.json` (if present), and `df --output=ipcent`. If `run_id` is omitted, pick the latest run under `Photogrammetry/runs/`. Merge live Slurm state into the returned `RunSummary` without mutating Spartan files. Plain-English view prints 5-stage progress cards, scale provenance, defect counts, and inode quota.
2. **`recon fetch <run_id> [--json]`:** One single-connection SSH command streaming a tar archive of `out/` (`run_summary.json`, `qa_manifest.json`, `records/`, `renders/`) plus patched/unpatched `sherd_*.ply` & `.scale.json` sidecars from `work/patched/` and `work/split_sherds_mm/`. Extract safely (reject absolute paths and `..` members) into `artifacts/recon/<run_id>/`. **Never overwrite or delete an existing local `qa_review.json`.**
3. **`recon review <run_id>`:**
   - `--open-folder`: launches `explorer.exe` on `artifacts/recon/<run_id>/` (Windows-safe path handling; injectable launcher for tests).
   - `--visual-qa [--sherd <id>]`: on-demand call to `C:/PR/visual-qa/viewer/stage_pair.py` for side-by-side before/after or single view. Never auto-stage unasked; never overlay two candidate versions in the same space; pass clean replacement semantics per `docs/agents/visual-qa.md`.
   - `--verdict accept|needs-rerun|reject`, `--note <text>`, `--sherd-note <sherd_id>=<text>`, `--role-override <sherd_id>=PLATE|SHERD`: update `artifacts/recon/<run_id>/qa_review.json` atomically (`schema_version: "1.0"`).
   - `--sync-index`: **explicit opt-in only** (never automatic on save). Runs one-shot SSH script guarded by `flock` on `Photogrammetry/runs/.index.lock` that updates **only** `verdict` and `human_note` columns for the exact matching `runid` row in `Photogrammetry/runs/index.tsv`, leaving every other column and row byte-identical. Reject tabs/newlines in `human_note` (replace with spaces or validate cleanly).

## Edge cases

- Re-running `recon fetch` when `qa_review.json` already exists -> local verdict/notes survive unchanged.
- Malicious tar member (`../escape`, `/etc/passwd`) -> rejected cleanly before extraction.
- `run_id` containing `..` or `/` -> rejected cleanly with non-zero exit / `ValueError`.
- `sync_verdict_to_index` when `run_id` is absent from `index.tsv` -> fails cleanly without appending or corrupting `index.tsv`.
- `human_note` containing tabs, newlines, or quotes -> safely sanitized/escaped so TSV columns never shift.
- `recon status` with zero runs -> clear plain-English message (and valid empty JSON with `--json`).
- `sync_verdict_to_index` updates `synced_to_index_utc` in local `qa_review.json` only after SSH exits `0`.

## What must not change

- `C:/PR/visual-qa/viewer/stage_pair.py`.
- Spartan `Photogrammetry/runs/index.tsv` schema, header, and unrelated rows/columns.
- No automatic `runs/index.tsv` write or automatic `visual-qa` staging.

## Boundary

Edit **only** inside `C:/PR/worktrees/pottery-photogrammetry/11`. Do not run live Spartan SSH/Slurm calls.

## Checks & acceptance criteria

Run from the worktree root:
```bash
python -m unittest discover -s recon/tests -p test_status_fetch_review.py -v
```

- [ ] `recon status [run_id] [--json]` uses a single batched SSH call, merges live Slurm state, and defaults to latest run.
- [ ] `recon fetch <run_id> [--json]` uses one tar-over-SSH stream, blocks path-traversal members, and preserves existing `qa_review.json`.
- [ ] `recon review` supports `--open-folder`, on-demand `--visual-qa`, atomic local `qa_review.json` updates, and explicit opt-in `flock`-guarded `runs/index.tsv` sync (updating only `verdict` + `human_note` for the matching row).
- [ ] All mocked-SSH unit tests pass locally.
- [ ] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.

## Comments
