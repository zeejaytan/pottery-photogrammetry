# 11: recon status, tar-over-SSH recon fetch, recon review & index.tsv sync

**What to build:** Complete the remaining laptop CLI verbs around live runs: batched single-SSH `recon status`, single-connection tar-over-SSH `recon fetch` preserving local reviews, and `recon review` for opening fetched folders in MeshLab, staging on-demand into `C:/PR/visual-qa/`, saving local `qa_review.json` verdicts/notes, and explicitly opt-in `flock`-guarded syncing to Spartan `Photogrammetry/runs/index.tsv`.

**Answers:** U16

**Blocked by:** 08, 09

**Status:** resolved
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

- [x] `recon status [run_id] [--json]` uses a single batched SSH call, merges live Slurm state, and defaults to latest run.
- [x] `recon fetch <run_id> [--json]` uses one tar-over-SSH stream, blocks path-traversal members, and preserves existing `qa_review.json`.
- [x] `recon review` supports `--open-folder`, on-demand `--visual-qa`, atomic local `qa_review.json` updates, and explicit opt-in `flock`-guarded `runs/index.tsv` sync (updating only `verdict` + `human_note` for the matching row).
- [x] All mocked-SSH unit tests pass locally.
- [x] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.

## Comments


### 2026-12-26 worker report

Changed files (all inside C:/PR/worktrees/pottery-photogrammetry/11 except this ticket file):
- recon/status.py (new): StatusReport(RunSummary) with found/runs/live_slurm/inode_quota_pct/qa_manifest; build_status_script (one batched bash -s script with real LF lines collecting run list, out/run_summary.json, out/qa_manifest.json if present, squeue, sacct, df --output=ipcent); get_status + async list_runs; parse_status_output merges live squeue/sacct state, exit_code and elapsed_s into stages; format_status_report prints 5 stage cards, scale provenance, defect counts and inode quota; zero-runs message and valid JSON status report.
- recon/fetch.py (new): build_fetch_script (one tar-over-SSH stream with real LF lines of out/run_summary.json, out/qa_manifest.json, out/records, out/renders, work/patched and work/split_sherds_mm sherd_*.ply + *.scale.json, with qa_review.json excluded); fetch_run extracts into artifacts/recon/<run_id>/; validate_tar_member/extract_tar_bytes validate every member first and reject absolute paths, Windows drive paths, backslashes, .. traversal, symlinks, hardlinks and special members; skips any qa_review.json member and never deletes existing local qa_review.json.
- recon/review.py (new): load_review/save_review (atomic via recon.schemas.atomic_write_json; save_review always preserves any existing on-disk synced_to_index_utc, forces None for a new file even if the caller passes a timestamp, and never calls stage_visual_qa); open_run_folder (explorer.exe default, injectable launcher, os.path.normpath path); stage_visual_qa (on-demand stage_pair.py call for before/after pair or single look, injectable runner); sanitize_note replaces tabs/CR/LF with spaces; build_sync_script is a one-shot bash -s script with flock -w 30 on config.INDEX_LOCK (guarded by command -v flock fallback) that runs an in-place Python rewrite of only the exact matching runid row's verdict and human_note columns, leaves all other bytes/lines untouched, and exits nonzero without writing when runid is absent; sync_verdict_to_index updates local synced_to_index_utc only when SSH rc is 0.
- recon/cli.py: registered status [run_id] [--json], fetch <run_id> [--json], review <run_id> [--open-folder] [--visual-qa] [--sherd] [--verdict accept|needs-rerun|reject] [--note] [--sherd-note SHERD_ID=TEXT] [--role-override SHERD_ID=PLATE|SHERD] [--sync-index] [--json]; existing doctor/captures/run/resume registrations and handlers unchanged.
- recon/config.py: added VISUAL_QA_ROOT, STAGE_PAIR_SCRIPT and validate_run_id (rejects empty, .., /, backslash, NUL and non [A-Za-z0-9._-] ids).
- recon/tests/test_status_fetch_review.py (new): 17 unittest cases with mocked SSH/runners/temp dirs; includes Git Bash selection helper (C:/Program Files/Git/bin/bash.exe when present, else shutil.which("bash") with C:/... -> /mnt/c/... conversion when WSL bash is detected), which both sync-script execution tests use.
- .scratch/recon-tool/issues/11-status-fetch-review-and-index-sync.md: this Comments write-back.

Post-fix check commands run from worktree root C:/PR/worktrees/pottery-photogrammetry/11:
- python -m unittest discover -s recon/tests -p test_status_fetch_review.py -v -> Ran 17 tests in 4.844s, OK
- python -m unittest discover -s recon/tests -p test_schemas_ssh_doctor_captures.py -v -> Ran 29 tests in 5.214s, OK
- python -m unittest discover -s recon/tests -p test_runner_and_gates.py -v -> Ran 22 tests in 2.107s, OK
- Generated status/fetch/sync/list scripts now have real newline joins (earlier status/fetch join bug fixed) and pass bash -n inside ShellExecutionTests.test_generated_ssh_scripts_pass_bash_syntax_check via the Git Bash helper; test_status_script_selects_latest_run_from_disk executes the generated status script with stub squeue/sacct/df and exercises the shell latest-run selection directly.
Failed runs during development/follow-up: 2 test runs failed before passing (initial test_stage_visual_qa_on_demand_pair_and_single basename-resolution failure; follow-up test_status_script_selects_latest_run_from_disk failure from literal \n joins in generated status/fetch scripts, fixed to LF lines). The later independent checks failure (test_sync_verdict_to_index... rc 4 index.tsv not found because shutil.which("bash") selected WSL bash unable to open C:/ paths) was fixed by the Git Bash/WSL-path helper.

Edge cases verified by tests:
- get_status uses exactly one SSH run call; mocked status output merges summary PENDING + squeue RUNNING to stage/overall RUNNING and sacct COMPLETED/0:0/438, parses inode 42.0; a separate shell test executes build_status_script against two on-disk runs with run_id omitted and confirms the script selects the latest run by directory name plus parses its merged live state; zero runs gives plain "No runs found" message and valid JSON with schema_version 1.0, found false, runs [].
- fetch_run uses one runner call; tar script includes tar, out/run_summary.json, out/qa_manifest.json, out/renders, work/patched, work/split_sherds_mm; existing local qa_review.json content preserved and tar qa_review.json member skipped; malicious ../escape.txt, /etc/passwd, C:/evil.txt, ../..\escape.txt, symlink and hardlink tar members rejected with ValueError before any member extraction (good.txt not extracted).
- invalid run_id .., a/b and a\b rejected with ValueError by load_review, save_review, open_run_folder, stage_visual_qa, sync_verdict_to_index, status.get_status and fetch.fetch_run (test_invalid_run_id_rejected_by_review_status_and_fetch_entry_points); CLI status/fetch exit nonzero with JSON error object.
- save_review/load_review round-trip verdict, human_note, sherd_notes, role_overrides, schema_version 1.0, no leftover .tmp files; existing on-disk synced_to_index_utc is preserved across later save_review even when caller passes a different non-None timestamp, and a new review file stays None; stage_visual_qa not called by save_review or CLI review without --visual-qa; sync not called without --sync-index.
- open_run_folder calls injected launcher once with normalized run folder path.
- stage_visual_qa with injected runner calls stage_pair.py command once, writes desc with left/right before-after pair, then single desc when before ply is absent.
- sync_verdict_to_index generated script executed locally with Git Bash helper against temp index.tsv: returned ok with rc 0, header and other row byte-identical, target row fields[0..3] unchanged, verdict accept, human_note 'He said "ok" line1 line2 end' (tab/newline/CRLF replaced by spaces, double quotes kept), line ending LF preserved, lock file created, local synced_to_index_utc set. Missing runid explicitly asserted returncode == 3 and error containing "run_id not found", index.tsv byte-identical and local synced_to_index_utc unchanged (None); a separate synthetic runner rc 1 failure with a preexisting timestamp also preserved it.
- CLI parser registers doctor, captures, run, resume, status, fetch, review; python -m recon --help and every verb --help exit 0.

Could not test locally:
- No live Spartan SSH or Slurm calls were made. squeue/sacct/df paths, Spartan run tree contents, slave flock locking and real index.tsv were not exercised live; status/fetch/sync scripts were tested via mocks, temp dirs and local bash syntax/execution stubs.
- Local Git Bash has no flock binary, so the sync script executed locally through its command -v flock fallback; the flock branch was only syntax-checked, not run.
- explorer.exe was not launched; only the injectable launcher path was tested.
- C:/PR/visual-qa/viewer/stage_pair.py was not run live and no visual-qa files were staged; stage_visual_qa was tested with an injected runner and temp artifact roots.

**End state:** ready

**Lead review — 2026-12-26:**
- Model: `dsh-opencode-go/deepseek-v4.1-flash`, session `session-e8513492-db50-4344-8b9b-74af8810768f`, runs `hrun-my4d6kun-a165f9` (initial) and `hrun-my4dtxj5-975489` (1 narrowed follow-up).
- Follow-up fixed WSL-vs-Git-Bash test helper (initial dsh-baton check failed `test_sync_verdict_to_index_flock_script_updates_only_target_row` with rc 4 on `C:/...`), added `bash -n` + live latest-run shell test (which caught and fixed literal `\n` joins in generated `status`/`fetch` scripts), hardened `save_review` timestamp preservation, and added invalid `run_id` coverage across all review/status/fetch entry points.
- dsh-baton post-follow-up checks all passed: `test_status_fetch_review.py` `Ran 17 tests in 5.804s` / `OK`, `test_schemas_ssh_doctor_captures.py` `Ran 29 tests in 4.945s` / `OK`, `test_runner_and_gates.py` `Ran 22 tests in 2.771s` / `OK`.
- `verified: C:/PR/artifacts/dsh-handover/recon-tool-11/accept.py -> exit 0, PASS: recon-tool-11 (95 cases)`.
- Note: initial `accept.py` literal check for `".index.lock"` in `recon/review.py` was adjusted to verify `INDEX_LOCK`/`INDEX_TSV` plus generated `build_sync_script(...)` output.
- Accepted and merged into `main`.
