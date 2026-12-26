# 08: Package scaffold, schemas, SSH client, recon doctor & recon captures

**What to build:** Installable `recon` Python package (`pip install -e C:/PR/pottery-photogrammetry`) exposing the `recon` command on `PATH`, shared `schema_version: "1.0"` Pydantic models with atomic JSON writes, a serialized rate-limit-safe one-shot SSH client (zero Spartan daemon, Hard Rule 1), and working `recon doctor` and `recon captures` commands (plain-English and `--json`) tested with mocked SSH.

**Answers:** U16

**Blocked by:** None (can start immediately)

**Status:** resolved
**Branch:** 08-package-scaffold-schemas-ssh-client-doctor-captures, in /c/PR/worktrees/pottery-photogrammetry/08
**Worker:** DeepSeek


**Budget:** 5

**Hand-over:** DeepSeek: C:/PR/artifacts/dsh-handover/recon-tool-08/accept.py

## Files & modules

- `pyproject.toml` (new, repo root; console script `recon = recon.cli:main`, Python `>=3.10`, deps `pydantic>=2`, `pyyaml`, `fastapi`, `uvicorn`)
- `recon/__init__.py`
- `recon/config.py` (constants & Spartan path defaults matching `spec.md` §2/§7, local cache/artifacts roots)
- `recon/schemas.py` (`RunSummary`, `StageState`, `ScaleProvenance`, `DefectSummary`, `QAManifest`, `SherdQA`, `PatchQuality`, `QAReview`, `DoctorReport`, `DoctorCheck`, `CaptureInfo`, plus `atomic_write_json`)
- `recon/ssh.py` (`SSHClient` with `asyncio.Lock`, `3 s` cooldown, disk cache under `artifacts/recon/.cache/`, exponential backoff `15s → 30s → 60s → 120s` on `kex_exchange_identification`, CRLF normalization `\r\n → \n`)
- `recon/doctor.py` (`recon doctor [--json]`)
- `recon/captures.py` (`recon captures [--refresh] [--json]`)
- `recon/cli.py` (argparse root registering `doctor` and `captures`; clean extension point for later verbs)
- `recon/tests/test_schemas_ssh_doctor_captures.py` (new `unittest` suite)

## Approach & traps

1. **Exact `schema_version: "1.0"` contract:** Match every field name and enum in `.scratch/recon-tool/spec.md` §5 (`overall_status`, `git.{photogrammetry_commit,milo_commit}`, `ticket.{spartan_ticket,capture_ticket}`, `paths`, `options`, `stages`, `scale`, `defects`, `QAManifest`, `SherdQA`, `QAReview` with `role_overrides`). `atomic_write_json(path, data)` writes to a temp file in the same directory, flushes/fsyncs, and calls `os.replace`.
2. **Windows OpenSSH `9.5p2` trap:** `ControlMaster` is unavailable on Windows OpenSSH. Never pass `-M`/`-S`/`ControlPersist`. Always invoke one-shot `ssh spartan 'bash -s'` with LF-only script input (`script.replace("\r\n", "\n")`) so bash never fails on trailing `\r`.
3. **Serialized SSH resilience:** Hold a single `asyncio.Lock` around outbound SSH calls, enforce a `3.0 s` minimum interval between calls, persist cache JSON under `artifacts/recon/.cache/`, and on `kex_exchange_identification` advance exponential backoff `[15, 30, 60, 120]` seconds returning a structured `rate_limited` / `retry_after_s` error (never spinning). Support injecting a fake runner callable/clock for unit tests.
4. **`recon doctor` single batched SSH script:** Check SSH reachability, clean Spartan `Photogrammetry` checkout, `MILo/repo >= 2611ac9` (ancestor check with fallback reporting commit SHA), `tools/sfm-4.2.1/bin/colmap`, `tools/openmvs-2.4.0-colmap4.2.1/bin/OpenMVS`, promoted `tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/{InterfaceCOLMAP,TextureMesh}`, `tools/sam3/bin/python`, `Photogrammetry/envs/pipeline/bin/python`, `MILo/hf_cache/hub`, and `df --output=ipcent` (`>=80%` `WARN`, `>=95%` `FAIL`). Exit non-zero on any `FAIL`.
5. **`recon captures`:** Single batched SSH scan listing top-level `<tree>` and `<date>/<tree>` folders containing JPGs under read-only `Rabati2025/`, photo count, auto-detected plate (`03072025/* -> blue`, `18062026/* -> gray`, else `unknown`/`auto`), and matching previous runs from `Photogrammetry/runs/`. Serve from local cache unless `--refresh` is passed or cache is absent.

## Edge cases

- Missing `MILo` commit or commit `< 2611ac9` -> `doctor` marks `FAIL` with exact SHA.
- Inode quota `80%` -> `WARN` (exit `0`); `95%` -> `FAIL` (exit `1`).
- Windows CRLF script piped to mocked SSH runner -> asserted LF-only.
- Two concurrent SSH requests -> serialized by `asyncio.Lock` with `>=3 s` gap (using fake clock).
- `kex_exchange_identification` stderr -> advances backoff `15 → 30 → 60 → 120` and resets on success.
- Top-level capture `A01` and dated capture `18062026/D05` both listed without writing anything to `Rabati2025/`.
- `recon doctor --json` and `recon captures --json` emit valid JSON even on `FAIL`.

## What must not change

- `pipeline/bin/pipeline_main.sh`, `pipeline/lib/*`, `C:/PR/MILo`, `Rabati2025/`, and throwaway `artifacts/recon-tool-proto/`.
- Do not add any daemon, watcher, or persistent process on Spartan.

## Boundary

Edit **only** inside `C:/PR/worktrees/pottery-photogrammetry/08`. Do not modify any other worktree or run live SSH/Slurm jobs.

## Checks & acceptance criteria

Run from the worktree root:
```bash
python -m unittest discover -s recon/tests -p test_schemas_ssh_doctor_captures.py -v
```

- [x] `pyproject.toml` installs cleanly (`pip install --no-build-isolation --no-deps -e .` or `pip install -e .`) and registers `recon = recon.cli:main`.
- [x] `recon/schemas.py` validates `run_summary.json`, `qa_manifest.json`, and `qa_review.json` (`schema_version: "1.0"`) and writes atomically via temp file + `os.replace`.
- [x] `recon/ssh.py` serializes calls with `asyncio.Lock`, enforces `3 s` cooldown, strips `\r\n`, caches under `artifacts/recon/.cache/`, and applies `15/30/60/120 s` backoff on `kex_exchange_identification`.
- [x] `recon doctor [--json]` checks all required Spartan tools, `MILo >= 2611ac9`, promoted CPU OpenMVS, HF cache, and `80%/95%` inode quota in one batched SSH script.
- [x] `recon captures [--refresh] [--json]` lists top-level and `<date>/<tree>` captures with counts, plate guesses, and prior runs using cache by default.
- [x] Unit tests pass with mocked SSH and fake clock.
- [x] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.

## Comments

**Worker report (DeepSeek, ticket 08):**

### Files and functions changed (all new, inside `C:/PR/worktrees/pottery-photogrammetry/08`)
- `pyproject.toml`: setuptools build backend; project `recon` 0.1.0; `requires-python = ">=3.10"`; dependencies `pydantic>=2`, `pyyaml`, `fastapi`, `uvicorn`; console script `recon = "recon.cli:main"`; package discovery limited to `recon*`.
- `recon/__init__.py`, `recon/__main__.py`: package version `0.1.0`; `python -m recon` entry point.
- `recon/config.py`: Spartan constants (`PROJECT_ROOT=/data/gpfs/projects/punim2657`, `REMOTE_ROOT`, `DATA_ROOT`, `RUNS_DIR`, `INDEX_TSV`, `INDEX_LOCK`, `MILO_ROOT`, `MILO_REPO`, `MILO_HF_CACHE`, `MILO_MIN_COMMIT=2611ac9`, `COLMAP_BIN`, `OPENMVS_BIN`, `OPENMVS_CPU_BIN_DIR`, `OPENMVS_CPU_INTERFACE_COLMAP`, `OPENMVS_CPU_TEXTURE_MESH`, `SAM3_PYTHON`, `PIPELINE_PYTHON`), local roots (`REPO_ROOT/artifacts/recon`, `LOCAL_CACHE_DIR=REPO_ROOT/artifacts/recon/.cache`), SSH constants (`SSH_COOLDOWN_S=3.0`, `SSH_BACKOFF_S=[15, 30, 60, 120]`, `KEX_ERROR_MARKER`), quota thresholds (`80`/`95`), plate prefix map (`03072025/ -> blue`, `18062026/ -> gray`, else `auto`), Slurm defaults, `get_cache_dir`, `cache_file`, `normalise_capture`, `detect_plate`.
- `recon/schemas.py`: Pydantic v2 `schema_version: Literal["1.0"]` models `RunSummary`, `StageState`, `ScaleProvenance`, `DefectSummary`, `QAManifest`, `SherdQA`, `PatchQuality`, `QAReview`, `DoctorReport`, `DoctorCheck`, `CaptureInfo`, plus `CapturesReport`, nested models (`GitProvenance`, `TicketRef`, `RunPaths`, `RunOptions`, `SherdRenders`, `SceneRenders`) and aliases; `atomic_write_json(path, data)` writes via `tempfile.mkstemp` in the target directory, `flush()` + `os.fsync()`, `os.replace()`, and unlinks the temp file on failure.
- `recon/ssh.py`: `SSHClient` (single `asyncio.Lock`, `3.0 s` cooldown, disk cache JSON, `15/30/60/120 s` `kex_exchange_identification` backoff reset on `rc==0`, injectable `runner`/`clock`/`sleep`), `SSHResult` (structured `rate_limited`/`retry_after_s` and mapping access), `build_ssh_command` -> `["ssh", host, "bash -s"]`, `normalize_script` (`\r\n` and stray `\r` -> `\n`), default runner passes UTF-8 bytes with LF-only stdin; `read_cache_json`/`write_cache_json`.
- `recon/doctor.py`: `build_doctor_script` (single read-only batched bash probe: git clean status, MILo ancestor check with full SHA, colmap, OpenMVS CUDA, promoted CPU `InterfaceCOLMAP`/`TextureMesh`, sam3 python, pipeline python, HF cache dir, `df --output=ipcent`), `parse_doctor_output`, `report_from_ssh_result`, async `run_doctor`, `run_doctor_sync`, `format_doctor_report`; `>=80%` WARN exit 0, `>=95%` FAIL exit 1, missing/below `2611ac9` FAIL with SHA.
- `recon/captures.py`: `build_captures_script` (single read-only batched bash scan of top-level `<tree>` and `<date>/<tree>` JPG/JPEG counts, matching runs from `out/run_summary.json`/`run.json` capture field), `parse_captures_output`, `build_captures_report`, `detect_plate`, async `scan_captures` (cache at config cache dir `captures.json`, served by default, bypassed with `--refresh` or missing cache), `format_captures_report`.
- `recon/cli.py`: argparse root `build_parser`, `register_doctor`, `register_captures`, `cmd_doctor`, `cmd_captures`, `main`; verbs `doctor [--json]` and `captures [--refresh] [--json]`, global `--json`/`--verbose`/`--version`; valid JSON printed on FAIL/error.
- `recon/tests/test_schemas_ssh_doctor_captures.py`: 29 `unittest` tests covering schemas and `atomic_write_json`, LF-only SSH stdin and one-shot command, lock serialization/3 s cooldown, kex backoff 15/30/60/120 and reset, cache hit/refresh, doctor PASS/WARN/FAIL thresholds and MILo SHA failure, captures top-level/dated/blue/gray/auto/prior runs/cache/`--refresh`, CLI JSON on PASS/WARN/FAIL, read-only remote captures bash script run locally against a temp fixture tree, pyproject contract.

### Verification
- Check command: `cd C:/PR/worktrees/pottery-photogrammetry/08 && python -m unittest discover -s recon/tests -p test_schemas_ssh_doctor_captures.py -v`.
- Final output: `Ran 29 tests in 2.352s` / `OK` (exit 0). Failed check runs before the pass: 2 of budget 5 (first: temp-path bash glob issue in the local fixture test; second: Windows temp cleanup lock, fixed with `ignore_cleanup_errors=True`).
- `pip install --no-build-isolation --no-deps -e .` exited 0 (`Successfully installed recon-0.1.0`); `recon --version` printed `recon 0.1.0`.
- Generated remote bash scripts pass `bash -n`; the captures remote script was executed via `bash` against a temporary fixture tree and asserted to leave that tree unchanged (unit test `test_remote_capture_script_lists_captures_read_only`).
- `git status --short -- recon pyproject.toml` shows only untracked `pyproject.toml` and `recon/`; no protected paths were edited by this ticket.

### Not done / limits
- No live SSH, Slurm, or Spartan job was run, and `recon doctor` was not run against the real Spartan host (doctor was verified with synthetic mocked SSH outputs only).
- No commit, push, merge, branch/worktree cleanup, or ticket close was performed.

**End state:** ready

**Lead review — 2026-12-26:**
- Model: `dsh-opencode-go/deepseek-v4.1-flash`, session `session-753d536e-1a85-45b4-93be-91f261ce659e`, run `hrun-my49i406-82c70b`.
- Worker end state: `ready`. Compliance table: all rows `yes`. dsh-baton check passed (`29/29` OK).
- `verified: C:/PR/artifacts/dsh-handover/recon-tool-08/accept.py -> exit 0, PASS: recon-tool-08 (71 cases)`.
- Accepted and merged into `main` (editable install refreshed against canonical `C:/PR/pottery-photogrammetry`).
