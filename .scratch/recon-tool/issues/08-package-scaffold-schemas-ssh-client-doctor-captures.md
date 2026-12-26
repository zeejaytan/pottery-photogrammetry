# 08: Package scaffold, schemas, SSH client, recon doctor & recon captures

**What to build:** Installable `recon` Python package (`pip install -e C:/PR/pottery-photogrammetry`) exposing the `recon` command on `PATH`, shared `schema_version: "1.0"` Pydantic models with atomic JSON writes, a serialized rate-limit-safe one-shot SSH client (zero Spartan daemon, Hard Rule 1), and working `recon doctor` and `recon captures` commands (plain-English and `--json`) tested with mocked SSH.

**Answers:** U16

**Blocked by:** None (can start immediately)

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-26)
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

- [ ] `pyproject.toml` installs cleanly (`pip install --no-build-isolation --no-deps -e .` or `pip install -e .`) and registers `recon = recon.cli:main`.
- [ ] `recon/schemas.py` validates `run_summary.json`, `qa_manifest.json`, and `qa_review.json` (`schema_version: "1.0"`) and writes atomically via temp file + `os.replace`.
- [ ] `recon/ssh.py` serializes calls with `asyncio.Lock`, enforces `3 s` cooldown, strips `\r\n`, caches under `artifacts/recon/.cache/`, and applies `15/30/60/120 s` backoff on `kex_exchange_identification`.
- [ ] `recon doctor [--json]` checks all required Spartan tools, `MILo >= 2611ac9`, promoted CPU OpenMVS, HF cache, and `80%/95%` inode quota in one batched SSH script.
- [ ] `recon captures [--refresh] [--json]` lists top-level and `<date>/<tree>` captures with counts, plate guesses, and prior runs using cache by default.
- [ ] Unit tests pass with mocked SSH and fake clock.
- [ ] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.

## Comments
