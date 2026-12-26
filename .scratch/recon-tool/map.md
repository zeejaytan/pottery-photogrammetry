# Recon Tool — Unified Photogrammetry CLI & Local Web UI

**Answers:** U16

**Prior work searched:** GitHub "colmap openmvs local web UI slurm", "Meshroom WebODM COLMAP GUI". Found: https://github.com/yeicor/colmap-openmvs-app (local COLMAP+OpenMVS web app, no Slurm/SAM3/clamp-patch), https://github.com/alicevision/meshroom (desktop node-graph GUI, AliceVision engine), https://github.com/OpenDroneMap/WebODM (Docker aerial-drone web UI), https://github.com/14931236/runjob (Slurm command wrapper); locally checked `C:/PR/visual-qa` (shared `viser` 3D eye-instrument), `C:/PR/MILo/scripts/run_tree.sh`, and `C:/PR/pottery-photogrammetry/pipeline/bin/pipeline_main.sh`. None covers our Spartan Slurm + SAM 3 strict binary mask + seasonal plate scale + magenta TextureMesh + clamp-hole patch + Hard Rule 1 (no Spartan daemon) workflow.

## Destination

A Stage 3 specification in `pottery-photogrammetry/.scratch/recon-tool/spec.md` for a polished laptop-first CLI + local web UI (`localhost`) + agent skill wrapper that runs the full modern photogrammetry route by default with zero remembered flags, exposes optional stages (MILo 3DGS, COLMAP Delaunay/Poisson mesh, unmasked baseline, overrides) behind `--advanced` / an Advanced UI toggle, and locks its auto-detection and handoff gates after folding in the `M04`/`N01`/`D05` Spartan smoke-test findings.

## Notes

- **Round 1 decisions settled (2026-12-26):**
  1. **Repo home:** `pottery-photogrammetry` owns the unified tool. `MILo/scripts/run_tree.sh` and `pipeline/bin/pipeline_main.sh` stay untouched until parity is reached, then are retired or turned into thin wrappers.
  2. **UI scope (Option A alongside Option C from day one):** Design and build the local web UI (`localhost`) alongside the unified CLI and agent skill wrapper, sharing one backend and structured JSON run/QA contract.
  3. **Where invoked:** Laptop-first CLI + local web UI talking to Spartan strictly via one-shot SSH + Slurm (Hard Rule 1: zero daemons, agents, or always-on connections on Spartan), backed by a single Spartan-side runner module inside `pottery-photogrammetry`.
  4. **Default vs `--advanced` stages:**
     - Default (zero switches): `SAM 3 strict binary masks → COLMAP SfM + turntable gate → OpenMVS dense/refine → auto-detected seasonal plate/board scale → CPU magenta TextureMesh → split sherds → clamp-hole patch → watertight/manifold gate + visual QA renders`.
     - Behind `--advanced` / Advanced UI toggle: `--with-milo` (3DGS), `--with-colmap-mesh` (Delaunay/Poisson), `--unmasked` (baseline only), plus explicit overrides (`--plate blue|grey|board`, `--tag <name>`, `--from <stage>`, `--dry-run`).
  5. **Intent link:** `Answers: U16` (`C:/PR/intent/U16-shortest-route-to-one-reassembled-pot.md`), owning Thesis Aim 1 (field-ready pipeline) and stage-to-stage handoff checks.
- **Hard rules every ticket obeys:**
  - No Claude session, runner, daemon, or always-on connection on Spartan (`AGENTS.md` Hard Rule 1).
  - Spartan only fetches (`git pull --ff-only`), never edits or commits in a checkout (Hard Rule 2).
  - Nothing deleted without a read-back record (Hard Rule 3); runs are non-destructive under dated/tagged paths.
  - Heavy data (meshes, HDF5, captures, checkpoints) stays on Spartan, never in git (Hard Rule 5).
  - `95%` file-quota stop stays in `new_run.sh` (Hard Rule 4).
- **Workflow & related docs:** Follows `docs/agents/workflow.md` (Stage 2 Wayfinder → Stage 3 `/to-spec`) and `docs/agents/issue-tracker.md` ("Wayfinding operations"). Reuse `visual-qa/` conventions (`docs/agents/visual-qa.md`) for optional 3D orbit/overlay inspection rather than building a second 3D viewer.
- **Queued smoke tests feeding this map (submitted 2026-12-25):**
  - `03072025/M04` (2025 static marker strips, blue plate): `37606215`..`37606219`
  - `03072025/N01` (2025 circular marker disc, blue plate): `37606220`..`37606224`
  - `18062026/D05` (2026 light-box rig, grey metal plate, marker disc): `37606225`..`37606229`

## Decisions so far

- **01 — Audited stages, binaries, env vars, and drift (2026-12-26):** Promote the buried CPU-only OpenMVS 2.4.0 `InterfaceCOLMAP`/`TextureMesh` (5.2 MB, `OpenMVS_USE_CUDA=OFF`, `RPATH=tools/sfm-4.2.1/lib`) to `tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/`; consolidate orchestration, strict binary-mask/arc gates, and `04_post*.py` into one runner in `pottery-photogrammetry`; keep `MILo` 3DGS, HF SAM 3 cache, and seasonal-plate release read-only; reconcile 17 drifting switches (incl. `MILo` laptop `82b2851` vs Spartan `2320f16` skew, broken `seasonal-plates-4a2563a` baseline gate, `pipeline_main.sh` omitting `--textured-obj`, and `sfm` 4.1.1 vs `sfm-4.2.1` defaults). Unblocks Ticket 03. ([01-audit-existing-stages-binaries-and-paths.md](issues/01-audit-existing-stages-binaries-and-paths.md))
- **03 — Decided CLI verbs, JSON contract, layout, and handoff gates (2026-12-26):** Locked `recon` with 8 verbs (`run`, `status`, `fetch`, `resume`, `review`, `captures`, `doctor`, `ui`), `schema_version: "1.0"` `run_summary.json` + `qa_manifest.json`, self-contained `Photogrammetry/runs/<runid>/work/` (read-only `Rabati2025/`), hard stop on scale refusal and `WARN`/`NEEDS_EYE` on sherd patch rollback/topology faults so clean sherds stay usable, and `PR_SPARTAN_TICKET=maintenance/capture-<date>-<tree>` (working within `spartan_closeout.py:374-415` while recording `capture/<date>-<tree>` in `run_summary.json`). ([03-decide-cli-verbs-run-schema-and-handoff-gates.md](issues/03-decide-cli-verbs-run-schema-and-handoff-gates.md))
- **04 — Decided local web UI stack, SSH resilience, and QA workflow (2026-12-26):** Laptop-only FastAPI + `uvicorn` on `127.0.0.1:8765` serving static HTML/CSS/vanilla JS (zero Node build, shares Pydantic schemas with `recon`); manual Refresh default + opt-in `>=60 s` active/visible auto-refresh with single batched SSH per refresh, tar-over-SSH `fetch`, local cache, `asyncio.Lock` + cooldown/backoff (for Windows OpenSSH `9.5p2` without ControlMaster); flat-picture QA gallery (`FAIL`/`NEEDS_EYE`/`WARN` first) with Fetch / Open folder / on-demand `stage_pair.py`; local `qa_review.json` verdict + notes with explicit opt-in sync to Spartan `runs/index.tsv`. Unblocks Ticket 05. ([04-decide-local-web-ui-stack-and-qa-workflow.md](issues/04-decide-local-web-ui-stack-and-qa-workflow.md))
- **05 — Prototyped local web UI and CLI dry-run on `A01_v2` (2026-12-26):** Throwaway FastAPI + vanilla JS prototype under gitignored `artifacts/recon-tool-proto/` (`127.0.0.1:8765`) + `cli_samples.md` using real `A01_v2` data (`10/10` sherds watertight, `0` dup faces post-`f2cd852`, `sherd_02`/`sherd_05` `NEEDS_EYE` notes, `394.945 mm/unit` blue plate). All routes verified `200`, traversal `404`. Conservator sign-off: *"it looks functional for now"*. ([05-prototype-local-web-ui-and-cli-dry-run.md](issues/05-prototype-local-web-ui-and-cli-dry-run.md))
- **02 — Folded in `M04`/`N01`/`D05`/`D05-tidy` smoke-test findings (2026-12-26):** All 4 runs finished (`24/24` real clay sherds watertight; `D05-tidy` `33m56s`, `0` stray clamps, `0` self-caps, `0` dup faces); `recon` now targets unified `MILo/repo >= 2611ac9` (`d1c64b4` mask-aware `0.50%` floor, `a35aba8` `"rectangular metal plate"` @`0.50` top-1, `2611ac9` COLMAP `num_threads` cap dropping peak RSS `125.8 → 21.5 GB`). Locked `undistort_masks.sh`, grey-plate direct OpenMVS scaling, `patch_rc=3 → WARN/NEEDS_EYE`, `run_colmap.py` thread-cap mirror, grey-plate `is_plate_guess` fix, and tightened Slurm defaults (`32G–64G`, `0:30–2:00`). Unblocks Ticket 06 (Tickets 01–05 all resolved). ([02-fold-in-smoke-test-findings-m04-n01-d05.md](issues/02-fold-in-smoke-test-findings-m04-n01-d05.md))
- **06 — Passed readiness gate for Stage 3 (`/to-spec`) (2026-12-26):** Folded Ticket 02 deltas into the Ticket 03/04 contract (`MILo >= 2611ac9`, `0.50%`/`2.00%` mask floors, `undistort_masks.sh`, grey-plate direct scaling & `is_plate_guess`, `num_threads` cap, `patch_rc=3 → WARN/NEEDS_EYE`, combined `sfm+mvs` `64G/2:00`, depth-map cleanup, `doctor` check for promoted CPU OpenMVS); locked v1 scope (single-capture `recon run`, `pip install -e` + `recon-ui.ps1`, thin `SKILL.md`, legacy scripts untouched until v2 parity) and all 3 Stage 3 verification seams (local unit/dry-run parity, 1 blue + 1 grey live Spartan capture, `recon ui` QA gallery review + optional `visual-qa`). **GO for Stage 3 (`/to-spec`).** ([06-readiness-gate-before-to-spec.md](issues/06-readiness-gate-before-to-spec.md))

## Not yet specified

All v1 items are settled. Intentionally deferred to **v2**:

- Exact cutover and deprecation schedule (or thin-wrapper conversion) for `MILo/scripts/run_tree.sh`, `pipeline/bin/pipeline_main.sh`, and per-run ad-hoc `04_post.py` scripts once v1 proves parity on real captures.
- Multi-capture batch queue UX, concurrency caps, and aggregate punim2657 file-quota guardrails when submitting multiple captures at once.

## Out of scope

- Any persistent daemon, runner, web server, or always-on connection on Spartan (Hard Rule 1).
- Modifying core reconstruction/patching algorithms (COLMAP, OpenMVS, SAM 3, `hole_patch.py` geometry logic).
- Cloud hosting, remote multi-user authentication, or public deployment.
- Downstream sherd reassembly (SfS++, GARF, TORA, agent assembly).
