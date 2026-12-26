# 07: Pipeline prerequisites (thread cap, LIMIT_TYPES, grey-plate classifier)

**What to build:** Bring the three small existing-pipeline prerequisites required by `recon` into place with local unit tests: cap COLMAP feature-extraction CPU threads to prevent 125.8 GB OOM spikes on high-core GPU nodes, wire the two missing magenta clamp-hole YAML limits into `patch_clamp_holes.py`'s CLI overrides, and add a shared `is_plate_guess` classifier that recognises both 2025 blue plates and 2026 neutral-grey ~`190×130 mm` open-bottom base plates.

**Answers:** U16

**Blocked by:** None (can start immediately)

**Status:** resolved
**Branch:** 07-pipeline-prerequisites-thread-cap-limits-grey-plate, in /c/PR/worktrees/pottery-photogrammetry/07
**Worker:** DeepSeek


**Budget:** 3

**Hand-over:** DeepSeek: C:/PR/artifacts/dsh-handover/recon-tool-07/accept.py

## Files & modules

- `pipeline/bin/run_colmap.py` (inside `if run_feature:`, lines ~229–290)
- `pipeline/config/pipeline_config.yaml` (under `colmap.feature_extractor`)
- `pipeline/bin/patch_clamp_holes.py` (`LIMIT_TYPES`, lines ~43–76)
- `pipeline/lib/plate_classify.py` (new shared helper)
- `pipeline/tests/test_recon_prereqs.py` (new `unittest` suite)

## Approach & traps

1. **COLMAP thread cap (`MILo` `2611ac9` mirror):** In `pipeline/bin/run_colmap.py`, right inside the `feature_extractor` command builder, compute:
   - `feature_cfg.get("num_threads")`, falling back to `os.environ.get("SLURM_CPUS_PER_TASK")`, falling back to `"8"`.
   - Validate it is a positive integer string and emit `[f"--{opt['feature_generic']}.num_threads", str(num_threads)]`.
   - In `pipeline/config/pipeline_config.yaml` under `colmap.feature_extractor`, add `num_threads: 8`.
   - Trap: match the exact `opt['feature_generic']` prefix used by `use_gpu` / `gpu_index` / `max_image_size` so COLMAP 4.2.1 (`FeatureExtraction.num_threads`) and legacy COLMAP 4.1.1 both get the right option name.
2. **Missing YAML limits:** In `pipeline/bin/patch_clamp_holes.py` `LIMIT_TYPES`, add:
   - `"magenta_max_seed_elong_bump": float`
   - `"magenta_elong_bump_min_height_mm": float`
   - Both already exist in `pipeline/config/pipeline_config.yaml:264-265`; `parse_args` derives `--magenta-max-seed-elong-bump` and `--magenta-elong-bump-min-height-mm` automatically from `LIMIT_TYPES`.
3. **Shared `is_plate_guess` helper:** Create `pipeline/lib/plate_classify.py` exposing `classify_component(mean_bgr, extent_mm, watertight) -> dict` returning `{"is_plate_guess": bool, "role_guess": "PLATE" | "SHERD", "plate_reason": str}` (also export `is_plate_guess(...)` returning the dict for callers matching the spec name):
   - **Blue plate (2025):** blue-dominant `mean_bgr` (BGR channel `B` clearly above `R` and `G`, e.g. `b - max(r, g) >= 20.0` or HSV blue hue with moderate/high saturation) on a plate-sized or open-bottom component.
   - **Grey plate (2026):** neutral-grey `mean_bgr` (low chroma: `max(b, g, r) - min(b, g, r) <= 25.0`, light-to-mid brightness `mean >= 110.0`), `watertight is False` (open bottom), sorted `extent_mm` matching a flat base plate around ~`190×130 mm` (e.g. longest dim in `[160, 260]`, middle dim in `[105, 195]`, thinnest dim `<= 75`). Calibrated on `D05-tidy` `sherd_01_comp000` (`mean_bgr=[196.1, 195.0, 189.9]`, `extent_mm=[45.01, 210.97, 156.29]`, `watertight=False`).
   - Otherwise return `is_plate_guess: False`, `role_guess: "SHERD"`, `plate_reason: ""`.

## Edge cases

- `SLURM_CPUS_PER_TASK` set while `feature_cfg` omits `num_threads` -> uses `SLURM_CPUS_PER_TASK`.
- `feature_cfg` sets `num_threads: 12` -> overrides env var.
- Neither set -> emits `"8"`.
- Invalid `num_threads` (e.g. `0` or `"abc"`) -> raises `ValueError` / `PipelineError` clearly rather than silently omitting the flag.
- `patch_clamp_holes.py --magenta-max-seed-elong-bump 5.0 --magenta-elong-bump-min-height-mm 1.2` parses cleanly and lands in `cfg`.
- Watertight grey clay sherd with `mean_bgr=[180, 178, 172]` and `extent_mm=[25, 190, 140]` -> `SHERD` (`watertight=True`).
- Open-bottom small grey clay sherd `extent_mm=[18, 95, 70]` -> `SHERD`.
- `D05-tidy` grey plate `mean_bgr=[196.1, 195.0, 189.9]`, `extent_mm=[45.01, 210.97, 156.29]`, `watertight=False` -> `PLATE`.
- Unsorted `extent_mm` order (e.g. `[210.97, 45.01, 156.29]`) -> still classifies `PLATE`.

## What must not change

- `pipeline/lib/hole_patch.py` geometry logic.
- `pipeline/bin/pipeline_main.sh`.
- Existing tests in `pipeline/tests/test_hole_patch.py` (must continue passing).

## Boundary

Edit **only** inside `C:/PR/worktrees/pottery-photogrammetry/07`. Do not modify any other worktree, `C:/PR/MILo`, or Spartan.

## Checks & acceptance criteria

Run from the worktree root:
```bash
python -m unittest discover -s pipeline/tests -p test_recon_prereqs.py -v
python -m unittest discover -s pipeline/tests -p test_hole_patch.py -v
```

- [x] `run_colmap.py` emits `--<feature_generic>.num_threads` using config -> `SLURM_CPUS_PER_TASK` -> `"8"` precedence and `pipeline_config.yaml` sets `colmap.feature_extractor.num_threads: 8`.
- [x] `patch_clamp_holes.py` `LIMIT_TYPES` includes `magenta_max_seed_elong_bump` (`float`) and `magenta_elong_bump_min_height_mm` (`float`), and CLI flags parse into config.
- [x] `pipeline/lib/plate_classify.py` classifies 2025 blue plates and `D05-tidy`-like neutral-grey ~`190×130 mm` open-bottom plates as `PLATE` and leaves clay sherds (watertight, small, or warm-coloured) as `SHERD`.
- [x] `test_recon_prereqs.py` and existing `test_hole_patch.py` pass locally.
- [x] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.

## Comments

**Worker report — 2026-12-26**

Files changed (worktree `07-pipeline-prerequisites-thread-cap-limits-grey-plate`):

- `pipeline/bin/run_colmap.py`: inside `if run_feature:`, resolves `feature_cfg.get("num_threads")` -> `os.environ.get("SLURM_CPUS_PER_TASK")` -> `"8"` (lines 230-234), validates a positive integer and raises `PipelineError` on invalid values (lines 235-241), and emits `["--{opt['feature_generic']}.num_threads", str(num_threads)]` (lines 280-282).
- `pipeline/config/pipeline_config.yaml`: added `num_threads: 8` under `colmap.feature_extractor` (line 74).
- `pipeline/bin/patch_clamp_holes.py`: added `"magenta_max_seed_elong_bump": float` and `"magenta_elong_bump_min_height_mm": float` to `LIMIT_TYPES` (lines 73-74).
- `pipeline/lib/plate_classify.py` (new): exposes `classify_component(mean_bgr, extent_mm, watertight)` (line 61) and `is_plate_guess(...)` (line 93), both returning `{"is_plate_guess", "role_guess", "plate_reason"}`; blue-dominant plate-sized/open-bottom and neutral-grey open-bottom plate-sized components return `PLATE`, others `SHERD` with empty reason. `extent_mm` is sorted internally.
- `pipeline/tests/test_recon_prereqs.py` (new, 222 lines): covers config -> `SLURM_CPUS_PER_TASK` -> `"8"` precedence, legacy prefix emission, invalid thread values, YAML `num_threads: 8`, both `LIMIT_TYPES` entries + CLI parse, both YAML bump keys, and `plate_classify` on the D05 grey plate, unsorted extents, grey clay sherds, warm-coloured sherd, blue plates and watertight blue sherd (19 tests total).

Checks run from `C:/PR/worktrees/pottery-photogrammetry/07` (PowerShell `*>` redirect used only to detach the long test run; same Python unittest command):

- `python -m unittest discover -s pipeline/tests -p test_recon_prereqs.py -v` -> `Ran 19 tests in 0.171s` / `OK` (exit 0).
- `python -m unittest discover -s pipeline/tests -p test_hole_patch.py -v` -> `Ran 56 tests in 287.471s` / `OK` (exit 0).

Run notes: the first foreground launch of `test_hole_patch.py` was terminated by the harness timeout at 120 s before completion, and a second detached `nohup` attempt was terminated at the harness 30 s command timeout; the final detached PowerShell launch completed normally with `RC=0`. No test failures were observed in any run; the harness-timeout launches did not complete (2 aborted attempts).

Scope/state: edited only inside `C:/PR/worktrees/pottery-photogrammetry/07`; `pipeline/lib/hole_patch.py`, `pipeline/bin/pipeline_main.sh`, and `pipeline/tests/test_hole_patch.py` are unmodified. `git status --short` shows the three pipeline files modified, the two new files above untracked, and this ticket markdown modified. No commit, push, merge, worktree removal, branch deletion, or ticket close was performed.

**End state:** ready

**Lead review — 2026-12-26:**
- Model: `dsh-opencode-go/deepseek-v4.1-flash`, session `session-7e5752ff-4f0d-4bde-88d4-903cf6459bdc`, run `hrun-my49hqb2-89dd83`.
- Worker end state: `ready`. Compliance table: all rows `yes`. (dsh-baton check runner timed out `test_hole_patch.py` at 120 s; full suite ran and passed inside hidden check.)
- `verified: C:/PR/artifacts/dsh-handover/recon-tool-07/accept.py -> exit 0, PASS: recon-tool-07 (65 cases)` (includes `test_recon_prereqs.py` 19/19 and `test_hole_patch.py` 56/56).
- Accepted and merged into `main`.
