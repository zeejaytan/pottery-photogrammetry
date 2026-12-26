# 07: Pipeline prerequisites (thread cap, LIMIT_TYPES, grey-plate classifier)

**What to build:** Bring the three small existing-pipeline prerequisites required by `recon` into place with local unit tests: cap COLMAP feature-extraction CPU threads to prevent 125.8 GB OOM spikes on high-core GPU nodes, wire the two missing magenta clamp-hole YAML limits into `patch_clamp_holes.py`'s CLI overrides, and add a shared `is_plate_guess` classifier that recognises both 2025 blue plates and 2026 neutral-grey ~`190×130 mm` open-bottom base plates.

**Answers:** U16

**Blocked by:** None (can start immediately)

**Status:** in-progress
**Working in:** chat on Thinkbook16 (2026-12-26)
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

- [ ] `run_colmap.py` emits `--<feature_generic>.num_threads` using config -> `SLURM_CPUS_PER_TASK` -> `"8"` precedence and `pipeline_config.yaml` sets `colmap.feature_extractor.num_threads: 8`.
- [ ] `patch_clamp_holes.py` `LIMIT_TYPES` includes `magenta_max_seed_elong_bump` (`float`) and `magenta_elong_bump_min_height_mm` (`float`), and CLI flags parse into config.
- [ ] `pipeline/lib/plate_classify.py` classifies 2025 blue plates and `D05-tidy`-like neutral-grey ~`190×130 mm` open-bottom plates as `PLATE` and leaves clay sherds (watertight, small, or warm-coloured) as `SHERD`.
- [ ] `test_recon_prereqs.py` and existing `test_hole_patch.py` pass locally.
- [ ] Branch merged into `main` and pushed, no job still running from it, worktree removed, branch deleted locally and on GitHub.

## Comments
