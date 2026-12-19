# 14: Port affine-covariant SIFT feature extraction (`estimate_affine_shape`)

**What to build:** feature extraction can enable affine-covariant SIFT (`estimate_affine_shape
1`), which COLMAP's FAQ names for foreshortened surfaces — sherds clamped on a rotating tree
are seen edge-on from most positions. Ported from ticket 02 row 12.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/slurm/reconstruct_group.slurm:76-81` — why affine shape matters here.
- `C:/PR/MILo/slurm/reconstruct_group.slurm:259` — `--SiftExtraction.estimate_affine_shape
  "$AFFINE_SHAPE"`.

## Files

| File | Change |
|---|---|
| `pipeline/bin/run_colmap.py` | feature extractor (lines 202-233) map config key `estimate_affine_shape` to `--SiftExtraction.estimate_affine_shape` |
| `pipeline/config/pipeline_config.yaml` | under `colmap.feature_extractor`: `estimate_affine_shape: 1` with a comment naming affine-covariant SIFT and MILo; note extraction is slower |

## Edge cases

- The flag belongs to the SIFT options (`SiftExtraction.*`); do not pass the 4.x
  `FeatureExtraction.*` name (pinned COLMAP is 3.9; see tickets 15-16).
- Existing configs without the key keep working (flag omitted).
- Only `1`/`0` booleans are expected; write the value as the binary accepts it.

## Must not change

Do not change feature thresholds (`max_image_size`, `max_num_features`, DSP), matching,
mapper, model selection, outputs; no new files.

## Acceptance

- [ ] With the key set, feature_extractor contains `--SiftExtraction.estimate_affine_shape 1`.
- [ ] With the key removed, the command matches the old one byte-for-byte.
- [ ] Pinned COLMAP 3.9 accepts the option (help output recorded on the ticket).

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: mapped feature_extractor.estimate_affine_shape to --SiftExtraction.estimate_affine_shape and set it to 1 in config; py_compile/yaml pass.
