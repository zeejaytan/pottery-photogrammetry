# 26: Carry the scale sidecar onto derived meshes (split sherds and crops)

**What to build:** a mesh derived from a scaled parent keeps its parent's scale statement as
a `.scale.json` sidecar beside the new mesh. Three states stay distinct (present, absent,
unreadable); a damaged parent sidecar refuses the operation BEFORE anything is written; a
parent with no scale record produces a child with none (provenance is carried, never
invented); a stale sidecar left beside an output by an earlier run is removed. Split sherds
and cropped meshes are the derived meshes this repo produces. Ported from ticket 02 row 25.

**Answers:** none

**Blocked by:** 24 (`scale_sidecar.py` and the sidecar contract)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** medium 5

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/scripts/scale_sidecar.py:161-240` — `check_parent_sidecar`, `carry_sidecar`,
  three outcomes (`CARRIED`, `NO_PARENT_SCALE`, `UNREADABLE`), derived sidecar names the
  immediate parent and operation; stale output sidecar removed.
- `C:/PR/MILo/scripts/crop_mesh.py:20-26,73-78,110-124` — pre-flight check before write, why
  a trimesh export loses the parent's PLY header comment, refusal/cleanup on unreadable.

## Files

| File | Change |
|---|---|
| `pipeline/lib/scale_sidecar.py` | add `check_parent_sidecar`, `carry_sidecar`, constants `CARRIED`, `NO_PARENT_SCALE` and stale-sidecar handling |
| `pipeline/bin/split_sherds.py` | call `check_parent_sidecar` on the input mesh before writing anything; for each written sherd call `carry_sidecar(input_mesh, sherd_path, operation=..., note=...)`; if the parent sidecar becomes unreadable, delete the output and fail |
| `pipeline/bin/split_and_validate.py` | same carry on its per-sherd exports (`sherd_NNN.ply` written at line 104) so the pipeline-main Stage 3 output also keeps units |
| `pipeline/lib/mesh_splitter.py` / `pipeline/lib/mesh_io.py` | no format change required; sidecar is written beside the PLY (trimesh export dropping header comments is why the sidecar matters) |

## Edge cases

- Parent has no sidecar: write no sidecar and do not fail (split still works on unscaled
  meshes, recording `NO_PARENT_SCALE` in the log).
- Parent sidecar is corrupt JSON or not an object: refuse before loading/exporting any sherd,
  no partial output directory of sherds.
- Output directory already holds a stale `<sherd>.scale.json` from a previous run and the
  parent has no sidecar: remove the stale sidecar so it cannot describe a new mesh.
- Sidecar path replaces suffix (`sherd_01_comp001.ply` -> `sherd_01_comp001.scale.json`).
- The derived sidecar carries the parent's `mm_per_unit`/units and names parent + operation
  (file name and what was kept); no accumulation of history.

## Must not change

Do not change the split algorithm, component thresholds, bridge breaking, mesh geometry, or
manifest columns beyond what the sidecar move needs; do not alter the original mesh.

## Acceptance

- [ ] Splitting a scaled PLY that has a sidecar writes one `.scale.json` per kept sherd with
  `derived_from` naming the input and `mm_per_unit` equal to the parent's.
- [ ] Splitting an unscaled PLY writes no sidecars and succeeds.
- [ ] A corrupt parent sidecar makes split exit non-zero before writing any sherd; a stale
  output sidecar is removed when the parent has none.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: wired check_parent_sidecar/carry_sidecar into split_sherds.py and split_and_validate.py through the existing scale_sidecar helpers. Synthetic two-component PLY test wrote both .scale.json sidecars with derived_from; corrupt parent refused before creating output dir.
