# 29: Port `crop_mesh.py` (crop to reference box with sidecar carry)

**What to build:** a mesh can be cropped to the union bounding box of one or more reference
meshes (grown by a margin), keeping faces whose centroid falls inside the box, refusing to
write when almost nothing is inside (a frame mismatch) or when the parent's scale sidecar is
unreadable, and carrying the parent's scale sidecar to the output. Ported from ticket 02
row 28.

**Answers:** none

**Blocked by:** 26 (`scale_sidecar` carry helper)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** small 3

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/scripts/crop_mesh.py:1-26` — why a reference mesh rather than a typed box,
  frame-mismatch refusal, centroid face selection, sidecar carry because trimesh drops the
  header comment.
- `C:/PR/MILo/scripts/crop_mesh.py:73-124` — pre-flight sidecar check before reading/writing,
  min-keep refusal, `carry_sidecar` call, deletion/output refusal if the parent sidecar
  becomes unreadable mid-run.

## Files

| File | Change |
|---|---|
| `pipeline/bin/crop_mesh.py` | new: `--mesh <in.ply> --box-from <ref.ply> [--box-from ...] --out <out.ply> [--margin 0.02] [--min-keep 0.001]`; uses `pipeline/lib/scale_sidecar.py` from ticket 26 |

## Edge cases

- Box is the union of reference bounding boxes, grown by `margin * largest span`; do not
  intersect references (a method that missed part of the object must not shrink the box).
- Faces kept by centroid (all three vertices not required), so straddling faces stay whole
  and no wall hole is punched.
- Fewer than `min_keep` fraction of faces inside refuses BEFORE writing anything, naming
  that it is either a frame mismatch or missing geometry.
- Unreadable parent sidecar refuses before the mesh is loaded; parent with no sidecar gives a
  crop with no sidecar; stale output sidecar removed; unreadable mid-run deletes output.
- Out path parent is created only when the crop is written.

## Must not change

Do not change split behaviour, scale writers, or any existing pipeline stage; do not add a
CLI option that crops automatically on split.

## Acceptance

- [ ] Two overlapping reference boxes produce the expected union box and centroid-based face
  set on a synthetic two-part mesh.
- [ ] Disjoint frames trigger the min-keep refusal with no output file written.
- [ ] Sidecar cases: present -> carried with parent/operation; absent -> none; unreadable ->
  refused before write.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: ported crop_mesh.py using lib.scale_sidecar carry helpers. Synthetic tests: overlapping ref crops and carries sidecar; disjoint ref refuses with no output; unreadable parent sidecar refuses before write.
