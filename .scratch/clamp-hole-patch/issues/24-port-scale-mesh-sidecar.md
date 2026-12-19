# 24: Port `scale_mesh.py` + `.scale.json` sidecar (new mm mesh, header provenance, double-scale guard)

**What to build:** scaling a mesh writes a NEW millimetre mesh and leaves the original
untouched: coordinates multiplied by the factor, `comment units: millimetres` and the scale
provenance written into the PLY header, and a `<mesh>.scale.json` sidecar beside it. The
binary is streamed preserving the vertex layout and any extra vertex properties (for example
`origin`). A mesh already carrying a units comment, a present sidecar or an unreadable sidecar
is refused rather than scaled a second time. Ported from ticket 02 row 24.

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** resolved

**Worker:** opencode-go/deepseek-v4.1-flash

**Budget:** medium 5

**Hand-over:** DeepSeek — hidden check written by the lead before dispatch, kept outside the
worktree (never shown to the worker)

## Where the MILo fix is

- `C:/PR/MILo/scripts/scale_mesh.py:1-17,188-278` — new output file, header comments and
  sidecar, streaming write preserving non-xyz bytes, double-scale refusal (header marker or
  sidecar present/unreadable), layout checks.
- `C:/PR/MILo/scripts/scale_sidecar.py:1-33,48-60,90-110,155-240` — sidecar contract:
  suffix `.scale.json` (suffix replaced, not appended), `PRESENT`/`ABSENT`/`UNREADABLE`
  three states, `sidecar_path`, `sidecar_state`, `SCALE_FACTOR_KEYS` shape-only filtering.
- `C:/PR/MILo/slurm/scale_from_board.slurm:66-102` — scaled outputs are `<mesh>_mm.ply` and
  an existing `_mm.ply` is left alone.

## Files

| File | Change |
|---|---|
| `pipeline/lib/scale_sidecar.py` | new: sidecar path/state/read/write contract (three states; carry helper can be added here or in ticket 26) |
| `pipeline/bin/scale_mesh.py` | new: `--mesh --out --measurement <base_measurement.json>` plate-provenance path from MILo, plus `--capture`, `--method`, `--shape-only` as in MILo; write header comments + sidecar; refuse double scaling; preserve extra properties and face bytes |
| `pipeline/config/pipeline_config.yaml` | optional `scale:` defaults (units are millimetres); no change to existing manual-scale keys |

## Edge cases

- Vertex layout check: first three vertex properties x, y, z and x float32; unexpected layout
  or type refuses to guess. Stride is computed over all vertex properties; non-xyz bytes are
  copied unchanged.
- An existing `--out` file is overwritten as a new file only after all checks pass; the input
  mesh is never modified. The sidecar suffix replaces `.ply` (`foo.ply` -> `foo.scale.json`).
- Damaged sidecar is not the same as absent: refuse with the reason.
- `--measurement` that was REJECTED (`accepted: false`) must refuse.
- A `--out` already carrying `comment units:` in its header/content is handled by the same
  refusal rule if scaling is attempted again.

## Must not change

Do not change `manual_scale.py` scaling of the sparse model or existing `scale_apply`/
`scale_aruco` workflows; do not change split outputs yet (ticket 26); board path is ticket 25.

## Acceptance

- [ ] Scaling a synthetic PLY with an extra `uchar origin` property writes vertices scaled,
  faces byte-identical, extra property preserved, original unchanged, header marker and
  sidecar written with `mm_per_unit`.
- [ ] Re-running on the scaled file (header marker or sidecar present), and on a file with a
  corrupt sidecar, exits non-zero without writing an output.
- [ ] `scale_sidecar.py` returns the three distinct states for absent / valid / unreadable.

## Comments

- 2026-12-19, opencode-go/deepseek-v4.1-flash: ported scale_mesh.py and lib/scale_sidecar.py; import adjusted to lib.scale_sidecar. Synthetic PLY test: scaled output preserves uchar origin and face bytes, writes header marker + .scale.json, refuses double scaling via header and corrupt sidecar; original untouched.
