# 02: Fold in smoke-test findings from M04, N01, and D05

**Answers:** U16

**Type:** research

**Status:** needs-triage

**Blocked by:** None

## Question

Once the three queued Spartan smoke-test chains finish, record every cross-season edge case, gate outcome, runtime, memory peak, and failure mode that the unified `recon` tool must handle automatically (or surface clearly to the conservator):

- `03072025/M04` (2025 static marker strips beside turntable, `markers_usable: false`, blue plate, never reconstructed before): Slurm jobs `37606215`..`37606219`
- `03072025/N01` (2025 circular marker disc beneath blue plate, `markers_usable: true`): Slurm jobs `37606220`..`37606224`
- `18062026/D05` (2026 light-box rig, grey metal plate, marker disc, joining fragments): Slurm jobs `37606225`..`37606229`

Specifically document:
1. Auto-detection rules validated across 2025 blue plate vs 2026 grey plate, static strips vs turntable marker disc, and top-level vs `<date>/<tree>` capture paths.
2. Any mask, turntable arc-gate, scale-sidecar, magenta-texture, split-sherd, or clamp-hole-patch edge cases (including `sherd_02`-style 1-triangle self-caps or rollback outcomes).
3. Actual per-stage wall times, GPU/CPU/RAM usage, and disk footprints so the tool's Slurm resource defaults and ETA displays match reality.

## Comments
