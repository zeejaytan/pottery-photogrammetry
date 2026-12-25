# 05: Prototype local web UI and CLI dry-run on A01_v2 data

**Answers:** U16

**Type:** prototype

**Status:** needs-triage

**Blocked by:** 03, 04

## Question

Build a cheap, throwaway prototype under `pottery-photogrammetry/artifacts/recon-tool-proto/` (gitignored, never merged as production code) using real fetched `A01_v2` records and renders (`artifacts/clamp-hole-patch/a01-v2/`):

1. A clickable local web UI mockup showing a capture list, default vs Advanced run drawer (mock submit), 5-stage progress cards, and the real `A01_v2` before/after QA gallery with watertight/manifold badges (`10/10` sherds, `sherd_05` rollback dedup result, `sherd_02` note).
2. Sample CLI output for `recon run --dry-run`, `recon status --json`, and plain-English `recon status` so both human ergonomics and agent consumption can be judged together.

**Stop/feedback bar:** Conservator reviews the prototype and notes what to simplify, drop, or add before locking the Stage 3 spec.

## Comments
