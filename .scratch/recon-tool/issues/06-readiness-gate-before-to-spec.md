# 06: Readiness gate before locking Stage 3 spec

**Answers:** U16

**Type:** grilling

**Status:** needs-triage

**Blocked by:** 01, 02, 03, 04, 05

## Question

Verify the route is completely clear before invoking Stage 3 (`/to-spec`):

1. All cross-season edge cases and resource numbers from `M04`, `N01`, and `D05` (ticket 02) are folded into the CLI contract, handoff gates, and UI defaults.
2. Conservator feedback on the `A01_v2` prototype (ticket 05) is resolved.
3. No unowned fog remains for v1: confirm what belongs in v1 vs deferred to v2 (e.g., batch queue concurrency, packaging/installer, retiring `run_tree.sh` and `pipeline_main.sh`, agent skill wrapper format).
4. Confirm exact test/verification seams for Stage 3 (`to-spec`) — including a dry-run parity test, a real Spartan capture test, and a rendered QA gallery review.

## Comments
