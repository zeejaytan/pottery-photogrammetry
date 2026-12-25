# 03: Decide CLI verbs, run schema, and stage handoff gates

**Answers:** U16

**Type:** grilling

**Status:** needs-triage

**Blocked by:** 01

## Question

Decide the unified contract shared by the laptop CLI, agent skill wrapper, and local web UI:

1. **CLI command surface & naming:** Exact command name (e.g. `recon`) and verbs (`run`, `status`, `fetch`, `resume`, `review`, `list`/`captures`, `doctor`), default behavior (zero remembered flags), and `--advanced` / override flags (`--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--plate blue|grey|board`, `--tag`, `--from`, `--dry-run`, `--json`).
2. **Structured run & QA contract:** Exact JSON schema for `run_summary.json` (run id, git commits for `pottery-photogrammetry` and `MILo`, job IDs, stage states, scale provenance, defect counts, topology checks) and `qa_manifest.json` (overview + close-up renders, pass/warn/fail badges, `sherd_*.ply` paths) so CLI, agents, and web UI read one source of truth.
3. **Stage-to-stage handoff gates (U16):** Which checks refuse to proceed vs warn (photo count & naming, strict 1-ch `{0, 255}` binary masks with `mid_px=0` and no all-255/all-0 frames, turntable arc gate, seasonal plate/board scale acceptance, watertight/manifold check, duplicate-face check, `95%` punim2657 file-quota stop).
4. **Non-destructive run layout & Spartan job registry:** How each run maps to `<working area>/runs/<YYYYMMDD-HHMM>_<git7>_<tag>/`, how outputs avoid overwriting existing `work_colmap_openmvs/`, and how `PR_SPARTAN_TICKET` / `PR_SPARTAN_RUN` are passed cleanly.

## Comments
