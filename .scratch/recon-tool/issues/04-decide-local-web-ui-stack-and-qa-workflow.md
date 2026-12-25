# 04: Decide local web UI stack and QA review workflow

**Answers:** U16

**Type:** grilling

**Status:** needs-triage

**Blocked by:** None

## Question

Decide the architecture and conservator-facing UX of the local web UI (`localhost`) built alongside the CLI from day one:

1. **Stack & lifecycle:** Minimal, maintainable laptop-only stack (e.g. Python FastAPI/stdlib server + lightweight HTML/JS/CSS vs React/Vite) launched via `recon ui` on `localhost`, with zero external hosting and clean Windows PowerShell compatibility.
2. **Core screens & flows:**
   - Capture browser (Rabati 2025/2026 trees, photo count, previous runs, detected season/plate badge).
   - Run submission form: clean zero-switch default button + collapsible **Advanced** drawer (`--with-milo`, `--with-colmap-mesh`, `--unmasked`, `--plate`, `--tag`, `--from`, dry-run preview showing exact Slurm jobs before submitting).
   - Live run status dashboard: plain-English stage cards (`masks → sfm → mvs → scale → texture/split/patch → QA`), updated via **on-demand / throttled one-shot SSH** (`squeue`/`sacct` + status JSON, obeying Hard Rule 1: zero daemon on Spartan and respectful of Spartan SSH rate limits).
   - Before/after QA gallery: photo-textured and grey-clay overviews + close-ups of every kept/skipped magenta spot, pass/warn/fail badges, one-click **Fetch sherds**, **Open folder for MeshLab**, and optional **Stage in visual-qa** (`C:/PR/visual-qa/`) for 3D orbit/overlay inspection.
3. **SSH resilience:** Single-connection multiplexing / tar streaming / caching so browsing captures and refreshing status never triggers Spartan `kex_exchange_identification` rate-limit resets.

## Comments
