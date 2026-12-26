---
name: recon
description: Drive the unified photogrammetry `recon` CLI from an agent session using structured JSON output.
---

# recon — agent workflow

Use the `recon` command for Rabati photogrammetry work. Always prefer structured output and inspect flags from the CLI itself.

## Rules

1. Call `recon <verb> --json` for machine-readable output (`schema_version: "1.0"`). Do not scrape prose output.
2. Before any live submission, run `recon run <capture> --dry-run --json` (or `recon --dry-run ...`) and verify the plan, Slurm chain, resources and inode quota.
3. Check `recon --help` and `recon <verb> --help` for the authoritative flag list. Never guess or invent flags.
4. Use `recon doctor --json` first when a Spartan environment or tool path is in doubt.
5. Use `recon captures --json` (or `--refresh`) to pick a capture and see photo counts, seasonal plate and previous runs.
6. Submit with `recon run <capture> --json`; resume only from `recon status <run_id> --json` evidence using `recon resume <run_id> --from <stage> --json`.
7. Fetch with `recon fetch <run_id> --json`; it writes to gitignored `artifacts/recon/<run_id>/` and never overwrites local `qa_review.json`.
8. Review with `recon review <run_id> ... --json`. Saving a verdict is local only; `--sync-index` is an explicit opt-in write to Spartan `runs/index.tsv`.
9. For interactive eye-checks, launch `recon ui --no-open` (strictly local on `127.0.0.1`); do not expose it publicly or leave background servers running.
10. Never leave a daemon, watcher or always-on SSH connection on Spartan; every operation is one-shot SSH + Slurm.

## Verbs

`recon` has eight verbs: `doctor`, `captures`, `run`, `resume`, `status`, `fetch`, `review`, `ui`.
Consult `recon --help` for their flags rather than relying on a copied option table.
