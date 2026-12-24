# AGENTS.md — pottery-photogrammetry (project)

Follow the workspace root **`../AGENTS.md`** (laptop ↔ GitHub ↔ Spartan) for all shared
rules. This file adds only the paths and domain notes specific to this repo.

## What this repo is for

The **COLMAP → OpenMVS** route from turntable photographs of Rabati pottery to per-sherd
meshes. This is the primary reconstruction route for the project.

**Route chosen 2026-09-02** over MILo for surface accuracy (one capture, seven sherds:
`../MILo/docs/notes/A02_MESH_METHOD_COMPARISON.md`).

- **Grog3D (mesh from a few photographs) was tried and set aside, 2026-12-25:** no break edge on any of
  seven A02 sherds. [docs/notes/GROG3D_TRIAL.md](docs/notes/GROG3D_TRIAL.md).
- **Check break edges sherd by sherd before feeding any mesh downstream.** On sherd SH5 no method
  produced a fracture edge, and a median across sherds hides that.
- **Judge fold by connected runs, not total length** (`scripts/experiments/measure_fold.py`):
  total length has faked a finding twice here.
- **Leave `regularity_weight` and `smooth` at their defaults.** A 2x2 test (job 29892523)
  showed neither recovers SH5's edge; that needs re-photography, not a parameter.

Measurements and the 2x2 table: [docs/notes/agents-detail.md](docs/notes/agents-detail.md).
## Paths

| What | Where |
|---|---|
| Spartan checkout (`REMOTE_ROOT`) | `/data/gpfs/projects/punim2657/Photogrammetry` |
| Photographs (`data_root`) | `/data/gpfs/projects/punim2657/Rabati2025/<date>/<group>` |
| OpenMVS binaries (built, not in repo) | `$REMOTE_ROOT/openmvs/install/bin/OpenMVS` |
| COLMAP | module `COLMAP/3.9-CUDA-11.7.0`, under `GCC/11.3.0` |
| Per-group outputs | `<data_root>/<date>/<group>/work_colmap_openmvs/` |
| Small fetched logs/renders | `./artifacts/` (gitignored) |

Groups reconstructed so far: `17062025/A02`, `A03`, `A04`, `03072025/N01`.

Workbench layout, and the harvest-then-delete procedure that goes with it: `../docs/agents/workspace-hygiene.md`. Deletion follows `../AGENTS.md` rule 13. Canonical checkout `/data/gpfs/projects/punim2657/Photogrammetry`; its `runs/` + `attic/` are not yet set up. Per-group outputs stay under `<data_root>/work_colmap_openmvs/`.

## Running it

The repo's own entry point works again as of 2026-09-02:

```bash
./scripts/remote/pull_and_sbatch.sh pipeline/bin/submit_single.sh 17062025/A02
```

Four fixes were folded in from what was, until now, a wrapper living in the MILo project
(`../MILo/scripts/run_photogrammetry.sh`, now superseded — do not use it). All four were
environment drift since November 2025; none was a fault in the pipeline's logic. The
reasoning for each sits next to the change: `pipeline/bin/pipeline_python.sh`, the comments
in `pipeline/config/pipeline_config.yaml`, and README → *Troubleshooting → Environment*.

1. The config read that discovers which modules to load ran on `python3`, which is now the
   `graphify` conda env with no PyYAML. The interpreter is named in the config instead.
2. `Python/3.10.4` loaded before `GCC/11.3.0` cannot resolve under Lmod. Module order is
   now compiler-first, and that Python module is dropped as redundant.
3. `validation.min_vertices: 100000` discarded every real sherd (18k-82k vertices) and kept
   the clamp rig and backdrop. Now 2000.
4. 64 G was OOM-killed at 67 G on one 5568x3712 image. Now 256 G in both submit paths.

### The pipeline's own interpreter

`environment.python_interpreter` is the venv `$REMOTE_ROOT/envs/pipeline` on the system Python
3.9 (not a module), pinned to the versions the MILo environment carried. Rebuild with
`pipeline/bin/build_env.sh` (keeps the old one); raising a pin is its own commit followed by
`scripts/experiments/env_parity.slurm`. Detail: [docs/notes/agents-detail.md](docs/notes/agents-detail.md).
## No untracked scripts at the Spartan checkout

New scripts are committed under `scripts/` or kept out of the checkout. The 2026-10-24 archive of
the old ones is `$REMOTE_ROOT/attic/untracked-scripts-20261024.tar.gz`. Detail:
[docs/notes/agents-detail.md](docs/notes/agents-detail.md).
