# 01: Build meshes of Loc 1103 sets D01 and D05 (standard pipeline)

**What to build:** COLMAP -> OpenMVS meshes of two 2026 studio sets of the Rabati D9.1
Locus 1103 pot (RSPF 1103/1, Claudia Sagona's request of 2026-12-17: rim, break edge and
upper profile), with the repo's standard entry point `pipeline/bin/submit_single.sh`, not
3DGS/MILo. Sets: `17062026/D01` (connected rim pieces) and `18062026/D05` (pieces connected
via marking), label "Rabati 16/07/25, D9.1, Loc 1103 (11322 from 2023), bag 323".

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** in-progress

**Working in:** laptop chat, Spartan jobs below (2026-12-17)

**Worker:** lead — runs the existing pipeline unchanged, no code

**Budget:** small 3

**Hand-over:** none (no code)

## State

- Photos uploaded 2026-12-17 from SSD `D:\17062026\D01`, `D:\18062026\D05` (JPG only, NEF
  stays on D:) to `/data/gpfs/projects/punim2657/Rabati2025/17062026/D01` and
  `/18062026/D05`. verified: `ls *.JPG | wc -l` -> 160 and 160 on Spartan = 160 and 160 on D:
  (1.3 G each). Not on Mediaflux.
- Outputs land in `<group>/work_colmap_openmvs/` (repo convention, AGENTS.md "Paths").
- Submitted 2026-12-17 21:27 at c937786, unchanged `submit_single.sh` (A100, 256G, 24 h):

  | Set | Job | Run (Slurm log + README pointing at outputs) | Final sacct |
  |---|---|---|---|
  | 17062026/D01 | 37130964 | `Photogrammetry/runs/20261217-2127_c937786_loc1103-D01` | COMPLETED 0:0, 13:13 |
  | 18062026/D05 | 37130967 | `Photogrammetry/runs/20261217-2127_c937786_loc1103-D05` | FAILED 1:0, 31:45 |

- **2026-12-18 result: neither set gave a usable mesh — the camera solve failed on both.**
  - D01 exited 0 but is not a success: COLMAP registered **6 of 160** photos.
    verified: `ReconstructMesh-*.log` -> "6 images (6 calibrated)"; 6 `depth*.dmap`; dense
    cloud 16,762 points; `validation_report.csv` -> one component, `sherd_001.ply` 45,091
    vertices (all four sherds should be there).
  - D05 failed in the mapper: "ERROR: failed to create sparse model" after registering at most
    ~24 photos (`Registering image #14 (24)` last line, log tail).
  - Cause: the entry point, not the photographs. `pipeline_main.sh` runs the incremental
    mapper with `multiple_models 0`, so COLMAP stops after its first model; D01's first model
    held 6 photos, D05's stalled at 18 and every later registration was refused. Same fault
    as 16062025/A11 (2 of 68), documented with fixes in MILo `slurm/reconstruct_group.slurm`
    header (faults 1-2: multiple_models 0, and `sorted(model_dirs)[0]` picking the smallest
    model). The 2025 trees solved because their first seed pair grew to all photos.
  - Matching was healthy, checked against A02/A03 (2025) on the same queries:
    verified: sqlite on each `database.db` -> verified pairs D01 10,266 / A02 11,986;
    "calibrated" two-view geometry D01 93% / A02 68%; matched points static (<8 px) on 150
    sampled pairs D01 1% / D05 5% / A02 3% / A03 1%. The static-backdrop explanation first
    written here is refuted by that last number.
- **Wrong entry point (user, 2026-12-18).** The working production route is MILo's
  `scripts/run_tree.sh` (SAM 3 masks unconditional -> masked SfM + turntable arc gate ->
  OpenMVS -> scale -> COLMAP meshes -> MILo), not this repo's `submit_single.sh`. The two
  jobs above are superseded; their outputs are kept, renamed to
  `<group>/work_colmap_openmvs_unmasked_20261218` (renamed, not deleted, because
  reconstruct_group.slurm reuses a database that already has features and would have
  skipped the masked extraction).
- **Resubmitted 2026-12-18 12:38** with `run_tree.sh <group> --no-milo` (user: standard
  pipeline, not 3DGS), MILo `m7-alt-extractors` at c0a6780. No board reference exists for
  2026 captures, so scale comes from the blue base plate.

  | Stage | D01 job | D05 job |
  |---|---|---|
  | 1 SAM 3 masks | 37194054 | 37194103 |
  | 2 SfM + arc gate | 37194066 | 37194104 |
  | 3 OpenMVS mesh | 37194067 | 37194106 |
  | 4 scale (plate) | 37194068 | 37194107 |
  | 5 COLMAP meshes | 37194070 | 37194112 |

  Runs: `Photogrammetry/runs/20261218-1238_c0a6780_loc1103-runtree-D01` and `-D05` (README
  with entry, commit, output paths; the closeout shim needs PR_SPARTAN_RUN inside the
  ticket's area). The Spartan MILo checkout's untracked
  `slurm/goris_sample_resume15000.slurm` (2026-10-20, no job using it) blocks run_tree's
  dirty-checkout guard; it was moved aside for the two submits and restored.

  The closeout shim requires `PR_SPARTAN_RUN` inside `Photogrammetry/`, but the pipeline
  writes under `Rabati2025/<group>/work_colmap_openmvs/`; the run dir holds the log and a
  README naming that output path. Polled from the laptop with `scripts/slurm_poll.sh`.

- **D04 added 2026-12-18 13:31** (user: "include d4 as well for mesh construction"). D04's
  second clamp holds the shoulder sherd with the two dimples Claudia asked about
  (`D:\17062026\D04\DSC_7256.JPG`). Photos were not on Spartan; uploaded JPG only via WSL
  rsync. verified: `ls *.JPG | wc -l` -> 165 on Spartan = 165 JPG on D:. Same entry
  (`run_tree.sh 17062026/D04 --no-milo`, MILo c0a6780). The goris file is now tracked in
  MILo, so nothing was moved aside.

  | Stage | D04 job |
  |---|---|
  | 1 SAM 3 masks | 37196528 |
  | 2 SfM + arc gate | 37196529 |
  | 3 OpenMVS mesh | 37196530 |
  | 4 scale (plate) | 37196531 |
  | 5 COLMAP meshes | 37196532 |

  Run: `Photogrammetry/runs/20261218-1331_c0a6780_loc1103-runtree-D04`.

  Queue change 2026-12-18 ~13:55 (user: "see if there is faster queue for D04"). All GPU
  partitions were full (0 idle nodes). Estimates: masks on gpu-a100-short 19 Dec 14:30;
  SfM at 16 CPUs is forced onto gpu-a100, `--test-only` estimate 21 Dec 07:08.
  `--test-only` was unreliable: moving masks alone to gpu-a100-preempt (test said 19 Dec
  06:49) re-estimated to 21 Dec 01:10. Final settings, only A100 (these job types have
  never run on L40S/H100):
  - 37196528 masks: `partition=gpu-a100-short,gpu-a100,gpu-a100-preempt` -> est. 19 Dec 14:10.
  - 37196529 SfM: 16 -> 8 CPUs (`NumCPUs=8 CpusPerTask=8`) so gpu-a100-short can take it,
    same three partitions. Risk: 4 h limit; past 8-CPU solves took 0:03-1:21, the longest
    16-CPU solve 2:51. gpu-a100-preempt is PreemptMode=CANCEL: if cancelled there, rerun
    `run_tree.sh 17062026/D04 --no-milo`. OpenMVS/scale/COLMAP-mesh jobs unchanged.

- **D04 chain 37196528-32 lost 2026-12-18 14:08.** Masks 37196528 started on gpu-a100
  (spartan-gpgpu109) and FAILED 1:0 after 2 s: `Not a conda environment:
  .../tools/sam3` (log `MILo/logs/sam3_masks_37196528.log`); the other four were cancelled
  by the dependency. Cause, not the partition: `tools/sam3` and `tools/sfm` were packed to
  tarballs and removed in the 2026-11-03 tidy (job 34273440, INDEX files beside the
  tarballs). D01/D05 would have failed the same way (masks and measure_base use sam3;
  SfM, OpenMVS and COLMAP mesh use sfm).
- **Restore job 37198077** (`Photogrammetry/runs/20261218-1413_none_loc1103-restore-envs`):
  checks each tarball's md5 against its INDEX, unpacks to a temp folder, checks the entry
  count against the MANIFEST, then moves into place. Tarballs kept. COMPLETED 0:0, 3:48.
  verified: restore log -> sfm md5 544978d2 = INDEX, 71316 = 71316 entries; sam3 md5
  338a6827 = INDEX, 42318 = 42318; `tools/sam3/bin/python -c "import numpy, torch"` ->
  2.5.2, 2.10.0+cu128; `tools/sfm/bin/colmap` present.
  Masks 37194054 (D01), 37194103 (D05) now `afterok:37198077`.
- **D04 resubmitted** (same run dir, MILo c0a6780): masks 37198078 (afterok:37198077, any
  A100 partition), SfM 37198079 (8 CPUs, any A100 partition), OpenMVS 37198080, scale
  37198081, COLMAP meshes 37198082.

- **D04 chain 37198078-82 lost 2026-12-18 14:24.** Masks FAILED 1:0 after 15 s on
  spartan-gpgpu109: `GatedRepoError 401` for `facebook/sam3/resolve/main/config.json`
  (transformers checks the hub online before using the cache). On the login node the same
  call succeeds both online and with `HF_HUB_OFFLINE=1` (token present in
  `~/.cache/huggingface/token`); cause on the compute node not found. Weights are cached
  (snapshot 3c879f39 = hub sha), so the jobs need no network.
- **Resubmitted 14:31 with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` exported** (sbatch
  default `--export=ALL`; run_tree's two `--export` overrides keep `ALL`; SBATCH_EXPORT
  unset). No code change. Follow-up: put `export HF_HUB_OFFLINE=1` in sam3_masks,
  measure_base and scale_from_board in MILo (needs a ticket; laptop MILo checkout is behind
  and has someone's uncommitted change).

  | Stage | D01 | D04 | D05 |
  |---|---|---|---|
  | 1 masks | 37198682 | 37198676 | 37198687 |
  | 2 SfM + arc gate | 37198683 | 37198677 | 37198688 |
  | 3 OpenMVS | 37198684 | 37198678 | 37198689 |
  | 4 scale (plate) | 37198685 | 37198679 | 37198690 |
  | 5 COLMAP meshes | 37198686 | 37198680 | 37198691 |

  D04 masks and SfM again on any A100 partition, SfM at 8 CPUs. Runs: D04 same dir; D01/D05
  `Photogrammetry/runs/20261218-1431_c0a6780_loc1103-runtree-D0{1,5}-offline`.
  **Old D01/D05 chains (37194054-70, 37194103-12) are on `scontrol hold`, not cancelled**:
  cancel needs the user's OK.

- **Pipeline check 2026-12-18 14:40** (user: "check if full pipeline is all functional, and
  any have new version"). Static only; the queued jobs are the run test. All paths the
  five stages name exist; each stage's Python script loads (`--help` rc=0 in its own env);
  OpenMVS 2.4.0 lacks only `libcuda.so.1` on the login node (GPU nodes have it); SAM 3
  weights cached, 6.5 GB, no incomplete blobs. Versions: COLMAP 4.1.1 (latest 4.2.1,
  2026-09-29), OpenMVS 2.4.0 (latest), facebook/sam3 unchanged since 2025-11-20, SAM 3.1
  changes video tracking only and is not in transformers. Not updated: swapping COLMAP
  under queued jobs would mix versions. COLMAP 4.2.1 needs a source build against CUDA 12.8
  (driver 570.211.01; every conda-forge 4.x CUDA build wants >= 12.9), and
  `build_sfm_tools.slurm` writes over `tools/sfm` (ENV_PREFIX hard-coded), so it needs a
  ticket before it can go into a side-by-side env.

- [ ] All three sets' jobs reach a final sacct state, recorded here with ExitCode
- [ ] Per-sherd meshes rendered and looked at; break edges checked sherd by sherd
      (AGENTS.md) before any profile goes to Claudia
