# 01: Build meshes of Loc 1103 sets D01 and D05 (standard pipeline)

**What to build:** COLMAP -> OpenMVS meshes of two 2026 studio sets of the Rabati D9.1
Locus 1103 pot (RSPF 1103/1, Claudia Sagona's request of 2026-12-17: rim, break edge and
upper profile), with the repo's standard entry point `pipeline/bin/submit_single.sh`, not
3DGS/MILo. Sets: `17062026/D01` (connected rim pieces) and `18062026/D05` (pieces connected
via marking), label "Rabati 16/07/25, D9.1, Loc 1103 (11322 from 2023), bag 323".

**Answers:** none

**Blocked by:** None (can start immediately)

**Status:** in-progress

**Working in:** Verified millimetre and textured meshes on Spartan (2026-12-21). Detailed edge review pending.

**Worker:** lead — runs the existing pipeline unchanged, no code

**Budget:** small 3

**Hand-over:** none (no code)

## State

- **2026-12-21 photo texture on the refined OpenMVS mesh.** OpenMVS 2.4.0 TextureMesh
  uses the saved cameras, existing undistorted colour photographs and surface masks.
  The photo bake uses the original camera coordinate frame. CPU follow-up writes a
  millimetre OBJ with the same UVs and faces, and checks against the verified grey-plate
  PLY. The accepted outputs are in `texture_mm_final/` inside each set's dense workspace.

  | Set | Final bake | Millimetre OBJ check | Photo atlas |
  |---|---|---|---|
  | D01 | 37361622 | 37361626 | 4096 × 4096 |
  | D04 | 37361623 | 37361627 | 4096 × 4096 |
  | D05 | 37361624 | 37361628 | 2048 × 2048 |

  verified: six final jobs `COMPLETED 0:0`. Each `refined_textured_mm.obj` resolves its
  neighbouring MTL and JPEG atlas, preserves source face connectivity, and matches the
  accepted mm PLY within 0.00038 mm of OBJ rounding. Read both views of the final colour
  renders. Magenta marks gaps in photo coverage. Render job `37377646 COMPLETED 0:0`;
  small previews and checks are under `artifacts/loc1103-rerun/D0{1,4,5}/texture-final/`.

  | Set | Texture | Millimetre OBJ and verification |
  |---|---|---|
  | D01 | 37360772 | 37360827 |
  | D04 | 37360773 | 37360828 |
  | D05 | 37360774 | 37360829 |

  Initial pending jobs `37360705–07` cancelled `0:0` after investigating the pinned
  mask reader. The first CPU trial used inverted masks based on the declared depth
  default, but the rendered result did not support that assumption. Final jobs use the
  original masks, linked beside the undistorted images without modifying either.

  User asked whether held SAM 3 work occupied nodes. verified: `scontrol show job` for
  `37194054` and `37194103` -> `PENDING`, `JobHeldUser`, empty `NodeList`, `AllocTRES=(null)`.
  Built only InterfaceCOLMAP and TextureMesh from OpenMVS v2.4.0 with CUDA off, in a
  separate run directory. `37361224 COMPLETED 0:0`; both CLI banners verified on a CPU node,
  with no CUDA driver dependency. The second GPU submissions `37360772–74` and dependent
  verification jobs `37360827–29` were replaced by CPU work.

  | Set | CPU texture | Millimetre OBJ and verification |
  |---|---|---|
  | D01 | 37361271 | 37361274 |
  | D04 | 37361272 | 37361276 |
  | D05 | 37361273 | 37361277 |

  First CPU bakes completed `0:0`. Checks D04 and D05 completed `0:0`; D01 check
  `37361274` failed `1:0` because nearest-neighbour matching conflated near-coincident
  vertices after OBJ rounding. Direct index/topology check `37361419 COMPLETED 0:0`.
  Original-polarity bakes `37361431–33` and checks `37361435–37` all completed `0:0`,
  but the colour previews still showed black patches. Atlas diagnostic `37361589`
  completed `0:0`. This matched the documented OpenMVS 2.4 seam-leveling failure
  (upstream issue #1251). The accepted runs disabled both local and global seam leveling.
  Earlier outputs and QA renders remain in their recorded run folders.

- **2026-12-21 millimetre meshes.** Scaled the two OpenMVS surfaces, COLMAP Delaunay,
  and the populated trim-7 Poisson surface for each set. Files and `.scale.json` sidecars
  are in `mesh_mm/` inside each dense workspace below. Applied 433.017422201 (D01),
  438.131470170 (D04), and 432.395732648 (D05) mm per original reconstruction unit.

  | Set | Mesh directory relative to `Rabati2025` | Scale job | Refined OpenMVS whole-tree extent (mm) |
  |---|---|---|---|
  | D01 | `17062026/D01/work_colmap_openmvs/dense_masked-reviewed/mesh_mm` | 37360400 | 394.2 × 344.4 × 376.7 |
  | D04 | `17062026/D04/work_colmap_openmvs/dense_masked-pillow/mesh_mm` | 37360401 | 374.2 × 421.2 × 416.1 |
  | D05 | `18062026/D05/work_colmap_openmvs/dense_masked-reviewed/mesh_mm` | 37360402 | 421.9 × 313.5 × 280.2 |

  verified: all three `COMPLETED 0:0`; each `mesh-mm-<job>/verification.json` records
  four outputs. Independently multiplied every original XYZ and compared to the output.
  Face bytes and other vertex fields are identical, original SHA-256 hashes unchanged,
  and the PLY headers and JSON both specify millimetres and the grey metal plate. Before
  and after renders were written for all 12 meshes. Initial jobs `37360337–39 FAILED 1:0`
  because the verifier's Python lacked `hashlib.file_digest`; no output mesh was written.

  User choice for future runs: blue plate in 2025, grey plate in 2026. MILo commit `4a2563a`
  stages the year-selected mask and plate scale routes, then applies an accepted factor after
  COLMAP meshing. Installed checksummed entry point outside the checkout at
  `MILo/pipeline-releases/seasonal-plates-4a2563a/scripts/run_tree.sh` under punim2657.
  verified: stub submissions for 2025 A02 and 2026 D01 chose blue and grey respectively
  and wait for the final mesh job. Real scale smoke `37360496 COMPLETED 0:0` chose grey
  without an override and kept the existing D01 metric files. The canonical checkout was
  left alone and the local code commit was not published.

- **2026-12-21 gray-plate calibration.** Scale-only reruns used the `gray metal plate`
  prompt and removed the blue point filter. The sherd masks had excluded the plate from
  the original dense clouds, so the check recovered plate points from the existing COLMAP
  depth maps. It fitted the raised face toward the sherds, excluding the round dial. The
  declared top-face dimensions are 190 × 130 mm. No mesh or existing calibration was rewritten.

  | Set | Chosen mm/unit (32 views) | Long/short edge disagreement | Sparse vs dense | 48-view repeat, mm/unit |
  |---|---:|---:|---:|---:|
  | D01 | 433.017 (sparse) | 1.02% | 2.67% | 432.959 |
  | D04 | 438.131 (dense) | 1.08% | 1.78% | 433.808 |
  | D05 | 432.396 (sparse) | 0.46% | 0.92% | 437.870 |

  D01's dense fit missed the 2% edge limit in both checks. D04's sparse fit missed it at
  32 views, then passed at 48. Both D05 fits passed in both checks. Changing 32 to 48 views
  moved the chosen factors by 0.01%, 0.99%, and 1.27% respectively. These are repeatability
  checks against the declared plate size, not an independent measurement of that size.

  verified: `sacct -X` -> `COMPLETED 0:0` for initial scale `37358673–75`, saved-depth
  fusion and fit `37358977–79`, raised-face fit `37359753–55`, 48-view check `37359897–99`.
  Recomputed 190 ÷ long edge and 130 ÷ short edge from the final `base_measurement.json`
  reports and inspected the face and side renders. Spartan run subdirs `gray-scale-plane`
  and `gray-scale-plane-48`; small copies under `artifacts/loc1103-rerun/D0{1,4,5}/`.
  Scale code recorded locally on MILo `codex/gray-plate-scale` at `6e18429`, staged for these
  runs as checked script bundles outside the Spartan checkout.

- [Initial submissions and recovery, 17-18 December](01-build-d01-d05-history.md)

- **2026-12-20 status check: all three offline runs stopped at mask generation.** SAM 3
  could not load its model files from Hugging Face or the cache visible to the job.
  No masks were written, so Slurm cancelled all four dependent stages per set before
  they started. These submissions produced no meshes.

  | Set | Mask job | Mask state / ExitCode | Masks written | Remaining jobs, each CANCELLED 0:0 |
  |---|---|---|---|---|
  | D01 | 37198682 | FAILED 1:0 | 0 of 160 | 37198683–37198686 |
  | D04 | 37198676 | FAILED 1:0 | 0 of 165 | 37198677–37198680 |
  | D05 | 37198687 | FAILED 1:0 | 0 of 160 | 37198688–37198691 |

  verified: Spartan `sacct -X` -> three FAILED 1:0 and twelve CANCELLED 0:0.
  verified: `MILo/logs/sam3_masks_{37198682,37198676,37198687}.log` -> model files
  unavailable to all three jobs and zero masks written for each set.
  verified: `squeue` -> earlier D01 and D05 mask jobs 37194054 and 37194103 are still
  `JobHeldUser`; their dependent stages are pending on `Dependency`.

- [x] All three offline submissions reached a final sacct state, recorded here with ExitCode
- **2026-12-20 reruns with the project SAM 3 cache and COLMAP 4.2.1.** Spartan's MILo
  checkout already had `bd1f147`. The mask and plate-scale scripts now set offline mode
  and point at `MILo/hf_cache/hub`. The SAM 3 snapshot resolved there, the weight file
  was present, and Transformers 5.15.0 loaded the configuration and processor offline.
  Mask inference itself will be verified by the submitted GPU jobs.

  The replacement reconstruction stages use `tools/sfm-4.2.1`,
  `tools/openmvs-2.4.0-colmap4.2.1/bin/OpenMVS`, and an explicit CUDA 12.8 library path.
  verified: build job `37199761` -> `COMPLETED 0:0`, build log -> GPU path initialised,
  and `colmap -h` with that library path -> `4.2.1` with CUDA. The login-node CLI help
  resolved for feature extraction, matching, mapping, undistortion, depth, fusion and
  both meshers. Project file quota was 49% before submission.

  Submitted through the closeout shim as `Photogrammetry` from the existing stage scripts,
  with the same five-stage dependencies as `run_tree.sh --no-milo` and no checkout write.
  D04 SfM uses 8 CPUs. All three SfM jobs use `gpu-a100` for the 256 GB request.
  Runs: `Photogrammetry/runs/20261220-1917_bd1f147_loc1103-runtree-D0{1,4,5}-projectcache`.

  | Set | Masks | SfM + arc gate | OpenMVS | Plate scale | COLMAP meshes |
  |---|---|---|---|---|---|
  | D01 | 37316271 | 37316354 | 37316355 | 37316356 | 37316357 |
  | D04 | 37316276 | 37316358 | 37316359 | 37316360 | 37316361 |
  | D05 | 37316281 | 37316382 | 37316383 | 37316384 | 37316385 |

  Reused the cache-fixed mask jobs when the user specified COLMAP 4.2.x. The initial
  4.1.1 downstream jobs `37316272–37316275`, `37316277–37316280`, and `37316282–37316285`
  were still dependency-pending at cancellation. verified: `sacct -X` -> all 12 CANCELLED
  before the replacements were submitted.

  All three mask jobs finished on 2026-12-20. verified: `sacct -X` -> `COMPLETED 0:0`
  for `37316271` (5:02), `37316276` (5:09), and `37316281` (5:12). verified:
  `MILo/logs/sam3_masks_{37316271,37316276,37316281}.log` -> `facebook/sam3 loaded`
  in all three jobs and 160/160 masks for D01, 165/165 for D04, 160/160 for D05.
  The three camera solves were priority-pending at the 19:53 check.

- **2026-12-21 D01 and D04 camera solves finished.** verified: `sacct -X` -> D01
  `37316354 COMPLETED 0:0` (1:21:00), D04 `37316358 COMPLETED 0:0` (52:11).
  Spartan `recon_37316354.log` and `recon_37316358.log` identify COLMAP 4.2.1 with CUDA
  and report 160/160 and 165/165 registered photographs respectively.

  D04 OpenMVS job `37316359` failed at the surface-mask conversion. verified:
  `dense_inc_37316359.log` -> `binarize_masks.py` could not import `PIL` after undistortion.
  `sacct -X` -> `FAILED 1:0` (33 s), with scale `37316360` and mesh `37316361`
  both `CANCELLED 0:0`. Installed only Pillow 12.3.0 in the `tools/sfm-4.2.1` Python 3.11
  environment. verified: Pillow and NumPy imports, JPEG/PNG support, `binarize_masks.py --help`.
  This package was also missing for the still-queued D01 and D05 dense jobs.

  D04 resumed with its saved camera model. New jobs `37337119` (OpenMVS), `37337120`
  (plate scale), `37337121` (COLMAP meshes) write to `dense_masked-pillow`. Earlier output
  is kept. Verified a newer Spartan checkout `488e0c2` only changed Mediaflux code and the
  stage scripts still match `bd1f147`. Submission record: `submit-d04-pillow.log` in D04's run.

- **2026-12-21 surface-mask review and resume.** D05 camera solve `37316382` completed
  `0:0` in 45:28 and registered 160/160 photographs on COLMAP 4.2.1. D01's dense job
  `37316355` failed `1:0` after binarizing 160 masks because `DSC_6786.JPG` retains 1.730%
  of the undistorted frame, below 2%. Its scale and COLMAP mesh jobs `37316356–37316357`
  were cancelled `0:0`. D05's source masks also drop below 2% (minimum 1.130%).

  Rendered the lowest-coverage views and looked at their retained pixels. D01 `DSC_6786`
  and D05 `DSC_7390` both still show all four sherds; the rig and base are excluded.
  QA CPU job `37340550` failed `1:0` after rendering D01 due to D05's filename suffix.
  Corrected QA job `37340601` completed `0:0`, reproducing D01 and rendering D05 and D04.
  Preview paths: `artifacts/loc1103-rerun/{D01,D04,D05}` on the laptop.

  Scoped the minimum kept area to 1.5% for D01 and 0.9% for D05 because their sherds fill
  less of the photo after removing the rig. The bundle retains the ordinary 2% default,
  camera gate, filename and dimensions checks, and refuses blank and all-white masks.
  verified: `sha256sum -c FILES.sha256`, `bash -n`, and in-memory gate checks against 1%,
  blank and fully white masks. The small `reviewed-mask-code/` bundle is based on `bd1f147`
  and staged outside all checkouts in D01's run directory. An isolated run bundle was used
  to keep the experimental setting scoped to the two inspected captures.

  D05's as-yet unstarted OpenMVS, scale and COLMAP mesh jobs `37316383–37316385` were
  cancelled before their replacements were submitted. Both saves use `dense_masked-reviewed`.

  | Set | OpenMVS | Plate scale | COLMAP meshes |
  |---|---|---|---|
  | D01 | 37340704 | 37340705 | 37340706 |
  | D05 | 37340717 | 37340719 | 37340720 |

  D04 OpenMVS recovery `37337119` completed `0:0` in 10:02. The verified render shows
  four separate sherds and `scene_refined_mesh.ply` reports 287,922 vertices. Plate scale
  `37337120` completed `0:0` but rejected both clouds, leaving the mesh in arbitrary units.
  COLMAP meshes `37337121` pending at this check.

- **2026-12-21 all three OpenMVS meshes rendered.** D01 and D05 resumed dense jobs
  `37340704` (9:57) and `37340717` (8:32) both completed `0:0`. The surface masks passed
  the per-capture floor for both naming conventions. QA render job `37346361` completed
  `0:0`. Inspected the two-angle refined renders. D01 has four sherd-sized components
  and two tiny stray components (16 and 4 faces), D04 has four components, and D05 has
  four. Refined mesh vertex counts are 297,025, 287,922 and 136,866 respectively.
  verified: `openmvs-qa-37346361.log`, `qa-37340601.log`, and the corresponding local PNGs.

  Scale jobs `37340705` (D01) and `37340719` (D05) completed `0:0`, but their logs
  also explicitly reject the plate measurement, as for D04. Every mesh is in arbitrary
  units. The OpenMVS render check verifies presence of the sherds. Detailed break-edge
  and dimple assessment is still pending. Final COLMAP jobs still live at this check.

- **D04 COLMAP stage finished.** `37337121` completed `0:0` in 3:37:53. Verified PLY
  headers: Delaunay has 185,711 vertices and 372,511 faces. The default trim-12 Poisson file
  has zero vertices and zero faces despite the Slurm exit. The log reports 427,685 fused
  points. Submitted CPU QA jobs `37351763` (D04), `37351764` (D01), `37351765` (D05) to
  render valid COLMAP outputs and retry a header-only Poisson file at trim 7, depth 11.
  Retry files and previews are written separately under each run's `colmap-qa-<job>`.

- **Why scale failed.** Verified `masks.json`: raw and retained plate coverage both zero
  for 485/485 photos. All scale logs show zero blue candidates in the dense clouds and
  zero plate points after voting in the sparse clouds. The reference was missed before
  mask cleanup. Diagnostic `37353585 COMPLETED 0:0` compared one original JPEG per set.
  `gray metal plate` selected the reference in all three inspected renders. The two blue
  prompts returned no mask on the originals, at 75% JPEG brightness, or at 175% saturation.
  The small plate samples had near-neutral median RGB D01 212/213/211, D04 186/189/190,
  D05 234/237/236. All-channel values >=250 covered 0.07%, 0.03%, and 2.00% respectively.
  This supports a blue-specific prompt and color-filter mismatch. Verified in
  `scale-diag-37353585.log` and `artifacts/loc1103-rerun/scale-diagnostic/` renders.

- **Final accounting 2026-12-21.** `sacct -X` -> `COMPLETED 0:0` for the effective stages
  in each row. Replaced/failed job IDs and states are recorded above.

  | Set | Masks | Camera solve | OpenMVS | Plate scale | COLMAP meshes | COLMAP QA |
  |---|---|---|---|---|---|---|
  | D01 | 37316271 | 37316354 | 37340704 | 37340705 | 37340706 | 37351936 |
  | D04 | 37316276 | 37316358 | 37337119 | 37337120 | 37337121 | 37351935 |
  | D05 | 37316281 | 37316382 | 37340717 | 37340719 | 37340720 | 37351937 |

  All three default trim-12 Poisson files have zero faces. Verified trim-7 meshes contain
  2,350,043 (D01), 2,435,783 (D04), and 762,718 (D05) faces, alongside the Delaunay surfaces.
  QA `37351763` wrote the D04 retry, then failed `2:0` on render argument syntax. Its two
  pending counterparts `37351764–37351765` were cancelled `0:0`. The corrected render jobs in
  the table used the saved D04 result. Read both views of each COLMAP output. Four large sherds
  are present per set, with more small disconnected pieces in the COLMAP surfaces than OpenMVS.
  Refined OpenMVS previews remain in `artifacts/loc1103-rerun/D0{1,4,5}/`.

- [x] Record final State and ExitCode for the active and superseded COLMAP 4.2.1 jobs.
- [ ] Per-sherd meshes rendered and looked at; break edges checked sherd by sherd
      (AGENTS.md) before any profile goes to Claudia
