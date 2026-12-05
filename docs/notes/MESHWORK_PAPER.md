# MeshWork (SoftwareX 2026): a paper on our route, read but not run

**What it is.** Wang, Andujar and Chica, "MeshWork: A Python framework for assisted geometry
processing in 3D reconstruction workflows", SoftwareX 36 (2026) 103283,
https://doi.org/10.1016/j.softx.2026.103283. It is a graphical front end that runs **COLMAP
followed by OpenMVS** (or AliceVision) in Docker, which is the same reconstruction route as this
repo, and then cleans close-range objects photographed on a table. Full text, with every figure
quoted from the paper: `papers/text/meshwork-softwarex2026.md` (pr-papers, added 2026-12-05).
Code: https://github.com/UPC-ViRVIG/meshwork, tag v1.0.2, MIT licence; nothing archived.

**Nothing here has been run on Rabati captures.** This note records where the paper touches
this pipeline, so that a later ticket can start from it.

## Where it touches this pipeline

- **Removing the surface the object stands on.** MeshWork takes "down" from the cameras
  (the mean of their up-vectors), searches the lowest layers of the cloud for a plane, and
  recommends how far above it to cut. We already mask out stands, clamps and background in each photograph before
  matching and dense reconstruction (`docs/MASKBUILD_USAGE.md`); theirs cuts the 3D cloud afterwards. Its own failure case is ours to
  watch: on a stone capital standing on a small plinth, the chosen plane cut into the object
  even at zero margin (Page 6 and Table 5 of the text). A sherd on a turntable with a small
  clamp is the same situation.
- **Merging two partial reconstructions.** It aligns two clouds of one object by point-to-plane
  ICP and tries scale factors near 1 at each step, because each reconstruction has its own
  arbitrary scale. That is the problem we would have in joining two separate captures of one sherd
  (for example, one of each face). Its authors say themselves that their perturbation tests "do not establish
  the recovery of the correct relative scale" (Conclusions); our coded targets set metric scale per
  capture (`pipeline/bin/scale_apply.py`), so scale should not need searching here.
- **What it does not do.** No ground control or scale bars (models stay at arbitrary scale),
  and a merged mesh is rebuilt by screened Poisson and loses its photo texture. Poisson is also
  the method that gave SH5 a speckled fringe instead of a break edge (see `AGENTS.md`), so a
  merged MeshWork mesh would need the same sherd-by-sherd break-edge check before going
  downstream.

## A word that means two things

*Registration* here means bringing two scans of **one object** onto each other. In the
reassembly papers (SfS++) it means placing **a different sherd** against a break. Settled by the
conservator on 2026-12-05; the row is in `docs/glossary.md`, "Same idea, different names".
