# Clamp-hole patch and clamp-stub repair — repair every clamp defect on cropped sherds, marked as patched

**What this is:** a new pipeline step after the sherds are split out (`pipeline/bin/split_sherds.py`,
stage 3). It repairs **every clamp defect** on each sherd mesh, not only open holes: open holes
the clamp jaws left; protruding **clamp stubs** (spikes, horns, ridges or other clamp-blended
geometry standing proud of the face); and clamp areas a mesher closed over into a hump, dent or
patch that does not continue the face. A stub is removed back to clean clay and the face is
continued across it; holes and closed-over patches are continued smoothly across them, like the
rest of the sherd's face. Where two surfaces meet inside the repair, the edge copies the shape of
the scanned edge on either side: as sharp or as worn as the sherd's own edge, nothing invented.
Every added or replacement vertex and triangle is marked **patched** in the PLY; removed stub
geometry is recorded. The unpatched sherd is never overwritten.

**Answers:** U23 (`C:/PR/intent/U23-does-patching-clamp-holes-stop-false-break-edges.md`)

**Prior work searched:** GitHub "Liepa hole filling", "hole filling fairing python", "potsherd
clamp occlusion hole filling"; trimesh PLY exporter source; papers on pottery-tree capture.
Found: generic hole fillers only, none for sherds:
https://github.com/russelmann/hole-filling-liepa (MIT, Liepa coarse fill; PyPI wheels for
Python 3.9 on Windows/macOS only, not Spartan's Linux),
https://github.com/kentechx/hole-filling (MIT, Liepa triangulate-refine-fair on libigl, a new
dependency), https://github.com/ssh4net/MeshRepair (GPL-3, CGAL C++ build, bi-Laplacian
fairing). Field practice on clamp rigs leaves the clamp area out rather than filling it:
Tell el-Burak (https://doi.org/10.1016/j.culher.2024.03.012: "the points covered by the clamp
are neglected"), Karasik and Smilansky 2008 (https://doi.org/10.1016/j.jas.2007.08.008: the
clamp-covered portions "consist mainly of the fracture surfaces"). trimesh 4.x writes
`vertex_attributes` / `face_attributes` as extra PLY properties
(https://github.com/mikedh/trimesh/blob/main/trimesh/exchange/ply.py, `include_attributes`).
Second, fuller search 2026-12-18 (sharp-feature hole filling, context-based completion, heritage
practice): see "Method and tool" below and [method-research.md](method-research.md), which
carries its own list of searches.

**Related:** MILo `docs/notes/2026-08-20-visibility-and-hole-fill-design.md` (method, `origin`
field, A03 hole measurements); MILo `docs/notes/A03_BENT_SOLVE_AND_CLAMP_ARTEFACTS.md` ("added
geometry is worse than missing geometry"); SfS++ `.scratch/pota-repro/issues/285-pot-c-01-scan-gap.md`
(a scan gap read as a false break edge); `C:/PR/intent/U14-*.md` (added surface must be told
apart from scanned surface).

## Method and tool (researched 2026-12-18; agreed by the conservator 2026-12-19)

Full findings with sources: [method-research.md](method-research.md). Your own paper collection
(`C:/PR/papers/`) has nothing on hole filling, marking added surface, or clamp occlusion
(paper-reader, same day).

- **Holes on one face: CGAL `triangulate_refine_and_fair_hole`** (CGAL 6.2.1,
  [docs](https://doc.cgal.org/latest/PMP_Mesh_repair/group__PMP__hole__filling__grp.html)). It is
  the reference implementation of Liepa (2003), the method the August MILo design named:
  triangulate the hole, add points at the surrounding density, then solve for the smoothest
  surface that meets the rim, with `fairing_continuity` 1 so it matches the surrounding slope at
  the rim. It returns the new faces and vertices, which gives the `origin` marking directly.
  The same call is wrapped by the MeshRepair command-line tool
  (https://github.com/ssh4net/MeshRepair, GPL-3, Linux build). This replaces the fill ticket 03
  had us writing by hand. Simpler fillers (PyMeshLab, Open3D, MeshFix) add no points inside the
  hole, so a large hole on a curved face is bridged by flat chords; by the researcher's
  arithmetic, a 27 mm hole on a 50 mm radius leaves the patch about 1.8 mm off the true surface.
  On the concave inner face that would stand proud, which rule 4 forbids.
- **Holes that cross an edge: no tool does this; published methods give the structure.** Wang
  et al. 2012 (https://doi.org/10.1016/j.cag.2011.12.007) and Xia and Zhang 2017
  (https://doi.org/10.1080/16864360.2017.1287677) find the edge on either side of the hole, join
  its two ends with a smooth curve (a cubic spline or an Euler spiral), split the hole along that
  curve, and fill each part as a face hole. We would follow that structure and fill each part
  with CGAL. **What is ours and unpublished:** both papers are for machine-made (CAD) shapes and
  make the edge inside the hole perfectly sharp. Neither copies a worn edge's measured
  cross-section, and neither was tested on noisy scans; no code was released for either.
  Copying the cross-section from the scanned edge either side (decision 3) is therefore our own
  step, and the known-answer tests in ticket 04 are what make it trustworthy, not a citation.
- **What practice does instead.** The pottery-tree authors photograph each tree twice with the
  clamps moved and merge the real surface; by default they leave the hole, which "did not affect
  automated measurements" (Rummel 2024, https://doi.org/10.1515/opar-2024-0011). They also trim
  the clay just around the clamp, because the mesher blends clamp and sherd there. Commercial scan
  software (Artec Studio, Geomagic Wrap) offers smooth or curvature-following fills with no
  edge-keeping mode; Geomagic's partial and bridge fills let an operator split a hole at an
  edge by hand. A second photo pass is the only fix that invents nothing, and it is **ruled
  out** (conservator, 2026-12-18): it halves how many trees can be photographed in a
  time-limited field season in Georgia. So the patch is the route for every season, not a
  stopgap for 2025-2026.
- **Rim trim (from Rummel 2024, to confirm in ticket 01):** before filling, check on the
  renders whether a band of clamp-blended surface sits round each rim, and if so trim it
  so the fill starts from clean clay. The same trim removes a protruding clamp stub before
  the face is continued across it.

## Why

The reassembly side splits a sherd into inner face, outer face and break by how smoothly the
surface curves. Every open hole adds a rim that it can read as an edgeline. On Pot C 01 and Pot
J 01 a scan gap already "reads as a second broken edge the sherd does not have" (SfS++ ticket
285). A hole left open is never safe: it yields a false edgeline and a missing surface either
way (conservator, 2026-12-18). A patch that carries each surrounding surface across the hole,
and rebuilds the edge where two of them meet, removes that false rim. Clamp stubs and closed-over
patches are the other half of the same trouble: a raised spike or ridge, or a face that
bulges or dips where the clamp was, is geometry no sherd has and reads as shape or a break edge
in reassembly; removing the stub and making the surface smooth like the rest of the sherd's
face (conservator, 2026-12-19) is part of the same repair. Marking it in the file keeps the
record honest: the conservator can always see which surface no camera saw.

## Decisions (conservator, 2026-12-18, round 1 of the grill; scope amended 2026-12-19)

1. **Every clamp defect, not only open holes** (conservator, 2026-12-19: "amend this spec's
   scope to not just patch, but also fix the stub, make the surface smooth like rest of the
   sherds face"; supersedes "open holes only", 2026-12-18). Three kinds, all repaired:
   - **Open clamp holes:** a gap in the cropped sherd's mesh where the clamp hid clay.
   - **Clamp stubs:** protruding spikes, horns, ridges or clamp-blended geometry standing proud
     of the sherd face (on A03's plain OpenMVS mesh these sit at the clamp boundary, at
     clamped rims up to 16 mm above the surrounding fitted surface, with per-sherd protrusions
     13–35 mm). Remove the stub back to clean clay and continue the face across it so no raised
     remnant or step remains.
   - **Closed-over clamp patches:** clamp areas the mesher closed silently (no open hole),
     including a hump, dent or irregular patch that does not continue the face; reconstruct so
     the surface runs on like the rest of the sherd's face.
   The repaired surface must be smooth like the rest of the same sherd's face (decision 4),
   not only free of holes.
2. **Every hole is repaired, including those that touch a break edge or run through the wall**
   (conservator, 2026-12-18, correcting round 1 after seeing A03 sherd 2: "some holes touch
   the edge, i need them all repaired, a hole cannot generate correct edgeline and surface").
   On sherd 2 the clamp holes sit along the top edge: hole 0 (perimeter 100.8 mm, up to ~27 mm
   across) runs through the wall with 44 % of its rim facing the opposite way; hole 1 (60.7 mm,
   ~18 mm across) notches the same edge (MILo `artifacts/A03_metric/renders/sherd_2_hole_closeups.png`).
   The same edge copying applies where a stub removal or closed-over patch reaches a break edge.
3. **Smooth shape, no copied relief, and the edge copied from the sherd.** Each surface the
   repair touches (inner face, break, outer face) is continued smoothly across it (Liepa 2003:
   triangulate, refine to the surrounding triangle size, fair with two rings of real vertices
   held fixed). Where two of those surfaces meet inside the repair, the edge follows the rest
   of the sherd: its cross-section is measured on the scanned edge just outside the repair on
   each side and carried across, blended from one side to the other. The repair makes it
   neither sharper nor more rounded than the sherd's own edge (conservator, 2026-12-18: "not
   sharper or rounded off, it should follow rest of the sherds, don't invent anything"). If the
   surfaces either side do not meet in a continuing edge, the repair fails and is reported
   rather than guessed. The edge through the repair is an **inferred edgeline**: it lies on
   patched vertices and is marked as such. Colour is "clone-stamped" from the neighbouring face
   when the mesh has colour; **today's sherd meshes carry none** (positions and normals only),
   so the colour part does nothing yet and is not built in this spec.
4. **No bulge, and the repaired face is as smooth as the rest of the sherd.** No repaired,
   patched or stub-replacement vertex stands outside any surrounding fitted surface by more
   than **0.1 mm**. An inward dip is allowed only as far as the surface still continues the
   face. After repair, local roughness over the repaired area must be no worse than over the
   rest of the same sherd's face, measured the same way (on A03 plain OpenMVS, 3 mm plane-fit
   RMS median 0.13 mm, p90 0.33 mm; ticket 04 measures both areas on the same mesh). No stub,
   ridge or step may remain standing proud.
5. **Marked in the file, and removals recorded.** Every vertex and triangle carries `origin`
   (`uchar`): 0 = scanned, 1 = patched (hole fill, stub removal/replacement or closed-patch
   repair); the field the August MILo design reserved. The JSON record also records removed
   stub geometry (vertices, triangles, area mm², protrusion extent mm). A JSON record sits
   beside each patched mesh.
6. **The original is kept.** Patched meshes are new files; the split sherd is never
   overwritten.
7. **No size limit.** Every hole is repaired whatever its size (superseded the 8 mm limit,
   2026-12-18) and every stub is removed whatever its size. Size is recorded, and holes over
   8 mm across or stubs protruding over 8 mm are flagged `large` on the contact sheet so the
   conservator looks at them first. The one exception is the sherd's own outline if a mesh is
   an open sheet rather than a closed solid: that is not a hole (see the defaults).
8. **Patched and repaired surface is never measured.** It takes part in telling face from
   break edge, and is excluded from every mm measurement (thickness, surface gap, roughness)
   and every score. An edgeline segment that runs along patched vertices is inferred: it is
   excluded from the edgeline score against the authors' lines, and reported as a length in mm.
9. **Where it lives:** this repo. Anything MILo has fixed that this pipeline lacks is carried
   back here too (ticket 02 lists them; each port gets its own ticket).
10. **Tested three ways:** known-answer tests (cut a hole, add a clamp-like stub, or close a
    patch with a hump; repair; compare with the known surface in mm, and check no bulge and
    smoothness no worse than the surrounding face); a downstream test on repaired copies of
    Pot C 01 and Pot J 01 (false edgeline gone); before/after renders for the conservator.
11. **Automatic, then the conservator's eye.** The step runs on every split sherd and writes a
    contact sheet; patched sherds go downstream only after the conservator has looked at it.

## Defaults set without a second round (for the conservator to check)

Round 2 (measurement limits, record details) was not asked: this spec was finished in an
unattended session. These are the defaults; each is one config value and can be changed.

- **How many surfaces a hole touches.** The normals of the two rings of real vertices round
  the hole are grouped (k-means on unit normals, k = 1, 2 or 3, the smallest k whose groups
  each lie within 45° of their mean); groups whose means differ by more than 60° count as
  separate surfaces. One surface: a face hole. Two: a hole over an edge. Three: a hole through
  the wall (inner face, break, outer face). Ticket 01 measures this on real holes before ticket
  03 fixes the two angles.
- **Outline, not hole.** A loop longer than **150 mm** is treated as the outline of an open
  sheet and not filled (A03's longest clamp hole is 100.8 mm); it is listed, so a wrong call
  is visible.
- **Finding stubs and closed-over clamp patches.** Open holes are found from boundary loops.
  A **stub** is a connected piece of clamp-blended geometry at a clamp contact standing
  outside the fitted continuation of the surrounding face (on A03 plain OpenMVS: 26 clusters
  over ten sherds, 13–35 mm protrusion per sherd). A **closed-over patch** has no boundary
  loop; it is located from the clamp-mask/clamp-contact footprint on the surface (or a
  per-vertex view count if one exists) and repaired toward the face continuation. Ticket 01
  inventories both alongside open holes; ticket 03 fixes the detector's thresholds. A
  smoothly closed patch is in scope even when its deviation is below 0.1 mm, because it is
  unobserved surface, not because it is a bump.
- **What 0.1 mm "outside" and smoothness are measured against.** For each surface touched, a
  smooth quadric fitted to its ring or surrounding real vertices, along that group's mean
  outward normal. For a stub, the reference is the fitted continuation of the surrounding
  face it stands above; for a closed-over patch, the fitted continuation of the face around
  it. The scan's own noise on flat geometry is 0.186 mm (`docs/notes/agents-detail.md`), so
  0.1 mm against the *raw* removed surface could never be met; against the fitted surface it
  is a guarantee the code enforces. Smoothness is compared as 3 mm plane-fit RMS over the
  repaired area against the rest of the same sherd's face. The known-answer test compares the
  repair with the known surface and passes when its 95th-percentile outward deviation is no
  larger than the sherd's own scan noise and its smoothness is no worse than the surrounding
  face.
- **Record file.** `sherd_NNN_patched.json`: per defect, an id, `kind` (`hole`, `stub`,
  `closed-patch`), centre (x, y, z, mm), surfaces touched (1-3) and kind (`face`, `edge`,
  `through-wall`); for holes: rim vertex count, perimeter (mm), span (largest rim-to-rim
  distance, mm); for stubs: protrusion extent (mm), worst height removed (mm), removed
  vertices/faces/area (mm²); for all: area added (mm²), inferred edge length (mm), worst
  outward step before and after the 0.1 mm clamp (mm), repaired-area and surrounding-face
  smoothness (3 mm plane-fit RMS, mm), the `large` flag, and the outcome (`repaired`,
  `outline`, or `failed: <reason>`); per mesh, the input path, the mm-per-unit and where it
  came from, the method (`liepa2003-multisurface`, stub trim, closed-patch fairing), the git
  commit and the UTC date. A `failed` defect is a fault to fix, never an accepted outcome.
- **Units.** Every limit is in mm. Split sherds are in reconstruction units today, so the
  patch step refuses to run unless it is told the mm-per-unit (a command-line value, recorded
  in the JSON). Reading the scale record MILo writes beside each mesh comes with the scale
  port (ticket 02 lists it).
- **Off by default.** The step is wired into `pipeline_main.sh` behind
  `patch_clamp_holes.enabled: false` in `pipeline/config/pipeline_config.yaml`, and switched
  on only after ticket 04's contact sheet is signed off.

## Tickets

| # | Title | Type | Blocked by |
|---|---|---|---|
| 01 | Inventory clamp defects on A03's split sherds: open holes, stubs, closed-over patches | probe (code, small) | none |
| 02 | List the MILo fixes this pipeline still lacks | research (read-only) | none |
| 03 | Repair step: fill holes, remove stubs, repair closed patches, rebuild edges, mark `origin`, write the record | code | 01 |
| 04 | Known-answer, downstream and eye tests; switch the step on | task (runs, renders) | 03 |
| 05 | Tool trial: CGAL's hole fill from the pipeline's Python 3.9 on Spartan | probe | none |

Ticket 03 is blocked by 05 as well as 01: it calls CGAL through whichever route ticket 05 shows
works on Spartan.

Port tickets from ticket 02 are issues 06-30 (one per open row of its table).

## Out of scope

- Recovering the actual clay surface under the clamp (no photograph saw it): the repair is an
  inferred smooth continuation, marked patched, never recovered surface.
- Colour and texture patching (no coloured sherd mesh exists yet).
- Re-photographing with the clamps moved (Göttlich et al. 2020; Rummel 2024): ruled out for
  every season by the conservator, 2026-12-18, because it halves capture throughput in the
  field.
- Replacing any corpus piece (Pot C 01, Pot J 01) with a repaired one.
