# Clamp-hole patch — close small clamp holes on cropped sherds, marked as patched

**What this is:** a new pipeline step after the sherds are split out (`pipeline/bin/split_sherds.py`,
stage 3). It finds the open holes the clamp jaws left in each sherd mesh, closes the small ones
that lie wholly inside one face with a smooth surface that continues the curve around them, and
marks every added vertex and triangle as **patched** in the PLY. Holes that touch a break edge,
and holes too large to bridge honestly, are left open and listed. The unpatched sherd is never
overwritten.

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
Decision: write the fill in numpy + scipy, already pinned in `pipeline/requirements.txt`,
following Liepa (2003) as the August MILo design specified; no new dependency.

**Related:** MILo `docs/notes/2026-08-20-visibility-and-hole-fill-design.md` (method, `origin`
field, A03 hole measurements); MILo `docs/notes/A03_BENT_SOLVE_AND_CLAMP_ARTEFACTS.md` ("added
geometry is worse than missing geometry"); SfS++ `.scratch/pota-repro/issues/285-pot-c-01-scan-gap.md`
(a scan gap read as a false break edge); `C:/PR/intent/U14-*.md` (added surface must be told
apart from scanned surface).

## Why

The reassembly side splits a sherd into inner face, outer face and break by how smoothly the
surface curves. Every open hole adds a rim that it can read as an edgeline. On Pot C 01 and Pot
J 01 a scan gap already "reads as a second broken edge the sherd does not have" (SfS++ ticket
285). A patch that carries the surrounding curve straight across a small hole removes that
false rim. Marking it in the file keeps the record honest: the conservator can always see
which surface no camera saw.

## Decisions (conservator, 2026-12-18, round 1 of the grill)

1. **Open holes only.** A clamp hole is an open hole in a cropped sherd's mesh. Clamp areas a
   mesher closed over silently show no hole and are out of scope (they need a per-vertex view
   count, not built).
2. **Holes that touch a break edge are never patched.** They stay open, flagged and listed.
   Patching them as face would cover real break surface.
3. **Smooth shape, no copied relief.** The fill continues the surrounding curve (Liepa 2003:
   triangulate, refine to the surrounding triangle size, fair with two rings of real vertices
   held fixed). Colour is "clone-stamped" from the neighbouring face when the mesh has colour;
   **today's sherd meshes carry none** (positions and normals only), so the colour part does
   nothing yet and is not built in this spec.
4. **No bulge.** No patched vertex stands outside the surrounding surface by more than
   **0.1 mm**. An inward dip is allowed.
5. **Marked in the file.** Every vertex and triangle carries `origin` (`uchar`): 0 = scanned,
   1 = patched, the field the August MILo design reserved. A JSON record sits beside each
   patched mesh.
6. **The original is kept.** Patched meshes are new files; the split sherd is never
   overwritten.
7. **Size limit.** Only holes whose largest empty circle is **≤ 8 mm** across are patched. A03's
   measured clamp openings were ≤ 5.0 mm, most under 3 mm.
8. **Patched surface is never measured.** It takes part in telling face from break edge, and is
   excluded from every mm measurement (thickness, surface gap, roughness) and every score.
9. **Where it lives:** this repo. Anything MILo has fixed that this pipeline lacks is carried
   back here too (ticket 02 lists them; each port gets its own ticket).
10. **Tested three ways:** a known-answer test (cut, patch, compare with the removed surface in
    mm); a downstream test on patched copies of Pot C 01 and Pot J 01 (false edgeline gone);
    before/after renders for the conservator.
11. **Automatic, then the conservator's eye.** The step runs on every split sherd and writes a
    contact sheet; patched sherds go downstream only after the conservator has looked at it.

## Defaults set without a second round (for the conservator to check)

Round 2 (measurement limits, record details) was not asked: this spec was finished in an
unattended session. These are the defaults; each is one config value and can be changed.

- **Break-edge test.** A hole is treated as touching a break edge when more than **10 %** of
  its rim vertices have a normal turned more than 90° from the rim's mean normal (the rim
  wraps round a corner), or any rim vertex lies within **2 mm** of a fold sharper than 60°
  (this repo's own fold measure, `scripts/experiments/measure_fold.py`). The A03 hole that
  wraps the edge of sherd 2 had 44 % of its rim facing the opposite way. Ticket 01 measures
  both quantities on real holes before ticket 03 fixes them.
- **What 0.1 mm "outside" is measured against.** A smooth quadric surface fitted to the two
  rings of real vertices round the hole, along their mean outward normal. The scan's own
  noise on flat geometry is 0.186 mm (`docs/notes/agents-detail.md`), so 0.1 mm against the
  *raw* removed surface could never be met; against the fitted surface it is a guarantee the
  code enforces. The known-answer test then compares the patch with the real removed surface
  and passes when its 95th-percentile outward deviation is no larger than that sherd's own
  scan noise, measured on the same rings.
- **Record file.** `sherd_NNN_patched.json`: per hole, an id, centre (x, y, z, mm), rim
  vertex count, perimeter (mm), largest empty circle (mm), area added (mm²), worst outward
  step before and after the 0.1 mm clamp (mm), and the decision (`patched` or
  `left-open: <reason>`); per mesh, the input path, the mm-per-unit and where it came from,
  the method (`liepa2003-bilaplace`), the git commit and the UTC date.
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
| 01 | Count and classify open holes on A03's split sherds | probe (code, small) | none |
| 02 | List the MILo fixes this pipeline still lacks | research (read-only) | none |
| 03 | Patch step: fill small face holes, mark `origin`, write the record | code | 01 |
| 04 | Known-answer, downstream and eye tests; switch the step on | task (runs, renders) | 03 |

## Out of scope

- Clamp areas the mesher closed over (no open hole). Needs MILo's per-vertex view count.
- Colour and texture patching (no coloured sherd mesh exists yet).
- Holes larger than 8 mm or touching a break edge: left open, never filled.
- Re-photographing with the clamps moved, the better fix for future seasons (Göttlich et al.
  2020): a capture change, not a pipeline step.
- Replacing any corpus piece (Pot C 01, Pot J 01) with a patched one.
