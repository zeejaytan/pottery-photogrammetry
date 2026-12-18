# 04: Known-answer, downstream and eye tests; then switch the step on

**What to build:** the evidence that decides U23, and, only if it holds, the patch step switched
on in the pipeline. Three tests, as the conservator agreed on 2026-12-18: a known answer in mm,
a downstream check on the two pieces whose scan gap is on record as a false break edge, and a
contact sheet the conservator signs off.

**Answers:** U23

**Blocked by:** 03

**Status:** needs-info — waits on ticket 03

**Worker:** unassigned

**Budget:** medium 5

**Hand-over:** Sonnet — runs existing tools and reports numbers and pictures; any code it
turns out to need goes back as a DeepSeek ticket

**Needs-eye:** `pottery-photogrammetry/artifacts/clamp-hole-patch/04/contact_sheet/` — one
before/after close-up per hole, patched surface in a different colour and the inferred edge
drawn; the conservator's note on it is the record

## Test 1 — known answer (A03, Spartan)

On the A03 split sherds from ticket 01 (plain-mask route), cut holes into well-photographed
surface, at least 10 mm from any real hole, by removing faces, and patch with ticket 03's CLI.
Three kinds, sizes spanning the range ticket 01 measured on real clamp holes (smallest to
largest span, at least three sizes per kind):

- **face:** five places per sherd on the inner or outer face, away from any edge;
- **edge:** five places per sherd straddling a well-photographed break edge, sharp and worn ones both (a fold
  vertex run in `scripts/experiments/render_fold.py`), cut so the hole takes both sides of it;
- **through-wall:** where the wall's edge is well photographed on both faces, three notches
  per sherd through the wall at an edge, as the clamp holes on sherd 2 are.

For every patched vertex, its signed distance along the outward normal to the **removed real
surface** (the cut faces), in mm. For edge and through-wall holes also: the distance from each
inferred-edge vertex to the **real edge** it replaces (the fold-vertex run in the cut faces),
in mm.

- Per hole: median absolute deviation, 95th-percentile outward deviation, deepest dip; for
  edge and through-wall holes, the median and largest inferred-to-real-edge distance, and the
  **edge shape**: for patched vertices within 3 mm of the edge, the median signed deviation from
  the removed real surface, positive where the patch is sharper than the real edge, negative
  where it is rounder.
- That sherd's own scan noise: the RMS residual of the ring vertices from each fitted quadric
  (written in ticket 03's record), for the same hole.
- **Pass, per hole:** 95th-percentile outward deviation ≤ that scan noise, and (edge,
  through-wall) median inferred-to-real-edge distance ≤ 0.5 mm and the edge-shape deviation,
  either sign, no larger than the scan noise. Report how many holes pass, by
  kind and size; no averaging across kinds or sizes. The 0.5 mm is a first figure for the
  conservator to confirm: a quarter of the 2 mm edgeline bar in `docs/glossary.md`.

## Test 2 — downstream (Pot C 01 and Pot J 01, SfS++)

Both pieces carry a scan gap in the interior surface that SfS++ preprocessing reads as a
second break edge (`SfSpp_preprocessing/AGENTS.md`, "Corpus caveats"; its ticket 285).

1. Copy each piece's mesh into this ticket's run directory (never into the corpus), convert
   to PLY, confirm its units are mm from its bounding box against the piece's known size,
   and run the CLI with `--mm-per-unit 1`.
2. Write the gap's size, kind and outcome from the record here. **If the gap `failed`**, stop
   this test and send the failure back to ticket 03 as a fault; do not work round it here.
3. If patched: build the patched copy through SfS++ preprocessing as a **variant** of the
   piece, staged with `SfSpp_preprocessing/scripts/stage_piece.sh` (read its usage first; if it
   cannot stage a non-corpus mesh under another name, stop and report) and built with the
   workspace's `scripts/run_from_commit.sh <CANON> <commit> <RUN>`
   (`SfSpp_preprocessing/docs/notes/agents-detail.md`, line 248).
4. Compare the interior edgeline (Bl0) of the patched variant with the original piece's.
   The mesh stage is not deterministic, so build the original **three times** and the patched
   copy three times, and compare against the original's run-to-run spread (SfS++ ticket 291),
   not against zero.
   - **Pass:** the false edgeline segment along the gap is absent from all three patched builds
     and present in the originals, and no new segment appears at the patch rim. If the gap
     touches a real break, the edgeline through the patch follows the inferred edge: report
     that segment's length and its distance from the authors' line separately, never inside
     the edgeline score.
   - Render each Bl0 over the mesh, original and patched, at a view that shows the gap.

## Test 3 — the conservator's eye

The contact sheet in `Needs-eye:` covers every hole from test 1, the C 01 and J 01 patches, and
every real A03 clamp hole, each labelled with its kind, span and outcome, `large` holes first.
Edge and through-wall patches are shown at two views: facing the hole, and along the rebuilt
edge, with the inferred edge drawn. Staged as a visual-qa pair only if the conservator asks to turn a sherd.

## Then

- If all three hold: set `patch_clamp_holes.enabled: true` in
  `pipeline/config/pipeline_config.yaml` in its own commit, citing this ticket.
- Whatever the outcome: update U23's boxes and "Where it stands"
  (`C:/PR/intent/U23-does-patching-clamp-holes-stop-false-break-edges.md`) with the date, and
  rebuild the board.

## Acceptance

- [ ] Test 1 table (per hole: kind, span, median, p95 outward, dip, scan noise, edge
      distance where it applies, pass) with the run id.
- [ ] Test 2: the gap sizes and decisions; if patched, Bl0 on six builds against the spread,
      with renders.
- [ ] The contact sheet exists and the conservator's note is quoted here.
- [ ] Final `sacct` State/ExitCode of every job recorded below.
- [ ] U23 updated in the same commit as this ticket's result.

## Comments
