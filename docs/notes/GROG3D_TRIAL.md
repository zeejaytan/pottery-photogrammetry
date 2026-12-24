# Grog3D tried in place of COLMAP → OpenMVS: no (December 2026)

**Verdict (2026-12-25, agreed by the conservator): Grog3D does not replace photogrammetry for the
sherd meshes. OpenMVS stays.** Grog3D is Meta's model that makes a mesh from a few photographs
(arXiv 2612.16782, weights `facebook/grog3d`).

- **What was tried:** one capture, A02, seven sherds. First the whole tree from 4 to 64 photographs,
  then each sherd alone in its own cube, six attempts a sherd, with mesh steps of 0.16 to 0.38 mm.
- **What came out:** rippled, flaked or doubled surfaces, and no recognisable break edge on any of the
  seven sherds. The bar was 6 of 7. More than 16 photographs did not help.
- **In millimetres, loosely:** half of each best mesh's surface lies 0.9 to 3.0 mm or more from the
  OpenMVS sherd, on walls about 7 mm thick. The scale would not settle in 32 of 42 attempts, so the
  verdict rests on the pictures, not on these figures. This is disagreement between two
  reconstructions; no true mesh of a Rabati sherd exists.
- **Which kind of "no":** the method failed on this material. It is one capture, so it says nothing
  about a later version of the model or about larger, plainer objects.
- **Likely cause, not proved:** the model places its own cameras 11 to 34 mm out, so surfaces seen from
  different sides do not meet.
- **Not tried:** giving it COLMAP's cameras. That keeps most of the photogrammetry, so it answers a
  different question.

If it is ever tried again: turn the photographs upright; show the model only the sherd, or it rebuilds
the clamps; and hold the scale when fitting, or a shapeless mesh shrinks onto the surface and scores well.

Full record: private repo `zeejaytan/grog3d` (K1, tickets 01 to 05); logs and pictures of every run in
`/data/gpfs/projects/punim2657/Grog3D/attic/`; pictures in the project files under `grog3d/`.
