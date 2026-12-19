#!/usr/bin/env python3
"""Rim-independent cross-check of the marker-board scale against the blue base plate.

Ported from MILo slurm/scale_from_board.slurm:104-160. Reported, never applied:
190 - 130 = 60 mm cancels the plate's rim, so the rim-free reading is 60 / (long - short).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-measurement", required=True, type=Path)
    ap.add_argument("--scale-sidecar", required=True, type=Path)
    args = ap.parse_args()
    if not args.base_measurement.is_file() or not args.scale_sidecar.is_file():
        print("  no plate measurement to compare against -- rim-independent check skipped.")
        return 0
    bm = json.loads(args.base_measurement.read_text())
    sj = json.loads(args.scale_sidecar.read_text())
    board = sj["mm_per_unit"]
    print()
    print(f"  board (applied)          {board:8.2f} mm/unit")
    for m in bm["measurements"]:
        d = m["long_units"] - m["short_units"]
        if d <= 0:
            print(f"  {m['cloud']:<10} rim-independent   n/a (long <= short)")
            continue
        rim_free, absolute = 60.0 / d, m["mm_per_unit"]
        print(f"  {m['cloud']:<10} absolute {absolute:8.2f}  ({100*(absolute/board-1):+5.1f}% vs board)")
        print(f"  {m['cloud']:<10} rim-free {rim_free:8.2f}  ({100*(rim_free/board-1):+5.1f}% vs board)")
    print()
    print("  Reading it: if the plate is a tray, its ABSOLUTE reading sits BELOW the board")
    print("  (the reconstructed envelope is wider than the 190x130 face, so each unit buys")
    print("  fewer millimetres) and the RIM-FREE reading moves back UP towards it. Both")
    print("  pointing the same way is the confirmation. If the rim-free number moved AWAY")
    print("  from the board instead, the rim is not what the disagreement is, and neither")
    print("  reading should be trusted until someone looks at the plate render.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
