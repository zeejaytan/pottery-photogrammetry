#!/usr/bin/env bash
#SBATCH --account=punim2657
#SBATCH --partition=sapphire,cascade
#SBATCH --time=2:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --job-name=hole_census

# Clamp-hole patch ticket 01: count and classify open holes on A03's split sherds.
#
# One CPU job.  Inputs under Rabati2025/ are read-only; every scaled mesh, split
# output, CSV, PLY and PNG is written under the registered run directory passed
# by the coordinator.  The job accepts that absolute registered run path either
# as the first argument (for scripts/remote/pull_and_sbatch.sh) or via RUN_DIR
# (when new_run.sh submits a copy as submit.sbatch):
#
#   ./scripts/remote/pull_and_sbatch.sh scripts/experiments/hole_census.slurm \
#       /data/gpfs/projects/punim2657/Photogrammetry/runs/<runid>
#
# Order of work:
#   1. check SciPy/PIL (and trimesh) in the MILo environment on the compute node;
#   2. read the plain scale sidecar (scene_refined_mm.scale.json);
#   3. compare both raw bounding-box endpoints of plain and eroded meshes on all
#      three axes; each endpoint may differ by at most 1% of that axis's plain
#      extent, otherwise stop visibly with the measured endpoints and deltas;
#   4. copy each raw mesh into the run directory and scale that run-directory copy
#      by the plain mm_per_unit (never write into Rabati2025/);
#   5. split each scaled copy with the existing pipeline/bin/split_sherds.py using
#      its defaults (no threshold flags), and run hole_census.py on the mm sherds
#      at --mm-per-unit 1;
#   6. write separate outputs under out/plain/ and out/eroded/.
set -euo pipefail

# --- registered run directory (absolute, supplied by coordinator) --------------------
if [[ $# -ge 1 ]]; then
    RUN_DIR="$1"
fi
if [[ -z "${RUN_DIR:-}" ]]; then
    echo "ERROR: usage: hole_census.slurm /absolute/path/to/registered/run/dir" >&2
    echo "       (or set RUN_DIR; new_run.sh does this automatically)" >&2
    exit 1
fi
if [[ "$RUN_DIR" != /* ]]; then
    echo "ERROR: run directory must be an absolute path: $RUN_DIR" >&2
    exit 1
fi
if [[ ! -d "$RUN_DIR" ]]; then
    echo "ERROR: run directory does not exist: $RUN_DIR" >&2
    exit 1
fi
RUN_DIR="$(cd "$RUN_DIR" && pwd -P)"
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/out"
LOG="$RUN_DIR/logs/hole_census_${SLURM_JOB_ID:-manual}.log"
exec > >(tee "$LOG") 2>&1

PROJECT_ROOT="${PROJECT_ROOT:-/data/gpfs/projects/punim2657/Photogrammetry}"
DATA_DIR="${DATA_DIR:-/data/gpfs/projects/punim2657/Rabati2025/17062025/A03/work_colmap_openmvs}"
PLAIN_MESH="${PLAIN_MESH:-$DATA_DIR/dense_fixed/scene_refined_mesh.ply}"
ERODED_MESH="${ERODED_MESH:-$DATA_DIR/dense_eroded/scene_refined_mesh.ply}"
MILO_PY="${MILO_PY:-/data/gpfs/projects/punim2657/MILo/envs/milo/bin/python}"
SPLIT_PY="${SPLIT_PY:-$PROJECT_ROOT/envs/pipeline/bin/python}"
CODE_ROOT="$PROJECT_ROOT"
if [[ -n "${SOURCE_COMMIT:-}" ]]; then
    CODE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/hole-census-code.XXXXXXXX")"
    git -C "${CANONICAL:-$PROJECT_ROOT}" archive "$SOURCE_COMMIT" pipeline scripts/experiments \
        | tar -xf - -C "$CODE_ROOT"
fi
CENSUS_PY="$CODE_ROOT/scripts/experiments/hole_census.py"
SPLIT_SCRIPT="$CODE_ROOT/pipeline/bin/split_sherds.py"

echo "=== hole_census job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "run directory: $RUN_DIR"
echo "source: $CODE_ROOT (${SOURCE_COMMIT:-canonical checkout})"
echo "plain mesh:  $PLAIN_MESH"
echo "eroded mesh: $ERODED_MESH"

for f in "$PLAIN_MESH" "$ERODED_MESH" "$CENSUS_PY" "$SPLIT_SCRIPT"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: required file not found: $f" >&2
        exit 1
    fi
done
if [[ ! -x "$MILO_PY" ]]; then
    echo "ERROR: MILo interpreter not found/executable: $MILO_PY" >&2
    exit 1
fi
if [[ ! -x "$SPLIT_PY" ]]; then
    echo "ERROR: pipeline interpreter not found/executable: $SPLIT_PY" >&2
    exit 1
fi

# --- SciPy/PIL check on the compute node (ticket 01 step 1) ---------------------------
echo "=== environment check (MILo env on compute node) ==="
"$MILO_PY" - <<'PY'
import sys
try:
    import scipy
    import PIL
    from PIL import Image  # noqa: F401
except Exception as exc:
    print(f"ERROR: required SciPy/PIL import failed in MILo env: {exc}", file=sys.stderr)
    sys.exit(1)
import numpy
import trimesh
print(
    f"python {sys.version.split()[0]} | numpy {numpy.__version__} | "
    f"trimesh {trimesh.__version__} | scipy {scipy.__version__} | PIL {PIL.__version__}"
)
PY

"$SPLIT_PY" - <<'PY'
import sys
import yaml
import numpy
import scipy
import trimesh
import networkx
print(
    f"split interpreter python {sys.version.split()[0]} | numpy {numpy.__version__} | "
    f"trimesh {trimesh.__version__} | scipy {scipy.__version__} | "
    f"networkx {networkx.__version__}"
)
PY

# --- read plain scale sidecar (read-only) ---------------------------------------------
echo "=== plain scale sidecar ==="
SIDECAR="${PLAIN_SCALE_JSON:-$(dirname "$PLAIN_MESH")/scene_refined_mm.scale.json}"
if [[ ! -r "$SIDECAR" ]]; then
    echo "ERROR: cannot read the plain scale sidecar: $SIDECAR" >&2
    exit 1
fi
MM_PER_UNIT="$("$MILO_PY" - "$SIDECAR" <<'PY'
import json
import math
import sys
path = sys.argv[1]
try:
    doc = json.load(open(path, "r", encoding="utf-8"))
except Exception as exc:
    print(f"ERROR: cannot read scale sidecar {path}: {exc}", file=sys.stderr)
    sys.exit(1)
value = None
if isinstance(doc, dict):
    if type(doc.get("mm_per_unit")) in (int, float):
        value = float(doc["mm_per_unit"])
if value is None or not math.isfinite(value) or value <= 0.0:
    print(f"ERROR: sidecar {path} has no finite positive mm_per_unit: {doc!r}", file=sys.stderr)
    sys.exit(1)
print(f"{value:.12g}")
PY
)"
echo "plain scale sidecar: $SIDECAR"
echo "plain mm_per_unit: $MM_PER_UNIT"

# --- raw frame/units check BEFORE reusing the plain scale -----------------------------
echo "=== raw bbox frame check (plain vs eroded, 1% of plain extent per axis) ==="
"$MILO_PY" - "$PLAIN_MESH" "$ERODED_MESH" "$MM_PER_UNIT" <<'PY'
import sys
import numpy as np
import trimesh


def raw_bbox(path):
    mesh = trimesh.load(path, process=False, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    V = np.asarray(mesh.vertices, dtype=np.float64)
    if len(V) == 0:
        raise SystemExit(f"ERROR: mesh has no vertices: {path}")
    return V.min(axis=0), V.max(axis=0)


plain_path, eroded_path = sys.argv[1], sys.argv[2]
mm = float(sys.argv[3])
pmin, pmax = raw_bbox(plain_path)
emin, emax = raw_bbox(eroded_path)
pext = pmax - pmin
eerror = False
print(f"plain  raw bbox min = [{pmin[0]:.9g}, {pmin[1]:.9g}, {pmin[2]:.9g}]  "
      f"max = [{pmax[0]:.9g}, {pmax[1]:.9g}, {pmax[2]:.9g}]")
print(f"eroded raw bbox min = [{emin[0]:.9g}, {emin[1]:.9g}, {emin[2]:.9g}]  "
      f"max = [{emax[0]:.9g}, {emax[1]:.9g}, {emax[2]:.9g}]")
print(f"plain  raw extent  = [{pext[0]:.9g}, {pext[1]:.9g}, {pext[2]:.9g}]")
print(f"plain  mm extent   = [{pext[0]*mm:.9g}, {pext[1]*mm:.9g}, {pext[2]*mm:.9g}]")
for i, axis in enumerate("xyz"):
    tol = 0.01 * abs(float(pext[i]))
    dmin = abs(float(emin[i] - pmin[i]))
    dmax = abs(float(emax[i] - pmax[i]))
    ok = dmin <= tol and dmax <= tol
    print(f"axis {axis}: |d_min|={dmin:.9g} (tol={tol:.9g})  "
          f"|d_max|={dmax:.9g} (tol={tol:.9g})  -> {'OK' if ok else 'MISMATCH'}")
    if not ok:
        eerror = True
if eerror:
    print("FRAME MISMATCH: eroded raw bbox endpoints differ from plain by more than "
          "1% of the corresponding plain extent on at least one axis; refusing to "
          "reuse the plain mm_per_unit for the eroded route.", file=sys.stderr)
    sys.exit(1)
print("frame check OK: both raw bbox endpoints on all axes are within 1% of the "
      "corresponding plain extent")
PY

# --- per-route copy -> scale run-directory copy -> split -> census -------------------
run_route() {
    local route_name="$1"
    local src_mesh="$2"
    local route_dir="$RUN_DIR/out/$route_name"
    local raw_copy="$route_dir/raw/scene_refined_mesh.ply"
    local scaled_copy="$route_dir/scaled/scene_refined_mm.ply"
    local split_dir="$route_dir/split"

    echo "=== route $route_name: copy raw mesh into run directory ==="
    mkdir -p "$route_dir/raw" "$route_dir/scaled" "$split_dir"
    cp -- "$src_mesh" "$raw_copy"
    echo "copied $src_mesh -> $raw_copy"

    echo "=== route $route_name: scale run-directory copy by $MM_PER_UNIT mm/unit ==="
    "$MILO_PY" - "$raw_copy" "$scaled_copy" "$MM_PER_UNIT" <<'PY'
import sys
from pathlib import Path
import numpy as np
import trimesh

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
factor = float(sys.argv[3])
mesh = trimesh.load(str(src), process=False, force="mesh")
if isinstance(mesh, trimesh.Scene):
    mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
V = np.asarray(mesh.vertices, dtype=np.float64)
mesh.vertices = V * factor
dst.parent.mkdir(parents=True, exist_ok=True)
mesh.export(str(dst))
print(f"scaled {len(V):,} vertices x {factor:.12g} -> {dst} ({dst.stat().st_size} bytes)")
PY

    echo "=== route $route_name: split sherds with defaults ==="
    "$SPLIT_PY" "$SPLIT_SCRIPT" \
        --mesh "$scaled_copy" \
        --out "$split_dir"
    echo "split outputs in $split_dir:"
    find "$split_dir" -maxdepth 1 -type f -printf '  %f  %s bytes\n' | sort

    echo "=== route $route_name: hole census on mm sherds at --mm-per-unit 1 ==="
    "$MILO_PY" "$CENSUS_PY" "$split_dir" \
        --out "$route_dir" \
        --mm-per-unit 1
    echo "route $route_name census CSV: $route_dir/hole_census.csv"
}

run_route plain "$PLAIN_MESH"
run_route eroded "$ERODED_MESH"

echo "=== done: separate route outputs ==="
echo "  $RUN_DIR/out/plain/hole_census.csv"
echo "  $RUN_DIR/out/eroded/hole_census.csv"
