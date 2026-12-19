#!/usr/bin/env bash
#SBATCH --account=punim2657
#SBATCH --partition=sapphire,cascade
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --job-name=cgal_route_b_trial

# Clamp-hole patch ticket 05 (Route B fallback): make the test sphere, run
# MeshRepair CLI (--continuity 1 --holes_only), time it, and evaluate its PLY
# against the true r=40 mm sphere via cgal_fill_trial.py.
# Run directory / SOURCE_COMMIT / CANONICAL follow hole_census.slurm conventions.
set -euo pipefail

if [[ $# -ge 1 ]]; then
    RUN_DIR="$1"
fi
if [[ -z "${RUN_DIR:-}" ]]; then
    echo "ERROR: usage: cgal_route_b_trial.slurm /absolute/path/to/registered/run/dir" >&2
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
LOG="$RUN_DIR/logs/cgal_route_b_trial_${SLURM_JOB_ID:-manual}.log"
exec > >(tee "$LOG") 2>&1

PROJECT_ROOT="${PROJECT_ROOT:-/data/gpfs/projects/punim2657/Photogrammetry}"
TRIAL_PY="${TRIAL_PYTHON:-$PROJECT_ROOT/envs/cgal_trial/bin/python}"
MESHREPAIR_BIN="${MESHREPAIR_BIN:-$PROJECT_ROOT/envs/meshrepair_trial/bin/meshrepair}"
CODE_ROOT="$PROJECT_ROOT"
if [[ -n "${SOURCE_COMMIT:-}" ]]; then
    CODE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/cgal-route-b-code.XXXXXXXX")"
    git -C "${CANONICAL:-$PROJECT_ROOT}" archive "$SOURCE_COMMIT" scripts/experiments \
        | tar -xf - -C "$CODE_ROOT"
fi
TRIAL_SCRIPT="$CODE_ROOT/scripts/experiments/cgal_fill_trial.py"
IN_PLY="$RUN_DIR/out/input_hole_sphere.ply"
OUT_PLY="$RUN_DIR/out/route_b_filled_sphere.ply"
OUT_JSON="$RUN_DIR/out/route_b_results.json"

echo "=== cgal_route_b_trial job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "run directory: $RUN_DIR"
echo "code root:     $CODE_ROOT (${SOURCE_COMMIT:-canonical checkout})"
echo "trial python:  $TRIAL_PY"
echo "meshrepair:    $MESHREPAIR_BIN"

for f in "$TRIAL_SCRIPT"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: required script not found: $f" >&2
        exit 1
    fi
done
if [[ ! -x "$TRIAL_PY" ]]; then
    echo "ERROR: trial interpreter not found/executable: $TRIAL_PY" >&2
    exit 1
fi
if [[ ! -x "$MESHREPAIR_BIN" ]]; then
    echo "ERROR: MeshRepair binary not found/executable: $MESHREPAIR_BIN" >&2
    exit 1
fi

echo "=== generate test sphere (--export-input-only) ==="
"$TRIAL_PY" "$TRIAL_SCRIPT" --out-dir "$RUN_DIR/out" --export-input-only
if [[ ! -f "$IN_PLY" ]]; then
    echo "ERROR: input sphere was not written: $IN_PLY" >&2
    exit 1
fi

echo "=== run MeshRepair (timed) ==="
START_NS="$(date +%s%N)"
MESH_STATUS=0
if "$MESHREPAIR_BIN" "$IN_PLY" "$OUT_PLY" --continuity 1 --holes_only; then
    MESH_STATUS=0
else
    MESH_STATUS=$?
fi
END_NS="$(date +%s%N)"
RUNTIME_S="$(awk -v a="$START_NS" -v b="$END_NS" 'BEGIN { printf "%.6f", (b - a) / 1000000000.0 }')"
echo "meshrepair exit=$MESH_STATUS runtime_s=$RUNTIME_S"
if [[ "$MESH_STATUS" -ne 0 ]]; then
    echo "ERROR: meshrepair failed with exit code $MESH_STATUS" >&2
    exit "$MESH_STATUS"
fi
if [[ ! -f "$OUT_PLY" ]]; then
    echo "ERROR: meshrepair did not write output: $OUT_PLY" >&2
    exit 1
fi

echo "=== evaluate external PLY ==="
"$TRIAL_PY" "$TRIAL_SCRIPT" --eval-external-ply "$IN_PLY" "$OUT_PLY" \
    --out-json "$OUT_JSON" --runtime-s "$RUNTIME_S"
echo "=== done ==="
echo "results: $OUT_JSON"
