#!/usr/bin/env bash
#SBATCH --account=punim2657
#SBATCH --partition=sapphire,cascade
#SBATCH --time=06:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=patch_val_a03

# Clamp-hole patch ticket 04: Test 1 known-answer suite and real A03 clamp holes,
# then the contact sheet.  Inputs under Rabati2025/ are read-only; all outputs
# go under the registered run directory ($1 or RUN_DIR).
set -euo pipefail

if [[ $# -ge 1 ]]; then
    RUN_DIR="$1"
fi
if [[ -z "${RUN_DIR:-}" ]]; then
    echo "ERROR: usage: validate_patch_a03.slurm /absolute/path/to/registered/run/dir" >&2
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
LOG="$RUN_DIR/logs/validate_patch_a03_${SLURM_JOB_ID:-manual}.log"
exec > >(tee "$LOG") 2>&1

PROJECT_ROOT="${PROJECT_ROOT:-/data/gpfs/projects/punim2657/Photogrammetry}"
PY="$PROJECT_ROOT/envs/pipeline/bin/python"
CODE_ROOT="$PROJECT_ROOT"
if [[ -n "${SOURCE_COMMIT:-}" ]]; then
    CODE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/patch-val-a03-code.XXXXXXXX")"
    git -C "${CANONICAL:-$PROJECT_ROOT}" archive "$SOURCE_COMMIT" pipeline scripts/experiments \
        | tar -xf - -C "$CODE_ROOT"
fi
KNOWN_PY="$CODE_ROOT/scripts/experiments/validate_patch_known_answer.py"
SHEET_PY="$CODE_ROOT/scripts/experiments/render_patch_contact_sheet.py"
PATCH_CLI="$CODE_ROOT/pipeline/bin/patch_clamp_holes.py"

DATA_DIR="${A03_DATA_DIR:-/data/gpfs/projects/punim2657/Rabati2025/17062025/A03/work_colmap_openmvs}"
PLAIN_MESH="${A03_PLAIN_MESH:-$DATA_DIR/dense_eroded/scene_refined_mesh.ply}"
if [[ -z "${A03_SCALE_JSON:-}" ]]; then
    if [[ -f "$(dirname "$PLAIN_MESH")/scene_refined_mm.scale.json" ]]; then
        SCALE_JSON="$(dirname "$PLAIN_MESH")/scene_refined_mm.scale.json"
    else
        SCALE_JSON="$DATA_DIR/dense_fixed/scene_refined_mm.scale.json"
    fi
else
    SCALE_JSON="$A03_SCALE_JSON"
fi
A03_SPARSE="${A03_SPARSE:-$(dirname "$PLAIN_MESH")/sparse}"
A03_MASKS="${A03_MASKS:-$(dirname "$PLAIN_MESH")/masks/openmvs}"
STUBS_CSV="${A03_STUBS_CSV:-}"
CARVED_DIR="${A03_CARVED_DIR:-}"

echo "=== validate_patch_a03 job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "run directory: $RUN_DIR"
echo "code root:     $CODE_ROOT (${SOURCE_COMMIT:-canonical checkout})"
echo "plain mesh:    $PLAIN_MESH"

for f in "$PY" "$KNOWN_PY" "$SHEET_PY" "$PATCH_CLI" "$PLAIN_MESH"; do
    if [[ ! -x "$f" && ! -f "$f" ]]; then
        echo "ERROR: required file not found: $f" >&2
        exit 1
    fi
done
if [[ ! -x "$PY" ]]; then
    echo "ERROR: pipeline interpreter not found/executable: $PY" >&2
    exit 1
fi

if [[ ! -f "$SCALE_JSON" ]]; then
    echo "ERROR: scale sidecar not found: $SCALE_JSON" >&2
    exit 1
fi
MM_PER_UNIT="$("$PY" - "$SCALE_JSON" <<'PY'
import json, math, sys
doc = json.load(open(sys.argv[1], 'r', encoding='utf-8'))
v = doc.get('mm_per_unit') if isinstance(doc, dict) else None
if type(v) not in (int, float) or not math.isfinite(float(v)) or float(v) <= 0.0:
    raise SystemExit('ERROR: invalid mm_per_unit in %s' % sys.argv[1])
print(repr(float(v)))
PY
)"
echo "mm_per_unit: $MM_PER_UNIT (from $SCALE_JSON)"

RET=0

# ---------------- (a) Test 1 known-answer suite on A03 plain raw mesh -------------
echo "=== Test 1: known-answer suite ==="
mkdir -p "$RUN_DIR/out/test1"
STUBS_ARGS=()
if [[ -n "$STUBS_CSV" && -f "$STUBS_CSV" ]]; then
    STUBS_ARGS=(--stubs-csv "$STUBS_CSV")
    echo "stubs exclusion csv: $STUBS_CSV"
fi
set +e
"$PY" "$KNOWN_PY" \
    --raw-mesh "$PLAIN_MESH" \
    --scale-json "$SCALE_JSON" \
    --out-dir "$RUN_DIR/out/test1" \
    "${STUBS_ARGS[@]}"
st=$?
set -e
if [[ $st -ne 0 ]]; then
    echo "ERROR: known-answer suite exited $st" >&2
    RET=$st
fi

# ---------------- (b) real A03 plain watertight sherds repaired -------------------
echo "=== Real A03 plain: extract watertight sherds and repair ==="
REAL_PLAIN_DIR="$RUN_DIR/out/real_a03_plain"
SHERD_DIR="$REAL_PLAIN_DIR/sherds"
mkdir -p "$SHERD_DIR" "$REAL_PLAIN_DIR/patched"
"$PY" - "$PLAIN_MESH" "$MM_PER_UNIT" "$SHERD_DIR" <<'PY'
import sys
from pathlib import Path
import numpy as np
import trimesh
src, mm, out_dir = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
m = trimesh.load(src, process=False, force='mesh')
if isinstance(m, trimesh.Scene):
    m = trimesh.util.concatenate(tuple(m.geometry.values()))
comps = m.split(only_watertight=False)
kept = []
for c in comps:
    V = np.asarray(c.vertices, dtype=np.float64) * mm
    F = np.asarray(c.faces, dtype=np.int64)
    if len(V) < 2000 or len(F) == 0:
        continue
    if not c.is_watertight:
        continue
    kept.append((len(V), V, F))
kept.sort(key=lambda x: -x[0])
for i, (_n, V, F) in enumerate(kept[:10]):
    out = out_dir / ('sherd_%02d.ply' % (i + 1))
    trimesh.Trimesh(vertices=V, faces=F, process=False).export(str(out), file_type='ply')
print('wrote %d watertight sherd(s)' % min(len(kept), 10))
if not kept:
    raise SystemExit(1)
PY

set +e
"$PY" "$PATCH_CLI" \
    --in-dir "$SHERD_DIR" \
    --out-dir "$REAL_PLAIN_DIR/patched" \
    --mm-per-unit 1 \
    --colmap-sparse "$A03_SPARSE" \
    --masks-dir "$A03_MASKS" \
    --colmap-mm-per-unit "$MM_PER_UNIT" \
    --visibility-max-views "${VISIBILITY_MAX_VIEWS:-36}" \
    > "$RUN_DIR/logs/real_a03_plain_patch.log" 2>&1
st=$?
set -e
echo "real A03 plain patch exit: $st"
if [[ $st -eq 3 ]]; then
    echo "NOTE: real A03 plain patch reported a failed defect (exit 3); contact sheet still runs"
    RET=3
elif [[ $st -ne 0 ]]; then
    echo "ERROR: real A03 plain patch exited $st" >&2
    if [[ $RET -eq 0 ]]; then RET=$st; fi
fi
cat "$RUN_DIR/logs/real_a03_plain_patch.log"

# ---------------- (c) real A03 carved sherds (optional) ---------------------------
REAL_CARVED_OUT=""
if [[ -n "$CARVED_DIR" && -d "$CARVED_DIR" ]]; then
    echo "=== Real A03 carved: repair in $CARVED_DIR ==="
    REAL_CARVED_OUT="$RUN_DIR/out/real_a03_carved"
    mkdir -p "$REAL_CARVED_OUT/patched"
    set +e
    "$PY" "$PATCH_CLI" \
        --in-dir "$CARVED_DIR" \
        --out-dir "$REAL_CARVED_OUT/patched" \
        --mm-per-unit 1 \
        --colmap-sparse "$A03_SPARSE" \
        --masks-dir "$A03_MASKS" \
        --colmap-mm-per-unit "$MM_PER_UNIT" \
        --visibility-max-views "${VISIBILITY_MAX_VIEWS:-36}" \
        > "$RUN_DIR/logs/real_a03_carved_patch.log" 2>&1
    st=$?
    set -e
    echo "real A03 carved patch exit: $st"
    if [[ $st -eq 3 ]]; then
        RET=3
    elif [[ $st -ne 0 ]]; then
        if [[ $RET -eq 0 ]]; then RET=$st; fi
    fi
    cat "$RUN_DIR/logs/real_a03_carved_patch.log"
else
    echo "A03_CARVED_DIR not set or not a directory; skipping carved sherds"
fi

# ---------------- (d) contact sheet -----------------------------------------------
echo "=== Contact sheet ==="
SHEET_ARGS=(--test1-dir "$RUN_DIR/out/test1" --real-a03-plain-dir "$REAL_PLAIN_DIR" --out-dir "$RUN_DIR/out/contact_sheet")
if [[ -n "$REAL_CARVED_OUT" ]]; then
    SHEET_ARGS+=(--real-a03-carved-dir "$REAL_CARVED_OUT")
fi
set +e
"$PY" "$SHEET_PY" "${SHEET_ARGS[@]}"
st=$?
set -e
if [[ $st -ne 0 && $RET -eq 0 ]]; then
    RET=$st
fi

echo "=== done: exit $RET ==="
exit $RET