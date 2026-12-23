#!/usr/bin/env bash
#SBATCH --account=punim2657
#SBATCH --partition=sapphire,cascade
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=patch_val_sfs

# Clamp-hole patch ticket 04: Test 2 downstream validation on Pot_C_Piece_01 and
# Pot_J_Piece_01 through the SfS++ preprocessing mesh and edgeline stages.
set -euo pipefail

if [[ $# -ge 1 ]]; then
    RUN_DIR="$1"
fi
if [[ -z "${RUN_DIR:-}" ]]; then
    echo "ERROR: usage: validate_patch_sfs_downstream.slurm /absolute/path/to/registered/run/dir" >&2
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
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/out" "$RUN_DIR/work"
LOG="$RUN_DIR/logs/validate_patch_sfs_downstream_${SLURM_JOB_ID:-manual}.log"
exec > >(tee "$LOG") 2>&1

# Unpack pottery-photogrammetry code at SOURCE_COMMIT (or use the canonical checkout).
PHOTO_ROOT="${PHOTO_ROOT:-/data/gpfs/projects/punim2657/Photogrammetry}"
CANONICAL="${CANONICAL:-$PHOTO_ROOT}"
PY="$PHOTO_ROOT/envs/pipeline/bin/python"
CODE_ROOT="$PHOTO_ROOT"
PHOTO_COMMIT="${SOURCE_COMMIT:-canonical checkout}"
if [[ -n "${SOURCE_COMMIT:-}" ]]; then
    CODE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/patch-val-sfs-code.XXXXXXXX")"
    git -C "$CANONICAL" archive "$SOURCE_COMMIT" pipeline scripts/experiments \
        | tar -xf - -C "$CODE_ROOT"
fi
SFS_SCRIPT="$CODE_ROOT/scripts/experiments/validate_patch_sfs_downstream.py"

# Unpack SfS++ preprocessing at SFS_COMMIT on node-local disk ($SRC).
if [[ -z "${SFS_COMMIT:-}" ]]; then
    echo "ERROR: SFS_COMMIT must be set" >&2
    exit 1
fi
set +u
source /data/gpfs/projects/punim2657/agent/pr-workspace/scripts/run_from_commit.sh /data/gpfs/projects/punim2657/sfs_preprocessing "$SFS_COMMIT" "$RUN_DIR"
set -u
if [[ -z "${SRC:-}" || ! -d "$SRC" ]]; then
    echo "ERROR: run_from_commit.sh did not unpack SfS++ into \$SRC" >&2
    exit 1
fi
echo "=== validate_patch_sfs job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "run directory: $RUN_DIR"
echo "photo code:    $CODE_ROOT ($PHOTO_COMMIT)"
echo "sfs source:    $SRC ($SFS_COMMIT)"
echo "python:        $PY"

for f in "$PY" "$SFS_SCRIPT" "$SRC/CMakeLists.txt" "$SRC/scripts/stage_piece.sh"; do
    if [[ ! -e "$f" ]]; then
        echo "ERROR: required file not found: $f" >&2
        exit 1
    fi
done
if [[ ! -x "$PY" ]]; then
    echo "ERROR: pipeline interpreter not found/executable: $PY" >&2
    exit 1
fi

SIF="/data/gpfs/projects/punim2657/sfs_preprocessing/pcl_191_nurbs.sif"
if [[ ! -f "$SIF" ]]; then
    echo "ERROR: Apptainer image not found: $SIF" >&2
    exit 1
fi
APPTAINER="${APPTAINER:-/apps/easybuild-2022/easybuild/software/Compiler/GCCcore/11.3.0/Apptainer/1.3.3/bin/apptainer}"

# Build the two headless binaries directly from the root CMakeLists.txt inside the SIF.
echo "=== Building MeshPreprocessingHeadless and EdgeLineExtractionHeadless ==="
mkdir -p "$SRC/build"
"$APPTAINER" exec --bind "/data:/data,$SRC:$SRC" --pwd "$SRC/build" "$SIF" \
    bash -lc "cmake .. && make -j${SLURM_CPUS_PER_TASK:-8} MeshPreprocessingHeadless EdgeLineExtractionHeadless" \
    > "$RUN_DIR/logs/sfs_build.log" 2>&1
MESH_BIN="$SRC/build/MeshPreprocessingHeadless"
EDGE_BIN="$SRC/build/EdgeLineExtractionHeadless"
for b in "$MESH_BIN" "$EDGE_BIN"; do
    if [[ ! -x "$b" ]]; then
        echo "ERROR: binary missing after build: $b" >&2
        tail -n 80 "$RUN_DIR/logs/sfs_build.log" >&2 || true
        exit 1
    fi
done

ORIG_CORPUS="${SFS_CORPUS_ORIG:-/data/gpfs/projects/punim2657/sfs_main/original_samples/SfS_pp}"
if [[ ! -d "$ORIG_CORPUS" ]]; then
    echo "ERROR: original SfS corpus not found: $ORIG_CORPUS" >&2
    exit 1
fi
echo "original corpus: $ORIG_CORPUS"

PIECES=("Pot_C_Piece_01" "Pot_J_Piece_01")

find_piece_file() {
    local kind="$1" pot="$2" piece="$3" c cand
    if [[ "$kind" == mesh ]]; then
        for cand in "$ORIG_CORPUS/Mesh/$pot/${piece}_Mesh.obj" \
                    "$ORIG_CORPUS/Mesh/${piece}_Mesh.obj" \
                    "$ORIG_CORPUS/Mesh/$pot/${piece}_Mesh_DS.obj" \
                    "$ORIG_CORPUS/Mesh/${piece}_Mesh_DS.obj"; do
            if [[ -f "$cand" ]]; then echo "$cand"; return 0; fi
        done
    elif [[ "$kind" == point ]]; then
        cand="$ORIG_CORPUS/Point/$pot/${piece}_Point.pcd"
        if [[ -f "$cand" ]]; then echo "$cand"; return 0; fi
    elif [[ "$kind" == axis ]]; then
        cand="$ORIG_CORPUS/Axes/${piece}_Axis.xyz"
        if [[ -f "$cand" ]]; then echo "$cand"; return 0; fi
    fi
    return 1
}

hash_corpus_inputs() {
    local out="$1" piece pot mesh point axis f
    : > "$out"
    for piece in "${PIECES[@]}"; do
        pot="${piece%_Piece_*}"
        mesh="$(find_piece_file mesh "$pot" "$piece")"
        point="$(find_piece_file point "$pot" "$piece")"
        axis="$(find_piece_file axis "$pot" "$piece")"
        for f in "$mesh" "$point" "$axis"; do
            md5sum "$f" >> "$out"
        done
    done
    for f in "$ORIG_CORPUS/Point/MANIFEST_released.tsv" "$ORIG_CORPUS/Point/MANIFEST_derived.tsv"; do
        if [[ -f "$f" ]]; then md5sum "$f" >> "$out"; fi
    done
    sort -k2 "$out" -o "$out"
}

MD5_BEFORE="$RUN_DIR/out/test2/corpus_md5_before.txt"
MD5_AFTER="$RUN_DIR/out/test2/corpus_md5_after.txt"
mkdir -p "$RUN_DIR/out/test2"
hash_corpus_inputs "$MD5_BEFORE"
echo "corpus input md5s before: $(wc -l < "$MD5_BEFORE") file(s)"

# ---------------- prepare both pieces -------------------------------------------
for PIECE in "${PIECES[@]}"; do
    POT="${PIECE%_Piece_*}"
    echo "=== prepare $PIECE ==="
    set +e
    "$PY" "$SFS_SCRIPT" prepare \
        --corpus "$ORIG_CORPUS" --pot "$POT" --piece "$PIECE" \
        --work-dir "$RUN_DIR/work" \
        2>&1 | tee "$RUN_DIR/logs/prepare_${PIECE}.log"
    st=${PIPESTATUS[0]}
    set -e
    if [[ $st -eq 3 ]]; then
        echo "FAIL-STOP: prepare $PIECE exited 3 (failed or zero repaired defect); stopping"
        exit 3
    fi
    if [[ $st -ne 0 ]]; then
        echo "ERROR: prepare $PIECE exited $st" >&2
        exit "$st"
    fi
done

# ---------------- stage, build and evaluate 6 builds per piece -------------------
RET=0
for PIECE in "${PIECES[@]}"; do
    POT="${PIECE%_Piece_*}"
    PIECE_OUT="$RUN_DIR/out/test2/$PIECE"
    mkdir -p "$PIECE_OUT/logs" "$PIECE_OUT/orig" "$PIECE_OUT/patched"
    echo "=== $PIECE: 3 original + 3 patched builds ==="
    for BUILD in 1 2 3; do
        for VARIANT in orig patched; do
            if [[ "$VARIANT" == orig ]]; then
                STAGE="$RUN_DIR/work/stage_${PIECE}_orig_b${BUILD}"
                "$SRC/scripts/stage_piece.sh" "$STAGE" "$POT" "$PIECE" \
                    > "$PIECE_OUT/logs/stage_${VARIANT}_b${BUILD}.log" 2>&1
            else
                STAGE="$RUN_DIR/work/stage_${PIECE}_patched_b${BUILD}"
                SFS_CORPUS="$RUN_DIR/work/patched_corpus" "$SRC/scripts/stage_piece.sh" "$STAGE" "$POT" "$PIECE" \
                    > "$PIECE_OUT/logs/stage_${VARIANT}_b${BUILD}.log" 2>&1
            fi
            AXIS_FILE="$STAGE/Dataset/Axes/${PIECE}_Axis.xyz"
            echo "--- $PIECE $VARIANT build $BUILD: mesh+edgeline ---"
            "$APPTAINER" exec --bind "/data:/data,$SRC:$SRC" --pwd "$STAGE" "$SIF" \
                bash -lc "export POT_NAME='$POT'; export SFS_AXIS_FILE='$AXIS_FILE'; unset NURBS_OUTPUT_BASE; \
                '$MESH_BIN' && '$EDGE_BIN'" \
                > "$PIECE_OUT/logs/${VARIANT}_b${BUILD}_run.log" 2>&1
            OUTDIR="$PIECE_OUT/$VARIANT/b${BUILD}"
            mkdir -p "$OUTDIR"
            BL0="$(find "$STAGE/Dataset/Breaklines" -type f -name "${PIECE}_Breakline_0.pcd" | head -n 1)"
            if [[ -n "$BL0" && -f "$BL0" ]]; then
                cp "$BL0" "$OUTDIR/Breakline_0.pcd"
            fi
            if [[ -d "$STAGE/Dataset/Breaklines" ]]; then
                mkdir -p "$OUTDIR/Breaklines"
                cp -r "$STAGE/Dataset/Breaklines/." "$OUTDIR/Breaklines/"
            fi
            if [[ -d "$STAGE/Dataset/Surfaces" ]]; then
                mkdir -p "$OUTDIR/Surfaces"
                cp -r "$STAGE/Dataset/Surfaces/." "$OUTDIR/Surfaces/"
            fi
        done
    done
    ORIG_MESH="$(find_piece_file mesh "$POT" "$PIECE")"
    AUTHOR_BL0=""
    for cand in "${AUTHOR_BL0_DIR:-}/$POT/${PIECE}_Breakline_0.pcd" \
                "${AUTHOR_BL0_DIR:-}/${PIECE}_Breakline_0.pcd" \
                "$ORIG_CORPUS/Breaklines/$POT/${PIECE}_Breakline_0.pcd" \
                "$ORIG_CORPUS/Breaklines/${PIECE}_Breakline_0.pcd" \
                "$ORIG_CORPUS/$POT/${PIECE}_Breakline_0.pcd"; do
        if [[ -n "${AUTHOR_BL0_DIR:-}" && -f "$cand" ]]; then AUTHOR_BL0="$cand"; break; fi
    done
    if [[ -z "$AUTHOR_BL0" ]]; then
        for cand in "$ORIG_CORPUS/Breaklines/$POT/${PIECE}_Breakline_0.pcd" \
                    "$ORIG_CORPUS/Breaklines/${PIECE}_Breakline_0.pcd" \
                    "$ORIG_CORPUS/$POT/${PIECE}_Breakline_0.pcd"; do
            if [[ -f "$cand" ]]; then AUTHOR_BL0="$cand"; break; fi
        done
    fi
    EVAL_ARGS=(evaluate --piece "$PIECE" --orig-mesh "$ORIG_MESH" \
        --patched-ply "$RUN_DIR/work/${PIECE}_patched.ply" \
        --gap-report "$RUN_DIR/work/${PIECE}_gap_report.json" \
        --orig-bl0 "$PIECE_OUT/orig/b1/Breakline_0.pcd" "$PIECE_OUT/orig/b2/Breakline_0.pcd" "$PIECE_OUT/orig/b3/Breakline_0.pcd" \
        --patched-bl0 "$PIECE_OUT/patched/b1/Breakline_0.pcd" "$PIECE_OUT/patched/b2/Breakline_0.pcd" "$PIECE_OUT/patched/b3/Breakline_0.pcd" \
        --out-dir "$PIECE_OUT")
    if [[ -n "$AUTHOR_BL0" && -f "$AUTHOR_BL0" ]]; then
        EVAL_ARGS+=(--author-bl0 "$AUTHOR_BL0")
    fi
    echo "=== evaluate $PIECE ==="
    set +e
    "$PY" "$SFS_SCRIPT" "${EVAL_ARGS[@]}" 2>&1 | tee "$PIECE_OUT/logs/evaluate.log"
    ev=${PIPESTATUS[0]}
    set -e
    echo "evaluate $PIECE exit: $ev"
    if [[ $ev -ne 0 && $RET -eq 0 ]]; then RET=$ev; fi
done

# ---------------- assert corpus unchanged ---------------------------------------
hash_corpus_inputs "$MD5_AFTER"
if ! cmp -s "$MD5_BEFORE" "$MD5_AFTER"; then
    echo "ERROR: original corpus MD5s changed during the job" >&2
    diff -u "$MD5_BEFORE" "$MD5_AFTER" >&2 || true
    exit 1
fi
echo "corpus input MD5s unchanged before/after"

# ---------------- delete stage trees with a written record -----------------------
DELETED_FILE="$RUN_DIR/out/GEOMETRY_DELETED.txt"
{
    echo "Stages deleted at $(date -u +%Y-%m-%dT%H:%M:%SZ) job ${SLURM_JOB_ID:-?}"
    for d in "$RUN_DIR"/work/stage_*; do
        if [[ ! -d "$d" ]]; then continue; fi
        case "$d" in
            "$RUN_DIR"/work/stage_*) : ;;
            *) echo "REFUSE $d"; continue ;;
        esac
        bytes="$(du -sb "$d" | awk '{print $1}')"
        echo "DELETE $d bytes=$bytes"
        rm -rf -- "$d"
        if [[ -e "$d" ]]; then echo "FAILED $d"; else echo "DELETED $d"; fi
    done
} > "$DELETED_FILE"
echo "stage deletion record: $DELETED_FILE"

echo "=== done: exit $RET ==="
exit $RET