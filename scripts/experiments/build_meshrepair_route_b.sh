#!/usr/bin/env bash
# Clamp-hole patch ticket 05 Route B fallback: build the MeshRepair command-line
# tool at the pinned commit against conda-forge CGAL/Eigen into a throwaway env.
#
# Conda package cache is always under the project (never ~/.conda), and the env
# is a separate conda prefix .../envs/meshrepair_trial (never envs/pipeline).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/data/gpfs/projects/punim2657/Photogrammetry}"
ENV_PREFIX="${ENV_PREFIX:-/data/gpfs/projects/punim2657/Photogrammetry/envs/meshrepair_trial}"
CONDA_PKGS_DIRS="/data/gpfs/projects/punim2657/Photogrammetry/conda_pkgs"
export CONDA_PKGS_DIRS
WORK_DIR="${WORK_DIR:-${PROJECT_ROOT}/meshrepair_trial}"
SRC_DIR="${SRC_DIR:-${WORK_DIR}/MeshRepair}"
BUILD_DIR="${BUILD_DIR:-${WORK_DIR}/build}"
MESHREPAIR_REPO="${MESHREPAIR_REPO:-https://github.com/ssh4net/MeshRepair.git}"
MESHREPAIR_COMMIT="${MESHREPAIR_COMMIT:-0b3ee48}"

if [[ -n "${HOME:-}" && "$CONDA_PKGS_DIRS" == "$HOME"/* ]]; then
    echo "build_meshrepair_route_b: refusing conda cache under HOME: $CONDA_PKGS_DIRS" >&2
    exit 1
fi
if [[ -n "${HOME:-}" && "$ENV_PREFIX" == "$HOME"/* ]]; then
    echo "build_meshrepair_route_b: refusing env under HOME: $ENV_PREFIX" >&2
    exit 1
fi
case "$ENV_PREFIX" in
    */envs/pipeline|*/envs/pipeline/*)
        echo "build_meshrepair_route_b: refusing to touch envs/pipeline: $ENV_PREFIX" >&2
        exit 1
        ;;
esac

mkdir -p "$CONDA_PKGS_DIRS" "$PROJECT_ROOT/envs" "$WORK_DIR"
export CONDA_PKGS_DIRS

CONDA_BIN="${CONDA_BIN:-}"
if [[ -z "$CONDA_BIN" ]]; then
    if command -v conda >/dev/null 2>&1; then
        CONDA_BIN="$(command -v conda)"
    elif command -v mamba >/dev/null 2>&1; then
        CONDA_BIN="$(command -v mamba)"
    elif command -v micromamba >/dev/null 2>&1; then
        CONDA_BIN="$(command -v micromamba)"
    else
        if command -v module >/dev/null 2>&1; then
            module load Anaconda3 2>/dev/null || module load Miniconda3 2>/dev/null || true
        fi
        if command -v conda >/dev/null 2>&1; then
            CONDA_BIN="$(command -v conda)"
        elif command -v mamba >/dev/null 2>&1; then
            CONDA_BIN="$(command -v mamba)"
        elif command -v micromamba >/dev/null 2>&1; then
            CONDA_BIN="$(command -v micromamba)"
        fi
    fi
fi
if [[ -z "$CONDA_BIN" ]]; then
    echo "ERROR: no conda/mamba/micromamba found (set CONDA_BIN)" >&2
    exit 1
fi
echo "=== conda/mamba: $CONDA_BIN ==="
echo "CONDA_PKGS_DIRS: $CONDA_PKGS_DIRS"
echo "prefix:          $ENV_PREFIX"

# cxx-compiler supplies a C++20-capable compiler for MeshRepair (std::format).
if [[ -d "$ENV_PREFIX/conda-meta" ]]; then
    "$CONDA_BIN" install -y -p "$ENV_PREFIX" -c conda-forge cgal-cpp eigen cmake ninja cxx-compiler
else
    "$CONDA_BIN" create -y -p "$ENV_PREFIX" -c conda-forge cgal-cpp eigen cmake ninja cxx-compiler
fi
export PATH="$ENV_PREFIX/bin:$PATH"

CONDA_BASE="$("$CONDA_BIN" info --base 2>/dev/null || true)"
echo "conda base: ${CONDA_BASE:-unknown}"

echo "=== fetch MeshRepair at exact commit $MESHREPAIR_COMMIT ==="
if [[ ! -d "$SRC_DIR/.git" ]]; then
    mkdir -p "$(dirname "$SRC_DIR")"
    git clone "$MESHREPAIR_REPO" "$SRC_DIR"
fi
git -C "$SRC_DIR" fetch --no-tags origin "$MESHREPAIR_COMMIT" 2>/dev/null || true
git -C "$SRC_DIR" checkout --detach "$MESHREPAIR_COMMIT"
FULL_COMMIT="$(git -C "$SRC_DIR" rev-parse HEAD)"
case "$FULL_COMMIT" in
    "$MESHREPAIR_COMMIT"*) ;;
    *) echo "ERROR: MeshRepair checked out $FULL_COMMIT, expected $MESHREPAIR_COMMIT" >&2; exit 1 ;;
esac
echo "MeshRepair commit: $FULL_COMMIT"

echo "=== configure and build meshrepair ==="
CMAKE_BIN="$ENV_PREFIX/bin/cmake"
[[ -x "$CMAKE_BIN" ]] || CMAKE_BIN="$(command -v cmake)"
NINJA_BIN="$ENV_PREFIX/bin/ninja"
GENERATOR_ARGS=()
if [[ -x "$NINJA_BIN" ]]; then
    GENERATOR_ARGS=(-G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA_BIN")
fi
mkdir -p "$BUILD_DIR"
"$CMAKE_BIN" -S "$SRC_DIR" -B "$BUILD_DIR" "${GENERATOR_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$ENV_PREFIX" \
    -DCMAKE_INSTALL_PREFIX="$WORK_DIR/install" \
    -DBUILD_SHARED_LIBS=OFF \
    -DBUILD_TESTS=OFF \
    -DBUILD_MESHREPAIR_GUI=OFF \
    -DENABLE_OPENMP=OFF \
    -DENABLE_TBB=OFF
JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
"$CMAKE_BIN" --build "$BUILD_DIR" --target meshrepair -j "$JOBS"

BIN="$BUILD_DIR/meshrepair"
if [[ ! -x "$BIN" ]]; then
    for cand in "$BUILD_DIR/meshrepair/meshrepair" "$BUILD_DIR/bin/meshrepair"; do
        if [[ -x "$cand" ]]; then BIN="$cand"; break; fi
    done
fi
if [[ ! -x "$BIN" ]]; then
    echo "ERROR: meshrepair binary not found under $BUILD_DIR" >&2
    exit 1
fi
install -d "$ENV_PREFIX/bin"
install -m 0755 "$BIN" "$ENV_PREFIX/bin/meshrepair"
echo "build_meshrepair_route_b: built $BIN -> $ENV_PREFIX/bin/meshrepair"
