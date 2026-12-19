#!/usr/bin/env bash
# Build the throwaway Route A Python 3.9 venv for ticket 05 on Spartan:
#   /data/gpfs/projects/punim2657/Photogrammetry/envs/cgal_trial
#
# Mirrors pipeline/bin/build_env.sh: system /usr/bin/python3, pinned requirements,
# builds in <prefix>.new, verifies imports, saves FREEZE.txt, then moves into place.
# Never builds under $HOME and never touches envs/pipeline.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/data/gpfs/projects/punim2657/Photogrammetry}"
PREFIX="${1:-${PREFIX:-/data/gpfs/projects/punim2657/Photogrammetry/envs/cgal_trial}}"
BASE_PY="${BASE_PYTHON:-/usr/bin/python3}"
CGAL_PIN="cgal==6.0.1.post202410241521"
NEW="${PREFIX}.new"

if [[ -n "${REQS:-}" ]]; then
    REQS_PATH="$REQS"
elif [[ -f "${REPO_DIR}/pipeline/requirements.txt" ]]; then
    REQS_PATH="${REPO_DIR}/pipeline/requirements.txt"
elif [[ -f "${PROJECT_ROOT}/pipeline/requirements.txt" ]]; then
    REQS_PATH="${PROJECT_ROOT}/pipeline/requirements.txt"
else
    REQS_PATH="${REPO_DIR}/pipeline/requirements.txt"
fi

if [[ -n "${HOME:-}" && "$PREFIX" == "$HOME"/* ]]; then
    echo "build_cgal_trial_env: refusing to build under HOME: $PREFIX" >&2
    exit 1
fi
case "$PREFIX" in
    */envs/pipeline|*/envs/pipeline/*)
        echo "build_cgal_trial_env: refusing to touch envs/pipeline: $PREFIX" >&2
        exit 1
        ;;
esac

[[ -x "$BASE_PY" ]] || { echo "build_cgal_trial_env: base Python $BASE_PY not found" >&2; exit 1; }
[[ -f "$REQS_PATH" ]] || { echo "build_cgal_trial_env: $REQS_PATH not found" >&2; exit 1; }
[[ -e "$NEW" ]] && { echo "build_cgal_trial_env: $NEW exists from an earlier attempt; look at it, then remove it" >&2; exit 1; }

# Nothing from modules or ~/.local may leak into the build.
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

mkdir -p "$(dirname "$PREFIX")"
"$BASE_PY" -m venv "$NEW"
echo "=== install pipeline pins from $REQS_PATH ==="
"$NEW/bin/python" -m pip install --quiet --no-cache-dir -r "$REQS_PATH"
echo "=== install $CGAL_PIN ==="
"$NEW/bin/python" -m pip install --quiet --no-cache-dir "$CGAL_PIN"

echo "=== core imports ==="
"$NEW/bin/python" - <<'PY'
import sys, yaml, numpy, pandas, scipy, networkx, trimesh, cv2
assert hasattr(cv2, "aruco"), "this OpenCV build has no aruco module"
print("python", sys.version.split()[0], "| numpy", numpy.__version__, "| trimesh", trimesh.__version__,
      "| scipy", scipy.__version__, "| networkx", networkx.__version__, "| cv2", cv2.__version__)
PY

echo "=== CGAL import check (warning only; the venv is still built) ==="
CGAL_STATUS="ok"
if "$NEW/bin/python" - <<'PY'
import sys
try:
    import CGAL
except Exception as exc:
    print("CGAL import FAILED: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
    raise SystemExit(3)
print("CGAL import OK:", getattr(CGAL, "__file__", CGAL))
PY
then
    echo "CGAL import OK"
else
    CGAL_STATUS="import-failed"
    echo "build_cgal_trial_env: CGAL import did not succeed; venv still built for diagnosis (see above)" >&2
fi

{
    echo "# built $(date -Iseconds) on $(hostname) for cgal_trial from $REQS_PATH plus $CGAL_PIN"
    echo "# base $("$BASE_PY" --version 2>&1) at $BASE_PY; $(head -n 1 /etc/redhat-release 2>/dev/null || true)"
    echo "# CGAL import status: $CGAL_STATUS"
    "$NEW/bin/python" -m pip freeze
} > "$NEW/FREEZE.txt"

if [[ -e "$PREFIX" ]]; then
    mv "$PREFIX" "${PREFIX}.old-$(date +%Y%m%d-%H%M)"
fi
# As in pipeline/bin/build_env.sh, replacing a venv leaves bin/pip and bin/activate naming
# the .new path; the trial only invokes $PREFIX/bin/python, which works after the move.
mv "$NEW" "$PREFIX"
echo "build_cgal_trial_env: ready at $PREFIX (CGAL import status: $CGAL_STATUS; package list in $PREFIX/FREEZE.txt)"
