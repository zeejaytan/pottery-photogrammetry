#!/usr/bin/env bash
#SBATCH --account=punim2657
#SBATCH --partition=sapphire,cascade
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --job-name=cgal_trial

# Clamp-hole patch ticket 05 (Route A): run the CGAL Python bindings trial on a
# clean cut-sphere PLY and write trial_results.json under the registered run.
#
# Accepts the absolute registered run directory either as the first argument or
# through RUN_DIR (new_run.sh sets it on submit.sbatch). SOURCE_COMMIT and
# CANONICAL follow scripts/experiments/hole_census.slurm: when SOURCE_COMMIT is
# set, only scripts/experiments is extracted from that commit.
set -euo pipefail

if [[ $# -ge 1 ]]; then
    RUN_DIR="$1"
fi
if [[ -z "${RUN_DIR:-}" ]]; then
    echo "ERROR: usage: cgal_fill_trial.slurm /absolute/path/to/registered/run/dir" >&2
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
LOG="$RUN_DIR/logs/cgal_fill_trial_${SLURM_JOB_ID:-manual}.log"
exec > >(tee "$LOG") 2>&1

PROJECT_ROOT="${PROJECT_ROOT:-/data/gpfs/projects/punim2657/Photogrammetry}"
TRIAL_PY="${TRIAL_PYTHON:-$PROJECT_ROOT/envs/cgal_trial/bin/python}"
CODE_ROOT="$PROJECT_ROOT"
if [[ -n "${SOURCE_COMMIT:-}" ]]; then
    CODE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/cgal-fill-trial-code.XXXXXXXX")"
    git -C "${CANONICAL:-$PROJECT_ROOT}" archive "$SOURCE_COMMIT" scripts/experiments \
        | tar -xf - -C "$CODE_ROOT"
fi
TRIAL_SCRIPT="$CODE_ROOT/scripts/experiments/cgal_fill_trial.py"

echo "=== cgal_fill_trial job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "run directory: $RUN_DIR"
echo "code root:     $CODE_ROOT (${SOURCE_COMMIT:-canonical checkout})"
echo "interpreter:   $TRIAL_PY"

if [[ ! -f "$TRIAL_SCRIPT" ]]; then
    echo "ERROR: required script not found: $TRIAL_SCRIPT" >&2
    exit 1
fi
if [[ ! -x "$TRIAL_PY" ]]; then
    echo "ERROR: trial interpreter not found/executable: $TRIAL_PY" >&2
    exit 1
fi

"$TRIAL_PY" "$TRIAL_SCRIPT" --out-dir "$RUN_DIR/out"
echo "=== done ==="
echo "results: $RUN_DIR/out/trial_results.json"
echo "filled:  $RUN_DIR/out/filled_sphere.ply (on success)"
