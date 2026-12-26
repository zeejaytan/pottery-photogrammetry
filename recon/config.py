"""Shared constants, Spartan path defaults and local cache roots for recon."""

from __future__ import annotations

import os
from pathlib import Path

# Local checkout / artifacts (gitignored).
REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_ARTIFACTS_ROOT = REPO_ROOT / "artifacts" / "recon"
LOCAL_CACHE_DIR = LOCAL_ARTIFACTS_ROOT / ".cache"

# Spartan paths (spec sections 2 and 7).
PROJECT_ROOT = "/data/gpfs/projects/punim2657"
REMOTE_ROOT = f"{PROJECT_ROOT}/Photogrammetry"
DATA_ROOT = f"{PROJECT_ROOT}/Rabati2025"
RUNS_DIR = f"{REMOTE_ROOT}/runs"
INDEX_TSV = f"{RUNS_DIR}/index.tsv"
INDEX_LOCK = f"{RUNS_DIR}/.index.lock"
MILO_ROOT = f"{PROJECT_ROOT}/MILo"
MILO_REPO = f"{MILO_ROOT}/repo"
MILO_HF_CACHE = f"{MILO_ROOT}/hf_cache/hub"
MILO_MIN_COMMIT = "2611ac9"
TOOLS_ROOT = f"{PROJECT_ROOT}/tools"
COLMAP_BIN = f"{TOOLS_ROOT}/sfm-4.2.1/bin/colmap"
SFM_DIR = f"{TOOLS_ROOT}/sfm-4.2.1"
OPENMVS_BIN = f"{TOOLS_ROOT}/openmvs-2.4.0-colmap4.2.1/bin/OpenMVS"
OPENMVS_DIR = f"{TOOLS_ROOT}/openmvs-2.4.0-colmap4.2.1"
OPENMVS_CPU_BIN_DIR = f"{TOOLS_ROOT}/openmvs-2.4.0-colmap4.2.1-cpu/bin"
OPENMVS_CPU_INTERFACE_COLMAP = f"{OPENMVS_CPU_BIN_DIR}/InterfaceCOLMAP"
OPENMVS_CPU_TEXTURE_MESH = f"{OPENMVS_CPU_BIN_DIR}/TextureMesh"
OPENMVS_CPU_INTERFACE = OPENMVS_CPU_INTERFACE_COLMAP
OPENMVS_CPU_TEXTURE = OPENMVS_CPU_TEXTURE_MESH
SAM3_PYTHON = f"{TOOLS_ROOT}/sam3/bin/python"
PIPELINE_PYTHON = f"{REMOTE_ROOT}/envs/pipeline/bin/python"

# SSH resilience (Windows OpenSSH has no connection multiplexing).
SSH_HOST = "spartan"
SSH_COOLDOWN_S = 3.0
SSH_BACKOFF_S = [15, 30, 60, 120]
KEX_ERROR_MARKER = "kex_exchange_identification"

# Doctor quota thresholds (Hard Rule 4).
QUOTA_WARN_PCT = 80.0
QUOTA_FAIL_PCT = 95.0

# Auto-detected seasonal plate by capture date prefix (spec section 4).
PLATE_BY_CAPTURE_PREFIX = (("03072025/", "blue"), ("18062026/", "gray"))
DEFAULT_PLATE = "auto"
PLATE_CHOICES = ("auto", "blue", "gray", "board")

# Reconciled default switches (spec section 4).
DEFAULT_MASK_SET = "masks_measure"
DEFAULT_EPIPOLAR_ERROR = 4
DEFAULT_THREADS = 8

# Tightened Slurm defaults (spec section 7).
SLURM_DEFAULTS = {
    "sam3": {"mem": "32G", "time": "0:35:00"},
    "sfm_mvs": {"mem": "64G", "time": "2:00:00"},
    "sfm": {"mem": "64G", "time": "1:30:00"},
    "mvs": {"mem": "48G", "time": "1:00:00"},
    "scale": {"mem": "32G", "time": "0:30:00"},
    "post": {"mem": "32G", "time": "0:45:00"},
}

# Cache file names under the local cache directory.
CAPTURES_CACHE_NAME = "captures.json"
DOCTOR_CACHE_NAME = "doctor.json"


def get_cache_dir() -> Path:
    """Local cache root; env override is useful for isolated tests."""
    override = os.environ.get("RECON_CACHE_DIR")
    if override:
        return Path(override)
    return LOCAL_CACHE_DIR


def cache_file(name: str) -> Path:
    """Return the cache JSON path for name (adds .json when missing)."""
    filename = name if name.endswith(".json") else f"{name}.json"
    return get_cache_dir() / filename


def normalise_capture(capture: str) -> str:
    """Canonical capture path without leading/trailing slashes."""
    return capture.strip().replace("\\", "/").strip("/")


def detect_plate(capture: str) -> str:
    """Auto-detected plate for a capture path: blue, gray or auto."""
    cap = normalise_capture(capture)
    for prefix, plate in PLATE_BY_CAPTURE_PREFIX:
        if cap.startswith(prefix):
            return plate
    return DEFAULT_PLATE
