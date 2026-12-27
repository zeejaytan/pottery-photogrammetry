"""U16 stage-to-stage handoff gates for the unified recon runner.

Every gate returns a GateResult (status, messages) where status is one of
PASS / WARN / FAIL.  FAIL is a hard stop: the next stage must not run.
Thresholds mirror MILo d1c64b4 / Ticket 02 and the v1 spec (section 6).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple, Sequence

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
HARD_STOP = FAIL
HARD_STOP_LABEL = "HARD STOP"

INODE_WARN_PCT = 80.0
INODE_FAIL_PCT = 95.0

PHOTO_MIN = 10
PHOTO_WARN_BELOW = 20

SURFACE_MASK_SETS = {
    "masks_measure",
    "masks_sherds",
    "masks_dial",
    "masks/colmap",
    "masks/openmvs",
    "masks_colmap",
    "masks_openmvs",
    "colmap",
    "openmvs",
}
OBJECT_MASK_SETS = {"masks_object", "object"}

RAW_SURFACE_MIN_COVERAGE = 0.005      # 0.50% of the frame
RAW_OBJECT_MIN_COVERAGE = 0.02        # 2.00% of the frame
RAW_MAX_COVERAGE = 0.999              # 99.9%
RAW_MASK_MIN_COVERAGE_PCT_SURFACE = 0.50
RAW_MASK_MIN_COVERAGE_PCT_OBJECT = 2.00
MASK_COVERAGE_FLOORS = {"surface": RAW_SURFACE_MIN_COVERAGE, "masks_object": RAW_OBJECT_MIN_COVERAGE}
MIN_BEST_SCORE = 0.6

SFM_MIN_REGISTERED_PCT = 50.0
REFINED_MESH_MIN_BYTES = 1_000_000


class GateResult(NamedTuple):
    """Structured gate verdict. Unpacks as (status, messages)."""

    status: str
    messages: list[str]

    @property
    def ok(self) -> bool:
        return self.status != FAIL

    @property
    def hard_stop(self) -> bool:
        return self.status == FAIL

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "messages": list(self.messages)}


def _combine(fail: list[str], warn: list[str] | None = None, info: list[str] | None = None) -> GateResult:
    warn = warn or []
    info = info or []
    if fail:
        return GateResult(FAIL, fail + warn + info)
    if warn:
        return GateResult(WARN, warn + info)
    return GateResult(PASS, info)


def _info(msgs: list[str], text: str) -> None:
    msgs.append(text)


# --------------------------------------------------------------------------- inode
def check_inode_quota(pct: float | int | str | None) -> GateResult:
    """Pre-submit punim2657 inode quota (Hard Rule 4)."""
    if pct is None or pct == "":
        return GateResult(WARN, ["inode quota unavailable; new_run.sh enforces the 95% stop"])
    try:
        value = float(pct)
    except (TypeError, ValueError):
        return GateResult(WARN, [f"inode quota {pct!r} is not numeric; new_run.sh enforces 95%"])
    if value >= INODE_FAIL_PCT:
        return GateResult(
            FAIL,
            [f"punim2657 inode use {value:.1f}% >= {INODE_FAIL_PCT:.0f}% HARD STOP"],
        )
    if value >= INODE_WARN_PCT:
        return GateResult(
            WARN,
            [f"punim2657 inode use {value:.1f}% >= {INODE_WARN_PCT:.0f}% warning"],
        )
    return GateResult(PASS, [f"punim2657 inode use {value:.1f}%"])


# --------------------------------------------------------------------------- photos
def _count_jpgs(images_dir: Path) -> int:
    if not images_dir.is_dir():
        return -1
    return sum(
        1
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg")
    )


def check_photo_input(images_dir: str | Path | int | None = None, *, jpg_count: int | None = None, photo_count: int | None = None) -> GateResult:
    """Missing dir or <10 JPGs = hard stop; 10..19 JPGs = warn."""
    count = jpg_count if jpg_count is not None else photo_count
    if isinstance(images_dir, (int, float)) and count is None:
        count = int(images_dir)
        images_dir = None
    if count is None:
        if images_dir is None:
            return GateResult(FAIL, ["no photo directory or photo count supplied"])
        path = Path(images_dir)
        if not path.is_dir():
            return GateResult(FAIL, [f"photo directory missing: {path}"])
        count = _count_jpgs(path)
    if count < PHOTO_MIN:
        return GateResult(
            FAIL,
            [f"only {count} JPG photographs (< {PHOTO_MIN}); refusing to reconstruct"],
        )
    if count < PHOTO_WARN_BELOW:
        return GateResult(
            WARN,
            [f"only {count} JPG photographs ({PHOTO_MIN}..{PHOTO_WARN_BELOW - 1}); check input"],
        )
    return GateResult(PASS, [f"{count} JPG photographs"])


# --------------------------------------------------------------------------- masks
def _mask_set_floor(mask_set: str) -> tuple[float, str]:
    key = (mask_set or "").strip().strip("/").lower()
    if key in OBJECT_MASK_SETS or key.endswith("/masks_object") or "object" in key:
        return RAW_OBJECT_MIN_COVERAGE, "masks_object"
    return RAW_SURFACE_MIN_COVERAGE, "surface/measure"


def _import_image_libs():
    try:
        import numpy as np  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover - env dependent
        raise RuntimeError(f"numpy unavailable for mask gates: {exc}") from exc
    try:
        from PIL import Image  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover - env dependent
        raise RuntimeError(f"Pillow unavailable for mask gates: {exc}") from exc
    return np, Image


def _frame_stats(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    np, Image = _import_image_libs()
    try:
        with Image.open(path) as im:
            mode = im.mode
            arr = np.asarray(im)
    except Exception as exc:
        return None, [f"{path.name}: cannot read mask ({exc})"]
    errors: list[str] = []
    if arr.ndim != 2:
        errors.append(f"{path.name}: bad shape {tuple(arr.shape)} (expected 2-D)")
    if arr.dtype != np.uint8:
        errors.append(f"{path.name}: bad dtype {arr.dtype} (expected uint8)")
    if mode != "L":
        errors.append(f"{path.name}: mode {mode} is not single-channel L")
    if errors:
        return None, errors
    mid = int(((arr != 0) & (arr != 255)).sum())
    white = int((arr == 255).sum())
    total = int(arr.size)
    coverage = (white / total) if total else 0.0
    return {
        "frame": path.name,
        "coverage": coverage,
        "mid_px": mid,
        "all0": white == 0,
        "all255": white == total,
        "shape": tuple(int(x) for x in arr.shape),
        "dtype": str(arr.dtype),
    }, []


def _stats_from_frame_dicts(frames: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    stats: list[dict[str, Any]] = []
    errors: list[str] = []
    for frame in frames:
        cov = frame.get("coverage")
        if cov is None and frame.get("coverage_pct") is not None:
            cov = float(frame["coverage_pct"]) / 100.0
        if isinstance(cov, (int, float)) and cov > 1.0:
            cov = float(cov) / 100.0
        stats.append(
            {
                "frame": frame.get("frame", "frame"),
                "coverage": float(cov or 0.0),
                "mid_px": int(frame.get("mid_px", 0) or 0),
                "all0": bool(frame.get("all0", False)) or float(cov or 0.0) <= 0.0,
                "all255": bool(frame.get("all255", False)) or float(cov or 0.0) >= 1.0,
                "shape": frame.get("shape"),
                "dtype": frame.get("dtype"),
            }
        )
        if frame.get("bad_shape") or frame.get("bad_dtype"):
            errors.append(f"{frame.get('frame', 'frame')}: bad shape/dtype")
    return stats, errors


def _collect_best_scores(
    masks_json: str | Path | None,
    masks_dir: Path | None,
    best_scores: Sequence[float] | None,
) -> list[float]:
    if best_scores is not None:
        scores = []
        for value in best_scores:
            try:
                scores.append(float(value))
            except (TypeError, ValueError):
                continue
        return scores
    candidates: list[Path] = []
    if masks_json is not None:
        candidates.append(Path(masks_json))
    if masks_dir is not None:
        candidates.append(masks_dir / "masks.json")
        candidates.append(masks_dir.parent / "masks.json")
    for candidate in candidates:
        try:
            rows = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(rows, dict):
            rows = rows.get("frames") or rows.get("rows") or []
        if not isinstance(rows, list):
            continue
        scores: list[float] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in ("sherd_best", "best_score", "best", "score", "confidence"):
                if key in row and isinstance(row[key], (int, float)):
                    scores.append(float(row[key]))
                    break
        if scores:
            return scores
    return []


def _check_mask_frames(
    stats: list[dict[str, Any]],
    *,
    floor_pct: float,
    floor_label: str,
    max_pct: float = 99.9,
) -> tuple[list[str], list[str]]:
    fail: list[str] = []
    warn: list[str] = []
    if not stats:
        return ["no mask frames to check"], warn
    mid_total = sum(int(s["mid_px"]) for s in stats)
    if mid_total > 0:
        bad = [s["frame"] for s in stats if int(s["mid_px"]) > 0]
        fail.append(
            f"{mid_total} non-binary (mid-grey) pixel(s) across {len(bad)} frame(s) "
            f"(first {bad[0]}); masks must be strictly 0/255"
        )
    zero = [s["frame"] for s in stats if s["all0"]]
    full = [s["frame"] for s in stats if s["all255"]]
    if zero:
        fail.append(f"{len(zero)} all-0 mask frame(s) (first {zero[0]})")
    if full:
        fail.append(f"{len(full)} all-255 mask frame(s) (first {full[0]})")
    cov = [float(s["coverage"]) for s in stats]
    med = statistics.median(cov)
    if med < floor_pct:
        fail.append(
            f"median mask coverage {100 * med:.2f}% < {100 * floor_pct:.2f}% floor for {floor_label}"
        )
    if med >= max_pct / 100.0:
        fail.append(f"median mask coverage {100 * med:.2f}% >= {max_pct:.1f}%")
    over = [s["frame"] for s in stats if float(s["coverage"]) >= max_pct / 100.0]
    if over and not full:
        fail.append(f"{len(over)} frame(s) cover >= {max_pct:.1f}% (first {over[0]})")
    return fail, warn


def check_raw_sam_masks(
    masks_dir: str | Path | None = None,
    *,
    mask_set: str | None = None,
    expected_count: int | None = None,
    n_images: int | None = None,
    count: int | None = None,
    expected: int | None = None,
    n: int | None = None,
    best_scores: Sequence[float] | None = None,
    masks_json: str | Path | None = None,
    frames: Sequence[dict[str, Any]] | None = None,
) -> GateResult:
    """Raw SAM 3 mask gate (MILo d1c64b4 mask-aware coverage floors)."""
    fail: list[str] = []
    warn: list[str] = []
    info: list[str] = []
    path = Path(masks_dir) if masks_dir is not None else None
    effective_set = mask_set or (path.name if path is not None else "masks_measure")
    floor, floor_label = _mask_set_floor(effective_set)
    expected = next(
        (v for v in (expected_count, n_images, count, expected, n) if v is not None),
        None,
    )

    stats: list[dict[str, Any]] = []
    if frames is not None:
        stats, errors = _stats_from_frame_dicts(frames)
        fail.extend(errors)
        if expected is not None and len(stats) != int(expected):
            fail.append(f"mask count {len(stats)} != expected {int(expected)} photographs")
    else:
        if path is None:
            return GateResult(FAIL, ["no raw mask directory supplied"])
        if not path.is_dir():
            return GateResult(FAIL, [f"raw mask directory missing: {path}"])
        pngs = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".png")
        if expected is not None and len(pngs) != int(expected):
            fail.append(f"mask count {len(pngs)} != expected {int(expected)} photographs")
        if not pngs:
            fail.append(f"no PNG masks in {path}")
        for png in pngs:
            item, errors = _frame_stats(png)
            fail.extend(errors)
            if item is not None:
                stats.append(item)

    if stats:
        f2, w2 = _check_mask_frames(stats, floor_pct=floor, floor_label=floor_label)
        fail.extend(f2)
        warn.extend(w2)
        if not fail:
            _info(info, f"{len(stats)} masks checked; median coverage {100 * statistics.median([s['coverage'] for s in stats]):.2f}%")

    scores = _collect_best_scores(masks_json, path, best_scores)
    if scores:
        med_best = statistics.median(scores)
        if med_best < MIN_BEST_SCORE:
            fail.append(
                f"median best prompt score {med_best:.3f} < {MIN_BEST_SCORE:.2f}; re-sweep the prompt"
            )
        else:
            _info(info, f"median best prompt score {med_best:.3f}")
    return _combine(fail, warn, info)


# --------------------------------------------------------------------------- undistorted masks
def _image_size(path: Path) -> tuple[int, int] | None:
    """Return stored (height, width) to match numpy arr.shape in _frame_stats."""
    _, Image = _import_image_libs()
    try:
        with Image.open(path) as im:
            return (int(im.height), int(im.width))
    except Exception:
        return None


def check_undistorted_masks(
    masks_dir: str | Path | None = None,
    *,
    images_dir: str | Path | None = None,
    expected_count: int | None = None,
    n_undist: int | None = None,
    count: int | None = None,
    expected: int | None = None,
    n: int | None = None,
    expected_size: tuple[int, int] | None = None,
    size: tuple[int, int] | None = None,
) -> GateResult:
    """Undistorted OpenMVS masks: count, dims, uint8/2-D, mid_px=0, no all-0/all-255."""
    fail: list[str] = []
    warn: list[str] = []
    info: list[str] = []
    if masks_dir is None:
        return GateResult(FAIL, ["no undistorted mask directory supplied"])
    path = Path(masks_dir)
    if path.is_dir() and not any(path.glob("*.mask.png")) and (path / "openmvs").is_dir():
        path = path / "openmvs"
    if not path.is_dir():
        return GateResult(FAIL, [f"undistorted mask directory missing: {path}"])
    mask_files = sorted(path.glob("*.mask.png"))
    if not mask_files:
        mask_files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not mask_files:
        return GateResult(FAIL, [f"no undistorted PNG masks in {path}"])

    img_files: list[Path] = []
    if images_dir is not None:
        ipath = Path(images_dir)
        if not ipath.is_dir():
            return GateResult(FAIL, [f"undistorted image directory missing: {ipath}"])
        img_files = sorted(
            p for p in ipath.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")
        )
    expected = next(
        (v for v in (expected_count, n_undist, count, expected, n) if v is not None),
        None,
    )
    if expected is None and img_files:
        expected = len(img_files)
    if expected is not None and len(mask_files) != int(expected):
        fail.append(f"undistorted mask count {len(mask_files)} != expected {int(expected)}")

    want_size = expected_size or size
    img_sizes = {p.stem: _image_size(p) for p in img_files}
    img_sizes_by_name = {p.name: _image_size(p) for p in img_files}
    first_mask_size: tuple[int, int] | None = None
    for mask in mask_files:
        item, errors = _frame_stats(mask)
        fail.extend(errors)
        if item is None:
            continue
        msize = tuple(int(x) for x in item["shape"])
        if first_mask_size is None:
            first_mask_size = msize
        if want_size is not None and tuple(want_size) != msize:
            fail.append(f"{mask.name}: dimensions {msize} != expected {tuple(want_size)}")
        if mask.name.endswith(".mask.png"):
            stem = mask.name[: -len(".mask.png")]
            isize = img_sizes.get(stem) or img_sizes_by_name.get(stem)
            if isize is not None and tuple(isize) != msize:
                fail.append(f"{mask.name}: dimensions {msize} != image {isize}")
        if int(item["mid_px"]) > 0:
            fail.append(f"{mask.name}: {item['mid_px']} non-binary (mid-grey) pixel(s)")
        if item["all0"]:
            fail.append(f"{mask.name}: all-0 frame")
        if item["all255"]:
            fail.append(f"{mask.name}: all-255 frame")
    if img_files and first_mask_size is not None and not fail:
        _info(info, f"{len(mask_files)} undistorted masks match {len(img_files)} images")
    return _combine(fail, warn, info)


# --------------------------------------------------------------------------- SfM / turntable
def _parse_turntable_text(text: str | None) -> tuple[bool, bool, bool]:
    if not text:
        return False, False, False
    collapsed = "COLLAPSED" in text
    bent = bool(re.search(r"(?:^|\n)\s*(?:->\s*)?BENT\b", text)) or "\n  -> BENT" in text
    board_bad = "DISAGREES WITH THE BOARD" in text
    return collapsed, bent, board_bad


def check_sfm_gate(
    *,
    registered: int | None = None,
    total: int | None = None,
    registered_pct: float | None = None,
    verified_pairs: int | None = None,
    points3d: int | None = None,
    board_mismatch: bool | None = None,
    board_ref_mismatch: bool | None = None,
    collapsed: bool = False,
    bent: bool = False,
    allow_bent: bool = False,
    turntable_text: str | None = None,
    turntable_log: str | Path | None = None,
    board_rc: int | None = None,
    has_board: bool = False,
    reference_mismatch: bool | None = None,
    turntable_output: str | None = None,
    n_registered: int | None = None,
    n_total: int | None = None,
    n_points: int | None = None,
    pairs: int | None = None,
) -> GateResult:
    """SfM + turntable arc gate. --allow-bent overrides arc/bent only."""
    fail: list[str] = []
    warn: list[str] = []
    info: list[str] = []
    if registered is None:
        registered = n_registered
    if total is None:
        total = n_total
    if points3d is None:
        points3d = n_points
    if verified_pairs is None:
        verified_pairs = pairs
    text = turntable_text if turntable_text is not None else turntable_output
    if turntable_log is not None:
        try:
            text = Path(turntable_log).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            fail.append(f"cannot read turntable log {turntable_log}: {exc}")
    t_collapsed, t_bent, t_board_bad = _parse_turntable_text(text)
    collapsed = bool(collapsed or t_collapsed)
    bent = bool(bent or t_bent)
    mismatch = any(
        bool(x)
        for x in (board_mismatch, board_ref_mismatch, reference_mismatch, t_board_bad)
    )
    if has_board and board_rc is not None and int(board_rc) in (1, 3):
        mismatch = True

    pct = registered_pct
    if pct is None and registered is not None and total:
        pct = 100.0 * float(registered) / float(total)
    if pct is not None and float(pct) < SFM_MIN_REGISTERED_PCT:
        fail.append(
            f"only {pct:.1f}% of photographs registered (< {SFM_MIN_REGISTERED_PCT:.0f}%)"
        )
    if verified_pairs is not None and int(verified_pairs) <= 0:
        fail.append("0 geometrically verified image pairs")
    if points3d is not None and int(points3d) <= 0:
        fail.append("0 3D points in the chosen sparse model")
    if mismatch:
        fail.append("turntable solve disagrees with the marker board reference")
    if collapsed or bent:
        label = "BENT" if bent else "COLLAPSED"
        if not collapsed and bent:
            label = "BENT"
        elif collapsed and bent:
            label = "COLLAPSED/BENT"
        if allow_bent:
            _info(warn, f"turntable arc/bent check {label} overridden by --allow-bent")
        else:
            fail.append(
                f"turntable solve {label}; set --allow-bent to override arc/bent only"
            )
    if registered is not None and total:
        _info(info, f"{registered}/{total} photographs registered")
    if verified_pairs is not None:
        _info(info, f"{verified_pairs} verified pairs")
    if points3d is not None:
        _info(info, f"{points3d} 3D points")
    return _combine(fail, warn, info)


# --------------------------------------------------------------------------- refined mesh
def check_refined_mesh(
    path: str | Path | None,
    *,
    min_bytes: int = REFINED_MESH_MIN_BYTES,
    min_size: int | None = None,
) -> GateResult:
    """OpenMVS refined mesh must exist and be >= 1 MB."""
    if min_size is not None:
        min_bytes = int(min_size)
    if path is None:
        return GateResult(FAIL, ["no refined mesh path supplied"])
    p = Path(path)
    if p.is_dir():
        p = p / "scene_refined_mesh.ply"
    if not p.is_file():
        return GateResult(FAIL, [f"refined mesh missing: {p}"])
    size = p.stat().st_size
    if size < min_bytes:
        return GateResult(
            FAIL,
            [f"refined mesh {p.name} is {size} bytes (< {min_bytes} bytes)"],
        )
    return GateResult(PASS, [f"refined mesh {p.name} is {size} bytes"])


# --------------------------------------------------------------------------- metric scale
def check_metric_scale(
    path: str | Path | None = None,
    *,
    scale_json: str | Path | None = None,
    mesh: str | Path | None = None,
    accepted: bool | None = None,
    refused: bool | None = None,
    doc: dict[str, Any] | None = None,
) -> GateResult:
    """Metric scale: refused or missing/unreadable .scale.json is a hard stop."""
    if isinstance(path, dict) and doc is None:
        doc = path
        path = None
    fail: list[str] = []
    if accepted is False:
        fail.append("scale was refused/rejected")
    if refused is True:
        fail.append("scale was refused")
    target = scale_json or path or mesh
    if doc is None and target is not None:
        p = Path(target)
        if mesh is not None and p.suffix.lower() in (".ply", ".obj"):
            p = p.with_suffix(".scale.json")
        elif p.suffix.lower() in (".ply", ".obj"):
            p = p.with_suffix(".scale.json")
        if not p.is_file():
            fail.append(f"scale sidecar missing: {p}")
        else:
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                fail.append(f"scale sidecar unreadable: {p} ({exc})")
                loaded = None
            if loaded is not None and not isinstance(loaded, dict):
                fail.append(f"scale sidecar {p} is not a JSON object")
            elif isinstance(loaded, dict):
                doc = loaded
    if isinstance(doc, dict):
        if doc.get("accepted") is False:
            fail.append("scale sidecar says accepted=false (refused)")
        if doc.get("refused") is True or doc.get("rejected") is True:
            fail.append("scale sidecar records a refusal")
        if doc.get("ok") is False:
            fail.append("scale sidecar says ok=false")
        status = str(doc.get("status", "")).lower()
        if status in {"refused", "rejected", "fail", "failed", "error"}:
            fail.append(f"scale sidecar status={status!r}")
        factor = doc.get("mm_per_unit")
        if factor is not None:
            try:
                f = float(factor)
                if not math.isfinite(f) or f <= 0:
                    fail.append(f"scale factor mm_per_unit={factor!r} is not finite/positive")
            except (TypeError, ValueError):
                fail.append(f"scale factor mm_per_unit={factor!r} is not numeric")
        elif not fail:
            fail.append("scale sidecar has no accepted mm_per_unit factor")
    elif target is None and not fail:
        return GateResult(FAIL, ["no metric scale sidecar supplied"])
    return _combine(fail)


# --------------------------------------------------------------------------- repo & tools
def check_repo_and_tools(
    *,
    dirty: bool = False,
    checkout_clean: bool | None = None,
    milo_ok: bool | None = None,
    milo_sha: str = "",
    milo_min_commit: str = "2611ac9",
    milo_repo: str | Path | None = None,
    milo_ancestor: bool | None = None,
    missing_tools: Sequence[str] | None = None,
    tools: dict[str, bool] | None = None,
) -> GateResult:
    """Pre-submit repo & tools gate (dirty checkout, MILo commit, required binaries)."""
    fail: list[str] = []
    warn: list[str] = []
    info: list[str] = []
    is_dirty = dirty if checkout_clean is None else (not checkout_clean)
    if is_dirty:
        fail.append("Spartan Photogrammetry checkout is dirty")
    if milo_ancestor is not None:
        milo_ok = bool(milo_ancestor)
    if milo_ok is None and milo_repo is not None:
        try:
            proc = subprocess.run(
                [
                    "git", "-C", str(milo_repo), "merge-base", "--is-ancestor",
                    str(milo_min_commit), "HEAD",
                ],
                capture_output=True,
                timeout=10,
            )
            milo_ok = proc.returncode == 0
        except Exception:
            milo_ok = False
    if milo_ok is None and milo_sha:
        if str(milo_sha).startswith(str(milo_min_commit)) or str(milo_min_commit).startswith(str(milo_sha)):
            milo_ok = True
        else:
            fail.append(
                f"cannot verify MILo commit {milo_sha} includes {milo_min_commit}; "
                "check git merge-base --is-ancestor"
            )
    if milo_ok is False:
        fail.append(f"MILo/repo does not include {milo_min_commit}")
    for name in list(missing_tools or []):
        fail.append(f"missing tool: {name}")
    for name, present in dict(tools or {}).items():
        if not present:
            fail.append(f"missing tool: {name}")
    if not fail:
        _info(info, f"repo and tools present; MILo at {milo_sha or milo_min_commit}")
    return _combine(fail, warn, info)


# --------------------------------------------------------------------------- texture / split / patch
def check_texture_output(
    obj: str | Path | None = None,
    *,
    mtl: str | Path | None = None,
    atlas: str | Path | None = None,
    faces: int | None = None,
    mm_scaled: bool | None = None,
) -> GateResult:
    """CPU TextureMesh handoff: OBJ/MTL/atlas present, faces>0, mm scaling OK."""
    fail: list[str] = []
    if obj is None:
        fail.append("no textured OBJ supplied")
    else:
        op = Path(obj)
        if not op.is_file() or op.stat().st_size == 0:
            fail.append(f"textured OBJ missing/empty: {op}")
        mp = Path(mtl) if mtl is not None else op.with_suffix(".mtl")
        if not mp.is_file() or mp.stat().st_size == 0:
            fail.append(f"texture MTL missing/empty: {mp}")
        if atlas is not None:
            ap = Path(atlas)
            if not ap.is_file() or ap.stat().st_size == 0:
                fail.append(f"texture atlas missing/empty: {ap}")
        if faces is None and op.is_file():
            try:
                faces = sum(
                    1 for line in op.read_text(encoding="utf-8", errors="replace").splitlines()
                    if line.lstrip().startswith("f ")
                )
            except OSError:
                faces = None
    if faces is not None and int(faces) <= 0:
        fail.append("textured OBJ has 0 faces")
    if mm_scaled is False:
        fail.append("UV/MTL-preserving millimetre scaling failed")
    return _combine(fail)


def check_split_output(
    sherds_dir: str | Path | None = None,
    *,
    parent_scale_json: str | Path | None = None,
    parent_mesh: str | Path | None = None,
    kept_components: int | None = None,
) -> GateResult:
    """Split-sherd handoff: damaged parent .scale.json or 0 kept components stops."""
    fail: list[str] = []
    side = parent_scale_json
    if side is None and parent_mesh is not None:
        candidate = Path(parent_mesh).with_suffix(".scale.json")
        if candidate.exists():
            side = candidate
    if side is not None:
        sp = Path(side)
        if not sp.is_file():
            fail.append(f"parent scale record missing: {sp}")
        else:
            try:
                doc = json.loads(sp.read_text(encoding="utf-8"))
                if not isinstance(doc, dict):
                    fail.append(f"parent scale record {sp} is not a JSON object")
            except (OSError, ValueError) as exc:
                fail.append(f"parent scale record damaged: {sp} ({exc})")
    kept = kept_components
    if kept is None and sherds_dir is not None:
        sd = Path(sherds_dir)
        if not sd.is_dir():
            fail.append(f"split sherd directory missing: {sd}")
            kept = 0
        else:
            kept = sum(1 for p in sd.iterdir() if p.is_file() and p.suffix.lower() in (".ply", ".obj"))
    if kept is not None and int(kept) <= 0:
        fail.append("0 kept sherd components")
    elif kept is None and side is None:
        fail.append("no split output or parent scale record supplied")
    return _combine(fail)


def check_patch_result(
    exit_code: int = 0,
    *,
    rc: int | None = None,
    patch_exit_code: int | None = None,
    total_rolled_back: int = 0,
    rolled_back: int | None = None,
    non_watertight: int = 0,
    non_watertight_non_plate: int | None = None,
    non_manifold_edges: int = 0,
    duplicate_faces: int = 0,
    **kwargs: Any,
) -> GateResult:
    """Clamp-patch crash vs rollback/topology WARN/NEEDS_EYE."""
    chosen = next((v for v in (patch_exit_code, rc) if v is not None), exit_code)
    rc = int(chosen)
    rb = int(total_rolled_back if rolled_back is None else rolled_back)
    nwt = int(non_watertight_non_plate if non_watertight_non_plate is not None else non_watertight)
    if rc not in (0, 3):
        return GateResult(FAIL, [f"patch_clamp_holes.py exited {rc} (outside (0, 3))"])
    fail: list[str] = []
    warn: list[str] = []
    if rc == 3:
        warn.append("patch_clamp_holes.py exit 3: clean rollback on one or more holes (NEEDS_EYE)")
    if rb > 0:
        warn.append(f"{rb} rolled-back defect(s) (NEEDS_EYE)")
    if nwt > 0:
        warn.append(f"{nwt} non-watertight non-plate sherd(s) (NEEDS_EYE)")
    if int(non_manifold_edges) > 0:
        warn.append(f"non_manifold_edges={non_manifold_edges} (NEEDS_EYE)")
    if int(duplicate_faces) > 0:
        warn.append(f"duplicate_faces={duplicate_faces} (NEEDS_EYE)")
    return _combine(fail, warn)


# --------------------------------------------------------------------------- aliases
inode_quota_gate = gate_inode_quota = check_inode_quota
photo_input_gate = photo_gate = check_photos = check_photo_input
raw_masks_gate = raw_mask_gate = raw_sam3_masks_gate = check_raw_masks = check_raw_sam_masks
check_sam3_masks = check_raw_mask = check_raw_sam_masks
undistorted_masks_gate = undistorted_mask_gate = check_undistorted_openmvs_masks = check_undistorted_masks
sfm_gate = check_sfm = check_sfm_arc_gate = sfm_arc_gate = check_sfm_and_turntable = check_sfm_gate
arc_gate = sfm_arc_gate
refined_mesh_gate = check_openmvs_refined_mesh = check_refined_mesh
metric_scale_gate = scale_gate = scale_json_gate = check_scale = check_metric_scale
texture_gate = check_texture = check_texture_mesh = check_texture_output
split_gate = check_split = check_split_output
patch_gate = patch_topology_gate = check_patch = check_patch_topology = check_patch_result


# --------------------------------------------------------------------------- CLI
def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="recon U16 handoff gates")
    sub = ap.add_subparsers(dest="gate", required=True)
    p = sub.add_parser("inode")
    p.add_argument("--pct", type=float)
    p = sub.add_parser("photos")
    p.add_argument("--dir", dest="dir")
    p.add_argument("--count", type=int)
    p = sub.add_parser("raw_masks")
    p.add_argument("--masks", required=True)
    p.add_argument("--mask-set", default=None)
    p.add_argument("--expected", type=int, default=None)
    p.add_argument("--masks-json", default=None)
    p = sub.add_parser("undistorted_masks")
    p.add_argument("--masks", required=True)
    p.add_argument("--images", default=None)
    p.add_argument("--expected", type=int, default=None)
    p = sub.add_parser("sfm")
    p.add_argument("--registered", type=int)
    p.add_argument("--total", type=int)
    p.add_argument("--verified-pairs", type=int, dest="verified_pairs")
    p.add_argument("--points3d", type=int)
    p.add_argument("--turntable-log", dest="turntable_log")
    p.add_argument("--board-rc", type=int, dest="board_rc")
    p.add_argument("--has-board", type=int, default=0, dest="has_board")
    p.add_argument("--allow-bent", type=int, default=0, dest="allow_bent")
    p.add_argument("--collapsed", action="store_true")
    p.add_argument("--bent", action="store_true")
    p.add_argument("--board-mismatch", action="store_true", dest="board_mismatch")
    p = sub.add_parser("refined_mesh")
    p.add_argument("--path", required=True)
    p = sub.add_parser("metric_scale")
    p.add_argument("--path", required=True)
    p = sub.add_parser("texture")
    p.add_argument("--obj", required=True)
    p.add_argument("--mtl")
    p.add_argument("--atlas")
    p = sub.add_parser("split")
    p.add_argument("--sherds")
    p.add_argument("--parent-scale", dest="parent_scale")
    p = sub.add_parser("patch")
    p.add_argument("--exit-code", type=int, default=0, dest="exit_code")
    p.add_argument("--rolled-back", type=int, default=0, dest="rolled_back")
    p.add_argument("--non-watertight", type=int, default=0, dest="non_watertight")
    p.add_argument("--non-manifold-edges", type=int, default=0, dest="non_manifold_edges")
    p.add_argument("--duplicate-faces", type=int, default=0, dest="duplicate_faces")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    gate = args.gate
    if gate == "inode":
        result = check_inode_quota(args.pct)
    elif gate == "photos":
        result = check_photo_input(args.dir, jpg_count=args.count)
    elif gate == "raw_masks":
        result = check_raw_sam_masks(
            args.masks, mask_set=args.mask_set, expected_count=args.expected,
            masks_json=args.masks_json,
        )
    elif gate == "undistorted_masks":
        result = check_undistorted_masks(
            args.masks, images_dir=args.images, expected_count=args.expected,
        )
    elif gate == "sfm":
        result = check_sfm_gate(
            registered=args.registered, total=args.total,
            verified_pairs=args.verified_pairs, points3d=args.points3d,
            turntable_log=args.turntable_log, board_rc=args.board_rc,
            has_board=bool(args.has_board), allow_bent=bool(args.allow_bent),
            collapsed=args.collapsed, bent=args.bent,
            board_mismatch=args.board_mismatch,
        )
    elif gate == "refined_mesh":
        result = check_refined_mesh(args.path)
    elif gate == "metric_scale":
        result = check_metric_scale(args.path)
    elif gate == "texture":
        result = check_texture_output(args.obj, mtl=args.mtl, atlas=args.atlas)
    elif gate == "split":
        result = check_split_output(
            args.sherds, parent_scale_json=args.parent_scale,
        )
    else:
        result = check_patch_result(
            args.exit_code, rolled_back=args.rolled_back,
            non_watertight=args.non_watertight,
            non_manifold_edges=args.non_manifold_edges,
            duplicate_faces=args.duplicate_faces,
        )
    print(json.dumps(result.to_dict(), indent=2))
    if result.status == FAIL:
        return 1
    if result.messages:
        print("; ".join(result.messages), file=sys.stderr)
    return 0


__all__ = [
    "PASS", "WARN", "FAIL", "HARD_STOP", "GateResult",
    "check_inode_quota", "check_photo_input", "check_raw_sam_masks",
    "check_undistorted_masks", "check_sfm_gate", "check_refined_mesh",
    "check_metric_scale", "check_repo_and_tools", "check_texture_output",
    "check_split_output", "check_patch_result", "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
