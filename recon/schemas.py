"""Shared Pydantic schema_version "1.0" contract and atomic JSON writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"


class GitProvenance(BaseModel):
    photogrammetry_commit: str = ""
    milo_commit: str = ""
    seasonal_plates_rev: str | None = None


class TicketRef(BaseModel):
    spartan_ticket: str = ""
    capture_ticket: str = ""


class RunPaths(BaseModel):
    run_dir: str = ""
    work_dir: str = ""
    images_dir: str = ""
    records_dir: str = ""
    renders_dir: str = ""
    sherds_dir: str = ""


class RunOptions(BaseModel):
    plate: Literal["auto", "blue", "gray", "board"] = "auto"
    with_milo: bool = False
    with_colmap_mesh: bool = False
    unmasked: bool = False
    epipolar_error: float = 4
    allow_bent: bool = False
    from_stage: str = "masks"


class StageState(BaseModel):
    job_id: str | None = None
    state: str = "PENDING"
    exit_code: str | int | None = None
    started_utc: str | None = None
    finished_utc: str | None = None
    elapsed_s: float | int | None = None
    gate_status: Literal["PASS", "WARN", "NEEDS_EYE", "FAIL"] = "PASS"
    gate_messages: list[str] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)


class ScaleProvenance(BaseModel):
    mode: Literal["blue", "gray", "board"] = "blue"
    accepted: bool = False
    mm_per_unit: float | None = None
    source: str = ""
    caveat: str | None = None
    disagreement_pct: float | None = None
    sparse_rejected_pct: float | None = None
    sidecar_path: str | None = None


class DefectSummary(BaseModel):
    patch_exit_code: int = 0
    n_components: int = 0
    n_sherds: int = 0
    n_plate_components: int = 0
    total_kept: int = 0
    total_repaired: int = 0
    total_failed: int = 0
    total_rolled_back: int = 0
    total_skipped_magenta: int = 0
    n_non_watertight_sherds: int = 0
    n_duplicate_face_sherds: int = 0


class RunSummary(BaseModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    run_id: str
    capture: str
    tag: str = "default"
    created_utc: str = ""
    updated_utc: str = ""
    overall_status: Literal[
        "PASS", "RUNNING", "PENDING", "WARN", "NEEDS_EYE", "FAILED", "CANCELLED"
    ] = "PENDING"
    git: GitProvenance = Field(default_factory=GitProvenance)
    ticket: TicketRef = Field(default_factory=TicketRef)
    paths: RunPaths = Field(default_factory=RunPaths)
    options: RunOptions = Field(default_factory=RunOptions)
    stages: dict[str, StageState] = Field(default_factory=dict)
    scale: ScaleProvenance | None = None
    defects: DefectSummary = Field(default_factory=DefectSummary)


class PatchQuality(BaseModel):
    interior_vertices: int = 0
    chord_vertices: int = 0
    new_edge_med_mm: float = 0.0
    new_edge_p90_mm: float = 0.0
    new_edge_max_mm: float = 0.0
    fold120_chord: int = 0
    fold120_away: int = 0
    dihedral_p90_chord_deg: float = 0.0
    dihedral_p90_away_deg: float = 0.0


class SherdRenders(BaseModel):
    overview: str | None = None
    kept_closeups: list[str] = Field(default_factory=list)
    skipped_closeups: list[str] = Field(default_factory=list)
    dark_luma_closeups: list[str] = Field(default_factory=list)


class SherdQA(BaseModel):
    sherd_id: str
    stem: str = ""
    is_plate_guess: bool = False
    role_guess: Literal["SHERD", "PLATE"] = "SHERD"
    badge: Literal["PASS", "WARN", "NEEDS_EYE", "FAIL"] = "PASS"
    badge_reasons: list[str] = Field(default_factory=list)
    before_ply: str | None = None
    patched_ply: str | None = None
    textured_obj: str | None = None
    textured_mtl: str | None = None
    textured_atlas: str | None = None
    scale_json: str | None = None
    patch_json: str | None = None
    vertices_before: int = 0
    faces_before: int = 0
    vertices_after: int = 0
    faces_after: int = 0
    watertight_before: bool = False
    watertight_after: bool = False
    non_manifold_edges: int = 0
    duplicate_faces: int = 0
    extent_mm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    seed_mode: str = "texture_magenta"
    mag_faces: int = 0
    n_kept_defects: int = 0
    n_repaired: int = 0
    n_failed: int = 0
    n_rolled_back: int = 0
    patch_quality: PatchQuality = Field(default_factory=PatchQuality)
    renders: SherdRenders = Field(default_factory=SherdRenders)


class SceneRenders(BaseModel):
    camera_ring: str | None = None
    sam3_overlays: str | None = None
    plate_fit: list[str] = Field(default_factory=list)
    scene_photo_overview: str | None = None
    textured_overview: str | None = None


class QAManifest(BaseModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    run_id: str
    capture: str = ""
    overall_badge: Literal["PASS", "WARN", "NEEDS_EYE", "FAIL"] = "PASS"
    scene_renders: SceneRenders = Field(default_factory=SceneRenders)
    sherds: list[SherdQA] = Field(default_factory=list)
    visual_qa_bundle: Any | None = None


class QAReview(BaseModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    run_id: str
    verdict: Literal["accept", "needs-rerun", "reject"] | None = None
    human_note: str = ""
    sherd_notes: dict[str, str] = Field(default_factory=dict)
    role_overrides: dict[str, str] = Field(default_factory=dict)
    updated_utc: str = ""
    synced_to_index_utc: str | None = None


class DoctorCheck(BaseModel):
    name: str
    status: Literal["PASS", "WARN", "FAIL"] = "PASS"
    detail: str = ""
    path: str | None = None
    value: str | float | int | None = None

    @property
    def message(self) -> str:
        return self.detail


class DoctorReport(BaseModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    checked_utc: str = ""
    overall_status: Literal["PASS", "WARN", "FAIL"] = "PASS"
    ssh_ok: bool = False
    checks: list[DoctorCheck] = Field(default_factory=list)
    rate_limited: bool = False
    retry_after_s: float | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.overall_status != "FAIL"

    @property
    def exit_code(self) -> int:
        return 0 if self.overall_status != "FAIL" else 1


class CaptureInfo(BaseModel):
    capture: str
    photo_count: int = 0
    plate_guess: Literal["blue", "gray", "auto", "unknown", "board"] = "auto"
    previous_runs: list[str] = Field(default_factory=list)
    date: str | None = None
    tree: str | None = None
    path: str | None = None


class CapturesReport(BaseModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    generated_utc: str = ""
    source: Literal["ssh", "cache", "error"] = "ssh"
    cached: bool = False
    captures: list[CaptureInfo] = Field(default_factory=list)
    rate_limited: bool = False
    retry_after_s: float | None = None
    error: str | None = None


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_write_json(path: str | os.PathLike[str], data: Any) -> Path:
    """Write JSON atomically: temp file in same directory, flush, fsync, os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_jsonable(data), indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


class StagePlan(BaseModel):
    """One Slurm stage in a run/resume plan."""

    name: str
    job_key: str = ""
    script: str = ""
    resource: str = ""
    mem: str = ""
    time: str = ""
    partition: str = ""
    cpus: int = 8
    gpus: int = 0
    depends_on: list[str] = Field(default_factory=list)
    description: str = ""


class RunPlan(BaseModel):
    """Dry-run plan / submit contract for recon run and recon resume."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    kind: Literal["run", "resume"] = "run"
    dry_run: bool = True
    run_id: str = ""
    capture: str = ""
    tag: str = "default"
    plate: str = "auto"
    plate_mode: str = "auto"
    from_stage: str = "masks"
    created_utc: str = ""
    command: str = ""
    new_run_command: str = ""
    new_run_sh: str = ""
    new_run_args: list[str] = Field(default_factory=list)
    submit_script: str = ""
    new_run_script: str = ""
    scripts: dict[str, str] = Field(default_factory=dict)
    stage_scripts: dict[str, str] = Field(default_factory=dict)
    stages: list[StagePlan] = Field(default_factory=list)
    stage_map: dict[str, StagePlan] = Field(default_factory=dict)
    slurm_chain: list[dict[str, Any]] = Field(default_factory=list)
    slurm: list[dict[str, Any]] = Field(default_factory=list)
    resources: dict[str, Any] = Field(default_factory=dict)
    resource_table: dict[str, Any] = Field(default_factory=dict)
    inode_quota: dict[str, Any] = Field(default_factory=dict)
    inode_quota_pct: float | None = None
    ticket: TicketRef = Field(default_factory=TicketRef)
    spartan_ticket: str = ""
    capture_ticket: str = ""
    options: RunOptions = Field(default_factory=RunOptions)
    run_summary: RunSummary | None = None
    archive_dir: str | None = None
    script_dir: str = ""
    notes: list[str] = Field(default_factory=list)


# Field-compatible aliases used by earlier notes.
GitInfo = GitProvenance
TicketInfo = TicketRef
PathsInfo = RunPaths
OptionsInfo = RunOptions

__all__ = [
    "SCHEMA_VERSION",
    "GitProvenance", "GitInfo", "TicketRef", "TicketInfo", "RunPaths", "PathsInfo",
    "RunOptions", "OptionsInfo", "StageState", "ScaleProvenance", "DefectSummary",
    "RunSummary", "StagePlan", "RunPlan", "PatchQuality", "SherdRenders", "SherdQA", "SceneRenders",
    "QAManifest", "QAReview", "DoctorCheck", "DoctorReport", "CaptureInfo",
    "CapturesReport", "atomic_write_json",
]
