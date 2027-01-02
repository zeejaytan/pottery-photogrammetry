"""Consolidated Spartan-side post-processing runner (Ticket 10).

Runs the promoted CPU OpenMVS InterfaceCOLMAP + TextureMesh pair, UV/MTL-preserving
metric scaling, split_sherds.py, patch_clamp_holes.py, plate classification, QA renders,
atomic qa_manifest.json / run_summary.json writes and verified OpenMVS depth-map cleanup.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import config, gates
from .schemas import (
    DefectSummary,
    PatchQuality,
    QAManifest,
    RunPaths,
    RunSummary,
    ScaleProvenance,
    SceneRenders,
    SherdQA,
    SherdRenders,
    StageState,
    atomic_write_json,
)

if str(config.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(config.REPO_ROOT))

OPENMVS_CPU_BIN_DIR = config.OPENMVS_CPU_BIN_DIR
INTERFACE_COLMAP = config.OPENMVS_CPU_INTERFACE_COLMAP
TEXTURE_MESH = config.OPENMVS_CPU_TEXTURE_MESH
SPLIT_SHERDS_SCRIPT = str(config.REPO_ROOT / "pipeline" / "bin" / "split_sherds.py")
PATCH_CLAMP_HOLES_SCRIPT = str(config.REPO_ROOT / "pipeline" / "bin" / "patch_clamp_holes.py")
DEFAULT_PIPELINE_CONFIG = str(config.REPO_ROOT / "pipeline" / "config" / "pipeline_config.yaml")

# The seven locked TextureMesh flags from Ticket 03 / the v1 spec.
LOCKED_TEXTURE_FLAGS = [
    "--empty-color", "16711935",
    "--ignore-mask-label", "0",
    "--global-seam-leveling", "0",
    "--local-seam-leveling", "0",
    "--decimate", "1",
    "--close-holes", "0",
    "--max-threads", "8",
]

# Clean per-sherd TextureMesh flags. OpenMVS 2.4.0 --global-seam-leveling 1 /
# --local-seam-leveling 1 explodes to black/white/neon confetti on masked turntable
# scenes with --empty-color 16711935; keeping both at 0 matches the crisp photographic
# 8192x8192 clay atlas while preserving magenta sentinel masking for per-chart inpainting.
CLEAN_TEXTURE_FLAGS = [
    "--empty-color", "16711935",
    "--ignore-mask-label", "0",
    "--global-seam-leveling", "0",
    "--local-seam-leveling", "0",
    "--cost-smoothness-ratio", "0.02",
    "--virtual-face-images", "3",
    "--decimate", "1",
    "--close-holes", "0",
    "--max-texture-size", "8192",
    "--max-threads", "8",
]

SPLIT_LOCKED_FLAGS = ["--no-bridge-break", "--min-faces", "5000", "--max-elongation", "25.0"]
STAGE_ORDER = ("texture", "split", "patch", "retexture", "qa")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_yaml(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    if not path:
        return {}
    import yaml  # noqa: PLC0415

    p = Path(path)
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise RuntimeError(f"cannot read config {p}: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"cannot parse config {p}: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError(f"config {p} is not a YAML mapping")
    return doc


def _nested_get(cfg: dict[str, Any], *keys: str) -> Any:
    node: Any = cfg
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _tool_from_config(cfg: dict[str, Any], names: Sequence[str]) -> str | None:
    for dotted in ("environment", "paths", "tools", "openmvs"):
        section = cfg.get(dotted)
        if not isinstance(section, dict):
            continue
        for name in names:
            value = section.get(name)
            if isinstance(value, str) and value.strip():
                return value
    for name in names:
        value = cfg.get(name)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _resolve_tool(
    kind: str,
    cfg: dict[str, Any],
    *explicit: str | None,
) -> str:
    """Resolve a binary/script path: CLI -> env -> config -> module global -> default."""
    defaults = {
        "interface_colmap": lambda: INTERFACE_COLMAP,
        "texture_mesh": lambda: TEXTURE_MESH,
        "split_sherds": lambda: SPLIT_SHERDS_SCRIPT,
        "patch_clamp_holes": lambda: PATCH_CLAMP_HOLES_SCRIPT,
    }
    env_names = {
        "interface_colmap": ("RECON_INTERFACE_COLMAP",),
        "texture_mesh": ("RECON_TEXTURE_MESH",),
        "split_sherds": ("RECON_SPLIT_SHERDS",),
        "patch_clamp_holes": ("RECON_PATCH_CLAMP_HOLES",),
    }
    for value in explicit:
        if value:
            return str(value)
    for env_name in env_names[kind]:
        value = os.environ.get(env_name)
        if value:
            return value
    # A configured CPU bin directory wins for the two OpenMVS binaries.
    if kind in ("interface_colmap", "texture_mesh"):
        bin_dir = os.environ.get("RECON_OPENMVS_CPU_BIN_DIR") or _tool_from_config(
            cfg, ("openmvs_cpu_bin_dir", "openmvs_cpu_bin", "openmvs_cpu_dir"),
        )
        if bin_dir:
            name = "InterfaceCOLMAP" if kind == "interface_colmap" else "TextureMesh"
            return str(Path(bin_dir) / name)
    cfg_value = _tool_from_config(cfg, (kind,))
    if cfg_value:
        return cfg_value
    return str(defaults[kind]())


def resolve_tools(cfg: dict[str, Any], args: argparse.Namespace | None = None) -> dict[str, str]:
    return {
        "interface_colmap": _resolve_tool(
            "interface_colmap", cfg, getattr(args, "interface_colmap", None) if args else None
        ),
        "texture_mesh": _resolve_tool(
            "texture_mesh", cfg, getattr(args, "texture_mesh", None) if args else None
        ),
        "split_sherds": _resolve_tool(
            "split_sherds", cfg, getattr(args, "split_sherds", None) if args else None
        ),
        "patch_clamp_holes": _resolve_tool(
            "patch_clamp_holes", cfg, getattr(args, "patch_clamp_holes", None) if args else None
        ),
    }


def remove_depth_maps_enabled(cfg: dict[str, Any], explicit_config: bool = False) -> bool:
    """Honor openmvs.cleanup.remove_depth_maps; default enabled when key is absent."""
    value = _nested_get(cfg, "openmvs", "cleanup", "remove_depth_maps")
    if value is None:
        value = _nested_get(cfg, "cleanup", "remove_depth_maps")
    if value is None:
        value = cfg.get("remove_depth_maps")
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value)


# --------------------------------------------------------------------------- scale sidecar
def scale_sidecar_path(run_dir: str | os.PathLike[str]) -> Path:
    return Path(run_dir) / "work" / "mesh_mm" / "scene_refined_mesh_mm.scale.json"


def validate_metric_scale(run_dir: str | os.PathLike[str]) -> tuple[bool, float | None, dict[str, Any] | None, list[str]]:
    """Validate the metric scale sidecar; missing/corrupt/refused/invalid is a hard stop."""
    path = scale_sidecar_path(run_dir)
    messages: list[str] = []
    gate = gates.check_metric_scale(path)
    if gate.status == gates.FAIL:
        messages.extend(gate.messages)
    doc: dict[str, Any] | None = None
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            messages.append(f"scale sidecar unreadable: {path} ({exc})")
            loaded = None
        if isinstance(loaded, dict):
            doc = loaded
        elif loaded is not None:
            messages.append(f"scale sidecar {path} is not a JSON object")
    if not path.is_file():
        messages.append(f"scale sidecar missing: {path}")
    if doc is not None:
        if doc.get("accepted") is False:
            messages.append("scale sidecar says accepted=false (refused)")
        if doc.get("refused") is True or doc.get("rejected") is True:
            messages.append("scale sidecar records a refusal")
        factor = doc.get("mm_per_unit")
        if factor is None:
            messages.append("scale sidecar has no mm_per_unit factor")
        else:
            try:
                value = float(factor)
            except (TypeError, ValueError):
                messages.append(f"scale sidecar mm_per_unit={factor!r} is not numeric")
            else:
                if not math.isfinite(value) or value <= 0:
                    messages.append(f"scale sidecar mm_per_unit={factor!r} is not finite/positive")
    # De-duplicate while preserving order.
    clean: list[str] = []
    for item in messages:
        if item not in clean:
            clean.append(item)
    ok = not clean and gate.status != gates.FAIL and doc is not None
    factor = None
    if ok and doc is not None:
        factor = float(doc["mm_per_unit"])
    return ok, factor, doc, clean


def patch_mm_per_unit(doc: dict[str, Any], factor: float) -> float:
    """Millimetres per split-mesh coordinate unit.

    Splits are produced from work/mesh_mm, which is already millimetres. When the
    sidecar explicitly declares millimetre units, the mesh coordinate factor is 1.0;
    otherwise the sidecar factor is used.
    """
    units = str(doc.get("units", "")).strip().lower() if doc else ""
    if units in ("millimetres", "millimeters", "mm"):
        return 1.0
    return float(factor)


# --------------------------------------------------------------------------- OBJ scaling
def scale_obj_preserve(src_obj: str | os.PathLike[str], dst_obj: str | os.PathLike[str], mm_per_unit: float) -> dict[str, Any]:
    """Scale OBJ v positions into mm, preserving vt/vn/mtllib/usemtl/f lines."""
    src = Path(src_obj)
    dst = Path(dst_obj)
    factor = float(mm_per_unit)
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"mm_per_unit must be finite and positive, got {mm_per_unit!r}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    vertices = 0
    faces = 0
    out_lines: list[str] = []
    with src.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            stripped = raw.lstrip()
            if stripped.startswith("v "):
                parts = raw.split()
                if len(parts) >= 4:
                    try:
                        x, y, z = (float(parts[1]) * factor, float(parts[2]) * factor, float(parts[3]) * factor)
                    except ValueError:
                        out_lines.append(raw)
                        continue
                    rest = parts[4:]
                    # Preserve optional vertex colours / w beyond xyz if present.
                    lead = raw[: len(raw) - len(raw.lstrip())]
                    tokens = ["v", f"{x:.9g}", f"{y:.9g}", f"{z:.9g}", *rest]
                    out_lines.append(lead + " ".join(tokens) + "\n")
                    vertices += 1
                    continue
            elif stripped.startswith("f "):
                faces += 1
            out_lines.append(raw if raw.endswith("\n") else raw + "\n")
    tmp = dst.with_name(dst.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(out_lines)
    os.replace(tmp, dst)
    return {"src": str(src), "dst": str(dst), "mm_per_unit": factor, "vertices": vertices, "faces": faces}


# --------------------------------------------------------------------------- UV / atlas sampling
def uv_pixel_index(width: int, height: int, u: float, v: float) -> tuple[int, int]:
    """OpenMVS W/H UV pixel indexing (commit 7de3fe1), clamped at the edges."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"atlas dimensions must be positive, got {width}x{height}")
    uf = float(u)
    vf = float(v)
    if not math.isfinite(uf):
        uf = 0.0
    if not math.isfinite(vf):
        vf = 0.0
    xs = int(round(uf * w))
    ys = int(round((1.0 - vf) * h))
    xs = min(max(xs, 0), w - 1)
    ys = min(max(ys, 0), h - 1)
    return xs, ys


def sample_atlas_pixel(atlas: Any, u: float, v: float) -> tuple[float, float, float]:
    """Return BGR at UV (u, v); atlas may be a path, PIL image or HxWx3 RGB/BGR array."""
    import numpy as np  # noqa: PLC0415

    if isinstance(atlas, (str, os.PathLike)):
        from PIL import Image  # noqa: PLC0415

        with Image.open(atlas) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float64)
        rgb = arr
    elif hasattr(atlas, "convert"):
        rgb = np.asarray(atlas.convert("RGB"), dtype=np.float64)
    else:
        arr = np.asarray(atlas)
        if arr.ndim == 2:
            rgb = np.stack([arr, arr, arr], axis=-1).astype(np.float64)
        else:
            # Treat caller-provided arrays as RGB (the PIL convention).
            rgb = arr[..., :3].astype(np.float64)
    h, w = rgb.shape[:2]
    x, y = uv_pixel_index(w, h, u, v)
    r, g, b = rgb[y, x]
    return float(b), float(g), float(r)


def _parse_textured_obj(obj_path: Path) -> dict[str, Any]:
    import numpy as np  # noqa: PLC0415

    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[list[int]] = []
    face_uvs: list[list[int]] = []
    mtllibs: list[str] = []
    with obj_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "vt" and len(parts) >= 3:
                uvs.append((float(parts[1]), float(parts[2])))
            elif tag == "mtllib" and len(parts) >= 2:
                mtllibs.append(line.split(None, 1)[1].strip())
            elif tag == "f" and len(parts) >= 4:
                nv_now, nt_now = len(verts), len(uvs)
                corners: list[tuple[int, int]] = []
                for tok in parts[1:]:
                    seg = tok.split("/")
                    vi = int(seg[0]) if seg[0] else 0
                    vti = int(seg[1]) if len(seg) > 1 and seg[1] else 0
                    v_idx = vi - 1 if vi > 0 else (nv_now + vi if vi < 0 else -1)
                    vt_idx = vti - 1 if vti > 0 else (nt_now + vti if vti < 0 else -1)
                    corners.append((v_idx, vt_idx))
                for k in range(1, len(corners) - 1):
                    tri = (corners[0], corners[k], corners[k + 1])
                    faces.append([int(tri[0][0]), int(tri[1][0]), int(tri[2][0])])
                    face_uvs.append([int(tri[0][1]), int(tri[1][1]), int(tri[2][1])])
    return {
        "V": np.asarray(verts, dtype=np.float64).reshape((-1, 3)),
        "VT": np.asarray(uvs, dtype=np.float64).reshape((-1, 2)),
        "F": np.asarray(faces, dtype=np.int64).reshape((-1, 3)),
        "FT": np.asarray(face_uvs, dtype=np.int64).reshape((-1, 3)),
        "mtllibs": mtllibs,
    }


def find_mtl_and_atlas(obj_path: str | os.PathLike[str]) -> tuple[Path | None, Path | None]:
    """Locate the MTL referenced by an OBJ and the atlas via map_Kd, with fallbacks."""
    obj = Path(obj_path)
    parent = obj.parent
    mtl: Path | None = None
    mtllibs: list[str] = []
    try:
        with obj.open("r", encoding="utf-8", errors="ignore") as fh:
            for raw in fh:
                if raw.startswith("mtllib "):
                    mtllibs.append(raw.split(None, 1)[1].strip())
    except OSError:
        pass
    for name in mtllibs:
        candidate = Path(name)
        if not candidate.is_absolute():
            candidate = parent / candidate
        if candidate.is_file():
            mtl = candidate
            break
    if mtl is None:
        default = obj.with_suffix(".mtl")
        if default.is_file():
            mtl = default
    atlas: Path | None = None
    if mtl is not None:
        try:
            for raw in mtl.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = raw.strip()
                if stripped.startswith("map_Kd") or stripped.startswith("map_kd"):
                    name = stripped.split(None, 1)[1].strip() if len(stripped.split(None, 1)) > 1 else ""
                    if name:
                        cand = Path(name.strip("'\""))
                        if not cand.is_absolute():
                            cand = mtl.parent / cand
                        if cand.is_file():
                            atlas = cand
                            break
        except OSError:
            pass
    if atlas is None:
        candidates = (sorted(parent.glob("*map_Kd*.jpg")) + sorted(parent.glob("*map_Kd*.png"))
                      + sorted(parent.glob("*.jpg")) + sorted(parent.glob("*.png")))
        if candidates:
            atlas = candidates[0]
    return mtl, atlas


def compute_component_texture_stats(
    textured_obj: str | os.PathLike[str],
    meshes: dict[str, dict[str, Any]],
    atlas_path: str | os.PathLike[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Sample atlas colours per component using OpenMVS W/H UV indexing."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    obj_path = Path(textured_obj)
    _, atlas = find_mtl_and_atlas(obj_path)
    if atlas_path is not None:
        atlas = Path(atlas_path)
    out: dict[str, dict[str, Any]] = {
        stem: {"mean_bgr": [0.0, 0.0, 0.0], "mag_faces": 0, "dark_luma_faces": 0}
        for stem in meshes
    }
    if atlas is None or not atlas.is_file():
        return out
    parsed = _parse_textured_obj(obj_path)
    V = parsed["V"]
    F = parsed["F"]
    FT = parsed["FT"]
    VT = parsed["VT"]
    if len(V) == 0 or len(F) == 0:
        return out
    with Image.open(atlas) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float64)
    H, W = rgb.shape[:2]
    # Map OBJ vertex coordinates onto split components.
    coord_to_comp: dict[tuple[float, float, float], str] = {}
    for stem, stats in meshes.items():
        verts = stats.get("V")
        if verts is None or len(verts) == 0:
            continue
        for row in np.asarray(verts, dtype=np.float64):
            key = (round(float(row[0]), 2), round(float(row[1]), 2), round(float(row[2]), 2))
            coord_to_comp.setdefault(key, stem)
    obj_comp = np.empty(len(V), dtype=object)
    for i, row in enumerate(V):
        key = (round(float(row[0]), 2), round(float(row[1]), 2), round(float(row[2]), 2))
        obj_comp[i] = coord_to_comp.get(key)
    valid_uv = (FT >= 0).all(axis=1) & (FT < len(VT)).all(axis=1) if len(FT) else np.zeros(0, dtype=bool)
    if not np.any(valid_uv):
        return out
    valid_idx = np.nonzero(valid_uv)[0]
    face_uv = VT[FT[valid_idx]]
    cu = face_uv[:, :, 0].mean(axis=1)
    cv = face_uv[:, :, 1].mean(axis=1)
    xs = np.clip(np.round(cu * W).astype(np.int64), 0, W - 1)
    ys = np.clip(np.round((1.0 - cv) * H).astype(np.int64), 0, H - 1)
    px = rgb[ys, xs]  # RGB float
    bgr = px[:, ::-1]
    luma = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
    is_mag = (bgr[:, 0] > 180.0) & (bgr[:, 2] > 180.0) & (bgr[:, 1] < 80.0)
    matched: set[str] = set()
    faces = F[valid_idx]
    all_use = bgr[~is_mag] if np.any(~is_mag) else bgr
    global_mean = all_use.mean(axis=0) if len(all_use) else np.zeros(3)
    global_dark = int((luma[~is_mag] < 25.0).sum()) if np.any(~is_mag) else 0
    for stem in meshes:
        if len(faces) == 0:
            continue
        comps = obj_comp[faces]
        mask = np.array([(c[0] == stem and c[1] == stem and c[2] == stem) for c in comps], dtype=bool)
        if not np.any(mask):
            continue
        matched.add(stem)
        sel_bgr = bgr[mask]
        not_mag = ~is_mag[mask]
        use = sel_bgr[not_mag] if np.any(not_mag) else sel_bgr
        mean = use.mean(axis=0) if len(use) else np.zeros(3)
        out[stem] = {
            "mean_bgr": [float(mean[0]), float(mean[1]), float(mean[2])],
            "mag_faces": int(is_mag[mask].sum()),
            "dark_luma_faces": int((luma[mask] < 25.0).sum()),
        }
    # Coordinate matching can fail after a mesh-format rewrite. Fall back to the
    # atlas-wide average colour so a grey plate still reaches the classifier.
    for stem in meshes:
        if stem not in matched:
            out[stem]["mean_bgr"] = [float(global_mean[0]), float(global_mean[1]), float(global_mean[2])]
            out[stem]["dark_luma_faces"] = int(global_dark)
    return out


def classify_component(mean_bgr: Sequence[float], extent_mm: Sequence[float], watertight: bool) -> dict[str, Any]:
    """Call the shared pipeline plate classifier (blue 2025 and grey 2026 plates)."""
    from pipeline.lib.plate_classify import is_plate_guess as _is_plate_guess  # noqa: PLC0415

    return _is_plate_guess(mean_bgr, extent_mm, watertight)


is_plate_guess = classify_component


# --------------------------------------------------------------------------- mesh analysis
def _mesh_arrays(path: str | os.PathLike[str]) -> tuple[Any, Any]:
    import numpy as np  # noqa: PLC0415

    p = Path(path)
    try:
        import trimesh  # noqa: PLC0415

        mesh = trimesh.load(str(p), process=False, force="mesh")
        if isinstance(mesh, trimesh.Scene):
            geoms = list(mesh.geometry.values())
            mesh = geoms[0] if geoms else None
        if mesh is None:
            raise ValueError("empty mesh")
        V = np.asarray(mesh.vertices, dtype=np.float64).reshape((-1, 3))
        F = np.asarray(mesh.faces, dtype=np.int64).reshape((-1, 3))
        return V, F
    except Exception:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)


def mesh_stats(path: str | os.PathLike[str]) -> dict[str, Any]:
    import numpy as np  # noqa: PLC0415

    V, F = _mesh_arrays(path)
    stats: dict[str, Any] = {
        "V": V,
        "F": F,
        "vertices": int(len(V)),
        "faces": int(len(F)),
        "watertight": False,
        "non_manifold_edges": 0,
        "duplicate_faces": 0,
        "extent_mm": [0.0, 0.0, 0.0],
    }
    if len(V) == 0 and len(F) == 0:
        return stats
    if len(V):
        stats["extent_mm"] = [float(x) for x in (V.max(axis=0) - V.min(axis=0))]
    if len(F):
        sorted_faces = np.sort(F, axis=1)
        unique_faces = np.unique(sorted_faces, axis=0)
        stats["duplicate_faces"] = int(len(F) - len(unique_faces))
        edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
        edges = np.sort(edges, axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        stats["non_manifold_edges"] = int(np.sum(counts > 2))
        stats["boundary_edges"] = int(np.sum(counts == 1))
        stats["watertight"] = bool(len(counts) > 0 and np.all(counts == 2))
    return stats


def patch_quality_metrics(
    patched_ply: str | os.PathLike[str] | None,
    vertices_before: int,
    patch_record: dict[str, Any] | None = None,
) -> PatchQuality:
    import numpy as np  # noqa: PLC0415

    if not patched_ply or not Path(patched_ply).is_file():
        return PatchQuality()
    V, F = _mesh_arrays(patched_ply)
    quality = PatchQuality()
    if len(V) == 0:
        return quality
    new_mask = np.arange(len(V)) >= int(vertices_before)
    n_new = int(new_mask.sum())
    if n_new == 0 or len(F) == 0:
        quality.interior_vertices = 0
        return quality
    quality.interior_vertices = n_new
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    touch_new = new_mask[edges[:, 0]] | new_mask[edges[:, 1]]
    if np.any(touch_new):
        e = edges[touch_new]
        lengths = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
        if len(lengths):
            quality.new_edge_med_mm = float(np.median(lengths))
            quality.new_edge_p90_mm = float(np.percentile(lengths, 90))
            quality.new_edge_max_mm = float(np.max(lengths))
    # Fold angles around newly added vertices (chord vs away is approximated by
    # marking vertices that only touch boundary-adjacent new faces as chord).
    tri = V[F]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(normals, axis=1)
    ok = norm > 1e-12
    normals[ok] /= norm[ok, None]
    vertex_faces: dict[int, list[int]] = {}
    for fi, face in enumerate(F):
        if not ok[fi]:
            continue
        for vi in face:
            if new_mask[int(vi)]:
                vertex_faces.setdefault(int(vi), []).append(fi)
    fold_angles: list[float] = []
    for faces in vertex_faces.values():
        if len(faces) < 2:
            continue
        ns = normals[faces]
        dots = np.clip(ns @ ns.T, -1.0, 1.0)
        angles = np.degrees(np.arccos(dots))
        np.fill_diagonal(angles, 0.0)
        fold_angles.append(float(angles.max()))
    if fold_angles:
        quality.fold120_away = int(sum(1 for a in fold_angles if a > 120.0))
        quality.dihedral_p90_away_deg = float(np.percentile(fold_angles, 90))
    return quality


# --------------------------------------------------------------------------- clean per-sherd texturing
def _sherd_stem_from_patched(path: Path) -> str:
    stem = path.stem
    return stem[:-8] if stem.endswith("_patched") else stem


def _write_combined_unscaled_ply(
    patched_files: Sequence[Path],
    scale_factor: float,
    dst_ply: Path,
) -> tuple[Any, list[tuple[str, int, int]]]:
    """Combine patched mm PLYs (incl. plate for occlusion) into one unscaled OpenMVS PLY."""
    import numpy as np  # noqa: PLC0415

    inv = 1.0 / float(scale_factor)
    v_parts: list[Any] = []
    f_parts: list[Any] = []
    comp_ranges: list[tuple[str, int, int]] = []
    v_offset = 0
    for p in patched_files:
        V, F = _mesh_arrays(p)
        if len(V) == 0 or len(F) == 0:
            continue
        v_f32 = (np.asarray(V, dtype=np.float64) * inv).astype("<f4")
        f_i32 = (np.asarray(F, dtype=np.int64) + v_offset).astype("<i4")
        stem = _sherd_stem_from_patched(p)
        v_parts.append(v_f32)
        f_parts.append(f_i32)
        comp_ranges.append((stem, v_offset, v_offset + len(v_f32)))
        v_offset += len(v_f32)
    if not v_parts:
        raise RuntimeError("no non-empty patched PLYs available for retexture")
    V_all = np.vstack(v_parts)
    F_all = np.vstack(f_parts)
    dst_ply.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(V_all)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        f"element face {len(F_all)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    face_rec = np.empty(
        len(F_all),
        dtype=[("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")],
    )
    face_rec["n"] = 3
    face_rec["i0"] = F_all[:, 0]
    face_rec["i1"] = F_all[:, 1]
    face_rec["i2"] = F_all[:, 2]
    tmp = dst_ply.with_name(dst_ply.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(header)
        fh.write(V_all.astype("<f4", copy=False).tobytes())
        fh.write(face_rec.tobytes())
    os.replace(tmp, dst_ply)
    return V_all, comp_ranges


def _parse_mtl_materials(mtl_path: Path) -> dict[str, Path]:
    """Parse all newmtl -> map_Kd atlas paths from an MTL file."""
    mats: dict[str, Path] = {}
    if not mtl_path.is_file():
        return mats
    current: str | None = None
    for raw in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        low = stripped.lower()
        if low.startswith("newmtl "):
            current = stripped.split(None, 1)[1].strip()
        elif (low.startswith("map_kd ") or low.startswith("map_kd\t")) and current:
            name = stripped.split(None, 1)[1].strip().strip("'\"")
            cand = Path(name)
            if not cand.is_absolute():
                cand = mtl_path.parent / cand
            mats[current] = cand
    return mats


def _parse_textured_obj_with_materials(obj_path: Path) -> dict[str, Any]:
    """Parse OBJ vertices, UVs, triangles and per-triangle material name."""
    import numpy as np  # noqa: PLC0415

    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []
    face_uvs: list[tuple[int, int, int]] = []
    face_mats: list[str] = []
    mtllibs: list[str] = []
    cur_mat = "material_0"
    with obj_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "vt" and len(parts) >= 3:
                uvs.append((float(parts[1]), float(parts[2])))
            elif tag == "mtllib" and len(parts) >= 2:
                mtllibs.append(line.split(None, 1)[1].strip())
            elif tag == "usemtl" and len(parts) >= 2:
                cur_mat = parts[1].strip()
            elif tag == "f" and len(parts) >= 4:
                nv_now, nt_now = len(verts), len(uvs)
                corners: list[tuple[int, int]] = []
                for tok in parts[1:]:
                    seg = tok.split("/")
                    vi = int(seg[0]) if seg[0] else 0
                    vti = int(seg[1]) if len(seg) > 1 and seg[1] else 0
                    v_idx = vi - 1 if vi > 0 else (nv_now + vi if vi < 0 else -1)
                    vt_idx = vti - 1 if vti > 0 else (nt_now + vti if vti < 0 else -1)
                    corners.append((v_idx, vt_idx))
                for k in range(1, len(corners) - 1):
                    a, b, c = corners[0], corners[k], corners[k + 1]
                    faces.append((a[0], b[0], c[0]))
                    face_uvs.append((a[1], b[1], c[1]))
                    face_mats.append(cur_mat)
    return {
        "V": np.asarray(verts, dtype=np.float64).reshape((-1, 3)),
        "VT": np.asarray(uvs, dtype=np.float64).reshape((-1, 2)),
        "F": np.asarray(faces, dtype=np.int64).reshape((-1, 3)),
        "FT": np.asarray(face_uvs, dtype=np.int64).reshape((-1, 3)),
        "FM": face_mats,
        "mtllibs": mtllibs,
    }


def _magenta_mask_rgb(rgb: Any) -> Any:
    return (rgb[..., 0] > 160) & (rgb[..., 2] > 160) & (rgb[..., 1] < 95)


def _magenta_edge_mask_rgb(rgb: Any) -> Any:
    """Catch both strict sentinel magenta and JPEG-damped magenta border bleed."""
    r = rgb[..., 0].astype("int16")
    g = rgb[..., 1].astype("int16")
    b = rgb[..., 2].astype("int16")
    strict = (r > 160) & (b > 160) & (g < 95)
    bleed = (r > 120) & (b > 120) & ((r - g) > 35) & ((b - g) > 35)
    return strict | bleed


def _detect_plate_stems(
    patched_files: Sequence[Path],
    split_dir: Path,
    scaled_obj: Path | None = None,
) -> set[str]:
    """Identify base-plate component stems using extent, openness, and atlas colour."""
    mesh_stats_by_stem: dict[str, dict[str, Any]] = {}
    for p in patched_files:
        stem = _sherd_stem_from_patched(p)
        before_ply = split_dir / f"{stem}.ply"
        src = before_ply if before_ply.is_file() else p
        mesh_stats_by_stem[stem] = mesh_stats(src)
    tex_stats: dict[str, dict[str, Any]] = {
        stem: {"mean_bgr": [0.0, 0.0, 0.0], "mag_faces": 0, "dark_luma_faces": 0}
        for stem in mesh_stats_by_stem
    }
    if scaled_obj is not None and scaled_obj.is_file():
        try:
            _, atlas = find_mtl_and_atlas(scaled_obj)
            tex_stats = compute_component_texture_stats(scaled_obj, mesh_stats_by_stem, atlas)
        except Exception:  # noqa: BLE001
            pass
    plate_stems: set[str] = set()
    for p in patched_files:
        stem = _sherd_stem_from_patched(p)
        after_st = mesh_stats(p)
        before_st = mesh_stats_by_stem.get(stem) or after_st
        mean_bgr = tex_stats.get(stem, {}).get("mean_bgr", [0.0, 0.0, 0.0])
        extent = after_st.get("extent_mm") or before_st.get("extent_mm") or [0.0, 0.0, 0.0]
        watertight_after = bool(after_st.get("watertight", False))
        try:
            res = classify_component(mean_bgr, extent, watertight_after)
            if res.get("is_plate_guess", False):
                plate_stems.add(stem)
        except Exception:  # noqa: BLE001
            pass
    return plate_stems


def _fill_tile_from_mask(tile_rgb: Any, valid_mask: Any, fallback_rgb: Any) -> Any:
    """Fill invalid pixels in a tile via nearest-neighbour EDT from valid pixels only."""
    import numpy as np  # noqa: PLC0415

    if bool(np.all(valid_mask)):
        return tile_rgb
    if not bool(np.any(valid_mask)):
        out = tile_rgb.copy()
        out[:] = fallback_rgb
        return out
    from scipy.ndimage import distance_transform_edt  # noqa: PLC0415

    nn_y, nn_x = distance_transform_edt(~valid_mask, return_distances=False, return_indices=True)
    out = tile_rgb.copy()
    inv = ~valid_mask
    out[inv] = tile_rgb[nn_y[inv], nn_x[inv]]
    return out


def _inpaint_unseen_patch_tile(
    comp_V: Any,
    comp_F: Any,
    u_local_faces: Sequence[int],
    face_adj: dict[int, list[int]],
    is_seen_face: Any,
    face_mat_idx: Any,
    raw_atlases: Sequence[Any],
    raw_mag_edges: Sequence[Any],
    raw_uv_px: Any,
    px_per_mm: float,
    seen_fallback_fn: Any,
    pad: int = 2,
) -> tuple[Any, Any]:
    """Create a local 2D tangent-plane tile for a 3D-connected unseen face component.

    Samples real unaffected clay texture from a 2-ring collar of adjacent seen faces on
    THIS SAME sherd and inpaints the unseen region strictly from that collar (never from
    the base plate, neutral grey, or other sherds).
    Returns (tile_rgb_uint8_with_pad, local_uv_px_Nx3x2_in_tile).
    """
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from collections import deque  # noqa: PLC0415

    u_arr = np.asarray(u_local_faces, dtype=np.int64)
    u_set = set(int(i) for i in u_arr)

    # Gather 2-ring collar of adjacent seen faces on THIS SAME sherd.
    collar_set: set[int] = set()
    frontier = set(u_set)
    visited = set(u_set)
    for _ in range(2):
        nxt: set[int] = set()
        for fi in frontier:
            for nb in face_adj.get(fi, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                if bool(is_seen_face[nb]):
                    collar_set.add(nb)
                nxt.add(nb)
        frontier = nxt
    collar_arr = np.asarray(sorted(collar_set), dtype=np.int64) if collar_set else np.zeros(0, dtype=np.int64)

    all_faces = np.concatenate([u_arr, collar_arr]) if len(collar_arr) else u_arr
    all_verts = np.unique(comp_F[all_faces].reshape(-1))
    pts3 = comp_V[all_verts]
    ctr = pts3.mean(axis=0)
    rel = pts3 - ctr
    if len(pts3) >= 3:
        _, _, vt_pca = np.linalg.svd(rel, full_matrices=False)
        ax0, ax1 = vt_pca[0], vt_pca[1]
    else:
        ax0 = np.array([1.0, 0.0, 0.0])
        ax1 = np.array([0.0, 1.0, 0.0])

    # Project all vertices of u_comp + collar into 2D tangent plane (mm).
    v_idx_map = {int(v): i for i, v in enumerate(all_verts)}
    px2 = rel @ ax0
    py2 = rel @ ax1
    min_x, max_x = float(px2.min()), float(px2.max())
    min_y, max_y = float(py2.min()), float(py2.max())
    span_x = max(max_x - min_x, 1e-3)
    span_y = max(max_y - min_y, 1e-3)
    max_span = max(span_x, span_y)
    scale_px = float(px_per_mm)
    if max_span * scale_px > 512.0:
        scale_px = 512.0 / max_span
    elif max_span * scale_px < 16.0:
        scale_px = 16.0 / max_span
    iw = max(16, int(math.ceil(span_x * scale_px)) + 2)
    ih = max(16, int(math.ceil(span_y * scale_px)) + 2)
    tw = iw + 2 * pad
    th = ih + 2 * pad

    def _to_tile_xy(v_indices: Any) -> Any:
        out = np.empty((len(v_indices), 3, 2), dtype=np.float32)
        for ii, fi in enumerate(v_indices):
            for cc in range(3):
                li = v_idx_map[int(comp_F[fi, cc])]
                out[ii, cc, 0] = (px2[li] - min_x) * scale_px + pad + 1.0
                out[ii, cc, 1] = (py2[li] - min_y) * scale_px + pad + 1.0
        return out

    u_xy = _to_tile_xy(u_arr)
    hole_mask = np.zeros((th, tw), dtype=np.uint8)
    u_polys = np.round(u_xy).astype(np.int32)
    for i in range(0, len(u_polys), 20000):
        cv2.fillPoly(hole_mask, list(u_polys[i : i + 20000]), 1)
    cv2.polylines(hole_mask, list(u_polys), True, 1, 1)

    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    valid_collar = np.zeros((th, tw), dtype=bool)
    if len(collar_arr) > 0:
        c_xy = _to_tile_xy(collar_arr)
        for idx_c, fi in enumerate(collar_arr):
            mi = int(face_mat_idx[fi])
            if mi < 0 or mi >= len(raw_atlases):
                continue
            src_img = raw_atlases[mi]
            src_mag = raw_mag_edges[mi]
            sH, sW = src_img.shape[:2]
            src_tri = np.asarray(raw_uv_px[fi], dtype=np.float32)
            dst_tri = c_xy[idx_c]
            dx0 = max(0, int(np.floor(dst_tri[:, 0].min())))
            dx1 = min(tw - 1, int(np.ceil(dst_tri[:, 0].max())))
            dy0 = max(0, int(np.floor(dst_tri[:, 1].min())))
            dy1 = min(th - 1, int(np.ceil(dst_tri[:, 1].max())))
            if dx1 < dx0 or dy1 < dy0:
                continue
            bw = dx1 - dx0 + 1
            bh = dy1 - dy0 + 1
            dst_local = dst_tri - np.array([dx0, dy0], dtype=np.float32)
            tri_mask = np.zeros((bh, bw), dtype=np.uint8)
            tri_i = np.round(dst_local).astype(np.int32)
            cv2.fillConvexPoly(tri_mask, tri_i, 1)
            if not np.any(tri_mask):
                cv2.polylines(tri_mask, [tri_i], True, 1, 1)
            mask_b = tri_mask > 0
            # Fast affine warp from source atlas crop for valid triangles; median fallback for slivers.
            s_det = (src_tri[1, 0] - src_tri[0, 0]) * (src_tri[2, 1] - src_tri[0, 1]) - (src_tri[2, 0] - src_tri[0, 0]) * (src_tri[1, 1] - src_tri[0, 1])
            d_det = (dst_local[1, 0] - dst_local[0, 0]) * (dst_local[2, 1] - dst_local[0, 1]) - (dst_local[2, 0] - dst_local[0, 0]) * (dst_local[1, 1] - dst_local[0, 1])
            if abs(s_det) > 0.25 and abs(d_det) > 0.25:
                sx0 = max(0, int(np.floor(src_tri[:, 0].min())) - 1)
                sx1 = min(sW - 1, int(np.ceil(src_tri[:, 0].max())) + 1)
                sy0 = max(0, int(np.floor(src_tri[:, 1].min())) - 1)
                sy1 = min(sH - 1, int(np.ceil(src_tri[:, 1].max())) + 1)
                if sx1 >= sx0 and sy1 >= sy0:
                    src_crop = src_img[sy0 : sy1 + 1, sx0 : sx1 + 1]
                    src_mag_crop = src_mag[sy0 : sy1 + 1, sx0 : sx1 + 1]
                    src_local = src_tri - np.array([sx0, sy0], dtype=np.float32)
                    M = cv2.getAffineTransform(src_local, dst_local)
                    warped = cv2.warpAffine(
                        src_crop, M, (bw, bh),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                    )
                    w_mag = cv2.warpAffine(
                        src_mag_crop.astype(np.uint8), M, (bw, bh),
                        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1,
                    ) > 0
                    upd = mask_b & (~w_mag)
                    if np.any(upd):
                        canvas[dy0 : dy1 + 1, dx0 : dx1 + 1][upd] = warped[upd]
                        valid_collar[dy0 : dy1 + 1, dx0 : dx1 + 1][upd] = True
            else:
                sx = np.clip(np.round(src_tri[:, 0]).astype(np.int32), 0, sW - 1)
                sy = np.clip(np.round(src_tri[:, 1]).astype(np.int32), 0, sH - 1)
                ok = ~src_mag[sy, sx]
                if np.any(ok):
                    col = np.median(src_img[sy[ok], sx[ok]], axis=0).astype(np.uint8)
                    canvas[dy0 : dy1 + 1, dx0 : dx1 + 1][mask_b] = col
                    valid_collar[dy0 : dy1 + 1, dx0 : dx1 + 1][mask_b] = True

    if np.any(valid_collar):
        hole_bool = hole_mask > 0
        # Seed background pixels with nearest valid collar pixel so Telea ONLY sees clay.
        known_union = valid_collar
        canvas = _fill_tile_from_mask(canvas, known_union, np.array([150, 125, 105], dtype=np.uint8))
        # Ensure hole region itself does not overwrite valid collar pixels.
        inpaint_mask = hole_bool & (~valid_collar)
        if np.any(inpaint_mask):
            inpainted = cv2.inpaint(canvas, inpaint_mask.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
            canvas[inpaint_mask] = inpainted[inpaint_mask]
            # Mild local clay-grain transfer from the collar into larger holes.
            n_hole = int(inpaint_mask.sum())
            n_col = int(valid_collar.sum())
            if n_hole >= 25 and n_col >= 50:
                cf = canvas.astype(np.float32)
                smooth = cv2.GaussianBlur(cf, (0, 0), 3.0)
                resid = cf - smooth
                col_res = resid[valid_collar]
                rng = np.random.default_rng(int(u_arr[0]) + 17 * len(u_arr))
                pick = rng.integers(0, len(col_res), size=n_hole)
                grain = np.zeros_like(cf)
                grain[inpaint_mask] = col_res[pick] * 0.45
                grain = cv2.GaussianBlur(grain, (0, 0), 0.8)
                dist_in = cv2.distanceTransform(inpaint_mask.astype(np.uint8), cv2.DIST_L2, 3)
                alpha = np.clip(dist_in / 2.5, 0.0, 1.0)[..., None]
                blended = cf + grain * alpha
                canvas[inpaint_mask] = np.clip(np.round(blended[inpaint_mask]), 0, 255).astype(np.uint8)
        # Re-pad outer gutter from valid_collar | inpaint_mask.
        canvas = _fill_tile_from_mask(canvas, valid_collar | inpaint_mask, np.array([150, 125, 105], dtype=np.uint8))
    else:
        fill_rgb = seen_fallback_fn(u_arr)
        canvas[:] = fill_rgb

    return canvas, u_xy


def _shelf_pack_tiles(
    tiles: list[tuple[int, int, Any, int]],
    bg_rgb: Any,
) -> tuple[Any, list[tuple[int, int]]]:
    """Shelf-pack (h, w, rgb_tile, orig_idx) into one tight compact RGB image (mult of 16)."""
    import numpy as np  # noqa: PLC0415

    order = sorted(range(len(tiles)), key=lambda i: (-tiles[i][0], -tiles[i][1]))
    total_area = sum(h * w for h, w, _, _ in tiles)
    max_w = max(w for _, w, _, _ in tiles)
    target_w = max(256, max_w, int(math.ceil(math.sqrt(max(1, total_area) * 1.15))))
    target_w = ((target_w + 15) // 16) * 16
    target_w = max(max_w, min(target_w, max(4096, max_w)))

    def _try_pack(width: int) -> tuple[int, list[tuple[int, int]]]:
        pos: list[tuple[int, int]] = [(0, 0)] * len(tiles)
        cx, cy, row_h = 0, 0, 0
        for ti in order:
            th, tw, _, _ = tiles[ti]
            if cx > 0 and cx + tw > width:
                cy += row_h
                cx = 0
                row_h = 0
            pos[ti] = (cx, cy)
            cx += tw
            if th > row_h:
                row_h = th
        return cy + row_h, pos

    used_h, positions = _try_pack(target_w)
    if used_h > 8192:
        wider = max(target_w + 16, int(math.ceil(math.sqrt(max(1, total_area) * 1.35))))
        wider = ((wider + 15) // 16) * 16
        used_h, positions = _try_pack(wider)
        target_w = wider

    out_h = max(16, ((used_h + 15) // 16) * 16)
    canvas = np.empty((out_h, target_w, 3), dtype=np.uint8)
    canvas[:] = bg_rgb
    for ti, (th, tw, img_tile, _) in enumerate(tiles):
        dx, dy = positions[ti]
        canvas[dy : dy + th, dx : dx + tw] = img_tile
    return canvas, positions


def _build_per_sherd_textured_output(
    stem: str,
    V_obj: Any,
    VT: Any,
    F_sub: Any,
    FT_sub: Any,
    mats_sub: Any,
    mat_to_atlas_idx: dict[str, int],
    raw_atlases: Sequence[Any],
    raw_mag_edges: Sequence[Any],
    raw_mag_strict: Sequence[Any],
    scale_factor: float,
    out_dir: Path,
    patched_dir: Path,
    pad: int = 2,
) -> dict[str, Any]:
    """Build one compact standalone textured OBJ/MTL/JPG/scale.json for one clay sherd."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from collections import defaultdict, deque  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    default_clay = np.array([150, 125, 105], dtype=np.uint8)
    n_f = len(F_sub)
    used_v, inv_v = np.unique(F_sub.reshape(-1), return_inverse=True)
    inv_v = inv_v.reshape((-1, 3))
    comp_V_mm = V_obj[used_v] * float(scale_factor)

    face_mat_idx = np.array([mat_to_atlas_idx.get(str(m), -1) for m in mats_sub], dtype=np.int32)
    valid_ft = (FT_sub >= 0).all(axis=1) & (FT_sub < len(VT)).all(axis=1) & (face_mat_idx >= 0)
    raw_uv_px = np.zeros((n_f, 3, 2), dtype=np.float32)
    is_seen = np.zeros(n_f, dtype=bool)
    uv_area_px2 = np.zeros(n_f, dtype=np.float64)
    mag_before_px = 0

    # Classify seen vs unseen faces per raw atlas (read-only).
    for mi in sorted(set(int(x) for x in face_mat_idx if x >= 0)):
        sel_m = np.nonzero(valid_ft & (face_mat_idx == mi))[0]
        if len(sel_m) == 0:
            continue
        img = raw_atlases[mi]
        mag_s = raw_mag_strict[mi]
        aH, aW = img.shape[:2]
        uvs = VT[FT_sub[sel_m]]
        px_x = uvs[:, :, 0] * aW
        px_y = (1.0 - uvs[:, :, 1]) * aH
        raw_uv_px[sel_m, :, 0] = px_x
        raw_uv_px[sel_m, :, 1] = px_y
        area2 = 0.5 * np.abs(
            (px_x[:, 1] - px_x[:, 0]) * (px_y[:, 2] - px_y[:, 0])
            - (px_x[:, 2] - px_x[:, 0]) * (px_y[:, 1] - px_y[:, 0])
        )
        uv_area_px2[sel_m] = area2
        xi = np.clip(np.round(px_x).astype(np.int32), 0, aW - 1)
        yi = np.clip(np.round(px_y).astype(np.int32), 0, aH - 1)
        cx = np.clip(np.round(px_x.mean(axis=1)).astype(np.int32), 0, aW - 1)
        cy = np.clip(np.round(px_y.mean(axis=1)).astype(np.int32), 0, aH - 1)
        hit_mag = mag_s[cy, cx] | mag_s[yi[:, 0], xi[:, 0]] | mag_s[yi[:, 1], xi[:, 1]] | mag_s[yi[:, 2], xi[:, 2]]
        mag_before_px += int(hit_mag.sum())
        is_seen[sel_m] = (area2 >= 0.01) & (~hit_mag)

    # Sherd-local median clay color and px/mm scale (from THIS sherd's seen faces only).
    seen_all = np.nonzero(is_seen)[0]
    tri3 = comp_V_mm[inv_v]
    area3 = 0.5 * np.linalg.norm(np.cross(tri3[:, 1] - tri3[:, 0], tri3[:, 2] - tri3[:, 0]), axis=1)
    if len(seen_all) > 0:
        good_scale = is_seen & (area3 > 1e-4) & (uv_area_px2 > 0.05)
        if np.any(good_scale):
            px_per_mm = float(np.median(np.sqrt(uv_area_px2[good_scale] / area3[good_scale])))
            px_per_mm = max(2.5, min(10.0, px_per_mm))
        else:
            px_per_mm = 5.0
    else:
        px_per_mm = 5.0

    seen_cols_list: list[Any] = []
    seen_pts_list: list[Any] = []
    seen_face_rgb_map: dict[int, Any] = {}
    for mi in sorted(set(int(x) for x in face_mat_idx[seen_all] if x >= 0)) if len(seen_all) else []:
        s_m = np.nonzero(is_seen & (face_mat_idx == mi))[0]
        if len(s_m) == 0:
            continue
        img = raw_atlases[mi]
        mag_e = raw_mag_edges[mi]
        aH, aW = img.shape[:2]
        cx = np.clip(np.round(raw_uv_px[s_m, :, 0].mean(axis=1)).astype(np.int32), 0, aW - 1)
        cy = np.clip(np.round(raw_uv_px[s_m, :, 1].mean(axis=1)).astype(np.int32), 0, aH - 1)
        ok_c = ~mag_e[cy, cx]
        if np.any(ok_c):
            cols = img[cy[ok_c], cx[ok_c]]
            seen_cols_list.append(cols)
            seen_pts_list.append(tri3[s_m[ok_c]].mean(axis=1))
    if seen_cols_list:
        seen_cols_arr = np.vstack(seen_cols_list)
        seen_pts_arr = np.vstack(seen_pts_list)
        sherd_clay_rgb = np.median(seen_cols_arr, axis=0).astype(np.uint8)
    else:
        seen_cols_arr = np.zeros((0, 3), dtype=np.uint8)
        seen_pts_arr = np.zeros((0, 3), dtype=np.float64)
        sherd_clay_rgb = default_clay

    # Extract exact integer seen UV islands (zero resampling blur, zero cross-sherd bleed).
    tiles: list[tuple[int, int, Any, int]] = []
    # Each entry maps to either ('seen', src_x, src_y, bw, bh, face_indices) or ('unseen', u_faces, u_xy)
    tile_meta: list[tuple[str, Any]] = []
    seen_tree_cache: list[Any] = [None]

    def _seen_fallback(u_faces_arr: Any) -> Any:
        if len(seen_cols_arr) == 0:
            return sherd_clay_rgb
        if seen_tree_cache[0] is None:
            from scipy.spatial import cKDTree  # noqa: PLC0415

            seen_tree_cache[0] = cKDTree(seen_pts_arr)
        q = tri3[u_faces_arr].mean(axis=1).mean(axis=0)
        k_nn = min(16, len(seen_cols_arr))
        _, nn = seen_tree_cache[0].query(q, k=k_nn)
        nn = np.atleast_1d(nn)
        return np.median(seen_cols_arr[nn], axis=0).astype(np.uint8)

    fallback_unseen: list[int] = []
    for mi in sorted(set(int(x) for x in face_mat_idx[seen_all] if x >= 0)) if len(seen_all) else []:
        s_m = np.nonzero(is_seen & (face_mat_idx == mi))[0]
        if len(s_m) == 0:
            continue
        img = raw_atlases[mi]
        mag_e = raw_mag_edges[mi]
        aH, aW = img.shape[:2]
        seen_mask = np.zeros((aH, aW), dtype=np.uint8)
        xi = np.clip(np.round(raw_uv_px[s_m, :, 0]).astype(np.int32), 0, aW - 1)
        yi = np.clip(np.round(raw_uv_px[s_m, :, 1]).astype(np.int32), 0, aH - 1)
        polys = np.stack([xi, yi], axis=-1)
        for i in range(0, len(polys), 50000):
            cv2.fillPoly(seen_mask, list(polys[i : i + 50000]), 1)
        cv2.polylines(seen_mask, list(polys), True, 1, 1)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(seen_mask, connectivity=8)
        if num_labels <= 1:
            fallback_unseen.extend(int(f) for f in s_m)
            continue
        # Map each seen face to its connected UV island label.
        cx = np.clip(np.round(raw_uv_px[s_m, :, 0].mean(axis=1)).astype(np.int32), 0, aW - 1)
        cy = np.clip(np.round(raw_uv_px[s_m, :, 1].mean(axis=1)).astype(np.int32), 0, aH - 1)
        flbl = labels[cy, cx]
        zero_lbl = flbl == 0
        if np.any(zero_lbl):
            for ci in range(3):
                fix = np.nonzero(zero_lbl)[0]
                if len(fix) == 0:
                    break
                alt = labels[yi[fix, ci], xi[fix, ci]]
                flbl[fix] = np.where(alt > 0, alt, flbl[fix])
                zero_lbl = flbl == 0
        by_lbl: dict[int, list[int]] = defaultdict(list)
        for pos, f_idx in enumerate(s_m):
            lb = int(flbl[pos])
            if lb > 0:
                by_lbl[lb].append(int(f_idx))
            else:
                fallback_unseen.append(int(f_idx))
        for lb, f_list in by_lbl.items():
            x, y, bw, bh, _ = stats[lb]
            x, y, bw, bh = int(x), int(y), int(bw), int(bh)
            isl_mask = labels[y : y + bh, x : x + bw] == lb
            src_crop = img[y : y + bh, x : x + bw]
            valid_crop = isl_mask & (~mag_e[y : y + bh, x : x + bw])
            if not np.any(valid_crop):
                fallback_unseen.extend(f_list)
                continue
            th_t = bh + 2 * pad
            tw_t = bw + 2 * pad
            tile_rgb = np.zeros((th_t, tw_t, 3), dtype=np.uint8)
            valid_full = np.zeros((th_t, tw_t), dtype=bool)
            tile_rgb[pad : pad + bh, pad : pad + bw][valid_crop] = src_crop[valid_crop]
            valid_full[pad : pad + bh, pad : pad + bw] = valid_crop
            tile_rgb = _fill_tile_from_mask(tile_rgb, valid_full, sherd_clay_rgb)
            ti = len(tiles)
            tiles.append((th_t, tw_t, tile_rgb, ti))
            tile_meta.append(("seen", (x, y, bw, bh, np.asarray(f_list, dtype=np.int64))))

    # Build local tangent-plane inpainted tiles for all unseen faces on THIS sherd.
    unseen_idx = sorted(set(int(i) for i in np.nonzero(~is_seen)[0]) | set(fallback_unseen))
    if unseen_idx:
        # Build 3D edge-sharing face adjacency among THIS sherd's faces only.
        edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
        for fi in range(n_f):
            a, b, c = int(inv_v[fi, 0]), int(inv_v[fi, 1]), int(inv_v[fi, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edge_faces[key].append(fi)
        face_adj: dict[int, list[int]] = defaultdict(list)
        for fl in edge_faces.values():
            if len(fl) < 2:
                continue
            for i in range(len(fl)):
                fi = fl[i]
                for j in range(i + 1, len(fl)):
                    fj = fl[j]
                    face_adj[fi].append(fj)
                    face_adj[fj].append(fi)
        # Split unseen faces into 3D edge-connected components.
        unseen_set = set(unseen_idx)
        u_visited: set[int] = set()
        u_comps: list[list[int]] = []
        for sf in unseen_idx:
            if sf in u_visited:
                continue
            q = deque([sf])
            u_visited.add(sf)
            comp: list[int] = []
            while q:
                u = q.popleft()
                comp.append(u)
                for nb in face_adj.get(u, ()):
                    if nb in unseen_set and nb not in u_visited:
                        u_visited.add(nb)
                        q.append(nb)
            u_comps.append(comp)
        is_seen_eff = is_seen.copy()
        if fallback_unseen:
            is_seen_eff[np.asarray(fallback_unseen, dtype=np.int64)] = False
        for u_comp in u_comps:
            tile_rgb, u_xy = _inpaint_unseen_patch_tile(
                comp_V_mm, inv_v, u_comp, face_adj, is_seen_eff,
                face_mat_idx, raw_atlases, raw_mag_edges, raw_uv_px,
                px_per_mm, _seen_fallback, pad=pad,
            )
            th_t, tw_t = tile_rgb.shape[:2]
            ti = len(tiles)
            tiles.append((th_t, tw_t, tile_rgb, ti))
            tile_meta.append(("unseen", (np.asarray(u_comp, dtype=np.int64), u_xy)))

    if not tiles:
        # Degenerate sherd fallback.
        tiles.append((16, 16, np.full((16, 16, 3), sherd_clay_rgb, dtype=np.uint8), 0))
        tile_meta.append(("empty", None))

    canvas, positions = _shelf_pack_tiles(tiles, sherd_clay_rgb)
    out_H, out_W = canvas.shape[:2]
    total_tile_px = sum(h * w for h, w, _, _ in tiles)
    fill_pct = 100.0 * total_tile_px / max(1, out_H * out_W)
    mag_after_px = int(_magenta_mask_rgb(canvas).sum())
    near_black_pct = float(100.0 * (canvas.max(axis=2) <= 15).mean())
    near_white_pct = float(100.0 * (canvas.min(axis=2) >= 240).mean())

    # Remap UVs into the new compact sherd JPG.
    new_uv_px = np.zeros((n_f, 3, 2), dtype=np.float32)
    for ti, (kind, meta) in enumerate(tile_meta):
        dx, dy = positions[ti]
        if kind == "seen":
            sx, sy, bw, bh, f_arr = meta
            px_x = np.clip(raw_uv_px[f_arr, :, 0], float(sx), float(sx + bw - 1))
            px_y = np.clip(raw_uv_px[f_arr, :, 1], float(sy), float(sy + bh - 1))
            new_uv_px[f_arr, :, 0] = (px_x - float(sx)) + float(dx + pad)
            new_uv_px[f_arr, :, 1] = (px_y - float(sy)) + float(dy + pad)
        elif kind == "unseen":
            u_arr, u_xy = meta
            new_uv_px[u_arr, :, 0] = u_xy[:, :, 0] + float(dx)
            new_uv_px[u_arr, :, 1] = u_xy[:, :, 1] + float(dy)

    flat_uv = np.stack([
        (new_uv_px[:, :, 0].reshape(-1) + 0.5) / float(out_W),
        1.0 - (new_uv_px[:, :, 1].reshape(-1) + 0.5) / float(out_H),
    ], axis=-1)
    # Deduplicate rounded UVs cleanly to keep OBJ files small.
    uv_round = np.round(flat_uv, 6)
    _, uniq_idx, inv_vt = np.unique(uv_round, axis=0, return_index=True, return_inverse=True)
    vt_out = uv_round[uniq_idx]
    ft_out = inv_vt.reshape((n_f, 3)) + 1
    f_out = inv_v + 1

    atlas_name = f"{stem}_patched.jpg"
    atlas_dst = out_dir / atlas_name
    mtl_dst = out_dir / f"{stem}_patched.mtl"
    obj_dst = out_dir / f"{stem}_patched.obj"

    tmp_img = atlas_dst.with_name(atlas_dst.name + ".tmp")
    Image.fromarray(canvas).save(tmp_img, format="JPEG", quality=95, subsampling=0)
    os.replace(tmp_img, atlas_dst)

    mtl_lines = [
        "newmtl material_0",
        "Ka 1.000000 1.000000 1.000000",
        "Kd 1.000000 1.000000 1.000000",
        "Ks 0.000000 0.000000 0.000000",
        f"map_Kd {atlas_name}",
        "",
    ]
    tmp_mtl = mtl_dst.with_name(mtl_dst.name + ".tmp")
    tmp_mtl.write_text("\n".join(mtl_lines), encoding="utf-8")
    os.replace(tmp_mtl, mtl_dst)

    tmp_obj = obj_dst.with_name(obj_dst.name + ".tmp")
    with tmp_obj.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"mtllib {mtl_dst.name}\n")
        for row in comp_V_mm:
            fh.write(f"v {row[0]:.6g} {row[1]:.6g} {row[2]:.6g}\n")
        for row in vt_out:
            fh.write(f"vt {row[0]:.6f} {row[1]:.6f}\n")
        fh.write("usemtl material_0\n")
        for k in range(n_f):
            a, b, c = f_out[k]
            ta, tb, tc = ft_out[k]
            fh.write(f"f {a}/{ta} {b}/{tb} {c}/{tc}\n")
    os.replace(tmp_obj, obj_dst)

    src_scale = patched_dir / f"{stem}_patched.scale.json"
    if src_scale.is_file():
        shutil.copy2(src_scale, out_dir / f"{stem}_patched.scale.json")

    return {
        "paths": {"obj": obj_dst, "mtl": mtl_dst, "atlas": atlas_dst},
        "width": out_W,
        "height": out_H,
        "fill_pct": fill_pct,
        "n_unseen_faces": len(unseen_idx),
        "magenta_before_px": mag_before_px,
        "magenta_after_px": mag_after_px,
        "near_black_pct": near_black_pct,
        "near_white_pct": near_white_pct,
    }


def _inpaint_atlas_per_component(
    atlas_path: Path,
    dst_atlas_path: Path,
    comp_faces_uv: dict[str, Any],
    comp_faces_3d: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Legacy shared-atlas inpaint helper kept for compatibility."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    with Image.open(atlas_path) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    H, W = img.shape[:2]
    before_px = int(_magenta_mask_rgb(img).sum())
    k5 = np.ones((5, 5), dtype=np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    default_clay = np.array([150, 125, 105], dtype=np.uint8)
    union_mask = np.zeros((H, W), dtype=np.uint8)

    for stem, uvs in comp_faces_uv.items():
        if uvs is None or len(uvs) == 0:
            continue
        uv_arr = np.asarray(uvs, dtype=np.float64)
        xs = np.clip(np.round(uv_arr[:, :, 0] * W), 0, W - 1).astype(np.int32)
        ys = np.clip(np.round((1.0 - uv_arr[:, :, 1]) * H), 0, H - 1).astype(np.int32)
        polys = np.stack([xs, ys], axis=-1)
        comp_mask = np.zeros((H, W), dtype=np.uint8)
        for i in range(0, len(polys), 50000):
            cv2.fillPoly(comp_mask, list(polys[i : i + 50000]), 1)
        union_mask |= comp_mask
        in_comp = comp_mask > 0
        if not np.any(in_comp):
            continue
        mag = in_comp & _magenta_mask_rgb(img)
        if not np.any(mag):
            continue
        mag_dil = (cv2.dilate(mag.astype(np.uint8), k5) > 0) & in_comp
        valid_comp = in_comp & (~mag_dil) & (img.max(axis=2) > 15)
        clay_rgb = np.median(img[valid_comp], axis=0).astype(np.uint8) if np.any(valid_comp) else default_clay
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mag_dil.astype(np.uint8), connectivity=8)
        for lbl in range(1, num_labels):
            x, y, bw, bh, _ = stats[lbl]
            x0, y0 = max(0, int(x) - 16), max(0, int(y) - 16)
            x1, y1 = min(W, int(x + bw) + 16), min(H, int(y + bh) + 16)
            blob = labels[y0:y1, x0:x1] == lbl
            if not np.any(blob):
                continue
            comp_crop = comp_mask[y0:y1, x0:x1] > 0
            valid_crop = valid_comp[y0:y1, x0:x1]
            halo = (cv2.dilate(blob.astype(np.uint8), k3) > 0) & (~blob)
            if np.any(halo & valid_crop):
                local_fill = np.median(img[y0:y1, x0:x1][valid_crop], axis=0).astype(np.uint8) if np.any(valid_crop) else clay_rgb
                crop_safe = img[y0:y1, x0:x1].copy()
                crop_safe[~comp_crop] = local_fill
                crop_safe[blob] = local_fill
                inpainted = cv2.inpaint(crop_safe, blob.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
                img[y0:y1, x0:x1][blob] = inpainted[blob]
            else:
                img[y0:y1, x0:x1][blob] = clay_rgb

    neutral_bg = np.array([128, 128, 128], dtype=np.uint8)
    rem = _magenta_mask_rgb(img)
    if np.any(rem):
        img[rem] = neutral_bg
    after_px = int(_magenta_mask_rgb(img).sum())
    dst_atlas_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_atlas_path.with_name(dst_atlas_path.name + ".tmp")
    Image.fromarray(img).save(tmp, format="JPEG", quality=95, subsampling=0)
    os.replace(tmp, dst_atlas_path)
    return {
        "magenta_before_px": before_px,
        "magenta_after_px": after_px,
        "near_black_pct": 0.0,
        "near_white_pct": 0.0,
    }


def _split_and_export_textured_sherds(
    textured_obj: Path,
    V_all: Any,
    comp_ranges: Sequence[tuple[str, int, int]],
    scale_factor: float,
    out_dir: Path,
    patched_dir: Path,
    exclude_stems: set[str] | None = None,
) -> tuple[dict[str, dict[str, Path]], dict[str, Any]]:
    """Split scene-textured OBJ into clay-only standalone compact OBJ/MTL/JPG per sherd."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    parsed = _parse_textured_obj_with_materials(textured_obj)
    V_obj = parsed["V"]
    VT = parsed["VT"]
    F = parsed["F"]
    FT = parsed["FT"]
    FM = parsed["FM"]
    if len(V_obj) == 0 or len(F) == 0:
        raise RuntimeError(f"textured OBJ is empty: {textured_obj}")

    mtl_src: Path | None = None
    for name in parsed["mtllibs"]:
        cand = Path(name)
        if not cand.is_absolute():
            cand = textured_obj.parent / cand
        if cand.is_file():
            mtl_src = cand
            break
    if mtl_src is None:
        cand = textured_obj.with_suffix(".mtl")
        if cand.is_file():
            mtl_src = cand
    if mtl_src is None:
        raise RuntimeError(f"textured MTL missing beside {textured_obj}")
    mat_atlases = _parse_mtl_materials(mtl_src)
    if not mat_atlases:
        _, fallback_atlas = find_mtl_and_atlas(textured_obj)
        if fallback_atlas is None or not fallback_atlas.is_file():
            raise RuntimeError(f"no map_Kd atlas found in {mtl_src}")
        mat_atlases = {FM[0] if FM else "material_0": fallback_atlas}

    # Load each unique raw OpenMVS atlas once, strictly read-only.
    raw_atlases: list[Any] = []
    raw_mag_edges: list[Any] = []
    raw_mag_strict: list[Any] = []
    resolved_to_idx: dict[Path, int] = {}
    mat_to_atlas_idx: dict[str, int] = {}
    for mat_name in sorted(mat_atlases.keys()):
        src = mat_atlases[mat_name]
        if not src.is_file():
            raise RuntimeError(f"atlas missing for material {mat_name}: {src}")
        resolved = src.resolve()
        if resolved not in resolved_to_idx:
            with Image.open(resolved) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            resolved_to_idx[resolved] = len(raw_atlases)
            raw_atlases.append(arr)
            raw_mag_strict.append(_magenta_mask_rgb(arr))
            raw_mag_edges.append(_magenta_edge_mask_rgb(arr))
        mat_to_atlas_idx[mat_name] = resolved_to_idx[resolved]

    stem_list = [stem for stem, _, _ in comp_ranges]
    v_comp = np.empty(len(V_all), dtype=np.int32)
    for idx, (_, start, end) in enumerate(comp_ranges):
        v_comp[start:end] = idx

    if len(V_obj) == len(V_all) and float(np.max(np.abs(V_obj - V_all))) < 1e-3:
        obj_comp = v_comp
        mapping_mode = "direct"
    else:
        from scipy.spatial import cKDTree  # noqa: PLC0415

        tree = cKDTree(V_all)
        _, nn = tree.query(V_obj, k=1)
        obj_comp = v_comp[np.asarray(nn, dtype=np.int64)]
        mapping_mode = "kdtree"

    fc = obj_comp[F]
    face_comp = np.where((fc[:, 1] == fc[:, 2]), fc[:, 1], fc[:, 0])
    fm_arr = np.asarray(FM, dtype=object)
    excl = set(exclude_stems or ())

    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, dict[str, Path]] = {}
    keep_names: set[str] = set()
    mag_before_total = 0
    mag_after_total = 0
    max_near_black_pct = 0.0
    max_near_white_pct = 0.0
    fill_pcts: list[float] = []
    skipped_plates: list[str] = []

    for ci, stem in enumerate(stem_list):
        if stem in excl:
            skipped_plates.append(stem)
            continue
        sel = np.nonzero(face_comp == ci)[0]
        if len(sel) == 0:
            continue
        info = _build_per_sherd_textured_output(
            stem=stem,
            V_obj=V_obj,
            VT=VT,
            F_sub=F[sel],
            FT_sub=FT[sel],
            mats_sub=fm_arr[sel],
            mat_to_atlas_idx=mat_to_atlas_idx,
            raw_atlases=raw_atlases,
            raw_mag_edges=raw_mag_edges,
            raw_mag_strict=raw_mag_strict,
            scale_factor=float(scale_factor),
            out_dir=out_dir,
            patched_dir=patched_dir,
            pad=2,
        )
        paths = info["paths"]
        exported[stem] = paths
        keep_names.add(paths["obj"].name)
        keep_names.add(paths["mtl"].name)
        keep_names.add(paths["atlas"].name)
        sc_p = out_dir / f"{stem}_patched.scale.json"
        if sc_p.is_file():
            keep_names.add(sc_p.name)
        mag_before_total += int(info["magenta_before_px"])
        mag_after_total += int(info["magenta_after_px"])
        max_near_black_pct = max(max_near_black_pct, float(info["near_black_pct"]))
        max_near_white_pct = max(max_near_white_pct, float(info["near_white_pct"]))
        fill_pcts.append(float(info["fill_pct"]))

    # Remove stale plate/shared-atlas deliverables left behind by earlier runs.
    if exported:
        for child in list(out_dir.iterdir()):
            if not child.is_file():
                continue
            if child.name in keep_names:
                continue
            if child.suffix.lower() in (".obj", ".mtl", ".jpg", ".jpeg", ".png") or child.name.endswith(".scale.json"):
                try:
                    child.unlink()
                except OSError:
                    pass

    stats = {
        "n_sherds_textured": len(exported),
        "n_plates_excluded": len(skipped_plates),
        "n_atlases": len(exported),
        "mapping_mode": mapping_mode,
        "magenta_before_px": mag_before_total,
        "magenta_after_px": mag_after_total,
        "near_black_pct": round(max_near_black_pct, 3),
        "near_white_pct": round(max_near_white_pct, 3),
        "min_fill_pct": round(min(fill_pcts), 1) if fill_pcts else 0.0,
        "mean_fill_pct": round(sum(fill_pcts) / len(fill_pcts), 1) if fill_pcts else 0.0,
    }
    return exported, stats


def _render_textured_sherds_overview(
    textured_dir: Path,
    sherds: Sequence[SherdQA],
    target: Path,
) -> bool:
    """Render a multi-panel RGB overview of all non-plate textured sherds."""
    clay = [s for s in sherds if not s.is_plate_guess and s.textured_obj]
    if not clay:
        return False
    try:
        import numpy as np  # noqa: PLC0415
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        atlas_cache: dict[Path, Any] = {}
        n = len(clay)
        cols = min(4, max(1, int(math.ceil(math.sqrt(n)))))
        rows = int(math.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 3.6 * rows), dpi=110)
        axes_flat = list(np.atleast_1d(axes).reshape(-1))
        for ax in axes_flat[n:]:
            ax.axis("off")

        for ax, s in zip(axes_flat, clay):
            obj_name = Path(s.textured_obj or "").name
            obj_path = textured_dir / obj_name
            if not obj_path.is_file():
                ax.set_title(f"{s.sherd_id} (missing)")
                ax.axis("off")
                continue
            parsed = _parse_textured_obj_with_materials(obj_path)
            V, F, FT, VT, FM = parsed["V"], parsed["F"], parsed["FT"], parsed["VT"], parsed["FM"]
            if len(V) == 0 or len(F) == 0:
                ax.set_title(f"{s.sherd_id} (empty)")
                ax.axis("off")
                continue
            mtl_path = obj_path.with_suffix(".mtl")
            mats = _parse_mtl_materials(mtl_path)
            face_rgb = np.full((len(F), 3), 160, dtype=np.uint8)
            valid_uv = (FT >= 0).all(axis=1) & (FT < len(VT)).all(axis=1) if len(FT) else np.zeros(0, dtype=bool)
            mag_faces = 0
            if np.any(valid_uv):
                for mat_name, apath in mats.items():
                    if not apath.is_file():
                        continue
                    if apath not in atlas_cache:
                        with Image.open(apath) as im:
                            atlas_cache[apath] = np.asarray(im.convert("RGB"), dtype=np.uint8)
                    img = atlas_cache[apath]
                    H, W = img.shape[:2]
                    sel = valid_uv & np.array([m == mat_name for m in FM], dtype=bool)
                    if not np.any(sel):
                        continue
                    uvs = VT[FT[sel]]
                    xs = np.clip(np.round(uvs[:, :, 0].mean(axis=1) * W).astype(np.int64), 0, W - 1)
                    ys = np.clip(np.round((1.0 - uvs[:, :, 1].mean(axis=1)) * H).astype(np.int64), 0, H - 1)
                    cols_rgb = img[ys, xs]
                    face_rgb[sel] = cols_rgb
                    mag_faces += int(_magenta_mask_rgb(cols_rgb).sum())
            mag_pct = 100.0 * mag_faces / max(1, len(F))
            # Project onto the two widest PCA axes so the sherd faces the camera.
            pts = V[F].mean(axis=1)
            rel = pts - pts.mean(axis=0)
            try:
                _, _, vt = np.linalg.svd(rel, full_matrices=False)
                px = rel @ vt[0]
                py = rel @ vt[1]
                pz = rel @ vt[2]
            except Exception:
                px, py, pz = rel[:, 0], rel[:, 1], rel[:, 2]
            step = max(1, len(pts) // 15000)
            px, py, pz, cc = px[::step], py[::step], pz[::step], face_rgb[::step] / 255.0
            order = np.argsort(pz)
            ax.scatter(px[order], py[order], c=cc[order], s=1.6, marker="s", edgecolors="none")
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{s.sherd_id} (mag {mag_pct:.2f}%)", fontsize=9)
        fig.suptitle("Clean textured sherds (patched geometry, unseen spots inpainted)", fontsize=11)
        fig.tight_layout()
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- depth cleanup
def remove_depth_maps(
    dense_dir: str | os.PathLike[str],
    *,
    enabled: bool = True,
) -> tuple[int, int, list[str]]:
    """Delete only *.dmap files directly under dense_dir; return (count, bytes, messages)."""
    messages: list[str] = []
    if not enabled:
        messages.append("depth-map cleanup skipped: remove_depth_maps=False")
        return 0, 0, messages
    dense = Path(dense_dir)
    if not dense.is_dir():
        messages.append(f"depth-map cleanup skipped: dense directory missing ({dense})")
        return 0, 0, messages
    dmaps = sorted(p for p in dense.glob("*.dmap") if p.is_file())
    if not dmaps:
        messages.append("depth-map cleanup: 0 *.dmap files removed, 0 bytes freed")
        return 0, 0, messages
    removed = 0
    total_bytes = 0
    for dmap in dmaps:
        try:
            size = dmap.stat().st_size
            dmap.unlink()
            removed += 1
            total_bytes += int(size)
        except OSError as exc:
            messages.append(f"depth-map cleanup: could not remove {dmap.name}: {exc}")
    messages.append(f"depth-map cleanup: removed {removed} *.dmap file(s), {total_bytes} bytes freed")
    return removed, total_bytes, messages


# --------------------------------------------------------------------------- QA renders
def _find_plate_scale_png(run_dir: Path, fname: str) -> Path | None:
    work = run_dir / "work"
    if work.is_dir():
        matches = sorted(
            (p for p in work.glob(f"plate-scale*/{fname}") if p.is_file() and p.stat().st_size > 0),
            reverse=True,
        )
        if matches:
            return matches[0]
    for candidate in (
        run_dir / "out" / "records" / fname,
        run_dir / fname,
        work / fname,
    ):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def _read_colmap_images_bin(path: Path) -> list[tuple[str, Any]]:
    import struct  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    cams: list[tuple[str, Any]] = []
    with path.open("rb") as fh:
        header = fh.read(8)
        if len(header) < 8:
            return cams
        n_images = struct.unpack("<Q", header)[0]
        for _ in range(n_images):
            fh.read(4)  # image_id
            q = struct.unpack("<4d", fh.read(32))
            t = struct.unpack("<3d", fh.read(24))
            fh.read(4)  # camera_id
            name = bytearray()
            while True:
                ch = fh.read(1)
                if not ch or ch == b"\x00":
                    break
                name.extend(ch)
            n_pts_raw = fh.read(8)
            if len(n_pts_raw) < 8:
                break
            n_pts = struct.unpack("<Q", n_pts_raw)[0]
            fh.seek(n_pts * 24, 1)
            qw, qx, qy, qz = q
            rot = np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ], dtype=np.float64)
            center = -rot.T @ np.asarray(t, dtype=np.float64)
            cams.append((name.decode("utf-8", errors="replace"), center))
    cams.sort(key=lambda item: item[0])
    return cams


def _render_camera_ring(run_dir: Path, target: Path) -> bool:
    images_bin = None
    for cand in (
        run_dir / "work" / "sparse" / "0" / "images.bin",
        run_dir / "work" / "dense" / "sparse" / "images.bin",
    ):
        if cand.is_file() and cand.stat().st_size > 0:
            images_bin = cand
            break
    if images_bin is None:
        return False
    try:
        import numpy as np  # noqa: PLC0415
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt  # noqa: PLC0415

        cams = _read_colmap_images_bin(images_bin)
        if len(cams) < 3:
            return False
        coords = np.asarray([c for _, c in cams], dtype=np.float64)
        ctr = coords.mean(axis=0)
        rel = coords - ctr
        _, _, vt = np.linalg.svd(rel, full_matrices=False)
        x = rel @ vt[0]
        y = rel @ vt[1]
        z = rel @ vt[2]
        r = np.hypot(x, y)
        angs = np.sort(np.degrees(np.arctan2(y, x)))
        gaps = np.diff(np.append(angs, angs[0] + 360.0))
        coverage = 360.0 - float(gaps.max())
        idx = np.arange(len(cams))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.2), dpi=110)
        sc1 = ax1.scatter(x, y, c=idx, cmap="turbo", s=16, edgecolors="none")
        ax1.plot(0, 0, "k+", markersize=10)
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.set_title(f"Camera ring XY ({len(cams)} imgs, {coverage:.1f} deg)")
        ax1.set_xlabel("Ring X")
        ax1.set_ylabel("Ring Y")
        ax1.grid(alpha=0.25)

        ax2.scatter(r, z, c=idx, cmap="turbo", s=16, edgecolors="none")
        ax2.set_title("Radius vs elevation Z (passes)")
        ax2.set_xlabel("Radius from center")
        ax2.set_ylabel("Elevation Z")
        ax2.grid(alpha=0.25)
        cbar = fig.colorbar(sc1, ax=ax2, fraction=0.05, pad=0.03)
        cbar.set_label("Frame index")
        fig.tight_layout()
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception:
        return False


def _render_photo_contact_sheet(
    run_dir: Path,
    target: Path,
    *,
    overlay_masks: bool = False,
) -> bool:
    img_dir = run_dir / "work" / "dense" / "images"
    if not img_dir.is_dir():
        summary = _load_json(run_dir / "out" / "run_summary.json") or {}
        raw_dir = (summary.get("paths") or {}).get("images_dir") or ""
        if raw_dir and Path(raw_dir).is_dir():
            img_dir = Path(raw_dir)
        else:
            return False
    photos = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not photos:
        return False
    try:
        import numpy as np  # noqa: PLC0415
        from PIL import Image, ImageDraw  # noqa: PLC0415

        n_pick = min(4, len(photos))
        step_idx = [int(round(i * (len(photos) - 1) / max(1, n_pick - 1))) for i in range(n_pick)]
        picks = [photos[i] for i in dict.fromkeys(step_idx)]
        openmvs_masks = run_dir / "work" / "dense" / "masks" / "openmvs"
        raw_masks = run_dir / "work" / "masks" / "masks_measure"
        tiles: list[Any] = []
        for p in picks:
            with Image.open(p) as im_raw:
                orient = im_raw.getexif().get(274)
                im = im_raw.convert("RGB")
            im_s = im.resize((464, 309))
            if overlay_masks:
                mask_path = openmvs_masks / f"{p.stem}.mask.png"
                if not mask_path.is_file():
                    mask_path = raw_masks / f"{p.name}.png"
                if mask_path.is_file():
                    with Image.open(mask_path) as m_raw:
                        m_s = m_raw.convert("L").resize((464, 309), Image.NEAREST)
                    arr = np.asarray(im_s, dtype=np.float32)
                    kept = np.asarray(m_s) > 127
                    vis = arr * 0.25
                    vis[kept] = arr[kept] * 0.85 + np.array([0.0, 45.0, 0.0], dtype=np.float32)
                    im_s = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8))
                else:
                    return False
            if orient == 8:
                im_s = im_s.rotate(90, expand=True)
            elif orient == 6:
                im_s = im_s.rotate(-90, expand=True)
            draw = ImageDraw.Draw(im_s)
            draw.rectangle([0, 0, 175, 22], fill=(0, 0, 0))
            label = p.name + (" (mask)" if overlay_masks else "")
            draw.text((5, 4), label, fill=(255, 255, 0))
            tiles.append(im_s)
        tw, th = tiles[0].size
        cols = 2 if len(tiles) > 1 else 1
        rows = (len(tiles) + cols - 1) // cols
        grid = Image.new("RGB", (tw * cols, th * rows), (18, 18, 18))
        for i, tile in enumerate(tiles):
            r, c = divmod(i, cols)
            grid.paste(tile.resize((tw, th)), (c * tw, r * th))
        target.parent.mkdir(parents=True, exist_ok=True)
        grid.save(target, format="PNG")
        return True
    except Exception:
        return False


def _boundary_vertices(V: Any, F: Any) -> tuple[Any, int]:
    import numpy as np  # noqa: PLC0415

    if V is None or F is None or len(V) == 0 or len(F) == 0:
        return np.zeros((0, 3), dtype=np.float64), 0
    edges = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    bnd = uniq[counts == 1]
    if len(bnd) == 0:
        return np.zeros((0, 3), dtype=np.float64), 0
    return V[np.unique(bnd)], int(len(bnd))


def _defect_center_mm(defect: dict[str, Any] | None) -> tuple[float, float, float] | None:
    if not isinstance(defect, dict):
        return None
    if all(isinstance(defect.get(k), (int, float)) for k in ("center_x_mm", "center_y_mm", "center_z_mm")):
        return (float(defect["center_x_mm"]), float(defect["center_y_mm"]), float(defect["center_z_mm"]))
    cm = defect.get("center_mm")
    if isinstance(cm, (list, tuple)) and len(cm) >= 3 and all(isinstance(x, (int, float)) for x in cm[:3]):
        return (float(cm[0]), float(cm[1]), float(cm[2]))
    return None


def _reuse_or_render_png(
    target: Path,
    title: str,
    run_dir: Path,
    data: dict[str, Any] | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and target.is_file() and target.stat().st_size > 0:
        return target
    found_plate = _find_plate_scale_png(run_dir, target.name)
    if found_plate is not None and not (data and data.get("V") is not None):
        shutil.copy2(found_plate, target)
        return target
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt  # noqa: PLC0415

    data = data or {}
    V = data.get("V")
    F = data.get("F")
    if V is not None and len(V):
        try:
            import numpy as np  # noqa: PLC0415

            arr = np.asarray(V, dtype=np.float64)
            f_arr = np.asarray(F, dtype=np.int64) if F is not None and len(F) else np.zeros((0, 3), dtype=np.int64)
            center = data.get("center_mm")
            if center is not None:
                cx, cy, cz = center
                span = float(data.get("span_mm") or 0.0)
                radius = max(25.0, 1.5 * span)
                mask = (np.abs(arr[:, 0] - cx) <= radius) & (np.abs(arr[:, 1] - cy) <= radius) & (np.abs(arr[:, 2] - cz) <= radius)
                local_v = arr[mask] if np.any(mask) else arr
                step = max(1, len(local_v) // 10000)
                vs = local_v[::step]
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=100)
                ax1.scatter(vs[:, 0], vs[:, 1], s=2.2, c=vs[:, 2], cmap="viridis", alpha=0.8)
                ax1.scatter([cx], [cy], s=55, marker="o", facecolors="none", edgecolors="red", linewidths=1.8)
                ax1.set_aspect("equal", adjustable="datalim")
                ax1.set_title("XY zoom")
                ax2.scatter(vs[:, 0], vs[:, 2], s=2.2, c=vs[:, 1], cmap="viridis", alpha=0.8)
                ax2.scatter([cx], [cz], s=55, marker="o", facecolors="none", edgecolors="red", linewidths=1.8)
                ax2.set_aspect("equal", adjustable="datalim")
                ax2.set_title("XZ zoom")
                fig.suptitle(f"{title} (r={radius:.0f} mm)", fontsize=9)
                fig.tight_layout()
                fig.savefig(target, bbox_inches="tight")
                plt.close(fig)
                return target

            bnd_pts, n_bnd = _boundary_vertices(arr, f_arr)
            step = max(1, len(arr) // 12000)
            vs = arr[::step]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.6), dpi=100)
            ax1.scatter(vs[:, 0], vs[:, 1], s=0.8, c=vs[:, 2], cmap="viridis", alpha=0.75)
            ax2.scatter(vs[:, 0], vs[:, 2], s=0.8, c=vs[:, 1], cmap="viridis", alpha=0.75)
            if len(bnd_pts):
                ax1.scatter(bnd_pts[:, 0], bnd_pts[:, 1], s=3.5, c="red")
                ax2.scatter(bnd_pts[:, 0], bnd_pts[:, 2], s=3.5, c="red")
            ax1.set_aspect("equal", adjustable="datalim")
            ax2.set_aspect("equal", adjustable="datalim")
            ax1.set_title("XY")
            ax2.set_title("XZ")
            fig.suptitle(f"{title} (V={len(arr)}, open bnd={n_bnd})", fontsize=9)
            fig.tight_layout()
            fig.savefig(target, bbox_inches="tight")
            plt.close(fig)
            return target
        except Exception:
            pass
    fig, ax = plt.subplots(figsize=(4.5, 3.5), dpi=90)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    detail = data.get("detail", "rendered by recon.postprocess")
    ax.text(0.5, 0.5, f"{title}\n{detail}", ha="center", va="center", fontsize=8)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def render_scene_plots(run_dir: Path, renders_dir: Path) -> SceneRenders:
    renders_dir.mkdir(parents=True, exist_ok=True)
    names = {
        "camera_ring": "sfm_camera_ring.png",
        "sam3_overlays": "sam3_overlays_sample.png",
        "base_dense_face": "base_dense_face.png",
        "base_dense_side": "base_dense_side.png",
        "scene_photo_overview": "scene_photo_overview.png",
    }
    # 1. Real plate-scale PNGs copied from newest work/plate-scale*/
    for key in ("base_dense_face", "base_dense_side"):
        fname = names[key]
        src = _find_plate_scale_png(run_dir, fname)
        if src is not None:
            shutil.copy2(src, renders_dir / fname)
        else:
            _reuse_or_render_png(renders_dir / fname, key.replace("_", " "), run_dir)
    # 2. Real SfM camera ring from images.bin
    if not _render_camera_ring(run_dir, renders_dir / names["camera_ring"]):
        _reuse_or_render_png(renders_dir / names["camera_ring"], "camera ring", run_dir)
    # 3. Real photo overview contact sheet
    if not _render_photo_contact_sheet(run_dir, renders_dir / names["scene_photo_overview"], overlay_masks=False):
        _reuse_or_render_png(renders_dir / names["scene_photo_overview"], "scene photo overview", run_dir)
    # 4. Real SAM 3 mask overlay sample
    if not _render_photo_contact_sheet(run_dir, renders_dir / names["sam3_overlays"], overlay_masks=True):
        _reuse_or_render_png(renders_dir / names["sam3_overlays"], "sam3 overlays", run_dir)
    return SceneRenders(
        camera_ring=f"out/renders/{names['camera_ring']}",
        sam3_overlays=f"out/renders/{names['sam3_overlays']}",
        plate_fit=[f"out/renders/{names['base_dense_face']}", f"out/renders/{names['base_dense_side']}"],
        scene_photo_overview=f"out/renders/{names['scene_photo_overview']}",
    )


def render_sherd_plots(
    run_dir: Path,
    renders_dir: Path,
    sherd_id: str,
    before_stats: dict[str, Any],
    defects: list[dict[str, Any]],
    skipped_magenta: list[Any],
    dark_luma_faces: int,
) -> SherdRenders:
    overview = renders_dir / f"overview_{sherd_id}.png"
    _reuse_or_render_png(overview, f"{sherd_id} overview", run_dir, before_stats, overwrite=True)
    renders = SherdRenders(overview=f"out/renders/{overview.name}")
    for i, defect in enumerate(defects):
        if defect.get("failed"):
            continue
        outcome = str(defect.get("outcome", "")).lower()
        if defect.get("method") or outcome in ("repaired", "repaired-no-op", "trimmed"):
            did = defect.get("defect_id", defect.get("id", i))
            fname = f"kept_closeup_{sherd_id}_{did}.png"
            ddata = dict(before_stats)
            center = _defect_center_mm(defect)
            if center is not None:
                ddata["center_mm"] = center
                ddata["span_mm"] = defect.get("span_mm") or 0.0
            _reuse_or_render_png(
                renders_dir / fname, f"{sherd_id} kept defect {did}", run_dir, ddata, overwrite=True,
            )
            renders.kept_closeups.append(f"out/renders/{fname}")
    for i, seed in enumerate(skipped_magenta[:24]):
        fname = f"skipped_closeup_{sherd_id}_{i}.png"
        sdata = dict(before_stats)
        if isinstance(seed, dict):
            center = _defect_center_mm(seed)
            if center is not None:
                sdata["center_mm"] = center
                sdata["span_mm"] = seed.get("span_mm") or 0.0
        _reuse_or_render_png(
            renders_dir / fname, f"{sherd_id} skipped magenta {i}", run_dir, sdata, overwrite=True,
        )
        renders.skipped_closeups.append(f"out/renders/{fname}")
    if int(dark_luma_faces or 0) > 0:
        fname = f"dark_luma_closeup_{sherd_id}.png"
        _reuse_or_render_png(
            renders_dir / fname, f"{sherd_id} dark luma faces={dark_luma_faces}", run_dir, before_stats, overwrite=True,
        )
        renders.dark_luma_closeups.append(f"out/renders/{fname}")
    return renders


# --------------------------------------------------------------------------- helpers
def _stage_texture_images(dense: Path, images_dir: Path) -> None:
    """Stage dense images and OpenMVS *.mask.png side-by-side for TextureMesh."""
    if images_dir.is_symlink():
        images_dir.unlink()
    images_dir.mkdir(parents=True, exist_ok=True)
    sources: list[Path] = []
    if (dense / "images").is_dir():
        sources.extend(sorted(p for p in (dense / "images").iterdir() if p.is_file()))
    openmvs_masks = dense / "masks" / "openmvs"
    if openmvs_masks.is_dir():
        sources.extend(sorted(p for p in openmvs_masks.glob("*.mask.png") if p.is_file()))
    for src in sources:
        dst = images_dir / src.name
        target = src.resolve()
        if dst.is_symlink():
            try:
                if dst.resolve() == target:
                    continue
            except OSError:
                pass
            dst.unlink()
        elif dst.exists():
            continue
        try:
            os.symlink(str(target), str(dst))
        except OSError:
            shutil.copy2(str(src), str(dst))


def _relpath(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path)


def _run_command(cmd: Sequence[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )


def _patch_json_data(doc: dict[str, Any] | None, patch_rc: int) -> dict[str, Any]:
    doc = doc if isinstance(doc, dict) else {}
    defects = doc.get("defects") if isinstance(doc.get("defects"), list) else []
    failed_defects = [d for d in defects if isinstance(d, dict) and (d.get("failed") or d.get("rolled_back") or str(d.get("outcome", "")).startswith("failed"))]
    rolled = [d for d in defects if isinstance(d, dict) and d.get("rolled_back")]
    repaired = [d for d in defects if isinstance(d, dict) and (str(d.get("outcome", "")) in ("repaired", "repaired-fallback") or (d.get("method") and not d.get("failed")))]
    fallback_defects = [d for d in defects if isinstance(d, dict) and (d.get("fallback") or str(d.get("outcome", "")) == "repaired-fallback")]
    fallback_reasons = sorted({str(d.get("fallback_reason") or d.get("reason") or "unknown") for d in fallback_defects})
    n_failed = doc.get("failed_defects") if isinstance(doc.get("failed_defects"), int) else doc.get("n_failed")
    if not isinstance(n_failed, int):
        n_failed = len([d for d in defects if isinstance(d, dict) and d.get("failed")])
    n_rolled = doc.get("n_rolled_back") if isinstance(doc.get("n_rolled_back"), int) else None
    if n_rolled is None:
        n_rolled = len(rolled)
    n_rep = doc.get("n_repaired") if isinstance(doc.get("n_repaired"), int) else len(repaired)
    n_kept = doc.get("n_kept_defects") if isinstance(doc.get("n_kept_defects"), int) else len(defects)
    skipped = doc.get("skipped_magenta_seeds")
    if not isinstance(skipped, list):
        skipped = doc.get("skipped_magenta") if isinstance(doc.get("skipped_magenta"), list) else []
    return {
        "defects": defects,
        "failed_defects": int(n_failed),
        "n_failed": int(n_failed),
        "n_rolled_back": int(n_rolled),
        "n_repaired": int(n_rep),
        "n_fallback": len(fallback_defects),
        "fallback_reasons": fallback_reasons,
        "n_kept_defects": int(n_kept),
        "skipped_magenta": skipped,
        "seed_mode": str(doc.get("seed_mode", "texture_magenta") or "texture_magenta"),
        "raw": doc,
    }


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _write_failure_summary(
    run_dir: Path,
    capture: str,
    messages: Sequence[str],
    from_stage: str,
    scale_doc: dict[str, Any] | None = None,
    scale_factor: float | None = None,
) -> None:
    out_dir = run_dir / "out"
    summary_path = out_dir / "run_summary.json"
    existing = _load_json(summary_path) or {}
    now = utc_now()
    run_id = existing.get("run_id") or run_dir.name
    summary = {
        "schema_version": "1.0",
        "run_id": run_id,
        "capture": existing.get("capture") or capture or "",
        "tag": existing.get("tag", "default"),
        "created_utc": existing.get("created_utc") or now,
        "updated_utc": now,
        "overall_status": "FAILED",
        "git": existing.get("git") or {},
        "ticket": existing.get("ticket") or {},
        "paths": existing.get("paths") or {
            "run_dir": str(run_dir),
            "work_dir": str(run_dir / "work"),
            "images_dir": "",
            "records_dir": str(run_dir / "out" / "records"),
            "renders_dir": str(run_dir / "out" / "renders"),
            "sherds_dir": str(run_dir / "work" / "patched"),
        },
        "options": existing.get("options") or {"from_stage": from_stage},
        "stages": dict(existing.get("stages") or {}),
        "scale": existing.get("scale"),
        "defects": existing.get("defects") or {},
    }
    stages = summary["stages"]
    stages["post"] = StageState(
        state="FAILED",
        exit_code=1,
        finished_utc=now,
        gate_status="FAIL",
        gate_messages=list(messages),
        artifacts=[],
    ).model_dump(mode="json")
    try:
        RunSummary.model_validate(summary)
        atomic_write_json(summary_path, summary)
    except Exception:
        # Failure reporting must never mask the original hard-stop.
        pass


def _summary_scale(
    capture: str,
    scale_doc: dict[str, Any] | None,
    factor: float,
    sidecar: Path,
) -> ScaleProvenance:
    doc = scale_doc or {}
    mode = doc.get("mode") or doc.get("plate")
    if not isinstance(mode, str) or mode not in ("blue", "gray", "board"):
        try:
            from .runner import resolve_plate  # noqa: PLC0415

            resolved = resolve_plate(capture or "", "auto")
        except Exception:
            resolved = config.detect_plate(capture or "")
        if resolved in ("blue", "gray", "board"):
            mode = resolved
        else:
            mode = "blue"
    measured = doc.get("measured") if isinstance(doc.get("measured"), dict) else {}
    disagreement = doc.get("disagreement_pct")
    if disagreement is None and isinstance(measured.get("disagreement"), (int, float)):
        disagreement = float(measured["disagreement"]) * 100.0
    sparse_rejected = doc.get("sparse_rejected_pct")
    return ScaleProvenance(
        mode=mode,
        accepted=True,
        mm_per_unit=float(factor),
        source=str(doc.get("source", "")),
        caveat=doc.get("caveat"),
        disagreement_pct=float(disagreement) if isinstance(disagreement, (int, float)) else None,
        sparse_rejected_pct=float(sparse_rejected) if isinstance(sparse_rejected, (int, float)) else None,
        sidecar_path=str(sidecar),
    )


# --------------------------------------------------------------------------- planning / dry-run
def _planned_commands(
    run_dir: Path,
    tools: dict[str, str],
    from_stage: str,
    scale_factor: float | None,
    patch_factor: float | None,
    config_path: str | None,
    cleanup_enabled: bool,
) -> list[str]:
    work = run_dir / "work"
    dense = work / "dense"
    texture_work = work / "texture_cpu_work"
    texture_final = work / "texture_mm_final"
    source_obj = texture_final / "refined_textured_source.obj"
    scaled_obj = texture_final / "refined_textured_mm.obj"
    split_dir = work / "split_sherds_mm"
    patched_dir = work / "patched"
    sherd_texture_work = work / "sherd_texture_work"
    textured_sherds_dir = work / "textured_sherds"
    factor = scale_factor if scale_factor is not None else 1.0
    pfactor = patch_factor if patch_factor is not None else 1.0
    lines: list[str] = []
    start = STAGE_ORDER.index(from_stage) if from_stage in STAGE_ORDER else 0
    if start <= 0:
        lines.append("[dry-run] " + shlex.join([
            tools["interface_colmap"], "-w", str(texture_work), "-i", str(dense),
            "-o", str(texture_work / "cameras.mvs"),
            "--image-folder", str(texture_work / "images"), "--max-threads", "8",
        ]))
        lines.append("[dry-run] " + shlex.join([
            tools["texture_mesh"], "-w", str(texture_work),
            "-i", str(texture_work / "cameras.mvs"),
            "-m", str(dense / "scene_refined_mesh.ply"),
            "-o", str(source_obj), "--export-type", "obj",
            *LOCKED_TEXTURE_FLAGS,
        ]))
        lines.append(f"[dry-run] scale_obj_preserve {source_obj} -> {scaled_obj} mm_per_unit={factor}")
    if start <= 1:
        lines.append("[dry-run] " + shlex.join([
            sys.executable, tools["split_sherds"],
            "--mesh", str(work / "mesh_mm" / "scene_refined_mesh_mm.ply"),
            "--out", str(split_dir), *SPLIT_LOCKED_FLAGS,
        ]))
    if start <= 2:
        patch_cmd = [
            sys.executable, tools["patch_clamp_holes"],
            "--in-dir", str(split_dir), "--out-dir", str(patched_dir),
            "--glob", "sherd_*.ply", "--mm-per-unit", f"{pfactor:g}",
            "--textured-obj", str(scaled_obj), "--seed-mode", "auto",
            "--textured-mm-per-unit", "1.0",
        ]
        if config_path:
            patch_cmd += ["--config", str(config_path)]
        lines.append("[dry-run] " + shlex.join(patch_cmd))
    if start <= 3:
        lines.append("[dry-run] " + shlex.join([
            tools["texture_mesh"], "-w", str(texture_work),
            "-i", str(texture_work / "cameras.mvs"),
            "-m", str(sherd_texture_work / "patched_scene_source.ply"),
            "-o", str(sherd_texture_work / "patched_scene_textured.obj"),
            "--export-type", "obj",
            *CLEAN_TEXTURE_FLAGS,
        ]))
        lines.append(f"[dry-run] split + magenta-inpaint + scale -> {textured_sherds_dir} (removes {sherd_texture_work})")
    lines.append("[dry-run] QA renders -> " + str(run_dir / "out" / "renders"))
    lines.append("[dry-run] atomic write " + str(run_dir / "out" / "qa_manifest.json") + " and " + str(run_dir / "out" / "run_summary.json"))
    if cleanup_enabled:
        lines.append("[dry-run] depth-map cleanup: remove only *.dmap under " + str(dense) + " after all verification checks")
    else:
        lines.append("[dry-run] depth-map cleanup skipped: remove_depth_maps=False")
    return lines


# --------------------------------------------------------------------------- main runner
def run_postprocess(
    run_dir: str | os.PathLike[str],
    *,
    config_path: str | None = None,
    capture: str | None = None,
    from_stage: str = "texture",
    dry_run: bool = False,
    args: argparse.Namespace | None = None,
) -> int:
    run_root = Path(run_dir).resolve()
    if from_stage not in STAGE_ORDER:
        raise ValueError(f"unknown --from stage {from_stage!r}; choose one of {STAGE_ORDER}")
    try:
        cfg = _load_yaml(config_path)
    except RuntimeError as exc:
        print(f"HARD STOP: {exc}", file=sys.stderr)
        return 1
    tools = resolve_tools(cfg, args)
    cleanup_enabled = remove_depth_maps_enabled(cfg, explicit_config=bool(config_path))
    work = run_root / "work"
    dense = work / "dense"
    texture_work = work / "texture_cpu_work"
    texture_final = work / "texture_mm_final"
    split_dir = work / "split_sherds_mm"
    patched_dir = work / "patched"
    sherd_texture_work = work / "sherd_texture_work"
    textured_sherds_dir = work / "textured_sherds"
    out_dir = run_root / "out"
    renders_dir = out_dir / "renders"
    records_dir = out_dir / "records"
    source_obj = texture_final / "refined_textured_source.obj"
    scaled_obj = texture_final / "refined_textured_mm.obj"
    sidecar = scale_sidecar_path(run_root)

    scale_ok, scale_factor, scale_doc, scale_messages = validate_metric_scale(run_root)
    pfactor = patch_mm_per_unit(scale_doc or {}, scale_factor) if scale_ok and scale_factor else None

    if dry_run:
        for line in _planned_commands(
            run_root, tools, from_stage, scale_factor, pfactor, config_path, cleanup_enabled,
        ):
            print(line)
        if not scale_ok:
            print("[dry-run] NOTE scale sidecar check would HARD STOP: " + "; ".join(scale_messages))
        return 0

    if not scale_ok:
        msg = "HARD STOP: metric scale sidecar invalid: " + "; ".join(scale_messages)
        print(msg, file=sys.stderr)
        _write_failure_summary(run_root, capture or "", [msg], from_stage)
        return 1

    start = STAGE_ORDER.index(from_stage)
    gate_messages: list[str] = []
    patch_rc = 0
    saved_cwd = Path.cwd()
    try:
        # ---------------- texture stage ----------------
        if start <= 0:
            texture_work.mkdir(parents=True, exist_ok=True)
            texture_final.mkdir(parents=True, exist_ok=True)
            renders_dir.mkdir(parents=True, exist_ok=True)
            records_dir.mkdir(parents=True, exist_ok=True)
            images_link = texture_work / "images"
            _stage_texture_images(dense, images_link)
            interface_cmd = [
                tools["interface_colmap"], "-w", str(texture_work), "-i", str(dense),
                "-o", str(texture_work / "cameras.mvs"),
                "--image-folder", str(images_link), "--max-threads", "8",
            ]
            proc = _run_command(interface_cmd, cwd=config.REPO_ROOT)
            if proc.returncode != 0:
                msg = f"HARD STOP: InterfaceCOLMAP exited {proc.returncode}"
                gate_messages.append(msg)
                print(msg + ((proc.stderr or proc.stdout or "").strip() and ": " + (proc.stderr or proc.stdout or "").strip()[:500]), file=sys.stderr)
                _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                return 1
            texture_cmd = [
                tools["texture_mesh"], "-w", str(texture_work),
                "-i", str(texture_work / "cameras.mvs"),
                "-m", str(dense / "scene_refined_mesh.ply"),
                "-o", str(source_obj), "--export-type", "obj",
                *LOCKED_TEXTURE_FLAGS,
            ]
            proc = _run_command(texture_cmd, cwd=config.REPO_ROOT)
            if proc.returncode != 0:
                msg = f"HARD STOP: TextureMesh exited {proc.returncode}"
                gate_messages.append(msg)
                print(msg, file=sys.stderr)
                _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                return 1
            mtl, atlas = find_mtl_and_atlas(source_obj)
            faces = _count_obj_faces(source_obj)
            if atlas is None or not atlas.is_file() or atlas.stat().st_size == 0:
                msg = "HARD STOP: texture atlas missing or empty" + (f": {atlas}" if atlas else "")
                gate_messages.append(msg)
                print(msg, file=sys.stderr)
                _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                return 1
            tex_gate = gates.check_texture_output(obj=source_obj, mtl=mtl, atlas=atlas, faces=faces)
            gate_messages.append(f"texture: {faces} faces; " + ("; ".join(tex_gate.messages) if tex_gate.messages else tex_gate.status))
            if not tex_gate.ok:
                msg = "HARD STOP: texture output invalid: " + "; ".join(tex_gate.messages)
                gate_messages.append(msg)
                print(msg, file=sys.stderr)
                _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                return 1
            scale_obj_preserve(source_obj, scaled_obj, float(scale_factor))
            scaled_mtl, scaled_atlas = find_mtl_and_atlas(scaled_obj)
            if scaled_mtl is None:
                scaled_mtl = mtl
            if scaled_atlas is None:
                scaled_atlas = atlas
            scaled_faces = _count_obj_faces(scaled_obj)
            scaled_gate = gates.check_texture_output(
                obj=scaled_obj, mtl=scaled_mtl, atlas=scaled_atlas, faces=scaled_faces, mm_scaled=True,
            )
            if not scaled_gate.ok:
                msg = "HARD STOP: mm-scaled texture output invalid: " + "; ".join(scaled_gate.messages)
                gate_messages.append(msg)
                print(msg, file=sys.stderr)
                _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                return 1
            gate_messages.append(f"scale_obj_preserve: {scaled_faces} faces, mm_per_unit={scale_factor}")
        # ---------------- split stage ----------------
        if start <= 1:
            split_gate = gates.check_split_output(parent_scale_json=sidecar)
            if not split_gate.ok:
                msg = "HARD STOP: split parent scale record invalid: " + "; ".join(split_gate.messages)
                gate_messages.append(msg)
                print(msg, file=sys.stderr)
                _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                return 1
            split_cmd = [
                sys.executable, tools["split_sherds"],
                "--mesh", str(work / "mesh_mm" / "scene_refined_mesh_mm.ply"),
                "--out", str(split_dir),
                *SPLIT_LOCKED_FLAGS,
            ]
            proc = _run_command(split_cmd, cwd=config.REPO_ROOT)
            if proc.returncode != 0:
                msg = f"HARD STOP: split_sherds.py exited {proc.returncode}"
                gate_messages.append(msg)
                print(msg, file=sys.stderr)
                _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                return 1
            kept = _count_split_components(split_dir)
            split_check = gates.check_split_output(
                sherds_dir=split_dir, parent_scale_json=sidecar, kept_components=kept,
            )
            gate_messages.append(f"split_sherds: {kept} kept component(s)")
            if not split_check.ok:
                msg = "HARD STOP: split output invalid: " + "; ".join(split_check.messages)
                gate_messages.append(msg)
                print(msg, file=sys.stderr)
                _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                return 1

        # ---------------- patch stage ----------------
        if start <= 2:
            split_dir.mkdir(parents=True, exist_ok=True)
            patched_dir.mkdir(parents=True, exist_ok=True)
            patch_cmd = [
                sys.executable, tools["patch_clamp_holes"],
                "--in-dir", str(split_dir),
                "--out-dir", str(patched_dir),
                "--glob", "sherd_*.ply",
                "--mm-per-unit", f"{pfactor:g}" if pfactor is not None else "1.0",
                "--textured-obj", str(scaled_obj),
                "--seed-mode", "auto",
                "--textured-mm-per-unit", "1.0",
            ]
            if config_path:
                patch_cmd += ["--config", str(config_path)]
            elif Path(DEFAULT_PIPELINE_CONFIG).is_file():
                patch_cmd += ["--config", DEFAULT_PIPELINE_CONFIG]
            try:
                proc = _run_command(patch_cmd, cwd=config.REPO_ROOT)
                patch_rc = int(proc.returncode)
            except OSError as exc:
                patch_rc = 1
                gate_messages.append(f"patch_clamp_holes.py could not start: {exc}")
            gate_messages.append(f"patch_clamp_holes.py exit code {patch_rc}")
            if patch_rc not in (0, 3):
                msg = f"HARD STOP: patch_clamp_holes.py exited {patch_rc} (outside (0, 3))"
                gate_messages.append(msg)
                print(msg, file=sys.stderr)
                _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                return 1
            if patch_rc == 3:
                gate_messages.append("patch_clamp_holes.py exit 3: clean rollback on one or more holes (NEEDS_EYE)")
        else:
            # Resuming directly at retexture/QA: read the existing patch report exit code if any.
            patch_json_probe = sorted(patched_dir.glob("*_patched.json")) if patched_dir.is_dir() else []
            patch_rc = 3 if (patch_json_probe and any((_load_json(p) or {}).get("failed_defects") for p in patch_json_probe)) else 0

        # ---------------- clean per-sherd retexture stage ----------------
        if start <= STAGE_ORDER.index("retexture"):
            has_dense_images = (dense / "images").is_dir() and any(
                p.is_file() for p in (dense / "images").iterdir()
            )
            if not has_dense_images:
                if from_stage == "retexture":
                    msg = f"HARD STOP: dense/images missing for --from retexture ({dense / 'images'})"
                    gate_messages.append(msg)
                    print(msg, file=sys.stderr)
                    _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                    return 1
                gate_messages.append("sherd_texture skipped: dense/images missing")
            else:
                patched_for_tex = sorted(p for p in patched_dir.glob("sherd_*_patched.ply") if p.is_file()) if patched_dir.is_dir() else []
                if not patched_for_tex:
                    msg = f"HARD STOP: no patched sherd PLYs found in {patched_dir}"
                    gate_messages.append(msg)
                    print(msg, file=sys.stderr)
                    _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                    return 1
                texture_work.mkdir(parents=True, exist_ok=True)
                sherd_texture_work.mkdir(parents=True, exist_ok=True)
                _stage_texture_images(dense, texture_work / "images")
                cameras_mvs = texture_work / "cameras.mvs"
                if not cameras_mvs.is_file() or cameras_mvs.stat().st_size == 0:
                    interface_cmd = [
                        tools["interface_colmap"], "-w", str(texture_work), "-i", str(dense),
                        "-o", str(cameras_mvs),
                        "--image-folder", str(texture_work / "images"), "--max-threads", "8",
                    ]
                    proc = _run_command(interface_cmd, cwd=config.REPO_ROOT)
                    if proc.returncode != 0:
                        msg = f"HARD STOP: InterfaceCOLMAP (retexture) exited {proc.returncode}"
                        gate_messages.append(msg)
                        print(msg, file=sys.stderr)
                        _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                        return 1
                combined_ply = sherd_texture_work / "patched_scene_source.ply"
                combined_obj = sherd_texture_work / "patched_scene_textured.obj"
                V_all, comp_ranges = _write_combined_unscaled_ply(patched_for_tex, float(scale_factor), combined_ply)
                retex_cmd = [
                    tools["texture_mesh"], "-w", str(texture_work),
                    "-i", str(cameras_mvs),
                    "-m", str(combined_ply),
                    "-o", str(combined_obj),
                    "--export-type", "obj",
                    *CLEAN_TEXTURE_FLAGS,
                ]
                proc = _run_command(retex_cmd, cwd=config.REPO_ROOT)
                if proc.returncode != 0:
                    msg = f"HARD STOP: TextureMesh (retexture) exited {proc.returncode}"
                    gate_messages.append(msg)
                    print(msg + ((proc.stderr or proc.stdout or "").strip() and ": " + (proc.stderr or proc.stdout or "").strip()[:500]), file=sys.stderr)
                    _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                    return 1
                _, r_atlas = find_mtl_and_atlas(combined_obj)
                if r_atlas is None or not r_atlas.is_file() or r_atlas.stat().st_size == 0:
                    msg = "HARD STOP: retexture atlas missing or empty" + (f": {r_atlas}" if r_atlas else "")
                    gate_messages.append(msg)
                    print(msg, file=sys.stderr)
                    _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                    return 1
                # Identify base-plate stems so we keep them as TextureMesh occluders
                # during raycasting, but exclude them from work/textured_sherds/.
                plate_ref_obj = scaled_obj if scaled_obj.is_file() else combined_obj
                plate_stems = _detect_plate_stems(patched_for_tex, split_dir, plate_ref_obj)
                exported_tex, tex_stats = _split_and_export_textured_sherds(
                    combined_obj, V_all, comp_ranges, float(scale_factor),
                    textured_sherds_dir, patched_dir,
                    exclude_stems=plate_stems,
                )
                if not exported_tex:
                    msg = "HARD STOP: retexture exported 0 sherds"
                    gate_messages.append(msg)
                    print(msg, file=sys.stderr)
                    _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
                    return 1
                shutil.rmtree(sherd_texture_work, ignore_errors=True)
                gate_messages.append(
                    f"retexture: {tex_stats['n_sherds_textured']} clay sherd(s) "
                    f"({tex_stats.get('n_plates_excluded', 0)} plate(s) excluded), "
                    f"{tex_stats['n_atlases']} per-sherd atlas(es) "
                    f"(fill {tex_stats.get('min_fill_pct', 0.0):.1f}-{tex_stats.get('mean_fill_pct', 0.0):.1f}%), "
                    f"map={tex_stats['mapping_mode']}, "
                    f"magenta px {tex_stats['magenta_before_px']}->{tex_stats['magenta_after_px']}, "
                    f"black={tex_stats['near_black_pct']:.2f}%, white={tex_stats['near_white_pct']:.2f}%"
                )

        # ---------------- QA / manifests ----------------
        out_dir.mkdir(parents=True, exist_ok=True)
        renders_dir.mkdir(parents=True, exist_ok=True)
        records_dir.mkdir(parents=True, exist_ok=True)
        before_files = sorted(p for p in split_dir.glob("sherd_*.ply") if p.is_file()) if split_dir.is_dir() else []
        if not before_files:
            before_files = sorted(p for p in split_dir.glob("*.ply") if p.is_file()) if split_dir.is_dir() else []
        if not before_files:
            msg = "HARD STOP: 0 kept split components in " + str(split_dir)
            gate_messages.append(msg)
            print(msg, file=sys.stderr)
            _write_failure_summary(run_root, capture or "", gate_messages, from_stage, scale_doc, scale_factor)
            return 1
        mesh_stats_by_stem: dict[str, dict[str, Any]] = {}
        for before in before_files:
            stem = before.stem
            mesh_stats_by_stem[stem] = mesh_stats(before)
        texture_stats: dict[str, dict[str, Any]] = {stem: {"mean_bgr": [0.0, 0.0, 0.0], "mag_faces": 0, "dark_luma_faces": 0} for stem in mesh_stats_by_stem}
        if scaled_obj.is_file():
            try:
                _, atlas = find_mtl_and_atlas(scaled_obj)
                texture_stats = compute_component_texture_stats(scaled_obj, mesh_stats_by_stem, atlas)
            except Exception as exc:  # noqa: BLE001
                gate_messages.append(f"texture sampling skipped: {exc}")

        sherds: list[SherdQA] = []
        defects_summary = DefectSummary(patch_exit_code=patch_rc)
        defects_summary.n_components = len(before_files)
        for before in before_files:
            stem = before.stem
            sherd_id = "_".join(stem.split("_")[:2])
            patched_ply = patched_dir / f"{stem}_patched.ply"
            patch_json_path = patched_dir / f"{stem}_patched.json"
            patched_scale_json = patched_dir / f"{stem}_patched.scale.json"
            before_stats = mesh_stats_by_stem.get(stem) or mesh_stats(before)
            if patched_ply.is_file():
                after_stats = mesh_stats(patched_ply)
            else:
                after_stats = dict(before_stats)
            patch_doc = _load_json(patch_json_path)
            pdata = _patch_json_data(patch_doc, patch_rc)
            mean_bgr = texture_stats.get(stem, {}).get("mean_bgr", [0.0, 0.0, 0.0])
            extent = after_stats.get("extent_mm") or before_stats.get("extent_mm") or [0.0, 0.0, 0.0]
            watertight_after = bool(after_stats.get("watertight", False))
            try:
                plate_result = classify_component(mean_bgr, extent, watertight_after)
            except Exception:
                plate_result = {"is_plate_guess": False, "role_guess": "SHERD", "plate_reason": ""}
            is_plate = bool(plate_result.get("is_plate_guess", False))
            role = plate_result.get("role_guess", "PLATE" if is_plate else "SHERD")
            badge = "PASS"
            reasons: list[str] = []
            if not is_plate:
                if not watertight_after:
                    reasons.append("non_watertight")
                if int(after_stats.get("non_manifold_edges", 0)) > 0:
                    reasons.append(f"non_manifold_edges={int(after_stats['non_manifold_edges'])}")
                if int(after_stats.get("boundary_edges", 0)) > 0:
                    reasons.append(f"boundary_edges={int(after_stats['boundary_edges'])}")
                if int(after_stats.get("duplicate_faces", 0)) > 0:
                    reasons.append(f"duplicate_faces={int(after_stats['duplicate_faces'])}")
                if int(pdata["n_rolled_back"]) > 0:
                    reasons.append(f"n_rolled_back={int(pdata['n_rolled_back'])}")
                if int(pdata["n_failed"]) > 0:
                    reasons.append(f"n_failed={int(pdata['n_failed'])}")
                if int(pdata.get("n_fallback", 0)) > 0:
                    fb_r = ",".join(pdata.get("fallback_reasons") or ["unknown"])
                    reasons.append(f"fallback_fill={int(pdata['n_fallback'])} ({fb_r})")
                if int(pdata["n_rolled_back"]) > 0 or int(pdata["n_failed"]) > 0 or not watertight_after or int(after_stats.get("non_manifold_edges", 0)) > 0:
                    badge = "NEEDS_EYE"
                elif int(after_stats.get("duplicate_faces", 0)) > 0 or int(pdata.get("n_fallback", 0)) > 0:
                    badge = "WARN"
                from .isolate import detect_suspected_wing_mismatch  # noqa: PLC0415

                is_wing, _wing_why = detect_suspected_wing_mismatch(
                    after_stats, pdata, before_stats=before_stats
                )
                if is_wing:
                    rid_hint = _run_id_from_selected(run_root, before_files)
                    reasons.append(f"suspected_wing_mismatch (try: recon isolate {rid_hint} {sherd_id})")
                    badge = "NEEDS_EYE"
            # Per-sherd renders: show patched mesh when available so repaired holes show 0 open edges.
            render_stats = after_stats if patched_ply.is_file() else before_stats
            renders = render_sherd_plots(
                run_root, renders_dir, sherd_id, render_stats,
                pdata["defects"], pdata["skipped_magenta"],
                texture_stats.get(stem, {}).get("dark_luma_faces", 0),
            )
            quality = patch_quality_metrics(
                patched_ply if patched_ply.is_file() else None,
                int(before_stats.get("vertices", 0)),
                patch_doc,
            )
            tex_obj_path = textured_sherds_dir / f"{stem}_patched.obj"
            tex_mtl_path = textured_sherds_dir / f"{stem}_patched.mtl"
            tex_atlas_path: Path | None = None
            if tex_mtl_path.is_file():
                tex_mats = _parse_mtl_materials(tex_mtl_path)
                if tex_mats:
                    cand_a = next(iter(tex_mats.values()))
                    if cand_a.is_file():
                        tex_atlas_path = cand_a
            sherd = SherdQA(
                sherd_id=sherd_id,
                stem=stem,
                is_plate_guess=is_plate,
                role_guess=role,
                badge=badge,
                badge_reasons=reasons,
                before_ply=_relpath(before, run_root),
                patched_ply=_relpath(patched_ply, run_root) if patched_ply.is_file() else None,
                textured_obj=_relpath(tex_obj_path, run_root) if tex_obj_path.is_file() else None,
                textured_mtl=_relpath(tex_mtl_path, run_root) if tex_mtl_path.is_file() else None,
                textured_atlas=_relpath(tex_atlas_path, run_root) if tex_atlas_path is not None else None,
                scale_json=_relpath(patched_scale_json, run_root) if patched_scale_json.is_file() else None,
                patch_json=_relpath(patch_json_path, run_root) if patch_json_path.is_file() else None,
                vertices_before=int(before_stats.get("vertices", 0)),
                faces_before=int(before_stats.get("faces", 0)),
                vertices_after=int(after_stats.get("vertices", 0)),
                faces_after=int(after_stats.get("faces", 0)),
                watertight_before=bool(before_stats.get("watertight", False)),
                watertight_after=watertight_after,
                non_manifold_edges=int(after_stats.get("non_manifold_edges", 0)),
                duplicate_faces=int(after_stats.get("duplicate_faces", 0)),
                extent_mm=[float(x) for x in extent],
                seed_mode=pdata["seed_mode"],
                mag_faces=int(texture_stats.get(stem, {}).get("mag_faces", 0)),
                n_kept_defects=int(pdata["n_kept_defects"]),
                n_repaired=int(pdata["n_repaired"]),
                n_failed=int(pdata["n_failed"]),
                n_rolled_back=int(pdata["n_rolled_back"]),
                patch_quality=quality,
                renders=renders,
            )
            sherds.append(sherd)
            if is_plate:
                defects_summary.n_plate_components += 1
            else:
                defects_summary.n_sherds += 1
                if not watertight_after:
                    defects_summary.n_non_watertight_sherds += 1
                if int(after_stats.get("duplicate_faces", 0)) > 0:
                    defects_summary.n_duplicate_face_sherds += 1
            defects_summary.total_kept += int(pdata["n_kept_defects"])
            defects_summary.total_repaired += int(pdata["n_repaired"])
            defects_summary.total_failed += int(pdata["n_failed"])
            defects_summary.total_rolled_back += int(pdata["n_rolled_back"])
            defects_summary.total_skipped_magenta += len(pdata["skipped_magenta"])

        scene_renders = render_scene_plots(run_root, renders_dir)
        tex_overview = renders_dir / "textured_sherds_overview.png"
        if textured_sherds_dir.is_dir() and _render_textured_sherds_overview(textured_sherds_dir, sherds, tex_overview):
            scene_renders.textured_overview = f"out/renders/{tex_overview.name}"
        if any(s.badge == "NEEDS_EYE" for s in sherds) or patch_rc == 3:
            overall_badge = "NEEDS_EYE"
        elif any(s.badge == "FAIL" for s in sherds):
            overall_badge = "FAIL"
        elif any(s.badge == "WARN" for s in sherds):
            overall_badge = "WARN"
        else:
            overall_badge = "PASS"
        manifest = QAManifest(
            run_id=_run_id_from_selected(run_root, before_files),
            capture=capture or "",
            overall_badge=overall_badge,
            scene_renders=scene_renders,
            sherds=sherds,
            visual_qa_bundle=None,
        )
        manifest_path = out_dir / "qa_manifest.json"
        atomic_write_json(manifest_path, manifest)
        qa_written = manifest_path.is_file() and manifest_path.stat().st_size > 0

        # ---------------- summary + cleanup ----------------
        summary_path = out_dir / "run_summary.json"
        existing = _load_json(summary_path) or {}
        now = utc_now()
        run_id = existing.get("run_id") or manifest.run_id
        summary_doc = {
            "schema_version": "1.0",
            "run_id": run_id,
            "capture": existing.get("capture") or capture or "",
            "tag": existing.get("tag", "default"),
            "created_utc": existing.get("created_utc") or now,
            "updated_utc": now,
            "overall_status": overall_badge if overall_badge != "FAIL" else "FAILED",
            "git": existing.get("git") or {},
            "ticket": existing.get("ticket") or {},
            "paths": existing.get("paths") or {
                "run_dir": str(run_root),
                "work_dir": str(work),
                "images_dir": "",
                "records_dir": str(records_dir),
                "renders_dir": str(renders_dir),
                "sherds_dir": str(patched_dir),
            },
            "options": existing.get("options") or {"from_stage": from_stage},
            "stages": dict(existing.get("stages") or {}),
            "scale": _summary_scale(existing.get("capture") or capture or "", scale_doc, float(scale_factor), sidecar).model_dump(mode="json"),
            "defects": defects_summary.model_dump(mode="json"),
        }
        # Depth-map cleanup: only after every verification check passed.
        dense_mesh = dense / "scene_refined_mesh.ply"
        refined_gate = gates.check_refined_mesh(dense_mesh)
        removed = 0
        freed = 0
        cleanup_allowed = bool(
            cleanup_enabled
            and scale_ok
            and refined_gate.ok
            and patch_rc in (0, 3)
            and qa_written
        )
        if cleanup_allowed:
            removed, freed, cleanup_msgs = remove_depth_maps(dense, enabled=True)
        else:
            reasons_cleanup: list[str] = []
            if not cleanup_enabled:
                reasons_cleanup.append("remove_depth_maps=False")
            if not scale_ok:
                reasons_cleanup.append("scale not accepted")
            if not refined_gate.ok:
                reasons_cleanup.extend(refined_gate.messages)
            if patch_rc not in (0, 3):
                reasons_cleanup.append(f"patch exit {patch_rc}")
            if not qa_written:
                reasons_cleanup.append("qa_manifest.json not written")
            cleanup_msgs = ["depth-map cleanup skipped: " + "; ".join(reasons_cleanup or ["verification failed"])]
        gate_messages.extend(cleanup_msgs)
        stage_gate_status = "PASS"
        if overall_badge == "NEEDS_EYE":
            stage_gate_status = "NEEDS_EYE"
        elif overall_badge == "WARN":
            stage_gate_status = "WARN"
        elif overall_badge == "FAIL":
            stage_gate_status = "FAIL"
        artifacts = [
            _relpath(manifest_path, run_root),
            _relpath(summary_path, run_root),
        ]
        summary_doc["stages"]["post"] = StageState(
            job_id=os.environ.get("SLURM_JOB_ID") or ((existing.get("stages") or {}).get("post") or {}).get("job_id"),
            state="COMPLETED",
            exit_code=0,
            finished_utc=now,
            gate_status=stage_gate_status,
            gate_messages=list(gate_messages),
            artifacts=artifacts,
        ).model_dump(mode="json")
        RunSummary.model_validate(summary_doc)
        atomic_write_json(summary_path, summary_doc)
        print(f"post done: {len(sherds)} components, overall={overall_badge}, patch_rc={patch_rc}, depth_maps_removed={removed}, bytes={freed}")
        return 0
    finally:
        # Nothing here deletes out/, work/patched/, work/split_sherds_mm/ or Rabati2025/.
        os.chdir(saved_cwd)


def _run_id_from_selected(run_root: Path, before_files: Sequence[Path]) -> str:
    existing = _load_json(run_root / "out" / "run_summary.json") or {}
    if isinstance(existing.get("run_id"), str) and existing["run_id"]:
        return existing["run_id"]
    return run_root.name


def _count_obj_faces(obj_path: Path) -> int:
    try:
        with obj_path.open("r", encoding="utf-8", errors="ignore") as fh:
            return sum(1 for line in fh if line.lstrip().startswith("f "))
    except OSError:
        return 0


def _count_split_components(split_dir: Path) -> int:
    if not split_dir.is_dir():
        return 0
    manifest = _load_json(split_dir / "manifest.json")
    if manifest and isinstance(manifest.get("summary"), dict):
        kept = manifest["summary"].get("kept_components")
        if isinstance(kept, int):
            return kept
    files = list(split_dir.glob("sherd_*.ply")) + list(split_dir.glob("sherd_*.obj"))
    if files:
        return len(files)
    return sum(1 for p in split_dir.glob("*.ply") if p.is_file())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recon.postprocess",
        description="Consolidated Spartan post-processing runner (texture/split/patch/QA/depth cleanup).",
    )
    parser.add_argument("--run-dir", required=True, help="Run directory under Photogrammetry/runs/<runid>")
    parser.add_argument("--config", default=None, help="Pipeline YAML config (openmvs.cleanup.remove_depth_maps etc.)")
    parser.add_argument("--capture", default=None, help="Capture path, e.g. 16062025/A01")
    parser.add_argument("--from", dest="from_stage", choices=list(STAGE_ORDER), default="texture", help="Start stage")
    parser.add_argument("--dry-run", action="store_true", dest="dry_run", help="Print planned commands without running them")
    parser.add_argument("--interface-colmap", default=None, help="Override InterfaceCOLMAP binary (tests)")
    parser.add_argument("--texture-mesh", default=None, help="Override TextureMesh binary (tests)")
    parser.add_argument("--split-sherds", default=None, help="Override split_sherds.py path (tests)")
    parser.add_argument("--patch-clamp-holes", default=None, help="Override patch_clamp_holes.py path (tests)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_postprocess(
            args.run_dir,
            config_path=args.config,
            capture=args.capture,
            from_stage=args.from_stage,
            dry_run=args.dry_run,
            args=args,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"HARD STOP: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
