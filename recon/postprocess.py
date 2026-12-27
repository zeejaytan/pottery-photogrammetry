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

SPLIT_LOCKED_FLAGS = ["--no-bridge-break", "--min-faces", "5000", "--max-elongation", "25.0"]
STAGE_ORDER = ("texture", "split", "patch", "qa")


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
        stats["non_manifold_edges"] = int(np.sum(counts != 2))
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
def _reuse_or_render_png(target: Path, title: str, run_dir: Path, data: dict[str, Any] | None = None) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 0:
        return target
    # Gracefully reuse existing plots stored in records/ or the run root.
    for candidate in (
        run_dir / "out" / "records" / target.name,
        run_dir / target.name,
        run_dir / "work" / target.name,
    ):
        if candidate.is_file() and candidate.stat().st_size > 0:
            shutil.copy2(candidate, target)
            return target
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, ax = plt.subplots(figsize=(4.5, 3.5), dpi=90)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    data = data or {}
    V = data.get("V")
    if V is not None and len(V):
        try:
            import numpy as np  # noqa: PLC0415

            arr = np.asarray(V, dtype=np.float64)
            ax.scatter(arr[:, 0], arr[:, 1], s=1, c=arr[:, 2], cmap="viridis")
            ax.set_aspect("equal", adjustable="datalim")
        except Exception:
            ax.text(0.5, 0.5, title, ha="center", va="center")
    else:
        detail = data.get("detail", "rendered by recon.postprocess")
        ax.text(0.5, 0.5, f"{title}\n{detail}", ha="center", va="center", fontsize=8)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def render_scene_plots(run_dir: Path, renders_dir: Path) -> SceneRenders:
    names = {
        "camera_ring": "sfm_camera_ring.png",
        "sam3_overlays": "sam3_overlays_sample.png",
        "base_dense_face": "base_dense_face.png",
        "base_dense_side": "base_dense_side.png",
        "scene_photo_overview": "scene_photo_overview.png",
    }
    for key, fname in names.items():
        _reuse_or_render_png(renders_dir / fname, key.replace("_", " "), run_dir)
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
    _reuse_or_render_png(overview, f"{sherd_id} overview", run_dir, before_stats)
    renders = SherdRenders(overview=f"out/renders/{overview.name}")
    for i, defect in enumerate(defects):
        if defect.get("failed"):
            continue
        outcome = str(defect.get("outcome", "")).lower()
        if defect.get("method") or outcome in ("repaired", "repaired-no-op", "trimmed"):
            fname = f"kept_closeup_{sherd_id}_{defect.get('id', i)}.png"
            _reuse_or_render_png(renders_dir / fname, f"{sherd_id} kept defect {defect.get('id', i)}", run_dir, before_stats)
            renders.kept_closeups.append(f"out/renders/{fname}")
    for i, _seed in enumerate(skipped_magenta[:24]):
        fname = f"skipped_closeup_{sherd_id}_{i}.png"
        _reuse_or_render_png(renders_dir / fname, f"{sherd_id} skipped magenta {i}", run_dir, before_stats)
        renders.skipped_closeups.append(f"out/renders/{fname}")
    if int(dark_luma_faces or 0) > 0:
        fname = f"dark_luma_closeup_{sherd_id}.png"
        _reuse_or_render_png(renders_dir / fname, f"{sherd_id} dark luma faces={dark_luma_faces}", run_dir, before_stats)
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
    repaired = [d for d in defects if isinstance(d, dict) and (str(d.get("outcome", "")) == "repaired" or (d.get("method") and not d.get("failed")))]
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
            # Resuming directly at QA: read the existing patch report exit code if any.
            patch_json_probe = sorted(patched_dir.glob("*_patched.json")) if patched_dir.is_dir() else []
            patch_rc = 3 if (patch_json_probe and any((_load_json(p) or {}).get("failed_defects") for p in patch_json_probe)) else 0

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
                if int(after_stats.get("duplicate_faces", 0)) > 0:
                    reasons.append(f"duplicate_faces={int(after_stats['duplicate_faces'])}")
                if int(pdata["n_rolled_back"]) > 0:
                    reasons.append(f"n_rolled_back={int(pdata['n_rolled_back'])}")
                if int(pdata["n_failed"]) > 0:
                    reasons.append(f"n_failed={int(pdata['n_failed'])}")
                if int(pdata["n_rolled_back"]) > 0 or int(pdata["n_failed"]) > 0 or not watertight_after or int(after_stats.get("non_manifold_edges", 0)) > 0:
                    badge = "NEEDS_EYE"
                elif int(after_stats.get("duplicate_faces", 0)) > 0:
                    badge = "WARN"
            # Per-sherd renders.
            renders = render_sherd_plots(
                run_root, renders_dir, sherd_id, before_stats,
                pdata["defects"], pdata["skipped_magenta"],
                texture_stats.get(stem, {}).get("dark_luma_faces", 0),
            )
            quality = patch_quality_metrics(
                patched_ply if patched_ply.is_file() else None,
                int(before_stats.get("vertices", 0)),
                patch_doc,
            )
            sherd = SherdQA(
                sherd_id=sherd_id,
                stem=stem,
                is_plate_guess=is_plate,
                role_guess=role,
                badge=badge,
                badge_reasons=reasons,
                before_ply=_relpath(before, run_root),
                patched_ply=_relpath(patched_ply, run_root) if patched_ply.is_file() else None,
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
