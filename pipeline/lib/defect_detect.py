"""Clamp-defect detection: visibility, protruding stubs and closed-over patches.

All geometry here is in millimetres.  hole_patch.py converts the mesh from its
reconstruction units before calling these routines and converts new vertices back.
Coordinates passed to compute_visibility are converted into the COLMAP frame using
'scale' (mm_per_unit / colmap_mm_per_unit) explicitly, never silently assumed.
"""

from __future__ import annotations

import math
import struct
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

# --------------------------------------------------------------------------------------
# Basic mesh helpers
# --------------------------------------------------------------------------------------


def compute_vertex_normals(V, F):
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    fn = np.zeros_like(V)
    if len(F) == 0:
        return fn
    a = V[F[:, 1]] - V[F[:, 0]]
    b = V[F[:, 2]] - V[F[:, 0]]
    n = np.cross(a, b)
    for k in range(3):
        np.add.at(fn, F[:, k], n)
    lens = np.linalg.norm(fn, axis=1, keepdims=True)
    good = lens[:, 0] > 1e-15
    fn[good] = fn[good] / lens[good]
    return fn


def _face_normals(V, F):
    a = V[F[:, 1]] - V[F[:, 0]]
    b = V[F[:, 2]] - V[F[:, 0]]
    n = np.cross(a, b)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    good = lens[:, 0] > 1e-15
    n[good] = n[good] / lens[good]
    n[~good] = 0.0
    return n


def compute_vertex_fold_deg(V, F):
    """Per-vertex steepest dihedral fold on any edge touching the vertex (degrees)."""
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    nv = len(np.asarray(V))
    out = np.zeros(nv, dtype=np.float64)
    if len(F) == 0:
        return out
    fn = _face_normals(np.asarray(V, dtype=np.float64), F)
    edge_faces = defaultdict(list)
    for fi, tri in enumerate(F):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append(fi)
    for (u, v), fl in edge_faces.items():
        if len(fl) != 2:
            continue
        d = float(np.dot(fn[fl[0]], fn[fl[1]]))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, d))))
        if ang > out[u]:
            out[u] = ang
        if ang > out[v]:
            out[v] = ang
    return out


def face_edge_maps(F):
    edge_faces = defaultdict(list)
    for fi, tri in enumerate(F):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append(fi)
    return edge_faces


def vertex_adjacency_arrays(V, F):
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    adj = [set() for _ in range(len(V))]
    for tri in F:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        adj[a].add(b); adj[a].add(c)
        adj[b].add(a); adj[b].add(c)
        adj[c].add(a); adj[c].add(b)
    return adj


def face_areas(V, F):
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    if len(F) == 0:
        return np.empty(0, dtype=np.float64)
    a = V[F[:, 1]] - V[F[:, 0]]
    b = V[F[:, 2]] - V[F[:, 0]]
    return 0.5 * np.linalg.norm(np.cross(a, b), axis=1)


def connected_components_vertices(vertices, adj):
    vertices = set(int(v) for v in vertices)
    comps = []
    seen = set()
    for start in vertices:
        if start in seen:
            continue
        q = [start]
        seen.add(start)
        comp = []
        while q:
            v = q.pop()
            comp.append(v)
            for w in adj[v]:
                if w in vertices and w not in seen:
                    seen.add(w)
                    q.append(w)
        comps.append(comp)
    return comps


def connected_components_faces(face_mask, F, adj_edges_blocked=None):
    """Connected components of faces, optionally not crossing blocked edge keys."""
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    nf = len(F)
    selected = [i for i in range(nf) if face_mask[i]]
    edge_faces = defaultdict(list)
    for fi in selected:
        tri = F[fi]
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append(fi)
    blocked = adj_edges_blocked or set()
    fadj = defaultdict(list)
    for key, fl in edge_faces.items():
        if key in blocked:
            continue
        for i in range(len(fl)):
            for j in range(i + 1, len(fl)):
                fadj[fl[i]].append(fl[j])
                fadj[fl[j]].append(fl[i])
    comps = []
    seen = set()
    for start in selected:
        if start in seen:
            continue
        q = [start]
        seen.add(start)
        comp = []
        while q:
            f = q.pop()
            comp.append(f)
            for g in fadj[f]:
                if g not in seen:
                    seen.add(g)
                    q.append(g)
        comps.append(comp)
    return comps


# --------------------------------------------------------------------------------------
# Local quadrics, annulus heights and local plane RMS
# --------------------------------------------------------------------------------------

def _frame_from_normal(n):
    n = np.asarray(n, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm < 1e-12:
        n = np.array([0.0, 0.0, 1.0])
    else:
        n = n / norm
    axis = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(axis, n))) > 0.9:
        axis = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, axis)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2, n


def _fit_quadric_uvw(u, v, w):
    if len(u) < 6:
        return None
    A = np.column_stack([u * u, u * v, v * v, u, v, np.ones_like(u)])
    try:
        coef = np.linalg.solve(A.T @ A, A.T @ w)
        if np.all(np.isfinite(coef)):
            return coef
    except Exception:
        pass
    try:
        coef, *_ = np.linalg.lstsq(A, w, rcond=None)
    except Exception:
        return None
    return coef


def _quadric_predict(coef, u, v):
    return coef[0] * u * u + coef[1] * u * v + coef[2] * v * v + coef[3] * u + coef[4] * v + coef[5]


def _robust_quadric_fit(u, v, w, threshold=0.35, rng=None):
    coef = _fit_quadric_uvw(u, v, w)
    if coef is None:
        return None, 0.0, 0, len(u)
    pred = _quadric_predict(coef, u, v)
    res = w - pred
    n = len(u)
    # Initial inliers from a robust scale of residuals.
    med = float(np.median(res))
    mad = float(np.median(np.abs(res - med)))
    thr = max(0.15, min(threshold, 3.5 * 1.4826 * mad if mad > 0 else threshold))
    inlier = np.abs(res - med) <= thr
    if inlier.sum() < 6:
        inlier = np.ones(n, dtype=bool)
    for _ in range(5):
        c2 = _fit_quadric_uvw(u[inlier], v[inlier], w[inlier])
        if c2 is None:
            break
        res2 = w - _quadric_predict(c2, u, v)
        med2 = float(np.median(res2[inlier]))
        mad2 = float(np.median(np.abs(res2[inlier] - med2)))
        t2 = max(0.15, min(threshold, 4.0 * 1.4826 * mad2 if mad2 > 0 else threshold))
        new_inlier = np.abs(res2 - med2) <= t2
        if new_inlier.sum() < 6:
            break
        if np.array_equal(new_inlier, inlier):
            coef, inlier = c2, new_inlier
            break
        coef, inlier = c2, new_inlier
    # If the trimmed fit kept too few points or residuals are still large, try RANSAC
    # on a small deterministic sample of 6-point subsets (helps with minority outliers).
    inlier_frac = float(inlier.sum()) / max(1, n)
    if inlier.sum() >= 6:
        res_in = w[inlier] - _quadric_predict(coef, u[inlier], v[inlier])
        rms = float(np.sqrt(np.mean(res_in * res_in)))
    else:
        rms = float("inf")
    if 0.35 < inlier_frac < 0.72 and n >= 12:
        if rng is None:
            rng = np.random.default_rng(12345)
        best = None
        tries = 6
        for _ in range(tries):
            idx = rng.choice(n, size=6, replace=False)
            c_try = _fit_quadric_uvw(u[idx], v[idx], w[idx])
            if c_try is None:
                continue
            r_try = np.abs(w - _quadric_predict(c_try, u, v))
            in_try = r_try <= threshold
            if best is None or in_try.sum() > best[0]:
                best = (int(in_try.sum()), in_try)
        if best is not None and best[0] >= 6:
            in_try = best[1]
            c_try = _fit_quadric_uvw(u[in_try], v[in_try], w[in_try])
            if c_try is not None:
                res_in = w[in_try] - _quadric_predict(c_try, u[in_try], v[in_try])
                rms2 = float(np.sqrt(np.mean(res_in * res_in)))
                frac2 = float(in_try.sum()) / max(1, n)
                if frac2 >= inlier_frac and rms2 <= max(rms, 1e-9) * 1.5:
                    coef, inlier, rms, inlier_frac = c_try, in_try, rms2, frac2
    if coef is None:
        return None, 0.0, 0, n
    return coef, rms, int(inlier.sum()), n


def annulus_quadric_for_vertex(V, normals, tree, i, r_in=6.0, r_out=12.0, robust=False,
                                ref_tree=None, ref_V=None, ref_normals=None):
    """Fit a quadric to the 6-12 mm annulus around vertex i.

    Returns (height, coeff, e1, e2, n, inlier_frac, rms, n_points).  height is the
    signed offset of vertex i along n above the fitted surface (positive outward).
    ref_* optionally supply a spatially uniform subsample for the annulus points on
    dense meshes (speed), while the evaluated vertex and normal stay the real one.
    """
    c = V[i]
    if ref_tree is None:
        ref_tree = tree
        ref_V = V
        ref_normals = normals
    nbrs = ref_tree.query_ball_point(c, r_out)
    if not nbrs:
        return None
    sel = np.asarray(nbrs, dtype=np.int64)
    sel = sel[np.linalg.norm(ref_V[sel] - c, axis=1) >= r_in]
    if len(sel):
        # Keep the local outer surface: reject points on the opposite/perpendicular
        # faces of a thin slab whose Euclidean annulus crosses the wall thickness.
        ni = np.asarray(normals[i], dtype=np.float64)
        nl = float(np.linalg.norm(ni))
        if nl > 1e-12:
            ni = ni / nl
            nn = np.asarray(ref_normals[sel], dtype=np.float64)
            nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-15)
            sel = sel[(nn @ ni) >= 0.01]
    if len(sel) < 6:
        return None
    e1, e2, n = _frame_from_normal(normals[i])
    P = ref_V[sel] - c
    u = P @ e1
    v = P @ e2
    w = P @ n
    if robust:
        coef, rms, ninl, ntot = _robust_quadric_fit(u, v, w, threshold=0.35)
    else:
        coef = _fit_quadric_uvw(u, v, w)
        if coef is None:
            return None
        res = w - _quadric_predict(coef, u, v)
        rms = float(np.sqrt(np.mean(res * res)))
        ninl, ntot = len(u), len(u)
    if coef is None:
        return None
    # Surface height at (u=0, v=0) is f; the vertex sits at w=0.
    height = -float(coef[5])
    return height, coef, e1, e2, n, float(ninl) / max(1, ntot), rms, len(u)


def annulus_heights(V, normals, tree, indices, r_in=6.0, r_out=12.0, robust=False):
    out = {}
    for i in indices:
        r = annulus_quadric_for_vertex(V, normals, tree, int(i), r_in, r_out, robust=robust)
        if r is not None:
            out[int(i)] = r
    return out


def local_plane_rms(V, tree, indices, radius=3.0, normals=None, min_dot=0.01):
    """Best-fit plane RMS (sqrt smallest covariance eigenvalue) of the radius ball."""
    out = {}
    V = np.asarray(V, dtype=np.float64)
    Nn = None
    if normals is not None:
        Nn = np.asarray(normals, dtype=np.float64)
        Nn = Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-15)
    for i in indices:
        i = int(i)
        nbrs = tree.query_ball_point(V[i], float(radius))
        if Nn is not None and len(nbrs):
            arr = np.asarray(nbrs, dtype=np.int64)
            arr = arr[(Nn[arr] @ Nn[i]) >= float(min_dot)]
            nbrs = arr
        if len(nbrs) < 4:
            out[i] = 0.0
            continue
        P = V[np.asarray(nbrs, dtype=np.int64)]
        P = P - P.mean(axis=0)
        cov = (P.T @ P) / max(1, len(P))
        try:
            ev = np.linalg.eigvalsh(cov)
            out[i] = float(math.sqrt(max(0.0, float(ev[0]))))
        except Exception:
            out[i] = 0.0
    return out


# --------------------------------------------------------------------------------------
# Visibility: COLMAP model loading, masks, ray occlusion
# --------------------------------------------------------------------------------------

_COLMAP_CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def _camera_matrix_from_params(model, params):
    p = [float(x) for x in params]
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"):
        f, cx, cy = p[:3]
        return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    if model in ("PINHOLE", "OPENCV", "FULL_OPENCV", "FOV", "THIN_PRISM_FISHEYE"):
        fx, fy, cx, cy = p[:4]
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    if model in ("RADIAL", "RADIAL_FISHEYE", "OPENCV_FISHEYE"):
        if model == "OPENCV_FISHEYE":
            fx, fy, cx, cy = p[:4]
        else:
            f, cx, cy = p[:3]
            fx = fy = f
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    fx = fy = p[0]
    cx = p[1] if len(p) > 1 else 0.0
    cy = p[2] if len(p) > 2 else 0.0
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _find_sparse_model_dir(sparse_dir):
    sparse_dir = Path(sparse_dir)
    if not sparse_dir.exists():
        raise FileNotFoundError("COLMAP sparse directory not found: %s" % sparse_dir)
    candidates = [sparse_dir]
    # Common layout: sparse/0/...
    for sub in sorted(sparse_dir.iterdir()) if sparse_dir.is_dir() else []:
        if sub.is_dir():
            candidates.append(sub)
    for d in candidates:
        if (d / "cameras.txt").exists() and (d / "images.txt").exists():
            return d, "txt"
        if (d / "cameras.bin").exists() and (d / "images.bin").exists():
            return d, "bin"
    raise FileNotFoundError(
        "No COLMAP cameras.txt/images.txt or cameras.bin/images.bin under %s" % sparse_dir
    )


def _load_cameras_txt_with_dims(path):
    cams = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            model = parts[1]
            w = int(parts[2])
            h = int(parts[3])
            params = [float(x) for x in parts[4:]]
            cams[cid] = {
                "camera_id": cid,
                "model": model,
                "width": w,
                "height": h,
                "params": params,
                "K": _camera_matrix_from_params(model, params),
            }
    return cams


def _load_cameras_bin(path):
    cams = {}
    with open(path, "rb") as fh:
        data = fh.read()
    pos = 0
    if len(data) < 8:
        raise ValueError("cameras.bin is too short")
    (num_cams,) = struct.unpack_from("<Q", data, pos)
    pos += 8
    for _ in range(num_cams):
        if pos + 4 + 4 + 8 + 8 > len(data):
            raise ValueError("cameras.bin truncated")
        cid, model_id = struct.unpack_from("<ii", data, pos)
        pos += 8
        width, height = struct.unpack_from("<QQ", data, pos)
        pos += 16
        if model_id not in _COLMAP_CAMERA_MODELS:
            raise ValueError("unsupported COLMAP camera model id %d" % model_id)
        model, nparams = _COLMAP_CAMERA_MODELS[model_id]
        if pos + 8 * nparams > len(data):
            raise ValueError("cameras.bin parameter block truncated")
        params = list(struct.unpack_from("<" + "d" * nparams, data, pos))
        pos += 8 * nparams
        cams[cid] = {
            "camera_id": cid,
            "model": model,
            "width": int(width),
            "height": int(height),
            "params": params,
            "K": _camera_matrix_from_params(model, params),
        }
    return cams


def _load_images_txt(path):
    # COLMAP images.txt is two lines per image (image pose line, then the 2D
    # observations line, which may be empty or populated).  Parse the pairs
    # directly, using colmap_io's quaternion convention for the pose.
    from .colmap_io import quaternion_to_rotation_matrix

    raw_lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    out = []
    for img_line in raw_lines:
        s = img_line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 10:
            continue
        # POINTS2D lines are numeric triples; an image line ends in a filename.
        try:
            float(parts[9])
            continue
        except ValueError:
            pass
        try:
            image_id = int(parts[0])
            qw, qx, qy, qz = map(float, parts[1:5])
            tx, ty, tz = map(float, parts[5:8])
            cid = int(parts[8])
            name = parts[9]
        except ValueError:
            continue
        R = quaternion_to_rotation_matrix(qw, qx, qy, qz)
        t = np.array([tx, ty, tz], dtype=np.float64)
        C = -R.T @ t
        out.append({"name": name, "camera_id": cid, "R": R, "C": C})
    return out


def _read_cstring(data, pos):
    end = data.find(b"\x00", pos)
    if end < 0:
        raise ValueError("unterminated string in images.bin")
    s = data[pos:end].decode("utf-8", errors="replace")
    return s, end + 1


def _load_images_bin(path):
    from .colmap_io import quaternion_to_rotation_matrix

    with open(path, "rb") as fh:
        data = fh.read()
    pos = 0
    if len(data) < 8:
        raise ValueError("images.bin is too short")
    (num_images,) = struct.unpack_from("<Q", data, pos)
    pos += 8
    out = []
    for _ in range(num_images):
        if pos + 64 > len(data):
            raise ValueError("images.bin truncated")
        image_id = struct.unpack_from("<i", data, pos)[0]
        pos += 4
        qw, qx, qy, qz, tx, ty, tz = struct.unpack_from("<7d", data, pos)
        pos += 56
        cid = struct.unpack_from("<i", data, pos)[0]
        pos += 4
        name, pos = _read_cstring(data, pos)
        if pos + 8 > len(data):
            raise ValueError("images.bin points block truncated")
        num_pts = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        pos += 24 * int(num_pts)
        R = quaternion_to_rotation_matrix(qw, qx, qy, qz)
        t = np.array([tx, ty, tz], dtype=np.float64)
        C = -R.T @ t
        out.append({"name": name, "camera_id": int(cid), "R": R, "C": C})
    return out


def load_colmap_model(sparse_dir):
    model_dir, fmt = _find_sparse_model_dir(sparse_dir)
    if fmt == "txt":
        cams = _load_cameras_txt_with_dims(model_dir / "cameras.txt")
        images = _load_images_txt(model_dir / "images.txt")
    else:
        cams = _load_cameras_bin(model_dir / "cameras.bin")
        images = _load_images_bin(model_dir / "images.bin")
    if not images:
        raise ValueError("COLMAP model has no images in %s" % model_dir)
    return model_dir, fmt, cams, images


def _mask_index(masks_dir):
    masks_dir = Path(masks_dir)
    if not masks_dir.exists():
        raise FileNotFoundError("masks directory not found: %s" % masks_dir)
    dirs = [masks_dir]
    # A caller may hand the parent 'masks' directory or the work-dir/dense/masks.
    for sub in (masks_dir / "masks_measure", masks_dir / "openmvs", masks_dir / "colmap"):
        if sub.is_dir():
            dirs.append(sub)
    index = {}
    for d in dirs:
        for p in sorted(d.glob("*.png")):
            keys = set()
            keys.add(p.name)
            if p.name.endswith(".mask.png"):
                keys.add(p.name[:-len(".mask.png")])
            keys.add(p.stem)
            if p.stem.endswith(".mask"):
                keys.add(p.stem[:-len(".mask")])
            for k in keys:
                index.setdefault(k, p)
    if not index:
        raise FileNotFoundError("no mask PNG files found under %s" % masks_dir)
    return index


def _resolve_mask(index, image_name):
    name = str(image_name)
    p = Path(name)
    keys = [name, p.stem, name + ".png", p.stem + ".mask.png", p.stem + ".png"]
    for k in keys:
        if k in index:
            return index[k]
    # case-insensitive fallback
    low = {k.lower(): v for k, v in index.items()}
    for k in keys:
        if k.lower() in low:
            return low[k.lower()]
    raise FileNotFoundError("no mask found for image %r" % image_name)


def _read_mask_gray(path):
    try:
        import cv2
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("cv2 could not read %s" % path)
        return img
    except ImportError:
        from PIL import Image
        with Image.open(path) as im:
            return np.asarray(im.convert("L"), dtype=np.uint8)


def _mesh_arrays_from_any(obj):
    """Return (V, F, existing_n_views). obj may be Trimesh, path, or array."""
    existing = None
    if isinstance(obj, (str, Path)):
        from .hole_patch import load_ply_with_attributes
        V, F, vattrs, _fattrs = load_ply_with_attributes(Path(obj))
        if "n_views" in vattrs:
            existing = np.asarray(vattrs["n_views"], dtype=np.uint8)
        return V, F, existing
    if hasattr(obj, "vertices") and hasattr(obj, "faces"):
        V = np.asarray(obj.vertices, dtype=np.float64)
        F = np.asarray(obj.faces, dtype=np.int64)
        try:
            attrs = getattr(obj, "vertex_attributes", {}) or {}
            if "n_views" in attrs:
                existing = np.asarray(attrs["n_views"], dtype=np.uint8)
        except Exception:
            pass
        # raw ply metadata fallback
        try:
            raw = (getattr(obj, "metadata", {}) or {}).get("_ply_raw")
            if existing is None and raw and "vertex" in raw:
                data = raw["vertex"]["data"]
                if getattr(data, "dtype", None) is not None and "n_views" in data.dtype.names:
                    existing = np.asarray(data["n_views"], dtype=np.uint8)
        except Exception:
            pass
        return V, F, existing
    raise TypeError("compute_visibility requires a mesh, a path, or V/F arrays")


def compute_visibility(
    mesh_or_V=None,
    F=None,
    colmap_sparse=None,
    masks_dir=None,
    colmap_mm_per_unit=None,
    mm_per_unit=1.0,
    visibility_max_incidence_deg=70.0,
    visibility_max_views=0,
    min_observed_views=3,
    *,
    mesh=None,
    V=None,
    ply_path=None,
    sidecar_mm_per_unit=None,
    existing_n_views=None,
    vertex_normals=None,
    **kwargs,
):
    """Compute per-vertex unoccluded in-mask view counts and out-of-mask fraction.

    Reuses existing vertex_attributes['n_views'] when present.  Otherwise, when
    colmap_sparse and masks_dir are supplied, loads cameras/poses (TXT or BIN),
    scales the mesh explicitly into the COLMAP frame (mm_per_unit /
    colmap_mm_per_unit) and ray-tests occlusion against the supplied masks.

    Returns a dict with n_views (uint8, saturated at 255), out_of_mask_frac (float64),
    source ('existing', 'colmap' or 'none') and bookkeeping fields.
    """
    existing = existing_n_views
    src_obj = mesh if mesh is not None else (ply_path if ply_path is not None else mesh_or_V)
    if src_obj is None and V is None:
        raise ValueError("compute_visibility needs a mesh, V/F arrays, or a PLY path")
    if hasattr(src_obj, "vertices") or isinstance(src_obj, (str, Path)):
        Vv, Ff, ex = _mesh_arrays_from_any(src_obj)
        if V is not None:
            Vv = np.asarray(V, dtype=np.float64)
        if F is not None:
            Ff = np.asarray(F, dtype=np.int64)
        if existing is None:
            existing = ex
    else:
        Vv = np.asarray(src_obj if V is None else V, dtype=np.float64).reshape((-1, 3))
        if F is None:
            raise ValueError("compute_visibility needs faces F with vertices")
        Ff = np.asarray(F, dtype=np.int64).reshape((-1, 3))

    if existing is not None:
        nv = np.asarray(existing).ravel().astype(np.int64)
        if len(nv) != len(Vv):
            raise ValueError("existing n_views count %d != vertex count %d" % (len(nv), len(Vv)))
        nv = np.clip(nv, 0, 255).astype(np.uint8)
        return {
            "n_views": nv,
            "out_of_mask_frac": np.zeros(len(Vv), dtype=np.float64),
            "has_out_of_mask": False,
            "source": "existing",
            "median_n_views": float(np.median(nv)) if len(nv) else 0.0,
            "n_views_used": int(len(nv)),
        }

    if not colmap_sparse or not masks_dir:
        return {
            "n_views": None,
            "out_of_mask_frac": None,
            "has_out_of_mask": False,
            "source": "none",
            "median_n_views": None,
        }

    # Explicit frame conversion: mesh units -> mm -> COLMAP units.
    if colmap_mm_per_unit is None:
        if sidecar_mm_per_unit is not None:
            colmap_mm_per_unit = float(sidecar_mm_per_unit)
            colmap_source = "sidecar"
        else:
            colmap_mm_per_unit = float(mm_per_unit)
            colmap_source = "same-as-mm-per-unit"
    else:
        colmap_mm_per_unit = float(colmap_mm_per_unit)
        colmap_source = "cli"
    if not np.isfinite(colmap_mm_per_unit) or colmap_mm_per_unit <= 0:
        raise ValueError("colmap mm_per_unit must be finite and positive")
    if not np.isfinite(float(mm_per_unit)) or float(mm_per_unit) <= 0:
        raise ValueError("mm_per_unit must be finite and positive")
    scale_to_colmap = float(mm_per_unit) / float(colmap_mm_per_unit)
    Vc = np.asarray(Vv, dtype=np.float64) * scale_to_colmap
    Fc = np.asarray(Ff, dtype=np.int64)

    model_dir, fmt, cams, images = load_colmap_model(colmap_sparse)
    mask_idx = _mask_index(masks_dir)

    images = sorted(images, key=lambda d: d["name"])
    if visibility_max_views and int(visibility_max_views) > 0 and int(visibility_max_views) < len(images):
        k = int(visibility_max_views)
        sel = np.linspace(0, len(images) - 1, k).round().astype(int)
        images = [images[int(i)] for i in sorted(set(sel))]

    if vertex_normals is None:
        normals = compute_vertex_normals(Vc, Fc)
    else:
        normals = np.asarray(vertex_normals, dtype=np.float64)
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)

    n_v = len(Vc)
    n_views = np.zeros(n_v, dtype=np.int64)
    out_count = np.zeros(n_v, dtype=np.int64)
    visible_geom = np.zeros(n_v, dtype=np.int64)

    # Ray-mesh intersector for occlusion. Build lazily; uses triangles in COLMAP frame.
    import trimesh
    try:
        ray_mesh = trimesh.Trimesh(vertices=Vc, faces=Fc, process=False)
        intersector = trimesh.ray.ray_triangle.RayMeshIntersector(ray_mesh)
    except Exception:
        intersector = None

    cos_inc = math.cos(math.radians(float(visibility_max_incidence_deg)))

    masks_cache = {}
    for img in images:
        cam = cams.get(img["camera_id"])
        if cam is None:
            continue
        mp = _resolve_mask(mask_idx, img["name"])
        key = str(mp)
        if key not in masks_cache:
            masks_cache[key] = _read_mask_gray(mp)
        mask = masks_cache[key]
        H, W = int(cam["height"]), int(cam["width"])
        if mask.shape[0] != H or mask.shape[1] != W:
            raise ValueError(
                "mask %s has shape %r but camera %d is %dx%d"
                % (mp, mask.shape, cam["camera_id"], W, H)
            )
        R = img["R"]
        C = img["C"]
        pc = (Vc - C) @ R.T  # camera coordinates, z forward
        z = pc[:, 2]
        front = z > 1e-9
        view = C[None, :] - Vc
        vnorm = np.linalg.norm(view, axis=1, keepdims=True)
        view_u = view / np.maximum(vnorm, 1e-15)
        incid = np.einsum("ij,ij->i", normals, view_u)
        cand = front & (incid >= cos_inc)
        if not np.any(cand):
            continue
        K = cam["K"]
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        u = fx * (pc[:, 0] / np.where(front, z, 1.0)) + cx
        v = fy * (pc[:, 1] / np.where(front, z, 1.0)) + cy
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        inb = cand & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        idxs = np.nonzero(inb)[0]
        if len(idxs) == 0:
            continue
        # Occlusion ray test: from camera to vertex, visible if nothing blocks before vertex.
        visible = np.ones(len(idxs), dtype=bool)
        if intersector is not None:
            origins = np.repeat(C[None, :], len(idxs), axis=0)
            dirs = Vc[idxs] - C[None, :]
            dist = np.linalg.norm(dirs, axis=1)
            dirs = dirs / np.maximum(dist[:, None], 1e-15)
            try:
                res = intersector.intersects_location(origins, dirs, multiple_hits=False)
            except TypeError:
                res = intersector.intersects_location(origins, dirs)
            except Exception:
                res = None
            if res is not None:
                locs = np.asarray(res[0], dtype=np.float64)
                if locs.ndim == 2 and len(locs):
                    # intersects_location with multiple_hits=False returns locations
                    # and the ray indices of those hits.
                    idx_ray = np.asarray(res[1], dtype=np.int64) if len(res) > 1 else np.arange(len(locs))
                    # If multiple hits per ray were returned, choose nearest.
                    t_hit = np.einsum("ij,ij->i", locs - C[None, :], dirs[idx_ray])
                    eps = 1e-4 * np.maximum(dist, 1.0) + 1e-6
                    occluded = np.zeros(len(idxs), dtype=bool)
                    for r_i, th in zip(idx_ray, t_hit):
                        if 0 <= r_i < len(idxs) and th < dist[r_i] - eps[r_i]:
                            occluded[r_i] = True
                    visible = ~occluded
        # Apply mask lookup.
        vis_idx = idxs[visible]
        if len(vis_idx):
            in_mask_vals = mask[vi[vis_idx], ui[vis_idx]] > 127
            visible_geom[vis_idx] += 1
            in_count = in_mask_vals.astype(np.int64)
            n_views[vis_idx] += in_count
            out_count[vis_idx] += (1 - in_count)

    median_n = float(np.median(n_views)) if n_v else 0.0
    if float(min_observed_views) > 0 and median_n < float(min_observed_views):
        raise RuntimeError(
            "visibility sanity floor failed: median n_views %.3f < min_observed_views %s "
            "(%d images, %d cameras, model %s)"
            % (median_n, min_observed_views, len(images), len(cams), model_dir)
        )
    frac = np.zeros(n_v, dtype=np.float64)
    nz = visible_geom > 0
    frac[nz] = out_count[nz] / np.maximum(visible_geom[nz], 1)
    n_views_u8 = np.clip(n_views, 0, 255).astype(np.uint8)
    return {
        "n_views": n_views_u8,
        "out_of_mask_frac": frac,
        "has_out_of_mask": True,
        "source": "colmap",
        "median_n_views": median_n,
        "n_views_used": int(len(n_views_u8)),
        "colmap_mm_per_unit": float(colmap_mm_per_unit),
        "colmap_mm_per_unit_source": colmap_source,
        "scale_to_colmap": float(scale_to_colmap),
        "model_dir": str(model_dir),
        "model_format": fmt,
        "n_images": len(images),
    }


# --------------------------------------------------------------------------------------
# Stub detection
# --------------------------------------------------------------------------------------

def _reference_frame_for_region(V, normals, tree, region_set, vertex_normals,
                              adj=None, fold=None):
    """Fit an outer reference surface (quadric in the seed-average-normal frame).

    The annulus is sampled around the seed boundary from clean same-side clay only:
    seed vertices and their 1-ring neighbours are excluded, points must lie
    1..12 mm (fallback 1..20 mm) from a seed-boundary vertex and agree with the
    seed-average normal (dot >= 0.5) on non-fold vertices (fold <= 35 deg).  The
    robust quadric must then fit with inlier_frac >= 0.70 and rms <= 0.60 mm.
    """
    seed_idx = sorted(int(v) for v in region_set)
    if not seed_idx:
        return None
    center = V[seed_idx].mean(axis=0)
    avg_n = normals[seed_idx].mean(axis=0)
    nlen = float(np.linalg.norm(avg_n))
    if nlen < 1e-9:
        avg_n = np.array([0.0, 0.0, 1.0])
    else:
        avg_n = avg_n / nlen
    e1, e2, n = _frame_from_normal(avg_n)
    fold_arr = None if fold is None else np.asarray(fold, dtype=np.float64)
    Nn = np.asarray(normals, dtype=np.float64)
    Nn_unit = Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-15)
    seed_set = set(seed_idx)
    excluded = set(seed_set)
    if adj is not None:
        for v in seed_set:
            for w in adj[v]:
                excluded.add(int(w))
        boundary = [v for v in seed_idx if any(int(w) not in seed_set for w in adj[v])]
    else:
        boundary = list(seed_idx)
    if not boundary:
        boundary = list(seed_idx)

    def _collect(r_out):
        pts = set()
        for b in boundary:
            for w in tree.query_ball_point(V[b], float(r_out)):
                w = int(w)
                if w in excluded:
                    continue
                d = float(np.linalg.norm(V[w] - V[b]))
                if 1.0 <= d <= float(r_out):
                    pts.add(w)
        return pts

    sel_set = _collect(12.0)
    if len(sel_set) < 12:
        sel_set_20 = _collect(20.0)
        if len(sel_set_20) > len(sel_set):
            sel_set = sel_set_20
    if sel_set:
        sel = np.asarray(sorted(sel_set), dtype=np.int64)
        same_side = (Nn_unit[sel] @ avg_n) >= 0.5
        if fold_arr is not None:
            same_side &= fold_arr[sel] <= 35.0
        sel = sel[same_side]
    else:
        sel = np.empty(0, dtype=np.int64)
    if len(sel) < 6:
        return None
    P = V[sel] - center
    u = P @ e1
    v = P @ e2
    w = P @ n
    coef, rms, ninl, ntot = _robust_quadric_fit(u, v, w, threshold=0.35)
    if coef is None:
        return None
    inlier_frac = float(ninl) / max(1, ntot)
    if not np.isfinite(rms) or inlier_frac < 0.70 or rms > 0.60:
        return None
    return {"origin": center, "e1": e1, "e2": e2, "n": n, "coef": coef,
            "rms": rms, "inlier_frac": inlier_frac, "n_points": ntot,
            "fit_ok": True}


def _height_above_reference(V, ref):
    P = V - ref["origin"]
    u = P @ ref["e1"]
    v = P @ ref["e2"]
    w = P @ ref["n"]
    pred = _quadric_predict(ref["coef"], u, v)
    return w - pred


def _region_face_positions(F, region_set):
    region_set = set(int(v) for v in region_set)
    out = []
    for fi, tri in enumerate(F):
        if int(tri[0]) in region_set or int(tri[1]) in region_set or int(tri[2]) in region_set:
            out.append(fi)
    return out


def _grow_region(V, ref, seed, adj, max_growth_vertices, collar_mm=0.5, tree=None):
    """Expand outward by collar_mm / mesh adjacency while height above ref >= 0.3 mm.

    Expansion is bounded to the seed neighbourhood: a vertex is eligible only if it
    is within max(4.0, 6.0 * collar_mm) of the nearest seed vertex, or within
    seed_radius + max(4.0, 6.0 * collar_mm) of the seed centroid.
    """
    V = np.asarray(V, dtype=np.float64)
    h = _height_above_reference(V, ref)
    region = set(int(v) for v in seed)
    if not region:
        return region, h
    limit = max(int(max_growth_vertices), len(region) + 1)
    if tree is None:
        tree = cKDTree(V)
    seed_arr = np.asarray(sorted(region), dtype=np.int64)
    seed_pts = V[seed_arr]
    seed_centroid = seed_pts.mean(axis=0)
    seed_radius = float(np.max(np.linalg.norm(seed_pts - seed_centroid, axis=1)))
    local_margin = max(4.0, 6.0 * float(collar_mm))
    d_centroid = np.linalg.norm(V - seed_centroid, axis=1)
    seed_tree = cKDTree(seed_pts)
    d_near, _ = seed_tree.query(V, k=1)
    allowed = (d_near <= local_margin) | (d_centroid <= seed_radius + local_margin)
    # Collar expansion: include every vertex within stub_collar_mm of the current
    # region whose height still stands >= 0.3 mm above the outer reference.
    if float(collar_mm) > 0.0 and region:
        seeds_now = sorted(region)
        for v in seeds_now:
            for w in tree.query_ball_point(V[v], float(collar_mm)):
                w = int(w)
                if w not in region and allowed[w] and h[w] >= 0.3:
                    region.add(w)
        if len(region) > limit:
            region = set(sorted(region)[:limit])
    q = deque(sorted(region))
    while q:
        v = q.popleft()
        for w in adj[v]:
            w = int(w)
            if w not in region and allowed[w] and h[w] >= 0.3:
                region.add(w)
                if len(region) > limit:
                    return region, h
                q.append(w)
    return region, h


def _region_boundary_perimeter(V, F, face_indices):
    """Total length (mm) of edges on the boundary of a face subset."""
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    face_set = set(int(i) for i in face_indices)
    if not face_set:
        return 0.0
    in_count = defaultdict(int)
    for fi in face_set:
        if fi < 0 or fi >= len(F):
            continue
        tri = F[fi]
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            in_count[key] += 1
    if not in_count:
        return 0.0
    out_count = defaultdict(int)
    for fi, tri in enumerate(F):
        if fi in face_set:
            continue
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if key in in_count:
                out_count[key] += 1
    total = 0.0
    for (u, v), cnt in in_count.items():
        if cnt == 1 and out_count.get((u, v), 0) <= 1:
            total += float(np.linalg.norm(V[u] - V[v]))
    return float(total)


def _concave_collar_components(V, F, fold_angles, concave_dihedral_deg, max_perimeter, max_area_frac):
    F = np.asarray(F, dtype=np.int64)
    nf = len(F)
    fn = _face_normals(V, F)
    cent = V[F].mean(axis=1)
    areas = face_areas(V, F)
    total_area = float(areas.sum()) if len(areas) else 0.0
    edge_faces = defaultdict(list)
    for fi, tri in enumerate(F):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append(fi)
    collar_keys = set()
    for key, fl in edge_faces.items():
        if len(fl) != 2:
            continue
        f1, f2 = fl
        d = float(np.dot(fn[f1], fn[f2]))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, d))))
        if ang < float(concave_dihedral_deg):
            continue
        # Concave when the neighbouring face centre lies on the outward side of face 1's plane.
        dot = float(np.dot(fn[f1], cent[f2] - cent[f1]))
        if dot > 0.0:
            collar_keys.add(key)
    if not collar_keys:
        return []
    comps = connected_components_faces(np.ones(nf, dtype=bool), F, adj_edges_blocked=collar_keys)
    # Build mapping from face index to component for boundary analysis.
    if len(comps) <= 1:
        return []
    # The largest component is the sherd body; smaller components touching a collar edge
    # are candidate stubs.
    comp_info = []
    for comp in comps:
        area = float(areas[comp].sum()) if comp else 0.0
        comp_set = set(comp)
        collar_len = 0.0
        for key in collar_keys:
            fl = edge_faces.get(key, [])
            if any(f in comp_set for f in fl) and any(f not in comp_set for f in fl):
                u, v = key
                collar_len += float(np.linalg.norm(V[u] - V[v]))
        comp_info.append((comp, area, collar_len))
    # Do not treat the largest area component as a stub.
    max_area_comp = max(range(len(comp_info)), key=lambda k: comp_info[k][1]) if comp_info else -1
    seeds = []
    for k, (comp, area, collar_len) in enumerate(comp_info):
        if k == max_area_comp:
            continue
        if area <= 0:
            continue
        if total_area > 0 and area / total_area > float(max_area_frac) * 1.5:
            continue
        if collar_len > float(max_perimeter):
            continue
        verts = set()
        for fi in comp:
            verts.update(int(x) for x in F[fi])
        if verts:
            seeds.append({"seed": "concave-collar", "vertices": verts, "collar_len_mm": collar_len})
    return seeds


def detect_stubs(
    V,
    F,
    *,
    vertex_normals=None,
    vertex_fold_deg=None,
    n_views=None,
    out_of_mask_frac=None,
    has_out_of_mask=None,
    mm_per_unit=1.0,
    visibility_out_of_mask_frac=0.5,
    stub_concave_dihedral_deg=25.0,
    stub_min_height_mm=1.5,
    stub_min_vertices=15,
    stub_max_area_frac=0.15,
    stub_collar_mm=0.5,
    large_span_mm=8.0,
    max_hole_perimeter_mm=150.0,
    min_observed_views=3,
    **kwargs,
):
    """Detect protruding clamp stubs (visibility + geometry seeds) and return excised faces."""
    annulus_cache = kwargs.get("annulus_cache") if isinstance(kwargs, dict) else None
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    nv, nf = len(V), len(F)
    result = {
        "face_mask": np.zeros(nf, dtype=bool),
        "vertices_mask": np.zeros(nv, dtype=bool),
        "stubs": [],
    }
    if nf == 0 or nv == 0:
        return result
    normals = np.asarray(vertex_normals, dtype=np.float64) if vertex_normals is not None else compute_vertex_normals(V, F)
    if vertex_fold_deg is None:
        fold = compute_vertex_fold_deg(V, F)
    else:
        fold = np.asarray(vertex_fold_deg, dtype=np.float64)
    adj = vertex_adjacency_arrays(V, F)
    areas = face_areas(V, F)
    total_area = float(areas.sum()) if len(areas) else 0.0
    tree = cKDTree(V)
    if nv > 4000:
        _rng = np.random.default_rng(20261219)
        _ridx = np.sort(_rng.choice(nv, size=3000, replace=False))
        _ref_V = V[_ridx]
        _ref_normals = normals[_ridx]
        _ref_tree = cKDTree(_ref_V)
    else:
        _ref_V = V
        _ref_normals = normals
        _ref_tree = tree
    seeds = []

    # 1. Visibility seeds.
    if out_of_mask_frac is not None and bool(has_out_of_mask if has_out_of_mask is not None else True):
        om = np.asarray(out_of_mask_frac, dtype=np.float64)
        if len(om) == nv:
            cand = set(int(i) for i in np.nonzero(om >= float(visibility_out_of_mask_frac))[0])
            for comp in connected_components_vertices(cand, adj):
                seeds.append({"seed": "visibility", "vertices": set(comp), "visibility_seeded": True})

    # 2. Concave-collar seeds.
    seeds.extend(
        _concave_collar_components(
            V, F, fold, stub_concave_dihedral_deg, max_hole_perimeter_mm, stub_max_area_frac
        )
    )

    # 3. Smooth-base protrusions on non-fold vertices (referenced vertices only,
    # away from sharp folds and open-hole boundaries where the annulus is truncated).
    referenced = np.zeros(nv, dtype=bool)
    if nf:
        referenced[np.unique(F.ravel())] = True
    _e_cnt = defaultdict(int)
    for _tri in F:
        _a, _b, _c = (int(_tri[0]), int(_tri[1]), int(_tri[2]))
        for _u, _v in ((_a, _b), (_b, _c), (_c, _a)):
            _e_cnt[(_u, _v) if _u < _v else (_v, _u)] += 1
    _bverts = set()
    for (_u, _v), _cnt in _e_cnt.items():
        if _cnt == 1:
            _bverts.add(_u); _bverts.add(_v)
    if _bverts:
        d_b, _ = cKDTree(V[np.asarray(sorted(_bverts), dtype=np.int64)]).query(V, k=1)
        near_boundary_s = d_b <= 12.0
    else:
        near_boundary_s = np.zeros(nv, dtype=bool)
    nonfold = [int(i) for i in range(nv)
               if fold[i] <= 35.0 and referenced[i] and not near_boundary_s[i]]
    radius_rows = {}
    pre_candidates = []
    if nonfold:
        # Non-robust annulus heights for all non-fold vertices is the cheap screen.
        for i in nonfold:
            if annulus_cache is not None and int(i) in annulus_cache:
                r = annulus_cache[int(i)]
            else:
                r = annulus_quadric_for_vertex(V, normals, tree, i, 6.0, 12.0, robust=False,
                                               ref_tree=_ref_tree, ref_V=_ref_V, ref_normals=_ref_normals)
                if annulus_cache is not None:
                    annulus_cache[int(i)] = r
            if r is not None:
                radius_rows[i] = r
        screen_thr = max(0.25, 0.25 * float(stub_min_height_mm))
        pre_candidates = [i for i in nonfold if i in radius_rows and radius_rows[i][0] >= screen_thr]
    robust_hits = {}
    for i in pre_candidates:
        r = annulus_quadric_for_vertex(V, normals, tree, i, 6.0, 12.0, robust=True)
        if r is None:
            continue
        h, coef, e1, e2, n, inl_frac, rms, npts = r
        if inl_frac < 0.85 or rms > 0.09:
            continue
        if h >= float(stub_min_height_mm):
            robust_hits[i] = h
    for comp in connected_components_vertices(set(robust_hits.keys()), adj):
        seeds.append({"seed": "smooth-base", "vertices": set(comp), "visibility_seeded": False})

    # Expand and verify candidates.
    accepted = []
    max_growth = max(int(stub_min_vertices) * 20, 8000)
    for sd in seeds:
        seed_vertices = set(sd["vertices"])
        if not seed_vertices:
            continue
        visibility_seeded = bool(sd.get("visibility_seeded", False))
        ref = _reference_frame_for_region(
            V, normals, tree, seed_vertices, normals, adj=adj, fold=fold
        )
        # A fallback plane reference is kept only for visibility-seeded stubs,
        # and only when the candidate actually sticks out from its own boundary
        # (flat eroded rim strips are not stubs).
        if ref is None:
            if not visibility_seeded:
                continue
            seed_arr_b = np.asarray(sorted(seed_vertices), dtype=np.int64)
            boundary = [
                int(v) for v in seed_vertices
                if any(int(w) not in seed_vertices for w in adj[int(v)])
            ]
            if boundary:
                btree = cKDTree(V[np.asarray(sorted(boundary), dtype=np.int64)])
                dist_b, _ = btree.query(V[seed_arr_b], k=1)
                max_dist = float(np.max(dist_b)) if len(dist_b) else 0.0
            else:
                max_dist = 0.0
            if max_dist < 2.0 * float(stub_min_height_mm):
                continue
            center = V[sorted(seed_vertices)].mean(axis=0)
            avg_n = normals[sorted(seed_vertices)].mean(axis=0)
            e1, e2, n = _frame_from_normal(avg_n)
            ref = {"origin": center, "e1": e1, "e2": e2, "n": n,
                   "coef": np.array([0, 0, 0, 0, 0, 0.0]),
                   "rms": 0.0, "inlier_frac": 1.0, "n_points": 0}
        region, heights_all = _grow_region(
            V, ref, seed_vertices, adj, max_growth, collar_mm=float(stub_collar_mm),
            tree=tree,
        )
        if len(region) < int(stub_min_vertices):
            continue
        # Shape check for geometric seeds: a broad low hump is a closed-over patch,
        # not a protruding stub.  Use the smaller lateral span of the candidate region
        # in the reference tangent plane so a tall ridge is not rejected by its length.
        if not visibility_seeded:
            seed_arr = np.fromiter(sorted(seed_vertices), dtype=np.int64)
            seed_heights = heights_all[seed_arr]
            if float(np.max(seed_heights)) < float(stub_min_height_mm):
                continue
            if float(np.median(seed_heights)) < 0.35 * float(stub_min_height_mm):
                continue
            v_reg = np.asarray(sorted(region), dtype=np.int64)
            pts = V[v_reg] - V[v_reg].mean(axis=0)
            e1, e2, _n = _frame_from_normal(ref["n"])
            p1 = pts @ e1
            p2 = pts @ e2
            span_min = min(float(p1.max() - p1.min()), float(p2.max() - p2.min()))
            lateral_radius = max(0.5 * span_min, 1e-6)
            h_reg = heights_all[v_reg]
            worst_h = float(np.max(h_reg))
            if worst_h / lateral_radius < 0.9:
                continue
        face_indices = _region_face_positions(F, region)
        if not face_indices:
            continue
        if _region_boundary_perimeter(V, F, face_indices) > float(max_hole_perimeter_mm):
            continue
        removed_area = float(areas[face_indices].sum())
        area_frac = removed_area / total_area if total_area > 0 else 1.0
        if area_frac > float(stub_max_area_frac):
            continue
        v_arr = np.fromiter(region, dtype=np.int64)
        worst_height = float(np.max(heights_all[v_arr]))
        if worst_height < float(stub_min_height_mm):
            continue
        # Check overlap with accepted stubs.
        overlap = False
        for acc in accepted:
            inter = len(region & acc["vertices"])
            if inter > 0.35 * min(len(region), len(acc["vertices"])):
                overlap = True
                # Prefer visibility-less geometry seed if it has a larger height; otherwise skip.
                break
        if overlap:
            continue
        protrusion = float(worst_height)
        center = V[v_arr].mean(axis=0)
        rec = {
            "id": len(accepted),
            "seed": sd["seed"],
            "visibility_seeded": visibility_seeded,
            "vertices": region,
            "face_indices": face_indices,
            "n_vertices_removed": int(len(region)),
            "n_faces_removed": int(len(face_indices)),
            "removed_area_mm2": float(removed_area),
            "protrusion_extent_mm": float(protrusion),
            "worst_height_removed_mm": float(worst_height),
            "large": bool(protrusion > float(large_span_mm)),
            "center_mm": [float(x) for x in center],
            "area_frac": float(area_frac),
        }
        accepted.append(rec)
        result["vertices_mask"][v_arr] = True
        result["face_mask"][face_indices] = True
    # Assign stable ids and store.
    for k, rec in enumerate(accepted):
        rec["id"] = k
    result["stubs"] = accepted
    return result


# --------------------------------------------------------------------------------------
# Closed-over clamp patches
# --------------------------------------------------------------------------------------

def detect_closed_patches(
    V,
    F,
    *,
    vertex_normals=None,
    vertex_fold_deg=None,
    n_views=None,
    stub_face_mask=None,
    min_observed_views=3,
    closed_patch_min_vertices=10,
    closed_patch_max_area_frac=0.20,
    closed_patch_min_dev_mm=0.5,
    closed_patch_rms_mult=3.5,
    closed_patch_min_rms_mm=0.5,
    smoothness_radius_mm=3.0,
    stub_min_height_mm=1.5,
    large_span_mm=8.0,
    max_hole_perimeter_mm=150.0,
    **kwargs,
):
    """Detect closed-over clamp patches (visibility-driven, or geometry fallback)."""
    annulus_cache = kwargs.get("annulus_cache") if isinstance(kwargs, dict) else None
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    nv, nf = len(V), len(F)
    stub_mask = np.zeros(nf, dtype=bool) if stub_face_mask is None else np.asarray(stub_face_mask, dtype=bool)
    result = {
        "face_mask": np.zeros(nf, dtype=bool),
        "vertices_mask": np.zeros(nv, dtype=bool),
        "patches": [],
        "mode": "visibility" if n_views is not None else "geometry",
    }
    if nf == 0 or nv == 0:
        return result
    normals = np.asarray(vertex_normals, dtype=np.float64) if vertex_normals is not None else compute_vertex_normals(V, F)
    fold = compute_vertex_fold_deg(V, F) if vertex_fold_deg is None else np.asarray(vertex_fold_deg, dtype=np.float64)
    adj = vertex_adjacency_arrays(V, F)
    areas = face_areas(V, F)
    total_area = float(areas.sum()) if len(areas) else 0.0
    tree = cKDTree(V)
    if nv > 4000:
        _rng = np.random.default_rng(20261219)
        _ridx = np.sort(_rng.choice(nv, size=3000, replace=False))
        _ref_V = V[_ridx]
        _ref_normals = normals[_ridx]
        _ref_tree = cKDTree(_ref_V)
    else:
        _ref_V = V
        _ref_normals = normals
        _ref_tree = tree

    # Vertices touching at least one non-stub face.
    vertex_has_nonstub = np.zeros(nv, dtype=bool)
    keep_faces = np.nonzero(~stub_mask)[0]
    if len(keep_faces):
        vertices_in_keep = np.unique(F[keep_faces].ravel())
        vertex_has_nonstub[vertices_in_keep] = True
    # Adjacency using only non-stub faces.
    if np.any(stub_mask):
        adj_keep = [set() for _ in range(nv)]
        for fi in keep_faces:
            a, b, c = (int(x) for x in F[fi])
            adj_keep[a].update((b, c)); adj_keep[b].update((a, c)); adj_keep[c].update((a, b))
    else:
        adj_keep = adj

    accepted = []
    if n_views is not None:
        nv_arr = np.asarray(n_views).ravel()
        low = (nv_arr < int(min_observed_views)) & vertex_has_nonstub
        low_set = set(int(i) for i in np.nonzero(low)[0])
        for comp in connected_components_vertices(low_set, adj_keep):
            if len(comp) < int(closed_patch_min_vertices):
                continue
            comp_set = set(comp)
            face_idx = [int(fi) for fi in keep_faces if any(int(x) in comp_set for x in F[fi])]
            if not face_idx:
                continue
            if _region_boundary_perimeter(V, F, face_idx) > float(max_hole_perimeter_mm):
                continue
            area = float(areas[face_idx].sum())
            area_frac = area / total_area if total_area > 0 else 1.0
            if area_frac > float(closed_patch_max_area_frac):
                continue
            center = V[np.asarray(comp, dtype=np.int64)].mean(axis=0)
            ext = float(np.max(np.linalg.norm(V[np.asarray(comp, dtype=np.int64)] - center, axis=1)))
            rec = {
                "id": len(accepted),
                "seed": "visibility",
                "vertices": comp_set,
                "face_indices": face_idx,
                "n_vertices_removed": int(len(comp_set)),
                "n_faces_removed": int(len(face_idx)),
                "removed_area_mm2": area,
                "center_mm": [float(x) for x in center],
                "worst_deviation_mm": 0.0,
                "protrusion_extent_mm": float(ext),
                "large": bool(ext > float(large_span_mm)),
                "area_frac": float(area_frac),
            }
            accepted.append(rec)
        result["patches"] = accepted
        for rec in accepted:
            result["face_mask"][rec["face_indices"]] = True
            result["vertices_mask"][np.fromiter(rec["vertices"], dtype=np.int64)] = True
        return result

    # Geometry-only fallback.
    # Non-fold vertices (fold <= 35 deg).  Mixed-neighbourhood false positives near
    # sharp break edges are avoided by both the normal-compatibility filter inside the
    # local fits and excluding vertices within smoothness_radius of a folded vertex.
    # A closed-over patch has no boundary loop, so vertices whose 6-12 mm annulus is
    # truncated by an open hole/outline are not reliable geometry-fallback samples.
    fold_vertices = np.nonzero(fold > 35.0)[0]
    if len(fold_vertices):
        fold_tree = cKDTree(V[fold_vertices])
        d_fold, _ = fold_tree.query(V, k=1)
        near_fold = d_fold <= float(smoothness_radius_mm)
    else:
        near_fold = np.zeros(nv, dtype=bool)
    edge_cnt_map = defaultdict(int)
    for tri_b in F:
        a_b, b_b, c_b = int(tri_b[0]), int(tri_b[1]), int(tri_b[2])
        for u_b, v_b in ((a_b, b_b), (b_b, c_b), (c_b, a_b)):
            key_b = (u_b, v_b) if u_b < v_b else (v_b, u_b)
            edge_cnt_map[key_b] += 1
    boundary_verts = set()
    for (u_b, v_b), cnt_b in edge_cnt_map.items():
        if cnt_b == 1:
            boundary_verts.add(u_b)
            boundary_verts.add(v_b)
    near_boundary = np.zeros(nv, dtype=bool)
    if boundary_verts:
        b_idx = np.asarray(sorted(boundary_verts), dtype=np.int64)
        btree = cKDTree(V[b_idx])
        d_b, _ = btree.query(V, k=1)
        near_boundary = d_b <= 12.0
    referenced_c = np.zeros(nv, dtype=bool)
    if nf:
        referenced_c[np.unique(F.ravel())] = True
    nonfold = [int(i) for i in range(nv)
               if fold[i] <= 35.0 and referenced_c[i] and vertex_has_nonstub[i]
               and not near_boundary[i] and not near_fold[i]]

    dev_flags = set()
    rms_flags = set()
    if nonfold:
        # Local 3 mm plane-fit RMS for every non-fold vertex.
        rms_vals = local_plane_rms(
            V, tree, nonfold, radius=float(smoothness_radius_mm), normals=normals,
            min_dot=0.85,
        )
        if rms_vals:
            med_rms = float(np.median(list(rms_vals.values())))
        else:
            med_rms = 0.0
        rms_thr = max(float(closed_patch_rms_mult) * med_rms, float(closed_patch_min_rms_mm))
        for i, rv in rms_vals.items():
            if rv >= rms_thr:
                rms_flags.add(i)
        # Local deviation from the robust 6-12 mm annulus quadric.
        screen_thr = max(0.25, 0.5 * float(closed_patch_min_dev_mm))
        pre = []
        for i in nonfold:
            if annulus_cache is not None and int(i) in annulus_cache:
                r = annulus_cache[int(i)]
            else:
                r = annulus_quadric_for_vertex(V, normals, tree, i, 6.0, 12.0, robust=False,
                                               ref_tree=_ref_tree, ref_V=_ref_V, ref_normals=_ref_normals)
                if annulus_cache is not None:
                    annulus_cache[int(i)] = r
            if r is None:
                continue
            if abs(r[0]) >= screen_thr:
                pre.append((i, r[0]))
        for i, h_nr in pre:
            r = annulus_quadric_for_vertex(V, normals, tree, i, 6.0, 12.0, robust=True)
            if r is None:
                continue
            h, coef, e1, e2, n, inl_frac, rms, npts = r
            if inl_frac < 0.85:
                continue
            if abs(h) >= float(closed_patch_min_dev_mm):
                dev_flags.add(i)
    flagged = set(dev_flags) | set(rms_flags)
    for comp in connected_components_vertices(flagged, adj_keep):
        if len(comp) < int(closed_patch_min_vertices):
            continue
        comp_set = set(comp)
        expanded = set(comp_set)
        # Fit a clean surrounding reference quadric from the clay outside the seed
        # so the hump's skirt (where height is still >= 0.15 mm above the reference)
        # can be included before the final 1-ring cut.
        ref = _reference_frame_for_region(
            V, normals, tree, comp_set, normals, adj=adj_keep, fold=fold
        )
        if ref is not None:
            h_ref = _height_above_reference(V, ref)
            comp_arr = np.asarray(sorted(comp_set), dtype=np.int64)
            comp_tree = cKDTree(V[comp_arr])
            d_comp, _ = comp_tree.query(V, k=1)
            skirt_ok = (
                vertex_has_nonstub
                & (fold <= 35.0)
                & (np.abs(h_ref) >= 0.15)
                & (d_comp <= 4.0)
            )
            q_skirt = deque(sorted(comp_set))
            while q_skirt:
                v = q_skirt.popleft()
                for w in adj_keep[v]:
                    w = int(w)
                    if w in expanded:
                        continue
                    if skirt_ok[w]:
                        expanded.add(w)
                        q_skirt.append(w)
        # Apply one final ring on adj_keep so the cut lands on clean clay.
        for v in list(expanded):
            expanded.update(adj_keep[v])
        # Ensure expansion stays on non-stub faces.
        expanded = {v for v in expanded if vertex_has_nonstub[v]}
        face_idx = [int(fi) for fi in keep_faces if any(int(x) in expanded for x in F[fi])]
        if not face_idx:
            continue
        if _region_boundary_perimeter(V, F, face_idx) > float(max_hole_perimeter_mm):
            continue
        area = float(areas[face_idx].sum())
        area_frac = area / total_area if total_area > 0 else 1.0
        if area_frac > float(closed_patch_max_area_frac):
            continue
        arr = np.asarray(sorted(expanded), dtype=np.int64)
        center = V[arr].mean(axis=0)
        ext = float(np.max(np.linalg.norm(V[arr] - center, axis=1)))
        rec = {
            "id": len(accepted),
            "seed": "geometry",
            "vertices": expanded,
            "face_indices": face_idx,
            "n_vertices_removed": int(len(expanded)),
            "n_faces_removed": int(len(face_idx)),
            "removed_area_mm2": area,
            "center_mm": [float(x) for x in center],
            "worst_deviation_mm": float(closed_patch_min_dev_mm),
            "protrusion_extent_mm": float(ext),
            "large": bool(ext > float(large_span_mm)),
            "area_frac": float(area_frac),
        }
        accepted.append(rec)
    for k, rec in enumerate(accepted):
        rec["id"] = k
    result["patches"] = accepted
    for rec in accepted:
        result["face_mask"][rec["face_indices"]] = True
        result["vertices_mask"][np.fromiter(rec["vertices"], dtype=np.int64)] = True
    return result

# --------------------------------------------------------------------------------------
# Magenta-seeded (OpenMVS TextureMesh) clamp-hole detection
# --------------------------------------------------------------------------------------


def extract_magenta_face_mask_from_textured_obj(
    obj_path,
    atlas_path=None,
    b_min=180,
    r_min=180,
    g_max=80,
    return_dark_rubber=False,
    dark_luma_max=45.0,
    dark_chroma_max=12.0,
):
    """Extract the magenta (unseen) triangle mask from an OpenMVS textured OBJ.

    When return_dark_rubber=True, also returns a boolean face mask of near-neutral
    jet-black pixels (luma < dark_luma_max and chroma < dark_chroma_max, excluding
    magenta) as a 4th tuple element.
    """
    V = []
    VT = []
    F = []
    FT = []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                V.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "vt" and len(parts) >= 3:
                VT.append((float(parts[1]), float(parts[2])))
            elif tag == "f" and len(parts) >= 4:
                nv_now = len(V)
                nt_now = len(VT)
                corners = []
                for tok in parts[1:]:
                    seg = tok.split("/")
                    vi = int(seg[0]) if seg[0] else 0
                    vti = int(seg[1]) if len(seg) > 1 and seg[1] else 0
                    if vi > 0:
                        v_idx = vi - 1
                    elif vi < 0:
                        v_idx = nv_now + vi
                    else:
                        v_idx = -1
                    if vti > 0:
                        vt_idx = vti - 1
                    elif vti < 0:
                        vt_idx = nt_now + vti
                    else:
                        vt_idx = -1
                    corners.append((v_idx, vt_idx))
                for k in range(1, len(corners) - 1):
                    tri = (corners[0], corners[k], corners[k + 1])
                    F.append([int(tri[0][0]), int(tri[1][0]), int(tri[2][0])])
                    FT.append([int(tri[0][1]), int(tri[1][1]), int(tri[2][1])])
    V_arr = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F_arr = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    if atlas_path is None:
        parent = Path(obj_path).parent
        candidates = sorted(parent.glob("*map_Kd*.jpg")) + sorted(parent.glob("*map_Kd*.png"))
        if not candidates:
            candidates = sorted(parent.glob("*.jpg")) + sorted(parent.glob("*.png"))
        if not candidates:
            raise FileNotFoundError("no texture atlas found near %s" % obj_path)
        atlas_path = candidates[0]
    img = cv2.imread(str(atlas_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("cannot read atlas image: %s" % atlas_path)
    H, W = img.shape[:2]
    mag = np.zeros(len(F_arr), dtype=bool)
    dark_rub = np.zeros(len(F_arr), dtype=bool)
    if len(F_arr) == 0:
        return (V_arr, F_arr, mag, dark_rub) if return_dark_rubber else (V_arr, F_arr, mag)
    FT_arr = np.asarray(FT, dtype=np.int64)
    valid = (FT_arr >= 0).all(axis=1) & (FT_arr < len(VT)).all(axis=1)
    if not np.any(valid):
        return (V_arr, F_arr, mag, dark_rub) if return_dark_rubber else (V_arr, F_arr, mag)
    UV = np.asarray(VT, dtype=np.float64)
    tri_uv = UV[FT_arr[valid]]
    cu = tri_uv[:, :, 0].mean(axis=1)
    cv = tri_uv[:, :, 1].mean(axis=1)
    # OpenMVS TextureMesh encodes pixel coordinates as col / W and 1 - row / H.
    xs = np.clip(np.round(cu * W).astype(np.int64), 0, W - 1)
    ys = np.clip(np.round((1.0 - cv) * H).astype(np.int64), 0, H - 1)
    px = img[ys, xs]
    B = px[:, 0].astype(np.float64)
    G = px[:, 1].astype(np.float64)
    R = px[:, 2].astype(np.float64)
    flags = (B > float(b_min)) & (R > float(r_min)) & (G < float(g_max))
    # For degenerate-UV empty-color triangles, JPEG 4:2:0 chroma bleed can damp
    # a border pixel slightly below strict magenta thresholds; accept it only
    # when strongly purple-magenta and directly adjacent to a strict magenta pixel.
    uv_span = np.max(tri_uv.max(axis=1) - tri_uv.min(axis=1), axis=1)
    is_degen = uv_span < 1e-6
    near_mag = (
        is_degen
        & (~flags)
        & (B > 120.0)
        & (R > 120.0)
        & (G < 100.0)
        & ((B - G) > 60.0)
        & ((R - G) > 60.0)
    )
    if np.any(near_mag):
        strict_img = (
            (img[:, :, 0].astype(np.float64) > float(b_min))
            & (img[:, :, 2].astype(np.float64) > float(r_min))
            & (img[:, :, 1].astype(np.float64) < float(g_max))
        )
        for idx in np.nonzero(near_mag)[0]:
            x0 = max(0, int(xs[idx]) - 1)
            x1 = min(W, int(xs[idx]) + 2)
            y0 = max(0, int(ys[idx]) - 1)
            y1 = min(H, int(ys[idx]) + 2)
            if np.any(strict_img[y0:y1, x0:x1]):
                flags[idx] = True
    mag[np.nonzero(valid)[0]] = flags
    if return_dark_rubber:
        luma = 0.299 * R + 0.587 * G + 0.114 * B
        chroma = np.maximum.reduce([R, G, B]) - np.minimum.reduce([R, G, B])
        dark_flags = (luma < float(dark_luma_max)) & (chroma < float(dark_chroma_max)) & (~flags)
        dark_rub[np.nonzero(valid)[0]] = dark_flags
        return V_arr, F_arr, mag, dark_rub
    return V_arr, F_arr, mag


def map_magenta_faces_to_mesh(V_target, F_target, V_src, F_src, src_mag_mask, tol_mm=0.5):
    """Map source magenta faces onto target-mesh faces by centroid distance."""
    V_target = np.asarray(V_target, dtype=np.float64).reshape((-1, 3))
    F_target = np.asarray(F_target, dtype=np.int64).reshape((-1, 3))
    V_src = np.asarray(V_src, dtype=np.float64).reshape((-1, 3))
    F_src = np.asarray(F_src, dtype=np.int64).reshape((-1, 3))
    src_mask = np.asarray(src_mag_mask, dtype=bool).reshape(-1)
    out = np.zeros(len(F_target), dtype=bool)
    if len(F_target) == 0 or len(F_src) == 0 or not np.any(src_mask):
        return out
    src_c = V_src[F_src[src_mask]].mean(axis=1)
    tgt_c = V_target[F_target].mean(axis=1)
    tree = cKDTree(src_c)
    d, _ = tree.query(tgt_c, k=1)
    return d <= float(tol_mm)


def _split_face_indices_connected(F, face_indices):
    """Split an array of face indices into 3D edge-connected components in O(|face_indices|)."""
    cl = [int(i) for i in face_indices]
    if len(cl) <= 1:
        return [cl] if cl else []
    edge_map = defaultdict(list)
    for pos, fi in enumerate(cl):
        a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_map[key].append(pos)
    fadj = defaultdict(list)
    for fl in edge_map.values():
        if len(fl) < 2:
            continue
        for i in range(len(fl)):
            pi = fl[i]
            for j in range(i + 1, len(fl)):
                pj = fl[j]
                fadj[pi].append(pj)
                fadj[pj].append(pi)
    seen = [False] * len(cl)
    comps = []
    for start in range(len(cl)):
        if seen[start]:
            continue
        q = deque([start])
        seen[start] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(cl[u])
            for nb in fadj[u]:
                if not seen[nb]:
                    seen[nb] = True
                    q.append(nb)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def _rescue_protruding_subbumps_from_seed(
    V,
    F,
    adj,
    normals,
    fold,
    areas,
    total_area,
    sub_faces,
    clean_tree,
    clean_pts,
    clean_normals,
    *,
    min_seed_faces=6,
    min_bump_height_mm=1.5,
    spike_fold_height_mm=1.2,
    spike_fold_deg=45.0,
    skirt_min_height_mm=0.35,
    skirt_max_dist_mm=6.0,
    max_seed_span_mm=25.0,
    max_area_frac=0.15,
    max_hole_perimeter_mm=150.0,
    large_span_mm=8.0,
):
    """Rescue sharp protruding clamp spikes sitting inside an oversized magenta strip.

    Computes signed height of each vertex relative to nearby clean (non-magenta) clay
    using median_i((V[v] - p_i) . n_i). Flat rim corners and shadow strips stay ~0 mm,
    while protruding clamp spikes score strongly positive and are extracted as bounded
    patches without removing the surrounding flat strip.
    """
    if clean_tree is None or len(clean_pts) < 10 or len(sub_faces) == 0:
        return []
    sub_arr = np.asarray(sub_faces, dtype=np.int64)
    seed_v_set = set(int(v) for v in F[sub_arr].ravel())
    if not seed_v_set:
        return []
    # Check oversized region vertices plus 1-ring border so spike shoulders are included.
    cand_v_set = set(seed_v_set)
    for v in seed_v_set:
        cand_v_set.update(int(w) for w in adj[v])
    cand_arr = np.asarray(sorted(cand_v_set), dtype=np.int64)
    cand_pts = V[cand_arr]

    k_q = min(48, len(clean_pts))
    dists, idxs = clean_tree.query(cand_pts, k=k_q, distance_upper_bound=12.0)
    if idxs.ndim == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    h_map = {}
    for row_i, v in enumerate(cand_arr):
        d_row = dists[row_i]
        idx_row = idxs[row_i]
        valid = np.isfinite(d_row) & (idx_row < len(clean_pts))
        sel = valid & (d_row >= 2.0)
        if int(sel.sum()) < 10:
            sel = valid & (d_row >= 0.5)
        if int(sel.sum()) < 10:
            continue
        nb_idx = idx_row[sel]
        diff = cand_pts[row_i] - clean_pts[nb_idx]
        dots = np.einsum("ij,ij->i", diff, clean_normals[nb_idx])
        h_map[int(v)] = float(np.median(dots))

    if not h_map:
        return []

    spike_verts = set()
    for v in seed_v_set:
        hv = h_map.get(v)
        if hv is None:
            continue
        if hv >= float(min_bump_height_mm) or (
            hv >= float(spike_fold_height_mm) and float(fold[v]) >= float(spike_fold_deg)
        ):
            spike_verts.add(v)
    if not spike_verts:
        return []

    # Group spike seed vertices into connected components on the mesh.
    raw_comps = connected_components_vertices(spike_verts, adj)
    # Also compute h_local on 2 more rings around spike_verts if needed for skirt growth.
    skirt_cand = set(spike_verts)
    frontier = set(spike_verts)
    for _ in range(4):
        nxt = set()
        for v in frontier:
            for w in adj[v]:
                w = int(w)
                if w not in skirt_cand:
                    skirt_cand.add(w)
                    nxt.add(w)
        frontier = nxt
    need_h = sorted(v for v in skirt_cand if v not in h_map)
    if need_h:
        nh_arr = np.asarray(need_h, dtype=np.int64)
        nh_pts = V[nh_arr]
        nd, ni = clean_tree.query(nh_pts, k=k_q, distance_upper_bound=12.0)
        if ni.ndim == 1:
            nd = nd[:, None]
            ni = ni[:, None]
        for row_i, v in enumerate(nh_arr):
            d_row = nd[row_i]
            idx_row = ni[row_i]
            valid = np.isfinite(d_row) & (idx_row < len(clean_pts))
            sel = valid & (d_row >= 2.0)
            if int(sel.sum()) < 10:
                sel = valid & (d_row >= 0.5)
            if int(sel.sum()) < 10:
                continue
            nb_idx = idx_row[sel]
            diff = nh_pts[row_i] - clean_pts[nb_idx]
            dots = np.einsum("ij,ij->i", diff, clean_normals[nb_idx])
            h_map[int(v)] = float(np.median(dots))

    rescued = []
    for scomp in raw_comps:
        s_set = set(int(v) for v in scomp)
        s_pts = V[np.asarray(sorted(s_set), dtype=np.int64)]
        s_tree = cKDTree(s_pts)
        # Grow down the protruding spike skirt while height stays clearly above clay.
        expanded = set(s_set)
        q = deque(sorted(s_set))
        while q:
            u = q.popleft()
            for w in adj[u]:
                w = int(w)
                if w in expanded:
                    continue
                hw = h_map.get(w)
                if hw is None or hw < float(skirt_min_height_mm):
                    continue
                dw, _ = s_tree.query(V[w], k=1)
                if float(dw) <= float(skirt_max_dist_mm):
                    expanded.add(w)
                    q.append(w)
        # Add 1-ring collar to land cleanly on unaffected clay surrounding the spike.
        for v in list(expanded):
            expanded.update(int(w) for w in adj[v])
        face_idx = _region_face_positions(F, expanded)
        if len(face_idx) < int(min_seed_faces):
            continue
        arr = np.asarray(sorted(expanded), dtype=np.int64)
        pts = V[arr]
        span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        if span > float(max_seed_span_mm):
            continue
        area = float(areas[face_idx].sum())
        area_frac = area / total_area if total_area > 0 else 1.0
        if area_frac > float(max_area_frac):
            continue
        if _region_boundary_perimeter(V, F, face_idx) > float(max_hole_perimeter_mm):
            continue
        center = pts.mean(axis=0)
        ext = float(np.max(np.linalg.norm(pts - center, axis=1))) if len(arr) else 0.0
        h_vals = [h_map[v] for v in s_set if v in h_map]
        h_max = float(max(h_vals)) if h_vals else 0.0
        if len(pts) >= 3:
            P = pts - pts.mean(axis=0)
            ev = np.sort(np.linalg.eigvalsh((P.T @ P) / max(len(P), 1)))
            elong = math.sqrt(max(float(ev[-1]), 1e-12) / max(float(ev[-2]), 1e-12))
        else:
            elong = 1.0
        rescued.append({
            "id": 0,
            "seed": "texture_magenta_spike_rescue",
            "vertices": expanded,
            "face_indices": face_idx,
            "n_vertices_removed": int(len(expanded)),
            "n_faces_removed": int(len(face_idx)),
            "removed_area_mm2": float(area),
            "center_mm": [float(x) for x in center],
            "worst_deviation_mm": float(h_max),
            "protrusion_extent_mm": float(ext),
            "large": bool(ext > float(large_span_mm)),
            "area_frac": float(area_frac),
            "span_seed_mm": float(span),
            "elong": float(elong),
            "h_abs_max_mm": float(h_max),
        })
    return rescued


def _rescue_long_protruding_bar_from_seed(
    V,
    F,
    adj,
    normals,
    fold,
    areas,
    total_area,
    cl_faces,
    mag_vert_mask,
    *,
    max_bar_span_mm=45.0,
    min_seed_faces=6,
    skirt_max_dist_mm=5.0,
    max_area_frac=0.15,
    max_hole_perimeter_mm=150.0,
    large_span_mm=8.0,
):
    """Rescue a 25–45 mm protruding clamp bar whose raised flanks are non-magenta.

    Fits an outer clean-clay quadric on low-fold, non-magenta same-side vertices
    6–20 mm away (fallback 3–15 mm), avoiding the bar's own flanks. Requires the
    whole strip (not just one spike) to protrude above the surrounding clay:
    median >= 0.25 mm, p90 >= 1.0 mm, and max >= 1.5 mm.
    """
    if len(cl_faces) < int(min_seed_faces):
        return None
    seed_v_set = set(int(v) for v in F[cl_faces].ravel())
    if not seed_v_set:
        return None
    seed_arr = np.asarray(sorted(seed_v_set), dtype=np.int64)
    pts_seed = V[seed_arr]
    span_seed = float(np.linalg.norm(pts_seed.max(axis=0) - pts_seed.min(axis=0)))
    if span_seed > float(max_bar_span_mm):
        return None
    avg_n = normals[seed_arr].mean(axis=0)
    nlen = float(np.linalg.norm(avg_n))
    if not np.isfinite(nlen) or nlen < 1e-9:
        return None
    avg_n = avg_n / nlen
    Nn_unit = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    stree = cKDTree(pts_seed)
    d_all, _ = stree.query(V, k=1)

    base_ok = (~mag_vert_mask) & (fold <= 25.0) & ((Nn_unit @ avg_n) >= 0.5)
    sel = np.nonzero(base_ok & (d_all >= 6.0) & (d_all <= 20.0))[0]
    if len(sel) < 30:
        sel = np.nonzero(base_ok & (d_all >= 3.0) & (d_all <= 15.0))[0]
    if len(sel) < 30:
        return None

    e1, e2, n = _frame_from_normal(avg_n)
    center_seed = pts_seed.mean(axis=0)
    P = V[sel] - center_seed
    coef, rms, ninl, ntot = _robust_quadric_fit(P @ e1, P @ e2, P @ n, threshold=0.35)
    if coef is None:
        return None
    inlier_frac = float(ninl) / max(1, ntot)
    if not np.isfinite(rms) or ninl < 25 or inlier_frac < 0.40 or rms > 0.35:
        return None

    outer_ref = {
        "origin": center_seed,
        "e1": e1,
        "e2": e2,
        "n": n,
        "coef": coef,
        "rms": float(rms),
        "inlier_frac": float(inlier_frac),
        "n_points": int(ntot),
        "fit_ok": True,
    }
    h_outer = _height_above_reference(V, outer_ref)
    h_seed = h_outer[seed_arr]
    h_med = float(np.median(h_seed))
    h_p90 = float(np.percentile(h_seed, 90))
    h_max = float(np.max(h_seed))
    if not (h_med >= 0.25 and h_p90 >= 1.0 and h_max >= 1.5):
        return None

    n_dot = Nn_unit @ n
    fold_ok = (fold <= 45.0) | ((h_outer >= 0.35) & (n_dot > 0.20))
    smax_candidates = []
    for sm in (max(7.5, float(skirt_max_dist_mm)), float(skirt_max_dist_mm)):
        if sm not in smax_candidates:
            smax_candidates.append(sm)

    for smax in smax_candidates:
        ok = (d_all <= smax) & (h_outer >= 0.25) & fold_ok
        expanded = set(seed_v_set)
        q = deque(sorted(seed_v_set))
        while q:
            u = q.popleft()
            for w in adj[u]:
                w = int(w)
                if w not in expanded and ok[w]:
                    expanded.add(w)
                    q.append(w)
        # 1-ring clean collar onto unaffected clay
        for v in list(expanded):
            expanded.update(int(w) for w in adj[v])
        face_idx = _region_face_positions(F, expanded)
        if not face_idx:
            continue
        area = float(areas[face_idx].sum())
        area_frac = area / total_area if total_area > 0 else 1.0
        if area_frac > float(max_area_frac):
            continue
        if _region_boundary_perimeter(V, F, face_idx) > float(max_hole_perimeter_mm):
            continue
        arr = np.asarray(sorted(expanded), dtype=np.int64)
        pts = V[arr]
        center = pts.mean(axis=0)
        ext = float(np.max(np.linalg.norm(pts - center, axis=1))) if len(arr) else 0.0
        if len(pts_seed) >= 3:
            Ps = pts_seed - pts_seed.mean(axis=0)
            ev = np.sort(np.linalg.eigvalsh((Ps.T @ Ps) / max(len(Ps), 1)))
            elong = math.sqrt(max(float(ev[-1]), 1e-12) / max(float(ev[-2]), 1e-12))
        else:
            elong = 1.0
        return {
            "id": 0,
            "seed": "texture_magenta_long_bar_rescue",
            "vertices": expanded,
            "face_indices": face_idx,
            "n_vertices_removed": int(len(expanded)),
            "n_faces_removed": int(len(face_idx)),
            "removed_area_mm2": float(area),
            "center_mm": [float(x) for x in center],
            "worst_deviation_mm": float(h_max),
            "protrusion_extent_mm": float(ext),
            "large": bool(ext > float(large_span_mm)),
            "area_frac": float(area_frac),
            "span_seed_mm": float(span_seed),
            "elong": float(elong),
            "h_abs_max_mm": float(h_max),
        }
    return None


def _local_clean_clay_heights(
    V,
    candidate_indices,
    seed_normal,
    clean_tree,
    clean_pts,
    clean_normals,
    r_min=2.0,
    r_max=7.0,
):
    """Per-vertex median signed height above nearby same-side low-fold clean clay.

    Uses a true radius ball query (not fixed k=64) so dense ~0.3-0.4 mm pottery
    meshes actually sample the full [r_min, r_max] clay annulus instead of
    truncating on the clamp protrusion's own shoulder.
    """
    out = {}
    if clean_tree is None or len(clean_pts) < 8:
        return out
    cand_arr = np.asarray(candidate_indices, dtype=np.int64)
    if len(cand_arr) == 0:
        return out
    pts = V[cand_arr]
    balls = clean_tree.query_ball_point(pts, r=float(r_max))
    sn = np.asarray(seed_normal, dtype=np.float64)
    for ri, v in enumerate(cand_arr):
        ii = balls[ri]
        if len(ii) < 8:
            continue
        ii = np.asarray(ii, dtype=np.int64)
        d = np.linalg.norm(clean_pts[ii] - pts[ri], axis=1)
        ok = d >= float(r_min)
        if int(ok.sum()) < 8:
            ok = d >= 0.8
        if int(ok.sum()) < 8:
            continue
        nbi = ii[ok]
        same = (clean_normals[nbi] @ sn) >= 0.35
        if int(same.sum()) < 6:
            continue
        nbi = nbi[same]
        dots = np.einsum("ij,ij->i", pts[ri][None, :] - clean_pts[nbi], clean_normals[nbi])
        out[int(v)] = float(np.median(dots))
    return out


def detect_magenta_seeded_patches(
    V,
    F,
    magenta_face_mask,
    *,
    vertex_normals=None,
    vertex_fold_deg=None,
    cluster_radius_mm=4.0,
    min_seed_faces=2,
    min_seed_faces_no_ref=8,
    min_seed_span_mm=5.0,
    max_seed_span_mm=25.0,
    max_seed_elong=2.8,
    max_seed_elong_bump=4.0,
    elong_bump_min_height_mm=0.8,
    min_bump_height_mm=0.35,
    skirt_max_dist_mm=5.0,
    skirt_min_height_mm=0.12,
    skirt_max_fold_deg=35.0,
    max_area_frac=0.15,
    max_hole_perimeter_mm=150.0,
    large_span_mm=8.0,
):
    """Detect clamp bumps seeded by magenta (unseen) TextureMesh triangles."""
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    nv, nf = len(V), len(F)
    mask = np.asarray(magenta_face_mask, dtype=bool).reshape(-1)
    if len(mask) != nf:
        raise ValueError("magenta_face_mask length must equal len(F)")
    result = {
        "face_mask": np.zeros(nf, dtype=bool),
        "vertices_mask": np.zeros(nv, dtype=bool),
        "patches": [],
        "skipped": [],
        "mode": "texture_magenta",
    }
    if nf == 0 or nv == 0:
        return result
    normals = (
        np.asarray(vertex_normals, dtype=np.float64)
        if vertex_normals is not None else compute_vertex_normals(V, F)
    )
    fold = (
        compute_vertex_fold_deg(V, F)
        if vertex_fold_deg is None else np.asarray(vertex_fold_deg, dtype=np.float64)
    )
    adj = vertex_adjacency_arrays(V, F)
    areas = face_areas(V, F)
    total_area = float(areas.sum()) if len(areas) else 0.0
    tree = cKDTree(V)
    mag_faces = np.nonzero(mask)[0]
    if len(mag_faces) == 0:
        return result
    # Clean (non-magenta) clay vertices and unit normals, built lazily only if needed.
    clean_cache = [None]
    clean_lowfold_cache = [None]
    edge_faces_cache = [None]

    def _get_clean_ref():
        if clean_cache[0] is not None:
            return clean_cache[0]
        mag_vert = np.zeros(nv, dtype=bool)
        mag_vert[F[mag_faces].ravel()] = True
        clean_idx = np.nonzero(~mag_vert)[0]
        if len(clean_idx) < 10:
            clean_cache[0] = (None, np.zeros((0, 3)), np.zeros((0, 3)))
        else:
            c_pts = V[clean_idx]
            c_n = normals[clean_idx]
            c_len = np.linalg.norm(c_n, axis=1, keepdims=True)
            c_n = c_n / np.maximum(c_len, 1e-15)
            clean_cache[0] = (cKDTree(c_pts), c_pts, c_n)
        return clean_cache[0]

    def _get_clean_lowfold_ref():
        if clean_lowfold_cache[0] is not None:
            return clean_lowfold_cache[0]
        mag_vert = np.zeros(nv, dtype=bool)
        mag_vert[F[mag_faces].ravel()] = True
        clean_idx = np.nonzero((~mag_vert) & (fold <= 25.0))[0]
        if len(clean_idx) < 10:
            clean_lowfold_cache[0] = (None, np.zeros((0, 3)), np.zeros((0, 3)))
        else:
            c_pts = V[clean_idx]
            c_n = normals[clean_idx]
            c_len = np.linalg.norm(c_n, axis=1, keepdims=True)
            c_n = c_n / np.maximum(c_len, 1e-15)
            clean_lowfold_cache[0] = (cKDTree(c_pts), c_pts, c_n)
        return clean_lowfold_cache[0]

    def _get_edge_faces():
        if edge_faces_cache[0] is None:
            edge_faces_cache[0] = face_edge_maps(F)
        return edge_faces_cache[0]

    centroids = V[F[mag_faces]].mean(axis=1)
    ctree = cKDTree(centroids)
    nbrs = ctree.query_ball_tree(ctree, r=float(cluster_radius_mm))
    seen = np.zeros(len(mag_faces), dtype=bool)
    clusters = []
    for start in range(len(mag_faces)):
        if seen[start]:
            continue
        q = deque([start])
        seen[start] = True
        comp = []
        while q:
            i = q.popleft()
            comp.append(i)
            for j in nbrs[i]:
                j = int(j)
                if not seen[j]:
                    seen[j] = True
                    q.append(j)
        clusters.append(comp)
    clusters.sort(key=len, reverse=True)
    # Build queue of face-index arrays so oversized merged clusters can split into
    # independent 3D edge-connected components before rejection.
    work_queue = deque(
        (mag_faces[np.asarray(comp, dtype=np.int64)], False) for comp in clusters
    )
    accepted = []
    while work_queue:
        cl_faces, already_split = work_queue.popleft()
        if len(cl_faces) < int(min_seed_faces):
            continue
        seed_v_set = set(int(v) for v in F[cl_faces].ravel())
        seed_arr = np.asarray(sorted(seed_v_set), dtype=np.int64)
        pts_seed = V[seed_arr]
        span_seed = float(np.linalg.norm(pts_seed.max(axis=0) - pts_seed.min(axis=0)))
        if len(pts_seed) >= 3:
            P = pts_seed - pts_seed.mean(axis=0)
            ev = np.sort(np.linalg.eigvalsh((P.T @ P) / max(len(P), 1)))
            elong = math.sqrt(max(float(ev[-1]), 1e-12) / max(float(ev[-2]), 1e-12))
        else:
            elong = 1.0
        ref = _reference_frame_for_region(
            V, normals, tree, seed_v_set, normals, adj=adj, fold=fold
        )
        if ref is not None:
            h_ref = _height_above_reference(V, ref)
            h_abs_max = float(np.max(np.abs(h_ref[seed_arr]))) if len(seed_arr) else 0.0
            h_pos_max = float(np.max(h_ref[seed_arr])) if len(seed_arr) else 0.0
        else:
            h_ref = None
            h_abs_max = float("nan")
            h_pos_max = float("nan")
        seed_center = pts_seed.mean(axis=0)
        skipped_rec = {
            "reason": None,
            "seed_faces": int(len(cl_faces)),
            "span_seed_mm": float(span_seed),
            "elong": float(elong),
            "h_abs_max_mm": float(h_abs_max) if np.isfinite(h_abs_max) else None,
            "h_pos_max_mm": float(h_pos_max) if np.isfinite(h_pos_max) else None,
            "has_ref": bool(ref is not None),
            "center_mm": [float(x) for x in seed_center],
        }
        reason = None
        if span_seed > float(max_seed_span_mm):
            reason = "seed-too-long"
        elif elong > float(max_seed_elong):
            if not (
                ref is not None
                and np.isfinite(h_pos_max)
                and h_pos_max >= float(elong_bump_min_height_mm)
                and elong <= float(max_seed_elong_bump)
            ):
                reason = "elongated"
        elif ref is not None:
            if (not np.isfinite(h_abs_max)) or h_abs_max < float(min_bump_height_mm):
                reason = "flat-no-bump"
        else:
            if len(cl_faces) < int(min_seed_faces_no_ref):
                reason = "no-ref-small"
            elif span_seed < float(min_seed_span_mm):
                # Accept a sharp small clamp tooth (e.g. D01 sherd_03, 19 faces, 89 deg fold)
                # when ref is None and local clean-clay height confirms a real protrusion.
                reason = "seed-too-small"
                if len(cl_faces) >= 10 and float(np.max(fold[seed_arr])) >= 55.0:
                    lf_tree, lf_pts, lf_n = _get_clean_lowfold_ref()
                    seed_n_chk = normals[seed_arr].mean(axis=0)
                    sn_len_chk = float(np.linalg.norm(seed_n_chk))
                    if lf_tree is not None and np.isfinite(sn_len_chk) and sn_len_chk > 1e-9:
                        h_loc_chk = _local_clean_clay_heights(
                            V, seed_arr, seed_n_chk / sn_len_chk,
                            lf_tree, lf_pts, lf_n, r_min=2.0, r_max=7.0,
                        )
                        if h_loc_chk and max(h_loc_chk.values()) >= 0.45:
                            h_tooth_max = float(max(h_loc_chk.values()))
                            h_abs_max = h_tooth_max
                            h_pos_max = h_tooth_max
                            reason = None
        if reason is not None:
            if reason in ("seed-too-long", "elongated"):
                # 1) Split clusters merged only by cluster_radius_mm into 3D face-connected parts.
                if not already_split:
                    sub_comps = _split_face_indices_connected(F, cl_faces)
                    if len(sub_comps) > 1:
                        for sc in sub_comps:
                            work_queue.append((np.asarray(sc, dtype=np.int64), True))
                        continue
                # 2) Rescue a 25-45 mm protruding clamp bar whose raised flanks are non-magenta.
                mag_vert_mask = np.zeros(nv, dtype=bool)
                mag_vert_mask[F[mag_faces].ravel()] = True
                bar_rec = _rescue_long_protruding_bar_from_seed(
                    V, F, adj, normals, fold, areas, total_area,
                    cl_faces, mag_vert_mask,
                    max_bar_span_mm=45.0,
                    min_seed_faces=6,
                    skirt_max_dist_mm=float(skirt_max_dist_mm),
                    max_area_frac=float(max_area_frac),
                    max_hole_perimeter_mm=float(max_hole_perimeter_mm),
                    large_span_mm=float(large_span_mm),
                )
                if bar_rec is not None:
                    f_idx = bar_rec["face_indices"]
                    if not any(result["face_mask"][int(fi)] for fi in f_idx):
                        arr = np.asarray(sorted(bar_rec["vertices"]), dtype=np.int64)
                        accepted.append(bar_rec)
                        result["face_mask"][f_idx] = True
                        result["vertices_mask"][arr] = True
                        continue
                # 3) Rescue sharp protruding clamp spikes inside oversized magenta bands.
                c_tree, c_pts, c_n = _get_clean_ref()
                rescued = _rescue_protruding_subbumps_from_seed(
                    V, F, adj, normals, fold, areas, total_area,
                    cl_faces, c_tree, c_pts, c_n,
                    min_seed_faces=6,
                    min_bump_height_mm=max(1.5, float(elong_bump_min_height_mm)),
                    spike_fold_height_mm=1.2,
                    spike_fold_deg=45.0,
                    skirt_min_height_mm=max(0.35, float(skirt_min_height_mm)),
                    skirt_max_dist_mm=max(6.0, float(skirt_max_dist_mm)),
                    max_seed_span_mm=float(max_seed_span_mm),
                    max_area_frac=float(max_area_frac),
                    max_hole_perimeter_mm=float(max_hole_perimeter_mm),
                    large_span_mm=float(large_span_mm),
                )
                if rescued:
                    for rec in rescued:
                        f_idx = rec["face_indices"]
                        if any(result["face_mask"][int(fi)] for fi in f_idx):
                            continue
                        arr = np.asarray(sorted(rec["vertices"]), dtype=np.int64)
                        accepted.append(rec)
                        result["face_mask"][f_idx] = True
                        result["vertices_mask"][arr] = True
                    continue
            skipped_rec["reason"] = reason
            result["skipped"].append(skipped_rec)
            continue
        expanded_v = set(seed_v_set)
        if h_ref is not None:
            seed_tree = cKDTree(pts_seed)
            d_seed, _ = seed_tree.query(V, k=1)
            n_unit = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
            n_dot = n_unit @ ref["n"]
            height_ok = (
                ((d_seed <= 3.5) & (np.abs(h_ref) >= float(skirt_min_height_mm)))
                | ((d_seed > 3.5) & (d_seed <= float(skirt_max_dist_mm)) & (h_ref >= float(skirt_min_height_mm)))
            )
            fold_ok = (
                (fold <= float(skirt_max_fold_deg))
                | ((h_ref >= 0.25) & (n_dot > 0.35))
                | ((h_ref >= 0.60) & (n_dot > -0.25))
            )
            ok = height_ok & fold_ok & (d_seed <= float(skirt_max_dist_mm))
            q = deque(sorted(seed_v_set))
            while q:
                v = q.popleft()
                for w in adj[v]:
                    w = int(w)
                    if w in expanded_v:
                        continue
                    if ok[w]:
                        expanded_v.add(w)
                        q.append(w)
        else:
            # When the global 12 mm quadric ref fails (e.g. a natural clay ridge
            # beside the clamp footprint like D02 sherd_02), grow the clamp skirt
            # using local tangent-plane height against nearby low-fold clean clay.
            seed_n = normals[seed_arr].mean(axis=0)
            sn_len = float(np.linalg.norm(seed_n))
            lf_tree, lf_pts, lf_n = _get_clean_lowfold_ref()
            if lf_tree is not None and np.isfinite(sn_len) and sn_len > 1e-9:
                seed_n = seed_n / sn_len
                smax_local = max(6.0, float(skirt_max_dist_mm))
                d_seed, _ = cKDTree(pts_seed).query(V, k=1)
                cand_idx = np.nonzero(d_seed <= smax_local)[0]
                h_local = _local_clean_clay_heights(
                    V, cand_idx, seed_n, lf_tree, lf_pts, lf_n, r_min=2.0, r_max=7.0
                )
                n_unit = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
                n_dot_seed = n_unit @ seed_n
                local_thr = max(0.35, float(skirt_min_height_mm))
                q = deque(sorted(seed_v_set))
                while q:
                    v = q.popleft()
                    for w in adj[v]:
                        w = int(w)
                        if w in expanded_v:
                            continue
                        if (
                            d_seed[w] <= smax_local
                            and n_dot_seed[w] > -0.35
                            and h_local.get(w, -999.0) >= local_thr
                        ):
                            expanded_v.add(w)
                            q.append(w)
        for v in list(expanded_v):
            expanded_v.update(int(w) for w in adj[v])
        # Conditional rim-foot cleanup (1 pass): absorb adjacent outer-slope
        # vertices if the current boundary still sits above clean clay.
        if h_ref is not None:
            for _cleanup_pass in range(1):
                add_foot = set()
                for v in expanded_v:
                    if not (h_ref[v] > float(skirt_min_height_mm)
                            and (fold[v] <= float(skirt_max_fold_deg) or h_ref[v] >= 0.25)):
                        continue
                    is_bnd = any(int(w) not in expanded_v for w in adj[v])
                    if not is_bnd:
                        continue
                    for w in adj[v]:
                        w = int(w)
                        if w in expanded_v:
                            continue
                        if (d_seed[w] <= float(skirt_max_dist_mm) + 1.0
                                and n_dot[w] > 0.50
                                and (fold[w] <= float(skirt_max_fold_deg) or h_ref[w] >= 0.25)):
                            add_foot.add(w)
                if not add_foot:
                    break
                expanded_v.update(add_foot)
        face_idx = _region_face_positions(F, expanded_v)
        if not face_idx:
            continue
        if len(face_idx) >= 20:
            pmask = np.zeros(nf, dtype=bool)
            pmask[np.asarray(face_idx, dtype=np.int64)] = True
            pmask_clean = _cleanup_thin_fin_component(
                pmask, F, _get_edge_faces(), max_island_faces=20, max_pinch_passes=3
            )
            added_mask = pmask_clean & (~pmask)
            if bool(added_mask.any()) and not bool((added_mask & result["face_mask"]).any()):
                face_idx = np.nonzero(pmask_clean)[0].tolist()
                expanded_v = set(int(v) for v in F[pmask_clean].ravel())
        area = float(areas[face_idx].sum())
        area_frac = area / total_area if total_area > 0 else 1.0
        if area_frac > float(max_area_frac):
            skipped_rec["reason"] = "area-too-large"
            result["skipped"].append(skipped_rec)
            continue
        if _region_boundary_perimeter(V, F, face_idx) > float(max_hole_perimeter_mm):
            skipped_rec["reason"] = "perimeter-too-long"
            result["skipped"].append(skipped_rec)
            continue
        arr = np.asarray(sorted(expanded_v), dtype=np.int64)
        center = V[arr].mean(axis=0)
        ext = float(np.max(np.linalg.norm(V[arr] - center, axis=1))) if len(arr) else 0.0
        rec = {
            "id": len(accepted),
            "seed": "texture_magenta",
            "vertices": expanded_v,
            "face_indices": face_idx,
            "n_vertices_removed": int(len(expanded_v)),
            "n_faces_removed": int(len(face_idx)),
            "removed_area_mm2": float(area),
            "center_mm": [float(x) for x in center],
            "worst_deviation_mm": float(h_abs_max) if np.isfinite(h_abs_max) else 0.0,
            "protrusion_extent_mm": float(ext),
            "large": bool(ext > float(large_span_mm)),
            "area_frac": float(area_frac),
            "span_seed_mm": float(span_seed),
            "elong": float(elong),
            "h_abs_max_mm": float(h_abs_max) if np.isfinite(h_abs_max) else None,
        }
        accepted.append(rec)
        result["face_mask"][face_idx] = True
        result["vertices_mask"][arr] = True
    result["patches"] = accepted
    for k, rec in enumerate(accepted):
        rec["id"] = k
    return result


# --------------------------------------------------------------------------------------
# Fold-seeded coarse thin-fin detection (OpenMVS Delaunay bridging fins)
# --------------------------------------------------------------------------------------


def _cleanup_thin_fin_component(comp_mask, F, face_edges_map, max_island_faces=30, max_pinch_passes=3):
    """Absorb tiny trapped islands and resolve boundary pinch vertices on comp_mask."""
    nf = len(F)
    mask = np.asarray(comp_mask, dtype=bool).copy()

    # Absorb tiny face islands in ~mask that border mask (avoid leaving floating slivers).
    comp_faces = np.nonzero(mask)[0]
    if len(comp_faces) == 0:
        return mask
    border_outside = set()
    for fi in comp_faces:
        a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            for nfi in face_edges_map.get(key, ()):
                if not mask[nfi]:
                    border_outside.add(int(nfi))
    seen_out = set()
    for start in sorted(border_outside):
        if start in seen_out or mask[start]:
            continue
        q = deque([start])
        seen_out.add(start)
        island = []
        too_big = False
        while q:
            u = q.popleft()
            island.append(u)
            if len(island) > int(max_island_faces):
                too_big = True
                break
            a, b, c = int(F[u, 0]), int(F[u, 1]), int(F[u, 2])
            for x, y in ((a, b), (b, c), (c, a)):
                key = (x, y) if x < y else (y, x)
                for nfi in face_edges_map.get(key, ()):
                    if not mask[nfi] and nfi not in seen_out:
                        seen_out.add(int(nfi))
                        q.append(int(nfi))
        if not too_big and island:
            mask[np.asarray(island, dtype=np.int64)] = True

    # Pinch-vertex guard: if any boundary vertex touches >2 boundary edges of mask,
    # absorb its smallest contiguous outside fan (or its outside 1-ring faces).
    for _ in range(int(max_pinch_passes)):
        sel = np.nonzero(mask)[0]
        if len(sel) == 0:
            break
        ecnt = defaultdict(int)
        for fi in sel:
            a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
            for x, y in ((a, b), (b, c), (c, a)):
                k = (x, y) if x < y else (y, x)
                ecnt[k] += 1
        v_bnd_deg = defaultdict(int)
        for (x, y), cnt in ecnt.items():
            if cnt == 1:
                v_bnd_deg[x] += 1
                v_bnd_deg[y] += 1
        pinch_verts = [v for v, deg in v_bnd_deg.items() if deg > 2]
        if not pinch_verts:
            break
        # Build incident outside face list only for pinch vertices.
        pinch_set = set(pinch_verts)
        added = []
        v_out_faces = defaultdict(list)
        for fi in range(nf):
            if mask[fi]:
                continue
            a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
            for v in (a, b, c):
                if v in pinch_set:
                    v_out_faces[v].append(fi)
        for v in pinch_verts:
            out_fl = v_out_faces.get(v, [])
            if not out_fl:
                continue
            # Split outside 1-ring faces around v into edge-connected pockets.
            out_set = set(out_fl)
            p_seen = set()
            pockets = []
            for sf in out_fl:
                if sf in p_seen:
                    continue
                pq = deque([sf])
                p_seen.add(sf)
                pkt = []
                while pq:
                    cur = pq.popleft()
                    pkt.append(cur)
                    a, b, c = int(F[cur, 0]), int(F[cur, 1]), int(F[cur, 2])
                    for x, y in ((a, b), (b, c), (c, a)):
                        k = (x, y) if x < y else (y, x)
                        for nfi in face_edges_map.get(k, ()):
                            if nfi in out_set and nfi not in p_seen:
                                p_seen.add(nfi)
                                pq.append(nfi)
                pockets.append(pkt)
            if pockets:
                pockets.sort(key=len)
                # Absorb the smallest outside pocket separating two boundary chains at v.
                added.extend(pockets[0])
        if not added:
            break
        mask[np.asarray(added, dtype=np.int64)] = True
    return mask


def detect_thin_fins(
    V,
    F,
    *,
    exclude_face_mask=None,
    min_edge_mm=2.0,
    edge_mult=5.5,
    grow_edge_mm=1.8,
    grow_edge_mult=4.5,
    fold_deg=120.0,
    min_faces=15,
    min_area_mm2=15.0,
    max_min_ndot=-0.75,
    max_thickness_mm=2.5,
    min_aspect=4.0,
    max_area_frac=0.15,
    max_hole_perimeter_mm=150.0,
    large_span_mm=8.0,
    skirt_fold_deg=65.0,
    skirt_edge_mm=1.2,
    skirt_edge_mult=3.5,
    skirt_max_dist_mm=3.0,
    collar_rings=2,
    max_perimeter_mm=250.0,
):
    """Detect folded, double-sided, coarse bridging fins left by OpenMVS ReconstructMesh.

    Seeds strictly on coarse triangles touching a sharp interior dihedral fold (> fold_deg),
    so smooth sparsely-sampled clay walls (like A04 sherd_10, max fold ~76 deg) are untouched.
    All coordinates V must be in millimetres.
    """
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    nv, nf = len(V), len(F)
    result = {
        "face_mask": np.zeros(nf, dtype=bool),
        "vertices_mask": np.zeros(nv, dtype=bool),
        "fins": [],
        "skipped": [],
        "mode": "thin_fin_fold",
    }
    if nf == 0 or nv == 0:
        return result

    if exclude_face_mask is None:
        excl = np.zeros(nf, dtype=bool)
    else:
        excl = np.asarray(exclude_face_mask, dtype=bool).reshape(-1)
        if len(excl) != nf:
            raise ValueError("exclude_face_mask length must equal len(F)")

    e0 = np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1)
    e1 = np.linalg.norm(V[F[:, 2]] - V[F[:, 1]], axis=1)
    e2 = np.linalg.norm(V[F[:, 0]] - V[F[:, 2]], axis=1)
    max_e = np.maximum(np.maximum(e0, e1), e2)
    med_e = float(np.median(np.concatenate([e0, e1, e2])))

    seed_thr = max(float(min_edge_mm), float(edge_mult) * med_e)
    grow_thr = max(float(grow_edge_mm), float(grow_edge_mult) * med_e)
    coarse_seed = (max_e > seed_thr) & (~excl)
    if not coarse_seed.any():
        return result

    fn = _face_normals(V, F)
    areas = face_areas(V, F)
    total_area = float(areas.sum()) if len(areas) else 0.0
    edge_faces = face_edge_maps(F)

    cos_thr = math.cos(math.radians(float(fold_deg)))
    seed_mask = np.zeros(nf, dtype=bool)
    for fl in edge_faces.values():
        if len(fl) != 2:
            continue
        a, b = int(fl[0]), int(fl[1])
        if not (coarse_seed[a] or coarse_seed[b]):
            continue
        d = float(np.dot(fn[a], fn[b]))
        if d < cos_thr:
            if coarse_seed[a]:
                seed_mask[a] = True
            if coarse_seed[b]:
                seed_mask[b] = True

    if not seed_mask.any():
        return result

    eligible = ((max_e > grow_thr) & (~excl)) | seed_mask
    visited = np.zeros(nf, dtype=bool)
    accepted = []

    for start in np.nonzero(seed_mask)[0]:
        start = int(start)
        if visited[start]:
            continue
        q = deque([start])
        visited[start] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            a, b, c = int(F[u, 0]), int(F[u, 1]), int(F[u, 2])
            for x, y in ((a, b), (b, c), (c, a)):
                key = (x, y) if x < y else (y, x)
                for nfi in edge_faces.get(key, ()):
                    nfi = int(nfi)
                    if not visited[nfi] and eligible[nfi]:
                        visited[nfi] = True
                        q.append(nfi)

        comp_arr_raw = np.asarray(comp, dtype=np.int64)
        comp_mask = np.zeros(nf, dtype=bool)
        comp_mask[comp_arr_raw] = True
        comp_mask = _cleanup_thin_fin_component(comp_mask, F, edge_faces)
        # Never absorb faces excluded by stub/closed-patch masks.
        comp_mask &= (~excl)
        comp_faces = np.nonzero(comp_mask)[0]
        if len(comp_faces) == 0:
            continue

        area = float(areas[comp_faces].sum())
        area_frac = area / total_area if total_area > 0 else 1.0
        comp_verts = np.unique(F[comp_faces])
        pts = V[comp_verts]
        center = pts.mean(axis=0)
        if len(pts) >= 3:
            P = pts - center
            _, _, vt = np.linalg.svd(P, full_matrices=False)
            proj = P @ vt.T
            spans = proj.max(axis=0) - proj.min(axis=0)
            spans = np.sort(spans)[::-1]
        else:
            spans = np.zeros(3, dtype=np.float64)
        s0, _s1, s2 = float(spans[0]), float(spans[1]), float(spans[2])
        aspect = s0 / max(s2, 1e-6)

        nf_c = fn[comp_faces]
        if len(nf_c) > 400:
            idx_sub = np.linspace(0, len(nf_c) - 1, 400, dtype=np.int64)
            nf_s = nf_c[idx_sub]
        else:
            nf_s = nf_c
        min_ndot = float((nf_s @ nf_s.T).min()) if len(nf_s) else 1.0
        perim = float(_region_boundary_perimeter(V, F, comp_faces.tolist()))
        fin_max_e = float(max_e[comp_faces].max())

        skipped_rec = {
            "seed": "thin_fin_fold",
            "n_faces": int(len(comp_faces)),
            "area_mm2": float(area),
            "thickness_mm": float(s2),
            "span_long_mm": float(s0),
            "aspect": float(aspect),
            "min_ndot": float(min_ndot),
            "perimeter_mm": float(perim),
            "max_edge_mm": float(fin_max_e),
            "center_mm": [float(x) for x in center],
        }
        reason = None
        if len(comp_faces) < int(min_faces):
            reason = "too-few-faces"
        elif area < float(min_area_mm2):
            reason = "area-too-small"
        elif area_frac > float(max_area_frac):
            reason = "area-too-large"
        elif min_ndot > float(max_min_ndot):
            reason = "not-double-sided"
        elif s2 > float(max_thickness_mm):
            reason = "too-thick"
        elif aspect < float(min_aspect):
            reason = "not-thin-ribbon"
        elif perim > float(max_hole_perimeter_mm):
            reason = "perimeter-too-long"
        if reason is not None:
            skipped_rec["reason"] = reason
            result["skipped"].append(skipped_rec)
            continue

        ext = float(np.max(np.linalg.norm(pts - center, axis=1))) if len(pts) else 0.0
        face_idx = comp_faces.tolist()
        vert_set = set(int(v) for v in comp_verts)
        rec = {
            "id": len(accepted),
            "seed": "thin_fin_fold",
            "vertices": vert_set,
            "face_indices": face_idx,
            "n_vertices_removed": int(len(vert_set)),
            "n_faces_removed": int(len(face_idx)),
            "removed_area_mm2": float(area),
            "center_mm": [float(x) for x in center],
            "worst_deviation_mm": float(s2),
            "protrusion_extent_mm": float(ext),
            "large": bool(ext > float(large_span_mm)),
            "area_frac": float(area_frac),
            "min_ndot": float(min_ndot),
            "thickness_mm": float(s2),
            "max_edge_mm": float(fin_max_e),
            "aspect": float(aspect),
            "perimeter_mm": float(perim),
        }
        accepted.append(rec)
        result["face_mask"][comp_faces] = True
        result["vertices_mask"][comp_verts] = True

    if not accepted:
        return result

    # Expand ONLY accepted thin-fin components so clean sherds are never touched:
    # 1. Grow into folded/coarse transitional skirt faces near the accepted fin.
    # 2. Dilate by collar_rings vertex rings onto clean unfolded clay.
    # 3. Sweep up any stray residual >75 deg crease faces touching the dilated rim.
    # 4. Absorb trapped small islands and resolve boundary pinch vertices.
    acc_mask = result["face_mask"].copy()
    acc_verts = np.unique(F[acc_mask])
    if len(acc_verts) == 0:
        return result
    from scipy.spatial import cKDTree

    acc_tree = cKDTree(V[acc_verts])
    centroids = V[F].mean(axis=1)
    skirt_e_thr = max(float(skirt_edge_mm), float(skirt_edge_mult) * med_e)

    # Precompute per-face max adjacent dihedral fold (excluding non-manifold edges).
    face_max_fold = np.zeros(nf, dtype=np.float64)
    fadj_ang = defaultdict(list)
    for fl in edge_faces.values():
        if len(fl) != 2:
            continue
        a, b = int(fl[0]), int(fl[1])
        d = max(-1.0, min(1.0, float(np.dot(fn[a], fn[b]))))
        ang = math.degrees(math.acos(d))
        fadj_ang[a].append((b, ang))
        fadj_ang[b].append((a, ang))
        if ang > face_max_fold[a]:
            face_max_fold[a] = ang
        if ang > face_max_fold[b]:
            face_max_fold[b] = ang

    # Step 1: folded/coarse skirt BFS within skirt_max_dist_mm of accepted fin vertices.
    q = deque(np.nonzero(acc_mask)[0].tolist())
    max_d = float(skirt_max_dist_mm)
    sf_deg = float(skirt_fold_deg)
    while q:
        u = int(q.popleft())
        for v, ang in fadj_ang.get(u, ()):
            if acc_mask[v] or excl[v]:
                continue
            d_fin = float(acc_tree.query(centroids[v])[0])
            if d_fin > max_d:
                continue
            if ang > sf_deg or face_max_fold[v] > 80.0 or max_e[v] > skirt_e_thr:
                acc_mask[v] = True
                q.append(v)

    # Step 2: collar_rings vertex-ring dilation onto clean unfolded clay.
    for _ in range(int(collar_rings)):
        sel_v = set(int(x) for x in F[acc_mask].ravel())
        if not sel_v:
            break
        add_idx = [
            fi for fi in range(nf)
            if (not acc_mask[fi]) and (not excl[fi])
            and (int(F[fi, 0]) in sel_v or int(F[fi, 1]) in sel_v or int(F[fi, 2]) in sel_v)
        ]
        if add_idx:
            acc_mask[np.asarray(add_idx, dtype=np.int64)] = True

    # Step 3: bounded post-collar stray-fold sweep (<= 150 faces, within skirt_max_dist + 2 mm).
    sweep_q = deque(np.nonzero(acc_mask)[0].tolist())
    sweep_added = 0
    sweep_dist = max_d + 2.0
    while sweep_q and sweep_added < 150:
        u = int(sweep_q.popleft())
        for v, ang in fadj_ang.get(u, ()):
            if acc_mask[v] or excl[v]:
                continue
            if face_max_fold[v] <= 75.0 and ang <= 75.0:
                continue
            d_fin = float(acc_tree.query(centroids[v])[0])
            if d_fin > sweep_dist:
                continue
            acc_mask[v] = True
            sweep_q.append(v)
            sweep_added += 1
            if sweep_added >= 150:
                break

    # Step 4: absorb trapped islands (<= 80 faces) and resolve boundary pinch vertices.
    acc_mask = _cleanup_thin_fin_component(acc_mask, F, edge_faces, max_island_faces=80, max_pinch_passes=5)
    acc_mask &= (~excl)

    # Re-emit final merged connected components checked against max_area_frac and max_perimeter_mm.
    rib_perim_cap = max(float(max_hole_perimeter_mm), float(max_perimeter_mm))
    final_mask = np.zeros(nf, dtype=bool)
    final_vmask = np.zeros(nv, dtype=bool)
    final_fins = []
    for cf in connected_components_faces(acc_mask, F):
        if not cf:
            continue
        c_arr = np.asarray(cf, dtype=np.int64)
        area = float(areas[c_arr].sum())
        area_frac = area / total_area if total_area > 0 else 1.0
        perim = float(_region_boundary_perimeter(V, F, cf))
        c_verts = np.unique(F[c_arr])
        pts = V[c_verts]
        center = pts.mean(axis=0)
        if area_frac > float(max_area_frac) or perim > rib_perim_cap:
            result["skipped"].append({
                "seed": "thin_fin_fold_expanded",
                "reason": "area-too-large" if area_frac > float(max_area_frac) else "perimeter-too-long",
                "n_faces": int(len(c_arr)),
                "area_mm2": float(area),
                "perimeter_mm": float(perim),
                "center_mm": [float(x) for x in center],
            })
            continue
        if len(pts) >= 3:
            P = pts - center
            _, _, vt = np.linalg.svd(P, full_matrices=False)
            proj = P @ vt.T
            spans = np.sort(proj.max(axis=0) - proj.min(axis=0))[::-1]
        else:
            spans = np.zeros(3, dtype=np.float64)
        s0, _s1, s2 = float(spans[0]), float(spans[1]), float(spans[2])
        nf_c = fn[c_arr]
        if len(nf_c) > 400:
            nf_s = nf_c[np.linspace(0, len(nf_c) - 1, 400, dtype=np.int64)]
        else:
            nf_s = nf_c
        min_ndot = float((nf_s @ nf_s.T).min()) if len(nf_s) else 1.0
        ext = float(np.max(np.linalg.norm(pts - center, axis=1))) if len(pts) else 0.0
        vert_set = set(int(v) for v in c_verts)
        final_fins.append({
            "id": len(final_fins),
            "seed": "thin_fin_fold",
            "vertices": vert_set,
            "face_indices": [int(x) for x in cf],
            "n_vertices_removed": int(len(vert_set)),
            "n_faces_removed": int(len(c_arr)),
            "removed_area_mm2": float(area),
            "center_mm": [float(x) for x in center],
            "worst_deviation_mm": float(s2),
            "protrusion_extent_mm": float(ext),
            "large": bool(ext > float(large_span_mm)),
            "area_frac": float(area_frac),
            "min_ndot": float(min_ndot),
            "thickness_mm": float(s2),
            "max_edge_mm": float(max_e[c_arr].max()),
            "aspect": float(s0 / max(s2, 1e-6)),
            "perimeter_mm": float(perim),
        })
        final_mask[c_arr] = True
        final_vmask[c_verts] = True

    result["face_mask"] = final_mask
    result["vertices_mask"] = final_vmask
    result["fins"] = final_fins
    return result


# --------------------------------------------------------------------------------------
# Protruding jet-black rubber nub detection (unmasked grazing-view clamp residue)
# --------------------------------------------------------------------------------------


def detect_dark_rubber_protrusions(
    V,
    F,
    dark_face_mask,
    *,
    exclude_face_mask=None,
    vertex_normals=None,
    vertex_fold_deg=None,
    min_faces=20,
    min_vert_height_mm=0.8,
    min_p90_height_mm=1.2,
    min_max_fold_deg=40.0,
    max_area_frac=0.05,
    max_hole_perimeter_mm=150.0,
    large_span_mm=8.0,
    skirt_max_dist_mm=2.5,
    skirt_min_height_mm=0.25,
    r_min=2.5,
    r_max=7.0,
):
    """Detect protruding jet-black rubber clamp nubs missed by magenta seeding.

    Flat dark charred clay stays inside the clean-clay reference set (fold <= 25 deg),
    so it measures ~0 mm height and is left untouched.
    """
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    nv, nf = len(V), len(F)
    result = {
        "face_mask": np.zeros(nf, dtype=bool),
        "vertices_mask": np.zeros(nv, dtype=bool),
        "patches": [],
        "skipped": [],
        "mode": "dark_rubber_protrusion",
    }
    if nf == 0 or nv == 0:
        return result
    dark_in = np.asarray(dark_face_mask, dtype=bool).reshape(-1)
    if len(dark_in) != nf:
        raise ValueError("dark_face_mask length must equal len(F)")
    if exclude_face_mask is not None:
        excl = np.asarray(exclude_face_mask, dtype=bool).reshape(-1)
        if len(excl) != nf:
            raise ValueError("exclude_face_mask length must equal len(F)")
    else:
        excl = np.zeros(nf, dtype=bool)
    mask = dark_in & (~excl)
    if not bool(mask.any()):
        return result

    normals = (
        np.asarray(vertex_normals, dtype=np.float64)
        if vertex_normals is not None else compute_vertex_normals(V, F)
    )
    fold = (
        compute_vertex_fold_deg(V, F)
        if vertex_fold_deg is None else np.asarray(vertex_fold_deg, dtype=np.float64)
    )
    areas = face_areas(V, F)
    total_area = float(areas.sum()) if len(areas) else 0.0
    if total_area <= 0.0:
        return result

    # Keep flat dark charred clay in the clean reference so it measures ~0 mm height.
    referenced = np.zeros(nv, dtype=bool)
    referenced[np.unique(F.ravel())] = True
    clean_idx = np.nonzero((fold <= 25.0) & referenced)[0]
    if len(clean_idx) < 10:
        return result
    c_pts = V[clean_idx]
    c_n = normals[clean_idx]
    c_len = np.linalg.norm(c_n, axis=1, keepdims=True)
    c_n = c_n / np.maximum(c_len, 1e-15)
    clean_tree = cKDTree(c_pts)

    n_unit = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    adj = vertex_adjacency_arrays(V, F)
    edge_faces = face_edge_maps(F)

    # Height-first filtering: compute local vertex height above clean low-fold
    # clay (using each vertex's own normal with a consensus-normal fallback) and
    # keep only tall dark faces BEFORE connected-components so flat dark charred
    # clay backs (e.g. D01 s03/s06) cannot swallow protruding rubber prongs.
    cand_verts = np.unique(F[mask].ravel())
    vh = np.full(nv, -999.0, dtype=np.float64)
    balls = clean_tree.query_ball_point(V[cand_verts], r=float(r_max))
    for ri, v in enumerate(cand_verts):
        v = int(v)
        ii = balls[ri]
        if len(ii) < 8:
            continue
        ii = np.asarray(ii, dtype=np.int64)
        d = np.linalg.norm(c_pts[ii] - V[v], axis=1)
        ok = d >= float(r_min)
        if int(ok.sum()) < 8:
            ok = d >= 0.8
        if int(ok.sum()) < 8:
            continue
        nbi = ii[ok]
        same = (c_n[nbi] @ n_unit[v]) >= 0.35
        if int(same.sum()) < 6:
            mn = c_n[nbi].mean(axis=0)
            ml = float(np.linalg.norm(mn))
            if ml > 1e-9:
                mn = mn / ml
                same = (c_n[nbi] @ mn) >= 0.35
        if int(same.sum()) < 6:
            continue
        nbi = nbi[same]
        dots = np.einsum("ij,ij->i", V[v][None, :] - c_pts[nbi], c_n[nbi])
        vh[v] = float(np.median(dots))

    tall_mask = mask & ((vh[F] >= float(min_vert_height_mm)).sum(axis=1) >= 2)
    if not bool(tall_mask.any()):
        return result

    comps = connected_components_faces(tall_mask, F)
    comps.sort(key=len, reverse=True)
    accepted = []
    for cf in comps:
        if len(cf) < int(min_faces):
            result["skipped"].append({
                "seed": "dark_rubber_protrusion",
                "reason": "too-few-faces",
                "n_faces": int(len(cf)),
            })
            continue
        cf_arr = np.asarray(cf, dtype=np.int64)
        if bool((result["face_mask"][cf_arr]).any()):
            continue
        seed_v_set = set(int(v) for v in F[cf_arr].ravel())
        seed_arr = np.asarray(sorted(seed_v_set), dtype=np.int64)
        pts_seed = V[seed_arr]
        center_seed = pts_seed.mean(axis=0)
        seed_n = normals[seed_arr].mean(axis=0)
        sn_len = float(np.linalg.norm(seed_n))
        if not np.isfinite(sn_len) or sn_len < 1e-9:
            result["skipped"].append({
                "seed": "dark_rubber_protrusion",
                "reason": "bad-normal",
                "n_faces": int(len(cf)),
                "center_mm": [float(x) for x in center_seed],
            })
            continue
        seed_n = seed_n / sn_len

        hv = vh[seed_arr]
        hv = hv[hv > -100.0]
        if len(hv) < 2:
            result["skipped"].append({
                "seed": "dark_rubber_protrusion",
                "reason": "no-clean-ref",
                "n_faces": int(len(cf)),
                "center_mm": [float(x) for x in center_seed],
            })
            continue
        n_tall = int((hv >= float(min_vert_height_mm)).sum())
        h_p90 = float(np.percentile(hv, 90))
        h_max = float(hv.max())
        fmax = float(fold[seed_arr].max())
        if n_tall < 2 or h_p90 < float(min_p90_height_mm) or fmax < float(min_max_fold_deg):
            result["skipped"].append({
                "seed": "dark_rubber_protrusion",
                "reason": "flat-or-low",
                "n_faces": int(len(cf)),
                "n_tall": int(n_tall),
                "h_p90_mm": float(h_p90),
                "h_max_mm": float(h_max),
                "max_fold_deg": float(fmax),
                "center_mm": [float(x) for x in center_seed],
            })
            continue

        # Grow skirt to the surrounding raised shoulder before 1-ring collar.
        expanded_v = set(seed_v_set)
        smax = float(skirt_max_dist_mm)
        d_seed, _ = cKDTree(pts_seed).query(V, k=1)
        cand_idx = np.nonzero(d_seed <= smax)[0]
        h_local = _local_clean_clay_heights(
            V, cand_idx, seed_n, clean_tree, c_pts, c_n,
            r_min=float(r_min), r_max=float(r_max),
        )
        n_dot_seed = n_unit @ seed_n
        q = deque(sorted(seed_v_set))
        while q:
            u = q.popleft()
            for w in adj[u]:
                w = int(w)
                if w in expanded_v:
                    continue
                if (
                    d_seed[w] <= smax
                    and n_dot_seed[w] > -0.35
                    and h_local.get(w, -999.0) >= float(skirt_min_height_mm)
                ):
                    expanded_v.add(w)
                    q.append(w)
        # 1-ring clean collar onto unaffected clay.
        for v in list(expanded_v):
            expanded_v.update(int(w) for w in adj[v])

        face_idx = [
            int(fi) for fi in _region_face_positions(F, expanded_v)
            if not excl[int(fi)] and not result["face_mask"][int(fi)]
        ]
        if not face_idx:
            continue
        if len(face_idx) >= 20:
            pmask = np.zeros(nf, dtype=bool)
            pmask[np.asarray(face_idx, dtype=np.int64)] = True
            pmask_clean = _cleanup_thin_fin_component(
                pmask, F, edge_faces, max_island_faces=20, max_pinch_passes=3
            )
            pmask_clean &= (~excl) & (~result["face_mask"])
            if bool(pmask_clean.any()):
                face_idx = np.nonzero(pmask_clean)[0].tolist()
                expanded_v = set(int(v) for v in F[pmask_clean].ravel())

        area = float(areas[face_idx].sum())
        area_frac = area / total_area if total_area > 0 else 1.0
        if area_frac > float(max_area_frac):
            result["skipped"].append({
                "seed": "dark_rubber_protrusion",
                "reason": "area-too-large",
                "n_faces": int(len(face_idx)),
                "area_frac": float(area_frac),
                "center_mm": [float(x) for x in center_seed],
            })
            continue
        perim = float(_region_boundary_perimeter(V, F, face_idx))
        if perim > float(max_hole_perimeter_mm):
            result["skipped"].append({
                "seed": "dark_rubber_protrusion",
                "reason": "perimeter-too-long",
                "n_faces": int(len(face_idx)),
                "perimeter_mm": float(perim),
                "center_mm": [float(x) for x in center_seed],
            })
            continue

        arr = np.asarray(sorted(expanded_v), dtype=np.int64)
        center = V[arr].mean(axis=0)
        ext = float(np.max(np.linalg.norm(V[arr] - center, axis=1))) if len(arr) else 0.0
        rec = {
            "id": len(accepted),
            "seed": "dark_rubber_protrusion",
            "vertices": expanded_v,
            "face_indices": face_idx,
            "n_vertices_removed": int(len(expanded_v)),
            "n_faces_removed": int(len(face_idx)),
            "removed_area_mm2": float(area),
            "center_mm": [float(x) for x in center],
            "worst_deviation_mm": float(h_max),
            "protrusion_extent_mm": float(ext),
            "large": bool(ext > float(large_span_mm)),
            "area_frac": float(area_frac),
            "h_p90_mm": float(h_p90),
            "h_abs_max_mm": float(h_max),
            "max_fold_deg": float(fmax),
            "perimeter_mm": float(perim),
        }
        accepted.append(rec)
        result["face_mask"][np.asarray(face_idx, dtype=np.int64)] = True
        result["vertices_mask"][arr] = True

    result["patches"] = accepted
    for k, rec in enumerate(accepted):
        rec["id"] = k
    return result
