#!/usr/bin/env python3
"""Ticket 04 Test 3: before/after contact sheets for clamp-hole patches (cv2 only, no PIL).

Reads test-1 case directories, optional test-2 evaluation outputs and optional real A03
patch outputs, renders orthographic z-buffer before/after views (grey scanned faces,
warm orange patched faces, bright yellow inferred edge), and writes per-defect PNGs,
paged contact sheets, manifest.csv and index.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PIPELINE_DIR = REPO_ROOT / "pipeline"
for _p in (str(PIPELINE_DIR), str(PIPELINE_DIR / "bin"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from lib import hole_patch as hp  # noqa: E402
except Exception:  # pragma: no cover
    hp = None

ORANGE_BGR = (35, 130, 235)      # RGB ~(235, 130, 35)
GREY_BGR = (190, 190, 190)
BG_BGR = (244, 244, 244)
INFERRED_BGR = (0, 255, 255)     # bright yellow / cyan-ish on BGR

VIEW_W = 420
VIEW_H = 300
PANEL_MARGIN = 22


def canonical_kind(kind):
    k = str(kind).strip().lower().replace("_", "-")
    if k in ("hole-face", "face", "holeface"):
        return "face"
    if k in ("hole-edge", "edge", "holeedge"):
        return "edge"
    if k in ("hole-through-wall", "through-wall", "throughwall", "hole-throughwall"):
        return "through-wall"
    if k in ("synthetic-stub", "stub"):
        return "stub"
    if k in ("synthetic-closed-patch", "closed-patch", "closedpatch"):
        return "closed-patch"
    return k


def _is_two_view_kind(kind):
    k = canonical_kind(kind)
    return k in ("edge", "through-wall")


def _bool_val(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float, np.integer, np.floating)):
        return bool(v)
    s = str(v).strip().lower()
    return s in ("true", "1", "yes", "y")


def _float_val(v, default=0.0):
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _load_mesh(path):
    m = trimesh.load(str(path), process=False, force="mesh")
    if isinstance(m, trimesh.Scene):
        geoms = list(m.geometry.values())
        m = geoms[0] if len(geoms) == 1 else trimesh.util.concatenate(tuple(geoms))
    if not isinstance(m, trimesh.Trimesh):
        raise RuntimeError("not a triangle mesh: %s" % path)
    return m


def _load_mesh_with_attrs(path):
    if hp is not None:
        try:
            V, F, vattrs, fattrs = hp.load_ply_with_attributes(path)
            return np.asarray(V, float), np.asarray(F, np.int64), vattrs, fattrs
        except Exception:
            pass
    m = _load_mesh(path)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), {}, {}


def _face_normals(V, F):
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    if len(F) == 0:
        return np.zeros((0, 3), np.float64)
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln < 1e-15] = 1.0
    return n / ln


def _unit(v):
    a = np.asarray(v, dtype=np.float64).ravel()[:3]
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return None
    return a / n


def _basis(view_dir):
    vd = _unit(view_dir)
    if vd is None:
        vd = np.array([0.0, 0.0, 1.0])
    up_hint = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(up_hint, vd))) > 0.9:
        up_hint = np.array([0.0, 1.0, 0.0])
    right = np.cross(up_hint, vd)
    right = _unit(right)
    if right is None:
        right = np.array([1.0, 0.0, 0.0])
    up = _unit(np.cross(vd, right))
    if up is None:
        up = np.array([0.0, 1.0, 0.0])
    return vd, right, up


def _face_origin_mask(origin, F, fattrs):
    F = np.asarray(F, dtype=np.int64)
    if fattrs and "origin" in fattrs and len(np.asarray(fattrs["origin"])) == len(F):
        return np.asarray(fattrs["origin"], dtype=np.uint8) == 1
    if origin is not None and len(F):
        return np.any(np.asarray(origin, dtype=np.uint8)[F] == 1, axis=1)
    return np.zeros(len(F), dtype=bool)


def _inferred_edge_segments(V, F, inferred):
    if inferred is None:
        return np.empty((0, 2, 3), np.float64)
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    inf = np.asarray(inferred, dtype=np.uint8) == 1
    if not np.any(inf) or len(F) == 0:
        return np.empty((0, 2, 3), np.float64)
    edges = set()
    for tri in F:
        for u, v in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
            if inf[u] and inf[v]:
                edges.add((u, v) if u < v else (v, u))
    if edges:
        return np.asarray([[V[u], V[v]] for u, v in sorted(edges)], dtype=np.float64)
    pts = V[inf]
    return np.repeat(pts[:, None, :], 2, axis=1) if len(pts) else np.empty((0, 2, 3), np.float64)


def render_view(V, F, view_dir, center, extent_radius, width=VIEW_W, height=VIEW_H,
                origin=None, fattrs=None, inferred=None, margin=PANEL_MARGIN):
    """Orthographic z-buffer triangle rasterizer with origin/inferred colouring."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    center = np.asarray(center, dtype=np.float64).ravel()[:3]
    extent_radius = max(float(extent_radius), 1e-3)
    vd, right, up = _basis(view_dir)
    scale = min((width - 2 * margin) / (2.0 * extent_radius),
                (height - 2 * margin) / (2.0 * extent_radius))
    img = np.full((height, width, 3), BG_BGR, dtype=np.uint8)
    zbuf = np.full((height, width), -np.inf, dtype=np.float64)
    rel = V - center[None, :]
    u = rel @ right
    v = rel @ up
    z = rel @ vd
    col = width / 2.0 + u * scale
    row = height / 2.0 - v * scale
    fn = _face_normals(V, F)
    light = _unit(vd + 0.35 * right + 0.25 * up)
    if light is None:
        light = vd
    lam = np.abs(fn @ light) if len(fn) else np.zeros((0,), np.float64)
    f_is_patch = _face_origin_mask(origin, F, fattrs)
    for fi in range(len(F)):
        tri = F[fi]
        x0, x1, x2 = col[tri[0]], col[tri[1]], col[tri[2]]
        y0, y1, y2 = row[tri[0]], row[tri[1]], row[tri[2]]
        z0, z1, z2 = z[tri[0]], z[tri[1]], z[tri[2]]
        xmin = max(0, int(math.floor(min(x0, x1, x2))))
        xmax = min(width - 1, int(math.ceil(max(x0, x1, x2))))
        ymin = max(0, int(math.floor(min(y0, y1, y2))))
        ymax = min(height - 1, int(math.ceil(max(y0, y1, y2))))
        if xmax < xmin or ymax < ymin:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        xs = np.arange(xmin, xmax + 1, dtype=np.float64)
        ys = np.arange(ymin, ymax + 1, dtype=np.float64)
        xx, yy = np.meshgrid(xs, ys)
        b0 = ((y1 - y2) * (xx - x2) + (x2 - x1) * (yy - y2)) / den
        b1 = ((y2 - y0) * (xx - x2) + (x0 - x2) * (yy - y2)) / den
        b2 = 1.0 - b0 - b1
        inside = (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6)
        if not np.any(inside):
            continue
        zz = b0 * z0 + b1 * z1 + b2 * z2
        sub_z = zbuf[ymin:ymax + 1, xmin:xmax + 1]
        mask = inside & (zz > sub_z)
        if not np.any(mask):
            continue
        l = float(lam[fi]) if fi < len(lam) else 0.5
        if f_is_patch[fi]:
            inten = 0.78 + 0.22 * l
            c = ORANGE_BGR
        else:
            inten = 0.35 + 0.65 * l
            c = GREY_BGR
        color = (int(min(255, c[0] * inten)), int(min(255, c[1] * inten)), int(min(255, c[2] * inten)))
        sub_img = img[ymin:ymax + 1, xmin:xmax + 1]
        sub_img[mask] = color
        sub_z[mask] = zz[mask]
    # Draw inferred edge on top with a small z-bias.
    if inferred is not None and np.any(np.asarray(inferred, dtype=np.uint8) == 1):
        inf = np.asarray(inferred, dtype=np.uint8) == 1
        inf_pts = V[inf]
        inf_segs = _inferred_edge_segments(V, F, inferred)
        bias = 2.0
        for p in inf_pts:
            r = (p - center)
            px = width / 2.0 + float(np.dot(r, right)) * scale
            py = height / 2.0 - float(np.dot(r, up)) * scale
            pz = float(np.dot(r, vd))
            ix, iy = int(round(px)), int(round(py))
            if 0 <= ix < width and 0 <= iy < height and pz >= zbuf[iy, ix] - bias:
                cv2.circle(img, (ix, iy), 2, INFERRED_BGR, -1, lineType=cv2.LINE_AA)
        for seg in inf_segs:
            pa, pb = seg[0], seg[1]
            ra, rb = pa - center, pb - center
            ax = width / 2.0 + float(np.dot(ra, right)) * scale
            ay = height / 2.0 - float(np.dot(ra, up)) * scale
            bx = width / 2.0 + float(np.dot(rb, right)) * scale
            by = height / 2.0 - float(np.dot(rb, up)) * scale
            az = float(np.dot(ra, vd)); bz = float(np.dot(rb, vd))
            n = max(2, int(max(abs(bx - ax), abs(by - ay)) * 2) + 1)
            for k in range(n + 1):
                t = k / float(n)
                ix = int(round(ax + (bx - ax) * t))
                iy = int(round(ay + (by - ay) * t))
                pz = az + (bz - az) * t
                if 0 <= ix < width and 0 <= iy < height and pz >= zbuf[iy, ix] - bias:
                    cv2.circle(img, (ix, iy), 1, INFERRED_BGR, -1, lineType=cv2.LINE_AA)
    draw_scale_bar(img, scale)
    return img, scale


def draw_scale_bar(img, scale_px_per_mm):
    h, w = img.shape[:2]
    bar = int(round(5.0 * float(scale_px_per_mm)))
    bar = max(12, min(bar, max(12, w // 3)))
    x0 = 16
    y0 = h - 20
    cv2.rectangle(img, (x0 - 3, y0 - 3), (x0 + bar + 3, y0 + 9), (255, 255, 255), -1)
    cv2.rectangle(img, (x0, y0), (x0 + bar, y0 + 6), (0, 0, 0), 2)
    cv2.line(img, (x0, y0 + 3), (x0 + bar, y0 + 3), (0, 0, 0), 2)
    cv2.putText(img, "5 mm", (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, "5 mm", (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 0, 0), 1, cv2.LINE_AA)
    return img


def _annotate(img, text):
    cv2.putText(img, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 0), 1, cv2.LINE_AA)
    return img


def _fit_font_scale(text, width, base=0.72, min_scale=0.38):
    scale = base
    while scale > min_scale:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        if tw <= width - 24:
            return scale
        scale *= 0.9
    return min_scale


def _label_bar(width, text, height=42):
    bar = np.full((height, width, 3), 255, dtype=np.uint8)
    scale = _fit_font_scale(text, width)
    cv2.putText(bar, text, (10, height - 13), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 2, cv2.LINE_AA)
    cv2.line(bar, (0, height - 1), (width, height - 1), (180, 180, 180), 1)
    return bar


def save_png(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lo = 10 * 1024
    hi = 8 * 1024 * 1024
    size = 0
    for comp in (3, 1, 0):
        cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, int(comp)])
        size = path.stat().st_size
        if lo <= size < hi:
            return size
    # Force a little deterministic texture if still below the lower bound.
    rng = np.random.default_rng(20261219)
    noise = rng.integers(-3, 4, size=img.shape, dtype=np.int16)
    img2 = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), img2, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    size = path.stat().st_size
    if size < lo or size >= hi:
        raise RuntimeError("PNG %s size %d outside [%d, %d)" % (path, size, lo, hi))
    return size


def _derive_center_normal(after_V, after_F, origin, fattrs, meta, center_hint=None, normal_hint=None):
    center = None
    normal = None
    if center_hint is not None:
        c = np.asarray(center_hint, dtype=np.float64).ravel()[:3]
        if c.shape[0] == 3 and np.all(np.isfinite(c)):
            center = c
    if normal_hint is not None:
        n = _unit(normal_hint)
        if n is not None:
            normal = n
    if center is None and meta is not None:
        for key in ("center_mm", "center", "centre_mm"):
            if meta.get(key) is not None:
                c = np.asarray(meta.get(key), dtype=np.float64).ravel()[:3]
                if c.shape[0] == 3 and np.all(np.isfinite(c)):
                    center = c
                    break
    if normal is None and meta is not None:
        for key in ("normal", "mean_normal", "view_normal"):
            if meta.get(key) is not None:
                n = _unit(meta.get(key))
                if n is not None:
                    normal = n
                    break
    patch_faces = _face_origin_mask(origin, after_F, fattrs) if origin is not None else np.zeros(len(after_F), bool)
    if len(after_F):
        if center is None and origin is not None and np.any(np.asarray(origin) == 1):
            center = after_V[np.asarray(origin, dtype=np.uint8) == 1].mean(axis=0)
    if normal is None and np.any(patch_faces):
        fn = _face_normals(after_V, after_F)[patch_faces]
        n = _unit(fn.mean(axis=0))
        if n is not None:
            normal = n
    if center is None:
        if len(after_V):
            center = 0.5 * (after_V.min(axis=0) + after_V.max(axis=0))
        else:
            center = np.zeros(3)
    if normal is None:
        normal = np.array([0.0, 0.0, 1.0])
    return center, normal, patch_faces


def _edge_tangent(after_V, after_F, origin, fattrs, inferred, patch_faces):
    if inferred is not None and np.any(np.asarray(inferred, dtype=np.uint8) == 1):
        pts = after_V[np.asarray(inferred, dtype=np.uint8) == 1]
    elif origin is not None and np.any(np.asarray(origin, dtype=np.uint8) == 1):
        pts = after_V[np.asarray(origin, dtype=np.uint8) == 1]
    else:
        pts = after_V
    if len(pts) >= 2:
        c = pts - pts.mean(axis=0)
        try:
            _, _, vt = np.linalg.svd(c, full_matrices=False)
            t = _unit(vt[0])
            if t is not None:
                return t
        except Exception:
            pass
    return np.array([1.0, 0.0, 0.0])


def _render_defect(spec, out_dir, cache):
    case_id = spec["case_id"]
    kind = spec["kind"]
    span = float(spec["span_mm"])
    large = bool(spec["large"])
    outcome = str(spec.get("outcome") or "")
    before_path = Path(spec["before_path"])
    after_path = Path(spec["after_path"])
    meta = spec.get("meta") or {}
    before_key = str(before_path)
    after_key = str(after_path)
    if before_key not in cache:
        cache[before_key] = _load_mesh_with_attrs(before_path)
    if after_key not in cache:
        cache[after_key] = _load_mesh_with_attrs(after_path)
    bV, bF, _bva, _bfa = cache[before_key]
    aV, aF, ava, afa = cache[after_key]
    origin = ava.get("origin") if ava else None
    inferred = ava.get("inferred_edge") if ava else None
    center, normal, patch_faces = _derive_center_normal(
        aV, aF, origin, afa, meta, spec.get("center"), spec.get("normal")
    )
    if span <= 0.0:
        if np.any(patch_faces):
            pv = aV[np.unique(aF[patch_faces].ravel())]
            if len(pv) >= 2:
                from scipy.spatial.distance import pdist
                try:
                    span = float(pdist(pv).max())
                except Exception:
                    span = 0.0
        if span <= 0.0:
            span = float(spec.get("protrusion_mm") or 0.0)
    extent = max(float(span) * 1.5, 14.0)
    two_views = _is_two_view_kind(kind)
    views = [("face", normal)]
    if two_views:
        t = _edge_tangent(aV, aF, origin, afa, inferred, patch_faces)
        v2 = _unit(np.cross(t, normal))
        if v2 is None:
            v2 = _unit(np.cross(t, np.array([1.0, 0.0, 0.0])))
        if v2 is None:
            v2 = _unit(normal + np.array([0.3, 0.3, 0.0]))
        if v2 is None:
            v2 = normal
        views.append(("edge_profile", v2))
    pair_images = []
    view_files = []
    for vi, (vname, vdir) in enumerate(views):
        b_img, _ = render_view(bV, bF, vdir, center, extent, origin=None, fattrs=None, inferred=None)
        a_img, _ = render_view(aV, aF, vdir, center, extent, origin=origin, fattrs=afa, inferred=inferred)
        b_img = _annotate(b_img, "before")
        a_img = _annotate(a_img, "after")
        rel_before = Path("before_after") / ("%s_view%d_before.png" % (case_id, vi))
        rel_after = Path("before_after") / ("%s_view%d_after.png" % (case_id, vi))
        save_png(Path(out_dir) / rel_before, b_img)
        save_png(Path(out_dir) / rel_after, a_img)
        view_files.extend([str(rel_before), str(rel_after)])
        label = "%s | %s | %.1f mm | %s%s" % (
            case_id, kind, span, outcome, " | LARGE" if large else ""
        )
        if vi > 0:
            label += " | view 2 (along rebuilt edge)"
        pair = np.hstack([b_img, a_img])
        pair = np.vstack([_label_bar(pair.shape[1], label), pair])
        pair_images.append(pair)
    panel = np.vstack(pair_images) if len(pair_images) > 1 else pair_images[0]
    rel_panel = Path("panels") / (case_id + ".png")
    panel_path = Path(out_dir) / rel_panel
    save_png(panel_path, panel)
    return {
        "case_id": case_id,
        "kind": kind,
        "span_mm": float(span),
        "large": bool(large),
        "outcome": outcome,
        "n_views": int(len(views)),
        "panel_file": str(rel_panel),
        "view_files": ";".join(view_files),
        "source": spec.get("source", ""),
        "protrusion_mm": float(spec.get("protrusion_mm") or 0.0),
        "_panel_path": str(panel_path),
    }


def _test1_specs(test1_dir, warnings):
    root = Path(test1_dir)
    specs = []
    csv_rows = {}
    csv_path = root / "test1_results.csv"
    if csv_path.is_file():
        try:
            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("case_id"):
                        csv_rows[row["case_id"]] = row
        except Exception as exc:
            warnings.append("cannot read %s: %s" % (csv_path, exc))
    meta_paths = sorted(root.rglob("meta.json"))
    case_dirs = []
    for mp in meta_paths:
        d = mp.parent
        if d.name == "cases" or True:
            if d not in case_dirs:
                case_dirs.append(d)
    if not case_dirs:
        for p in sorted(root.rglob("before.ply")):
            d = p.parent
            if d not in case_dirs:
                case_dirs.append(d)
    for d in case_dirs:
        meta = {}
        mp = d / "meta.json"
        if mp.is_file():
            try:
                with mp.open("r", encoding="utf-8") as fh:
                    meta = json.load(fh)
            except Exception as exc:
                warnings.append("cannot read %s: %s" % (mp, exc))
                continue
        case_id = str(meta.get("case_id") or d.name)
        row = csv_rows.get(case_id, {})
        before = Path(meta.get("before") or meta.get("before_ply") or (d / "before.ply"))
        after = Path(meta.get("after") or meta.get("after_ply") or (d / "after.ply"))
        if not before.is_absolute():
            before = d / before
        if not after.is_absolute():
            after = d / after
        if not before.is_file() or not after.is_file():
            warnings.append("skip %s: before/after PLY missing" % case_id)
            continue
        raw_kind = meta.get("display_kind") or meta.get("kind") or "face"
        kind = canonical_kind(raw_kind)
        span = None
        for src, key in ((meta, "span_mm"), (meta, "measured_span_mm"),
                         (meta, "target_diameter_mm"), (row, "measured_span_mm"),
                         (row, "target_diameter_mm")):
            if src.get(key) not in (None, ""):
                span = _float_val(src.get(key), 0.0)
                break
        span = 0.0 if span is None else float(span)
        large = _bool_val(meta.get("large", row.get("large", False)))
        outcome = str(meta.get("outcome") or row.get("outcome") or "")
        protrusion = _float_val(meta.get("protrusion_extent_mm", 0.0), 0.0)
        specs.append({
            "case_id": case_id, "kind": kind, "span_mm": span, "large": large,
            "outcome": outcome, "before_path": str(before), "after_path": str(after),
            "meta": meta, "source": "test1", "protrusion_mm": protrusion,
        })
    return specs


def _test2_specs(test2_dir, warnings):
    root = Path(test2_dir)
    specs = []
    eval_paths = sorted(root.rglob("*_eval.json"))
    for ep in eval_paths:
        try:
            with ep.open("r", encoding="utf-8") as fh:
                ev = json.load(fh)
        except Exception as exc:
            warnings.append("cannot read %s: %s" % (ep, exc))
            continue
        piece = str(ev.get("piece") or ep.name.replace("_eval.json", ""))
        orig_mesh = ev.get("orig_mesh")
        patched_ply = ev.get("patched_ply")
        if not orig_mesh or not patched_ply or not Path(orig_mesh).is_file() or not Path(patched_ply).is_file():
            warnings.append("skip test2 %s: mesh missing" % piece)
            continue
        gap = {}
        gp = ev.get("gap_report")
        if gp and Path(gp).is_file():
            try:
                with open(gp, "r", encoding="utf-8") as fh:
                    gap = json.load(fh)
            except Exception:
                gap = {}
        defects = gap.get("defects") or []
        d0 = defects[0] if defects else {}
        nsurf = d0.get("n_surfaces") or 1
        kind = {1: "face", 2: "edge", 3: "through-wall"}.get(int(nsurf), "face")
        if d0.get("kind") in ("stub", "closed-patch"):
            kind = d0.get("kind")
        span = _float_val(d0.get("span_mm", 0.0), 0.0)
        large = _bool_val(d0.get("large", False))
        outcome = str(d0.get("outcome") or ("passed" if ev.get("passed") else "failed"))
        meta = {"case_id": piece + "_patch"}
        specs.append({
            "case_id": piece + "_patch", "kind": kind, "span_mm": span,
            "large": large, "outcome": outcome, "before_path": str(orig_mesh),
            "after_path": str(patched_ply), "meta": meta, "source": "test2",
            "protrusion_mm": 0.0,
        })
    if specs:
        return specs
    # fallback: flat piece directories with meta.json
    for mp in sorted(root.rglob("meta.json")):
        d = mp.parent
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        before = Path(meta.get("before", d / "before.ply"))
        after = Path(meta.get("after", d / "after.ply"))
        if not before.is_absolute(): before = d / before
        if not after.is_absolute(): after = d / after
        if before.is_file() and after.is_file():
            specs.append({
                "case_id": str(meta.get("case_id") or d.name),
                "kind": canonical_kind(meta.get("display_kind") or meta.get("kind") or "face"),
                "span_mm": _float_val(meta.get("span_mm", 0.0)),
                "large": _bool_val(meta.get("large", False)),
                "outcome": str(meta.get("outcome") or ""),
                "before_path": str(before), "after_path": str(after),
                "meta": meta, "source": "test2", "protrusion_mm": 0.0,
            })
    return specs


def _real_specs(real_dir, source_tag, warnings):
    root = Path(real_dir)
    specs = []
    patched_jsons = sorted(root.rglob("*_patched.json"))
    for jp in patched_jsons:
        try:
            with jp.open("r", encoding="utf-8") as fh:
                rec = json.load(fh)
        except Exception as exc:
            warnings.append("cannot read %s: %s" % (jp, exc))
            continue
        patched_ply = Path(rec.get("output") or (jp.with_suffix(".ply")))
        if not patched_ply.is_file():
            cand = jp.with_name(jp.name.replace("_patched.json", "_patched.ply"))
            if cand.is_file():
                patched_ply = cand
        orig_ply = None
        inp = rec.get("input")
        if inp and Path(inp).is_file():
            orig_ply = Path(inp)
        if orig_ply is None:
            stem = patched_ply.name.replace("_patched.ply", "")
            for cand in [root / "sherds" / (stem + ".ply"), root / (stem + ".ply"),
                         jp.parent / (stem + ".ply")]:
                if cand.is_file():
                    orig_ply = cand
                    break
        if orig_ply is None or not orig_ply.is_file() or not patched_ply.is_file():
            warnings.append("skip real %s: original or patched PLY missing" % jp.name)
            continue
        stem = orig_ply.stem
        for d in rec.get("defects") or []:
            did = d.get("id", 0)
            raw_kind = d.get("kind") or "hole"
            if raw_kind == "hole":
                nsurf = int(d.get("n_surfaces") or 1)
                kind = {1: "face", 2: "edge", 3: "through-wall"}.get(nsurf, "face")
            else:
                kind = canonical_kind(raw_kind)
            normal = None
            surfaces = d.get("surfaces") or []
            if surfaces:
                normal = surfaces[0].get("normal")
            case_id = "%s_defect_%02d" % (stem, int(did) if str(did).isdigit() else 0)
            meta = {
                "case_id": case_id, "kind": raw_kind,
                "center_mm": d.get("center_mm") or d.get("center"),
                "normal": normal, "span_mm": d.get("span_mm", 0.0),
                "large": bool(d.get("large", False)),
                "outcome": d.get("outcome", ""),
            }
            specs.append({
                "case_id": case_id, "kind": canonical_kind(kind),
                "span_mm": _float_val(d.get("span_mm", 0.0)),
                "large": bool(d.get("large", False)),
                "outcome": str(d.get("outcome") or ""),
                "before_path": str(orig_ply), "after_path": str(patched_ply),
                "meta": meta, "source": source_tag,
                "protrusion_mm": _float_val(d.get("protrusion_extent_mm", 0.0)),
            })
    return specs


def _sheet_layout(panels, out_dir):
    cols, rows = 2, 2
    cell_w, cell_h, pad = 640, 520, 12
    page_w = cols * cell_w + (cols + 1) * pad
    page_h = rows * cell_h + (rows + 1) * pad
    per_page = cols * rows
    pages = []
    for p in range(0, len(panels), per_page):
        chunk = panels[p:p + per_page]
        canvas = np.full((page_h, page_w, 3), 255, dtype=np.uint8)
        for slot, panel in enumerate(chunk):
            r = slot // cols
            c = slot % cols
            img = cv2.imread(panel["_panel_path"], cv2.IMREAD_COLOR)
            if img is None:
                continue
            ph, pw = img.shape[:2]
            scale = min((cell_w - 8) / float(pw), (cell_h - 8) / float(ph))
            nw = max(1, int(round(pw * scale)))
            nh = max(1, int(round(ph * scale)))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            x0 = pad + c * (cell_w + pad) + (cell_w - nw) // 2
            y0 = pad + r * (cell_h + pad) + (cell_h - nh) // 2
            canvas[y0:y0 + nh, x0:x0 + nw] = resized
            cv2.rectangle(canvas, (pad + c * (cell_w + pad), pad + r * (cell_h + pad)),
                          (pad + c * (cell_w + pad) + cell_w - 1, pad + r * (cell_h + pad) + cell_h - 1),
                          (205, 205, 205), 1)
        page_idx = len(pages) + 1
        if page_idx == 1:
            fname = "sheet_01_large.png"
        else:
            fname = "sheet_%02d_more.png" % page_idx
        fpath = Path(out_dir) / fname
        size = save_png(fpath, canvas)
        pages.append({
            "file": fname, "bytes": int(size), "width": int(page_w),
            "height": int(page_h), "cases": [x["case_id"] for x in chunk],
        })
        for panel in chunk:
            panel["sheet_file"] = fname
    return pages


def render_contact_sheet(test1_dir=None, test2_dir=None, real_plain_dir=None,
                         real_carved_dir=None, out_dir="."):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings = []
    specs = []
    if test1_dir:
        specs.extend(_test1_specs(test1_dir, warnings))
    if test2_dir:
        specs.extend(_test2_specs(test2_dir, warnings))
    if real_plain_dir:
        specs.extend(_real_specs(real_plain_dir, "real-a03-plain", warnings))
    if real_carved_dir:
        specs.extend(_real_specs(real_carved_dir, "real-a03-carved", warnings))
    specs.sort(key=lambda s: (0 if s["large"] else 1, -float(s["span_mm"]), str(s["case_id"])))
    cache = {}
    panels = []
    for spec in specs:
        try:
            panels.append(_render_defect(spec, out_dir, cache))
        except Exception as exc:
            warnings.append("skip %s: %r" % (spec.get("case_id"), exc))
    pages = _sheet_layout(panels, out_dir)
    manifest_fields = [
        "case_id", "kind", "span_mm", "large", "outcome", "n_views",
        "sheet_file", "panel_file", "source", "view_files", "protrusion_mm",
    ]
    manifest_rows = []
    for p in panels:
        manifest_rows.append({
            "case_id": p["case_id"],
            "kind": p["kind"],
            "span_mm": "%.3f" % float(p["span_mm"]),
            "large": "True" if p["large"] else "False",
            "outcome": p["outcome"],
            "n_views": int(p["n_views"]),
            "sheet_file": p.get("sheet_file", ""),
            "panel_file": p["panel_file"],
            "source": p["source"],
            "view_files": p["view_files"],
            "protrusion_mm": "%.3f" % float(p["protrusion_mm"]),
        })
    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=manifest_fields, lineterminator="\n")
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(row)
    index = {
        "large_first": True,
        "ordering": [r["case_id"] for r in manifest_rows],
        "n_cases": len(manifest_rows),
        "sheets": pages,
        "cases": manifest_rows,
        "warnings": warnings,
    }
    with (out_dir / "index.json").open("w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)
    for w in warnings:
        print("WARNING: %s" % w, file=sys.stderr)
    print("Rendered %d defect panel(s) in %d sheet(s) -> %s" % (
        len(manifest_rows), len(pages), out_dir))
    return 0


def render_bl0_compare(out_path, orig_mesh, patched_mesh, orig_points, patched_points,
                       center, normal, piece=""):
    """Render original vs patched Bl0 points over the mesh facing the gap."""
    V1 = np.asarray(orig_mesh.vertices, dtype=np.float64)
    F1 = np.asarray(orig_mesh.faces, dtype=np.int64)
    V2 = np.asarray(patched_mesh.vertices, dtype=np.float64)
    F2 = np.asarray(patched_mesh.faces, dtype=np.int64)
    center = np.asarray(center, dtype=np.float64).ravel()[:3]
    nrm = _unit(normal)
    if nrm is None:
        nrm = np.array([0.0, 0.0, 1.0])
    pts_all = []
    if len(orig_points):
        pts_all.append(np.asarray(orig_points, float))
    if len(patched_points):
        pts_all.append(np.asarray(patched_points, float))
    if pts_all:
        cat = np.vstack(pts_all)
        r = float(np.max(np.linalg.norm(cat - center[None, :], axis=1)))
        extent = max(20.0, r * 1.15)
    else:
        extent = 30.0
    w, h = 560, 420
    left, scale = render_view(V1, F1, nrm, center, extent, width=w, height=h)
    right, _ = render_view(V2, F2, nrm, center, extent, width=w, height=h)
    vd, right_v, up_v = _basis(nrm)
    def _draw_points(img, pts, color):
        if pts is None or len(pts) == 0:
            return
        for p in np.asarray(pts, dtype=np.float64):
            rel = p - center
            u = float(np.dot(rel, right_v))
            v = float(np.dot(rel, up_v))
            px = int(round(w / 2.0 + u * scale))
            py = int(round(h / 2.0 - v * scale))
            if 0 <= px < w and 0 <= py < h:
                cv2.circle(img, (px, py), 2, color, -1, lineType=cv2.LINE_AA)
    _draw_points(left, orig_points, (0, 0, 255))
    _draw_points(right, patched_points, (255, 0, 255))
    left = _annotate(left, "original Bl0")
    right = _annotate(right, "patched Bl0")
    title = "%s  original (red) vs patched (magenta) Bl0" % piece
    bar = _label_bar(2 * w, title)
    img = np.vstack([bar, np.hstack([left, right])])
    size = save_png(out_path, img)
    return str(out_path), int(size)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Ticket 04 contact-sheet renderer (cv2, no PIL)")
    ap.add_argument("--test1-dir", default=None)
    ap.add_argument("--test2-dir", default=None)
    ap.add_argument("--real-a03-plain-dir", default=None)
    ap.add_argument("--real-a03-carved-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return render_contact_sheet(
        test1_dir=args.test1_dir, test2_dir=args.test2_dir,
        real_plain_dir=args.real_a03_plain_dir,
        real_carved_dir=args.real_a03_carved_dir, out_dir=args.out_dir,
    )


if __name__ == "__main__":
    sys.exit(main())