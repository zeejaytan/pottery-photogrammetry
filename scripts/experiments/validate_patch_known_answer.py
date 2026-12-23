#!/usr/bin/env python3
"""Ticket 04 Test 1: known-answer clamp-hole patch validation in millimetres.

Cuts known holes / edge notches / through-wall notches, grafts a synthetic stub and
a synthetic closed patch on a clean sherd face, runs the ticket 03 patch CLI on an
isolated single-sherd input copy, and measures every patched vertex against the
removed real surface.  Writes test1_results.csv, test1_summary.json and one
cases/<case_id>/ directory per case.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PIPELINE_DIR = REPO_ROOT / "pipeline"
for _p in (str(PIPELINE_DIR), str(PIPELINE_DIR / "bin"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lib import hole_patch as hp  # noqa: E402
from lib import defect_detect as dd  # noqa: E402
import patch_clamp_holes as patch_cli  # noqa: E402
from render_fold import vertex_fold_deg  # noqa: E402

DEFAULT_RAW_MESH = (
    "/data/gpfs/projects/punim2657/Rabati2025/17062025/A03/work_colmap_openmvs/"
    "dense_fixed/scene_refined_mesh.ply"
)

CSV_FIELDS = [
    "case_id", "sherd", "kind", "size_bucket", "target_diameter_mm",
    "measured_span_mm", "outcome", "failed", "n_surfaces", "n_patched_verts",
    "median_abs_dev_mm", "p95_outward_mm", "max_outward_mm", "deepest_dip_mm",
    "scan_noise_mm", "n_inferred_edge_verts", "edge_dist_median_mm",
    "edge_dist_max_mm", "edge_shape_median_mm", "repaired_smoothness_rms_mm",
    "surrounding_face_rms_mm", "smoothness_ok", "large", "passed",
]

FACE_DIAMETERS = [4.0, 8.0, 12.0, 16.0, 20.0]
EDGE_DIAMETERS = [6.0, 10.0, 14.0, 18.0, 22.0]
THROUGH_DIAMETERS = [10.0, 15.0, 22.0]
EDGE_KINDS = ("hole_edge", "hole_through_wall")
ALL_KINDS = (
    "hole_face", "hole_edge", "hole_through_wall", "synthetic_stub",
    "synthetic_closed_patch",
)


def size_bucket(target_diameter_mm):
    d = float(target_diameter_mm)
    if d <= 7.0:
        return "small"
    if d <= 15.0:
        return "medium"
    return "large"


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


def load_trimesh_mesh(path):
    m = trimesh.load(str(path), process=False, force="mesh")
    if isinstance(m, trimesh.Scene):
        geoms = list(m.geometry.values())
        if len(geoms) == 1:
            m = geoms[0]
        else:
            m = trimesh.util.concatenate(tuple(geoms))
    if not isinstance(m, trimesh.Trimesh):
        raise RuntimeError("not a triangle mesh: %s" % path)
    return m


def _read_scale_json(path):
    with open(str(path), "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    val = doc.get("mm_per_unit") if isinstance(doc, dict) else None
    if type(val) not in (int, float) or not math.isfinite(float(val)) or float(val) <= 0.0:
        raise ValueError("scale json %s has no finite positive mm_per_unit" % path)
    return float(val)


def resolve_mm_per_unit(args):
    if args.sherd_dir is not None:
        if args.mm_per_unit is None:
            return 1.0
        val = float(args.mm_per_unit)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("--mm-per-unit must be finite and positive")
        return val
    if args.mm_per_unit is not None:
        val = float(args.mm_per_unit)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("--mm-per-unit must be finite and positive")
        return val
    scale_json = Path(args.scale_json) if args.scale_json else (
        Path(args.raw_mesh).parent / "scene_refined_mm.scale.json"
    )
    if not scale_json.is_file():
        raise ValueError(
            "no --mm-per-unit given and scale json not found: %s" % scale_json
        )
    return _read_scale_json(scale_json)


def extract_raw_sherds(raw_mesh, mm_per_unit, max_sherds=0):
    """Split the raw PLY into connected components; keep watertight >=2000-vertex ones."""
    mesh = load_trimesh_mesh(raw_mesh)
    comps = mesh.split(only_watertight=False)
    if not comps:
        comps = [mesh]
    kept = []
    for comp in comps:
        V = np.asarray(comp.vertices, dtype=np.float64) * float(mm_per_unit)
        F = np.asarray(comp.faces, dtype=np.int64).reshape((-1, 3))
        if len(V) < 2000 or len(F) == 0:
            continue
        if len(hp.find_boundary_loops(F)) != 0:
            continue
        kept.append((len(V), V, F))
    kept.sort(key=lambda t: -t[0])
    if max_sherds and max_sherds > 0:
        kept = kept[:int(max_sherds)]
    return [
        {"name": "sherd_%02d" % (i + 1), "V": V, "F": F}
        for i, (_n, V, F) in enumerate(kept)
    ]


def load_sherd_dir(sherd_dir, mm_per_unit, max_sherds=0):
    paths = sorted(Path(sherd_dir).glob("*.ply"))
    if max_sherds and max_sherds > 0:
        paths = paths[:int(max_sherds)]
    out = []
    for p in paths:
        m = load_trimesh_mesh(p)
        V = np.asarray(m.vertices, dtype=np.float64) * float(mm_per_unit)
        F = np.asarray(m.faces, dtype=np.int64).reshape((-1, 3))
        if len(V) == 0 or len(F) == 0:
            continue
        out.append({"name": p.stem, "V": V, "F": F})
    return out


def load_stub_points(csv_path):
    pts = []
    if not csv_path:
        return np.zeros((0, 3), dtype=np.float64)
    p = Path(csv_path)
    if not p.is_file():
        return np.zeros((0, 3), dtype=np.float64)
    with p.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        triples = [
            ("centroid_x_mm", "centroid_y_mm", "centroid_z_mm"),
            ("center_x_mm", "center_y_mm", "center_z_mm"),
            ("centre_x_mm", "centre_y_mm", "centre_z_mm"),
            ("x_mm", "y_mm", "z_mm"),
            ("x", "y", "z"),
            ("cx", "cy", "cz"),
        ]
        cols = None
        for c in triples:
            if all(k in fields for k in c):
                cols = c
                break
        if cols is None:
            return np.zeros((0, 3), dtype=np.float64)
        for row in reader:
            try:
                vals = [float(row[k]) for k in cols]
            except Exception:
                continue
            if all(math.isfinite(v) for v in vals):
                pts.append(vals)
    return np.asarray(pts, dtype=np.float64).reshape((-1, 3))


def detection_exclusion_points(V, F, normals, fold):
    pts = []
    try:
        stub_res = dd.detect_stubs(V, F, vertex_normals=normals, vertex_fold_deg=fold)
        closed_res = dd.detect_closed_patches(
            V, F, vertex_normals=normals, vertex_fold_deg=fold,
            stub_face_mask=stub_res.get("face_mask"),
        )
    except Exception:
        return np.zeros((0, 3), dtype=np.float64)
    for res, key in ((stub_res, "stubs"), (closed_res, "patches")):
        mask_v = np.asarray(res.get("vertices_mask", np.zeros(len(V), bool)), dtype=bool)
        if mask_v.shape[0] == len(V) and mask_v.any():
            pts.extend(V[mask_v])
        for rec in res.get(key, []) or []:
            c = rec.get("center") if isinstance(rec, dict) else None
            if c is None and isinstance(rec, dict):
                c = rec.get("center_mm")
            if c is not None:
                c = np.asarray(c, dtype=np.float64).ravel()[:3]
                if c.shape[0] == 3 and np.all(np.isfinite(c)):
                    pts.append(c)
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64).reshape((-1, 3))


def exclusion_points_for_sherd(V, F, stubs_pts=None):
    pts = []
    loops = hp.find_boundary_loops(F)
    if loops:
        idx = sorted(set(int(i) for lp in loops for i in lp))
        if idx:
            pts.append(V[np.asarray(idx, dtype=np.int64)])
    if stubs_pts is not None and len(stubs_pts):
        pts.append(np.asarray(stubs_pts, dtype=np.float64).reshape((-1, 3)))
    normals = dd.compute_vertex_normals(V, F)
    fold = dd.compute_vertex_fold_deg(V, F)
    det = detection_exclusion_points(V, F, normals, fold)
    if len(det):
        pts.append(det)
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(pts)


def _min_dist_to_points(points, ref):
    if ref is None or len(ref) == 0:
        return float("inf")
    tree = cKDTree(ref)
    d, _ = tree.query(points)
    return float(np.min(d))


def _write_ply(path, V, F, vertex_attrs=None, face_attrs=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = trimesh.Trimesh(
        vertices=np.asarray(V, dtype=np.float64),
        faces=np.asarray(F, dtype=np.int64),
        process=False,
    )
    if vertex_attrs:
        m.vertex_attributes = {k: np.asarray(v) for k, v in vertex_attrs.items()}
    if face_attrs:
        m.face_attributes = {k: np.asarray(v) for k, v in face_attrs.items()}
    m.export(str(path), file_type="ply")


def _submesh(V, F, face_ids):
    face_ids = np.asarray(face_ids, dtype=np.int64)
    Fsub = np.asarray(F, dtype=np.int64)[face_ids] if len(face_ids) else np.empty((0, 3), np.int64)
    if len(Fsub) == 0:
        return np.empty((0, 3), np.float64), np.empty((0, 3), np.int64)
    used = np.unique(Fsub.ravel())
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return np.asarray(V, dtype=np.float64)[used], remap[Fsub]


def _face_normals(V, F):
    tri = np.asarray(V, dtype=np.float64)[np.asarray(F, dtype=np.int64)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln < 1e-15] = 1.0
    return n / ln


def _local_surface_cluster_count(V, F, site, radius, margin_mm=3.0):
    cent = np.asarray(V, dtype=np.float64)[np.asarray(F, dtype=np.int64)].mean(axis=1)
    ids = np.nonzero(np.linalg.norm(cent - np.asarray(site, dtype=np.float64), axis=1) <= float(radius) + float(margin_mm))[0]
    if len(ids) == 0:
        return 0
    return _normal_cluster_count(_face_normals(V, np.asarray(F, dtype=np.int64)[ids]), 45.0)


def _normal_cluster_count(normals, angle_deg=45.0):
    if len(normals) == 0:
        return 0
    cos_t = math.cos(math.radians(angle_deg))
    centers = []
    for n in normals:
        n = np.asarray(n, dtype=np.float64)
        ln = float(np.linalg.norm(n))
        if ln < 1e-15:
            continue
        n = n / ln
        placed = False
        for c in centers:
            if float(np.dot(n, c)) > cos_t:
                placed = True
                break
        if not placed:
            centers.append(n)
    return len(centers)


def _patch_vertices_mask(V, site, normal, radius, surface_tol=3.0, normal_dot=0.25):
    Vnorm = dd.compute_vertex_normals(V, np.asarray([[0, 1, 2]], dtype=np.int64)) if False else None
    d = V - np.asarray(site, dtype=np.float64)
    along = d @ normal
    tangent = d - along[:, None] * normal[None, :]
    td = np.linalg.norm(tangent, axis=1)
    return (td <= float(radius)) & (np.abs(along) <= float(surface_tol))


def _site_normal(V, F, normals, idx):
    n = normals[int(idx)].copy() if normals is not None else np.zeros(3)
    ln = float(np.linalg.norm(n))
    if ln < 1e-9:
        # fall back to mean of adjacent face normals
        fn = _face_normals(V, F[np.any(F == int(idx), axis=1)])
        n = fn.mean(axis=0) if len(fn) else np.array([0.0, 0.0, 1.0])
        ln = float(np.linalg.norm(n))
    if ln < 1e-9:
        n = np.array([0.0, 0.0, 1.0])
        ln = 1.0
    return n / ln


def select_clean_face_sites(V, F, fold, normals, excl_pts, diameters, used, rng,
                            radius_extra=5.0, clean_deg=35.0):
    """Yield (site_index, target_diameter, radius) choices on clean face."""
    n = len(V)
    tree_v = cKDTree(V)
    clean = np.asarray(fold, dtype=np.float64) <= float(clean_deg)
    idxs = np.nonzero(clean)[0]
    if excl_pts is not None and len(excl_pts):
        d_ex, _ = cKDTree(excl_pts).query(V)
        idxs = idxs[d_ex[idxs] > 10.0]
    if len(idxs) == 0:
        return []
    # Deterministic shuffled order; scan at most a bounded number of candidates.
    order = list(idxs)
    rng.shuffle(order)
    if len(order) > 500:
        order = order[:500]
    results = []
    for target_d in diameters:
        r = float(target_d) / 2.0
        best = None
        best_score = -1.0
        checked = 0
        for idx in order:
            s = V[int(idx)]
            if excl_pts is not None and len(excl_pts):
                if _min_dist_to_points(s.reshape(1, 3), excl_pts) <= 10.0:
                    continue
            # separation from already chosen places
            ok_sep = True
            score = float("inf")
            if used:
                score = min(float(np.linalg.norm(s - u_s)) for u_s, _ur in used)
                max_ur = max(float(ur) for _us, ur in used)
                if score <= r + max_ur + 2.0:
                    ok_sep = False
            if not ok_sep:
                continue
            neigh = tree_v.query_ball_point(s, r + radius_extra)
            if neigh:
                if float(np.max(fold[np.asarray(neigh, dtype=np.int64)])) > float(clean_deg):
                    continue
            if used:
                checked += 1
                if score > best_score:
                    best_score = score
                    best = (int(idx), float(target_d), r)
                    if checked >= 40:
                        break
            else:
                best = (int(idx), float(target_d), r)
                break
        if best is not None:
            results.append(best)
            used.append((V[best[0]].copy(), best[2]))
    return results


def make_sphere_cut(V, F, site, radius):
    cent = np.asarray(V, dtype=np.float64)[np.asarray(F, dtype=np.int64)].mean(axis=1)
    mask = np.linalg.norm(cent - np.asarray(site, dtype=np.float64), axis=1) <= float(radius)
    face_ids = np.nonzero(mask)[0]
    if len(face_ids) == 0:
        return None
    keep = ~mask
    F_before = np.asarray(F, dtype=np.int64)[keep]
    if len(F_before) == 0:
        return None
    loops = hp.find_boundary_loops(F_before)
    if len(loops) != 1:
        return None
    return face_ids


def _real_edge_from_faces(V, F, fold, removed_ids, threshold=40.0):
    used = np.unique(np.asarray(F, dtype=np.int64)[np.asarray(removed_ids, dtype=np.int64)].ravel())
    is_edge = np.zeros(len(V), dtype=bool)
    if len(used):
        is_edge[used] = np.asarray(fold, dtype=np.float64)[used] >= float(threshold)
    # unique undirected edges
    F = np.asarray(F, dtype=np.int64)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.sort(e, axis=1)
    if len(e):
        e = np.unique(e, axis=0)
    sel = e[is_edge[e[:, 0]] & is_edge[e[:, 1]]] if len(e) else np.empty((0, 2), np.int64)
    pts = np.asarray(V, dtype=np.float64)[np.nonzero(is_edge)[0]]
    segs = np.asarray(V, dtype=np.float64)[sel] if len(sel) else np.empty((0, 2, 3), np.float64)
    return pts, segs


def _write_case_inputs(case_dir, V_before, F_before, removed_ids, V_orig, F_orig,
                       meta, vertex_attrs=None):
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_ply(case_dir / "before.ply", V_before, F_before, vertex_attrs=vertex_attrs)
    Vr, Fr = _submesh(V_orig, F_orig, removed_ids)
    _write_ply(case_dir / "removed.ply", Vr, Fr)
    return case_dir


def run_patch_case(case_dir, config_path=None):
    case_dir = Path(case_dir)
    before = case_dir / "before.ply"
    with tempfile.TemporaryDirectory(prefix="patch_known_answer_") as td:
        td = Path(td)
        in_dir = td / "in"
        out_dir = td / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(before), str(in_dir / "sherd_01.ply"))
        argv = ["--in-dir", str(in_dir), "--out-dir", str(out_dir), "--mm-per-unit", "1"]
        if config_path:
            argv += ["--config", str(config_path)]
        rc = int(patch_cli.main(argv) or 0)
        out_ply = out_dir / "sherd_01_patched.ply"
        out_json = out_dir / "sherd_01_patched.json"
        if out_ply.is_file():
            shutil.copy2(str(out_ply), str(case_dir / "after.ply"))
        if out_json.is_file():
            shutil.copy2(str(out_json), str(case_dir / "record.json"))
        return rc


def distances_to_segments(points, seg_a, seg_b):
    points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    if len(points) == 0:
        return np.zeros((0,), dtype=np.float64)
    if seg_a is None or len(seg_a) == 0:
        return np.full((len(points),), np.nan, dtype=np.float64)
    seg_a = np.asarray(seg_a, dtype=np.float64).reshape((-1, 3))
    seg_b = np.asarray(seg_b, dtype=np.float64).reshape((-1, 3))
    ab = seg_b - seg_a
    l2 = np.maximum((ab * ab).sum(axis=1), 1e-15)
    out = np.full((len(points),), np.inf, dtype=np.float64)
    # chunk over points to keep memory bounded
    chunk = max(1, int(2_000_000 / max(1, len(seg_a))))
    for start in range(0, len(points), chunk):
        P = points[start:start + chunk]
        AP = P[:, None, :] - seg_a[None, :, :]
        t = np.clip((AP * ab[None, :, :]).sum(axis=2) / l2[None, :], 0.0, 1.0)
        proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d = np.sqrt(np.maximum(((P[:, None, :] - proj) ** 2).sum(axis=2), 0.0))
        out[start:start + chunk] = d.min(axis=1)
    return out


def pooled_scan_noise_mm(surfaces):
    vals = []
    for s in surfaces or []:
        if not isinstance(s, dict):
            continue
        rms = s.get("rms_mm", s.get("rms", None))
        if rms is None:
            continue
        try:
            r = float(rms)
        except Exception:
            continue
        if not math.isfinite(r):
            continue
        w = s.get("n_ring_vertices", 0)
        try:
            w = float(w)
        except Exception:
            w = 0.0
        if not math.isfinite(w) or w <= 0.0:
            w = 1.0
        vals.append((r, w))
    if not vals:
        return 0.0, []
    wsum = sum(w for _r, w in vals)
    pooled = math.sqrt(sum(w * r * r for r, w in vals) / wsum)
    return float(pooled), [float(r) for r, _w in vals]


def _pick_defect(record, meta):
    defects = record.get("defects") or []
    if not defects:
        return None
    if len(defects) == 1:
        return defects[0]
    center = meta.get("center_mm")
    if center is None:
        return defects[0]
    c = np.asarray(center, dtype=np.float64)
    best = None
    best_d = float("inf")
    for d in defects:
        dc = d.get("center_mm") or d.get("center")
        if dc is None:
            continue
        dist = float(np.linalg.norm(np.asarray(dc, dtype=np.float64) - c))
        if dist < best_d:
            best_d = dist
            best = d
    return best if best is not None else defects[0]


def case_pass_gate(kind, outcome, failed, p95_outward_mm, scan_noise_mm,
                   n_inferred_edge_verts=0, edge_dist_median_mm=float("nan"),
                   edge_shape_median_mm=float("nan")):
    if outcome != "repaired" or bool(failed):
        return False
    if not (math.isfinite(float(p95_outward_mm)) and math.isfinite(float(scan_noise_mm))):
        return False
    if float(p95_outward_mm) > float(scan_noise_mm):
        return False
    if kind in EDGE_KINDS:
        if int(n_inferred_edge_verts) <= 0:
            return False
        if not math.isfinite(float(edge_dist_median_mm)):
            return False
        if float(edge_dist_median_mm) > 0.5:
            return False
        if not math.isfinite(float(edge_shape_median_mm)):
            return False
        if abs(float(edge_shape_median_mm)) > float(scan_noise_mm):
            return False
    return True


def _fallback_removed_edge(Vrem, Frem):
    if len(Frem) == 0:
        return np.zeros((0, 3), np.float64), np.empty((0, 2, 3), np.float64)
    try:
        fold = vertex_fold_deg(trimesh.Trimesh(vertices=Vrem, faces=Frem, process=False))
    except Exception:
        return np.zeros((0, 3), np.float64), np.empty((0, 2, 3), np.float64)
    used = np.unique(Frem.ravel())
    is_edge = np.zeros(len(Vrem), dtype=bool)
    is_edge[used] = fold[used] >= 40.0
    e = np.vstack([Frem[:, [0, 1]], Frem[:, [1, 2]], Frem[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0) if len(e) else e
    sel = e[is_edge[e[:, 0]] & is_edge[e[:, 1]]] if len(e) else np.empty((0, 2), np.int64)
    return Vrem[np.nonzero(is_edge)[0]], (Vrem[sel] if len(sel) else np.empty((0, 2, 3), np.float64))


def _seam_edge_from_removed_and_surfaces(Vrem, Frem, surfaces):
    """Extract interior edges of removed.ply where incident faces map to different fitted surfaces."""
    empty_pts = np.empty((0, 3), dtype=np.float64)
    empty_segs = np.empty((0, 2, 3), dtype=np.float64)
    Vrem = np.asarray(Vrem, dtype=np.float64).reshape((-1, 3))
    Frem = np.asarray(Frem, dtype=np.int64).reshape((-1, 3))
    if len(Vrem) == 0 or len(Frem) == 0 or not surfaces:
        return empty_pts, empty_segs
    s_norms = []
    for s in surfaces:
        if not isinstance(s, dict):
            continue
        nv = s.get("normal")
        if nv is None:
            continue
        arr = np.asarray(nv, dtype=np.float64).reshape(-1)
        if arr.size != 3 or not np.all(np.isfinite(arr)):
            continue
        ln = float(np.linalg.norm(arr))
        if ln > 1e-12:
            s_norms.append(arr / ln)
    if len(s_norms) < 2:
        return empty_pts, empty_segs
    sn = np.asarray(s_norms, dtype=np.float64)
    v0 = Vrem[Frem[:, 0]]
    v1 = Vrem[Frem[:, 1]]
    v2 = Vrem[Frem[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fln = np.linalg.norm(fn, axis=1, keepdims=True)
    fln[fln < 1e-15] = 1.0
    fn = fn / fln
    flab = np.argmax(fn @ sn.T, axis=1)
    edge_faces = {}
    for fi, tri in enumerate(Frem):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces.setdefault(key, []).append(fi)
    seam_edges = [
        key for key, fids in edge_faces.items()
        if len(fids) == 2 and flab[fids[0]] != flab[fids[1]]
    ]
    if not seam_edges:
        return empty_pts, empty_segs
    seam_arr = np.asarray(seam_edges, dtype=np.int64)
    uniq_vids = np.unique(seam_arr.ravel())
    return Vrem[uniq_vids], Vrem[seam_arr]


def _closest_point_on_mesh(mesh, points):
    """Exact closest point on triangles without rtree (uses cKDTree + trimesh.triangles)."""
    pts = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    n = len(pts)
    if n == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
        )
    V = np.asarray(mesh.vertices, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(mesh.faces, dtype=np.int64).reshape((-1, 3))
    nf = len(F)
    if nf == 0:
        raise RuntimeError("mesh has no faces for closest_point query")
    tris = V[F]
    if nf <= 64:
        cand_all = np.arange(nf, dtype=np.int64)
        closest = np.empty((n, 3), dtype=np.float64)
        dists = np.empty((n,), dtype=np.float64)
        fids = np.empty((n,), dtype=np.int64)
        for i in range(n):
            p_rep = np.repeat(pts[i : i + 1], nf, axis=0)
            q_all = trimesh.triangles.closest_point(tris, p_rep)
            d_all = np.linalg.norm(q_all - pts[i : i + 1], axis=1)
            best = int(np.argmin(d_all))
            closest[i] = q_all[best]
            dists[i] = d_all[best]
            fids[i] = cand_all[best]
        return closest, dists, fids

    centroids = tris.mean(axis=1)
    ct = cKDTree(centroids)
    vt = cKDTree(V)
    v2f = [[] for _ in range(len(V))]
    for fi, (a, b, c) in enumerate(F):
        v2f[int(a)].append(fi)
        v2f[int(b)].append(fi)
        v2f[int(c)].append(fi)
    kc = min(nf, 16)
    kv = min(len(V), 8)
    _, ci_arr = ct.query(pts, k=kc)
    _, vi_arr = vt.query(pts, k=kv)
    if kc == 1:
        ci_arr = ci_arr[:, None]
    if kv == 1:
        vi_arr = vi_arr[:, None]
    closest = np.empty((n, 3), dtype=np.float64)
    dists = np.empty((n,), dtype=np.float64)
    fids = np.empty((n,), dtype=np.int64)
    for i in range(n):
        cset = set(int(x) for x in ci_arr[i])
        for vi in vi_arr[i]:
            cset.update(v2f[int(vi)])
        cidx = np.asarray(sorted(cset), dtype=np.int64)
        p_rep = np.repeat(pts[i : i + 1], len(cidx), axis=0)
        q_all = trimesh.triangles.closest_point(tris[cidx], p_rep)
        d_all = np.linalg.norm(q_all - pts[i : i + 1], axis=1)
        best = int(np.argmin(d_all))
        closest[i] = q_all[best]
        dists[i] = d_all[best]
        fids[i] = cidx[best]
    return closest, dists, fids


def compute_case_metrics(case_dir, meta, write_meta=True):
    case_dir = Path(case_dir)
    after = case_dir / "after.ply"
    record_path = case_dir / "record.json"
    row = {k: None for k in CSV_FIELDS}
    row["case_id"] = meta["case_id"]
    row["sherd"] = meta["sherd"]
    row["kind"] = meta["kind"]
    row["size_bucket"] = meta["size_bucket"]
    row["target_diameter_mm"] = float(meta["target_diameter_mm"])
    record = {}
    if record_path.is_file():
        with open(record_path, "r", encoding="utf-8") as fh:
            record = json.load(fh)
    d = _pick_defect(record, meta)
    outcome = ""
    failed = True
    n_surfaces = 0
    span = float(meta.get("span_mm", meta["target_diameter_mm"]) or 0.0)
    large = bool(meta.get("large", False))
    repaired_sm = float("nan")
    surrounding_sm = float("nan")
    surfaces = []
    if d is not None:
        outcome = str(d.get("outcome", ""))
        failed = bool(d.get("failed", False))
        n_surfaces = int(d.get("n_surfaces", 0) or 0)
        if d.get("span_mm") is not None:
            span = float(d.get("span_mm"))
        large = bool(d.get("large", large))
        repaired_sm = float(d.get("repaired_smoothness_rms_mm", float("nan")))
        surrounding_sm = float(d.get("surrounding_face_rms_mm", float("nan")))
        surfaces = d.get("surfaces") or []
    else:
        outcome = "no-defect"
        failed = True
    row["measured_span_mm"] = float(span)
    row["outcome"] = outcome
    row["failed"] = bool(failed)
    row["n_surfaces"] = int(n_surfaces)
    row["large"] = bool(large)
    scan_noise, rms_list = pooled_scan_noise_mm(surfaces)
    row["scan_noise_mm"] = float(scan_noise)
    row["repaired_smoothness_rms_mm"] = float(repaired_sm) if math.isfinite(repaired_sm) else None
    row["surrounding_face_rms_mm"] = float(surrounding_sm) if math.isfinite(surrounding_sm) else None
    smooth_ok = bool(
        math.isfinite(repaired_sm) and math.isfinite(surrounding_sm)
        and repaired_sm <= max(surrounding_sm, scan_noise)
    )
    row["smoothness_ok"] = smooth_ok
    meta["surface_rms_list_mm"] = rms_list
    meta["scan_noise_mm"] = float(scan_noise)
    meta["span_mm"] = float(span)
    meta["measured_span_mm"] = float(span)
    meta["n_views"] = 2 if meta["kind"] in EDGE_KINDS else 1
    meta["large"] = bool(large)
    meta["outcome"] = outcome
    meta["failed"] = bool(failed)
    meta["n_surfaces"] = int(n_surfaces)
    # Patched vertices against removed real surface (scoped to the cut hole neighborhood)
    removed_path = case_dir / "removed.ply"
    removed = None
    Vrem_arr = np.empty((0, 3), dtype=np.float64)
    Frem_arr = np.empty((0, 3), dtype=np.int64)
    if removed_path.is_file():
        removed = load_trimesh_mesh(removed_path)
        Vrem_arr = np.asarray(removed.vertices, dtype=np.float64).reshape((-1, 3))
        Frem_arr = np.asarray(removed.faces, dtype=np.int64).reshape((-1, 3))
    n_patched = 0
    signed = np.zeros((0,), dtype=np.float64)
    origin1 = None
    inferred1 = None
    if after.is_file():
        V_after, F_after, vattrs, _fattrs = hp.load_ply_with_attributes(after)
        if "origin" not in vattrs or "inferred_edge" not in vattrs:
            raise RuntimeError("after.ply is missing origin or inferred_edge: %s" % after)
        V_after = np.asarray(V_after, dtype=np.float64)
        origin = np.asarray(vattrs["origin"], dtype=np.uint8)
        inferred = np.asarray(vattrs["inferred_edge"], dtype=np.uint8)
        if len(Vrem_arr) > 0:
            rc = Vrem_arr.mean(axis=0)
            rr = float(np.max(np.linalg.norm(Vrem_arr - rc, axis=1)))
            local_rad = rr + max(5.0, 0.5 * float(span))
            local_mask = np.linalg.norm(V_after - rc, axis=1) <= local_rad
            origin1 = (origin == 1) & local_mask
            inferred1 = (inferred == 1) & local_mask
        else:
            origin1 = origin == 1
            inferred1 = inferred == 1
        n_patched = int(origin1.sum())
        if n_patched > 0 and removed is not None and len(Frem_arr):
            pts = V_after[origin1]
            cp = _closest_point_on_mesh(removed, pts)
            q = np.asarray(cp[0], dtype=np.float64)
            tri = np.asarray(cp[2], dtype=np.int64)
            fn = np.asarray(removed.face_normals, dtype=np.float64)[tri]
            ln = np.linalg.norm(fn, axis=1, keepdims=True)
            ln[ln < 1e-15] = 1.0
            fn = fn / ln
            signed = np.einsum("ij,ij->i", pts - q, fn)
        n_inf = int(inferred1.sum())
    else:
        V_after = None; F_after = None; origin = None; inferred = None; n_inf = 0
    if n_patched > 0 and len(signed):
        row["median_abs_dev_mm"] = float(np.median(np.abs(signed)))
        row["p95_outward_mm"] = float(np.percentile(signed, 95))
        row["max_outward_mm"] = float(np.max(signed))
        row["deepest_dip_mm"] = float(np.min(signed))
    else:
        row["median_abs_dev_mm"] = None
        row["p95_outward_mm"] = float("nan")
        row["max_outward_mm"] = None
        row["deepest_dip_mm"] = None
    row["n_patched_verts"] = int(n_patched)
    row["n_inferred_edge_verts"] = int(n_inf)
    edge_dist_med = None; edge_dist_max = None; edge_shape = None
    if meta["kind"] in EDGE_KINDS:
        pts = np.empty((0, 3), dtype=np.float64)
        segs = np.empty((0, 2, 3), dtype=np.float64)
        have_seam = False
        if len(Vrem_arr) > 0 and len(Frem_arr) > 0 and len(surfaces) >= 2:
            s_pts, s_segs = _seam_edge_from_removed_and_surfaces(Vrem_arr, Frem_arr, surfaces)
            if len(s_segs) > 0:
                pts, segs = s_pts, s_segs
                have_seam = True
        if not have_seam:
            m_pts, m_segs = meta.get("real_edge_points"), meta.get("real_edge_segments")
            have_meta_edges = m_pts is not None and m_segs is not None
            if have_meta_edges:
                m_pts = np.asarray(m_pts, dtype=np.float64).reshape((-1, 3)) if len(m_pts) else np.empty((0, 3), dtype=np.float64)
                m_segs = np.asarray(m_segs, dtype=np.float64).reshape((-1, 2, 3)) if len(m_segs) else np.empty((0, 2, 3), dtype=np.float64)
                if len(m_pts) > 0 or len(m_segs) > 0:
                    pts, segs = m_pts, m_segs
                else:
                    have_meta_edges = False
            if not have_meta_edges and len(Vrem_arr) > 0 and len(Frem_arr) > 0:
                pts, segs = _fallback_removed_edge(Vrem_arr, Frem_arr)
        if len(segs):
            seg_a = segs[:, 0, :]; seg_b = segs[:, 1, :]
            edge_metric_pts = pts if len(pts) else np.empty((0, 3))
            if len(edge_metric_pts) == 0:
                edge_metric_pts = seg_a
        else:
            seg_a = np.asarray(pts, dtype=np.float64).reshape((-1, 3))
            seg_b = seg_a.copy()
        if inferred1 is not None and n_inf > 0:
            inf_pts = V_after[inferred1]
            dd_vals = distances_to_segments(inf_pts, seg_a, seg_b)
            edge_dist_med = float(np.median(dd_vals))
            edge_dist_max = float(np.max(dd_vals))
        if origin1 is not None and n_patched > 0:
            orig_pts = V_after[origin1]
            d_edge = distances_to_segments(orig_pts, seg_a, seg_b)
            near = d_edge <= 3.0
            if np.any(near) and len(signed):
                edge_shape = float(np.median(signed[near]))
        # store real edge in meta for renderer / reproducibility
        meta["real_edge_points"] = np.asarray(pts, dtype=np.float64).tolist() if len(pts) else []
        meta["real_edge_segments"] = np.asarray(segs, dtype=np.float64).reshape((-1, 2, 3)).tolist() if len(segs) else []
    row["edge_dist_median_mm"] = edge_dist_med
    row["edge_dist_max_mm"] = edge_dist_max
    row["edge_shape_median_mm"] = edge_shape
    passed = case_pass_gate(
        meta["kind"], outcome, failed,
        row["p95_outward_mm"] if row["p95_outward_mm"] is not None else float("nan"),
        scan_noise, n_inf,
        edge_dist_med if edge_dist_med is not None else float("nan"),
        edge_shape if edge_shape is not None else float("nan"),
    )
    row["passed"] = bool(passed)
    meta["passed"] = bool(passed)
    meta["metrics"] = {
        k: (None if isinstance(v, float) and not math.isfinite(v) else v)
        for k, v in row.items() if k not in ("case_id", "sherd", "kind")
    }
    if write_meta:
        with open(case_dir / "meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
    return row


def _build_hole_or_edge_case(case_dir, V, F, removed_ids, removed_kind, target_d,
                             meta, fold):
    keep = np.ones(len(F), dtype=bool)
    keep[np.asarray(removed_ids, dtype=np.int64)] = False
    F_before = np.asarray(F, dtype=np.int64)[keep]
    meta = dict(meta)
    meta["target_diameter_mm"] = float(target_d)
    meta["size_bucket"] = size_bucket(target_d)
    if removed_kind in EDGE_KINDS:
        pts, segs = _real_edge_from_faces(V, F, fold, removed_ids)
        meta["real_edge_points"] = pts.tolist() if len(pts) else []
        meta["real_edge_segments"] = segs.tolist() if len(segs) else []
    _write_case_inputs(case_dir, V, F_before, removed_ids, V, F, meta)
    return meta


def _graft_stub(V, F, site, normal, radius, height):
    mask = _patch_vertices_mask(V, site, normal, radius, surface_tol=3.0)
    V2 = np.asarray(V, dtype=np.float64).copy()
    if not np.any(mask):
        return None, None
    # Manifold protruding frustum/boss with a concave collar: flat raised top
    # inside half the base radius, sloped wall to a short collar step at the base.
    d = np.asarray(V, dtype=np.float64)[mask] - np.asarray(site, dtype=np.float64)
    along = d @ normal
    tangent = d - along[:, None] * normal[None, :]
    td = np.linalg.norm(tangent, axis=1)
    rr = max(float(radius), 1e-6)
    prof = np.clip((rr - td) / (0.5 * rr), 0.0, 1.0)
    prof = np.maximum(prof, 0.35)
    V2[mask] = V2[mask] + (float(height) * prof)[:, None] * np.asarray(normal, dtype=np.float64)[None, :]
    removed_ids = np.nonzero(np.any(mask[np.asarray(F, dtype=np.int64)], axis=1))[0]
    if len(removed_ids) == 0:
        return None, None
    return V2, (mask, removed_ids)


def _graft_hump(V, F, site, normal, radius=5.0, amplitude=2.5, sigma=3.5):
    d = np.asarray(V, dtype=np.float64) - np.asarray(site, dtype=np.float64)
    along = d @ normal
    tangent = d - along[:, None] * normal[None, :]
    td = np.linalg.norm(tangent, axis=1)
    mask = (td <= float(radius)) & (np.abs(along) <= 3.0)
    if not np.any(mask):
        return None, None, None
    edge_exp = math.exp(-(float(radius) / float(sigma)) ** 2)
    prof = (np.exp(-(td[mask] / float(sigma)) ** 2) - edge_exp) / max(1e-9, 1.0 - edge_exp)
    prof = np.clip(prof, 0.0, 1.0)
    V2 = np.asarray(V, dtype=np.float64).copy()
    V2[mask] = V2[mask] + (float(amplitude) * prof)[:, None] * normal[None, :]
    removed_ids = np.nonzero(np.any(mask[np.asarray(F, dtype=np.int64)], axis=1))[0]
    if len(removed_ids) == 0:
        return None, None, None
    return V2, mask, removed_ids


def _smooth_patch_case(case_dir, V, F, site, normal, meta, radius=5.0):
    d = np.asarray(V, dtype=np.float64) - np.asarray(site, dtype=np.float64)
    along = d @ normal
    tangent = d - along[:, None] * normal[None, :]
    td = np.linalg.norm(tangent, axis=1)
    mask = (td <= float(radius)) & (np.abs(along) <= 3.0)
    if not np.any(mask):
        return None
    removed_ids = np.nonzero(np.any(mask[np.asarray(F, dtype=np.int64)], axis=1))[0]
    if len(removed_ids) == 0:
        return None
    n_views = np.full(len(V), 20, dtype=np.uint8)
    n_views[mask] = 0
    meta = dict(meta)
    meta["target_diameter_mm"] = 10.0
    meta["size_bucket"] = size_bucket(10.0)
    _write_case_inputs(case_dir, V, F, removed_ids, V, F, meta,
                       vertex_attrs={"n_views": n_views})
    return meta


def _generate_cases_for_sherd(out_dir, sherd, config_path, rng, stubs_pts):
    V = np.asarray(sherd["V"], dtype=np.float64)
    F = np.asarray(sherd["F"], dtype=np.int64)
    name = sherd["name"]
    normals = dd.compute_vertex_normals(V, F)
    fold = vertex_fold_deg(trimesh.Trimesh(vertices=V, faces=F, process=False))
    excl = exclusion_points_for_sherd(V, F, stubs_pts)
    cases = []
    def save_case(case_id, kind, meta_base, builder):
        case_dir = Path(out_dir) / "cases" / case_id
        meta = {"case_id": case_id, "sherd": name, "kind": kind,
                "display_kind": canonical_kind(kind), **meta_base}
        built = builder(case_dir, meta)
        if built is None:
            if case_dir.exists():
                shutil.rmtree(str(case_dir))
            print("  skip %s (does not fit cleanly)" % case_id)
            return
        rc = run_patch_case(case_dir, config_path)
        row = compute_case_metrics(case_dir, built)
        if int(row.get("n_patched_verts") or 0) == 0 and row.get("outcome") == "repaired":
            print("  skip %s (patch added no new vertices; no metric to measure)" % case_id)
            shutil.rmtree(str(case_dir))
            return
        row["_cli_rc"] = rc
        cases.append((row, built, rc))
        print("  %s: %s span=%.1fmm outcome=%s p95=%.3f noise=%.3f pass=%s" % (
            case_id, kind, float(row["measured_span_mm"] or 0.0), row["outcome"],
            float(row["p95_outward_mm"]) if row["p95_outward_mm"] is not None and math.isfinite(float(row["p95_outward_mm"])) else float("nan"),
            float(row["scan_noise_mm"] or 0.0), row["passed"],
        ))
    # ---- hole_face ----
    used_face = []
    face_sites = select_clean_face_sites(
        V, F, fold, normals, excl, FACE_DIAMETERS[:5], used_face, rng
    )
    for i, (idx, target_d, radius) in enumerate(face_sites):
        site = V[int(idx)].copy()
        rem = make_sphere_cut(V, F, site, radius)
        if rem is None:
            continue
        case_id = "%s_hole_face_%02d" % (name, i + 1)
        def builder(case_dir, meta, site=site, rem=rem, target_d=target_d, radius=radius):
            meta["center_mm"] = site.tolist()
            meta["normal"] = normals[int(idx)].tolist()
            meta["radius_mm"] = float(radius)
            return _build_hole_or_edge_case(
                case_dir, V, F, rem, "hole_face", target_d, meta, fold
            )
        save_case(case_id, "hole_face", {"site_index": int(idx)}, builder)
    # ---- hole_edge (sharp and worn runs when present) ----
    used_edge = []
    # 44.5 deg floor absorbs float32 PLY coordinate round-trip on an exact-45 deg run.
    sharp = np.nonzero(np.asarray(fold) > 65.0)[0]
    worn = np.nonzero((np.asarray(fold) >= 44.5) & (np.asarray(fold) <= 65.0))[0]
    d_excl = cKDTree(excl).query(V)[0] if len(excl) else np.full(len(V), np.inf)
    sharp = sharp[d_excl[sharp] > 10.0]
    worn = worn[d_excl[worn] > 10.0]
    sharp = list(rng.permutation(sharp)) if len(sharp) else []
    worn = list(rng.permutation(worn)) if len(worn) else []
    edge_selected = 0
    for ti, target_d in enumerate(EDGE_DIAMETERS):
        if edge_selected >= 5:
            break
        r = float(target_d) / 2.0
        pref_worn = bool(worn and (ti % 2 == 0 or not sharp))
        pools = [(worn, True), (sharp, False)] if pref_worn else [(sharp, False), (worn, True)]
        chosen = None
        for pool, pool_is_worn in pools:
            checked = 0
            best = None
            best_score = -1.0
            for idx in pool:
                s = V[int(idx)]
                if len(excl) and _min_dist_to_points(s.reshape(1, 3), excl) <= 10.0:
                    continue
                if used_edge:
                    score = min(float(np.linalg.norm(s - us)) for us, _ur in used_edge)
                    max_ur = max(float(ur) for _us, ur in used_edge)
                    if score <= r + max_ur + 2.0:
                        continue
                else:
                    score = float("inf")
                rem = make_sphere_cut(V, F, s, r)
                if rem is None:
                    continue
                fn = _face_normals(V, F[np.asarray(rem, dtype=np.int64)])
                nc = _normal_cluster_count(fn, 45.0)
                if pool_is_worn:
                    if nc < 2:
                        continue
                else:
                    if nc != 2:
                        continue
                    if _local_surface_cluster_count(V, F, s, r, 3.0) != 2:
                        continue
                checked += 1
                if used_edge:
                    if score > best_score:
                        best_score = score
                        best = (int(idx), rem, score)
                        if checked > 40:
                            break
                else:
                    best = (int(idx), rem, score)
                    break
            if best is not None:
                chosen = best
                break
        if chosen is None:
            print("  skip edge case target %.1f mm (no clean run fits)" % target_d)
            continue
        idx, rem, _score = chosen
        site = V[int(idx)].copy()
        normals_local = normals[int(idx)]
        used_edge.append((site.copy(), r))
        edge_selected += 1
        case_id = "%s_hole_edge_%02d" % (name, edge_selected)
        kind_tag = "worn" if float(fold[int(idx)]) <= 65.0 else "sharp"
        def builder(case_dir, meta, site=site, rem=rem, target_d=target_d, radius=r):
            meta["center_mm"] = site.tolist()
            meta["normal"] = normals[int(idx)].tolist()
            meta["radius_mm"] = float(radius)
            meta["edge_fold_deg"] = float(fold[int(idx)])
            meta["edge_type"] = kind_tag
            meta["n_views"] = 2
            return _build_hole_or_edge_case(
                case_dir, V, F, rem, "hole_edge", target_d, meta, fold
            )
        save_case(case_id, "hole_edge", {"site_index": int(idx), "edge_type": kind_tag}, builder)
    # ---- hole_through_wall ----
    used_tw = []
    tw_cands = generate_through_wall_candidates(V, F, excl, normals)
    for ti, target_d in enumerate(THROUGH_DIAMETERS):
        r = float(target_d) / 2.0
        chosen = None
        for cand in tw_cands:
            s = np.asarray(cand, dtype=np.float64)
            if len(excl) and _min_dist_to_points(s.reshape(1, 3), excl) <= 10.0:
                continue
            if used_tw:
                if min(float(np.linalg.norm(s - us)) for us, _ur in used_tw) <= r + max(float(ur) for _us, ur in used_tw) + 2.0:
                    continue
            rem = make_sphere_cut(V, F, s, r)
            if rem is None:
                continue
            fn = _face_normals(V, F[np.asarray(rem, dtype=np.int64)])
            if _normal_cluster_count(fn, 45.0) != 3:
                continue
            if _local_surface_cluster_count(V, F, s, r, 3.5) != 3:
                continue
            chosen = (s, rem)
            break
        if chosen is None:
            print("  skip through-wall case target %.1f mm (no wall edge fits)" % target_d)
            continue
        s, rem = chosen
        used_tw.append((s.copy(), r))
        case_id = "%s_hole_through_wall_%02d" % (name, len(used_tw))
        def builder(case_dir, meta, s=s, rem=rem, target_d=target_d, radius=r):
            meta["center_mm"] = s.tolist()
            meta["normal"] = [0.0, 0.0, 1.0]
            meta["radius_mm"] = float(radius)
            meta["n_views"] = 2
            return _build_hole_or_edge_case(
                case_dir, V, F, rem, "hole_through_wall", target_d, meta, fold
            )
        save_case(case_id, "hole_through_wall", {}, builder)
    # ---- synthetic_stub ----
    used_stub = []
    stub_specs = [(6.0, 8.0, "boss_low"), (16.0, 8.0, "boss_tall")]
    stub_sites = select_clean_face_sites(
        V, F, fold, normals, excl, [s[1] for s in stub_specs], used_stub, rng
    )
    for i, (idx, base_d, radius) in enumerate(stub_sites):
        height = stub_specs[i][0] if i < len(stub_specs) else (6.0 if i == 0 else 16.0)
        base_d = stub_specs[i][1] if i < len(stub_specs) else radius * 2.0
        radius = float(base_d) / 2.0
        site = V[int(idx)].copy()
        normal = _site_normal(V, F, normals, idx)
        V2, info = _graft_stub(V, F, site, normal, radius, height)
        if V2 is None:
            continue
        _mask, removed_ids = info
        case_id = "%s_synthetic_stub_%02d" % (name, i + 1)
        def builder(case_dir, meta, V2=V2, removed_ids=removed_ids, site=site, normal=normal, height=height, radius=radius):
            meta["center_mm"] = site.tolist()
            meta["normal"] = normal.tolist()
            meta["target_diameter_mm"] = float(radius) * 2.0
            meta["size_bucket"] = size_bucket(radius * 2.0)
            meta["height_mm"] = float(height)
            meta["synthetic"] = "stub"
            _write_case_inputs(case_dir, V2, F, removed_ids, V, F, meta)
            return meta
        save_case(case_id, "synthetic_stub", {"height_mm": height}, builder)
    # ---- synthetic_closed_patch ----
    used_closed = []
    closed_sites = select_clean_face_sites(
        V, F, fold, normals, excl, [10.0, 10.0], used_closed, rng
    )
    for i, (idx, _d, radius) in enumerate(closed_sites):
        site = V[int(idx)].copy()
        normal = _site_normal(V, F, normals, idx)
        if i == 0:
            vname = "geometric_hump"
            V2, mask, removed_ids = _graft_hump(V, F, site, normal, 5.0, 2.5)
            if V2 is None:
                continue
            case_id = "%s_synthetic_closed_patch_%02d" % (name, 1)
            def builder(case_dir, meta, V2=V2, removed_ids=removed_ids, site=site, normal=normal, vname=vname):
                meta["center_mm"] = site.tolist()
                meta["normal"] = normal.tolist()
                meta["target_diameter_mm"] = 10.0
                meta["size_bucket"] = size_bucket(10.0)
                meta["variant"] = vname
                meta["amplitude_mm"] = 2.5
                meta["synthetic"] = "closed_patch"
                _write_case_inputs(case_dir, V2, F, removed_ids, V, F, meta)
                return meta
            save_case(case_id, "synthetic_closed_patch", {"variant": vname}, builder)
        else:
            vname = "smooth_unobserved"
            case_id = "%s_synthetic_closed_patch_%02d" % (name, 2)
            def builder(case_dir, meta, site=site, normal=normal, vname=vname):
                meta["center_mm"] = site.tolist()
                meta["normal"] = normal.tolist()
                meta["variant"] = vname
                meta["synthetic"] = "closed_patch"
                return _smooth_patch_case(case_dir, V, F, site, normal, meta, 5.0)
            save_case(case_id, "synthetic_closed_patch", {"variant": vname}, builder)
    return cases


def generate_through_wall_candidates(V, F, excl_pts, normals):
    """Midpoints of opposing face centres within 15 mm (a wall <=15 mm thick)."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    centers = V[F].mean(axis=1)
    fn = _face_normals(V, F)
    nf = len(F)
    if nf == 0:
        return []
    stride = max(1, nf // 1200)
    sample_idx = list(range(0, nf, stride))
    tree = cKDTree(centers)
    seen = set()
    out = []
    for i in sample_idx:
        nbrs = tree.query_ball_point(centers[i], 15.0)
        for j in nbrs:
            if j <= i:
                continue
            if float(np.dot(fn[i], fn[j])) > -0.7:
                continue
            d = float(np.linalg.norm(centers[j] - centers[i]))
            if d < 1.5 or d > 15.0:
                continue
            mid = 0.5 * (centers[i] + centers[j])
            key = tuple(np.round(mid / 1.5).astype(int).tolist())
            if key in seen:
                continue
            seen.add(key)
            out.append(mid)
    out.sort(key=lambda p: (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)))
    return out


def _fmt_csv(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return ""
        return repr(float(value))
    return str(value)


def write_outputs(out_dir, rows, metas, cli_rcs, args, mm_per_unit, sherd_names):
    out_dir = Path(out_dir)
    csv_path = out_dir / "test1_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt_csv(row.get(k)) for k in CSV_FIELDS})
    groups = {}
    for row in rows:
        key = (row["kind"], row["size_bucket"])
        g = groups.setdefault(key, {"passed": 0, "total": 0, "case_ids": []})
        g["total"] += 1
        if row["passed"]:
            g["passed"] += 1
        g["case_ids"].append(row["case_id"])
    group_list = [
        {"kind": k, "size_bucket": b, "passed": g["passed"], "total": g["total"],
         "case_ids": g["case_ids"]}
        for (k, b), g in sorted(groups.items())
    ]
    nested = {}
    for (k, b), g in sorted(groups.items()):
        nested.setdefault(k, {})[b] = {"passed": g["passed"], "total": g["total"]}
    summary = {
        "mm_per_unit": float(mm_per_unit),
        "seed": int(args.seed),
        "n_sherds": len(sherd_names),
        "sherds": list(sherd_names),
        "n_cases": len(rows),
        "n_passed": int(sum(1 for r in rows if r["passed"])),
        "groups": group_list,
        "by_kind_size": nested,
        "cases": metas,
    }
    with (out_dir / "test1_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return csv_path, out_dir / "test1_summary.json"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Ticket 04 Test 1 known-answer patch validation")
    ap.add_argument("--raw-mesh", default=DEFAULT_RAW_MESH)
    ap.add_argument("--scale-json", default=None)
    ap.add_argument("--mm-per-unit", type=float, default=None)
    ap.add_argument("--sherd-dir", default=None)
    ap.add_argument("--stubs-csv", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-sherds", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rescore-dir", default=None,
                    help="Re-score an existing Test 1 output directory read-only into --out-dir")
    return ap.parse_args(argv)


def rescore_existing_dir(src_dir, out_dir, args):
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    cases_dir = src_dir / "cases"
    if not cases_dir.is_dir():
        raise FileNotFoundError("cases directory not found: %s" % cases_dir)
    src_summary = {}
    src_summary_path = src_dir / "test1_summary.json"
    if src_summary_path.is_file():
        with src_summary_path.open("r", encoding="utf-8") as fh:
            src_summary = json.load(fh)
    metas_in = list(src_summary.get("cases") or [])
    if not metas_in:
        for meta_path in sorted(cases_dir.glob("*/meta.json")):
            with meta_path.open("r", encoding="utf-8") as fh:
                metas_in.append(json.load(fh))
    if not metas_in:
        raise RuntimeError("no case metadata found under %s" % src_dir)
    same_dir = src_dir.resolve() == out_dir.resolve()
    all_rows = []
    all_metas = []
    for meta in metas_in:
        meta_copy = dict(meta)
        case_dir = cases_dir / meta_copy["case_id"]
        row = compute_case_metrics(case_dir, meta_copy, write_meta=same_dir)
        all_rows.append(row)
        all_metas.append(meta_copy)
    mm = float(src_summary.get("mm_per_unit", 1.0))
    if "seed" in src_summary:
        args.seed = int(src_summary["seed"])
    sherd_names = list(src_summary.get("sherds") or sorted({m["sherd"] for m in all_metas}))
    out_dir.mkdir(parents=True, exist_ok=True)
    return write_outputs(out_dir, all_rows, all_metas, [], args, mm, sherd_names), len(all_rows)


def main(argv=None):
    args = parse_args(argv)
    if args.rescore_dir is not None:
        try:
            (csv_path, summary_path), n_cases = rescore_existing_dir(
                args.rescore_dir, args.out_dir, args
            )
        except Exception as exc:
            print("ERROR: %s" % exc, file=sys.stderr)
            return 2
        print("Re-scored %s -> %s (%d cases) and %s" % (
            args.rescore_dir, csv_path, n_cases, summary_path))
        return 0
    try:
        mm = resolve_mm_per_unit(args)
    except Exception as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2
    if args.config and not Path(args.config).is_file():
        print("ERROR: config not found: %s" % args.config, file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.sherd_dir is not None:
        sherds = load_sherd_dir(args.sherd_dir, mm, args.max_sherds)
    else:
        if not Path(args.raw_mesh).is_file():
            print("ERROR: raw mesh not found: %s" % args.raw_mesh, file=sys.stderr)
            return 2
        sherds = extract_raw_sherds(args.raw_mesh, mm, args.max_sherds)
    if not sherds:
        print("ERROR: no sherds extracted", file=sys.stderr)
        return 2
    rng = np.random.default_rng(int(args.seed))
    stubs_pts = load_stub_points(args.stubs_csv)
    all_rows = []
    all_metas = []
    all_rcs = []
    for sherd in sherds:
        print("=== sherd %s: %d vertices, %d faces ===" % (
            sherd["name"], len(sherd["V"]), len(sherd["F"])))
        cases = _generate_cases_for_sherd(out_dir, sherd, args.config, rng, stubs_pts)
        for row, meta, rc in cases:
            all_rows.append(row)
            all_metas.append(meta)
            all_rcs.append(rc)
    csv_path, summary_path = write_outputs(
        out_dir, all_rows, all_metas, all_rcs, args, mm,
        [s["name"] for s in sherds],
    )
    print("Wrote %s (%d cases) and %s" % (csv_path, len(all_rows), summary_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())