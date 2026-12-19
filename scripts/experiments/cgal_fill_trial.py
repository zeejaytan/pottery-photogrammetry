#!/usr/bin/env python3
"""Trial CGAL hole filling from the pipeline's Python 3.9 (ticket 05).

The default run makes a radius-40 mm icosphere with a ~6 mm hole, tries the four
CGAL Polygon_mesh_processing SWIG calls, and writes trial_results.json even when
CGAL is missing or raises on import.  --export-input-only and --eval-external-ply
do not import CGAL at all and run on the laptop.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import traceback
from collections import defaultdict

import numpy as np
import trimesh

RADIUS_MM = 40.0
HOLE_CENTER = np.array([0.0, 0.0, 40.0], dtype=np.float64)
HOLE_RADIUS_MM = 3.0
SUBDIVISIONS = 5
TOL_MM = 1e-6
# External PLY writers (e.g. trimesh) store float32 coordinates; a few 1e-6 mm of
# round-trip noise must not turn every original vertex into a "new" vertex when
# a filler appends its patch after the original vertices.
NEAR_TOL_MM = 1e-5
OP_NAMES = (
    "triangulate_refine_and_fair_hole",
    "triangulate_hole_polyline",
    "refine",
    "fair",
)


def _exc_text(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def _tb_text(limit=12):
    return "".join(traceback.format_exc(limit=limit)).strip()


def _template_result():
    return {
        "ran": False,
        "error_verbatim": None,
        "runtime_s": None,
        "attempts": [],
    }


def radial_error_metrics(vertices, radius=RADIUS_MM, tol=TOL_MM):
    """Signed radial error for added vertices: s = ||v|| - radius."""
    V = np.asarray(vertices, dtype=np.float64)
    if V.size == 0:
        return {
            "max_abs_radial_error_mm": 0.0,
            "max_outward_mm": 0.0,
            "min_signed_radial_mm": 0.0,
            "any_outside_sphere": False,
            "added_vertex_count": 0,
        }
    if V.ndim == 1:
        V = V.reshape((-1, 3))
    s = np.linalg.norm(V, axis=1) - float(radius)
    max_abs = float(np.max(np.abs(s)))
    max_out = float(np.max(s))
    min_signed = float(np.min(s))
    return {
        "max_abs_radial_error_mm": max_abs,
        "max_outward_mm": max_out,
        "min_signed_radial_mm": min_signed,
        "any_outside_sphere": bool(max_out > float(tol)),
        "added_vertex_count": int(len(V)),
    }


def write_ply(path, vertices, faces):
    """Write an ASCII double-precision PLY, preserving vertex and face order."""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    path = str(path)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write("comment cgal_fill_trial.py: double precision, original order preserved (process=False)\n")
        f.write("element vertex %d\n" % len(V))
        f.write("property double x\nproperty double y\nproperty double z\n")
        f.write("element face %d\n" % len(F))
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for p in V:
            f.write("%.17g %.17g %.17g\n" % (float(p[0]), float(p[1]), float(p[2])))
        for tri in F:
            f.write("3 %d %d %d\n" % (int(tri[0]), int(tri[1]), int(tri[2])))


def load_mesh_arrays(path):
    """Load PLY vertices/faces preserving file order (trimesh process=False)."""
    mesh = trimesh.load(str(path), process=False, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        geoms = tuple(mesh.geometry.values())
        if not geoms:
            raise ValueError("empty mesh scene in %s" % path)
        mesh = trimesh.util.concatenate(geoms)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if V.size == 0:
        V = np.empty((0, 3), dtype=np.float64)
    if F.size == 0:
        F = np.empty((0, 3), dtype=np.int64)
    else:
        F = F.reshape((-1, 3))
    return V, F


def write_off(path, vertices, faces):
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    with open(str(path), "w", encoding="ascii", newline="\n") as f:
        f.write("OFF\n")
        f.write("%d %d 0\n" % (len(V), len(F)))
        for p in V:
            f.write("%.17g %.17g %.17g\n" % (float(p[0]), float(p[1]), float(p[2])))
        for tri in F:
            f.write("3 %d %d %d\n" % (int(tri[0]), int(tri[1]), int(tri[2])))


def parse_off_text(text):
    lines = text.splitlines()
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        raise ValueError("empty OFF text")
    header = lines[i].strip()
    i += 1
    if not header.startswith("OFF"):
        raise ValueError("not an OFF file (header %r)" % header)
    tokens = []
    if len(header) > 3:
        tokens.extend(header[3:].split())
    for line in lines[i:]:
        line = line.split("#", 1)[0].strip()
        if line:
            tokens.extend(line.split())
    pos = 0

    def next_tok():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("truncated OFF text")
        t = tokens[pos]
        pos += 1
        return t

    nv = int(next_tok())
    nf = int(next_tok())
    try:
        next_tok()
    except ValueError:
        pass
    V = np.empty((nv, 3), dtype=np.float64)
    for vi in range(nv):
        V[vi, 0] = float(next_tok())
        V[vi, 1] = float(next_tok())
        V[vi, 2] = float(next_tok())
    F = []
    for _ in range(nf):
        k = int(next_tok())
        idx = [int(next_tok()) for _ in range(k)]
        if k == 3:
            F.append(idx)
        elif k > 3:
            for j in range(1, k - 1):
                F.append([idx[0], idx[j], idx[j + 1]])
        else:
            raise ValueError("OFF face has %d vertices" % k)
    if not F:
        faces = np.empty((0, 3), dtype=np.int64)
    else:
        faces = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    return V, faces


def find_boundary_loops(faces):
    """Return boundary loops as ordered vertex-index lists (implicit closure)."""
    edge_dirs = defaultdict(list)
    for tri in np.asarray(faces, dtype=np.int64):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_dirs[key].append((u, v))
    boundary = [dirs[0] for dirs in edge_dirs.values() if len(dirs) == 1]
    out = defaultdict(list)
    for a, b in boundary:
        out[a].append(b)
    visited = set()
    loops = []
    for start in boundary:
        if start in visited:
            continue
        loop = [start[0]]
        a, b = start
        guard = 0
        while True:
            visited.add((a, b))
            if b == loop[0]:
                break
            if b in loop:
                loop.append(b)
                break
            loop.append(b)
            nxts = [c for c in out.get(b, []) if (b, c) not in visited]
            if not nxts:
                break
            a, b = b, nxts[0]
            guard += 1
            if guard > len(boundary) + 1:
                break
        loops.append(loop)
    return loops


def make_cut_sphere(radius=RADIUS_MM, subdivisions=SUBDIVISIONS,
                    hole_center=HOLE_CENTER, hole_radius=HOLE_RADIUS_MM):
    """Icosphere at exact radius, faces cut within hole_radius of hole_center."""
    base = trimesh.creation.icosphere(subdivisions=int(subdivisions))
    V = np.asarray(base.vertices, dtype=np.float64).copy()
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    V = V / norms * float(radius)
    F = np.asarray(base.faces, dtype=np.int64).copy()
    center = np.asarray(hole_center, dtype=np.float64)
    centroids = V[F].mean(axis=1)
    remove = np.linalg.norm(centroids - center, axis=1) < float(hole_radius)
    F_cut = F[~remove].copy()
    used = np.zeros(len(V), dtype=bool)
    if len(F_cut):
        used[F_cut.ravel()] = True
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()), dtype=np.int64)
    V_cut = V[used].copy()
    F_cut = remap[F_cut]
    mesh = trimesh.Trimesh(vertices=V_cut, faces=F_cut, process=False)
    try:
        winding = bool(mesh.is_winding_consistent)
    except Exception:
        winding = False
    loops = find_boundary_loops(F_cut)
    rim = loops[0] if len(loops) == 1 else []
    if rim:
        rim_pts = V_cut[np.asarray(rim, dtype=np.int64)]
        rim_center = rim_pts.mean(axis=0)
        rim_radii = np.linalg.norm(rim_pts - rim_center, axis=1)
        hole_span = float(2.0 * float(np.mean(rim_radii)))
        max_pair = float(np.max(np.linalg.norm(rim_pts[:, None, :] - rim_pts[None, :, :], axis=2)))
        bbox_diag = float(np.linalg.norm(rim_pts.max(axis=0) - rim_pts.min(axis=0)))
        rim_center_list = [float(x) for x in rim_center]
    else:
        hole_span = 0.0
        max_pair = 0.0
        bbox_diag = 0.0
        rim_center_list = [float(x) for x in center]
    rim_simple = bool(len(rim) > 0 and len(rim) == len(set(int(i) for i in rim))) and len(loops) == 1
    meta = {
        "radius_mm": float(radius),
        "radius": float(radius),
        "vertex_count": int(len(V_cut)),
        "n_vertices": int(len(V_cut)),
        "face_count": int(len(F_cut)),
        "n_faces": int(len(F_cut)),
        "input_face_count": int(len(F)),
        "removed_face_count": int(remove.sum()),
        "dropped_unconnected_vertices": int((~used).sum()),
        "rim_vertex_count": int(len(rim)),
        "rim_vertices": int(len(rim)),
        "boundary_loop_count": int(len(loops)),
        "boundary_loops": int(len(loops)),
        "boundary_loop_simple": rim_simple,
        "simple_boundary_loop": rim_simple,
        "winding_consistent": winding,
        "winding": winding,
        "hole_span_mm": hole_span,
        "hole_span": hole_span,
        "hole_span_definition": "2 * mean distance of rim vertices from rim centroid",
        "rim_max_pairwise_mm": max_pair,
        "rim_bbox_diagonal_mm": bbox_diag,
        "hole_radius_mm": float(hole_radius),
        "hole_center": [float(x) for x in center],
        "rim_centroid": rim_center_list,
    }
    return mesh, np.asarray(rim, dtype=np.int64), meta


def build_half_rim_bridge_polyline(rim_points):
    """Half the ordered rim plus evenly spaced bridge points across the hole.

    The returned vertices form a closed polyline by implicit wrap-around from the
    last point to the first (CGAL triangulate_hole_polyline convention).
    """
    P = np.asarray(rim_points, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 4:
        raise ValueError("need at least 4 rim points, got shape %r" % (P.shape,))
    n = len(P)
    half = P[: n // 2 + 1]
    a = half[0]
    b = half[-1]
    m = max(1, n // 2 - 1)
    bridge = []
    for k in range(1, m + 1):
        t = float(k) / float(m + 1)
        bridge.append(b + (a - b) * t)
    poly = np.vstack([half, np.asarray(bridge, dtype=np.float64)])
    if not np.all(np.isfinite(poly)):
        raise ValueError("non-finite polyline point")
    return poly


def _novel_vertex_mask(V_out, V_in, tol=TOL_MM):
    if len(V_in) == 0:
        return np.ones(len(V_out), dtype=bool)
    try:
        from scipy.spatial import cKDTree
        dists, _ = cKDTree(V_in).query(V_out, k=1)
        return np.asarray(dists) > float(tol)
    except Exception:
        mask = np.ones(len(V_out), dtype=bool)
        for start in range(0, len(V_out), 256):
            chunk = V_out[start:start + 256]
            d = np.linalg.norm(chunk[:, None, :] - V_in[None, :, :], axis=2).min(axis=1)
            mask[start:start + len(chunk)] = d > float(tol)
        return mask


def evaluate_arrays(V_in, F_in, V_out, F_out, tol=TOL_MM):
    V_in = np.asarray(V_in, dtype=np.float64)
    V_out = np.asarray(V_out, dtype=np.float64)
    n_orig = len(V_in)
    if n_orig == 0:
        orig_max_move = 0.0
        orig_unchanged = True
    elif len(V_out) >= n_orig:
        d = np.linalg.norm(V_out[:n_orig] - V_in, axis=1)
        orig_max_move = float(np.max(d))
        orig_unchanged = bool(orig_max_move <= float(tol))
    else:
        orig_max_move = None
        orig_unchanged = False
    if len(V_out) > n_orig and orig_unchanged:
        added = V_out[n_orig:]
        mode = "appended_after_original_vertices"
    elif orig_unchanged and len(V_out) == n_orig:
        added = np.empty((0, 3), dtype=np.float64)
        mode = "no_added_vertices_same_vertices"
    elif (len(V_out) > n_orig and orig_max_move is not None
          and orig_max_move <= NEAR_TOL_MM):
        # Same order, only float32 round-trip noise on the originals: still take
        # the appended tail as the added patch (orig_vertices_unchanged stays
        # false because the strict 1e-6 check did not pass).
        added = V_out[n_orig:]
        mode = "appended_after_original_vertices_float32_noise"
    else:
        mask = _novel_vertex_mask(V_out, V_in, max(tol, NEAR_TOL_MM))
        added = V_out[mask]
        if len(added) > 0:
            mode = "fallback_novel_vertices"
        else:
            added = V_out
            mode = "fallback_all_vertices"
    res = radial_error_metrics(added, radius=RADIUS_MM, tol=tol)
    res.update({
        "delta_vertices": int(len(V_out) - len(V_in)),
        "delta_faces": int(len(F_out) - len(F_in)),
        "orig_vertices_unchanged": bool(orig_unchanged),
        "orig_max_move_mm": orig_max_move,
        "evaluation_mode": mode,
        "added_vertex_count": int(len(added)),
        "radius_mm": float(RADIUS_MM),
        "tolerance_mm": float(tol),
    })
    return res


def _sha256(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_external_ply(in_ply, out_ply, out_json=None, runtime_s=None):
    before = _sha256(in_ply)
    V_in, F_in = load_mesh_arrays(in_ply)
    V_out, F_out = load_mesh_arrays(out_ply)
    res = evaluate_arrays(V_in, F_in, V_out, F_out)
    after = _sha256(in_ply)
    res.update({
        "input_ply": str(in_ply),
        "output_ply": str(out_ply),
        "input_ply_unchanged": bool(before == after),
        "input_ply_sha256": before,
        "input_vertex_count": int(len(V_in)),
        "input_face_count": int(len(F_in)),
        "output_vertex_count": int(len(V_out)),
        "output_face_count": int(len(F_out)),
    })
    if runtime_s is not None:
        res["runtime_s"] = float(runtime_s)
    if out_json is not None:
        parent = os.path.dirname(os.path.abspath(str(out_json)))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(str(out_json), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, sort_keys=False)
            f.write("\n")
    return res


def _collect_symbols(obj):
    names = set()
    try:
        for name in dir(obj):
            low = name.lower()
            if any(k in low for k in ("hole", "refine", "fair", "triangulate")):
                names.add(name)
    except Exception:
        pass
    return names


def import_cgal_bindings():
    ctx = {
        "available_symbols": [],
        "import_error": None,
        "fatal_error": None,
        "class_import_error": None,
    }
    try:
        import CGAL
    except Exception as exc:
        msg = _exc_text(exc)
        ctx["import_error"] = msg
        ctx["fatal_error"] = msg
        ctx["import_traceback"] = _tb_text()
        return ctx
    ctx["CGAL"] = CGAL
    symbols = set(_collect_symbols(CGAL))
    pmp = None
    errors = []
    try:
        from CGAL import CGAL_Polygon_mesh_processing as pmp
    except Exception as exc:
        errors.append("from CGAL import CGAL_Polygon_mesh_processing: " + _exc_text(exc))
        try:
            import CGAL_Polygon_mesh_processing as pmp
        except Exception as exc2:
            errors.append("import CGAL_Polygon_mesh_processing: " + _exc_text(exc2))
            try:
                pmp = getattr(CGAL, "CGAL_Polygon_mesh_processing")
            except Exception as exc3:
                errors.append("getattr(CGAL, 'CGAL_Polygon_mesh_processing'): " + _exc_text(exc3))
    if pmp is None:
        ctx["available_symbols"] = sorted(symbols)
        ctx["import_error"] = "\n".join(errors)
        ctx["fatal_error"] = ctx["import_error"]
        return ctx
    ctx["pmp"] = pmp
    try:
        symbols |= _collect_symbols(pmp)
    except Exception:
        pass
    ctx["available_symbols"] = sorted(symbols)
    class_errors = []
    try:
        from CGAL.CGAL_Polyhedron_3 import Polyhedron_3
        ctx["Polyhedron_3"] = Polyhedron_3
    except Exception as exc:
        class_errors.append("CGAL.CGAL_Polyhedron_3.Polyhedron_3: " + _exc_text(exc))
    try:
        from CGAL.CGAL_Kernel import Point_3
        ctx["Point_3"] = Point_3
    except Exception as exc:
        class_errors.append("CGAL.CGAL_Kernel.Point_3: " + _exc_text(exc))
    if class_errors:
        ctx["class_import_error"] = "\n".join(class_errors)
    return ctx


def _get_cgal_classes(ctx):
    P = ctx.get("Polyhedron_3")
    Point_3 = ctx.get("Point_3")
    if P is None or Point_3 is None:
        raise RuntimeError(ctx.get("class_import_error") or ctx.get("import_error") or
                           "CGAL Polyhedron_3/Point_3 classes unavailable")
    return P, Point_3


def load_polyhedron_from_arrays(ctx, V, F, tempdir, tag="mesh"):
    Polyhedron_3, _ = _get_cgal_classes(ctx)
    off_path = os.path.join(tempdir, tag + ".off")
    write_off(off_path, V, F)
    return Polyhedron_3(off_path)


def find_border_halfedge(P):
    errors = []
    try:
        if hasattr(P, "border_halfedges"):
            hs = list(P.border_halfedges())
            if hs:
                return hs[0]
            errors.append("P.border_halfedges() returned no halfedges")
    except Exception as exc:
        errors.append("P.border_halfedges(): " + _exc_text(exc))
    try:
        for h in P.halfedges():
            if h.is_border():
                return h
        errors.append("P.halfedges() contained no border halfedge")
    except Exception as exc:
        errors.append("P.halfedges(): " + _exc_text(exc))
    raise RuntimeError("; ".join(errors) if errors else "no border halfedge found")


def _point_xyz(p):
    def _val(name):
        v = getattr(p, name)
        if callable(v):
            v = v()
        return float(v)
    return np.array([_val("x"), _val("y"), _val("z")], dtype=np.float64)


def poly_vertex_points(P):
    pts = [_point_xyz(vh.point()) for vh in P.vertices()]
    if not pts:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def cgal_result_to_arrays(P, ply_path, tempdir):
    off_path = os.path.join(tempdir, "filled_sphere_out.off")
    P.write_to_file(off_path, 12)
    with open(off_path, "r", encoding="ascii", errors="replace") as f:
        V, F = parse_off_text(f.read())
    write_ply(ply_path, V, F)
    return V, F


def _join_attempt_errors(attempts):
    errs = [a.get("error_verbatim") for a in attempts if a.get("error_verbatim")]
    return "\n".join(errs) if errs else None


def _missing_symbol(pmp, name):
    modname = getattr(pmp, "__name__", "CGAL_Polygon_mesh_processing")
    return "AttributeError: module '%s' has no attribute '%s'" % (modname, name)


def probe_triangulate_refine_and_fair_hole(ctx, out_dir, V, F, meta):
    res = _template_result()
    pmp = ctx.get("pmp")
    fn = getattr(pmp, "triangulate_refine_and_fair_hole", None)
    if fn is None:
        res["error_verbatim"] = _missing_symbol(pmp, "triangulate_refine_and_fair_hole")
        res["attempts"] = [{"signature": "lookup", "error_verbatim": res["error_verbatim"]}]
        return res
    sqrt2 = math.sqrt(2.0)
    candidates = [
        ("triangulate_refine_and_fair_hole(P, h, facet_out, vertex_out, sqrt(2), 1) [6-arg]",
         lambda P, h, fo, vo: fn(P, h, fo, vo, sqrt2, 1)),
        ("triangulate_refine_and_fair_hole(P, h, facet_out, vertex_out, density_control_factor=sqrt(2), fairing_continuity=1) [keywords]",
         lambda P, h, fo, vo: fn(P, h, fo, vo, density_control_factor=sqrt2, fairing_continuity=1)),
        ("triangulate_refine_and_fair_hole(P, h, facet_out, vertex_out, sqrt(2)) [5-arg]",
         lambda P, h, fo, vo: fn(P, h, fo, vo, sqrt2)),
        ("triangulate_refine_and_fair_hole(P, h, facet_out, vertex_out) [4-arg, issue #282]",
         lambda P, h, fo, vo: fn(P, h, fo, vo)),
    ]
    attempts = []
    for label, call in candidates:
        try:
            with tempfile.TemporaryDirectory(prefix="cgal_trial_") as td:
                print(f"[trial] trying {label}", flush=True)
                P = load_polyhedron_from_arrays(ctx, V, F, td, "cut_sphere")
                h = find_border_halfedge(P)
                nv_before = int(P.size_of_vertices())
                nf_before = int(P.size_of_facets())
                facet_out = []
                vertex_out = []
                t0 = time.perf_counter()
                call(P, h, facet_out, vertex_out)
                runtime = time.perf_counter() - t0
                nv_after = int(P.size_of_vertices())
                nf_after = int(P.size_of_facets())
                ply_path = os.path.join(out_dir, "filled_sphere.ply")
                V_out, F_out = cgal_result_to_arrays(P, ply_path, td)
        except Exception as exc:
            attempts.append({
                "signature": label,
                "error_verbatim": _exc_text(exc),
                "traceback": _tb_text(),
            })
            continue
        attempts.append({"signature": label, "ran": True, "error": None})
        res["ran"] = True
        res["runtime_s"] = float(runtime)
        res["used_signature"] = label
        res["attempts"] = attempts
        res["params"] = {
            "requested_fairing_continuity": 1,
            "requested_density_control_factor": sqrt2,
            "fairing_continuity": ("default" if ("4-arg" in label or "5-arg" in label) else 1),
            "density_control_factor": ("default" if "4-arg" in label else sqrt2),
        }
        cmp = evaluate_arrays(V, F, V_out, F_out)
        res["reported_added_faces"] = int(len(facet_out))
        res["reported_added_vertices"] = int(len(vertex_out))
        res["actual_face_delta"] = int(nf_after - nf_before)
        res["actual_vertex_delta"] = int(nv_after - nv_before)
        res["written_face_delta"] = int(len(F_out) - len(F))
        res["written_vertex_delta"] = int(len(V_out) - len(V))
        res["reported_matches_actual"] = bool(
            len(facet_out) == nf_after - nf_before and len(vertex_out) == nv_after - nv_before
        )
        res["counts_match"] = res["reported_matches_actual"]
        res["filled_ply"] = ply_path
        for key in (
            "orig_vertices_unchanged", "orig_max_move_mm",
            "max_abs_radial_error_mm", "max_outward_mm", "min_signed_radial_mm",
            "any_outside_sphere", "added_vertex_count", "evaluation_mode",
        ):
            res[key] = cmp[key]
        return res
    res["attempts"] = attempts
    res["error_verbatim"] = _join_attempt_errors(attempts)
    return res


def probe_triangulate_hole_polyline(ctx, V, rim_indices):
    res = _template_result()
    pmp = ctx.get("pmp")
    fn = getattr(pmp, "triangulate_hole_polyline", None)
    if fn is None:
        res["error_verbatim"] = _missing_symbol(pmp, "triangulate_hole_polyline")
        res["attempts"] = [{"signature": "lookup", "error_verbatim": res["error_verbatim"]}]
        return res
    try:
        _, Point_3 = _get_cgal_classes(ctx)
    except Exception as exc:
        res["error_verbatim"] = _exc_text(exc)
        res["attempts"] = [{"signature": "import CGAL classes", "error_verbatim": res["error_verbatim"]}]
        return res
    rim = np.asarray(V, dtype=np.float64)[np.asarray(rim_indices, dtype=np.int64)]
    poly = build_half_rim_bridge_polyline(rim)
    try:
        points = [Point_3(float(p[0]), float(p[1]), float(p[2])) for p in poly]
        center = poly.mean(axis=0)
        thirds = [
            Point_3(float(q[0]), float(q[1]), float(q[2]))
            for q in (poly * 0.5 + center * 0.5)
        ]
    except Exception as exc:
        res["error_verbatim"] = _exc_text(exc)
        res["attempts"] = [{"signature": "build Point_3 list", "error_verbatim": res["error_verbatim"]}]
        return res
    candidates = [
        ("triangulate_hole_polyline(points, triangles_out) [2-arg]", lambda out: fn(points, out)),
        ("triangulate_hole_polyline(points, third_points, triangles_out) [3-arg]",
         lambda out: fn(points, thirds, out)),
    ]
    attempts = []
    for label, call in candidates:
        out = []
        try:
            t0 = time.perf_counter()
            call(out)
            runtime = time.perf_counter() - t0
        except Exception as exc:
            attempts.append({
                "signature": label,
                "error_verbatim": _exc_text(exc),
                "traceback": _tb_text(),
            })
            continue
        attempts.append({"signature": label, "ran": True, "error": None})
        res["ran"] = True
        res["runtime_s"] = float(runtime)
        res["used_signature"] = label
        res["attempts"] = attempts
        res["polyline_point_count"] = int(len(points))
        res["returned_triangle_count"] = int(len(out))
        res["triangle_count"] = int(len(out))
        triples = []
        for item in out:
            try:
                if hasattr(item, "first"):
                    triples.append([int(item.first), int(item.second), int(item.third)])
                else:
                    triples.append([int(x) for x in item])
            except Exception:
                pass
        if triples:
            res["returned_triangles"] = triples
        return res
    res["attempts"] = attempts
    res["error_verbatim"] = _join_attempt_errors(attempts)
    return res


def _make_synthetic_patch_off(path, n=4, spacing=2.0):
    V = []
    for j in range(n + 1):
        for i in range(n + 1):
            interior = 0 < i < n and 0 < j < n
            if interior:
                z = 1.0 if (i == n // 2 and j == n // 2) else 0.25
            else:
                z = 0.0
            V.append([float(i) * spacing, float(j) * spacing, z])
    F = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b = a + 1
            c = a + (n + 1)
            d = c + 1
            F.append([a, b, c])
            F.append([b, d, c])
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    mask = np.asarray([
        (0 < (idx % (n + 1)) < n and 0 < (idx // (n + 1)) < n)
        for idx in range(len(V))
    ], dtype=bool)
    write_off(path, V, F)
    return V, F, mask


def _build_hole_patch_polyhedron(ctx, V, F, tempdir, tag):
    P = load_polyhedron_from_arrays(ctx, V, F, tempdir, tag)
    h = find_border_halfedge(P)
    pmp = ctx["pmp"]
    tri = getattr(pmp, "triangulate_hole", None)
    if tri is None:
        raise AttributeError("module '%s' has no attribute 'triangulate_hole'" %
                             getattr(pmp, "__name__", "CGAL_Polygon_mesh_processing"))
    patch = []
    tri(P, h, patch)
    if not patch:
        raise RuntimeError("triangulate_hole returned no patch faces")
    return P, patch


def probe_refine(ctx, V, F, meta):
    res = _template_result()
    pmp = ctx.get("pmp")
    fn = getattr(pmp, "refine", None)
    if fn is None:
        res["error_verbatim"] = _missing_symbol(pmp, "refine")
        res["attempts"] = [{"signature": "lookup", "error_verbatim": res["error_verbatim"]}]
        return res
    sqrt2 = math.sqrt(2.0)
    setup_notes = []
    attempts = []
    with tempfile.TemporaryDirectory(prefix="cgal_trial_refine_") as td:
        P = None
        patch = None
        setup_kind = None
        try:
            P, patch = _build_hole_patch_polyhedron(ctx, V, F, td, "cut_sphere_for_refine")
            setup_kind = "cut_sphere_triangulate_hole_patch"
        except Exception as exc:
            setup_notes.append("hole patch setup: " + _exc_text(exc))
        if P is None:
            try:
                Polyhedron_3, _ = _get_cgal_classes(ctx)
                off = os.path.join(td, "synthetic_patch.off")
                _make_synthetic_patch_off(off)
                P = Polyhedron_3(off)
                patch = list(P.facets())
                setup_kind = "synthetic_grid_fallback"
            except Exception as exc2:
                setup_notes.append("synthetic fallback setup: " + _exc_text(exc2))
        if P is None:
            res["setup_notes"] = setup_notes
            res["error_verbatim"] = "\n".join(setup_notes) if setup_notes else "no patch setup"
            res["attempts"] = [{"signature": "setup", "error_verbatim": res["error_verbatim"]}]
            return res
        label = "refine(P, patch_faces, facet_out, vertex_out, sqrt(2))"
        try:
            nv_before = int(P.size_of_vertices())
            nf_before = int(P.size_of_facets())
            out_faces = []
            out_verts = []
            t0 = time.perf_counter()
            fn(P, patch, out_faces, out_verts, sqrt2)
            runtime = time.perf_counter() - t0
            nv_after = int(P.size_of_vertices())
            nf_after = int(P.size_of_facets())
        except Exception as exc:
            attempts.append({"signature": label, "error_verbatim": _exc_text(exc),
                             "traceback": _tb_text(), "setup": setup_kind})
            res["setup"] = setup_kind
            res["setup_notes"] = setup_notes
            res["attempts"] = attempts
            res["error_verbatim"] = _join_attempt_errors(attempts)
            return res
        attempts.append({"signature": label, "ran": True, "error": None, "setup": setup_kind})
        res["ran"] = True
        res["runtime_s"] = float(runtime)
        res["attempts"] = attempts
        res["setup"] = setup_kind
        res["setup_notes"] = setup_notes
        res["density_control_factor"] = sqrt2
        res["reported_new_faces"] = int(len(out_faces))
        res["reported_new_vertices"] = int(len(out_verts))
        res["reported_added_faces"] = int(len(out_faces))
        res["reported_added_vertices"] = int(len(out_verts))
        res["actual_face_delta"] = int(nf_after - nf_before)
        res["actual_vertex_delta"] = int(nv_after - nv_before)
        res["reported_matches_actual"] = bool(
            len(out_faces) == nf_after - nf_before and len(out_verts) == nv_after - nv_before
        )
        return res


def _filter_interior_targets(targets, V, rim_indices):
    rim_coords = np.asarray(V, dtype=np.float64)[np.asarray(rim_indices, dtype=np.int64)]
    out = []
    for vh in targets:
        c = _point_xyz(vh.point())
        if len(rim_coords) == 0 or float(np.min(np.linalg.norm(rim_coords - c, axis=1))) > TOL_MM:
            out.append(vh)
    return out


def probe_fair(ctx, V, F, meta, rim_indices):
    res = _template_result()
    pmp = ctx.get("pmp")
    fn = getattr(pmp, "fair", None)
    if fn is None:
        res["error_verbatim"] = _missing_symbol(pmp, "fair")
        res["attempts"] = [{"signature": "lookup", "error_verbatim": res["error_verbatim"]}]
        return res
    sqrt2 = math.sqrt(2.0)

    def setup_triangulate_refine(td):
        P = load_polyhedron_from_arrays(ctx, V, F, td, "cut_sphere_for_fair")
        h = find_border_halfedge(P)
        tri = getattr(pmp, "triangulate_hole", None)
        ref = getattr(pmp, "refine", None)
        if tri is None or ref is None:
            raise AttributeError("triangulate_hole or refine missing from bindings")
        patch = []
        tri(P, h, patch)
        if not patch:
            raise RuntimeError("triangulate_hole returned no patch faces")
        of = []
        ov = []
        ref(P, patch, of, ov, sqrt2)
        targets = _filter_interior_targets(ov, V, rim_indices)
        if not targets:
            raise RuntimeError("refine added no interior target vertices")
        return P, targets

    def setup_main_added(td):
        P = load_polyhedron_from_arrays(ctx, V, F, td, "cut_sphere_for_fair_main")
        h = find_border_halfedge(P)
        main_fn = getattr(pmp, "triangulate_refine_and_fair_hole", None)
        if main_fn is None:
            raise AttributeError("triangulate_refine_and_fair_hole missing")
        of = []
        ov = []
        last_exc = None
        for args in ((sqrt2, 1), (sqrt2,), ()):
            try:
                main_fn(P, h, of, ov, *args)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                of = []
                ov = []
        if last_exc is not None:
            raise last_exc
        targets = _filter_interior_targets(ov, V, rim_indices)
        if not targets:
            raise RuntimeError("triangulate_refine_and_fair_hole returned no interior vertices")
        return P, targets

    def setup_synthetic(td):
        Polyhedron_3, _ = _get_cgal_classes(ctx)
        off = os.path.join(td, "fair_synthetic.off")
        Vg, Fg, mask = _make_synthetic_patch_off(off)
        P = Polyhedron_3(off)
        handles = list(P.vertices())
        if len(handles) != len(Vg):
            raise RuntimeError("synthetic OFF vertex count mismatch: %d != %d" % (len(handles), len(Vg)))
        targets = [handles[int(i)] for i in np.nonzero(mask)[0]]
        if not targets:
            raise RuntimeError("no interior vertices in synthetic patch")
        return P, targets

    setups = [
        ("triangulate_hole+refine_patch", setup_triangulate_refine),
        ("triangulate_refine_and_fair_hole_added_vertices", setup_main_added),
        ("synthetic_grid_fallback", setup_synthetic),
    ]
    setup_notes = []
    attempts = []
    label = "fair(P, target_vertices, fairing_continuity=1)"
    for setup_name, builder in setups:
        with tempfile.TemporaryDirectory(prefix="cgal_trial_fair_") as td:
            try:
                P, targets = builder(td)
            except Exception as exc:
                setup_notes.append("%s: %s" % (setup_name, _exc_text(exc)))
                continue
            try:
                before = poly_vertex_points(P)
                target_before = np.asarray([_point_xyz(vh.point()) for vh in targets], dtype=np.float64)
                nv_before = int(P.size_of_vertices())
                t0 = time.perf_counter()
                fn(P, targets, 1)
                runtime = time.perf_counter() - t0
                after = poly_vertex_points(P)
                nv_after = int(P.size_of_vertices())
                if after.shape != before.shape:
                    raise RuntimeError("vertex coordinate count changed: %r -> %r" % (before.shape, after.shape))
                moves = np.linalg.norm(after - before, axis=1)
                target_idx = []
                if len(before) and len(target_before):
                    for c in target_before:
                        d = np.linalg.norm(before - c, axis=1)
                        idx = int(np.argmin(d))
                        if float(d[idx]) <= 1e-6:
                            target_idx.append(idx)
                target_idx = sorted(set(target_idx))
                mask = np.zeros(len(before), dtype=bool)
                if target_idx:
                    mask[target_idx] = True
                target_max = float(np.max(moves[mask])) if mask.any() else 0.0
                non_max = float(np.max(moves[~mask])) if (~mask).any() else 0.0
            except Exception as exc:
                attempts.append({
                    "setup": setup_name,
                    "signature": label,
                    "error_verbatim": _exc_text(exc),
                    "traceback": _tb_text(),
                })
                continue
            attempts.append({"setup": setup_name, "signature": label, "ran": True, "error": None})
            res["ran"] = True
            res["runtime_s"] = float(runtime)
            res["used_setup"] = setup_name
            res["attempts"] = attempts
            res["setup_notes"] = setup_notes
            res["fairing_continuity"] = 1
            res["target_vertex_count"] = int(mask.sum())
            res["target_max_move_mm"] = target_max
            res["non_target_max_move_mm"] = non_max
            res["vertex_count_unchanged"] = bool(nv_before == nv_after)
            return res
    res["attempts"] = attempts
    res["setup_notes"] = setup_notes
    res["error_verbatim"] = _join_attempt_errors(attempts) or ("\n".join(setup_notes) if setup_notes else None)
    return res


def run_trial(out_dir):
    out_dir = str(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    mesh, rim_indices, meta = make_cut_sphere()
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    input_ply = os.path.join(out_dir, "input_hole_sphere.ply")
    write_ply(input_ply, V, F)
    results = {
        "sphere_meta": meta,
        "available_symbols": [],
        "import_error": None,
        "input_hole_sphere_ply": input_ply,
    }
    for name in OP_NAMES:
        results[name] = _template_result()
    ctx = import_cgal_bindings()
    results["available_symbols"] = ctx.get("available_symbols", [])
    results["import_error"] = ctx.get("import_error")
    if ctx.get("import_traceback"):
        results["import_traceback"] = ctx["import_traceback"]
    if ctx.get("class_import_error"):
        results["class_import_error"] = ctx["class_import_error"]
    results_path = os.path.join(out_dir, "trial_results.json")

    def _flush_results():
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, sort_keys=False)
            f.write("\n")

    print("[trial] available_symbols: %s" % (results["available_symbols"],), flush=True)
    _flush_results()

    if ctx.get("fatal_error"):
        err = ctx["fatal_error"]
        for name in OP_NAMES:
            r = _template_result()
            r["error_verbatim"] = err
            r["attempts"] = [{"signature": "import CGAL", "error_verbatim": err}]
            results[name] = r
        _flush_results()
    else:
        probe_calls = [
            ("triangulate_refine_and_fair_hole",
             lambda: probe_triangulate_refine_and_fair_hole(ctx, out_dir, V, F, meta)),
            ("triangulate_hole_polyline",
             lambda: probe_triangulate_hole_polyline(ctx, V, rim_indices)),
            ("refine", lambda: probe_refine(ctx, V, F, meta)),
            ("fair", lambda: probe_fair(ctx, V, F, meta, rim_indices)),
        ]
        for name, call in probe_calls:
            print("[trial] starting probe: %s" % (name,), flush=True)
            try:
                results[name] = call()
            except Exception as exc:
                r = _template_result()
                r["error_verbatim"] = _exc_text(exc)
                r["traceback"] = _tb_text()
                r["attempts"] = [{"signature": "probe wrapper", "error_verbatim": r["error_verbatim"]}]
                results[name] = r
            _flush_results()
            print("[trial] finished probe: %s (ran=%s)" % (name, results[name].get("ran")), flush=True)
    _flush_results()
    print("cgal_fill_trial: sphere r=%.1f mm, %d vertices, %d faces, rim %d, hole span %.3f mm, winding=%s"
          % (meta["radius_mm"], meta["vertex_count"], meta["face_count"],
             meta["rim_vertex_count"], meta["hole_span_mm"], meta["winding_consistent"]))
    print("available_symbols:", results["available_symbols"])
    if results["import_error"]:
        print("import_error:", results["import_error"])
    for name in OP_NAMES:
        r = results[name]
        if r.get("ran"):
            extra = "runtime_s=%s" % r.get("runtime_s")
            if name == "triangulate_refine_and_fair_hole":
                extra += " reported_added_faces=%s actual_face_delta=%s reported_added_vertices=%s actual_vertex_delta=%s max_abs_radial_error_mm=%s max_outward_mm=%s any_outside_sphere=%s" % (
                    r.get("reported_added_faces"), r.get("actual_face_delta"),
                    r.get("reported_added_vertices"), r.get("actual_vertex_delta"),
                    r.get("max_abs_radial_error_mm"), r.get("max_outward_mm"), r.get("any_outside_sphere"))
            elif name == "triangulate_hole_polyline":
                extra += " returned_triangle_count=%s" % r.get("returned_triangle_count")
            elif name == "refine":
                extra += " reported_new_faces=%s actual_face_delta=%s reported_new_vertices=%s actual_vertex_delta=%s" % (
                    r.get("reported_new_faces"), r.get("actual_face_delta"),
                    r.get("reported_new_vertices"), r.get("actual_vertex_delta"))
            elif name == "fair":
                extra += " target_max_move_mm=%s non_target_max_move_mm=%s" % (
                    r.get("target_max_move_mm"), r.get("non_target_max_move_mm"))
            print("  %s: ran=True %s" % (name, extra))
        else:
            err = (r.get("error_verbatim") or "").splitlines()
            first = err[0] if err else ""
            print("  %s: ran=False error=%s" % (name, first))
    print("wrote", results_path)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="CGAL hole-fill tool trial (ticket 05)")
    parser.add_argument("--out-dir", dest="out_dir", default=None,
                        help="run output directory (required unless --eval-external-ply)")
    parser.add_argument("--export-input-only", action="store_true",
                        help="write input_hole_sphere.ply into --out-dir and exit 0")
    parser.add_argument("--eval-external-ply", nargs=2, metavar=("IN_PLY", "OUT_PLY"),
                        default=None, help="evaluate an external filler's output PLY")
    parser.add_argument("--out-json", dest="out_json", default=None,
                        help="JSON path for --eval-external-ply")
    parser.add_argument("--runtime-s", dest="runtime_s", type=float, default=None,
                        help="optional external runtime in seconds for --eval-external-ply")
    args = parser.parse_args(argv)
    if args.eval_external_ply is not None:
        in_ply, out_ply = args.eval_external_ply
        if not args.out_json:
            parser.error("--eval-external-ply requires --out-json <JSON_PATH>")
        res = evaluate_external_ply(in_ply, out_ply, out_json=args.out_json, runtime_s=args.runtime_s)
        print("evaluated %s against %s: delta_vertices=%d delta_faces=%d max_abs_radial_error_mm=%.9g max_outward_mm=%.9g min_signed_radial_mm=%.9g any_outside_sphere=%s orig_vertices_unchanged=%s orig_max_move_mm=%s"
              % (out_ply, in_ply, res["delta_vertices"], res["delta_faces"],
                 res["max_abs_radial_error_mm"], res["max_outward_mm"],
                 res["min_signed_radial_mm"], res["any_outside_sphere"],
                 res["orig_vertices_unchanged"], res["orig_max_move_mm"]))
        return 0
    if not args.out_dir:
        parser.error("--out-dir is required unless --eval-external-ply is used")
    if args.export_input_only:
        os.makedirs(args.out_dir, exist_ok=True)
        mesh, rim, meta = make_cut_sphere()
        path = os.path.join(args.out_dir, "input_hole_sphere.ply")
        write_ply(path, mesh.vertices, mesh.faces)
        print("wrote %s (radius %.1f mm, %d vertices, %d faces, rim %d, hole span %.3f mm)"
              % (path, meta["radius_mm"], meta["vertex_count"], meta["face_count"],
                 meta["rim_vertex_count"], meta["hole_span_mm"]))
        return 0
    run_trial(args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
