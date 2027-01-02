"""Clamp-hole / clamp-stub repair core (no CLI).

Reads a split sherd PLY, detects open holes, protruding stubs and closed-over
patches, repairs them with CGAL Liepa filling (split along a fitted edge for holes
that cross an edge), records every removed piece and writes a binary PLY with
origin/inferred_edge (and n_views when available) attributes.

All internal coordinates are millimetres; the input and output meshes stay in the
split mesh's own units and the conversion is the explicit mm_per_unit argument.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import struct
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import cgal_fill as cg
from . import defect_detect as dd


# --------------------------------------------------------------------------------------
# PLY input/output with attributes
# --------------------------------------------------------------------------------------

def _raw_ply_attributes(mesh):
    """Extract extra PLY properties from trimesh's raw parse metadata."""
    vattrs = {}
    fattrs = {}
    raw = None
    try:
        raw = (mesh.metadata or {}).get("_ply_raw")
    except Exception:
        raw = None
    if not raw:
        return vattrs, fattrs
    try:
        vdata = raw.get("vertex", {}).get("data")
        if vdata is not None and getattr(vdata, "dtype", None) is not None:
            names = vdata.dtype.names or ()
            for name in names:
                if name in ("x", "y", "z", "nx", "ny", "nz", "s", "t", "r", "g", "b", "a"):
                    continue
                arr = np.asarray(vdata[name])
                if arr.ndim == 1:
                    vattrs[name] = arr.copy()
        fdata = raw.get("face", {}).get("data")
        if fdata is not None and getattr(fdata, "dtype", None) is not None:
            names = fdata.dtype.names or ()
            for name in names:
                if name in ("vertex_indices", "vertex_index", "texcoord", "count"):
                    continue
                arr = np.asarray(fdata[name])
                if arr.ndim == 1:
                    fattrs[name] = arr.copy()
    except Exception:
        pass
    return vattrs, fattrs


def load_ply_with_attributes(path):
    """Load PLY preserving vertex/face order and returning extra attributes."""
    import trimesh

    path = Path(path)
    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        geoms = list(mesh.geometry.values())
        if len(geoms) != 1:
            raise RuntimeError("PLY %s does not hold exactly one mesh" % path)
        mesh = geoms[0]
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError("PLY %s is not a mesh" % path)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if F.size == 0:
        F = np.empty((0, 3), dtype=np.int64)
    else:
        F = F.reshape((-1, 3))
    vattrs, fattrs = _raw_ply_attributes(mesh)
    # Normalise the attribute arrays we care about.
    for k in list(vattrs.keys()):
        if k in ("origin", "inferred_edge", "n_views"):
            vattrs[k] = np.asarray(vattrs[k], dtype=np.uint8)
    for k in list(fattrs.keys()):
        if k == "origin":
            fattrs[k] = np.asarray(fattrs[k], dtype=np.uint8)
    return V, F, vattrs, fattrs


def write_ply_with_attributes(path, V, F, vertex_attrs, face_attrs):
    """Write binary little-endian PLY with double coordinates and uint8 attributes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    vnames = ["origin", "inferred_edge"]
    if "n_views" in vertex_attrs:
        vnames.append("n_views")
    for k in vnames:
        if k not in vertex_attrs:
            raise RuntimeError("missing required vertex attribute %s" % k)
        arr = np.asarray(vertex_attrs[k])
        if len(arr) != len(V):
            raise RuntimeError(
                "vertex attribute %s has %d values for %d vertices" % (k, len(arr), len(V))
            )
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        vertex_attrs = dict(vertex_attrs)
        vertex_attrs[k] = arr
    if "origin" not in face_attrs:
        raise RuntimeError("missing required face attribute origin")
    f_origin = np.asarray(face_attrs["origin"], dtype=np.uint8)
    if len(f_origin) != len(F):
        raise RuntimeError(
            "face attribute origin has %d values for %d faces" % (len(f_origin), len(F))
        )
    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment clamp-hole patch (pottery-photogrammetry)",
        "element vertex %d" % len(V),
        "property double x",
        "property double y",
        "property double z",
    ]
    for k in vnames:
        header.append("property uchar %s" % k)
    header += [
        "element face %d" % len(F),
        "property list uchar int vertex_indices",
        "property uchar origin",
        "end_header",
    ]
    vdtype = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")] + [(k, "u1") for k in vnames]
    va = np.zeros(len(V), dtype=vdtype)
    va["x"] = V[:, 0]
    va["y"] = V[:, 1]
    va["z"] = V[:, 2]
    for k in vnames:
        va[k] = np.asarray(vertex_attrs[k], dtype=np.uint8)
    fdtype = [("count", "u1"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4"), ("origin", "u1")]
    fa = np.zeros(len(F), dtype=fdtype)
    fa["count"] = 3
    fa["v0"] = F[:, 0]
    fa["v1"] = F[:, 1]
    fa["v2"] = F[:, 2]
    fa["origin"] = f_origin
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(va.tobytes())
        fh.write(fa.tobytes())


def verify_written_ply(path, expected_vcount, expected_fcount, check_n_views=False,
                       expected_vertices=None):
    """Re-load a written PLY and fail loudly on missing attributes or count mismatch."""
    import trimesh

    path = Path(path)
    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        geoms = list(mesh.geometry.values())
        if len(geoms) != 1:
            raise RuntimeError("written PLY %s did not reload as one mesh" % path)
        mesh = geoms[0]
    if len(mesh.vertices) != int(expected_vcount):
        raise RuntimeError(
            "written PLY %s has %d vertices, expected %d"
            % (path, len(mesh.vertices), expected_vcount)
        )
    if len(mesh.faces) != int(expected_fcount):
        raise RuntimeError(
            "written PLY %s has %d faces, expected %d"
            % (path, len(mesh.faces), expected_fcount)
        )
    if expected_vertices is not None:
        gotV = np.asarray(mesh.vertices, dtype=np.float64)
        expV = np.asarray(expected_vertices, dtype=np.float64)
        if gotV.shape != expV.shape or not np.array_equal(gotV, expV):
            # allow only exact preservation for the checked vertices; our writer uses f8
            if gotV.shape != expV.shape or float(np.max(np.abs(gotV - expV))) > 1e-12:
                raise RuntimeError("written PLY %s vertex coordinates changed" % path)
    V, F, vattrs, fattrs = load_ply_with_attributes(path)
    if len(V) != int(expected_vcount) or len(F) != int(expected_fcount):
        raise RuntimeError("written PLY %s attribute counts differ after reload" % path)
    for name in ("origin", "inferred_edge"):
        if name not in vattrs:
            raise RuntimeError("written PLY %s is missing vertex attribute %s" % (path, name))
        if len(vattrs[name]) != len(V) or vattrs[name].dtype != np.uint8:
            raise RuntimeError(
                "written PLY %s vertex attribute %s wrong count/dtype" % (path, name)
            )
    if check_n_views:
        if "n_views" not in vattrs:
            raise RuntimeError("written PLY %s is missing vertex attribute n_views" % path)
        if len(vattrs["n_views"]) != len(V) or vattrs["n_views"].dtype != np.uint8:
            raise RuntimeError("written PLY %s n_views wrong count/dtype" % path)
    if "origin" not in fattrs:
        raise RuntimeError("written PLY %s is missing face attribute origin" % path)
    if len(fattrs["origin"]) != len(F) or fattrs["origin"].dtype != np.uint8:
        raise RuntimeError("written PLY %s face origin wrong count/dtype" % path)


# --------------------------------------------------------------------------------------
# Boundary loops and small geometry helpers
# --------------------------------------------------------------------------------------

def find_boundary_loops(F):
    """Return simple boundary loops as ordered vertex lists.

    At a vertex with more than two boundary edges, cycles are split so each loop is
    simple.  A residual open or non-simple chain is returned with duplicate vertices so
    the caller can mark it failed rather than silently guess.
    """
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    edge_count = defaultdict(int)
    directed = []
    for tri in F:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_count[key] += 1
    for tri in F:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if edge_count[key] == 1:
                directed.append((u, v))
    if not directed:
        return []
    outgoing = defaultdict(list)
    for eid, (u, v) in enumerate(directed):
        outgoing[u].append(eid)
    unused = set(range(len(directed)))
    loops = []

    def pop_edge(eid):
        unused.discard(eid)

    while unused:
        eid = next(iter(unused))
        u, v = directed[eid]
        pop_edge(eid)
        path = [u, v]
        pos = {u: 0, v: 1}
        cur = v
        guard = 0
        while True:
            guard += 1
            if guard > len(directed) * 4 + 10:
                break
            cands = [e for e in outgoing.get(cur, []) if e in unused]
            if not cands:
                break
            chosen = None
            for e in cands:
                nxt = directed[e][1]
                if nxt not in pos:
                    chosen = e
                    break
            if chosen is None:
                chosen = cands[0]
            pop_edge(chosen)
            nxt = directed[chosen][1]
            path.append(nxt)
            if nxt in pos:
                start = pos[nxt]
                cycle = path[start:-1]
                if len(cycle) >= 3:
                    loops.append(cycle)
                path = path[: start + 1]
                pos = {vv: ii for ii, vv in enumerate(path)}
                cur = path[-1]
                if cur == path[0] and len(path) == 1:
                    # Closed at the very start; remaining outgoing edges from the start
                    # belong to other loops and will be picked up by the outer loop.
                    break
            else:
                pos[nxt] = len(path) - 1
                cur = nxt
        if len(path) > 1:
            # Unclosed residual boundary chain: record so the caller fails it visibly.
            if len(path) >= 3:
                loops.append(path)
    return loops


def loop_perimeter(V, loop):
    if len(loop) < 2:
        return 0.0
    P = V[np.asarray(loop, dtype=np.int64)]
    d = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    return float(np.sum(d))


def loop_span(V, loop):
    if len(loop) < 2:
        return 0.0
    P = V[np.asarray(loop, dtype=np.int64)]
    diff = P[:, None, :] - P[None, :, :]
    return float(np.max(np.linalg.norm(diff, axis=2)))


def _edge_adjacency_from_faces(F):
    adj = defaultdict(set)
    for tri in F:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        adj[a].update((b, c)); adj[b].update((a, c)); adj[c].update((a, b))
    return adj


def _rings_around_loop(V, F, loop, max_real_index=None):
    adj = _edge_adjacency_from_faces(F)
    rim = [int(v) for v in loop]
    rim_set = set(rim)
    ring1 = set()
    for v in rim:
        ring1.update(adj.get(v, ()))
    ring1 -= rim_set
    if max_real_index is not None:
        ring1 = {v for v in ring1 if v < max_real_index}
    ring2 = set()
    for v in ring1:
        ring2.update(adj.get(v, ()))
    ring2 -= rim_set
    ring2 -= ring1
    if max_real_index is not None:
        ring2 = {v for v in ring2 if v < max_real_index}
    return rim_set, ring1, ring2


# --------------------------------------------------------------------------------------
# Surface grouping and quadrics
# --------------------------------------------------------------------------------------

def _unit_normals(normals):
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(norms, 1e-15)


def _kmeans_unit(normals, k, seed=12345):
    """Deterministic k-means on unit normals."""
    N = _unit_normals(np.asarray(normals, dtype=np.float64))
    n = len(N)
    if k <= 1:
        c = N.mean(axis=0)
        c = c / max(float(np.linalg.norm(c)), 1e-15)
        labels = np.zeros(n, dtype=np.int64)
        return labels, c.reshape(1, 3)
    rng = np.random.default_rng(seed)
    # k-means++ style deterministic init.
    centers = [N[int(rng.integers(0, n))]]
    for _ in range(1, k):
        d2 = np.min(np.stack([1.0 - N @ c for c in centers], axis=1), axis=1)
        d2 = np.clip(d2, 0.0, None)
        probs = d2 / max(float(d2.sum()), 1e-15)
        if probs.sum() <= 0:
            idx = int(rng.integers(0, n))
        else:
            idx = int(rng.choice(n, p=probs))
        centers.append(N[idx])
    C = np.stack(centers, axis=0)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(80):
        dots = N @ C.T
        labels = np.argmax(dots, axis=1)
        newC = []
        for j in range(k):
            members = N[labels == j]
            if len(members) == 0:
                # reseed empty cluster at farthest point
                far = int(np.argmin(np.max(N @ C.T, axis=1)))
                newC.append(N[far])
            else:
                c = members.mean(axis=0)
                lm = float(np.linalg.norm(c))
                newC.append(c / max(lm, 1e-15))
        C2 = np.stack(newC, axis=0)
        if np.allclose(C2, C, atol=1e-9):
            C = C2
            break
        C = C2
    dots = N @ C.T
    labels = np.argmax(dots, axis=1)
    return labels, C


def _angle_deg(a, b):
    d = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-15))
    d = max(-1.0, min(1.0, d))
    return math.degrees(math.acos(d))


def group_surfaces(V, normals, ring_vertices, group_spread_deg=45.0, surface_split_deg=60.0):
    """Cluster ring normals into 1-3 surfaces as specified in Step 4."""
    ring_vertices = [int(v) for v in ring_vertices]
    if len(ring_vertices) < 3:
        raise RuntimeError("too few ring vertices for surface grouping")
    valid_idx = [
        i for i, v in enumerate(ring_vertices)
        if float(np.linalg.norm(normals[v])) > 1e-9
    ]
    if len(valid_idx) < 3:
        raise RuntimeError("surfaces-unclear")
    valid_ring = [ring_vertices[i] for i in valid_idx]
    N = _unit_normals(normals[valid_ring])
    n_members = len(valid_ring)
    spread_limit = float(group_spread_deg) - 1e-6
    chosen = None
    chosen_labels = None
    # Pass 1 (strict): every ring normal must lie inside group_spread_deg of its
    # cluster mean.  Clean synthetic meshes keep the exact historical behaviour.
    min_cluster = max(3, int(0.05 * n_members))
    for k in (1, 2, 3):
        if k > n_members:
            continue
        labels, centers = _kmeans_unit(N, k, seed=12345 + k)
        # group spread
        ok = True
        for j in range(k):
            mem = N[labels == j]
            if len(mem) == 0:
                continue
            if k >= 2 and n_members >= 60 and len(mem) < min_cluster:
                ok = False
                break
            mean = mem.mean(axis=0)
            mean_n = mean / max(float(np.linalg.norm(mean)), 1e-15)
            angs = np.degrees(np.arccos(np.clip(mem @ mean_n, -1.0, 1.0)))
            # Strictly inside the limit: a perfectly sharp 90-degree edge sits exactly
            # 45 degrees from a bisector mean and must remain two surfaces.
            if float(np.max(angs)) >= spread_limit:
                ok = False
                break
        if ok:
            chosen = (labels, centers, k)
            break
    if chosen is None:
        # Pass 2 (robust): tolerate a small fraction of noisy rim normals.  Each
        # non-empty cluster needs enough members, its 90th-percentile angular spread
        # must stay inside the limit, and at least 90% of ring normals overall must
        # lie within the limit of their assigned cluster mean.
        min_cluster = max(3, int(0.05 * n_members))
        for k in (1, 2, 3):
            if k > n_members:
                continue
            labels, centers = _kmeans_unit(N, k, seed=12345 + k)
            ok = True
            cluster_means = []
            for j in range(k):
                mem = N[labels == j]
                if len(mem) == 0:
                    cluster_means.append(None)
                    continue
                if len(mem) < min_cluster:
                    ok = False
                    break
                mean = mem.mean(axis=0)
                mean_n = mean / max(float(np.linalg.norm(mean)), 1e-15)
                cluster_means.append(mean_n)
                angs = np.degrees(np.arccos(np.clip(mem @ mean_n, -1.0, 1.0)))
                pct = 70.0 if k == 3 else 90.0
                if float(np.percentile(angs, pct)) >= spread_limit:
                    ok = False
                    break
            if not ok:
                continue
            inlier_count = 0
            for i in range(n_members):
                mean_n = cluster_means[int(labels[i])]
                if mean_n is None:
                    continue
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(N[i] @ mean_n)))))
                if ang <= float(group_spread_deg):
                    inlier_count += 1
            if float(inlier_count) / float(max(1, n_members)) < 0.90:
                continue
            chosen = (labels, centers, k)
            break
    if chosen is None:
        raise RuntimeError("surfaces-unclear")
    labels, centers, k = chosen
    # Merge clusters whose means are within surface_split_deg.
    groups = []
    for j in range(k):
        mem_idx = np.nonzero(labels == j)[0]
        if len(mem_idx) == 0:
            continue
        mean = N[mem_idx].mean(axis=0)
        mean = mean / max(float(np.linalg.norm(mean)), 1e-15)
        groups.append({"members": list(mem_idx), "normal": mean})
    merged = []
    while groups:
        g = groups.pop(0)
        changed = True
        while changed:
            changed = False
            for idx, h in enumerate(groups):
                if _angle_deg(g["normal"], h["normal"]) <= float(surface_split_deg):
                    members = g["members"] + h["members"]
                    mean = N[members].mean(axis=0)
                    mean = mean / max(float(np.linalg.norm(mean)), 1e-15)
                    g = {"members": members, "normal": mean}
                    groups.pop(idx)
                    changed = True
                    break
        merged.append(g)
    # Build vertex labels by nearest final surface normal.
    final_normals = np.stack([g["normal"] for g in merged], axis=0)
    vertex_labels = np.argmax(N @ final_normals.T, axis=1)
    surfaces = []
    for j, g in enumerate(merged):
        member_idx = [i for i, lab in enumerate(vertex_labels) if int(lab) == j]
        if member_idx:
            angs_g = np.degrees(np.arccos(np.clip(
                N[np.asarray(member_idx, dtype=np.int64)] @ g["normal"], -1.0, 1.0
            )))
            inlier_idx = [
                i for i, ang in zip(member_idx, angs_g)
                if float(ang) <= float(group_spread_deg)
            ]
            if len(inlier_idx) >= 6:
                member_idx = inlier_idx
        mem_ring = [valid_ring[i] for i in member_idx]
        pts = V[np.asarray(mem_ring, dtype=np.int64)]
        member_normals = N[np.asarray(member_idx, dtype=np.int64)] if member_idx else None
        surf = fit_quadric_surface(pts, g["normal"], point_normals=member_normals)
        surf["id"] = j
        surf["n_ring_vertices"] = len(mem_ring)
        surfaces.append(surf)
    labels_full = {}
    for v in ring_vertices:
        labels_full[int(v)] = 0
    for i, v in enumerate(valid_ring):
        labels_full[int(v)] = int(vertex_labels[i])
    return surfaces, labels_full


def fit_quadric_surface(points, normal, point_normals=None):
    P = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-15)
    if point_normals is not None and len(P) >= 6:
        Np = np.asarray(point_normals, dtype=np.float64)
        Np = Np / np.maximum(np.linalg.norm(Np, axis=1, keepdims=True), 1e-15)
        dots = np.clip(Np @ n, -1.0, 1.0)
        ang = np.degrees(np.arccos(dots))
        near = ang <= 15.0
        # When a group has a strong cluster of same-facing normals (a flat face
        # beside a rounded edge), fit only that cluster so the fillet points do not
        # pull the continuation inward. Curved ring groups fall through to all points.
        if float(near.mean()) >= 0.60 and int(near.sum()) >= 6:
            P = P[near]
    origin = P.mean(axis=0) if len(P) else np.zeros(3)
    axis = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(axis, n))) > 0.9:
        axis = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, axis)
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-15)
    e2 = np.cross(n, e1)
    Pc = P - origin
    u = Pc @ e1
    v = Pc @ e2
    w = Pc @ n
    if len(P) >= 6:
        A = np.column_stack([u * u, u * v, v * v, u, v, np.ones_like(u)])
        coef, *_ = np.linalg.lstsq(A, w, rcond=None)
        res = w - (A @ coef)
        rms = float(np.sqrt(np.mean(res * res)))
    elif len(P) >= 3:
        # Fall back to a plane (linear terms only).
        A = np.column_stack([u, v, np.ones_like(u)])
        lin, *_ = np.linalg.lstsq(A, w, rcond=None)
        coef = np.array([0.0, 0.0, 0.0, lin[0], lin[1], lin[2]], dtype=np.float64)
        res = w - (A @ lin)
        rms = float(np.sqrt(np.mean(res * res)))
    else:
        coef = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        rms = 0.0
    return {"origin": origin, "e1": e1, "e2": e2, "n": n, "coef": coef, "rms": rms}


def surface_offset(surface, p):
    d = np.asarray(p, dtype=np.float64) - surface["origin"]
    u = float(np.dot(d, surface["e1"]))
    v = float(np.dot(d, surface["e2"]))
    w = float(np.dot(d, surface["n"]))
    c = surface["coef"]
    w_pred = c[0] * u * u + c[1] * u * v + c[2] * v * v + c[3] * u + c[4] * v + c[5]
    return w - w_pred


def surface_gradient(surface, p):
    d = np.asarray(p, dtype=np.float64) - surface["origin"]
    u = float(np.dot(d, surface["e1"]))
    v = float(np.dot(d, surface["e2"]))
    c = surface["coef"]
    dw_du = 2 * c[0] * u + c[1] * v + c[3]
    dw_dv = c[1] * u + 2 * c[2] * v + c[4]
    return surface["n"] - dw_du * surface["e1"] - dw_dv * surface["e2"]


def _local_edge_bisector(a_surf, b_surf, p, fallback=None):
    """Inward unit bisector of two quadrics at p, following their local gradients."""
    if fallback is None:
        s_fb = a_surf["n"] + b_surf["n"]
        n_fb = float(np.linalg.norm(s_fb))
        if n_fb < 1e-12:
            fallback = np.zeros(3, dtype=np.float64)
        else:
            fallback = -(s_fb / n_fb)
    else:
        fallback = np.asarray(fallback, dtype=np.float64)
    ga = surface_gradient(a_surf, p)
    gb = surface_gradient(b_surf, p)
    na = float(np.linalg.norm(ga))
    nb = float(np.linalg.norm(gb))
    if na < 1e-12 or nb < 1e-12:
        return fallback
    s = (ga / na) + (gb / nb)
    ns = float(np.linalg.norm(s))
    if ns < 1e-12:
        return fallback
    return -(s / ns)


# --------------------------------------------------------------------------------------
# Edge continuation, scanned edge fitting and cross-section profiles
# --------------------------------------------------------------------------------------

def _quadric_intersection_nearest(anchor, sa, sb):
    from scipy import optimize

    anchor = np.asarray(anchor, dtype=np.float64)

    def cons(q):
        return np.array([surface_offset(sa, q), surface_offset(sb, q)], dtype=np.float64)

    def cons_jac(q):
        return np.vstack([surface_gradient(sa, q), surface_gradient(sb, q)])

    def obj(q):
        return float(np.sum((q - anchor) ** 2))

    def obj_jac(q):
        return 2.0 * (q - anchor)

    attempts = (
        {"jac": obj_jac, "constraints": {"type": "eq", "fun": cons, "jac": cons_jac}},
        {"jac": None, "constraints": {"type": "eq", "fun": cons}},
    )
    best = None
    for spec in attempts:
        try:
            res = optimize.minimize(
                obj,
                anchor,
                jac=spec["jac"],
                method="SLSQP",
                constraints=spec["constraints"],
                options={"ftol": 1e-12, "maxiter": 120},
            )
            if res.success and np.linalg.norm(cons(res.x)) < 1e-5:
                best = res.x
                break
            if np.linalg.norm(cons(res.x)) < 1e-4 and (
                best is None
                or np.linalg.norm(res.x - anchor) < np.linalg.norm(best - anchor)
            ):
                best = res.x
        except Exception:
            pass
    return best


def _fit_scanned_edge(entry_idx, Vw, fold, candidate_vertices, radius=3.0,
                       corner_point=None, corner_dir=None,
                       corner_tol=3.0, along_tol=5.0):
    """Fit the scanned edge line near an entry point from steepest-fold ring vertices.

    When the fitted quadrics' intersection point/tangent are supplied, ring vertices
    are restricted to the neighbourhood of that corner line (the edge's extension)
    and the fitted direction is sanity-checked against the corner tangent, so a
    rounded edge's fillet points cannot be mistaken for a line around the hole rim.
    """
    entry = Vw[entry_idx]
    if corner_dir is not None:
        cd = np.asarray(corner_dir, dtype=np.float64)
        cd = cd / max(float(np.linalg.norm(cd)), 1e-15)
    else:
        cd = None
    if corner_point is not None:
        cp = np.asarray(corner_point, dtype=np.float64)
    else:
        cp = entry
    cand = []
    for v in candidate_vertices:
        if v == entry_idx:
            continue
        pv = Vw[v]
        d = float(np.linalg.norm(pv - entry))
        if d > along_tol:
            continue
        if cd is not None:
            w = pv - cp
            perp = w - float(np.dot(w, cd)) * cd
            if float(np.linalg.norm(perp)) > corner_tol:
                continue
            if abs(float(np.dot(w, cd))) > along_tol:
                continue
        elif d > radius:
            continue
        cand.append((v, float(fold[v]), d))
    if not cand:
        # fall back to a plain local radius around the entry point
        for v in candidate_vertices:
            if v == entry_idx:
                continue
            d = float(np.linalg.norm(Vw[v] - entry))
            if d <= radius:
                cand.append((v, float(fold[v]), d))
    if not cand:
        return None
    max_fold = max(c[1] for c in cand)
    if max_fold <= 1e-6:
        return None
    thr = max(5.0, 0.5 * max_fold)
    sel = [c for c in cand if c[1] >= thr]
    if len(sel) < 2:
        cand_sorted = sorted(cand, key=lambda x: -x[1])[:max(2, min(6, len(cand)))]
        sel = cand_sorted
    pts = np.asarray([Vw[v] for v, f, d in sel], dtype=np.float64)
    if len(pts) < 2:
        return None
    centroid = pts.mean(axis=0)
    Q = pts - centroid
    direction = None
    try:
        _, _, vt = np.linalg.svd(Q, full_matrices=False)
        direction = vt[0]
        direction = direction / max(float(np.linalg.norm(direction)), 1e-15)
    except Exception:
        direction = None
    if direction is None or cd is None or abs(float(np.dot(direction, cd))) < 0.7:
        direction = cd if cd is not None else direction
    if direction is None:
        return None
    if cd is not None and float(np.dot(direction, cd)) < 0:
        direction = -direction
    return {"anchor": centroid, "direction": direction, "line_anchor": entry.copy(),
            "line_dir": direction, "n_points": len(pts)}


def _hermite_points(p0, p1, t0, t1, step):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    dist = float(np.linalg.norm(p1 - p0))
    if dist < 1e-9:
        return np.asarray([p0, p1])
    segs = max(2, int(math.ceil(dist / max(step, 1e-6))))
    ts = np.linspace(0.0, 1.0, segs + 1)
    out = []
    for t in ts:
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h10 = t ** 3 - 2 * t ** 2 + t
        h01 = -2 * t ** 3 + 3 * t ** 2
        h11 = t ** 3 - t ** 2
        out.append(h00 * p0 + h10 * t0 + h01 * p1 + h11 * t1)
    out[0] = p0
    out[-1] = p1
    return np.asarray(out, dtype=np.float64)


def _polyline_project(points, poly):
    """Nearest point on polyline; returns distance, fraction t along total length, s."""
    P = np.asarray(poly, dtype=np.float64)
    Q = np.asarray(points, dtype=np.float64)
    if len(P) < 2:
        d = np.linalg.norm(Q - P[0], axis=1)
        return d, np.zeros(len(Q)), d.copy()
    seglen = np.linalg.norm(P[1:] - P[:-1], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    total = float(cum[-1]) if cum[-1] > 0 else 1.0
    best_d = np.full(len(Q), np.inf)
    best_t = np.zeros(len(Q))
    for k in range(len(P) - 1):
        a = P[k]; b = P[k + 1]
        ab = b - a
        L2 = float(np.dot(ab, ab))
        if L2 < 1e-20:
            proj = np.repeat(a[None, :], len(Q), axis=0)
            frac = np.zeros(len(Q))
        else:
            t = np.clip(((Q - a) @ ab) / L2, 0.0, 1.0)
            proj = a + t[:, None] * ab
            frac = t
        d = np.linalg.norm(Q - proj, axis=1)
        s_len = cum[k] + frac * seglen[k]
        upd = d < best_d
        best_d[upd] = d[upd]
        best_t[upd] = s_len[upd] / total
    return best_d, best_t, best_d.copy()


def _build_profile(prof_samples, bin_mm=0.25):
    """Monotone non-increasing, slope-bounded median depth per 0.25 mm s bin."""
    if not prof_samples:
        return lambda s: 0.0
    bins = defaultdict(list)
    for s, d in prof_samples:
        if not np.isfinite(s) or not np.isfinite(d):
            continue
        b = int(math.floor(max(0.0, float(s)) / bin_mm))
        bins[b].append(float(d))
    if not bins:
        return lambda s: 0.0
    centers = []
    vals = []
    for b in sorted(bins):
        centers.append((b + 0.5) * bin_mm)
        vals.append(float(np.median(bins[b])))
    centers = np.asarray(centers, dtype=np.float64)
    vals = np.asarray(vals, dtype=np.float64)
    # PAVA monotone non-increasing regression so noisy scanned vertices cannot
    # create upward ridges away from the corner (leaves smooth fillets intact).
    if len(vals) >= 2:
        blocks = [[float(v), 1] for v in vals]
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][0] < blocks[i + 1][0]:
                w = blocks[i][1] + blocks[i + 1][1]
                blocks[i] = [(blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / w, w]
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1
            else:
                i += 1
        mono = []
        for v, w in blocks:
            mono.extend([v] * w)
        vals = np.asarray(mono, dtype=np.float64)
        # Right-to-left slope bound (<= 1.0 preserves circular fillets while
        # preventing overhang cliffs that fold triangles during Step 7).
        for i in range(len(vals) - 2, -1, -1):
            max_step = 1.0 * (centers[i + 1] - centers[i])
            if vals[i] - vals[i + 1] > max_step:
                vals[i] = vals[i + 1] + max_step
    # Decay smoothly to zero beyond the measured support instead of a cliff.
    last_support = centers[-1] + max(bin_mm, float(vals[-1]) / 0.85)
    def interp(s):
        s = float(s)
        if s <= centers[0]:
            return float(vals[0])
        if s >= last_support:
            return 0.0
        if s > centers[-1]:
            frac = (s - centers[-1]) / max(last_support - centers[-1], 1e-9)
            return float(vals[-1] * (1.0 - frac))
        return float(np.interp(s, centers, vals))
    return interp


def _offset_root_along(surface, p, b_in, max_d=5.0):
    """Smallest d in [0, max_d] with surface_offset(surface, p - d*b_in) == 0."""
    from scipy import optimize

    f0 = surface_offset(surface, p)
    if f0 >= 0.0:
        return 0.0

    def f(d):
        return surface_offset(surface, p - d * b_in)

    n_steps = 16
    ds = np.linspace(0.0, float(max_d), n_steps + 1)
    vals = [float(f(float(d))) for d in ds]
    for k in range(n_steps):
        if vals[k] < 0.0 and vals[k + 1] >= 0.0:
            try:
                return float(optimize.brentq(f, float(ds[k]), float(ds[k + 1]), maxiter=80))
            except Exception:
                return None
    return None


def _lateral_distance_to_line(p, anchor, direction):
    d = p - anchor
    return d - float(np.dot(d, direction)) * direction


# --------------------------------------------------------------------------------------
# Local smoothness RMS
# --------------------------------------------------------------------------------------

def local_plane_rms_median(Vmm, sample_indices, radius=3.0):
    sample_indices = [int(i) for i in sample_indices]
    if not sample_indices:
        return 0.0
    tree = cKDTree(Vmm)
    vals = []
    for i in sample_indices:
        nbrs = tree.query_ball_point(Vmm[i], float(radius))
        if len(nbrs) < 4:
            vals.append(0.0)
            continue
        P = Vmm[np.asarray(nbrs, dtype=np.int64)]
        P = P - P.mean(axis=0)
        cov = (P.T @ P) / max(1, len(P))
        try:
            ev = np.linalg.eigvalsh(cov)
            vals.append(float(math.sqrt(max(0.0, float(ev[0])))))
        except Exception:
            vals.append(0.0)
    return float(np.median(vals))


# --------------------------------------------------------------------------------------
# Defect repair core
# --------------------------------------------------------------------------------------

def _smooth_rim_edge_labels(labels, min_run_frac=0.05):
    """Remove short cyclic label runs from rim-edge surface labels.

    A cyclic label sequence is already clean when it has transitions and every
    unordered adjacent pair has exactly two transitions.  Otherwise the shortest
    runs below `min_run_frac` of the rim length are absorbed into a neighbouring
    run (the common neighbour when both sides agree, else the longer neighbour).
    If a pair still has more than two transitions afterwards, the shortest run
    whose absorption reduces the transition count while preserving every present
    surface label is merged, up to `k` iterations.
    """
    labels = [int(x) for x in labels]
    k = len(labels)
    if k == 0:
        return []
    min_run = max(2, int(round(float(min_run_frac) * k)))

    def transitions_of(labs):
        n = len(labs)
        trs = []
        for i in range(n):
            a = labs[(i - 1) % n]
            b = labs[i]
            if a != b:
                trs.append((i, a, b))
        return trs

    def pair_transitions(labs):
        pairs = {}
        for i, a, b in transitions_of(labs):
            key = (min(a, b), max(a, b))
            pairs.setdefault(key, []).append((i, a, b))
        return pairs

    def is_clean(labs):
        trs = transitions_of(labs)
        if not trs:
            return False
        return all(len(v) == 2 for v in pair_transitions(labs).values())

    if is_clean(labels):
        return list(labels)

    def cyclic_runs(labs):
        n = len(labs)
        if n == 0:
            return []
        runs = [[labs[0], [0]]]
        for i in range(1, n):
            if labs[i] == runs[-1][0]:
                runs[-1][1].append(i)
            else:
                runs.append([labs[i], [i]])
        if len(runs) > 1 and runs[-1][0] == runs[0][0]:
            runs[0][1] = runs[-1][1] + runs[0][1]
            runs.pop()
        return runs

    def absorb(labs, run_pos):
        runs = cyclic_runs(labs)
        if len(runs) <= 1:
            return list(labs)
        r = runs[run_pos]
        m = len(runs)
        left = runs[(run_pos - 1) % m]
        right = runs[(run_pos + 1) % m]
        if left[0] == right[0]:
            target = left[0]
        elif len(left[1]) > len(right[1]):
            target = left[0]
        elif len(right[1]) > len(left[1]):
            target = right[0]
        else:
            target = left[0]
        out = list(labs)
        for idx in r[1]:
            out[idx] = target
        return out

    def stage1(labs):
        # Stage 1: absorb short runs while the sequence is not yet clean.
        for _ in range(k):
            if len(set(labs)) <= 1 or is_clean(labs):
                break
            runs = cyclic_runs(labs)
            short = [
                (len(r[1]), pos) for pos, r in enumerate(runs)
                if len(r[1]) < min_run
            ]
            if not short:
                break
            short.sort(key=lambda item: (item[0], item[1]))
            labs = absorb(labs, short[0][1])
        return labs

    def stage2(labs):
        # Stage 2: if any pair still has > 2 transitions, merge the shortest run whose
        # removal lowers the transition count and keeps every present surface label.
        for _ in range(k):
            if len(set(labs)) <= 1:
                break
            pairs = pair_transitions(labs)
            if not pairs or all(len(v) <= 2 for v in pairs.values()):
                break
            runs = cyclic_runs(labs)
            present = set(labs)
            current_ntrans = len(transitions_of(labs))
            best = None
            for pos, r in enumerate(runs):
                run_label = r[0]
                remaining_labels = set(runs[q][0] for q in range(len(runs)) if q != pos)
                if run_label not in remaining_labels:
                    continue
                cand = absorb(labs, pos)
                cand_ntrans = len(transitions_of(cand))
                if cand_ntrans >= current_ntrans:
                    continue
                if not present.issubset(set(cand)):
                    continue
                key = (len(r[1]), pos)
                if best is None or key < best[0]:
                    best = (key, cand)
            if best is None:
                break
            labs = best[1]
        return labs

    labels = stage1(labels)
    labels = stage2(labels)

    # Stage 3: absorb a tiny minor label from an unbalanced 3+ surface corner.
    for _ in range(k):
        if len(set(labels)) < 3:
            break
        pairs = pair_transitions(labels)
        bad = [(key, vals) for key, vals in pairs.items() if len(vals) != 2]
        if not bad:
            break
        participating = set()
        for (la, lb), _vals in bad:
            participating.add(la)
            participating.add(lb)
        counts = {lab: labels.count(lab) for lab in participating}
        minor = min(participating, key=lambda lab: (counts[lab], lab))
        if float(counts[minor]) >= 0.20 * k:
            break
        for _ in range(k):
            runs = cyclic_runs(labels)
            pos = None
            for ri, r in enumerate(runs):
                if r[0] == minor:
                    pos = ri
                    break
            if pos is None:
                break
            new_labels = absorb(labels, pos)
            if new_labels == labels:
                break
            labels = new_labels
        labels = stage1(labels)
        labels = stage2(labels)
    return list(labels)


DEFAULTS = {
    "group_spread_deg": 45.0,
    "surface_split_deg": 60.0,
    "max_hole_perimeter_mm": 150.0,
    "open_hole_max_perimeter_mm": 220.0,
    "long_bar_max_perimeter_mm": 220.0,
    "large_span_mm": 8.0,
    "max_bulge_mm": 0.1,
    "max_dip_mm": 0.6,
    "rim_trim_mm": 0.0,
    "edge_entry_tol_mm": 1.0,
    "edge_max_surface_rms_mm": 0.60,
    "fallback_fill_open_holes": False,
    "fallback_fill_closed_patches": False,
    "min_observed_views": 3,
    "visibility_max_incidence_deg": 70.0,
    "visibility_out_of_mask_frac": 0.5,
    "visibility_max_views": 0,
    "stub_concave_dihedral_deg": 25.0,
    "stub_min_height_mm": 1.5,
    "stub_min_vertices": 15,
    "stub_max_area_frac": 0.15,
    "stub_collar_mm": 0.5,
    "closed_patch_min_vertices": 10,
    "closed_patch_max_area_frac": 0.20,
    "closed_patch_min_dev_mm": 0.5,
    "closed_patch_rms_mult": 3.5,
    "closed_patch_min_rms_mm": 0.5,
    "smoothness_radius_mm": 3.0,
    "seed_mode": "auto",
    "magenta_cluster_radius_mm": 4.0,
    "magenta_min_seed_faces": 2,
    "magenta_min_seed_faces_no_ref": 8,
    "magenta_min_seed_span_mm": 5.0,
    "magenta_max_seed_span_mm": 25.0,
    "magenta_max_seed_elong": 2.8,
    "magenta_max_seed_elong_bump": 4.0,
    "magenta_elong_bump_min_height_mm": 0.8,
    "magenta_min_bump_height_mm": 0.35,
    "magenta_skirt_max_dist_mm": 5.0,
    "magenta_skirt_min_height_mm": 0.12,
    "magenta_skirt_max_fold_deg": 35.0,
    "trim_thin_fins": False,
    "trim_dark_rubber_protrusions": False,
    "thin_fin_min_edge_mm": 2.0,
    "thin_fin_edge_mult": 5.5,
    "thin_fin_grow_edge_mm": 1.8,
    "thin_fin_grow_edge_mult": 4.5,
    "thin_fin_fold_deg": 120.0,
    "thin_fin_min_faces": 15,
    "thin_fin_min_area_mm2": 15.0,
    "thin_fin_max_min_ndot": -0.75,
    "thin_fin_max_thickness_mm": 2.5,
    "thin_fin_min_aspect": 4.0,
    "thin_fin_skirt_fold_deg": 65.0,
    "thin_fin_skirt_edge_mm": 1.2,
    "thin_fin_skirt_max_dist_mm": 3.0,
    "thin_fin_collar_rings": 2,
    "thin_fin_max_perimeter_mm": 250.0,
}


def _defect_face_area(V, F, face_ids):
    if not face_ids:
        return 0.0
    return float(dd.face_areas(V, F[np.asarray(list(face_ids), dtype=np.int64)]).sum())


def _harmonic_boundary_offsets(Vd, Fd, interior_ids, boundary_ids, surf):
    """Solve discrete Laplace eq on interior_ids with Dirichlet boundary offsets above surf."""
    inter = sorted(set(int(v) for v in interior_ids if 0 <= int(v) < len(Vd)))
    if not inter:
        return {}
    bnd_set = set(int(v) for v in boundary_ids if 0 <= int(v) < len(Vd))
    inter = [v for v in inter if v not in bnd_set]
    if not inter:
        return {}
    inter_set = set(inter)
    idx_map = {v: i for i, v in enumerate(inter)}
    nbrs = defaultdict(set)
    for tri in Fd:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        if a in inter_set or b in inter_set or c in inter_set:
            if a in inter_set:
                nbrs[a].add(b); nbrs[a].add(c)
            if b in inter_set:
                nbrs[b].add(c); nbrs[b].add(a)
            if c in inter_set:
                nbrs[c].add(a); nbrs[c].add(b)
    h_bnd = {v: float(surface_offset(surf, Vd[v])) for v in bnd_set}
    n_i = len(inter)
    try:
        from scipy import sparse
        from scipy.sparse.linalg import spsolve
        A = sparse.lil_matrix((n_i, n_i), dtype=np.float64)
        rhs = np.zeros(n_i, dtype=np.float64)
        for v in inter:
            row = idx_map[v]
            nb = nbrs.get(v)
            if not nb:
                A[row, row] = 1.0
                rhs[row] = float(surface_offset(surf, Vd[v]))
                continue
            A[row, row] = float(len(nb))
            for w in nb:
                if w in idx_map:
                    A[row, idx_map[w]] -= 1.0
                else:
                    rhs[row] += h_bnd.get(w, float(surface_offset(surf, Vd[w])))
        sol = spsolve(A.tocsr(), rhs)
        if np.all(np.isfinite(sol)):
            return {v: float(sol[idx_map[v]]) for v in inter}
    except Exception:
        pass
    # Safe iterative fallback if sparse solve fails or is singular.
    h = {v: float(surface_offset(surf, Vd[v])) for v in inter}
    h.update(h_bnd)
    for _ in range(40):
        nxt = {}
        for v in inter:
            nb = nbrs.get(v)
            if nb:
                nxt[v] = sum(h.get(w, float(surface_offset(surf, Vd[w]))) for w in nb) / float(len(nb))
        h.update(nxt)
    return {v: float(h[v]) for v in inter}


def _smooth_patch_offsets(Vd, Fd, movable_ids, fixed_ids, surf, n_passes=6, omega=0.50):
    """Harmonic relaxation of signed normal offsets above surf (preserves curvature)."""
    mov = sorted(int(v) for v in movable_ids if 0 <= int(v) < len(Vd))
    if not mov:
        return
    mov_set = set(mov)
    nbrs = defaultdict(set)
    for tri in Fd:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        if a in mov_set or b in mov_set or c in mov_set:
            if a in mov_set:
                nbrs[a].add(b); nbrs[a].add(c)
            if b in mov_set:
                nbrs[b].add(c); nbrs[b].add(a)
            if c in mov_set:
                nbrs[c].add(a); nbrs[c].add(b)
    all_vs = set(mov)
    for v in mov:
        all_vs.update(nbrs[v])
    h = {v: float(surface_offset(surf, Vd[v])) for v in all_vs}
    h_init = {v: h[v] for v in mov}
    fixed_set = set(int(v) for v in fixed_ids)
    n_vec = surf["n"]
    for _ in range(int(n_passes)):
        updates = {}
        for v in mov:
            if v in fixed_set:
                continue
            nb = nbrs.get(v)
            if not nb:
                continue
            avg = sum(h[w] for w in nb) / float(len(nb))
            updates[v] = (1.0 - float(omega)) * h[v] + float(omega) * avg
        if not updates:
            break
        h.update(updates)
    for v in mov:
        if v not in fixed_set:
            dh = h[v] - h_init[v]
            if abs(dh) > 1e-12:
                Vd[v] = Vd[v] + dh * n_vec


def _clamp_bulge(Vw, new_vertex_ids, surfaces, max_bulge_mm):
    """Step 8: no new vertex stands outside any fitted surface by > max_bulge_mm."""
    new_ids = [int(i) for i in new_vertex_ids if 0 <= int(i) < len(Vw)]
    if not new_ids:
        return 0.0, 0.0, 0.0
    bulge_before = 0.0
    for vid in new_ids:
        p = Vw[vid]
        for s in surfaces:
            off = surface_offset(s, p)
            if off > bulge_before:
                bulge_before = off
    # Move back along each surface normal where needed.
    for vid in new_ids:
        p = Vw[vid].copy()
        for _ in range(4):
            moved = False
            for s in surfaces:
                off = surface_offset(s, p)
                if off > max_bulge_mm + 1e-12:
                    p = p - (off - max_bulge_mm) * s["n"]
                    moved = True
            if not moved:
                break
        Vw[vid] = p
    bulge_after = 0.0
    dip = 0.0
    for vid in new_ids:
        p = Vw[vid]
        offs = [surface_offset(s, p) for s in surfaces]
        for off in offs:
            if off > bulge_after:
                bulge_after = off
        # own surface is the closest fitted surface (smallest absolute offset)
        own = min(offs, key=lambda x: abs(x))
        if own < 0 and -own > dip:
            dip = -own
    return float(bulge_before), float(bulge_after), float(dip)


def _patch_envelope(Vw, loop, span):
    rim_pts = Vw[np.asarray(loop, dtype=np.int64)]
    rim_center = rim_pts.mean(axis=0)
    rim_radius = float(np.max(np.linalg.norm(rim_pts - rim_center, axis=1)))
    env_limit = rim_radius + max(3.0, 0.35 * span)
    return rim_center, env_limit


FALLBACK_ELIGIBLE_REASONS = frozenset({
    "surfaces-unclear",
    "edge-entry-unclear",
    "edge-surface-too-noisy",
    "edge-not-found",
    "edge-does-not-continue",
    "edge-split-unclear",
    "non-manifold-patch-edge",
    "patch-out-of-bounds",
})


def _patch_fold_and_edge_stats(V, Fd, patch_faces, outline=None, include_outline=False):
    """Return (fold120_count, max_edge_mm) for patch_faces.

    By default only counts interior patch-to-patch dihedral folds (>120 deg) so
    a legitimate sharp clay rim/chord crease between two orthogonal walls is never
    misclassified as a self-folded patch.  Set include_outline=True to also check
    edges shared along `outline` with adjacent faces in Fd.
    """
    pf_set = set(int(fi) for fi in patch_faces if 0 <= int(fi) < len(Fd))
    if not pf_set:
        return 0, 0.0
    outline_edges = set()
    if outline is not None:
        _out = [int(v) for v in outline]
        _m = len(_out)
        for _i in range(_m):
            _u, _v = _out[_i], _out[(_i + 1) % _m]
            outline_edges.add((_u, _v) if _u < _v else (_v, _u))
    p_ef = defaultdict(list)
    rim_edges = set()
    max_edge = 0.0
    for fi in pf_set:
        a, b, c = int(Fd[fi, 0]), int(Fd[fi, 1]), int(Fd[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            ln = float(np.linalg.norm(V[v] - V[u]))
            if ln > max_edge:
                max_edge = ln
            ek = (u, v) if u < v else (v, u)
            p_ef[ek].append(fi)
            if ek in outline_edges:
                rim_edges.add(ek)
    if include_outline and rim_edges:
        for fi_o in range(len(Fd)):
            if fi_o in pf_set:
                continue
            a, b, c = int(Fd[fi_o, 0]), int(Fd[fi_o, 1]), int(Fd[fi_o, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                ek = (u, v) if u < v else (v, u)
                if ek in rim_edges:
                    p_ef[ek].append(fi_o)

    def _tri_area_and_unit_n(fi_p):
        a, b, c = Fd[fi_p]
        cr = np.cross(V[b] - V[a], V[c] - V[a])
        ln = float(np.linalg.norm(cr))
        if ln <= 1e-15:
            return 0.0, None
        return 0.5 * ln, cr / ln

    fold120 = 0
    cos120 = -0.5
    for ek, fl in p_ef.items():
        if not include_outline and ek in rim_edges:
            continue
        if len(fl) != 2:
            continue
        a1, n1 = _tri_area_and_unit_n(fl[0])
        a2, n2 = _tri_area_and_unit_n(fl[1])
        if n1 is None or n2 is None or a1 < 0.05 or a2 < 0.05:
            continue
        if float(np.dot(n1, n2)) < cos120:
            fold120 += 1
    return fold120, max_edge


def _part_patch_is_degenerate(
    V_cand,
    Fd,
    part_faces,
    part_outline,
    targets,
    rim_med_edge,
    part_span,
    surf=None,
    max_fold120=5,
    max_bulge_pre=2.0,
    max_dip_pre=1.5,
):
    """Return True if a faired part patch shows sideways blowout, stretched edges, folds, or extreme dip/bulge."""
    if not part_faces or not part_outline:
        return False
    out_arr = np.asarray([int(v) for v in part_outline if 0 <= int(v) < len(V_cand)], dtype=np.int64)
    if len(out_arr) < 3:
        return False
    # 1) Tangential / bbox overshoot guard
    pad = max(2.0, 0.30 * float(part_span))
    bmin = V_cand[out_arr].min(axis=0) - pad
    bmax = V_cand[out_arr].max(axis=0) + pad
    tgt_list = [int(v) for v in (targets or []) if 0 <= int(v) < len(V_cand)]
    if tgt_list:
        pts_t = V_cand[np.asarray(tgt_list, dtype=np.int64)]
        if bool(np.any(pts_t < bmin)) or bool(np.any(pts_t > bmax)):
            return True
    # 2) Stretched blowout edges & 3) Severe self-folding (>120 deg)
    fold120, max_edge = _patch_fold_and_edge_stats(V_cand, Fd, part_faces, part_outline)
    edge_limit = max(3.5, 4.5 * float(rim_med_edge), 0.35 * float(part_span))
    if max_edge > edge_limit:
        return True
    if fold120 > int(max_fold120):
        return True
    # 4) Extreme normal overshoot / inward dip relative to harmonic rim extension
    if surf is not None and tgt_list:
        H_bnd = _harmonic_boundary_offsets(
            V_cand, Fd, set(tgt_list), set(int(v) for v in part_outline), surf
        )
        for vid in tgt_list:
            if vid not in H_bnd:
                continue
            rel = float(surface_offset(surf, V_cand[vid])) - H_bnd[vid]
            if rel > float(max_bulge_pre) or rel < -float(max_dip_pre):
                return True
    return False


def _check_manifold_and_unique(F):
    """Return True iff F has no non-manifold edges, no duplicate directed edges, and no duplicate triangles."""
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    edge_counts = defaultdict(int)
    directed_counts = defaultdict(int)
    tri_keys = set()
    for tri in F:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        tk = (a, b, c)
        stk = tuple(sorted(tk))
        if stk in tri_keys:
            return False
        tri_keys.add(stk)
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] += 1
            if edge_counts[key] > 2:
                return False
            directed_counts[(u, v)] += 1
            if directed_counts[(u, v)] > 1:
                return False
    return True


def _smooth_thin_fin_fill(V_in, F_in, loop, new_v_list, new_f_list, n_orig, span):
    """Gentle Laplacian fairing + >55 deg fold unfolding on interior thin-fin patch vertices."""
    loop_set = set(int(v) for v in loop)
    movable = sorted(
        int(v) for v in new_v_list
        if int(v) >= int(n_orig) and 0 <= int(v) < len(V_in) and int(v) not in loop_set
    )
    if not movable:
        return V_in
    V_s = V_in.copy()
    movable_set = set(movable)
    patch_f_set = set(int(fi) for fi in new_f_list if 0 <= int(fi) < len(F_in))
    p_nbrs = defaultdict(set)
    p_ef = defaultdict(list)
    rim_edges_set = set()
    for fi_p in patch_f_set:
        a, b, c = int(F_in[fi_p, 0]), int(F_in[fi_p, 1]), int(F_in[fi_p, 2])
        for vp, o1, o2 in ((a, b, c), (b, c, a), (c, a, b)):
            if vp in movable_set:
                p_nbrs[vp].add(o1)
                p_nbrs[vp].add(o2)
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            p_ef[ek].append(fi_p)
            if u in loop_set and v in loop_set:
                rim_edges_set.add(ek)
    if rim_edges_set:
        for fi_o in range(len(F_in)):
            if fi_o in patch_f_set:
                continue
            a, b, c = int(F_in[fi_o, 0]), int(F_in[fi_o, 1]), int(F_in[fi_o, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                ek = (u, v) if u < v else (v, u)
                if ek in rim_edges_set:
                    p_ef[ek].append(fi_o)

    for _ in range(3):
        updates = []
        for vp in movable:
            nb = p_nbrs.get(vp)
            if nb:
                avg = V_s[np.asarray(sorted(nb), dtype=np.int64)].mean(axis=0)
                updates.append((vp, 0.55 * V_s[vp] + 0.45 * avg))
        for vp, pos in updates:
            V_s[vp] = pos

    cos55 = math.cos(math.radians(55.0))

    def _tri_n(fi_p):
        a, b, c = F_in[fi_p]
        cr = np.cross(V_s[b] - V_s[a], V_s[c] - V_s[a])
        ln = float(np.linalg.norm(cr))
        return cr / ln if ln > 1e-15 else np.zeros(3, dtype=np.float64)

    for _ in range(6):
        folded = set()
        for (u, v), fl in p_ef.items():
            if len(fl) != 2:
                continue
            if float(np.dot(_tri_n(fl[0]), _tri_n(fl[1]))) < cos55:
                if u in movable_set:
                    folded.add(u)
                if v in movable_set:
                    folded.add(v)
                if (u, v) in rim_edges_set:
                    for fi_r in fl:
                        if fi_r in patch_f_set:
                            for wr in F_in[fi_r]:
                                wr = int(wr)
                                if wr in movable_set:
                                    folded.add(wr)
        if not folded:
            break
        updates = []
        for vp in sorted(folded):
            nb = p_nbrs.get(vp)
            if nb:
                avg = V_s[np.asarray(sorted(nb), dtype=np.int64)].mean(axis=0)
                updates.append((vp, 0.50 * V_s[vp] + 0.50 * avg))
        for vp, pos in updates:
            V_s[vp] = pos
    try:
        _check_patch_envelope(V_s, loop, new_v_list, span)
    except Exception:
        return V_in
    return V_s


def _attempt_open_hole_fallback(
    Vd_base,
    Fd_base,
    face_origin_base,
    inferred_base,
    loop,
    span,
    n_orig,
    surfaces=None,
    prefer_c0=False,
):
    """Try CGAL Liepa fill for a refused open hole (C0 directly when prefer_c0 is set).

    When trying continuity=1 with `surfaces`, reject fills that overshoot the rim
    along any surface normal beyond max(0.5, 0.03 * span) and fall back to C0.
    Returns (V2, F2, face_origin_out, inferred_out, new_v, new_f, used_continuity)
    on success, or None if all attempts fail envelope/manifold/duplicate checks.
    """
    cont_order = (0,) if prefer_c0 else (1, 0)
    loop_arr = np.asarray(loop, dtype=np.int64)
    overshoot_tol = max(0.5, 0.03 * float(span))
    for cont in cont_order:
        try:
            V2, F2, new_v, new_f = cg.fill_hole(
                Vd_base.copy(), Fd_base.copy(), loop, continuity=cont
            )
            new_v_list = [int(x) for x in new_v]
            new_f_list = [int(x) for x in new_f]
            _check_patch_envelope(V2, loop, new_v_list, span)
            if cont == 1 and surfaces and new_v_list and len(loop_arr):
                new_arr = np.asarray(
                    [vid for vid in new_v_list if 0 <= vid < len(V2)], dtype=np.int64
                )
                if len(new_arr):
                    overshot = False
                    for surf in surfaces:
                        n_raw = surf.get("normal") if isinstance(surf, dict) else None
                        if n_raw is None:
                            continue
                        n_vec = np.asarray(n_raw, dtype=np.float64).reshape(-1)
                        n_len = float(np.linalg.norm(n_vec))
                        if n_vec.shape != (3,) or not np.isfinite(n_len) or n_len < 1e-9:
                            continue
                        n_unit = n_vec / n_len
                        rim_proj = V2[loop_arr] @ n_unit
                        new_proj = V2[new_arr] @ n_unit
                        if (
                            float(new_proj.max()) > float(rim_proj.max()) + overshoot_tol
                            or float(new_proj.min()) < float(rim_proj.min()) - overshoot_tol
                        ):
                            overshot = True
                            break
                    if overshot:
                        continue
            if not _check_manifold_and_unique(F2):
                continue
            fo_out = face_origin_base.copy()
            if len(F2) > len(fo_out):
                fo_out = np.concatenate([fo_out, np.ones(len(F2) - len(fo_out), dtype=np.uint8)])
            elif len(F2) < len(fo_out):
                fo_out = fo_out[: len(F2)]
            inf_out = set(int(x) for x in inferred_base if int(x) < len(V2))
            for vid in new_v_list:
                if vid >= n_orig and vid < len(V2):
                    inf_out.add(vid)
            return V2, F2, fo_out, inf_out, new_v_list, new_f_list, cont
        except Exception:
            continue
    return None


def _check_patch_envelope(Vw, loop, new_vertex_ids, span):
    """Step 8 envelope guard: new patch vertices must stay near the rim."""
    rim_center, env_limit = _patch_envelope(Vw, loop, span)
    for vid in new_vertex_ids:
        vid = int(vid)
        if 0 <= vid < len(Vw):
            if float(np.linalg.norm(Vw[vid] - rim_center)) > env_limit:
                raise RuntimeError("patch-out-of-bounds")


def _trim_faces_near_rim(Vmm, Fw, face_origin, loop, rim_trim_mm, orig_n):
    """Step 3: remove kept faces with any vertex within rim_trim_mm along the surface."""
    if rim_trim_mm <= 0 or len(loop) == 0:
        return Fw, face_origin, np.zeros(len(Fw), dtype=bool), {"faces": 0, "vertices": 0, "area_mm2": 0.0}
    # Mesh graph shortest paths from rim vertices (restricted to existing faces).
    adj = defaultdict(list)
    for fi, tri in enumerate(Fw):
        for u, v in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
            L = float(np.linalg.norm(Vmm[u] - Vmm[v]))
            adj[u].append((v, L))
            adj[v].append((u, L))
    import heapq
    dist = {}
    pq = []
    for v in loop:
        v = int(v)
        dist[v] = 0.0
        heapq.heappush(pq, (0.0, v))
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")) + 1e-15:
            continue
        if d > rim_trim_mm:
            continue
        for v, L in adj.get(u, ()):
            nd = d + L
            if nd <= rim_trim_mm and nd < dist.get(v, float("inf")) - 1e-12:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    near = set(dist.keys())
    trim_mask = np.zeros(len(Fw), dtype=bool)
    for fi, tri in enumerate(Fw):
        if any(int(x) in near for x in tri):
            trim_mask[fi] = True
    if not trim_mask.any():
        return Fw, face_origin, trim_mask, {"faces": 0, "vertices": 0, "area_mm2": 0.0}
    areas = dd.face_areas(Vmm, Fw)
    area = float(areas[trim_mask].sum())
    trimmed_faces = Fw[trim_mask]
    verts = set(int(x) for x in trimmed_faces.ravel())
    kept = ~trim_mask
    Fnew = Fw[kept]
    used_after = set(int(x) for x in Fnew.ravel()) if len(Fnew) else set()
    removed_verts = len(verts - used_after)
    stats = {"faces": int(trim_mask.sum()), "vertices": int(removed_verts), "area_mm2": area}
    return Fnew, face_origin[kept], trim_mask, stats


def repair_mesh(
    V,
    F,
    *,
    mm_per_unit,
    cfg=None,
    visibility_result=None,
    existing_n_views=None,
    colmap_sparse=None,
    masks_dir=None,
    colmap_mm_per_unit=None,
    sidecar_mm_per_unit=None,
    input_path=None,
    magenta_face_mask=None,
    dark_rubber_face_mask=None,
):
    """Run the whole patch algorithm on one mesh.  Returns a result dict."""
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    n_orig = len(V)
    merged_cfg = dict(DEFAULTS)
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            if v is not None and k in merged_cfg:
                merged_cfg[k] = v
    cfg = merged_cfg
    scale = float(mm_per_unit)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("mm_per_unit must be finite and positive")
    req_mode = str(cfg.get("seed_mode", "auto")).strip().lower()
    if req_mode not in ("auto", "texture_magenta", "visibility", "geometry"):
        raise ValueError("invalid seed_mode: %s" % req_mode)
    if req_mode == "texture_magenta" and magenta_face_mask is None:
        raise ValueError("seed_mode=texture_magenta requires magenta_face_mask")
    use_magenta = (
        req_mode == "texture_magenta"
        or (req_mode == "auto" and magenta_face_mask is not None)
    )
    req_geometry = req_mode == "geometry"
    Vmm = V * scale
    n_faces_in = len(F)
    sherd_bbox_diag = float(np.linalg.norm(Vmm.max(axis=0) - Vmm.min(axis=0))) if len(Vmm) else 0.0

    # ---- Step 1: winding consistency ------------------------------------------------
    import trimesh
    tm = trimesh.Trimesh(vertices=V, faces=F, process=False)
    try:
        winding_ok = bool(tm.is_winding_consistent)
    except Exception:
        winding_ok = False

    record = {
        "input": str(input_path) if input_path is not None else None,
        "mm_per_unit": float(scale),
        "mm_per_unit_source": "cli",
        "git_commit": _git_commit(),
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": "liepa2003-multisurface",
        "defects": [],
    }

    loops_orig = find_boundary_loops(F)
    # An edge shared by more than two faces is non-manifold and cannot be filled.
    _edge_faces_nm = defaultdict(int)
    for tri_nm in F:
        a_nm, b_nm, c_nm = int(tri_nm[0]), int(tri_nm[1]), int(tri_nm[2])
        for u_nm, v_nm in ((a_nm, b_nm), (b_nm, c_nm), (c_nm, a_nm)):
            key_nm = (u_nm, v_nm) if u_nm < v_nm else (v_nm, u_nm)
            _edge_faces_nm[key_nm] += 1
    nonmanifold_edge = any(cnt_nm > 2 for cnt_nm in _edge_faces_nm.values())
    if nonmanifold_edge:
        defects = []
        for k, loop in enumerate(loops_orig):
            center = Vmm[np.asarray(loop, dtype=np.int64)].mean(axis=0) if len(loop) else np.zeros(3)
            defects.append(_base_defect_record(
                k, "hole", center, loop, Vmm, len(loop), "failed: non-manifold-edge",
                failed=True, reason="non-manifold-edge"
            ))
        record["defects"] = defects
        record.update({
            "n_vertices_in": int(n_orig),
            "n_faces_in": int(n_faces_in),
            "n_vertices_out": int(n_orig),
            "n_faces_out": int(n_faces_in),
            "failed_defects": len(defects),
            "removed_faces_total": 0,
            "removed_vertices_total": 0,
        })
        return {
            "V": V.copy(),
            "F": F.copy(),
            "vertex_attrs": {
                "origin": np.zeros(n_orig, dtype=np.uint8),
                "inferred_edge": np.zeros(n_orig, dtype=np.uint8),
            },
            "face_attrs": {"origin": np.zeros(len(F), dtype=np.uint8)},
            "record": record,
            "rows": [_defect_row(record["input"], d) for d in defects],
            "failed": len(defects) > 0,
        }
    if not winding_ok:
        defects = []
        for k, loop in enumerate(loops_orig):
            Vloop = Vmm[np.asarray(loop, dtype=np.int64)]
            center = Vloop.mean(axis=0) if len(loop) else np.zeros(3)
            defects.append(_base_defect_record(
                k, "hole", center, loop, Vmm, 0, "failed: inconsistent-winding",
                failed=True, reason="inconsistent-winding"
            ))
        record["defects"] = defects
        record.update({
            "n_vertices_in": int(n_orig),
            "n_faces_in": int(n_faces_in),
            "n_vertices_out": int(n_orig),
            "n_faces_out": int(n_faces_in),
            "failed_defects": len(defects),
            "removed_faces_total": 0,
            "removed_vertices_total": 0,
        })
        return {
            "V": V.copy(),
            "F": F.copy(),
            "vertex_attrs": {
                "origin": np.zeros(n_orig, dtype=np.uint8),
                "inferred_edge": np.zeros(n_orig, dtype=np.uint8),
            },
            "face_attrs": {"origin": np.zeros(len(F), dtype=np.uint8)},
            "record": record,
            "rows": [_defect_row(record["input"], d) for d in defects],
            "failed": len(defects) > 0,
        }

    # ---- Visibility (2a) -------------------------------------------------------------
    vis = None if (use_magenta or req_geometry) else visibility_result
    if not use_magenta and not req_geometry:
        if vis is None and existing_n_views is not None:
            vis = dd.compute_visibility(V=V, F=F, existing_n_views=existing_n_views)
        if vis is None and (colmap_sparse and masks_dir):
            vis = dd.compute_visibility(
                V=V, F=F, colmap_sparse=colmap_sparse, masks_dir=masks_dir,
                mm_per_unit=scale, colmap_mm_per_unit=colmap_mm_per_unit,
                sidecar_mm_per_unit=sidecar_mm_per_unit,
                visibility_max_incidence_deg=cfg["visibility_max_incidence_deg"],
                visibility_max_views=cfg["visibility_max_views"],
                min_observed_views=cfg["min_observed_views"],
            )
    n_views = None
    out_of_mask = None
    has_oom = False
    if vis is not None:
        n_views = vis.get("n_views")
        out_of_mask = vis.get("out_of_mask_frac")
        has_oom = bool(vis.get("has_out_of_mask", out_of_mask is not None and n_views is not None))
        record["visibility_source"] = vis.get("source")
        record["visibility_median_n_views"] = vis.get("median_n_views")
        if vis.get("colmap_mm_per_unit") is not None:
            record["colmap_mm_per_unit"] = vis.get("colmap_mm_per_unit")
            record["colmap_mm_per_unit_source"] = vis.get("colmap_mm_per_unit_source")
    if req_geometry:
        n_views = None
        out_of_mask = None
        has_oom = False
    if use_magenta:
        effective_mode = "texture_magenta"
    elif req_geometry or (req_mode == "auto" and vis is None and n_views is None):
        effective_mode = "geometry"
    else:
        effective_mode = "visibility"
    record["seed_mode"] = effective_mode

    # ---- Step 2: stubs and closed patches --------------------------------------------
    normals_in = dd.compute_vertex_normals(Vmm, F)
    fold_in = dd.compute_vertex_fold_deg(Vmm, F)
    annulus_cache = {}
    if effective_mode == "texture_magenta":
        stub_res = {
            "face_mask": np.zeros(len(F), dtype=bool),
            "vertices_mask": np.zeros(n_orig, dtype=bool),
            "stubs": [],
            "mode": "texture_magenta",
        }
        closed_res = dd.detect_magenta_seeded_patches(
            Vmm, F, magenta_face_mask,
            vertex_normals=normals_in,
            vertex_fold_deg=fold_in,
            cluster_radius_mm=float(cfg["magenta_cluster_radius_mm"]),
            min_seed_faces=int(cfg["magenta_min_seed_faces"]),
            min_seed_faces_no_ref=int(cfg["magenta_min_seed_faces_no_ref"]),
            min_seed_span_mm=float(cfg["magenta_min_seed_span_mm"]),
            max_seed_span_mm=float(cfg["magenta_max_seed_span_mm"]),
            max_seed_elong=float(cfg["magenta_max_seed_elong"]),
            max_seed_elong_bump=float(cfg["magenta_max_seed_elong_bump"]),
            elong_bump_min_height_mm=float(cfg["magenta_elong_bump_min_height_mm"]),
            min_bump_height_mm=float(cfg["magenta_min_bump_height_mm"]),
            skirt_max_dist_mm=float(cfg["magenta_skirt_max_dist_mm"]),
            skirt_min_height_mm=float(cfg["magenta_skirt_min_height_mm"]),
            skirt_max_fold_deg=float(cfg["magenta_skirt_max_fold_deg"]),
            max_area_frac=float(cfg["stub_max_area_frac"]),
            max_hole_perimeter_mm=float(cfg["max_hole_perimeter_mm"]),
            large_span_mm=float(cfg["large_span_mm"]),
        )
        record["skipped_magenta_seeds"] = closed_res["skipped"]
    else:
        stub_res = dd.detect_stubs(
            Vmm, F,
            vertex_normals=normals_in,
            vertex_fold_deg=fold_in,
            n_views=n_views,
            out_of_mask_frac=out_of_mask,
            has_out_of_mask=has_oom,
            mm_per_unit=scale,
            visibility_out_of_mask_frac=cfg["visibility_out_of_mask_frac"],
            stub_concave_dihedral_deg=cfg["stub_concave_dihedral_deg"],
            stub_min_height_mm=cfg["stub_min_height_mm"],
            stub_min_vertices=cfg["stub_min_vertices"],
            stub_max_area_frac=cfg["stub_max_area_frac"],
            stub_collar_mm=cfg["stub_collar_mm"],
            large_span_mm=cfg["large_span_mm"],
            max_hole_perimeter_mm=cfg["max_hole_perimeter_mm"],
            annulus_cache=annulus_cache,
        )
        closed_res = dd.detect_closed_patches(
            Vmm, F,
            vertex_normals=normals_in,
            vertex_fold_deg=fold_in,
            n_views=n_views,
            stub_face_mask=np.asarray(stub_res["face_mask"], dtype=bool),
            min_observed_views=cfg["min_observed_views"],
            closed_patch_min_vertices=cfg["closed_patch_min_vertices"],
            closed_patch_max_area_frac=cfg["closed_patch_max_area_frac"],
            closed_patch_min_dev_mm=cfg["closed_patch_min_dev_mm"],
            closed_patch_rms_mult=cfg["closed_patch_rms_mult"],
            closed_patch_min_rms_mm=cfg["closed_patch_min_rms_mm"],
            smoothness_radius_mm=cfg["smoothness_radius_mm"],
            stub_min_height_mm=cfg["stub_min_height_mm"],
            large_span_mm=cfg["large_span_mm"],
            max_hole_perimeter_mm=float(cfg["max_hole_perimeter_mm"]),
            annulus_cache=annulus_cache,
        )
    stub_face_mask = np.asarray(stub_res["face_mask"], dtype=bool)
    closed_face_mask = np.asarray(closed_res["face_mask"], dtype=bool)
    dark_rub_mask_in = (
        np.asarray(dark_rubber_face_mask, dtype=bool).reshape(-1)
        if dark_rubber_face_mask is not None else None
    )
    if (
        bool(cfg.get("trim_dark_rubber_protrusions", False))
        and dark_rub_mask_in is not None
        and len(dark_rub_mask_in) == len(F)
        and bool(dark_rub_mask_in.any())
    ):
        dark_res = dd.detect_dark_rubber_protrusions(
            Vmm, F, dark_rub_mask_in,
            exclude_face_mask=(stub_face_mask | closed_face_mask),
            vertex_normals=normals_in,
            vertex_fold_deg=fold_in,
            max_hole_perimeter_mm=float(cfg["max_hole_perimeter_mm"]),
            large_span_mm=float(cfg["large_span_mm"]),
        )
        if dark_res["patches"]:
            merged_patches = list(closed_res.get("patches", [])) + list(dark_res["patches"])
            for _k, _rec in enumerate(merged_patches):
                _rec["id"] = _k
            closed_res = dict(closed_res)
            closed_res["patches"] = merged_patches
            closed_face_mask = closed_face_mask | np.asarray(dark_res["face_mask"], dtype=bool)
            closed_res["face_mask"] = closed_face_mask
        if dark_res["skipped"]:
            record["skipped_dark_rubber"] = dark_res["skipped"]
    thin_fin_res = {
        "face_mask": np.zeros(len(F), dtype=bool),
        "vertices_mask": np.zeros(n_orig, dtype=bool),
        "fins": [],
        "skipped": [],
    }
    if bool(cfg.get("trim_thin_fins", False)):
        thin_fin_res = dd.detect_thin_fins(
            Vmm, F,
            exclude_face_mask=(stub_face_mask | closed_face_mask),
            min_edge_mm=float(cfg["thin_fin_min_edge_mm"]),
            edge_mult=float(cfg["thin_fin_edge_mult"]),
            grow_edge_mm=float(cfg["thin_fin_grow_edge_mm"]),
            grow_edge_mult=float(cfg["thin_fin_grow_edge_mult"]),
            fold_deg=float(cfg["thin_fin_fold_deg"]),
            min_faces=int(cfg["thin_fin_min_faces"]),
            min_area_mm2=float(cfg["thin_fin_min_area_mm2"]),
            max_min_ndot=float(cfg["thin_fin_max_min_ndot"]),
            max_thickness_mm=float(cfg["thin_fin_max_thickness_mm"]),
            min_aspect=float(cfg["thin_fin_min_aspect"]),
            max_area_frac=float(cfg["stub_max_area_frac"]),
            max_hole_perimeter_mm=float(cfg["max_hole_perimeter_mm"]),
            large_span_mm=float(cfg["large_span_mm"]),
            skirt_fold_deg=float(cfg["thin_fin_skirt_fold_deg"]),
            skirt_edge_mm=float(cfg["thin_fin_skirt_edge_mm"]),
            skirt_max_dist_mm=float(cfg["thin_fin_skirt_max_dist_mm"]),
            collar_rings=int(cfg["thin_fin_collar_rings"]),
            max_perimeter_mm=float(cfg["thin_fin_max_perimeter_mm"]),
        )
        if thin_fin_res["skipped"]:
            record["skipped_thin_fins"] = thin_fin_res["skipped"]
    thin_fin_face_mask = np.asarray(thin_fin_res["face_mask"], dtype=bool)
    long_bar_face_mask = np.zeros(len(F), dtype=bool)
    for rec in closed_res.get("patches", []):
        if rec.get("seed") == "texture_magenta_long_bar_rescue":
            f_arr = np.asarray(rec.get("face_indices", []), dtype=np.int64)
            if len(f_arr):
                long_bar_face_mask[f_arr] = True
    orig_open_verts = set()
    for _olp in find_boundary_loops(F):
        if len(_olp) >= 3:
            orig_open_verts.update(int(v) for v in _olp)
    removed_mask = stub_face_mask | closed_face_mask | thin_fin_face_mask
    # Never carve an unfillable outline gash: drop any removed connected component
    # whose own boundary perimeter exceeds the configured hole limit, AND any
    # removed component(s) whose union with a pre-existing open hole produces a
    # resulting boundary loop longer than that limit (e.g. A01 sherd_06).
    # Closed long-bar clamp rescues not touching a pre-existing open hole may
    # use long_bar_max_perimeter_mm (capped at 1.5x max_hole_perimeter_mm).
    fin_perim_cap = max(float(cfg["max_hole_perimeter_mm"]), float(cfg["thin_fin_max_perimeter_mm"]))
    long_bar_perim_cap = max(
        float(cfg["max_hole_perimeter_mm"]),
        min(float(cfg["long_bar_max_perimeter_mm"]), 1.5 * float(cfg["max_hole_perimeter_mm"])),
    )
    # Build active source-patch list so over-perimeter merged unions peel the
    # single lowest-priority patch (e.g. a sprawling low skirt bridging two sharp
    # protrusions like D01 sherd_03) instead of dropping every patch together.
    active_sources = []
    for _src_list, _src_kind in (
        (stub_res.get("stubs", []), "stub"),
        (closed_res.get("patches", []), "closed-patch"),
        (thin_fin_res.get("fins", []), "thin-fin"),
    ):
        for _rec in _src_list:
            _fset = set(int(fi) for fi in _rec.get("face_indices", []))
            if not _fset:
                continue
            _wdev = float(_rec.get("worst_deviation_mm", 0.0) or 0.0)
            active_sources.append({
                "faces": _fset,
                "active": True,
                "priority": (1 if _wdev >= 1.2 else 0, -len(_fset), _wdev),
            })

    def _rebuild_removed_mask():
        new_m = np.zeros(len(F), dtype=bool)
        for _s in active_sources:
            if _s["active"] and _s["faces"]:
                new_m[np.fromiter(_s["faces"], dtype=np.int64)] = True
        return new_m

    def _peel_one_or_drop(target_faces):
        t_set = set(int(fi) for fi in target_faces)
        hit = [s for s in active_sources if s["active"] and s["faces"].intersection(t_set)]
        if len(hit) >= 2:
            victim = min(hit, key=lambda s: s["priority"])
            victim["active"] = False
            return _rebuild_removed_mask()
        for s in hit:
            s["active"] = False
        new_m = removed_mask.copy()
        new_m[np.asarray(sorted(t_set), dtype=np.int64)] = False
        return new_m

    max_peel_iters = len(active_sources) + 16
    for _peel_iter in range(max_peel_iters):
        if not bool(removed_mask.any()):
            break
        changed = False
        for comp_faces in dd.connected_components_faces(removed_mask, F):
            if not comp_faces:
                continue
            has_fin = any(thin_fin_face_mask[int(fi)] for fi in comp_faces)
            has_long_bar = any(long_bar_face_mask[int(fi)] for fi in comp_faces)
            comp_verts = set(int(v) for v in F[np.asarray(comp_faces, dtype=np.int64)].ravel())
            touches_orig_open = bool(orig_open_verts and comp_verts.intersection(orig_open_verts))
            if has_fin:
                perim_limit = fin_perim_cap
            elif has_long_bar and not touches_orig_open:
                perim_limit = long_bar_perim_cap
            else:
                perim_limit = float(cfg["max_hole_perimeter_mm"])
            if dd._region_boundary_perimeter(Vmm, F, comp_faces) > perim_limit:
                removed_mask = _peel_one_or_drop(comp_faces)
                changed = True
                break
        if changed:
            continue
        rem_comps = dd.connected_components_faces(removed_mask, F)
        if not rem_comps:
            break
        comp_vert_sets = [
            set(int(v) for v in F[np.asarray(cf, dtype=np.int64)].ravel())
            for cf in rem_comps
        ]
        comp_has_fin = [any(thin_fin_face_mask[int(fi)] for fi in cf) for cf in rem_comps]
        comp_has_long_bar = [any(long_bar_face_mask[int(fi)] for fi in cf) for cf in rem_comps]
        for lp in find_boundary_loops(F[~removed_mask]):
            if len(lp) < 3:
                continue
            lp_set = set(int(v) for v in lp)
            touching = [ci for ci, vs in enumerate(comp_vert_sets) if vs.intersection(lp_set)]
            if not touching:
                continue
            touches_orig_open = bool(orig_open_verts and lp_set.intersection(orig_open_verts))
            if any(comp_has_fin[ci] for ci in touching):
                lim = fin_perim_cap
            elif any(comp_has_long_bar[ci] for ci in touching) and not touches_orig_open:
                lim = long_bar_perim_cap
            else:
                lim = float(cfg["max_hole_perimeter_mm"])
            if loop_perimeter(Vmm, lp) > lim:
                union_faces = []
                for ci in touching:
                    union_faces.extend(rem_comps[ci])
                removed_mask = _peel_one_or_drop(union_faces)
                changed = True
                break
        if not changed:
            break
    removed_face_count = int(removed_mask.sum())

    # Removed components for kind/stat attribution, restricted to surviving faces.
    removed_components = []
    for source_key, kind in (("stubs", "stub"), ("patches", "closed-patch"), ("fins", "thin-fin")):
        if kind == "stub":
            source = stub_res
        elif kind == "closed-patch":
            source = closed_res
        else:
            source = thin_fin_res
        for rec in source.get(source_key, []):
            surviving = sorted(int(x) for x in rec["face_indices"] if removed_mask[int(x)])
            if not surviving:
                continue
            stats = dict(rec)
            if len(surviving) != len(rec["face_indices"]):
                stats["face_indices"] = surviving
                stats["n_faces_removed"] = len(surviving)
                verts_s = set(
                    int(v) for v in F[np.asarray(surviving, dtype=np.int64)].ravel()
                )
                stats["vertices"] = verts_s
                stats["n_vertices_removed"] = len(verts_s)
                stats["removed_area_mm2"] = float(
                    dd.face_areas(Vmm, F[np.asarray(surviving, dtype=np.int64)]).sum()
                )
            removed_components.append({
                "kind": kind,
                "faces": set(surviving),
                "vertices": set(int(x) for x in stats.get("vertices", rec.get("vertices", []))),
                "stats": stats,
            })

    keep_mask = ~removed_mask
    Fw = F[keep_mask].copy()
    Vw = Vmm.copy()
    # Face origin array: kept originals all 0 for now; new faces appended with 1.
    face_origin = np.zeros(len(Fw), dtype=np.uint8)
    inferred_flags = np.zeros(n_orig, dtype=np.uint8)  # grows with new vertices via dict
    inferred_set = set()
    # Original kept face indices (for association).
    kept_original_index = np.nonzero(keep_mask)[0]
    n_kept_original_faces = len(Fw)

    # Map each removed component to its kind; find connected removed components via
    # face adjacency so boundary loops can be attributed across split removed pieces.
    def _component_for_face(fi):
        for ci, rc in enumerate(removed_components):
            if fi in rc["faces"]:
                return ci
        return None

    # ---- Boundary loop defects -------------------------------------------------------
    loops = find_boundary_loops(Fw)
    # Associate each loop with removed components through its boundary edges.
    edge_to_face_keep = defaultdict(list)
    for fi, tri in enumerate(Fw):
        for u, v in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
            key = (u, v) if u < v else (v, u)
            edge_to_face_keep[key].append(fi)
    # Removed faces adjacency map for looking up edge ownership.
    removed_edge_faces = defaultdict(list)
    for fi in np.nonzero(removed_mask)[0]:
        fi = int(fi)
        tri = F[fi]
        for u, v in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
            key = (u, v) if u < v else (v, u)
            removed_edge_faces[key].append(fi)

    def _loop_components(loop):
        comp_ids = set()
        n = len(loop)
        for i in range(n):
            u, v = int(loop[i]), int(loop[(i + 1) % n])
            key = (u, v) if u < v else (v, u)
            for fi in removed_edge_faces.get(key, []):
                ci = _component_for_face(fi)
                if ci is not None:
                    comp_ids.add(ci)
        return comp_ids

    def _loop_removed_faces(loop_verts):
        visited = set()
        queue = []
        n = len(loop_verts)
        for i in range(n):
            u, v = int(loop_verts[i]), int(loop_verts[(i + 1) % n])
            key = (u, v) if u < v else (v, u)
            for fi in removed_edge_faces.get(key, []):
                if fi not in visited:
                    visited.add(fi)
                    queue.append(fi)
        while queue:
            fi = queue.pop()
            tri = F[fi]
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                for nfi in removed_edge_faces.get(key, []):
                    if nfi not in visited:
                        visited.add(nfi)
                        queue.append(nfi)
        return visited

    face_removed_any = removed_face_count > 0 or cfg["rim_trim_mm"] > 0
    defects = []
    defect_samples = []  # parallel to defects: working vertex ids for smoothness
    rows = []
    any_failed = False
    defect_id = 0

    # Track global trim removed stats for mesh totals and rolled-back carved faces.
    total_removed_faces = removed_face_count
    total_removed_vertices = 0
    restored_orig_faces = set()

    # Group boundary loops that share the exact same non-empty carved connected
    # component so a failure on one loop rolls back all sibling loops atomically
    # (prevents orphaned double-skin caps and non-manifold edges like D01 sherd_09).
    loop_groups = []
    _sig_to_group = {}
    for lp in loops:
        sig = frozenset(_loop_removed_faces(lp))
        if sig:
            if sig not in _sig_to_group:
                _sig_to_group[sig] = len(loop_groups)
                loop_groups.append((sig, [lp]))
            else:
                loop_groups[_sig_to_group[sig]][1].append(lp)
        else:
            loop_groups.append((sig, [lp]))

    loop_queue = []
    for _g_idx, (_g_sig, _g_loops) in enumerate(loop_groups):
        for _l_pos, _lp in enumerate(_g_loops):
            loop_queue.append((_g_idx, _g_sig, _l_pos == 0, _l_pos == len(_g_loops) - 1, len(_g_loops) > 1, _lp))

    active_group_snap = None
    active_group_idx = None
    skip_group_idx = None

    def _rollback_active_group():
        nonlocal Vw, Fw, face_origin, inferred_set, total_removed_faces, restored_orig_faces, any_failed, active_group_snap
        if active_group_snap is None:
            return
        snap = active_group_snap
        g_sig = snap["sig"]
        Vw = snap["Vw"].copy()
        Fw = snap["Fw"].copy()
        face_origin = snap["face_origin"].copy()
        inferred_set = set(snap["inferred_set"])
        total_removed_faces = snap["total_removed_faces"]
        restored_orig_faces = set(snap["restored_orig_faces"])
        # Restore ALL original faces from the group's carved component once.
        existing_tri_keys = {
            tuple(sorted((int(t[0]), int(t[1]), int(t[2]))))
            for t in Fw
        }
        restore_fids = sorted(
            fi for fi in g_sig
            if fi not in restored_orig_faces
            and tuple(sorted((int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])))) not in existing_tri_keys
        )
        if restore_fids:
            Fw = np.vstack([Fw, F[np.asarray(restore_fids, dtype=np.int64)]])
            face_origin = np.concatenate([
                face_origin,
                np.zeros(len(restore_fids), dtype=np.uint8),
            ])
            restored_orig_faces.update(restore_fids)
            total_removed_faces = max(0, total_removed_faces - len(restore_fids))
        # Convert any already-committed sibling defect records to rolled-back.
        for d_idx in range(snap["n_defects"], len(defects)):
            drec = defects[d_idx]
            if not drec.get("failed", False):
                drec["outcome"] = "failed: sibling-loop-rollback"
                drec["failed"] = True
                drec["reason"] = "sibling-loop-rollback"
                drec["area_added_mm2"] = 0.0
                drec["inferred_edge_length_mm"] = 0.0
                drec["bulge_before_mm"] = 0.0
                drec["bulge_after_mm"] = 0.0
                drec["dip_mm"] = 0.0
                drec["_new_vertices"] = []
                if d_idx < len(defect_samples):
                    defect_samples[d_idx]["new"] = []
            drec["rolled_back"] = True
            drec["n_faces_removed"] = 0
            drec["n_vertices_removed"] = 0
            drec["removed_area_mm2"] = 0.0
        any_failed = True
        active_group_snap = None

    # We process boundary loops; rim trim could alter loops, handled locally.
    pending_loops = list(loop_queue)
    processed_loops = []
    loop_attempts = 0
    while pending_loops:
        loop_attempts += 1
        if loop_attempts > len(loops) + 20:
            break
        g_idx, g_sig, g_first, g_last, is_multi_loop_group, loop = pending_loops.pop(0)
        if skip_group_idx is not None and g_idx == skip_group_idx:
            continue
        if is_multi_loop_group and g_first:
            active_group_idx = g_idx
            active_group_snap = {
                "sig": g_sig,
                "Vw": Vw.copy(),
                "Fw": Fw.copy(),
                "face_origin": face_origin.copy(),
                "inferred_set": set(inferred_set),
                "n_defects": len(defects),
                "total_removed_faces": total_removed_faces,
                "restored_orig_faces": set(restored_orig_faces),
            }
        # Stale/pinch loop guard: earlier defects may have filled or altered edges
        # of a loop recorded before processing.  Verify every consecutive edge is
        # still a single-incident boundary edge of the current Fw.
        if len(loop) >= 2:
            edge_cnt_fw = defaultdict(int)
            for tri_chk in Fw:
                a_chk, b_chk, c_chk = int(tri_chk[0]), int(tri_chk[1]), int(tri_chk[2])
                for u_chk, v_chk in ((a_chk, b_chk), (b_chk, c_chk), (c_chk, a_chk)):
                    key_chk = (u_chk, v_chk) if u_chk < v_chk else (v_chk, u_chk)
                    edge_cnt_fw[key_chk] += 1
            n_loop_chk = len(loop)
            still_boundary = 0
            for i_chk in range(n_loop_chk):
                u_chk = int(loop[i_chk])
                v_chk = int(loop[(i_chk + 1) % n_loop_chk])
                key_chk = (u_chk, v_chk) if u_chk < v_chk else (v_chk, u_chk)
                if edge_cnt_fw.get(key_chk, 0) == 1:
                    still_boundary += 1
            if still_boundary == 0:
                # Already closed by an earlier defect: skip cleanly.
                if is_multi_loop_group and g_last and active_group_idx == g_idx:
                    active_group_snap = None
                    active_group_idx = None
                continue
            if still_boundary < n_loop_chk:
                old_set_chk = set(int(x) for x in loop)
                best_loop_chk = None
                best_share_chk = -1
                for cand_chk in find_boundary_loops(Fw):
                    share_chk = len(old_set_chk.intersection(int(x) for x in cand_chk))
                    if share_chk > best_share_chk:
                        best_share_chk = share_chk
                        best_loop_chk = cand_chk
                if best_loop_chk is None or best_share_chk <= 0:
                    if is_multi_loop_group and g_last and active_group_idx == g_idx:
                        active_group_snap = None
                        active_group_idx = None
                    continue
                loop = best_loop_chk
        if len(loop) < 3 or len(set(loop)) != len(loop):
            # Non-simple / unclosed loop
            center = Vw[np.asarray(loop[:max(1, len(loop))], dtype=np.int64)].mean(axis=0)
            comp_ids = _loop_components(loop)
            kind = _primary_kind(comp_ids, removed_components)
            defect = _base_defect_record(
                defect_id, kind, center, loop, Vw, 0, "failed: non-manifold-rim",
                failed=True, reason="non-manifold-rim"
            )
            defect["_components"] = comp_ids
            defects.append(defect)
            defect_samples.append({"new": [], "surrounding": []})
            any_failed = True
            defect_id += 1
            if is_multi_loop_group and active_group_idx == g_idx:
                _rollback_active_group()
                skip_group_idx = g_idx
                active_group_idx = None
            continue
        comp_ids = _loop_components(loop)
        loop_before_trim = list(loop)
        kind = _primary_kind(comp_ids, removed_components)
        # Snapshot before any rim trim or fill so a failed defect restores its
        # carved original faces and never leaves an open hole behind.
        Fw_before_defect = Fw.copy()
        face_origin_before_defect = face_origin.copy()
        was_clean_before = _check_manifold_and_unique(Fw_before_defect)
        Vd = Vw.copy()
        Fd = Fw.copy()
        face_origin_d = face_origin.copy()
        inferred_d = set(inferred_set)
        n_orig_work = n_orig
        # Attribute removed component stats (aggregate)
        agg = _aggregate_components(comp_ids, removed_components)
        # Rim trim (Step 3) on local copy
        trim_stats = {"faces": 0, "vertices": 0, "area_mm2": 0.0}
        if cfg["rim_trim_mm"] > 0:
            Fd, face_origin_d, trim_mask_local, trim_stats = _trim_faces_near_rim(
                Vd, Fd, face_origin_d, loop, float(cfg["rim_trim_mm"]), n_orig
            )
            if trim_stats["faces"] > 0:
                face_removed_any = True
                # Re-find the loop after trim; choose the boundary loop closest to the
                # original loop centre / sharing the most vertices.
                all_loops = find_boundary_loops(Fd)
                old_set = set(int(x) for x in loop)
                best = None
                best_key = None
                old_center = Vd[np.asarray(loop, dtype=np.int64)].mean(axis=0)
                for cand in all_loops:
                    if len(cand) < 3:
                        continue
                    share = len(old_set.intersection(cand))
                    c = Vd[np.asarray(cand, dtype=np.int64)].mean(axis=0)
                    d_center = float(np.linalg.norm(c - old_center))
                    key = (-share, d_center)
                    if best_key is None or key < best_key:
                        best_key = key
                        best = cand
                if best is not None:
                    loop = best
                # Trimmed faces stay removed for the rest of the mesh.
                # Apply trimmed faces removal to global Fw/face_origin *after* the defect
                # commits (we also update globals on success or failure: trimming is a
                # mesh edit that is part of this defect's record).
        # Local copies for this defect start from the (possibly trimmed) local arrays;
        # we'll update global Fw/face_origin from local after processing regardless of
        # fill outcome (removed/trimmed geometry must not come back).
        # Snapshot the pre-fill state after rim trim so a failed fill rolls back to it.
        Fd_pre_fill = Fd.copy()
        face_origin_pre_fill = face_origin_d.copy()
        perimeter = loop_perimeter(Vd, loop)
        span = loop_span(Vd, loop)
        rim_count = len(loop)
        center = Vd[np.asarray(loop, dtype=np.int64)].mean(axis=0)

        def _finish_failed(reason, surfaces=None, surface_kind=None, method=None):
            nonlocal defect_id, any_failed, Fw, face_origin, Vw, total_removed_faces, skip_group_idx, active_group_idx
            # Revert any rim trim/partial fill for this defect and restore all
            # original carved faces belonging to its removed components so a
            # refused defect never leaves an open hole in the mesh.
            cand_fids = _loop_removed_faces(loop_before_trim)
            if not cand_fids and comp_ids:
                cand_fids = {
                    fi for ci in comp_ids
                    for fi in removed_components[ci]["faces"]
                }
            existing_tri_keys = {
                tuple(sorted((int(t[0]), int(t[1]), int(t[2]))))
                for t in Fw_before_defect
            }
            restore_fids = sorted(
                fi for fi in cand_fids
                if fi not in restored_orig_faces
                and tuple(sorted((int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])))) not in existing_tri_keys
            )
            Fw = Fw_before_defect
            face_origin = face_origin_before_defect
            if restore_fids:
                Fw = np.vstack([Fw, F[np.asarray(restore_fids, dtype=np.int64)]])
                face_origin = np.concatenate([
                    face_origin,
                    np.zeros(len(restore_fids), dtype=np.uint8),
                ])
                restored_orig_faces.update(restore_fids)
                total_removed_faces = max(0, total_removed_faces - len(restore_fids))
            assert len(Fw) == 0 or int(Fw.max()) < len(Vw)
            rec = _base_defect_record(
                defect_id, kind, center, loop, Vd, rim_count, "failed: " + reason,
                failed=True, reason=reason, perimeter=perimeter, span=span,
                surfaces=surfaces, surface_kind=surface_kind, method=method,
            )
            rec.update(agg)
            if restore_fids or (is_multi_loop_group and active_group_idx == g_idx):
                rec["rolled_back"] = True
                rec["n_faces_removed"] = 0
                rec["n_vertices_removed"] = 0
                rec["removed_area_mm2"] = 0.0
            if trim_stats["faces"] and not restore_fids:
                rec["rim_trim"] = trim_stats
                rec["rim_trim_faces"] = int(trim_stats["faces"])
                rec["rim_trim_vertices"] = int(trim_stats["vertices"])
                rec["rim_trim_area_mm2"] = float(trim_stats["area_mm2"])
            rec["_components"] = comp_ids
            defects.append(rec)
            defect_samples.append({"new": [], "surrounding": [int(v) for v in loop]})
            any_failed = True
            defect_id += 1
            if is_multi_loop_group and active_group_idx == g_idx:
                _rollback_active_group()
                skip_group_idx = g_idx
                active_group_idx = None
            return None

        # Outline (not a hole); thin-fin ribbons and closed long-bar clamp rescues
        # use their dedicated perimeter caps.
        has_long_bar_comp = any(
            removed_components[ci]["stats"].get("seed") == "texture_magenta_long_bar_rescue"
            for ci in comp_ids
            if 0 <= ci < len(removed_components)
        )
        touches_orig_open = bool(orig_open_verts and set(int(v) for v in loop).intersection(orig_open_verts))
        if kind == "thin-fin":
            loop_perim_limit = fin_perim_cap
        elif has_long_bar_comp and not touches_orig_open:
            loop_perim_limit = long_bar_perim_cap
        elif kind == "hole" and not comp_ids and sherd_bbox_diag > 0.0 and span <= 0.45 * sherd_bbox_diag:
            loop_perim_limit = max(
                float(cfg["max_hole_perimeter_mm"]),
                min(float(cfg["open_hole_max_perimeter_mm"]), 0.85 * sherd_bbox_diag),
            )
        else:
            loop_perim_limit = float(cfg["max_hole_perimeter_mm"])
        if perimeter > loop_perim_limit:
            if comp_ids:
                # Safety net: if carved faces still somehow produced an oversized
                # outline loop, roll them back rather than leaving an open gash.
                _finish_failed("perimeter-too-long", surfaces=None, surface_kind="outline", method=None)
                continue
            Fw = Fd
            face_origin = face_origin_d
            rec = _base_defect_record(
                defect_id, kind, center, loop, Vd, rim_count, "outline",
                failed=False, reason="perimeter-too-long", perimeter=perimeter,
                span=span, surfaces=None, surface_kind="outline", method=None,
            )
            rec.update({
                "area_added_mm2": 0.0,
                "inferred_edge_length_mm": 0.0,
                "bulge_before_mm": 0.0,
                "bulge_after_mm": 0.0,
                "dip_mm": 0.0,
                "repaired_smoothness_rms_mm": 0.0,
                "surrounding_face_rms_mm": 0.0,
                "large": bool(span > float(cfg["large_span_mm"])),
            })
            rec.update(agg)
            if trim_stats["faces"]:
                rec["rim_trim"] = trim_stats
                rec["rim_trim_faces"] = int(trim_stats["faces"])
                rec["rim_trim_vertices"] = int(trim_stats["vertices"])
                rec["rim_trim_area_mm2"] = float(trim_stats["area_mm2"])
            rec["_components"] = comp_ids
            defects.append(rec)
            defect_samples.append({"new": [], "surrounding": [int(v) for v in loop]})
            defect_id += 1
            continue

        ring_all = []
        surfaces = None
        surface_kind = None
        try:
            # ---- Step 4: surfaces around the hole ----
            rim_set, ring1, ring2 = _rings_around_loop(Vd, Fd, loop, max_real_index=n_orig)
            ring_all = list(rim_set) + sorted(ring1) + sorted(ring2)
            # Only real vertices (original scanned vertices) participate in normals.
            ring_all = [v for v in ring_all if v < n_orig]
            if len(rim_set) < 3:
                raise RuntimeError("surfaces-unclear")
            normals_cur = dd.compute_vertex_normals(Vd, Fd)
            surfaces, labels_full = group_surfaces(
                Vd, normals_cur, ring_all,
                group_spread_deg=float(cfg["group_spread_deg"]),
                surface_split_deg=float(cfg["surface_split_deg"]),
            )
            n_surfaces = len(surfaces)
            if n_surfaces == 1:
                surface_kind = "face"
            elif n_surfaces == 2:
                surface_kind = "edge"
            elif n_surfaces == 3:
                surface_kind = "through-wall"
            else:
                raise RuntimeError("surfaces-unclear")

            defect_new_vertices = set()
            defect_new_faces = set()
            inferred_edge_length = 0.0
            bulge_before = 0.0
            bulge_after = 0.0
            dip = 0.0
            method = "cgal-liepa"

            use_face_fill = (n_surfaces == 1)
            face_fill_surfaces = surfaces
            k = len(loop)
            rim_edge_labels = None
            transitions = []
            if n_surfaces > 1:
                # Label each rim boundary edge by the adjacent kept face's surface
                # normal (avoids bisector vertex normals on sharp break edges).
                rim_edge_labels = []
                edge_faces_cur = defaultdict(list)
                for fi_e, tri_e in enumerate(Fd):
                    for uu, vv in ((int(tri_e[0]), int(tri_e[1])), (int(tri_e[1]), int(tri_e[2])), (int(tri_e[2]), int(tri_e[0]))):
                        kk = (uu, vv) if uu < vv else (vv, uu)
                        edge_faces_cur[kk].append(fi_e)
                surf_normals = np.stack([s["n"] for s in surfaces], axis=0)
                edge_surface_tol = 0.35
                for i in range(k):
                    u = int(loop[i]); v = int(loop[(i + 1) % k])
                    kk = (u, v) if u < v else (v, u)
                    fl = edge_faces_cur.get(kk, [])
                    face_lab = None
                    face_conf = 0.0
                    if fl:
                        tri_e = Fd[fl[0]]
                        p0e = Vd[int(tri_e[0])]; p1e = Vd[int(tri_e[1])]; p2e = Vd[int(tri_e[2])]
                        fn = np.cross(p1e - p0e, p2e - p0e)
                        ln = float(np.linalg.norm(fn))
                        if ln > 1e-15:
                            fn = fn / ln
                            dots = surf_normals @ fn
                            face_lab = int(np.argmax(dots))
                            face_conf = float(abs(dots[face_lab]))
                    if face_lab is None:
                        nv_norm = normals_cur[u] + normals_cur[v]
                        dots = surf_normals @ nv_norm
                        face_lab = int(np.argmax(dots))
                        face_conf = 0.0
                    # A rim edge lying on the sharp intersection of two fitted surfaces
                    # is the break-edge line; the missing region across the kept face
                    # belongs to the *other* surface, so label it accordingly.  Only do
                    # this when the kept face is squarely on one surface (a fillet face
                    # on a worn edge is not, and keeps its own surface label).
                    mid = 0.5 * (Vd[u] + Vd[v])
                    offs = [abs(surface_offset(s, mid)) for s in surfaces]
                    near = [j for j, off in enumerate(offs) if off <= edge_surface_tol]
                    if len(near) >= 2 and face_conf >= 0.94:
                        others = [j for j in near if j != face_lab]
                        if others:
                            label = min(others, key=lambda j: offs[j])
                        else:
                            label = face_lab
                    else:
                        label = face_lab
                    rim_edge_labels.append(int(label))
                rim_edge_labels = _smooth_rim_edge_labels(rim_edge_labels)
                for i in range(k):
                    a = rim_edge_labels[(i - 1) % k]  # label of edge arriving at loop[i]
                    b = rim_edge_labels[i]            # label of edge leaving loop[i]
                    if a != b:
                        transitions.append((i, a, b))
                if not transitions:
                    # Only one surface touches the actual rim (the second surface
                    # touched ring 2 only): fall back to Step 5 face fill on the
                    # single dominant rim surface.
                    counts_lab = {}
                    for lab in rim_edge_labels:
                        counts_lab[lab] = counts_lab.get(lab, 0) + 1
                    dominant_label = max(sorted(counts_lab.keys()), key=lambda lab: counts_lab[lab])
                    face_fill_surfaces = [surfaces[dominant_label]]
                    surface_kind = "face"
                    use_face_fill = True

            if use_face_fill:
                # ---- Step 5: face hole ----
                V2, F2, new_v, new_f = cg.fill_hole(Vd, Fd, loop, continuity=1)
                # cgal_fill returns working vertices in same mm frame + new appended
                if len(V2) > len(Vd):
                    Vd = V2
                # extend inferred array/set to len(Vd)
                n_before_faces = len(Fd)
                Fd = F2
                # face_origin: existing faces keep origin; new faces appended origin 1
                fo_new = np.ones(len(Fd) - len(face_origin_d), dtype=np.uint8)
                if len(fo_new) > 0:
                    face_origin_d = np.concatenate([face_origin_d, fo_new])
                defect_new_vertices.update(int(x) for x in new_v)
                defect_new_faces.update(int(x) for x in new_f)
                # Step 8 rim-anchored bulge clamp against the single fitted surface:
                # measure bulge/dip relative to the harmonic extension of the scanned
                # rim offsets so real clay ridges at the rim never create crater cliffs.
                s_face = face_fill_surfaces[0]
                max_b = float(cfg["max_bulge_mm"])
                max_dip = 0.08
                loop_set_f = set(int(x) for x in loop)
                H_rim = _harmonic_boundary_offsets(Vd, Fd, defect_new_vertices, loop_set_f, s_face)
                b_before = 0.0
                adjusted = False
                for vid in defect_new_vertices:
                    vid = int(vid)
                    if vid not in H_rim or not (0 <= vid < len(Vd)):
                        continue
                    off = float(surface_offset(s_face, Vd[vid]))
                    base_h = H_rim[vid]
                    if off - base_h > b_before:
                        b_before = off - base_h
                    if off > base_h + max_b + 1e-12:
                        Vd[vid] = Vd[vid] - (off - (base_h + max_b)) * s_face["n"]
                        adjusted = True
                    elif off < base_h - max_dip - 1e-12:
                        Vd[vid] = Vd[vid] + ((base_h - max_dip) - off) * s_face["n"]
                        adjusted = True
                if adjusted:
                    _smooth_patch_offsets(
                        Vd, Fd, defect_new_vertices, loop_set_f,
                        s_face, n_passes=6, omega=0.45,
                    )
                b_after = 0.0
                d_ip = 0.0
                for vid in defect_new_vertices:
                    vid = int(vid)
                    if vid not in H_rim or not (0 <= vid < len(Vd)):
                        continue
                    rel = float(surface_offset(s_face, Vd[vid])) - H_rim[vid]
                    if rel > b_after:
                        b_after = rel
                    if -rel > d_ip:
                        d_ip = -rel
                _check_patch_envelope(Vd, loop, defect_new_vertices, span)
                bulge_before, bulge_after, dip = float(b_before), float(b_after), float(d_ip)
                inferred_d = set(x for x in inferred_d if x < len(Vd))
                defect_new_vertices_all = list(defect_new_vertices)
            else:
                # ---- Step 6/7: edge or through-wall hole ----
                method = "cgal-liepa-split-edge"
                # Group transitions by unordered surface pair.
                pairs = defaultdict(list)
                for i, a, b in transitions:
                    key = (min(a, b), max(a, b))
                    pairs[key].append((i, a, b))
                chords = []
                for key, trs in pairs.items():
                    if len(trs) != 2:
                        raise RuntimeError("edge-entry-unclear")
                    entries = []
                    for i, a, b in trs:
                        entries.append({"vertex": int(loop[i]), "label": a, "next_label": b, "trans_idx": i})
                    if entries[0]["vertex"] == entries[1]["vertex"]:
                        raise RuntimeError("edge-entry-unclear")
                    # Orient the chord from the transition whose previous edge belongs to
                    # the lower-numbered surface to the other transition.
                    if entries[0]["label"] > entries[1]["label"]:
                        entries = [entries[1], entries[0]]
                    chords.append({"pair": key, "entries": entries})
                fold_cur = dd.compute_vertex_fold_deg(Vd, Fd)
                # candidate scanned edge vertices: real original vertices in ring_all
                candidate_edge_vertices = [v for v in ring_all if v < n_orig]
                orig_tree_edge = cKDTree(Vd[:min(n_orig, len(Vd))])
                chord_infos = []
                for ch in chords:
                    a_surf = surfaces[ch["pair"][0]]
                    b_surf = surfaces[ch["pair"][1]]
                    if max(float(a_surf.get("rms", 0.0)), float(b_surf.get("rms", 0.0))) > float(cfg["edge_max_surface_rms_mm"]):
                        raise RuntimeError("edge-does-not-continue")
                    e1 = ch["entries"][0]
                    e2 = ch["entries"][1]
                    # Quadric intersection point and corner tangent at each entry.
                    corner = []
                    for ent in (e1, e2):
                        q = _quadric_intersection_nearest(Vd[ent["vertex"]], a_surf, b_surf)
                        tc = None
                        if q is not None:
                            ga = surface_gradient(a_surf, q)
                            gb = surface_gradient(b_surf, q)
                            tc = np.cross(ga, gb)
                            nt = float(np.linalg.norm(tc))
                            tc = tc / nt if nt > 1e-12 else None
                        corner.append((q, tc))
                    fit1 = _fit_scanned_edge(
                        e1["vertex"], Vd, fold_cur, candidate_edge_vertices,
                        radius=3.0, corner_point=corner[0][0], corner_dir=corner[0][1],
                    )
                    fit2 = _fit_scanned_edge(
                        e2["vertex"], Vd, fold_cur, candidate_edge_vertices,
                        radius=3.0, corner_point=corner[1][0], corner_dir=corner[1][1],
                    )
                    if fit1 is None or fit2 is None:
                        raise RuntimeError("edge-not-found")
                    # Check quadric intersection continues to the scanned edge at both
                    # entries.  On a worn rounded edge the sharp continuation lies below
                    # the scanned ridge by the measured depth of the scanned fillet, so
                    # the measured depth is added to the entry tolerance (a sharp edge
                    # has depth ~0 and keeps the raw edge_entry_tol_mm).
                    bis = -((a_surf["n"] + b_surf["n"]) / max(float(np.linalg.norm(a_surf["n"] + b_surf["n"])), 1e-15))
                    noise_margin = min(
                        0.5,
                        math.hypot(
                            float(a_surf.get("rms", 0.0)),
                            float(b_surf.get("rms", 0.0)),
                        ),
                    )
                    for fit, ent, (q, tc) in ((fit1, e1, corner[0]), (fit2, e2, corner[1])):
                        if q is None:
                            raise RuntimeError("edge-does-not-continue")
                        perp = _lateral_distance_to_line(q, fit["line_anchor"], fit["line_dir"])
                        dist_line = float(np.linalg.norm(perp))
                        wear_depth = 0.0
                        ent_p = Vd[int(ent["vertex"])]
                        n_sum_w = -bis
                        for vv in orig_tree_edge.query_ball_point(ent_p, 5.0):
                            vv = int(vv)
                            if vv == int(ent["vertex"]):
                                continue
                            if float(np.linalg.norm(Vd[vv] - ent_p)) > 5.0:
                                continue
                            if float(np.dot(normals_cur[vv], n_sum_w)) < 0.0:
                                continue
                            pp = _lateral_distance_to_line(Vd[vv], fit["line_anchor"], fit["line_dir"])
                            if float(np.linalg.norm(pp)) > 2.5:
                                continue
                            da = _offset_root_along(a_surf, Vd[vv], bis)
                            dbv = _offset_root_along(b_surf, Vd[vv], bis)
                            vals = [x for x in (da, dbv) if x is not None]
                            if vals:
                                wear_depth = max(wear_depth, min(vals))
                        if dist_line > float(cfg["edge_entry_tol_mm"]) + wear_depth + noise_margin:
                            raise RuntimeError("edge-does-not-continue")
                        entry_3d_dist = float(np.linalg.norm(q - ent_p))
                        if entry_3d_dist > max(2.5, float(cfg["edge_entry_tol_mm"]) + wear_depth + noise_margin + 1.0):
                            raise RuntimeError("edge-does-not-continue")
                    # Tangents oriented from e1 to e2
                    p0 = Vd[e1["vertex"]]
                    p1 = Vd[e2["vertex"]]
                    dvec = p1 - p0
                    dist = float(np.linalg.norm(dvec))
                    if dist < 1e-9:
                        raise RuntimeError("edge-entry-unclear")
                    t0 = fit1["direction"].copy()
                    if float(np.dot(t0, dvec)) < 0:
                        t0 = -t0
                    t1 = fit2["direction"].copy()
                    if float(np.dot(t1, dvec)) < 0:
                        t1 = -t1
                    dhat = dvec / dist
                    if float(np.dot(t0, dhat)) < 0.5:
                        t0 = 0.5 * (t0 + dhat)
                        t0 = t0 / max(float(np.linalg.norm(t0)), 1e-15)
                    if float(np.dot(t1, dhat)) < 0.5:
                        t1 = 0.5 * (t1 + dhat)
                        t1 = t1 / max(float(np.linalg.norm(t1)), 1e-15)
                    # rim mean edge length
                    rim_pts = Vd[np.asarray(loop, dtype=np.int64)]
                    rim_edges = np.linalg.norm(np.roll(rim_pts, -1, axis=0) - rim_pts, axis=1)
                    step = float(np.mean(rim_edges)) if len(rim_edges) else 1.0
                    q0 = corner[0][0]
                    q1 = corner[1][0]
                    if (q0 is not None and q1 is not None
                            and float(np.linalg.norm(p0 - q0)) <= 2.5
                            and float(np.linalg.norm(p1 - q1)) <= 2.5):
                        seeds = _hermite_points(
                            q0, q1, t0 * (0.5 * dist), t1 * (0.5 * dist), max(step, 1e-4)
                        )
                        off0 = p0 - q0
                        off1 = p1 - q1
                        pts = seeds.copy()
                        proj_tol = max(0.5, min(2.5, 0.25 * dist))
                        for idx in range(1, len(seeds) - 1):
                            s = float(idx) / float(len(seeds) - 1)
                            q_i = _quadric_intersection_nearest(seeds[idx], a_surf, b_surf)
                            if q_i is not None and float(np.linalg.norm(q_i - seeds[idx])) <= proj_tol:
                                q_use = q_i
                            else:
                                q_use = seeds[idx]
                            pts[idx] = q_use + (1.0 - s) * off0 + s * off1
                        pts[0] = p0
                        pts[-1] = p1
                    else:
                        pts = _hermite_points(
                            p0, p1, t0 * (0.5 * dist), t1 * (0.5 * dist), max(step, 1e-4)
                        )
                    max_dev = max(1.0, min(3.5, 0.30 * dist))
                    for idx in range(1, len(pts) - 1):
                        s = float(idx) / float(len(pts) - 1)
                        p_lin = (1.0 - s) * p0 + s * p1
                        dev = pts[idx] - p_lin
                        dev_norm = float(np.linalg.norm(dev))
                        if dev_norm > max_dev:
                            pts[idx] = p_lin + dev * (max_dev / dev_norm)
                    # Create new vertices for interior chord points.
                    chord_indices = [e1["vertex"]]
                    for p in pts[1:-1]:
                        idx = len(Vd)
                        Vd = np.vstack([Vd, p.reshape(1, 3)])
                        chord_indices.append(idx)
                        defect_new_vertices.add(int(idx))
                    chord_indices.append(e2["vertex"])
                    # ensure any inferred array grows implicitly via set
                    chord_infos.append({
                        "pair": ch["pair"],
                        "entries": [e1, e2],
                        "a_surf": a_surf,
                        "b_surf": b_surf,
                        "fit1": fit1,
                        "fit2": fit2,
                        "corner_point1": corner[0][0],
                        "corner_tangent1": corner[0][1],
                        "corner_point2": corner[1][0],
                        "corner_tangent2": corner[1][1],
                        "chord_indices": chord_indices,
                        "points": pts,
                        "label1": e1["label"],
                        "label2": e2["label"],
                    })
                # Build part outlines from rim edges + chords.
                part_edges = defaultdict(list)
                for i in range(k):
                    u = int(loop[i]); v = int(loop[(i + 1) % k])
                    owner = int(rim_edge_labels[i])
                    part_edges[owner].append((u, v, [u, v]))
                for ci, ch in enumerate(chord_infos):
                    inds = ch["chord_indices"]
                    v_start = inds[0]
                    v_end = inds[-1]
                    l_start = int(ch["label1"])
                    l_end = int(ch["label2"])
                    if l_start == l_end:
                        raise RuntimeError("edge-entry-unclear")
                    # chord runs from transition whose previous rim edge is l_start,
                    # so part l_start uses it forward and part l_end uses it reverse.
                    part_edges[l_start].append((v_start, v_end, list(inds)))
                    part_edges[l_end].append((v_end, v_start, list(reversed(inds))))
                # Organise each part into a closed outline.
                outlines = []
                for lab in sorted(part_edges.keys()):
                    edges = part_edges[lab]
                    next_by_start = {}
                    for u, v, pathv in edges:
                        if u in next_by_start:
                            raise RuntimeError("edge-split-unclear")
                        next_by_start[u] = (v, pathv)
                    if len(next_by_start) != len(edges):
                        raise RuntimeError("edge-split-unclear")
                    # walk cycles
                    used_starts = set()
                    for start in list(next_by_start.keys()):
                        if start in used_starts:
                            continue
                        outline = []
                        cur = start
                        guard = 0
                        while True:
                            if cur in used_starts:
                                break
                            if cur not in next_by_start:
                                raise RuntimeError("edge-split-unclear")
                            used_starts.add(cur)
                            nxt, pathv = next_by_start[cur]
                            # pathv[0] == cur, pathv[-1] == nxt
                            outline.extend(pathv[:-1])
                            cur = nxt
                            guard += 1
                            if cur == start:
                                break
                            if guard > len(edges) + 5:
                                raise RuntimeError("edge-split-unclear")
                        if cur != start or len(outline) < 3:
                            raise RuntimeError("edge-split-unclear")
                        if len(set(outline)) != len(outline):
                            raise RuntimeError("edge-split-unclear")
                        outlines.append((lab, outline))
                # Determine fixed vertices: rim, ring1, ring2, chord vertices.
                fixed_vertices = set(int(v) for v in loop)
                fixed_vertices.update(ring1)
                fixed_vertices.update(ring2)
                for ch in chord_infos:
                    fixed_vertices.update(ch["chord_indices"])
                # Fill parts in order; fair each part isolated from sibling parts
                # across the chord so C1 fairing follows only its own surface.
                defect_part_faces = []
                defect_part_interiors = []
                for lab, outline in outlines:
                    pts = Vd[np.asarray(outline, dtype=np.int64)]
                    T_local = cg.fill_polyline(pts)
                    if len(T_local) == 0:
                        continue
                    T_global = np.asarray(outline, dtype=np.int64)[T_local]
                    # Orient consistently with existing boundary faces.
                    T_global = _orient_patch_faces(Fd, T_global)
                    # Split any patch interior diagonal that collides with Fd.
                    Vd, T_global, added_mid = _resolve_patch_edge_collisions(
                        Vd, Fd, T_global, outline
                    )
                    defect_new_vertices.update(int(x) for x in added_mid)
                    n_before = len(Fd)
                    Fd = np.vstack([Fd, T_global])
                    face_origin_d = np.concatenate([face_origin_d, np.ones(len(T_global), dtype=np.uint8)])
                    part_new_faces = list(range(n_before, len(Fd)))
                    defect_new_faces.update(part_new_faces)
                    # Refine the new faces of this part.
                    V2, F2, nv_ids, nf_ids = cg.refine(Vd, Fd, part_new_faces)
                    if len(V2) > len(Vd):
                        Vd = V2
                    Fd = F2
                    if len(Fd) > len(face_origin_d):
                        face_origin_d = np.concatenate([face_origin_d, np.ones(len(Fd) - len(face_origin_d), dtype=np.uint8)])
                    defect_new_vertices.update(int(x) for x in nv_ids)
                    defect_new_faces.update(int(x) for x in nf_ids)
                    this_part_faces = set(int(x) for x in part_new_faces) | set(int(x) for x in nf_ids)
                    # Fair new interior vertices (not fixed), excluding sibling parts.
                    targets = [int(x) for x in nv_ids if int(x) not in fixed_vertices]
                    if targets:
                        if defect_part_faces:
                            other_part_faces = set().union(*defect_part_faces)
                            keep_fair = np.ones(len(Fd), dtype=bool)
                            other_idx = [fi for fi in other_part_faces if 0 <= fi < len(Fd)]
                            if other_idx:
                                keep_fair[np.asarray(other_idx, dtype=np.int64)] = False
                            Fd_fair = Fd[keep_fair]
                        else:
                            Fd_fair = Fd
                        rim_center, env_limit = _patch_envelope(Vd, loop, span)
                        part_pts_chk = Vd[np.asarray(outline, dtype=np.int64)]
                        part_span_chk = float(np.linalg.norm(part_pts_chk.max(axis=0) - part_pts_chk.min(axis=0))) if len(part_pts_chk) else span
                        if len(part_pts_chk) >= 2:
                            rim_med_chk = float(np.median(np.linalg.norm(np.roll(part_pts_chk, -1, axis=0) - part_pts_chk, axis=1)))
                        else:
                            rim_med_chk = 1.0
                        s_part_chk = surfaces[lab] if (0 <= int(lab) < len(surfaces)) else None
                        Vfair = None
                        try:
                            Vfair = cg.fair(Vd, Fd_fair, targets, continuity=1)
                            for vid in targets:
                                vid = int(vid)
                                if 0 <= vid < len(Vfair):
                                    if float(np.linalg.norm(Vfair[vid] - rim_center)) > env_limit:
                                        Vfair[vid] = Vd[vid]
                            if _part_patch_is_degenerate(
                                Vfair, Fd, this_part_faces, outline, targets,
                                rim_med_chk, part_span_chk, surf=s_part_chk,
                            ):
                                Vfair = None
                        except Exception:
                            Vfair = None
                        if Vfair is None:
                            Vfair = cg.fair(Vd, Fd_fair, targets, continuity=0)
                            for vid in targets:
                                vid = int(vid)
                                if 0 <= vid < len(Vfair):
                                    if float(np.linalg.norm(Vfair[vid] - rim_center)) > env_limit:
                                        Vfair[vid] = Vd[vid]
                            if _part_patch_is_degenerate(
                                Vfair, Fd, this_part_faces, outline, targets,
                                rim_med_chk, part_span_chk, surf=s_part_chk,
                            ):
                                t_set_fb = set(targets)
                                nb_fb = defaultdict(set)
                                for fi_fb in this_part_faces:
                                    if 0 <= int(fi_fb) < len(Fd):
                                        a_fb, b_fb, c_fb = int(Fd[fi_fb, 0]), int(Fd[fi_fb, 1]), int(Fd[fi_fb, 2])
                                        for vp_fb, o1_fb, o2_fb in ((a_fb, b_fb, c_fb), (b_fb, c_fb, a_fb), (c_fb, a_fb, b_fb)):
                                            if vp_fb in t_set_fb:
                                                nb_fb[vp_fb].add(o1_fb)
                                                nb_fb[vp_fb].add(o2_fb)
                                for _lp_pass in range(2):
                                    upd_fb = []
                                    for vp_fb in targets:
                                        nbs = nb_fb.get(vp_fb)
                                        if nbs:
                                            avg = Vfair[np.asarray(sorted(nbs), dtype=np.int64)].mean(axis=0)
                                            upd_fb.append((vp_fb, 0.65 * Vfair[vp_fb] + 0.35 * avg))
                                    for vp_fb, pos_fb in upd_fb:
                                        Vfair[vp_fb] = pos_fb
                        Vd = Vfair
                    defect_part_faces.append(this_part_faces)
                    defect_part_interiors.append((int(lab), set(int(x) for x in nv_ids) - fixed_vertices, set(int(x) for x in outline)))
                # Step 7: cross-section profiles and moving patch vertices near edge lines.
                profile_orig_tree = cKDTree(Vd[:min(n_orig, len(Vd))])
                for ch in chord_infos:
                    a_surf = ch["a_surf"]; b_surf = ch["b_surf"]
                    n_a = a_surf["n"]; n_b = b_surf["n"]
                    bisector = -((n_a + n_b) / max(float(np.linalg.norm(n_a + n_b)), 1e-15))
                    def _profile_near(entry_vertex, fit, corner_pt, corner_tan):
                        prof_samples = []
                        ent_p = Vd[entry_vertex]
                        if corner_pt is not None:
                            q_e = np.asarray(corner_pt, dtype=np.float64)
                        else:
                            q_e = _quadric_intersection_nearest(fit["line_anchor"], a_surf, b_surf)
                            if q_e is None:
                                q_e = np.asarray(fit["line_anchor"], dtype=np.float64)
                        t_e = None
                        if corner_tan is not None:
                            t_e = np.asarray(corner_tan, dtype=np.float64)
                            t_norm = float(np.linalg.norm(t_e))
                            if t_norm >= 1e-12:
                                t_e = t_e / t_norm
                            else:
                                t_e = None
                        if t_e is None:
                            t_x = np.cross(
                                surface_gradient(a_surf, q_e),
                                surface_gradient(b_surf, q_e),
                            )
                            t_norm = float(np.linalg.norm(t_x))
                            if t_norm >= 1e-12:
                                t_e = t_x / t_norm
                            else:
                                t_e = np.asarray(fit["line_dir"], dtype=np.float64)
                        if float(np.dot(t_e, ch["points"][-1] - ch["points"][0])) < 0:
                            t_e = -t_e
                        bis_e = _local_edge_bisector(a_surf, b_surf, ent_p, bisector)
                        n_sum_e = -bis_e
                        cand_vs = [v for v in profile_orig_tree.query_ball_point(ent_p, 5.0)
                                   if int(v) != int(entry_vertex)]
                        for v in cand_vs:
                            if float(np.linalg.norm(Vd[v] - ent_p)) > 5.0:
                                continue
                            # distance to edge line extension
                            perp = _lateral_distance_to_line(Vd[v], ent_p, fit["line_dir"])
                            if float(np.linalg.norm(perp)) > 3.0:
                                continue
                            if float(np.dot(normals_cur[v], n_sum_e)) < 0.0:
                                continue
                            p = Vd[v]
                            d_a = _offset_root_along(a_surf, p, bis_e, max_d=5.0)
                            d_b = _offset_root_along(b_surf, p, bis_e, max_d=5.0)
                            vals = [d for d in (d_a, d_b) if d is not None]
                            if not vals:
                                continue
                            d = min(vals)
                            if not (0.0 <= d <= 3.0):
                                continue
                            q_s = p - d * bis_e
                            # lateral s from this entry's own corner line at q_e
                            w = q_s - q_e
                            w_perp = w - float(np.dot(w, t_e)) * t_e
                            s = float(np.linalg.norm(w_perp))
                            if s <= 3.0:
                                prof_samples.append((s, d))
                        da0 = _offset_root_along(a_surf, ent_p, bis_e, max_d=5.0)
                        db0 = _offset_root_along(b_surf, ent_p, bis_e, max_d=5.0)
                        vals0 = [d for d in (da0, db0) if d is not None]
                        d0_ent = float(np.clip(min(vals0), 0.0, 3.0)) if vals0 else 0.0
                        return _build_profile(prof_samples), len(prof_samples), d0_ent
                    prof_A, n_A, d0_A = _profile_near(
                        ch["entries"][0]["vertex"], ch["fit1"],
                        ch.get("corner_point1"), ch.get("corner_tangent1"),
                    )
                    prof_B, n_B, d0_B = _profile_near(
                        ch["entries"][1]["vertex"], ch["fit2"],
                        ch.get("corner_point2"), ch.get("corner_tangent2"),
                    )
                    if n_A == 0 and n_B > 0:
                        prof_A = prof_B
                    if n_B == 0 and n_A > 0:
                        prof_B = prof_A
                    if n_A == 0 and n_B == 0:
                        prof_A = lambda s, d0=d0_A: max(0.0, d0 * (1.0 - float(s) / 2.0))
                        prof_B = lambda s, d0=d0_B: max(0.0, d0 * (1.0 - float(s) / 2.0))
                    poly = Vd[np.asarray(ch["chord_indices"], dtype=np.int64)]
                    # Identify side-face rim vertices away from the two chord entries so
                    # edge rolling tapers smoothly to zero at fixed rims without cliffs.
                    ep0 = Vd[int(ch["entries"][0]["vertex"])]
                    ep1 = Vd[int(ch["entries"][1]["vertex"])]
                    non_entry_rim = [
                        int(rv) for rv in loop
                        if float(np.linalg.norm(Vd[int(rv)] - ep0)) > 2.0
                        and float(np.linalg.norm(Vd[int(rv)] - ep1)) > 2.0
                    ]
                    non_entry_tree = cKDTree(Vd[np.asarray(non_entry_rim, dtype=np.int64)]) if non_entry_rim else None
                    # all new patch vertices of this defect
                    patch_ids = [int(v) for v in defect_new_vertices if int(v) >= n_orig and int(v) < len(Vd)]
                    if patch_ids:
                        Ppatch = Vd[np.asarray(patch_ids, dtype=np.int64)]
                        dists, ts, _ = _polyline_project(Ppatch, poly)
                        for pi, vid in enumerate(patch_ids):
                            if dists[pi] > 3.0:
                                continue
                            s_val = float(dists[pi])
                            target_depth = (1.0 - float(ts[pi])) * prof_A(s_val) + float(ts[pi]) * prof_B(s_val)
                            target_depth = float(np.clip(target_depth, 0.0, 3.0))
                            # Target depth is measured below the sharp quadric corner;
                            # a chord vertex already lying on a worn fillet has current
                            # depth > 0, so move by the difference only.
                            pcur = Vd[vid]
                            bis_cur = _local_edge_bisector(a_surf, b_surf, pcur, bisector)
                            da_cur = _offset_root_along(a_surf, pcur, bis_cur, max_d=5.0)
                            db_cur = _offset_root_along(b_surf, pcur, bis_cur, max_d=5.0)
                            vals_cur = [x for x in (da_cur, db_cur) if x is not None]
                            if not vals_cur or min(vals_cur) > 3.0:
                                continue
                            cur_depth = min(vals_cur)
                            delta_depth = float(np.clip(target_depth - cur_depth, -3.0, 3.0))
                            if non_entry_tree is not None:
                                d_rim_face = float(non_entry_tree.query(pcur, k=1)[0])
                                t_rm = min(1.0, d_rim_face / 2.5)
                                w_rim = t_rm * t_rm * (3.0 - 2.0 * t_rm)
                                max_step = 0.40 * d_rim_face
                                delta_use = float(np.clip(delta_depth * w_rim, -max_step, max_step))
                            else:
                                delta_use = delta_depth
                            Vd[vid] = pcur + delta_use * bis_cur
                    # recompute chord length after movement for inferred-edge record
                    poly2 = Vd[np.asarray(ch["chord_indices"], dtype=np.int64)]
                    inferred_edge_length += float(np.sum(np.linalg.norm(poly2[1:] - poly2[:-1], axis=1)))
                # Smooth inferred chord ridges (2 passes) and smooth Step-7-displaced
                # interior vertices (4 passes) plus targeted unfolding of any folded
                # (> 60 deg) patch edges so noisy profiles never leave a sawtooth zipper.
                displaced_set = set()
                for ch in chord_infos:
                    cids = [int(v) for v in ch["chord_indices"]]
                    if len(cids) >= 3:
                        for _pass in range(2):
                            updates = []
                            for ci_k in range(1, len(cids) - 1):
                                vp, vc, vn = cids[ci_k - 1], cids[ci_k], cids[ci_k + 1]
                                if vc >= n_orig and vc < len(Vd):
                                    updates.append((vc, 0.25 * Vd[vp] + 0.50 * Vd[vc] + 0.25 * Vd[vn]))
                            for vc, pos in updates:
                                Vd[vc] = pos
                    poly_sm = Vd[np.asarray(cids, dtype=np.int64)]
                    patch_ids_sm = [int(v) for v in defect_new_vertices if int(v) >= n_orig and int(v) < len(Vd)]
                    if patch_ids_sm:
                        d_sm, _, _ = _polyline_project(Vd[np.asarray(patch_ids_sm, dtype=np.int64)], poly_sm)
                        for pi, vid in enumerate(patch_ids_sm):
                            if d_sm[pi] <= 3.5:
                                displaced_set.add(int(vid))
                movable = [
                    int(v) for v in defect_new_vertices
                    if int(v) >= n_orig and int(v) < len(Vd) and int(v) not in fixed_vertices
                ]
                if movable:
                    movable_set = set(movable)
                    patch_f_list = [int(fi) for fi in defect_new_faces if 0 <= int(fi) < len(Fd)]
                    patch_f_set = set(patch_f_list)
                    p_nbrs = defaultdict(set)
                    p_ef = defaultdict(list)
                    loop_rim_set = set(int(v) for v in loop)
                    rim_edges_set = set()
                    for fi_p in patch_f_list:
                        a_p, b_p, c_p = int(Fd[fi_p, 0]), int(Fd[fi_p, 1]), int(Fd[fi_p, 2])
                        for v_p, o1_p, o2_p in ((a_p, b_p, c_p), (b_p, c_p, a_p), (c_p, a_p, b_p)):
                            if v_p in movable_set:
                                p_nbrs[v_p].add(o1_p)
                                p_nbrs[v_p].add(o2_p)
                        for u_p, v_p in ((a_p, b_p), (b_p, c_p), (c_p, a_p)):
                            ek = (u_p, v_p) if u_p < v_p else (v_p, u_p)
                            p_ef[ek].append(fi_p)
                            if u_p in loop_rim_set and v_p in loop_rim_set:
                                rim_edges_set.add(ek)
                    # Include adjacent original faces across rim edges so unfolding
                    # also flattens any >60 deg cliff between patch and scanned rim.
                    if rim_edges_set:
                        for fi_o in range(len(Fd)):
                            if fi_o in patch_f_set:
                                continue
                            a_o, b_o, c_o = int(Fd[fi_o, 0]), int(Fd[fi_o, 1]), int(Fd[fi_o, 2])
                            for u_o, v_o in ((a_o, b_o), (b_o, c_o), (c_o, a_o)):
                                ek = (u_o, v_o) if u_o < v_o else (v_o, u_o)
                                if ek in rim_edges_set:
                                    p_ef[ek].append(fi_o)
                    disp_mov = [v for v in movable if v in displaced_set]
                    if disp_mov:
                        for _pass in range(4):
                            updates = []
                            for v_p in disp_mov:
                                nb = p_nbrs.get(v_p)
                                if nb:
                                    avg = Vd[np.asarray(sorted(nb), dtype=np.int64)].mean(axis=0)
                                    updates.append((v_p, 0.65 * Vd[v_p] + 0.35 * avg))
                            for v_p, pos in updates:
                                Vd[v_p] = pos
                    def _patch_tri_normal(fi_p):
                        a_p, b_p, c_p = Fd[fi_p]
                        cr = np.cross(Vd[b_p] - Vd[a_p], Vd[c_p] - Vd[a_p])
                        ln = float(np.linalg.norm(cr))
                        return cr / ln if ln > 1e-15 else np.zeros(3, dtype=np.float64)
                    for _pass in range(6):
                        folded_verts = set()
                        for (u_p, v_p), fl in p_ef.items():
                            if len(fl) != 2:
                                continue
                            n1 = _patch_tri_normal(fl[0])
                            n2 = _patch_tri_normal(fl[1])
                            if float(np.dot(n1, n2)) < 0.5:  # > 60 deg fold
                                if u_p in movable_set:
                                    folded_verts.add(u_p)
                                if v_p in movable_set:
                                    folded_verts.add(v_p)
                                # For a folded rim edge (orig face vs patch face), pull the
                                # opposite interior patch vertex so the 1st-ring triangle unfolds.
                                if (u_p, v_p) in rim_edges_set:
                                    for fi_r in fl:
                                        if fi_r in patch_f_set:
                                            for w_r in Fd[fi_r]:
                                                w_r = int(w_r)
                                                if w_r in movable_set:
                                                    folded_verts.add(w_r)
                        if not folded_verts:
                            break
                        updates = []
                        for v_p in sorted(folded_verts):
                            nb = p_nbrs.get(v_p)
                            if nb:
                                avg = Vd[np.asarray(sorted(nb), dtype=np.int64)].mean(axis=0)
                                updates.append((v_p, 0.50 * Vd[v_p] + 0.50 * avg))
                        for v_p, pos in updates:
                            Vd[v_p] = pos
                # Recompute chord lengths after smoothing.
                inferred_edge_length = 0.0
                for ch in chord_infos:
                    poly2 = Vd[np.asarray(ch["chord_indices"], dtype=np.int64)]
                    inferred_edge_length += float(np.sum(np.linalg.norm(poly2[1:] - poly2[:-1], axis=1)))
                # Mark inferred_edge = 1 for chord vertices and patch vertices within 0.25 mm
                # of any inferred edge line (avoids tagging adjacent face-interior vertices
                # introduced by refinement).
                for ch in chord_infos:
                    chord_v = [int(v) for v in ch["chord_indices"] if int(v) >= n_orig and int(v) < len(Vd)]
                    inferred_d.update(chord_v)
                    poly = Vd[np.asarray(ch["chord_indices"], dtype=np.int64)]
                    patch_ids = [int(v) for v in defect_new_vertices if int(v) >= n_orig and int(v) < len(Vd)]
                    if patch_ids:
                        Ppatch = Vd[np.asarray(patch_ids, dtype=np.int64)]
                        dists, _, _ = _polyline_project(Ppatch, poly)
                        for pi, vid in enumerate(patch_ids):
                            if dists[pi] <= 0.25:
                                inferred_d.add(int(vid))
                # Step 8: rim-anchored per-part bulge and dip clamp (never slams vertices
                # below real rim ridges or across concave edges, and keeps smooth Step 7 chords).
                max_b = float(cfg["max_bulge_mm"])
                max_dip = float(cfg["max_dip_mm"])
                b_before = 0.0
                b_after = 0.0
                d_ip = 0.0
                for part_lab, part_mov, part_bnd in defect_part_interiors:
                    if not part_mov or not (0 <= part_lab < len(surfaces)):
                        continue
                    s_part = surfaces[part_lab]
                    H_bnd = _harmonic_boundary_offsets(Vd, Fd, part_mov, part_bnd, s_part)
                    part_adj = False
                    for vid in part_mov:
                        vid = int(vid)
                        if vid not in H_bnd or not (0 <= vid < len(Vd)):
                            continue
                        off = float(surface_offset(s_part, Vd[vid]))
                        # Only raise the ceiling for real positive rim ridges; never pull
                        # a worn-edge fillet ceiling below s_part because of negative chord depth.
                        base_h = max(0.0, H_bnd[vid])
                        floor_h = min(0.0, H_bnd[vid]) - max_dip
                        excess = off - base_h
                        if excess > b_before:
                            b_before = excess
                        if excess > max_b + 1e-12:
                            Vd[vid] = Vd[vid] - (excess - max_b) * s_part["n"]
                            part_adj = True
                        elif off < floor_h - 1e-12:
                            Vd[vid] = Vd[vid] + (floor_h - off) * s_part["n"]
                            part_adj = True
                    if part_adj:
                        _smooth_patch_offsets(
                            Vd, Fd, part_mov, part_bnd,
                            s_part, n_passes=4, omega=0.45,
                        )
                    for vid in part_mov:
                        vid = int(vid)
                        if vid not in H_bnd or not (0 <= vid < len(Vd)):
                            continue
                        off_f = float(surface_offset(s_part, Vd[vid]))
                        rel_b = off_f - max(0.0, H_bnd[vid])
                        rel_d = min(0.0, H_bnd[vid]) - off_f
                        if rel_b > b_after:
                            b_after = rel_b
                        if rel_d > d_ip:
                            d_ip = rel_d
                _check_patch_envelope(Vd, loop, defect_new_vertices, span)
                bulge_before, bulge_after, dip = float(b_before), float(b_after), float(d_ip)

            # Whole-defect patch quality check: reject severe fold explosions,
            # stretched blowout edges, or extreme dips so C0 fallback or rollback runs.
            rim_pts_q = Vd[np.asarray(loop, dtype=np.int64)]
            rim_med_q = (
                float(np.median(np.linalg.norm(np.roll(rim_pts_q, -1, axis=0) - rim_pts_q, axis=1)))
                if len(rim_pts_q) >= 2 else 1.0
            )
            fold120_q, max_edge_q = _patch_fold_and_edge_stats(Vd, Fd, defect_new_faces, loop)
            if (
                fold120_q > 12
                or max_edge_q > max(4.0, 5.0 * rim_med_q)
                or float(dip) > 1.5
            ):
                raise RuntimeError("patch-degenerate")

            # Universal duplicate-face & manifold guard before committing.
            if was_clean_before and not _check_manifold_and_unique(Fd):
                raise RuntimeError("non-manifold-patch-edge")

            # Commit this defect's mesh and metadata.
            # Recompute face_origin_d length alignment (new vertices don't affect faces)
            if len(face_origin_d) != len(Fd):
                # refine/fill should have extended face origin; fix conservatively
                if len(face_origin_d) < len(Fd):
                    face_origin_d = np.concatenate(
                        [face_origin_d, np.ones(len(Fd) - len(face_origin_d), dtype=np.uint8)]
                    )
                else:
                    face_origin_d = face_origin_d[: len(Fd)]
            # Recount area added for this defect from final working coordinates.
            area_added = 0.0
            if defect_new_faces:
                fids = np.asarray(sorted(defect_new_faces), dtype=np.int64)
                valid = fids[fids < len(Fd)]
                if len(valid):
                    area_added = float(dd.face_areas(Vd, Fd[valid]).sum())
            Vw = Vd
            Fw = Fd
            face_origin = face_origin_d
            inferred_set = inferred_d
            n_orig_surviving = n_orig

            method_name = method
            if kind == "stub":
                method_name = "stub trim"
            elif kind == "closed-patch":
                method_name = "closed-patch fairing"
            elif kind == "thin-fin":
                method_name = "thin-fin trim"
            rec = _base_defect_record(
                defect_id, kind, center, loop, Vw, rim_count, "repaired",
                failed=False, reason=None, perimeter=perimeter, span=span,
                surfaces=surfaces, surface_kind=surface_kind, method=method_name,
            )
            rec.update({
                "area_added_mm2": float(area_added),
                "inferred_edge_length_mm": float(inferred_edge_length),
                "bulge_before_mm": float(bulge_before),
                "bulge_after_mm": float(bulge_after),
                "dip_mm": float(dip),
                "large": bool(span > float(cfg["large_span_mm"]) or agg.get("large", False)),
            })
            rec.update({k: v for k, v in agg.items() if k != "large"})
            if trim_stats["faces"]:
                rec["rim_trim"] = trim_stats
                rec["rim_trim_faces"] = int(trim_stats["faces"])
                rec["rim_trim_vertices"] = int(trim_stats["vertices"])
                rec["rim_trim_area_mm2"] = float(trim_stats["area_mm2"])
            rec["_components"] = comp_ids
            rec["_new_vertices"] = sorted(int(v) for v in defect_new_vertices)
            rec["_surrounding_vertices"] = sorted(int(v) for v in ring_all)
            defects.append(rec)
            defect_samples.append({
                "new": sorted(int(v) for v in defect_new_vertices),
                "surrounding": sorted(int(v) for v in ring_all),
            })
            defect_id += 1
            if is_multi_loop_group and g_last and active_group_idx == g_idx:
                active_group_snap = None
                active_group_idx = None
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
            if reason.startswith("failed: "):
                reason = reason[len("failed: "):]
            has_carved = bool(_loop_removed_faces(loop_before_trim)) or bool(comp_ids)
            fb_res = None
            is_open_hole_fb = (
                bool(cfg.get("fallback_fill_open_holes", False))
                and kind == "hole"
                and not has_carved
                and reason in FALLBACK_ELIGIBLE_REASONS
            )
            is_thin_fin_fb = (kind == "thin-fin")
            is_closed_patch_fb = (
                bool(cfg.get("fallback_fill_closed_patches", False))
                and kind == "closed-patch"
                and reason in (FALLBACK_ELIGIBLE_REASONS | {"patch-degenerate"})
            )
            if is_open_hole_fb or is_thin_fin_fb or is_closed_patch_fb:
                fb_res = _attempt_open_hole_fallback(
                    Vw, Fd_pre_fill, face_origin_pre_fill, inferred_set,
                    loop, span, n_orig,
                    surfaces=surfaces,
                    prefer_c0=bool((is_open_hole_fb and len(surfaces) >= 2) or is_closed_patch_fb),
                )
            if fb_res is not None:
                V2, F2, fo_fb, inf_fb, new_v_fb, new_f_fb, used_cont = fb_res
                if is_thin_fin_fb or is_closed_patch_fb:
                    V2 = _smooth_thin_fin_fill(V2, F2, loop, new_v_fb, new_f_fb, n_orig, span)
                if is_closed_patch_fb:
                    rim_pts_fb = V2[np.asarray(loop, dtype=np.int64)]
                    rim_med_fb = (
                        float(np.median(np.linalg.norm(np.roll(rim_pts_fb, -1, axis=0) - rim_pts_fb, axis=1)))
                        if len(rim_pts_fb) >= 2 else 1.0
                    )
                    fold120_fb, max_edge_fb = _patch_fold_and_edge_stats(V2, F2, new_f_fb, loop)
                    bad_fb = (
                        (was_clean_before and not _check_manifold_and_unique(F2))
                        or fold120_fb > 12
                        or max_edge_fb > max(4.0, 5.0 * rim_med_fb)
                    )
                    if not bad_fb and len(surfaces or []) >= 2:
                        is_dark_rub_comp = any(
                            removed_components[ci]["stats"].get("seed") == "dark_rubber_protrusion"
                            for ci in comp_ids
                            if 0 <= ci < len(removed_components)
                        )
                        loop_rem_f = _loop_removed_faces(loop_before_trim)
                        rem_v_ids = (
                            np.unique(F[np.asarray(sorted(loop_rem_f), dtype=np.int64)].ravel())
                            if loop_rem_f else np.empty(0, dtype=np.int64)
                        )
                        # Only bypass the corner-scoop guard for proven protruding dark rubber
                        # or a reflex/doubled-back clamp fold (>= 110 deg, e.g. D01 s06 def 0
                        # at 177.6 deg). Flat dark charred clay (s08/s09) never bypasses.
                        is_folded_clamp_stub = bool(
                            len(rem_v_ids) and float(fold_in[rem_v_ids].max()) >= 110.0
                        )
                        if not (is_dark_rub_comp or is_folded_clamp_stub):
                            new_int_arr = np.asarray(
                                [int(v) for v in new_v_fb if int(v) >= n_orig and 0 <= int(v) < len(V2)],
                                dtype=np.int64,
                            )
                            if len(new_int_arr):
                                n_in_unit = normals_in / np.maximum(
                                    np.linalg.norm(normals_in, axis=1, keepdims=True), 1e-15
                                )
                                if len(rem_v_ids) >= 3:
                                    orig_tree = cKDTree(Vmm[rem_v_ids])
                                    _, nn_idx = orig_tree.query(V2[new_int_arr], k=1)
                                    orig_v = rem_v_ids[nn_idx]
                                else:
                                    orig_tree = cKDTree(Vmm)
                                    _, orig_v = orig_tree.query(V2[new_int_arr], k=1)
                                sd_orig = np.einsum(
                                    "ij,ij->i",
                                    V2[new_int_arr] - Vmm[orig_v],
                                    n_in_unit[orig_v],
                                )
                                if (
                                    float(np.percentile(sd_orig, 10)) < -1.2
                                    or float(sd_orig.min()) < -2.0
                                ):
                                    bad_fb = True
                    if bad_fb:
                        fb_res = None
            if fb_res is not None:
                area_added = 0.0
                if new_f_fb:
                    fids = np.asarray(sorted(new_f_fb), dtype=np.int64)
                    valid = fids[fids < len(F2)]
                    if len(valid):
                        area_added = float(dd.face_areas(V2, F2[valid]).sum())
                Vw = V2
                Fw = F2
                face_origin = fo_fb
                inferred_set = inf_fb
                fb_outcome = "repaired" if is_thin_fin_fb else "repaired-fallback"
                if is_thin_fin_fb:
                    fb_method = "thin-fin-trim-cgal-c%d" % int(used_cont)
                elif is_closed_patch_fb:
                    fb_method = "closed-patch-cgal-c%d" % int(used_cont)
                else:
                    fb_method = "cgal-liepa-fallback-c%d" % int(used_cont)
                rec = _base_defect_record(
                    defect_id, kind, center, loop, Vw, rim_count, fb_outcome,
                    failed=False, reason=reason, perimeter=perimeter, span=span,
                    surfaces=surfaces, surface_kind=surface_kind,
                    method=fb_method,
                )
                rec.update({
                    "fallback": True,
                    "fallback_reason": reason,
                    "area_added_mm2": float(area_added),
                    "inferred_edge_length_mm": 0.0,
                    "bulge_before_mm": 0.0,
                    "bulge_after_mm": 0.0,
                    "dip_mm": 0.0,
                    "large": bool(span > float(cfg["large_span_mm"]) or agg.get("large", False)),
                })
                rec.update({k: v for k, v in agg.items() if k != "large"})
                if trim_stats["faces"]:
                    rec["rim_trim"] = trim_stats
                    rec["rim_trim_faces"] = int(trim_stats["faces"])
                    rec["rim_trim_vertices"] = int(trim_stats["vertices"])
                    rec["rim_trim_area_mm2"] = float(trim_stats["area_mm2"])
                rec["_components"] = comp_ids
                rec["_new_vertices"] = sorted(int(v) for v in new_v_fb)
                rec["_surrounding_vertices"] = sorted(int(v) for v in ring_all)
                defects.append(rec)
                defect_samples.append({
                    "new": sorted(int(v) for v in new_v_fb),
                    "surrounding": sorted(int(v) for v in ring_all),
                })
                defect_id += 1
                if is_multi_loop_group and g_last and active_group_idx == g_idx:
                    active_group_snap = None
                    active_group_idx = None
            else:
                # Known failure reasons; anything else becomes a failed defect too.
                _finish_failed(reason, surfaces=surfaces, surface_kind=surface_kind)

    # If rim trimming removed faces and no loop existed? Track trims done only via loop.
    # Also if no loops but removed faces (e.g., stub covering entire? unlikely), record.
    if not loops and removed_components:
        # Removed geometry with no boundary is not repairable; record a failed stub/patch.
        comp_ids = set(range(len(removed_components)))
        kind = _primary_kind(comp_ids, removed_components)
        agg = _aggregate_components(comp_ids, removed_components)
        rec = _base_defect_record(
            defect_id, kind, np.zeros(3), [], Vw, 0, "failed: no-boundary-loop",
            failed=True, reason="no-boundary-loop"
        )
        rec.update(agg)
        defects.append(rec)
        defect_samples.append({"new": [], "surrounding": []})
        any_failed = True
        defect_id += 1

    # ---- Step 9: finalise vertices/faces and write-record arrays -------------------
    removed_any = bool(face_removed_any)
    # removed_any must reflect faces actually removed from the working mesh compared to
    # the original plus trims.
    if removed_face_count > 0 or any(d.get("rim_trim", {}).get("faces", 0) > 0 for d in defects):
        removed_any = True
    # Also if the working face list has fewer faces than input or not all original faces kept:
    if len(Fw) < len(F) and removed_any is False:
        removed_any = True

    n_working_vertices = len(Vw)
    used_vertices = set()
    if len(Fw):
        used_vertices = set(int(x) for x in Fw.ravel())
    if removed_any:
        kept_orig = [i for i in range(n_orig) if i in used_vertices]
        new_used = sorted(i for i in used_vertices if i >= n_orig)
        kept_orig_set = set(kept_orig)
        new_used_set = set(new_used)
        work_to_final = {}
        for k, v in enumerate(kept_orig):
            work_to_final[v] = k
        for k, v in enumerate(new_used):
            work_to_final[v] = len(kept_orig) + k
        V_out = np.vstack([
            V[np.asarray(kept_orig, dtype=np.int64)] if kept_orig else np.empty((0, 3)),
            (Vw[np.asarray(new_used, dtype=np.int64)] / scale) if new_used else np.empty((0, 3)),
        ])
        F_out = np.empty((len(Fw), 3), dtype=np.int64)
        for fi, tri in enumerate(Fw):
            F_out[fi, 0] = work_to_final[int(tri[0])]
            F_out[fi, 1] = work_to_final[int(tri[1])]
            F_out[fi, 2] = work_to_final[int(tri[2])]
        face_origin_out = face_origin.copy()
        origin_v = np.concatenate([
            np.zeros(len(kept_orig), dtype=np.uint8),
            np.ones(len(new_used), dtype=np.uint8),
        ])
        inferred_v = np.zeros(len(V_out), dtype=np.uint8)
        for v in new_used:
            if int(v) in inferred_set:
                inferred_v[work_to_final[int(v)]] = 1
        Vmm_final = np.vstack([
            Vmm[np.asarray(kept_orig, dtype=np.int64)] if kept_orig else np.empty((0, 3)),
            Vw[np.asarray(new_used, dtype=np.int64)] if new_used else np.empty((0, 3)),
        ])
        if n_views is not None:
            nv_orig = np.asarray(n_views, dtype=np.uint8)
            n_views_out = np.concatenate([
                nv_orig[np.asarray(kept_orig, dtype=np.int64)] if kept_orig else np.empty(0, dtype=np.uint8),
                np.zeros(len(new_used), dtype=np.uint8),
            ])
        else:
            n_views_out = None
    else:
        # No faces removed: keep ALL original vertices in exact 1:1 order even if some
        # were originally unreferenced, followed by new vertices.
        new_used = list(range(n_orig, n_working_vertices))
        work_to_final = {i: i for i in range(n_working_vertices)}
        V_out = np.vstack([
            V,
            (Vw[np.asarray(new_used, dtype=np.int64)] / scale) if new_used else np.empty((0, 3)),
        ])
        F_out = Fw.copy()
        face_origin_out = face_origin.copy()
        origin_v = np.concatenate([
            np.zeros(n_orig, dtype=np.uint8),
            np.ones(len(new_used), dtype=np.uint8),
        ])
        inferred_v = np.zeros(len(V_out), dtype=np.uint8)
        for v in new_used:
            if int(v) in inferred_set:
                inferred_v[int(v)] = 1
        Vmm_final = np.vstack([
            Vmm,
            Vw[np.asarray(new_used, dtype=np.int64)] if new_used else np.empty((0, 3)),
        ])
        if n_views is not None:
            nv_orig = np.asarray(n_views, dtype=np.uint8)
            n_views_out = np.concatenate([nv_orig, np.zeros(len(new_used), dtype=np.uint8)])
        else:
            n_views_out = None

    # ---- Step 10: per-defect smoothness and final record ---------------------------
    final_defects = []
    for di, rec in enumerate(defects):
        samples = defect_samples[di] if di < len(defect_samples) else {"new": [], "surrounding": []}
        new_final = []
        for v in samples.get("new", []):
            if int(v) in work_to_final:
                new_final.append(work_to_final[int(v)])
        surr_final = []
        for v in samples.get("surrounding", []):
            if int(v) in work_to_final:
                surr_final.append(work_to_final[int(v)])
        rec_clean = {k: v for k, v in rec.items() if not k.startswith("_")}
        rec_clean["repaired_smoothness_rms_mm"] = local_plane_rms_median(
            Vmm_final, new_final, radius=float(cfg["smoothness_radius_mm"])
        ) if new_final else 0.0
        rec_clean["surrounding_face_rms_mm"] = local_plane_rms_median(
            Vmm_final, surr_final, radius=float(cfg["smoothness_radius_mm"])
        ) if surr_final else 0.0
        final_defects.append(rec_clean)

    record["defects"] = final_defects
    record["methods_used"] = sorted(set(
        d.get("method") for d in final_defects if d.get("method")
    ))
    record["failed_defects"] = sum(1 for d in final_defects if d.get("failed"))
    record["n_vertices_in"] = int(n_orig)
    record["n_faces_in"] = int(n_faces_in)
    record["n_vertices_out"] = int(len(V_out))
    record["n_faces_out"] = int(len(F_out))
    # Count actually dropped/removed original faces:
    if removed_any:
        kept_face_count = int((face_origin_out == 0).sum())
        record["removed_faces_total"] = int(n_faces_in - kept_face_count)
        record["removed_vertices_total"] = int(n_orig - len(kept_orig))
    else:
        record["removed_faces_total"] = 0
        record["removed_vertices_total"] = 0
    rows = [_defect_row(record.get("input"), d) for d in final_defects]

    vertex_attrs = {
        "origin": origin_v.astype(np.uint8),
        "inferred_edge": inferred_v.astype(np.uint8),
    }
    if n_views_out is not None:
        vertex_attrs["n_views"] = np.asarray(n_views_out, dtype=np.uint8)
    face_attrs = {"origin": np.asarray(face_origin_out, dtype=np.uint8)}
    return {
        "V": V_out,
        "F": F_out,
        "vertex_attrs": vertex_attrs,
        "face_attrs": face_attrs,
        "record": record,
        "rows": rows,
        "failed": bool(any(d.get("failed") for d in final_defects)),
    }


def _orient_patch_faces(F_existing, T):
    """Reverse new triangles if their shared boundary edges follow existing faces.

    Agreement is counted ONLY against boundary edges of F_existing (undirected
    edges used by exactly 1 face in F_existing); interior edges are never used.
    """
    if len(T) == 0:
        return T
    edge_faces = defaultdict(list)
    for tri in F_existing:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append((u, v))
    boundary_dir = {}
    for key, directed in edge_faces.items():
        if len(directed) == 1:
            boundary_dir[key] = directed[0]
    same = 0
    opposite = 0
    for tri in T:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            ref_dir = boundary_dir.get(key)
            if ref_dir is None:
                continue
            if (u, v) == ref_dir:
                same += 1
            else:
                opposite += 1
    if same > opposite:
        return T[:, [0, 2, 1]].copy()
    return T


def _resolve_patch_edge_collisions(Vd, Fd, T_global, outline):
    """Split patch interior diagonals that collide with existing edges in Fd.

    Returns (Vd_new, T_new, added_vertex_ids).  Degenerate triangles are dropped.
    Interior diagonals of T_global (not edges of the cyclic outline) that already
    exist in Fd are split at their midpoint, preserving winding, until no interior
    diagonal collides.  The combined mesh must have no undirected edge with > 2
    incident faces and no duplicate directed halfedge (u, v); otherwise raises
    RuntimeError("non-manifold-patch-edge").
    """
    Vd_new = np.asarray(Vd, dtype=np.float64).reshape((-1, 3)).copy()
    Fd = np.asarray(Fd, dtype=np.int64).reshape((-1, 3))
    if T_global is None or len(T_global) == 0:
        T = np.empty((0, 3), dtype=np.int64)
    else:
        T = np.asarray(T_global, dtype=np.int64).reshape((-1, 3)).copy()
    if len(T):
        keep = (
            (T[:, 0] != T[:, 1])
            & (T[:, 1] != T[:, 2])
            & (T[:, 2] != T[:, 0])
        )
        T = T[keep]
    outline_ids = [int(x) for x in outline]
    outline_edges = set()
    for i in range(len(outline_ids)):
        u = outline_ids[i]
        v = outline_ids[(i + 1) % len(outline_ids)]
        outline_edges.add((u, v) if u < v else (v, u))

    fd_edge_counts = defaultdict(int)
    fd_directed = set()
    for tri in Fd:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            fd_edge_counts[key] += 1
            fd_directed.add((u, v))

    added_vertex_ids = []
    for _ in range(10000):
        if len(T) == 0:
            break
        t_edge_tris = defaultdict(list)
        for ti, tri in enumerate(T):
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                t_edge_tris[key].append(ti)
        target = None
        for key, tris in t_edge_tris.items():
            if key in outline_edges:
                continue
            if len(tris) != 2:
                continue
            u, v = key
            collides = (
                key in fd_edge_counts
                or (u, v) in fd_directed
                or (v, u) in fd_directed
            )
            if collides:
                target = key
                break
        if target is None:
            break
        u, v = target
        mid = len(Vd_new)
        midpoint = 0.5 * (Vd_new[u] + Vd_new[v])
        Vd_new = np.vstack([Vd_new, midpoint.reshape(1, 3)])
        added_vertex_ids.append(int(mid))
        tri_ids = set(t_edge_tris[target])
        new_tris = []
        for ti, tri in enumerate(T):
            if ti not in tri_ids:
                new_tris.append(tri)
                continue
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            cyc = [(a, b, c), (b, c, a), (c, a, b)]
            chosen = None
            for p, q, rr in cyc:
                if (p, q) == (u, v) or (p, q) == (v, u):
                    chosen = (p, q, rr)
                    break
            if chosen is None:
                new_tris.append(tri)
                continue
            p, q, rr = chosen
            new_tris.append([p, mid, rr])
            new_tris.append([mid, q, rr])
        T = np.asarray(new_tris, dtype=np.int64).reshape((-1, 3))

    all_faces = np.vstack([Fd, T]) if len(T) else Fd
    edge_counts = defaultdict(int)
    directed_counts = defaultdict(int)
    for tri in all_faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] += 1
            directed_counts[(u, v)] += 1
    for _key, cnt in edge_counts.items():
        if cnt > 2:
            raise RuntimeError("non-manifold-patch-edge")
    for _key, cnt in directed_counts.items():
        if cnt > 1:
            raise RuntimeError("non-manifold-patch-edge")
    return Vd_new, T, added_vertex_ids


def _primary_kind(comp_ids, removed_components):
    kinds = [removed_components[ci]["kind"] for ci in comp_ids if 0 <= ci < len(removed_components)]
    if "stub" in kinds:
        return "stub"
    if "closed-patch" in kinds:
        return "closed-patch"
    if "thin-fin" in kinds:
        return "thin-fin"
    return "hole"


def _aggregate_components(comp_ids, removed_components):
    out = {
        "n_vertices_removed": 0,
        "n_faces_removed": 0,
        "removed_area_mm2": 0.0,
        "protrusion_extent_mm": 0.0,
        "worst_height_removed_mm": 0.0,
        "large": False,
    }
    for ci in sorted(comp_ids):
        if ci < 0 or ci >= len(removed_components):
            continue
        st = removed_components[ci]["stats"]
        kind = removed_components[ci]["kind"]
        if kind == "stub":
            out["n_vertices_removed"] += int(st.get("n_vertices_removed", 0))
            out["n_faces_removed"] += int(st.get("n_faces_removed", 0))
            out["removed_area_mm2"] += float(st.get("removed_area_mm2", 0.0))
            out["protrusion_extent_mm"] = max(out["protrusion_extent_mm"], float(st.get("protrusion_extent_mm", 0.0)))
            out["worst_height_removed_mm"] = max(out["worst_height_removed_mm"], float(st.get("worst_height_removed_mm", 0.0)))
            out["large"] = bool(out["large"] or st.get("large", False))
        else:
            out["n_vertices_removed"] += int(st.get("n_vertices_removed", 0))
            out["n_faces_removed"] += int(st.get("n_faces_removed", 0))
            out["removed_area_mm2"] += float(st.get("removed_area_mm2", 0.0))
            out["protrusion_extent_mm"] = max(out["protrusion_extent_mm"], float(st.get("protrusion_extent_mm", 0.0)))
            out["large"] = bool(out["large"] or st.get("large", False))
    return out


def _base_defect_record(defect_id, kind, center, loop, Vw, rim_count, outcome,
                        failed=False, reason=None, perimeter=0.0, span=0.0,
                        surfaces=None, surface_kind=None, method=None):
    return {
        "id": int(defect_id),
        "kind": kind,
        "outcome": outcome,
        "failed": bool(failed),
        "reason": reason,
        "center_mm": [float(x) for x in np.asarray(center, dtype=np.float64).ravel()[:3]],
        "center": [float(x) for x in np.asarray(center, dtype=np.float64).ravel()[:3]],
        "n_surfaces": int(len(surfaces)) if surfaces is not None else 0,
        "surface_kind": surface_kind,
        "surfaces": [
            {
                "id": int(s.get("id", j)),
                "normal": [float(x) for x in s["n"]],
                "rms_mm": float(s.get("rms", 0.0)),
                "n_ring_vertices": int(s.get("n_ring_vertices", 0)),
            }
            for j, s in enumerate(surfaces or [])
        ],
        "rim_vertices": int(rim_count),
        "perimeter_mm": float(perimeter),
        "span_mm": float(span),
        "method": method,
        "n_vertices_removed": 0,
        "n_faces_removed": 0,
        "removed_area_mm2": 0.0,
        "protrusion_extent_mm": 0.0,
        "worst_height_removed_mm": 0.0,
        "area_added_mm2": 0.0,
        "inferred_edge_length_mm": 0.0,
        "bulge_before_mm": 0.0,
        "bulge_after_mm": 0.0,
        "dip_mm": 0.0,
        "repaired_smoothness_rms_mm": 0.0,
        "surrounding_face_rms_mm": 0.0,
        "large": bool(span > 8.0),
    }


def _defect_row(sherd, d):
    row = {
        "sherd": Path(sherd).stem if sherd else "",
        "defect_id": d.get("id"),
        "kind": d.get("kind"),
        "outcome": d.get("outcome"),
        "failed": d.get("failed"),
        "method": d.get("method"),
        "n_surfaces": d.get("n_surfaces"),
        "surface_kind": d.get("surface_kind"),
        "center_x_mm": (d.get("center_mm") or [None, None, None])[0],
        "center_y_mm": (d.get("center_mm") or [None, None, None])[1],
        "center_z_mm": (d.get("center_mm") or [None, None, None])[2],
        "rim_vertices": d.get("rim_vertices"),
        "perimeter_mm": d.get("perimeter_mm"),
        "span_mm": d.get("span_mm"),
        "n_vertices_removed": d.get("n_vertices_removed"),
        "n_faces_removed": d.get("n_faces_removed"),
        "removed_area_mm2": d.get("removed_area_mm2"),
        "protrusion_extent_mm": d.get("protrusion_extent_mm"),
        "worst_height_removed_mm": d.get("worst_height_removed_mm"),
        "area_added_mm2": d.get("area_added_mm2"),
        "inferred_edge_length_mm": d.get("inferred_edge_length_mm"),
        "bulge_before_mm": d.get("bulge_before_mm"),
        "bulge_after_mm": d.get("bulge_after_mm"),
        "dip_mm": d.get("dip_mm"),
        "repaired_smoothness_rms_mm": d.get("repaired_smoothness_rms_mm"),
        "surrounding_face_rms_mm": d.get("surrounding_face_rms_mm"),
        "large": d.get("large"),
        "reason": d.get("reason"),
    }
    return row


def _git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return None
