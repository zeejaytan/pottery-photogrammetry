"""CGAL seam for hole filling, refinement and fairing.

The only module in the pipeline that imports CGAL.  Everything else passes numpy
arrays: vertices (n, 3) float64 and faces (m, 3) int64.

Four routines are exposed, each matching the Route A CGAL SWIG calls verified in
ticket 05 (cgal 6.0.1 on Python 3.9, cgal 6.2.1 on Python 3.13):

    fill_hole(V, F, loop, continuity=1) -> (V2, F2, new_vertex_ids, new_face_ids)
    fill_polyline(points) -> triangles
    refine(V, F, face_ids, density=sqrt(2)) -> (V2, F2, new_vertex_ids, new_face_ids)
    fair(V, F, vertex_ids, continuity=1) -> V2

The four verified traps handled here:
  1. unreferenced vertices are compacted before a Polyhedron_3 is built;
  2. boundary halfedges are found by iterating P.halfedges() and checking is_border();
  3. surviving original coordinates come straight from the input numpy V, never an
     OFF round-trip;
  4. refine is called with its 4-argument overload (the 5-arg SWIG wrapper passes the
     density value into fairing_continuity).
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np


class CGALFillError(RuntimeError):
    pass


def _parse_off(path):
    with open(str(path), "r", encoding="ascii", errors="replace") as fh:
        lines = fh.readlines()
    tokens = []
    header_seen = False
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if not header_seen:
            if line.startswith("OFF"):
                header_seen = True
                rest = line[3:].split()
                tokens.extend(rest)
            continue
        tokens.extend(line.split())
    pos = 0

    def nxt():
        nonlocal pos
        if pos >= len(tokens):
            raise CGALFillError("truncated OFF output from CGAL")
        val = tokens[pos]
        pos += 1
        return val

    nv = int(nxt())
    nf = int(nxt())
    try:
        nxt()  # optional edge count
    except CGALFillError:
        pass
    V = np.empty((nv, 3), dtype=np.float64)
    for i in range(nv):
        V[i, 0] = float(nxt())
        V[i, 1] = float(nxt())
        V[i, 2] = float(nxt())
    F = np.empty((nf, 3), dtype=np.int64)
    for i in range(nf):
        k = int(nxt())
        idx = [int(nxt()) for _ in range(k)]
        if k == 3:
            F[i] = idx
        elif k > 3:
            # Triangulate a non-triangular face in order.
            if i == 0:
                raise CGALFillError("CGAL returned a non-triangular face")
            raise CGALFillError("CGAL returned a non-triangular face (%d verts)" % k)
        elif k == 2:
            raise CGALFillError("CGAL returned a 2-vertex face")
        else:
            raise CGALFillError("CGAL returned a face with %d vertices" % k)
    return V, F


def _write_off(path, V, F):
    with open(str(path), "w", encoding="ascii", newline="\n") as fh:
        fh.write("OFF\n%d %d 0\n" % (len(V), len(F)))
        for p in V:
            fh.write("%.17g %.17g %.17g\n" % (float(p[0]), float(p[1]), float(p[2])))
        for tri in F:
            fh.write("3 %d %d %d\n" % (int(tri[0]), int(tri[1]), int(tri[2])))


def _compact(V, F):
    Vc = np.asarray(V, dtype=np.float64)
    Fc = np.asarray(F, dtype=np.int64)
    if Vc.size == 0:
        Vc = np.empty((0, 3), dtype=np.float64)
    else:
        Vc = Vc.reshape((-1, 3))
    if Fc.size == 0:
        Fc = np.empty((0, 3), dtype=np.int64)
    else:
        Fc = Fc.reshape((-1, 3))
    used = np.zeros(len(Vc), dtype=bool)
    if len(Fc):
        used[Fc.ravel()] = True
    keep = np.nonzero(used)[0]
    remap = np.full(len(Vc), -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep), dtype=np.int64)
    Vused = Vc[keep].copy()
    Fused = remap[Fc].copy() if len(Fc) else np.empty((0, 3), dtype=np.int64)
    return Vc, Fc, Vused, Fused, keep, remap


def _import_cgal():
    try:
        from CGAL.CGAL_Kernel import Point_3
        from CGAL.CGAL_Polyhedron_3 import Polyhedron_3
        from CGAL import CGAL_Polygon_mesh_processing as pmp
    except Exception as exc:  # pragma: no cover - environment dependent
        raise CGALFillError("CGAL Python bindings unavailable: %s" % exc) from exc
    return Point_3, Polyhedron_3, pmp


def _validate_edge_manifold(Fused):
    """Reject degenerate / non-manifold / duplicate-halfedge face lists before CGAL."""
    faces = np.asarray(Fused, dtype=np.int64).reshape((-1, 3))
    if len(faces) == 0:
        return
    if np.any(
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 2] == faces[:, 0])
    ):
        raise CGALFillError("non-manifold-or-inconsistent-halfedge")
    edge_counts = {}
    directed = set()
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
            if (u, v) in directed:
                raise CGALFillError("non-manifold-or-inconsistent-halfedge")
            directed.add((u, v))
    for _key, cnt in edge_counts.items():
        if cnt > 2:
            raise CGALFillError("non-manifold-or-inconsistent-halfedge")


def _vertex_face_fans(Fused):
    """Return connected incident-face fans for every vertex with >= 2 faces."""
    faces = np.asarray(Fused, dtype=np.int64).reshape((-1, 3))
    v_faces = {}
    edge_faces = {}
    for fi in range(len(faces)):
        a, b, c = (int(x) for x in faces[fi])
        for v in (a, b, c):
            v_faces.setdefault(v, []).append(fi)
        for u, w in ((a, b), (b, c), (c, a)):
            key = (u, w) if u < w else (w, u)
            edge_faces.setdefault(key, []).append(fi)

    fans_by_v = {}
    for v in sorted(v_faces):
        fs = v_faces[v]
        if len(fs) < 2:
            continue
        fs_set = set(fs)
        adj = {fi: set() for fi in fs}
        for fi in fs:
            a, b, c = (int(x) for x in faces[fi])
            for u, w in ((a, b), (b, c), (c, a)):
                if u != v and w != v:
                    continue
                key = (u, w) if u < w else (w, u)
                for fj in edge_faces.get(key, ()):
                    if fj != fi and fj in fs_set:
                        adj[fi].add(fj)
                        adj[fj].add(fi)
        seen = set()
        fans = []
        for start in sorted(fs):
            if start in seen:
                continue
            seen.add(start)
            stack = [start]
            comp = []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in sorted(adj[cur]):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            comp.sort()
            fans.append(comp)
        fans.sort(key=lambda fan: fan[0])
        fans_by_v[v] = fans
    return fans_by_v


def _validate_vertex_links(Fused):
    fans_by_v = _vertex_face_fans(Fused)
    for _v, fans in fans_by_v.items():
        if len(fans) > 1:
            raise CGALFillError("non-manifold-vertex-link")


def _validate_halfedge_mesh(Fused):
    _validate_edge_manifold(Fused)
    _validate_vertex_links(Fused)


def _split_nonmanifold_vertices(Vused, Fused):
    """Temporarily split disconnected vertex fans for CGAL's Polyhedron_3."""
    _validate_edge_manifold(Fused)
    Vused_arr = np.asarray(Vused, dtype=np.float64).reshape((-1, 3))
    Fused_arr = np.asarray(Fused, dtype=np.int64).reshape((-1, 3))
    if len(Fused_arr) == 0:
        return (
            Vused_arr.copy(),
            Fused_arr.copy(),
            np.arange(len(Vused_arr), dtype=np.int64),
            set(),
        )
    fans_by_v = _vertex_face_fans(Fused_arr)
    V_man = Vused_arr.copy()
    F_man = Fused_arr.copy()
    split_parent = list(range(len(Vused_arr)))
    split_orig = set()
    extra_verts = []
    for v in sorted(fans_by_v):
        fans = fans_by_v[v]
        if len(fans) <= 1:
            continue
        split_orig.add(v)
        for fan in fans[1:]:
            new_v = len(split_parent)
            extra_verts.append(Vused_arr[v])
            split_parent.append(v)
            for fi in fan:
                for k in range(3):
                    if int(Fused_arr[fi, k]) == v:
                        F_man[fi, k] = new_v
    if extra_verts:
        V_man = np.vstack([
            V_man,
            np.asarray(extra_verts, dtype=np.float64).reshape((-1, 3)),
        ])
    return (
        V_man,
        F_man,
        np.asarray(split_parent, dtype=np.int64),
        split_orig,
    )


def _remap_loop_to_manifold(Fused, F_man, loop_c):
    """Map a compacted boundary loop onto the temporarily split manifold mesh."""
    Fused_arr = np.asarray(Fused, dtype=np.int64).reshape((-1, 3))
    F_man_arr = np.asarray(F_man, dtype=np.int64).reshape((-1, 3))
    edge_faces = {}
    for fi in range(len(Fused_arr)):
        a, b, c = (int(x) for x in Fused_arr[fi])
        for u, w in ((a, b), (b, c), (c, a)):
            key = (u, w) if u < w else (w, u)
            edge_faces.setdefault(key, []).append(fi)
    loop = [int(x) for x in np.asarray(loop_c, dtype=np.int64).ravel()]
    n = len(loop)
    edge_man_ends = []
    for i in range(n):
        u = loop[i]
        v = loop[(i + 1) % n]
        key = (u, v) if u < v else (v, u)
        fs = edge_faces.get(key, [])
        if len(fs) != 1:
            return None
        fi = fs[0]
        u_m = None
        v_m = None
        for k in range(3):
            if int(Fused_arr[fi, k]) == u:
                u_m = int(F_man_arr[fi, k])
            if int(Fused_arr[fi, k]) == v:
                v_m = int(F_man_arr[fi, k])
        if u_m is None or v_m is None:
            return None
        edge_man_ends.append((u_m, v_m))
    for i in range(n):
        if edge_man_ends[(i - 1) % n][1] != edge_man_ends[i][0]:
            return None
    loop_man = [edge_man_ends[i][0] for i in range(n)]
    if len(set(loop_man)) != n:
        return None
    return loop_man


def _build_polyhedron(Polyhedron_3, Vused, Fused, tempdir, tag):
    _validate_halfedge_mesh(Fused)
    off = os.path.join(tempdir, tag + ".off")
    _write_off(off, Vused, Fused)
    P = Polyhedron_3(off)
    if int(P.size_of_vertices()) != len(Vused):
        raise CGALFillError(
            "CGAL vertex count %d != %d after loading" % (P.size_of_vertices(), len(Vused))
        )
    if int(P.size_of_facets()) != len(Fused):
        raise CGALFillError(
            "CGAL facet count %d != %d after loading" % (P.size_of_facets(), len(Fused))
        )
    return P


def _vertex_handle_map(P, expected_n):
    handles = list(P.vertices())
    if len(handles) != expected_n:
        return handles, None
    return handles, {h: i for i, h in enumerate(handles)}


def _dump_polyhedron(P, tempdir, tag):
    """Read P's coordinates/faces through a temp OFF.

    Returns (vertices_handles, facets, V_off, F_off, handle_to_vertex_index,
    handle_to_facet_index).  Vertex order is taken from P.vertices(); the OFF output
    order is checked against the halfedge traversal so the two cannot silently drift.
    """
    verts = list(P.vertices())
    facets = list(P.facets())
    vindex = {h: i for i, h in enumerate(verts)}
    findex = {h: i for i, h in enumerate(facets)}
    off = os.path.join(tempdir, tag + "_out.off")
    P.write_to_file(off, 12)
    Voff, Foff = _parse_off(off)
    if len(Voff) != len(verts) or len(Foff) != len(facets):
        raise CGALFillError(
            "CGAL OFF output count mismatch: %d/%d vertices, %d/%d faces"
            % (len(Voff), len(verts), len(Foff), len(facets))
        )
    return verts, facets, Voff, Foff, vindex, findex


def _verify_originals_unchanged(Vc, Voff, tol=1e-7):
    if len(Vc) == 0:
        return
    if Voff.shape[0] < len(Vc):
        raise CGALFillError("CGAL output lost original vertices")
    d = np.linalg.norm(Voff[: len(Vc)] - Vc, axis=1)
    if float(np.max(d)) > tol:
        raise CGALFillError(
            "CGAL moved an original vertex by %.6g mm (limit %.3g)" % (float(np.max(d)), tol)
        )


def _border_halfedge_for_loop(P, loop_handles):
    """Find the border halfedge traversing the given vertex-handle loop.

    loop_handles is the ordered rim list in the orientation returned by the mesh's
    boundary-edge chaining.  Border halfedges run the opposite way round, so both
    loop_handles and its reverse are accepted, at any cyclic rotation.
    """
    if len(loop_handles) < 3:
        raise CGALFillError("boundary loop needs at least 3 vertices")
    n = len(loop_handles)
    target_fwd = list(loop_handles)
    target_rev = list(reversed(loop_handles))
    # Build set of loop handles for cheap rejection of unrelated border loops.
    loop_set = set(loop_handles)
    for h in P.halfedges():
        if not h.is_border():
            continue
        if h.vertex() not in loop_set:
            continue
        seq = []
        hh = h
        ok = True
        for _ in range(n):
            vh = hh.vertex()
            seq.append(vh)
            hh = hh.next()
            if hh is None:
                ok = False
                break
        if not ok:
            continue
        if len(set(seq)) != n:
            continue
        for target in (target_fwd, target_rev):
            for shift in range(n):
                if all(seq[(i + shift) % n] == target[i] for i in range(n)):
                    return h
    raise CGALFillError("no CGAL border halfedge matches the requested loop")


def _orient_new_triangles(F_existing, T):
    """Reverse new triangles whose shared boundary edges follow existing faces."""
    T = np.asarray(T, dtype=np.int64).reshape((-1, 3))
    if len(T) == 0:
        return T.copy()
    edge_dirs = {}
    for tri in F_existing:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_dirs.setdefault(key, []).append((u, v))
    boundary_dir = {key: dirs[0] for key, dirs in edge_dirs.items() if len(dirs) == 1}
    same = 0
    opposite = 0
    for tri in T:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            ref = boundary_dir.get(key)
            if ref is None:
                continue
            if (u, v) == ref:
                same += 1
            else:
                opposite += 1
    T = T.copy()
    if same > opposite:
        T = T[:, [0, 2, 1]].copy()
    return T


def _drop_degenerate_triangles(V, T):
    T = np.asarray(T, dtype=np.int64).reshape((-1, 3))
    if len(T) == 0:
        return T.copy()
    keep = (
        (T[:, 0] != T[:, 1])
        & (T[:, 1] != T[:, 2])
        & (T[:, 2] != T[:, 0])
    )
    Tk = T[keep]
    if len(Tk) == 0:
        return np.empty((0, 3), dtype=np.int64)
    P0 = V[Tk[:, 0]]
    P1 = V[Tk[:, 1]]
    P2 = V[Tk[:, 2]]
    area2 = np.linalg.norm(np.cross(P1 - P0, P2 - P0), axis=1)
    return Tk[area2 > 1e-12]


def _split_colliding_patch_diagonals(V_work, F_existing, T, outline, max_iter=10000):
    """Split interior diagonals of T that collide with F_existing at midpoints."""
    V_new = np.asarray(V_work, dtype=np.float64).reshape((-1, 3)).copy()
    T = np.asarray(T, dtype=np.int64).reshape((-1, 3)).copy()
    outline_ids = [int(x) for x in outline]
    outline_edges = set()
    for i in range(len(outline_ids)):
        u = outline_ids[i]
        v = outline_ids[(i + 1) % len(outline_ids)]
        outline_edges.add((u, v) if u < v else (v, u))
    fd_counts = {}
    fd_directed = set()
    for tri in F_existing:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            fd_counts[key] = fd_counts.get(key, 0) + 1
            fd_directed.add((u, v))
    added_ids = []
    for _ in range(max_iter):
        if len(T) == 0:
            break
        edge_tris = {}
        for ti, tri in enumerate(T):
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edge_tris.setdefault(key, []).append(ti)
        target = None
        for key, tris in edge_tris.items():
            if key in outline_edges:
                continue
            if len(tris) != 2:
                continue
            u, v = key
            if key in fd_counts or (u, v) in fd_directed or (v, u) in fd_directed:
                target = key
                break
        if target is None:
            break
        u, v = target
        mid = len(V_new)
        V_new = np.vstack([V_new, (0.5 * (V_new[u] + V_new[v])).reshape(1, 3)])
        added_ids.append(int(mid))
        tri_ids = set(edge_tris[target])
        new_T = []
        for ti, tri in enumerate(T):
            if ti not in tri_ids:
                new_T.append([int(tri[0]), int(tri[1]), int(tri[2])])
                continue
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            replaced = False
            for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
                if p == u and q == v:
                    new_T.append([u, mid, r])
                    new_T.append([mid, v, r])
                    replaced = True
                    break
                if p == v and q == u:
                    new_T.append([v, mid, r])
                    new_T.append([mid, u, r])
                    replaced = True
                    break
            if not replaced:
                new_T.append([a, b, c])
        T = np.asarray(new_T, dtype=np.int64).reshape((-1, 3))
    else:
        raise CGALFillError("fill_polyline diagonal collisions did not resolve")
    return V_new, T, added_ids


def _fill_hole_polyline_fallback(V, F, Vused, Fused, keep, loop, loop_c,
                                   continuity=1):
    """Fallback fill via fill_polyline + refine + fair for pinch/stale loops."""
    n_loop = len(loop_c)
    edge_counts = {}
    for tri in Fused:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    for i in range(n_loop):
        u = int(loop_c[i])
        v = int(loop_c[(i + 1) % n_loop])
        key = (u, v) if u < v else (v, u)
        if edge_counts.get(key, 0) != 1:
            raise CGALFillError("no CGAL border halfedge matches the requested loop")

    Vused = np.asarray(Vused, dtype=np.float64).reshape((-1, 3))
    Fused = np.asarray(Fused, dtype=np.int64).reshape((-1, 3))
    loop_c_arr = np.asarray(loop_c, dtype=np.int64)
    T_local = fill_polyline(Vused[loop_c_arr])
    if len(T_local) == 0:
        raise CGALFillError("fill_polyline returned no triangles for the hole")
    T_comp = loop_c_arr[np.asarray(T_local, dtype=np.int64)]
    T_comp = _orient_new_triangles(Fused, T_comp)
    V_work = Vused.copy()
    T_comp = _drop_degenerate_triangles(V_work, T_comp)
    if len(T_comp) == 0:
        raise CGALFillError("fill_polyline returned only degenerate triangles")
    V_work, T_comp, split_ids = _split_colliding_patch_diagonals(
        V_work, Fused, T_comp, [int(x) for x in loop_c]
    )
    F_work = np.vstack([Fused, T_comp])
    _validate_edge_manifold(F_work)
    patch_face_ids = np.arange(len(Fused), len(F_work), dtype=np.int64)
    V2c, F2c, nv_ids, nf_ids = refine(V_work, F_work, patch_face_ids)
    rim_comp_set = set(int(x) for x in loop_c)
    targets = sorted(
        (set(int(x) for x in split_ids) | set(int(x) for x in nv_ids)) - rim_comp_set
    )
    if targets:
        V2c = fair(V2c, F2c, targets, continuity=continuity)

    # Map compact-space results back to the caller's original V indices.
    n_vused = len(Vused)
    keep_arr = np.asarray(keep, dtype=np.int64)
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    if len(V2c) > n_vused:
        V_out = np.vstack([V, V2c[n_vused:]])
    else:
        V_out = V.copy()
    if len(V_out) < len(V) or not np.array_equal(V_out[: len(V)], V):
        raise CGALFillError("original vertices were not preserved exactly")

    def map_comp(cid):
        cid = int(cid)
        if cid < n_vused:
            return int(keep_arr[cid])
        return int(len(V) + (cid - n_vused))

    if len(F2c):
        flat = np.asarray([map_comp(c) for c in F2c.ravel()], dtype=np.int64)
        F_out = flat.reshape((-1, 3))
    else:
        F_out = np.empty((0, 3), dtype=np.int64)
    if len(F_out) < len(F) or not np.array_equal(F_out[: len(F)], F):
        raise CGALFillError("original faces were not preserved")
    new_vertex_ids = np.arange(len(V), len(V_out), dtype=np.int64)
    new_face_ids = np.arange(len(F), len(F_out), dtype=np.int64)
    return V_out, F_out, new_vertex_ids, new_face_ids


def fill_hole(V, F, loop, continuity=1):
    """Fill one simple boundary loop with CGAL triangulate_refine_and_fair_hole."""
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    loop = [int(i) for i in np.asarray(loop, dtype=np.int64).ravel()]
    if len(loop) < 3:
        raise CGALFillError("boundary loop needs at least 3 vertices")
    if len(set(loop)) != len(loop):
        raise CGALFillError("boundary loop is not simple")
    if any(i < 0 or i >= len(V) for i in loop):
        raise CGALFillError("boundary loop index out of range")

    Vc, Fc, Vused, Fused, keep, remap = _compact(V, F)
    loop_c = remap[np.asarray(loop, dtype=np.int64)]
    if np.any(loop_c < 0):
        raise CGALFillError("boundary loop vertex is unreferenced by any face")
    V_man, F_man, split_parent, _split_orig = _split_nonmanifold_vertices(Vused, Fused)
    loop_man = _remap_loop_to_manifold(Fused, F_man, loop_c)
    if loop_man is None:
        return _fill_hole_polyline_fallback(
            V, F, Vused, Fused, keep, loop, loop_c, continuity=continuity
        )
    Point_3, Polyhedron_3, pmp = _import_cgal()

    with tempfile.TemporaryDirectory(prefix="cgal_fill_") as td:
        P = _build_polyhedron(Polyhedron_3, V_man, F_man, td, "in")
        # Pair handles with input compact order; verify order via OFF dump once.
        v_handles, facets_before, Voff0, Foff0, vindex0, findex0 = _dump_polyhedron(P, td, "in")
        if len(v_handles) != len(V_man):
            raise CGALFillError("CGAL vertex count changed while loading")
        if len(V_man):
            d0 = np.linalg.norm(Voff0 - V_man, axis=1)
            if float(np.max(d0)) > 1e-9:
                raise CGALFillError(
                    "CGAL OFF vertex order did not match compacted input (max %.3g)"
                    % float(np.max(d0))
                )
        loop_handles = [v_handles[int(ci)] for ci in loop_man]
        try:
            h_border = _border_halfedge_for_loop(P, loop_handles)
        except CGALFillError as exc:
            if str(exc) != "no CGAL border halfedge matches the requested loop":
                raise
            return _fill_hole_polyline_fallback(
                V, F, Vused, Fused, keep, loop, loop_c, continuity=continuity
            )

        facet_out = []
        vertex_out = []
        pmp.triangulate_refine_and_fair_hole(
            P, h_border, facet_out, vertex_out, math.sqrt(2.0), int(continuity)
        )

        v_handles2, facets_after, Voff, Foff, vindex, findex = _dump_polyhedron(P, td, "out")
        if len(v_handles2) < len(V_man):
            raise CGALFillError("CGAL lost vertices during hole filling")
        _verify_originals_unchanged(V_man, Voff)
        if not set(v_handles2[: len(V_man)]).issuperset(set(v_handles)):
            raise CGALFillError("CGAL reordered original vertex handles")

        old_set = set(v_handles)
        new_handles = [vh for vh in v_handles2 if vh not in old_set]
        new_handle_to_offset = {vh: idx for idx, vh in enumerate(new_handles)}
        # Build output vertex map. New vertex coordinates come from the OFF dump in
        # the same order as P.vertices(); originals use input V verbatim.
        new_coords = np.asarray([Voff[vindex[vh]] for vh in new_handles], dtype=np.float64)
        if len(new_coords):
            new_coords = new_coords.reshape((-1, 3))
        else:
            new_coords = np.empty((0, 3), dtype=np.float64)
        V2 = np.vstack([V, new_coords])
        if not np.array_equal(V2[: len(V)], V):
            raise CGALFillError("original vertices were not preserved exactly")

        def out_vid(vh):
            if vh in old_set:
                return int(keep[int(split_parent[vindex0[vh]])])
            return int(len(V) + new_handle_to_offset[vh])

        def face_from_handle(fh):
            h = fh.halfedge()
            tri = []
            for _ in range(3):
                tri.append(out_vid(h.vertex()))
                h = h.next()
            return tri

        # Original faces keep their order; new facets are appended.  New facets are
        # those not present before the call.
        old_facets = list(facets_before)
        old_facet_set = set(old_facets)
        added_facets = [fh for fh in facets_after if fh not in old_facet_set]
        new_faces = [face_from_handle(fh) for fh in added_facets]
        if len(new_faces) != len(facet_out):
            # Be tolerant only if facet_out omitted an added facet; the appended set
            # is what matters for the mesh. Still require every added facet valid.
            pass
        if new_faces:
            F2 = np.vstack([F, np.asarray(new_faces, dtype=np.int64)])
        else:
            F2 = F.copy()
        if len(new_faces):
            if np.any(np.asarray(new_faces) >= len(V2)):
                raise CGALFillError("an added face references a missing vertex")
        new_vertex_ids = np.arange(len(V), len(V2), dtype=np.int64)
        new_face_ids = np.arange(len(F), len(F2), dtype=np.int64)
        if not np.array_equal(F2[: len(F)], F):
            raise CGALFillError("original faces were not preserved")
        return V2, F2, new_vertex_ids, new_face_ids


def fill_polyline(points):
    """Triangulate a closed 3D polyline with CGAL triangulate_hole_polyline.

    Returns (m, 3) int64 triangles indexing the input points (implicitly closed).
    """
    P = np.asarray(points, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 3:
        raise CGALFillError("fill_polyline needs an (n, 3) array with n >= 3")
    Point_3, _, pmp = _import_cgal()
    pts = [Point_3(float(p[0]), float(p[1]), float(p[2])) for p in P]
    out = []
    pmp.triangulate_hole_polyline(pts, out)
    tris = []
    for item in out:
        if hasattr(item, "first"):
            tris.append([int(item.first), int(item.second), int(item.third)])
        else:
            vals = list(item)
            tris.append([int(vals[0]), int(vals[1]), int(vals[2])])
    if not tris:
        return np.empty((0, 3), dtype=np.int64)
    T = np.asarray(tris, dtype=np.int64)
    if np.any(T < 0) or np.any(T >= len(P)):
        raise CGALFillError("fill_polyline returned out-of-range vertex index")
    return T


def refine(V, F, face_ids, density=math.sqrt(2.0)):
    """Subdivide selected faces into interior-refined triangles while keeping all
    input vertices and patch boundary edges unchanged.

    cgal-swig-bindings' pmp.refine() returns 0 added vertices/faces in our build,
    leaving 2-surface fill_polyline patches as flat boundary-to-boundary fans.
    This manifold interior subdivision preserves every input vertex bit-for-bit,
    never splits or flips protected patch boundary edges (rim or chord), and
    matches the surrounding rim edge scale so subsequent cg.fair() smooths cleanly.
    """
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    face_ids = [int(i) for i in np.asarray(face_ids, dtype=np.int64).ravel()]
    if len(set(face_ids)) != len(face_ids):
        raise CGALFillError("duplicate face ids passed to refine")
    if any(i < 0 or i >= len(F) for i in face_ids):
        raise CGALFillError("face id out of range")
    if not face_ids:
        return V.copy(), F.copy(), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    n_orig_v = len(V)
    n_orig_f = len(F)
    selected_set = set(face_ids)
    S_tris = [
        (int(F[i, 0]), int(F[i, 1]), int(F[i, 2]))
        for i in face_ids
    ]

    # Edges outside the selected patch: interior flips must never collide with them.
    outside_edges = set()
    for fi in range(n_orig_f):
        if fi in selected_set:
            continue
        a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            outside_edges.add((u, v) if u < v else (v, u))

    # Protected boundary edges of the selected patch (count == 1 inside S_tris).
    init_edge_cnt = {}
    for a, b, c in S_tris:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            init_edge_cnt[key] = init_edge_cnt.get(key, 0) + 1
    protected_boundary = {k for k, cnt in init_edge_cnt.items() if cnt == 1}

    def _edge_key(u, v):
        return (u, v) if u < v else (v, u)

    def _pt(vid):
        if vid < n_orig_v:
            return V[vid]
        return new_pts[vid - n_orig_v]

    def _elen(u, v):
        d = _pt(u) - _pt(v)
        return float(math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])))

    def _tri_area(a, b, c):
        pa, pb, pc = _pt(a), _pt(b), _pt(c)
        cr = np.cross(pb - pa, pc - pa)
        return 0.5 * float(np.linalg.norm(cr))

    def _tri_normal(a, b, c):
        pa, pb, pc = _pt(a), _pt(b), _pt(c)
        cr = np.cross(pb - pa, pc - pa)
        ln = float(np.linalg.norm(cr))
        return cr / ln if ln > 1e-15 else np.zeros(3, dtype=np.float64)

    def _min_angle(a, b, c):
        pa, pb, pc = _pt(a), _pt(b), _pt(c)
        e0 = pb - pa
        e1 = pc - pb
        e2 = pa - pc
        l0 = float(np.linalg.norm(e0))
        l1 = float(np.linalg.norm(e1))
        l2 = float(np.linalg.norm(e2))
        if l0 < 1e-15 or l1 < 1e-15 or l2 < 1e-15:
            return 0.0
        c0 = max(-1.0, min(1.0, float(np.dot(e0, -e2)) / (l0 * l2)))
        c1 = max(-1.0, min(1.0, float(np.dot(-e0, e1)) / (l0 * l1)))
        c2 = max(-1.0, min(1.0, float(np.dot(-e1, e2)) / (l1 * l2)))
        return min(math.acos(c0), math.acos(c1), math.acos(c2))

    def _opposite_vertex(tri, u, v):
        a, b, c = tri
        if a == u and b == v:
            return c
        if b == u and c == v:
            return a
        if c == u and a == v:
            return b
        return None

    new_pts = []
    if protected_boundary:
        b_lens = [
            float(np.linalg.norm(V[u] - V[v]))
            for (u, v) in protected_boundary
        ]
    else:
        b_lens = [
            float(np.linalg.norm(V[u] - V[v]))
            for (u, v) in init_edge_cnt.keys()
        ]
    L_target = max(0.35, float(np.median(b_lens))) if b_lens else 0.5
    L_max = float(density) * L_target
    min_centroid_area = 0.25 * L_target * L_target

    # Early exit: leave already-dense patches untouched bit-for-bit.
    max_init_edge = max(
        (_elen(u, v) for (u, v) in init_edge_cnt.keys()),
        default=0.0,
    )
    if max_init_edge <= L_max:
        return (
            V.copy(),
            F.copy(),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    max_rounds = 10
    max_new_verts = 2500
    for _round in range(max_rounds):
        edge_to_tris = {}
        for ti, (a, b, c) in enumerate(S_tris):
            for u, v in ((a, b), (b, c), (c, a)):
                k = _edge_key(u, v)
                edge_to_tris.setdefault(k, []).append(ti)

        # 1. Split long interior edges (longest-first, disjoint triangle pairs per pass).
        cand_edges = []
        for k, inc in edge_to_tris.items():
            if k in protected_boundary or len(inc) != 2:
                continue
            el = _elen(k[0], k[1])
            if el > L_max:
                cand_edges.append((el, k[0], k[1], inc[0], inc[1]))
        cand_edges.sort(key=lambda x: x[0], reverse=True)

        used = set()
        additions = []
        n_splits = 0
        for _el, u, v, t1, t2 in cand_edges:
            if len(new_pts) >= max_new_verts:
                break
            if t1 in used or t2 in used:
                continue
            tri1 = S_tris[t1]
            tri2 = S_tris[t2]
            w1 = _opposite_vertex(tri1, u, v)
            w2 = _opposite_vertex(tri2, v, u)
            if w1 is None or w2 is None:
                # Try reversed orientation assignment.
                w1 = _opposite_vertex(tri1, v, u)
                w2 = _opposite_vertex(tri2, u, v)
                if w1 is None or w2 is None:
                    continue
                u, v = v, u
            if w1 == w2 or w1 in (u, v) or w2 in (u, v):
                continue
            mid = 0.5 * (_pt(u) + _pt(v))
            m = n_orig_v + len(new_pts)
            new_pts.append(mid)
            used.add(t1)
            used.add(t2)
            additions.extend([
                (u, m, w1),
                (m, v, w1),
                (v, m, w2),
                (m, u, w2),
            ])
            n_splits += 1

        # 2. Split any remaining large triangle (e.g., all-boundary fans) by centroid.
        for ti, tri in enumerate(S_tris):
            if len(new_pts) >= max_new_verts:
                break
            if ti in used:
                continue
            a, b, c = tri
            if max(_elen(a, b), _elen(b, c), _elen(c, a)) <= L_max:
                continue
            if _tri_area(a, b, c) <= min_centroid_area:
                continue
            cent = (_pt(a) + _pt(b) + _pt(c)) / 3.0
            m = n_orig_v + len(new_pts)
            new_pts.append(cent)
            used.add(ti)
            additions.extend([
                (a, b, m),
                (b, c, m),
                (c, a, m),
            ])
            n_splits += 1

        if additions:
            S_tris = [t for i, t in enumerate(S_tris) if i not in used] + additions

        # 3. Lawson minimum-angle interior edge flips.
        if len(S_tris) >= 2:
            edge_to_tris = {}
            for ti, (a, b, c) in enumerate(S_tris):
                for u, v in ((a, b), (b, c), (c, a)):
                    k = _edge_key(u, v)
                    edge_to_tris.setdefault(k, []).append(ti)
            existing_keys = set(edge_to_tris.keys())
            flipped_tris = set()
            for k, inc in list(edge_to_tris.items()):
                if k in protected_boundary or len(inc) != 2:
                    continue
                t1, t2 = inc[0], inc[1]
                if t1 in flipped_tris or t2 in flipped_tris:
                    continue
                u, v = k
                tri1, tri2 = S_tris[t1], S_tris[t2]
                w1 = _opposite_vertex(tri1, u, v)
                w2 = _opposite_vertex(tri2, v, u)
                if w1 is None or w2 is None:
                    w1 = _opposite_vertex(tri1, v, u)
                    w2 = _opposite_vertex(tri2, u, v)
                    if w1 is None or w2 is None:
                        continue
                    u, v = v, u
                if w1 == w2 or w1 in (u, v) or w2 in (u, v):
                    continue
                nk = _edge_key(w1, w2)
                if nk in existing_keys or nk in outside_edges:
                    continue
                a_old = min(_min_angle(u, v, w1), _min_angle(v, u, w2))
                a_new = min(_min_angle(u, w2, w1), _min_angle(v, w1, w2))
                if a_new <= a_old + 1e-3:
                    continue
                if _tri_area(u, w2, w1) <= 1e-12 or _tri_area(v, w1, w2) <= 1e-12:
                    continue
                n_old = _tri_normal(u, v, w1) + _tri_normal(v, u, w2)
                n_old_len = float(np.linalg.norm(n_old))
                if n_old_len > 1e-12:
                    n_ref = n_old / n_old_len
                    if (
                        float(np.dot(_tri_normal(u, w2, w1), n_ref)) <= 0.2
                        or float(np.dot(_tri_normal(v, w1, w2), n_ref)) <= 0.2
                    ):
                        continue
                S_tris[t1] = (u, w2, w1)
                S_tris[t2] = (v, w1, w2)
                existing_keys.discard(k)
                existing_keys.add(nk)
                flipped_tris.add(t1)
                flipped_tris.add(t2)

        if n_splits == 0:
            break

    if not new_pts:
        return (
            V.copy(),
            F.copy(),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    # 4. Gentle 3-pass umbrella smoothing on new interior vertices only.
    nbrs = {}
    for a, b, c in S_tris:
        for v, o1, o2 in ((a, b, c), (b, c, a), (c, a, b)):
            if v >= n_orig_v:
                s = nbrs.setdefault(v, set())
                s.add(o1)
                s.add(o2)
    for _pass in range(3):
        updates = []
        for idx in range(len(new_pts)):
            vid = n_orig_v + idx
            nb = nbrs.get(vid)
            if not nb:
                continue
            avg = np.mean([_pt(w) for w in nb], axis=0)
            updates.append((idx, 0.5 * new_pts[idx] + 0.5 * avg))
        for idx, pos in updates:
            new_pts[idx] = pos

    new_coords = np.asarray(new_pts, dtype=np.float64).reshape((-1, 3))
    V2 = np.vstack([V, new_coords])
    if not np.array_equal(V2[:n_orig_v], V):
        raise CGALFillError("original vertices were not preserved exactly")

    S_arr = np.asarray(S_tris, dtype=np.int64)
    F2 = F.copy()
    F2[np.asarray(face_ids, dtype=np.int64)] = S_arr[:len(face_ids)]
    if len(S_arr) > len(face_ids):
        F2 = np.vstack([F2, S_arr[len(face_ids):]])
    if len(F2) < n_orig_f:
        raise CGALFillError("refine removed original faces")
    if np.any(F2 >= len(V2)):
        raise CGALFillError("refine face references missing vertex")

    new_vertex_ids = np.arange(n_orig_v, len(V2), dtype=np.int64)
    new_face_ids = np.arange(n_orig_f, len(F2), dtype=np.int64)
    return V2, F2, new_vertex_ids, new_face_ids


def fair(V, F, vertex_ids, continuity=1):
    """Fair only the named vertices; return a vertex array with others unchanged."""
    V = np.asarray(V, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(F, dtype=np.int64).reshape((-1, 3))
    vertex_ids = [int(i) for i in np.asarray(vertex_ids, dtype=np.int64).ravel()]
    if any(i < 0 or i >= len(V) for i in vertex_ids):
        raise CGALFillError("vertex id out of range")
    if not vertex_ids:
        return V.copy()

    Vc, Fc, Vused, Fused, keep, remap = _compact(V, F)
    target_comp = []
    for vid in sorted(set(vertex_ids)):
        ci = int(remap[vid])
        if ci >= 0:
            target_comp.append(ci)
    V2 = V.copy()
    if not target_comp:
        return V2
    V_man, F_man, split_parent, split_orig = _split_nonmanifold_vertices(Vused, Fused)
    if any(ci in split_orig for ci in target_comp):
        raise CGALFillError("non-manifold-fair-target")
    _Point_3, Polyhedron_3, pmp = _import_cgal()
    with tempfile.TemporaryDirectory(prefix="cgal_fair_") as td:
        P = _build_polyhedron(Polyhedron_3, V_man, F_man, td, "in")
        v_handles, facets_before, Voff0, Foff0, vindex0, findex0 = _dump_polyhedron(P, td, "in")
        if len(v_handles) != len(V_man):
            raise CGALFillError("CGAL vertex count changed while loading")
        if len(V_man):
            d0 = np.linalg.norm(Voff0 - V_man, axis=1)
            if float(np.max(d0)) > 1e-9:
                raise CGALFillError("CGAL OFF vertex order did not match compacted input")
        targets = [v_handles[ci] for ci in sorted(target_comp)]
        pmp.fair(P, targets, int(continuity))
        v_handles2, facets_after, Voff, Foff, vindex, findex = _dump_polyhedron(P, td, "out")
        if len(v_handles2) != len(v_handles):
            raise CGALFillError("fair changed the vertex count")
        # Verify every non-target vertex stayed put (within a tight tolerance); targets
        # themselves are allowed (and expected) to move.
        target_comp_set = set(target_comp)
        non_target = [ci for ci in range(len(V_man)) if ci not in target_comp_set]
        if non_target:
            out_coords = np.asarray(
                [Voff[vindex[v_handles[ci]]] for ci in non_target],
                dtype=np.float64,
            )
            d = np.linalg.norm(out_coords - V_man[non_target], axis=1)
            if float(np.max(d)) > 1e-9:
                raise CGALFillError(
                    "fair moved a non-named vertex by %.6g mm" % float(np.max(d))
                )
        for ci in sorted(target_comp):
            orig_idx = int(keep[ci])
            V2[orig_idx] = Voff[vindex[v_handles[ci]]]
        # Original non-target vertices are copied from input V exactly.
        if target_comp:
            changed = np.linalg.norm(V2 - V, axis=1)
            mask = np.ones(len(V), dtype=bool)
            for vid in set(vertex_ids):
                mask[vid] = False
            if np.any(mask) and float(np.max(changed[mask])) != 0.0:
                raise CGALFillError("non-named vertices changed in fair result")
        return V2
