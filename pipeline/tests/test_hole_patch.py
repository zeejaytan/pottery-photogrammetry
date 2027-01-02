"""Unittest suite for the clamp-hole/stub/closed-patch repair step (ticket 03).

Run with:
    python -m unittest discover -s pipeline/tests -p test_hole_patch.py -v
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from lib import defect_detect as dd  # noqa: E402
from lib import hole_patch as hp  # noqa: E402
from lib import cgal_fill as cg  # noqa: E402

CLI = PIPELINE / "bin" / "patch_clamp_holes.py"


def sphere(subdiv=5, radius=40.0):
    m = trimesh.creation.icosphere(subdivisions=subdiv)
    V = np.asarray(m.vertices, dtype=np.float64) * radius
    F = np.asarray(m.faces, dtype=np.int64)
    return V, F


def write_ply(path, V, F, vertex_attributes=None, face_attributes=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = trimesh.Trimesh(vertices=np.asarray(V, dtype=np.float64),
                        faces=np.asarray(F, dtype=np.int64), process=False)
    if vertex_attributes:
        m.vertex_attributes = {k: np.asarray(v) for k, v in vertex_attributes.items()}
    if face_attributes:
        m.face_attributes = {k: np.asarray(v) for k, v in face_attributes.items()}
    m.export(str(path), file_type="ply")


def run_cli(args, check=False):
    cmd = [sys.executable, str(CLI)] + list(args)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    if check and proc.returncode != 0:
        raise AssertionError("CLI failed (%d): %s\n%s" % (proc.returncode, proc.stdout, proc.stderr))
    return proc


def box_surface(L=60.0, W=40.0, H=8.0, step=1.0):
    verts = {}
    V = []
    F = []

    def vid(x, y, z):
        key = (round(x, 6), round(y, 6), round(z, 6))
        if key not in verts:
            verts[key] = len(V)
            V.append([x, y, z])
        return verts[key]

    def grid(origin, u, v, nu, nv, outward):
        o = np.array(origin, float)
        u = np.array(u, float)
        v = np.array(v, float)
        for i in range(nu):
            for j in range(nv):
                p00 = o + u * i / nu + v * j / nv
                p10 = o + u * (i + 1) / nu + v * j / nv
                p11 = o + u * (i + 1) / nu + v * (j + 1) / nv
                p01 = o + u * i / nu + v * (j + 1) / nv
                a, b, c, d = vid(*p00), vid(*p10), vid(*p11), vid(*p01)
                if np.dot(np.cross(u / nu, v / nv), outward) > 0:
                    F.extend([[a, b, c], [a, c, d]])
                else:
                    F.extend([[a, c, b], [a, d, c]])

    x0, x1 = -L / 2, L / 2
    y0, y1 = -W / 2, W / 2
    z0, z1 = -H / 2, H / 2
    grid((x0, y0, z1), (L, 0, 0), (0, W, 0), int(round(L / step)), int(round(W / step)), (0, 0, 1))
    grid((x0, y0, z0), (L, 0, 0), (0, W, 0), int(round(L / step)), int(round(W / step)), (0, 0, -1))
    grid((x0, y0, z0), (L, 0, 0), (0, 0, H), int(round(L / step)), int(round(H / step)), (0, -1, 0))
    grid((x0, y1, z0), (L, 0, 0), (0, 0, H), int(round(L / step)), int(round(H / step)), (0, 1, 0))
    grid((x0, y0, z0), (0, W, 0), (0, 0, H), int(round(W / step)), int(round(H / step)), (-1, 0, 0))
    grid((x1, y0, z0), (0, W, 0), (0, 0, H), int(round(W / step)), int(round(H / step)), (1, 0, 0))
    return np.asarray(V, float), np.asarray(F, np.int64)


def rounded_slab(rfun, step=0.5):
    """Extruded 40 x 8 slab with the long top-front edge rounded by rfun(x)."""
    L, W, H = 60.0, 40.0, 8.0
    nx = int(round(L / step))
    xs = np.linspace(-L / 2, L / 2, nx + 1)
    y0, y1, z0, z1 = -W / 2, W / 2, -H / 2, H / 2
    n_top = int(round(40.0 / step))
    n_arc = 12
    n_side = int(round(8.0 / step))
    n_bot = int(round(40.0 / step))
    n_right = int(round(8.0 / step))
    sections = []
    for x in xs:
        rr = float(rfun(x))
        pts = []
        for k in range(n_top):
            pts.append((y1 + (y0 + rr - y1) * k / n_top, z1))
        for k in range(n_arc):
            ang = math.pi / 2 + (math.pi / 2) * k / n_arc
            pts.append((y0 + rr + rr * math.cos(ang), z1 - rr + rr * math.sin(ang)))
        for k in range(n_side):
            pts.append((y0, z1 - rr + (z0 - (z1 - rr)) * k / n_side))
        for k in range(n_bot):
            pts.append((y0 + (y1 - y0) * k / n_bot, z0))
        for k in range(n_right):
            pts.append((y1, z0 + (z1 - z0) * k / n_right))
        sections.append(np.array([(x, a, b) for a, b in pts], float))
    nper = len(sections[0])
    V = np.vstack(sections)
    F = []
    for i in range(nx):
        for j in range(nper):
            a = i * nper + j
            b = i * nper + (j + 1) % nper
            c = (i + 1) * nper + j
            d = (i + 1) * nper + (j + 1) % nper
            F.extend([[a, b, c], [b, d, c]])
    for side in (-1, 1):
        sec = sections[0] if side < 0 else sections[-1]
        ctr = sec.mean(axis=0)
        ci = len(V)
        V = np.vstack([V, ctr.reshape(1, 3)])
        base = 0 if side < 0 else nx * nper
        for j in range(nper):
            a = base + j
            b = base + (j + 1) % nper
            F.append([ci, a, b] if side > 0 else [ci, b, a])
    F = np.asarray(F, np.int64)
    m = trimesh.Trimesh(vertices=V, faces=F, process=False)
    if m.volume < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def curved_thin_shell(R=85.0, thickness=6.0, span_x=110.0, span_y=90.0,
                      step=1.5, noise=0.05, seed=7):
    """Closed curved thin-walled shell patch (cylinder around z, outer R, inner R-t)."""
    n_theta = max(4, int(round(span_x / step)))
    n_z = max(4, int(round(span_y / step)))
    th_span = span_x / R
    thetas = np.linspace(-th_span / 2.0, th_span / 2.0, n_theta + 1)
    zs = np.linspace(-span_y / 2.0, span_y / 2.0, n_z + 1)
    rng = np.random.default_rng(seed)

    def grid(rad):
        vs = []
        for i in range(n_theta + 1):
            for j in range(n_z + 1):
                th = thetas[i]
                z = zs[j]
                dr = rng.normal(0.0, noise)
                r = rad + dr
                vs.append([r * math.cos(th), r * math.sin(th), z])
        return np.asarray(vs, dtype=np.float64)

    def idx(i, j):
        return i * (n_z + 1) + j

    Vout = grid(R)
    Vin = grid(R - thickness)
    n_node = (n_theta + 1) * (n_z + 1)
    V = np.vstack([Vout, Vin])
    F = []
    for i in range(n_theta):
        for j in range(n_z):
            a, b = idx(i, j), idx(i + 1, j)
            c, d = idx(i + 1, j + 1), idx(i, j + 1)
            F.extend([[a, b, c], [a, c, d]])  # outer, outward
            ia, ib, ic, id_ = (n_node + a, n_node + b, n_node + c, n_node + d)
            F.extend([[ia, ic, ib], [ia, id_, ic]])  # inner, inward
    for j in range(n_z):
        o0, o1 = idx(0, j), idx(0, j + 1)
        m0, m1 = n_node + o0, n_node + o1
        F.extend([[o0, o1, m1], [o0, m1, m0]])  # theta=min wall
        o0, o1 = idx(n_theta, j), idx(n_theta, j + 1)
        m0, m1 = n_node + o0, n_node + o1
        F.extend([[o0, m0, m1], [o0, m1, o1]])  # theta=max wall
    for i in range(n_theta):
        o0, o1 = idx(i, 0), idx(i + 1, 0)
        m0, m1 = n_node + o0, n_node + o1
        F.extend([[o0, m0, m1], [o0, m1, o1]])  # z=min wall
        o0, o1 = idx(i, n_z), idx(i + 1, n_z)
        m0, m1 = n_node + o0, n_node + o1
        F.extend([[o0, m1, m0], [o0, o1, m1]])  # z=max wall
    F = np.asarray(F, dtype=np.int64)
    m = trimesh.Trimesh(vertices=V, faces=F, process=False)
    if m.volume < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def cut_faces_near(V, F, center, radius):
    cent = V[F].mean(axis=1)
    keep = np.linalg.norm(cent - np.asarray(center, float), axis=1) > float(radius)
    return F[keep]


def box_surface_distance(pts, L=60.0, W=40.0, H=8.0):
    P = np.asarray(pts, float)
    dx = np.maximum(np.abs(P[:, 0]) - L / 2, 0.0)
    dy = np.maximum(np.abs(P[:, 1]) - W / 2, 0.0)
    dz = np.maximum(np.abs(P[:, 2]) - H / 2, 0.0)
    outside = np.sqrt(dx * dx + dy * dy + dz * dz)
    inside = np.minimum.reduce([
        L / 2 - np.abs(P[:, 0]), W / 2 - np.abs(P[:, 1]), H / 2 - np.abs(P[:, 2])
    ])
    return np.where(outside > 0, outside, np.abs(inside))


def rounded_slab_surface_distance(pts, rfun):
    P = np.asarray(pts, float)
    out = []
    for p in P:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        rr = float(rfun(x))
        poly = []
        for k in range(201):
            poly.append((20.0 + (-20.0 + rr - 20.0) * k / 200.0, 4.0))
        for k in range(121):
            ang = math.pi / 2 + (math.pi / 2) * k / 120.0
            poly.append((-20.0 + rr + rr * math.cos(ang), 4.0 - rr + rr * math.sin(ang)))
        for k in range(201):
            poly.append((-20.0, 4.0 - rr + (-4.0 - (4.0 - rr)) * k / 200.0))
        for k in range(201):
            poly.append((-20.0 + 40.0 * k / 200.0, -4.0))
        for k in range(201):
            poly.append((20.0, -4.0 + 8.0 * k / 200.0))
        A = np.asarray(poly)
        # dense samples approximate polyline distance; refine with segment projection
        segA = A[:-1]
        segB = A[1:]
        AB = segB - segA
        L2 = np.maximum((AB * AB).sum(axis=1), 1e-15)
        t = np.clip(((np.array([y, z]) - segA) * AB).sum(axis=1) / L2, 0.0, 1.0)
        proj = segA + t[:, None] * AB
        out.append(float(np.sqrt(((proj - np.array([y, z])) ** 2).sum(axis=1)).min()))
    return np.asarray(out, float)


def make_sphere_stub_cap(V, xy_radius=4.5, dz=12.0):
    V2 = V.copy()
    cap = (np.linalg.norm(V2[:, :2], axis=1) <= xy_radius) & (V2[:, 2] > 30.0)
    V2[cap, 2] += dz
    return V2, cap


def write_cameras_and_masks(root, V, n_cams=4, elevation_deg=2.0, mask_radius_mm=3.0,
                            mask_center=(0.0, 0.0, 40.0), res=192, f=260.0, dist=120.0):
    root = Path(root)
    sp = root / "sparse" / "0"
    sp.mkdir(parents=True, exist_ok=True)
    md = root / "masks"
    md.mkdir(parents=True, exist_ok=True)
    W = H = int(res)
    cx = cy = W / 2.0
    (sp / "cameras.txt").write_text(
        "# Camera list\n1 PINHOLE %d %d %.6f %.6f %.6f %.6f\n" % (W, H, f, f, cx, cy)
    )
    lines = ["# Image list"]
    obs = np.asarray(mask_center, float)
    for k in range(n_cams):
        phi = k * 2 * math.pi / n_cams
        elev = math.radians(elevation_deg)
        dirv = np.array([math.sin(elev) * math.cos(phi),
                         math.sin(elev) * math.sin(phi),
                         math.cos(elev)])
        C = dirv * dist
        zc = -dirv
        up = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(up, zc))) > 0.9:
            up = np.array([0.0, 1.0, 0.0])
        xc = np.cross(up, zc)
        xc = xc / np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        R = np.stack([xc, yc, zc], axis=0)
        if np.linalg.det(R) < 0:
            yc = -yc
            R = np.stack([xc, yc, zc], axis=0)
        t = -R @ C
        q = Rot.from_matrix(R).as_quat()
        qw, qx, qy, qz = q[3], q[0], q[1], q[2]
        name = "img%d.JPG" % k
        lines.append("%d %.12f %.12f %.12f %.12f %.12f %.12f %.12f 1 %s" %
                     (k + 1, qw, qx, qy, qz, t[0], t[1], t[2], name))
        lines.append("")
        mask = np.full((H, W), 255, np.uint8)
        p = R @ (obs - C)
        u = f * p[0] / p[2] + cx
        v = f * p[1] / p[2] + cy
        rpix = int(round(f * mask_radius_mm / p[2]))
        yy, xx = np.ogrid[:H, :W]
        mask[(xx - u) ** 2 + (yy - v) ** 2 <= rpix ** 2] = 0
        cv2.imwrite(str(md / (name.replace(".JPG", ".mask.png"))), mask)
    (sp / "images.txt").write_text("\n".join(lines) + "\n")
    return root / "sparse", md


def curved_shell_edge_hole_fixture(R=85.0, thickness=12.0, span_x=110.0, span_y=90.0,
                                   step=1.5, layers=4, hole_center=(88.0, 0.0, 45.0),
                                   hole_radius=7.0):
    """curved_thin_shell with a radially refined z_max end wall and an edge hole.

    The end wall is split into radial layers so a ~13 mm hole across the outer
    face + z_max end wall stays a two-surface edge opening (it does not expose
    the inner face).  Returns (V, F, open_loop).
    """
    V, F = curved_thin_shell(R=R, thickness=thickness, span_x=span_x,
                             span_y=span_y, step=step)
    n_theta = max(4, int(round(span_x / step)))
    n_z = max(4, int(round(span_y / step)))
    n_node = (n_theta + 1) * (n_z + 1)

    def idx(i, j):
        return i * (n_z + 1) + j

    z_max = float(V[:, 2].max())
    top_mask = np.all(np.abs(V[F, 2] - z_max) < 1e-6, axis=1)
    Vlist = V.tolist()
    layer_v = [[None] * (n_theta + 1) for _ in range(layers + 1)]
    for i in range(n_theta + 1):
        o = idx(i, n_z)
        m = n_node + o
        layer_v[0][i] = o
        layer_v[layers][i] = m
        for k in range(1, layers):
            frac = k / float(layers)
            layer_v[k][i] = len(Vlist)
            Vlist.append(((1.0 - frac) * V[o] + frac * V[m]).tolist())
    o0_min = idx(0, n_z - 1)
    o1_min = idx(0, n_z)
    m1_min = n_node + o1_min
    tri_min_src = np.array([o0_min, o1_min, m1_min])
    o0_max = idx(n_theta, n_z - 1)
    o1_max = idx(n_theta, n_z)
    m1_max = n_node + o1_max
    tri_max_src = np.array([o0_max, m1_max, o1_max])
    new_F = []
    replaced = 0
    for fi, tri in enumerate(F):
        t = np.asarray(tri)
        if top_mask[fi]:
            continue
        if replaced < 2:
            if np.array_equal(t, tri_min_src):
                pts = [o1_min] + [layer_v[k][0] for k in range(1, layers)] + [m1_min]
                for a, b in zip(pts[:-1], pts[1:]):
                    new_F.append([o0_min, a, b])
                replaced += 1
                continue
            if np.array_equal(t, tri_max_src):
                pts = ([m1_max] + [layer_v[k][n_theta] for k in range(layers - 1, 0, -1)]
                       + [o1_max])
                for a, b in zip(pts[:-1], pts[1:]):
                    new_F.append([o0_max, a, b])
                replaced += 1
                continue
        new_F.append([int(x) for x in tri])
    if replaced != 2:
        raise AssertionError("curved shell side-wall top triangles not found")
    for k in range(layers):
        for i in range(n_theta):
            a0 = layer_v[k][i]
            a1 = layer_v[k][i + 1]
            b0 = layer_v[k + 1][i]
            b1 = layer_v[k + 1][i + 1]
            new_F.extend([[a0, a1, b1], [a0, b1, b0]])
    V2 = np.asarray(Vlist, dtype=np.float64)
    F2 = np.asarray(new_F, dtype=np.int64)
    F3 = cut_faces_near(V2, F2, hole_center, hole_radius)
    loops = hp.find_boundary_loops(F3)
    if len(loops) != 1:
        raise AssertionError("expected one edge-hole loop, got %d" % len(loops))
    return V2, F3, loops[0]


def curved_shell_surface_distance(pts, R=85.0, thickness=12.0, span_x=110.0, span_y=90.0):
    """Distance from points to the closed curved thin-shell surface."""
    P = np.asarray(pts, float)
    ri = R - thickness
    hz = span_y / 2.0
    thmax = (span_x / R) / 2.0
    out = []
    for p in P:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        rho = math.hypot(x, y)
        ang = math.atan2(y, x)
        th_c = min(max(ang, -thmax), thmax)
        z_c = min(max(z, -hz), hz)
        r_c = min(max(rho, ri), R)
        cands = []
        for rad in (R, ri):
            q = np.array([rad * math.cos(th_c), rad * math.sin(th_c), z_c])
            cands.append(float(np.linalg.norm(p - q)))
        for zz in (-hz, hz):
            q = np.array([r_c * math.cos(th_c), r_c * math.sin(th_c), zz])
            cands.append(float(np.linalg.norm(p - q)))
        for aa in (-thmax, thmax):
            q = np.array([r_c * math.cos(aa), r_c * math.sin(aa), z_c])
            cands.append(float(np.linalg.norm(p - q)))
        out.append(min(cands))
    return np.asarray(out, float)


def curved_worn_shell_fixture(R=45.0, thickness=12.0, span_x=110.0, span_y=90.0,
                              step=1.5, rfun=None, hole_radius=8.0,
                              hole_offset=3.0):
    """Curved cylindrical shell with a rounded (variable) top outer rim.

    The outer-top rim carries a fillet of radius rfun(theta) (1.5 mm by
    default), and an edge hole is cut across that worn rim near theta=0.
    Returns (V, F, open_loop), with F cut around the hole.
    """
    if rfun is None:
        rfun = lambda th: 1.5
    n_theta = max(4, int(round(span_x / step)))
    th_span = span_x / R
    thetas = np.linspace(-th_span / 2.0, th_span / 2.0, n_theta + 1)
    z_top = span_y / 2.0
    z_bot = -span_y / 2.0
    r_in = R - thickness
    n_arc = 12
    n_outer = max(2, int(round((z_top - z_bot) / step)))
    n_top = max(2, int(round(thickness / step)))
    n_inner = n_outer
    sections = []
    for th in thetas:
        rr = float(rfun(th))
        pts2 = [(R, z_bot)]
        z_fillet_top = z_top - rr
        for k in range(1, n_outer + 1):
            pts2.append((R, z_bot + (z_fillet_top - z_bot) * k / n_outer))
        for k in range(1, n_arc + 1):
            ang = (math.pi / 2.0) * k / n_arc
            pts2.append((R - rr + rr * math.cos(ang), z_fillet_top + rr * math.sin(ang)))
        for k in range(1, n_top + 1):
            r_pt = (R - rr) + (r_in - (R - rr)) * k / n_top
            pts2.append((r_pt, z_top))
        for k in range(1, n_inner + 1):
            pts2.append((r_in, z_top + (z_bot - z_top) * k / n_inner))
        sections.append(np.array(
            [[r_pt * math.cos(th), r_pt * math.sin(th), z_pt] for r_pt, z_pt in pts2],
            float,
        ))
    nper = len(sections[0])
    V = np.vstack(sections)
    F = []
    for i in range(n_theta):
        for j in range(nper):
            a = i * nper + j
            b = i * nper + (j + 1) % nper
            c = (i + 1) * nper + j
            d = (i + 1) * nper + (j + 1) % nper
            F.extend([[a, b, c], [b, d, c]])
    for side in (-1, 1):
        base = 0 if side < 0 else n_theta * nper
        ctr = V[base:base + nper].mean(axis=0)
        ci = len(V)
        V = np.vstack([V, ctr.reshape(1, 3)])
        for j in range(nper):
            a = base + j
            b = base + (j + 1) % nper
            F.append([ci, a, b] if side > 0 else [ci, b, a])
    F = np.asarray(F, np.int64)
    m = trimesh.Trimesh(vertices=V, faces=F, process=False)
    if m.volume < 0:
        F = F[:, [0, 2, 1]]
    hole_center = np.array([R + hole_offset, 0.0, z_top], float)
    F3 = cut_faces_near(V, F, hole_center, hole_radius)
    loops = hp.find_boundary_loops(F3)
    if len(loops) != 1:
        raise AssertionError("expected one edge-hole loop, got %d" % len(loops))
    return V, F3, loops[0]


def _pt_seg_dist2(p, a, b):
    p = np.asarray(p, float)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ab = b - a
    l2 = float(np.dot(ab, ab))
    if l2 < 1e-18:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / l2))
    return float(np.linalg.norm(p - (a + t * ab)))


def curved_worn_shell_signed_distance(pts, rfun, R=45.0, thickness=12.0,
                                      span_y=90.0):
    """Signed outward distance to the rounded (variable-wear) cylindrical shell."""
    P = np.asarray(pts, float)
    z_top = span_y / 2.0
    z_bot = -span_y / 2.0
    r_in = R - thickness
    out = []
    for p in P:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        rho = math.hypot(x, y)
        th = math.atan2(y, x)
        rr = float(rfun(th))
        z_fillet_top = z_top - rr
        c_arc = np.array([R - rr, z_fillet_top])
        p2 = np.array([rho, z])
        cands = [
            _pt_seg_dist2(p2, (R, z_bot), (R, z_fillet_top)),
            _pt_seg_dist2(p2, (R - rr, z_top), (r_in, z_top)),
            _pt_seg_dist2(p2, (r_in, z_top), (r_in, z_bot)),
            _pt_seg_dist2(p2, (r_in, z_bot), (R, z_bot)),
        ]
        vec = p2 - c_arc
        ang = math.atan2(float(vec[1]), float(vec[0]))
        if 0.0 <= ang <= math.pi / 2.0:
            cands.append(abs(float(np.linalg.norm(vec)) - rr))
        else:
            cands.append(float(np.linalg.norm(p2 - np.array([R, z_fillet_top]))))
            cands.append(float(np.linalg.norm(p2 - np.array([R - rr, z_top]))))
        dist = min(cands)
        inside = (r_in <= rho <= R) and (z_bot <= z <= z_top)
        if inside and rho > R - rr and z > z_fillet_top:
            inside = float(np.linalg.norm(vec)) <= rr
        out.append(dist if not inside else -dist)
    return np.asarray(out, float)


def write_magenta_textured_obj(obj_path, V, F, mag_face_mask, atlas_path=None,
                               atlas_size=32, prefix="sherd"):
    obj_path = Path(obj_path)
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    if atlas_path is None:
        atlas_path = obj_path.parent / (prefix + "_map_Kd.png")
    atlas_path = Path(atlas_path)
    img = np.full((atlas_size, atlas_size, 3), (140, 170, 200), dtype=np.uint8)
    img[18:28, 18:28] = (255, 0, 255)
    cv2.imwrite(str(atlas_path), img)
    lines = []
    for p in np.asarray(V, dtype=np.float64):
        lines.append("v %.9f %.9f %.9f" % (float(p[0]), float(p[1]), float(p[2])))
    lines.append("vt 0.25 0.75")
    lines.append("vt 0.75 0.25")
    F = np.asarray(F, dtype=np.int64)
    mag = np.asarray(mag_face_mask, dtype=bool)
    for fi, tri in enumerate(F):
        vt = 2 if bool(mag[fi]) else 1
        lines.append("f %d/%d %d/%d %d/%d" % (
            int(tri[0]) + 1, vt, int(tri[1]) + 1, vt, int(tri[2]) + 1, vt))
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return obj_path, atlas_path


class HolePatchTests(unittest.TestCase):
    maxDiff = None

    def _run_single(self, V, F, out_dir, extra=None, input_attrs=None, name="sherd_001.ply"):
        in_dir = Path(out_dir) / "in"
        in_dir.mkdir(parents=True, exist_ok=True)
        ply = in_dir / name
        write_ply(ply, V, F, vertex_attributes=input_attrs)
        args = ["--in-dir", str(in_dir), "--out-dir", str(Path(out_dir) / "out"),
                "--mm-per-unit", "1.0"]
        if extra:
            args += extra
        proc = run_cli(args)
        stem = Path(name).stem
        out_ply = Path(out_dir) / "out" / (stem + "_patched.ply")
        out_json = Path(out_dir) / "out" / (stem + "_patched.json")
        return proc, ply, out_ply, out_json

    # ------------------------------------------------------------------ face holes
    def test_face_hole(self):
        V, F = sphere(5, 40.0)
        F = cut_faces_near(V, F, (0, 0, 40.0), 2.0)
        with tempfile.TemporaryDirectory() as td:
            proc, ply, out_ply, out_json = self._run_single(V, F, td)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rec = json.loads(out_json.read_text())
            self.assertEqual(len(rec["defects"]), 1)
            d = rec["defects"][0]
            self.assertEqual(d["outcome"], "repaired")
            self.assertEqual(d["surface_kind"], "face")
            self.assertEqual(d["kind"], "hole")
            Vo, Fo, va, fa = hp.load_ply_with_attributes(out_ply)
            Vin, Fin, _, _ = hp.load_ply_with_attributes(ply)
            self.assertTrue(np.array_equal(Vo[:len(Vin)], Vin))
            self.assertEqual(hp.find_boundary_loops(Fo), [])
            new_idx = np.nonzero(va["origin"] == 1)[0]
            if len(new_idx):
                rad = np.linalg.norm(Vo[new_idx], axis=1) - 40.0
                self.assertLessEqual(float(rad.max()), 0.1 + 1e-6)

    def test_large_face_hole(self):
        V, F = sphere(5, 40.0)
        F = cut_faces_near(V, F, (0, 0, 40.0), 10.0)
        with tempfile.TemporaryDirectory() as td:
            proc, ply, out_ply, out_json = self._run_single(V, F, td)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rec = json.loads(out_json.read_text())
            d = rec["defects"][0]
            self.assertEqual(d["outcome"], "repaired")
            self.assertEqual(d["surface_kind"], "face")
            self.assertTrue(d["large"])
            Vo, Fo, va, fa = hp.load_ply_with_attributes(out_ply)
            Vin, _, _, _ = hp.load_ply_with_attributes(ply)
            self.assertTrue(np.array_equal(Vo[:len(Vin)], Vin))
            new_idx = np.nonzero(va["origin"] == 1)[0]
            self.assertGreater(len(new_idx), 0)
            rad = np.linalg.norm(Vo[new_idx], axis=1) - 40.0
            self.assertLessEqual(float(rad.max()), 0.1 + 1e-6)
            self.assertEqual(hp.find_boundary_loops(Fo), [])

    # ------------------------------------------------------------------ edge holes
    def test_sharp_edge_hole(self):
        V, F = box_surface(60, 40, 8, 1.0)
        F = cut_faces_near(V, F, (0, -20, 4), 6.0)
        with tempfile.TemporaryDirectory() as td:
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
            d = res["record"]["defects"][0]
            self.assertEqual(d["outcome"], "repaired")
            self.assertEqual(d["surface_kind"], "edge")
            self.assertEqual(d["n_surfaces"], 2)
            new_mask = res["vertex_attrs"]["origin"] == 1
            new = res["V"][new_mask]
            self.assertGreater(len(new), 0)
            self.assertLessEqual(float(box_surface_distance(new).max()), 0.2 + 1e-6)

    def test_worn_edge_hole(self):
        V, F = rounded_slab(lambda x: 1.5, 0.5)
        F = cut_faces_near(V, F, (0, -20, 4), 6.0)
        with tempfile.TemporaryDirectory() as td:
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
            d = [
                x for x in res["record"]["defects"]
                if x["kind"] == "hole"
            ]
            self.assertEqual(len(d), 1)
            self.assertEqual(len(res["record"]["defects"]), 1)
            d = d[0]
            self.assertEqual(d["outcome"], "repaired")
            self.assertEqual(d["surface_kind"], "edge")
            new = res["V"][res["vertex_attrs"]["origin"] == 1]
            self.assertGreater(len(new), 0)
            ds = rounded_slab_surface_distance(new, lambda x: 1.5)
            self.assertLessEqual(float(ds.max()), 0.2 + 1e-6)

    def test_varying_wear_edge_hole(self):
        rfun = lambda x: 0.5 + 1.5 * min(1.0, max(0.0, (x + 8.0) / 16.0))
        V, F = rounded_slab(rfun, 0.5)
        F = cut_faces_near(V, F, (0, -20, 4), 6.0)
        with tempfile.TemporaryDirectory() as td:
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
            self.assertEqual(len(res["record"]["defects"]), 1)
            holes = [x for x in res["record"]["defects"] if x["kind"] == "hole"]
            self.assertGreaterEqual(len(holes), 1)
            d = holes[0]
            self.assertEqual(d["outcome"], "repaired")
            self.assertEqual(d["surface_kind"], "edge")
            new = res["V"][res["vertex_attrs"]["origin"] == 1]
            self.assertGreater(len(new), 0)
            ds = rounded_slab_surface_distance(new, rfun)
            self.assertLessEqual(float(ds.max()), 0.2 + 1e-6)

    def test_through_wall_hole(self):
        V, F = box_surface(60, 40, 8, 1.0)
        F = cut_faces_near(V, F, (0, -20, 0), 7.5)
        with tempfile.TemporaryDirectory() as td:
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
            d = res["record"]["defects"][0]
            self.assertEqual(d["outcome"], "repaired")
            self.assertEqual(d["surface_kind"], "through-wall")
            self.assertEqual(d["n_surfaces"], 3)
            new = res["V"][res["vertex_attrs"]["origin"] == 1]
            self.assertGreater(len(new), 0)
            self.assertLessEqual(float(box_surface_distance(new).max()), 0.2 + 1e-6)

    def test_open_sheet_outline(self):
        V, F = sphere(4, 40.0)
        cent = V[F].mean(axis=1)
        F = F[cent[:, 2] > 0.0]
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
        d = res["record"]["defects"][0]
        self.assertEqual(d["outcome"], "outline")
        self.assertFalse(d["failed"])
        self.assertEqual(int((res["vertex_attrs"]["origin"] == 1).sum()), 0)
        self.assertTrue(np.array_equal(res["V"], V))
        self.assertTrue(np.array_equal(res["F"], F))

    # ------------------------------------------------------------------ attributes / IO
    def test_origin_and_inferred_edge_reload_and_input_unchanged(self):
        V, F = box_surface(60, 40, 8, 1.0)
        F = cut_faces_near(V, F, (0, -20, 4), 6.0)
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            in_dir.mkdir()
            ply = in_dir / "sherd_001.ply"
            write_ply(ply, V, F)
            before = hashlib.sha256(ply.read_bytes()).hexdigest()
            out_dir = Path(td) / "out"
            proc = run_cli(["--in-dir", str(in_dir), "--out-dir", str(out_dir),
                            "--mm-per-unit", "1.0"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(hashlib.sha256(ply.read_bytes()).hexdigest(), before)
            out_ply = out_dir / "sherd_001_patched.ply"
            Vo, Fo, va, fa = hp.load_ply_with_attributes(out_ply)
            self.assertIn("origin", va)
            self.assertIn("inferred_edge", va)
            self.assertIn("origin", fa)
            self.assertEqual(va["origin"].dtype, np.uint8)
            self.assertEqual(va["inferred_edge"].dtype, np.uint8)
            self.assertEqual(fa["origin"].dtype, np.uint8)
            self.assertEqual(len(va["origin"]), len(Vo))
            self.assertEqual(len(va["inferred_edge"]), len(Vo))
            self.assertEqual(len(fa["origin"]), len(Fo))
            self.assertEqual(int(va["origin"].sum()), int((va["origin"] == 1).sum()))
            self.assertGreater(int(va["inferred_edge"].sum()), 0)
            # Trimesh reload sees counts and raw header properties
            loaded = trimesh.load(str(out_ply), process=False)
            self.assertEqual(len(loaded.vertices), len(Vo))
            self.assertEqual(len(loaded.faces), len(Fo))
            raw = loaded.metadata["_ply_raw"]
            self.assertIn("origin", raw["vertex"]["data"].dtype.names)
            self.assertIn("inferred_edge", raw["vertex"]["data"].dtype.names)
            self.assertIn("origin", raw["face"]["data"].dtype.names)

    # ------------------------------------------------------------------ stubs
    def test_face_stub(self):
        V, F = sphere(5, 40.0)
        Vs, cap = make_sphere_stub_cap(V, 4.5, 12.0)
        with tempfile.TemporaryDirectory() as td:
            res = hp.repair_mesh(Vs, F, mm_per_unit=1.0, cfg={})
            self.assertEqual(len(res["record"]["defects"]), 1)
            d = res["record"]["defects"][0]
            self.assertEqual(d["kind"], "stub")
            self.assertEqual(d["outcome"], "repaired")
            self.assertTrue(d["large"])
            self.assertGreater(d["n_faces_removed"], 0)
            self.assertGreater(d["removed_area_mm2"], 0.0)
            self.assertGreaterEqual(d["worst_height_removed_mm"], 1.5)
            self.assertGreater(d["protrusion_extent_mm"], 8.0)
            used = set(int(x) for x in res["F"].ravel())
            self.assertEqual(len(used), len(res["V"]))
            new = res["V"][res["vertex_attrs"]["origin"] == 1]
            self.assertGreater(len(new), 0)
            rad_new = np.linalg.norm(new, axis=1) - 40.0
            self.assertLessEqual(float(rad_new.max()), 0.1 + 1e-6)
            rad_all = np.linalg.norm(res["V"], axis=1)
            self.assertLessEqual(float(rad_all.max()), 40.1 + 1e-6)

    def test_edge_stub(self):
        V, F = box_surface(60, 40, 8, 1.0)
        edge = np.array([0.0, -20.0, 4.0])
        cap = np.linalg.norm(V - edge, axis=1) <= 3.0
        bis = np.array([0.0, -1.0, 1.0]) / math.sqrt(2.0)
        Vs = V.copy()
        Vs[cap] += 8.0 * bis
        with tempfile.TemporaryDirectory() as td:
            res = hp.repair_mesh(Vs, F, mm_per_unit=1.0, cfg={})
            defects = res["record"]["defects"]
            self.assertGreaterEqual(len(defects), 1)
            stub_defs = [d for d in defects if d["kind"] == "stub"]
            self.assertEqual(len(stub_defs), 1)
            d = stub_defs[0]
            self.assertEqual(d["outcome"], "repaired")
            self.assertEqual(d["surface_kind"], "edge")
            self.assertEqual(d["n_surfaces"], 2)
            new = res["V"][res["vertex_attrs"]["origin"] == 1]
            if len(new):
                self.assertLessEqual(float(box_surface_distance(new).max()), 0.2 + 1e-6)

    def test_clean_sharp_edge_non_regression(self):
        V, F = box_surface(60, 40, 8, 1.0)
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["defects"], [])
        self.assertFalse(res["failed"])
        self.assertTrue(np.array_equal(res["V"], V))
        self.assertTrue(np.array_equal(res["F"], F))
        self.assertEqual(int((res["vertex_attrs"]["origin"] == 1).sum()), 0)
        self.assertEqual(int((res["face_attrs"]["origin"] == 1).sum()), 0)

    # ------------------------------------------------------------------ closed patches
    def test_smooth_closed_patch_visibility_driven(self):
        V, F = sphere(5, 40.0)
        n_views = np.full(len(V), 8, dtype=np.uint8)
        disk = (np.linalg.norm(V[:, :2], axis=1) <= 3.0) & (V[:, 2] > 30.0)
        n_views[disk] = 0
        with tempfile.TemporaryDirectory() as td:
            proc, ply, out_ply, out_json = self._run_single(
                V, F, td, input_attrs={"n_views": n_views}
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rec = json.loads(out_json.read_text())
            self.assertEqual(len(rec["defects"]), 1)
            d = rec["defects"][0]
            self.assertEqual(d["kind"], "closed-patch")
            self.assertEqual(d["outcome"], "repaired")
            self.assertLessEqual(d["bulge_after_mm"], 0.1 + 1e-6)
            Vo, Fo, va, fa = hp.load_ply_with_attributes(out_ply)
            self.assertIn("n_views", va)
            new = Vo[va["origin"] == 1]
            self.assertGreater(len(new), 0)
            rad = np.linalg.norm(new, axis=1) - 40.0
            self.assertLessEqual(float(rad.max()), 0.1 + 1e-6)

    def test_bumpy_closed_patch_geometry_fallback(self):
        V, F = sphere(5, 40.0)
        xy = np.linalg.norm(V[:, :2], axis=1)
        mask = (xy < 5.0) & (V[:, 2] > 30.0)
        h = 2.0 * np.cos(np.clip(xy / 5.0, 0.0, 1.0) * math.pi / 2.0) ** 2
        rad_dir = V / np.linalg.norm(V, axis=1, keepdims=True)
        Vb = V.copy()
        Vb[mask] = V[mask] + h[mask, None] * rad_dir[mask]
        with tempfile.TemporaryDirectory() as td:
            res = hp.repair_mesh(Vb, F, mm_per_unit=1.0, cfg={})
            defects = res["record"]["defects"]
            self.assertEqual(len(defects), 1)
            d = defects[0]
            self.assertEqual(d["kind"], "closed-patch")
            self.assertEqual(d["outcome"], "repaired")
            new = res["V"][res["vertex_attrs"]["origin"] == 1]
            self.assertGreater(len(new), 0)
            rad = np.linalg.norm(new, axis=1) - 40.0
            self.assertLessEqual(float(rad.max()), 0.1 + 1e-6)

    # ------------------------------------------------------------------ visibility
    def test_visibility_occlusion(self):
        V, F = sphere(4, 40.0)
        with tempfile.TemporaryDirectory() as td:
            sparse, masks = write_cameras_and_masks(
                td, V, n_cams=8, elevation_deg=2.0, mask_radius_mm=3.0
            )
            res = dd.compute_visibility(
                V=V, F=F, colmap_sparse=str(sparse), masks_dir=str(masks),
                mm_per_unit=1.0, colmap_mm_per_unit=1.0,
                visibility_max_incidence_deg=70.0, min_observed_views=0,
            )
            nv = res["n_views"]
            self.assertIsNotNone(nv)
            dxy = np.linalg.norm(V[:, :2], axis=1)
            inside_disk = (dxy <= 1.5) & (V[:, 2] > 30.0)
            back = V[:, 2] < -5.0
            visible_cap = (V[:, 2] > 30.0) & (dxy > 4.0)
            self.assertGreater(int(inside_disk.sum()), 0)
            self.assertGreater(int(back.sum()), 0)
            self.assertGreater(int(visible_cap.sum()), 0)
            self.assertEqual(int(nv[inside_disk].max()), 0)
            self.assertEqual(int(nv[back].max()), 0)
            self.assertGreaterEqual(int(nv[visible_cap].min()), 3)

    # ------------------------------------------------------------------ CLI guards
    def test_cli_missing_mm_per_unit_refuses(self):
        V, F = sphere(3, 40.0)
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            in_dir.mkdir()
            write_ply(in_dir / "sherd_001.ply", V, F)
            out_dir = Path(td) / "out"
            proc = run_cli(["--in-dir", str(in_dir), "--out-dir", str(out_dir)])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out_dir.exists())
            proc = run_cli(["--in-dir", str(in_dir), "--out-dir", str(out_dir),
                            "--mm-per-unit", "0"])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out_dir.exists())

    def test_cli_out_dir_equal_in_dir_refuses(self):
        V, F = sphere(3, 40.0)
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            in_dir.mkdir()
            write_ply(in_dir / "sherd_001.ply", V, F)
            proc = run_cli(["--in-dir", str(in_dir), "--out-dir", str(in_dir),
                            "--mm-per-unit", "1.0"])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse((in_dir / "sherd_001_patched.ply").exists())

    def test_cli_exit_3_on_failed_defect(self):
        V, F = sphere(4, 40.0)
        F = cut_faces_near(V, F, (0, 0, 40.0), 5.0)
        # Make winding inconsistent on one face so the hole fails visibly.
        F = F.copy()
        F[0] = F[0][[0, 2, 1]]
        with tempfile.TemporaryDirectory() as td:
            proc, ply, out_ply, out_json = self._run_single(V, F, td)
            self.assertEqual(proc.returncode, 3, proc.stdout + "\n" + proc.stderr)
            self.assertIn("FAILED", proc.stdout)
            rec = json.loads(out_json.read_text())
            self.assertTrue(any(d["failed"] for d in rec["defects"]))
            self.assertTrue(out_ply.exists())
            # nothing added
            Vo, Fo, va, fa = hp.load_ply_with_attributes(out_ply)
            self.assertEqual(int((va["origin"] == 1).sum()), 0)
            self.assertEqual(rec["defects"][0]["outcome"], "failed: inconsistent-winding")

    def test_cli_exit_3_on_non_manifold_rim(self):
        V, F = box_surface(60, 40, 8, 2.0)
        F = cut_faces_near(V, F, (0, -20, 4), 6.0)
        a, b, _c = [int(x) for x in F[0]]
        V2 = np.vstack([V, V[a] + np.array([0.0, 0.0, 2.0])])
        F2 = np.vstack([F, [[a, b, len(V2) - 1]]])
        with tempfile.TemporaryDirectory() as td:
            proc, ply, out_ply, out_json = self._run_single(V2, F2, td)
            self.assertEqual(proc.returncode, 3, proc.stdout + "\n" + proc.stderr)
            self.assertIn("FAILED", proc.stdout)
            rec = json.loads(out_json.read_text())
            self.assertTrue(any(d["failed"] for d in rec["defects"]))
            self.assertTrue(out_ply.exists())

    # ------------------------------------------------------------------ real-mesh faults
    def test_curved_thin_sherd_no_false_stubs_and_fills_gap(self):
        V, F = curved_thin_shell()
        # Remove a 14 mm diameter open hole on the outer surface only at theta=0, z=0.
        p0 = np.array([85.0, 0.0, 0.0])
        cent = V[F].mean(axis=1)
        radial = np.linalg.norm(V[:, :2], axis=1)
        outer_cent = radial[F].mean(axis=1) > 82.0
        near = np.linalg.norm(cent - p0, axis=1) <= 7.0
        F = F[~(near & outer_cent)]
        stub_res = dd.detect_stubs(V, F)
        self.assertEqual(int(stub_res["face_mask"].sum()), 0)
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
        rec = res["record"]
        self.assertEqual(rec["removed_faces_total"], 0)
        self.assertEqual(rec["failed_defects"], 0)
        self.assertFalse(res["failed"])
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertGreater(len(res["V"]), len(V))

    def test_curved_thin_sherd_real_stub_still_detected(self):
        V, F = curved_thin_shell()
        p0 = np.array([85.0, 0.0, 0.0])
        radial = np.linalg.norm(V[:, :2], axis=1)
        outer = radial > 82.0
        cap = outer & (np.linalg.norm(V - p0, axis=1) <= 4.5)
        V2 = V.copy()
        dirs = V[cap] / np.linalg.norm(V[cap], axis=1, keepdims=True)
        V2[cap] += 10.0 * dirs
        stub_res = dd.detect_stubs(V2, F)
        self.assertGreater(int(stub_res["face_mask"].sum()), 0)
        res = hp.repair_mesh(V2, F, mm_per_unit=1.0, cfg={})
        rec = res["record"]
        stub_defs = [d for d in rec["defects"] if d["kind"] == "stub"]
        self.assertGreaterEqual(len(stub_defs), 1)
        self.assertTrue(all(d["kind"] == "stub" for d in rec["defects"]))
        for d in stub_defs:
            self.assertLessEqual(d["perimeter_mm"], 150.0)
        self.assertEqual(rec["failed_defects"], 0)
        self.assertGreater(rec["removed_faces_total"], 0)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])

    def test_finish_failed_rollback_no_index_error(self):
        from unittest import mock
        V, F = box_surface(60, 40, 8, 1.0)
        F = cut_faces_near(V, F, (0, -20, 4), 6.0)
        with mock.patch.object(cg, "refine", side_effect=cg.CGALFillError("boom")):
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
        self.assertTrue(res["failed"])
        self.assertGreaterEqual(res["record"]["failed_defects"], 1)
        self.assertGreater(len(res["F"]), 0)
        self.assertLess(int(res["F"].max()), len(res["V"]))
        self.assertEqual(int((res["vertex_attrs"]["origin"] == 1).sum()), 0)

    def test_edge_fill_colliding_interior_diagonal_and_cgal_precheck(self):
        # Fd has interior edge (0, 1) shared by two faces; patch quad outline
        # [0, 2, 1, 3] triangulates with interior diagonal (0, 1).
        Vd = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        Fd = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64)
        T = np.array([[0, 2, 1], [0, 1, 3]], dtype=np.int64)
        outline = [0, 2, 1, 3]
        Vd2, T2, added = hp._resolve_patch_edge_collisions(Vd, Fd, T, outline)
        self.assertEqual(len(Vd2), len(Vd) + 1)
        self.assertEqual(list(added), [len(Vd)])
        np.testing.assert_allclose(Vd2[len(Vd)], 0.5 * (Vd[0] + Vd[1]))
        self.assertEqual(len(T2), 4)
        allF = np.vstack([Fd, T2])
        edge_count = {}
        directed = {}
        for tri in allF:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            self.assertTrue(a != b and b != c and c != a)
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edge_count[key] = edge_count.get(key, 0) + 1
                directed[(u, v)] = directed.get((u, v), 0) + 1
        self.assertLessEqual(max(edge_count.values()), 2)
        self.assertLessEqual(max(directed.values()), 1)
        # cgal_fill precheck rejects a duplicate directed halfedge mesh.
        Vdup = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        Fdup = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
        with self.assertRaises(cg.CGALFillError):
            cg.fill_hole(Vdup, Fdup, [2, 1, 3])

    def test_scale_sidecar_carried(self):
        V, F = sphere(3, 40.0)
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            in_dir.mkdir()
            ply = in_dir / "sherd_001.ply"
            write_ply(ply, V, F)
            side_in = in_dir / "sherd_001.scale.json"
            side_in.write_text(json.dumps({
                "units": "millimetres",
                "source": "blue base plate",
                "mm_per_unit": 1.0,
                "measured": {},
            }))
            out_dir = Path(td) / "out"
            proc = run_cli(["--in-dir", str(in_dir), "--out-dir", str(out_dir),
                            "--mm-per-unit", "1.0"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out_ply = out_dir / "sherd_001_patched.ply"
            out_side = out_dir / "sherd_001_patched.scale.json"
            self.assertTrue(out_ply.exists())
            self.assertTrue(out_side.exists())
            doc = json.loads(out_side.read_text())
            self.assertEqual(doc.get("derived_from"), str(ply.resolve()))
            self.assertEqual(doc.get("units"), "millimetres")


    # ------------------------------------------------------------------ ticket 32 regressions
    def test_group_surfaces_tolerates_noisy_rim_outliers(self):
        rng = np.random.default_rng(20261220)
        # 1-surface curved hole: 120 points on a 40 mm sphere cap around +z.
        n = 120
        ang = rng.uniform(0.0, 0.42, size=n)
        phi = rng.uniform(0.0, 2.0 * math.pi, size=n)
        dirs = np.column_stack([
            np.sin(ang) * np.cos(phi),
            np.sin(ang) * np.sin(phi),
            np.cos(ang),
        ])
        V = np.zeros((n, 3), dtype=np.float64)
        V[:] = dirs * 40.0
        normals = dirs.copy()
        ring = list(range(n))
        out_idx = rng.choice(n, size=6, replace=False)
        out_dirs = []
        while len(out_dirs) < 6:
            d = rng.normal(size=3)
            d = d / np.linalg.norm(d)
            if math.degrees(math.acos(max(-1.0, min(1.0, float(d[2]))))) > 55.0:
                out_dirs.append(d)
        for idx, d in zip(out_idx, out_dirs):
            normals[idx] = d
        surfaces, _ = hp.group_surfaces(V, normals, ring)
        self.assertEqual(len(surfaces), 1)

        # 2-surface edge hole: two perpendicular flat sheets, 60 points each.
        nA = 60
        nB = 60
        n2 = nA + nB
        V2 = np.zeros((n2, 3), dtype=np.float64)
        t = rng.uniform(-10.0, 10.0, size=nA)
        s = rng.uniform(-10.0, 0.0, size=nA)
        V2[:nA] = np.column_stack([s, t, np.zeros(nA)])
        t2 = rng.uniform(-10.0, 10.0, size=nB)
        s2 = rng.uniform(0.0, 10.0, size=nB)
        V2[nA:] = np.column_stack([np.zeros(nB), t2, -s2])
        N2 = np.zeros((n2, 3), dtype=np.float64)
        N2[:nA] = np.array([0.0, 0.0, 1.0])
        N2[nA:] = np.array([1.0, 0.0, 0.0])
        ring2 = list(range(n2))
        out2 = rng.choice(n2, size=6, replace=False)
        out_dirs2 = []
        while len(out_dirs2) < 6:
            d = rng.normal(size=3)
            d = d / np.linalg.norm(d)
            if (math.degrees(math.acos(max(-1.0, min(1.0, float(d[2]))))) > 55.0
                    and math.degrees(math.acos(max(-1.0, min(1.0, float(d[0]))))) > 55.0):
                out_dirs2.append(d)
        for idx, d in zip(out2, out_dirs2):
            N2[idx] = d
        surfaces2, _ = hp.group_surfaces(V2, N2, ring2)
        self.assertEqual(len(surfaces2), 2)

        # Sharp 90-degree edge with clean normals must remain two surfaces.
        N3 = np.zeros((n2, 3), dtype=np.float64)
        N3[:nA] = np.array([0.0, 0.0, 1.0])
        N3[nA:] = np.array([1.0, 0.0, 0.0])
        surfaces3, _ = hp.group_surfaces(V2, N3, ring2)
        self.assertEqual(len(surfaces3), 2)

    def test_edge_entry_smoothing_and_face_fallback(self):
        # (a) cyclic smoothing collapses 1-edge flicker to two transitions.
        smoothed = hp._smooth_rim_edge_labels([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
        ntrans = sum(
            1 for i in range(len(smoothed))
            if smoothed[i] != smoothed[(i - 1) % len(smoothed)]
        )
        self.assertEqual(ntrans, 2)
        self.assertEqual(set(smoothed), {0, 1})

        # (b) Second surface touches ring 2 only: rim edges all belong to
        # surface 0, so repair must fall back to a single-surface face fill.
        n_theta = 24
        radii = [2.0, 4.0, 4.5, 8.0, 20.0, 30.0]
        slope = 1.2
        Vp = []
        for r in radii:
            z = 0.0 if r <= 4.0 else slope * (r - 4.0)
            for k in range(n_theta):
                ang = 2.0 * math.pi * k / n_theta
                Vp.append([r * math.cos(ang), r * math.sin(ang), z])
        Vp = np.asarray(Vp, dtype=np.float64)
        Fp = []
        for j in range(len(radii) - 1):
            for k in range(n_theta):
                a = j * n_theta + k
                b = j * n_theta + (k + 1) % n_theta
                c = (j + 1) * n_theta + k
                d = (j + 1) * n_theta + (k + 1) % n_theta
                Fp.append([a, c, b])
                Fp.append([b, c, d])
        Fp = np.asarray(Fp, dtype=np.int64)
        res = hp.repair_mesh(Vp, Fp, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["failed_defects"], 0)
        repaired = [
            d for d in res["record"]["defects"] if d["outcome"] == "repaired"
        ]
        self.assertEqual(len(repaired), 1)
        self.assertEqual(repaired[0]["method"], "cgal-liepa")
        self.assertEqual(repaired[0]["surface_kind"], "face")
        loops = hp.find_boundary_loops(res["F"])
        self.assertEqual(len(loops), 1)
        self.assertTrue(all(int(v) >= 5 * n_theta for v in loops[0]))

    def test_pinch_vertex_bowtie_loops_repaired(self):
        V, F = sphere(4, 40.0)
        F = np.asarray(F, dtype=np.int64)
        faces_of = {}
        for fi, tri in enumerate(F):
            for x in tri:
                faces_of.setdefault(int(x), []).append(fi)
        pinch_v = None
        cycle = None
        for cand, fs in faces_of.items():
            if len(fs) != 6:
                continue
            nbrs = {fi: [] for fi in fs}
            for i in range(len(fs)):
                ti = set(int(x) for x in F[fs[i]]) - {cand}
                for j in range(i + 1, len(fs)):
                    tj = set(int(x) for x in F[fs[j]]) - {cand}
                    if len(ti & tj) == 1:
                        nbrs[fs[i]].append(fs[j])
                        nbrs[fs[j]].append(fs[i])
            if not all(len(nbrs[fi]) == 2 for fi in fs):
                continue
            order = [fs[0]]
            prev = None
            cur = fs[0]
            ok = True
            while len(order) < len(fs):
                cands = [x for x in nbrs[cur] if x != prev and x not in order]
                if not cands:
                    ok = False
                    break
                nxt = cands[0]
                order.append(nxt)
                prev, cur = cur, nxt
            if ok and len(order) == len(fs):
                pinch_v = cand
                cycle = order
                break
        self.assertIsNotNone(pinch_v)
        # Remove two 2-face wedges separated by kept faces around pinch_v:
        # both open holes share only the pinch vertex (4 boundary edges there).
        removed = {cycle[0], cycle[1], cycle[3], cycle[4]}
        keep = np.array([fi not in removed for fi in range(len(F))], dtype=bool)
        F2 = F[keep]
        res = hp.repair_mesh(V, F2, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["failed_defects"], 0)
        repaired = [
            d for d in res["record"]["defects"] if d["outcome"] == "repaired"
        ]
        self.assertEqual(len(repaired), 2)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertTrue(np.array_equal(res["V"][:len(V)], V))

    def test_geometry_closed_patch_hump_skirt_repaired(self):
        V, F = sphere(5, 40.0)
        xy = np.linalg.norm(V[:, :2], axis=1)
        sigma = 2.1
        h = 2.5 * np.exp(-0.5 * (xy / sigma) ** 2)
        hump = (V[:, 2] > 30.0) & (xy <= 8.0)
        rad_dir = V / np.linalg.norm(V, axis=1, keepdims=True)
        Vh = V.copy()
        Vh[hump] = V[hump] + h[hump, None] * rad_dir[hump]
        res = hp.repair_mesh(Vh, F, mm_per_unit=1.0, cfg={})
        defects = res["record"]["defects"]
        self.assertEqual(len(defects), 1)
        d = defects[0]
        self.assertEqual(d["kind"], "closed-patch")
        self.assertEqual(d["outcome"], "repaired")
        self.assertEqual(res["record"]["failed_defects"], 0)
        Vo = res["V"]
        xy_o = np.linalg.norm(Vo[:, :2], axis=1)
        near = (Vo[:, 2] > 30.0) & (xy_o <= 5.5)
        rad = np.linalg.norm(Vo[near], axis=1)
        max_abs_radial_error = float(np.max(np.abs(rad - 40.0)))
        self.assertLessEqual(max_abs_radial_error, 0.18 + 1e-9)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])


    # ------------------------------------------------------------------ ticket 33 regressions
    def test_cgal_validate_rejects_disconnected_vertex_complex(self):
        V = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
            [10.0, 0.0, 1.0],
        ], dtype=np.float64)
        F = np.array([
            [0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3],
            [0, 5, 4], [0, 4, 6], [0, 6, 5], [4, 5, 6],
        ], dtype=np.int64)
        self.assertEqual(len(V), 8)
        cg._validate_edge_manifold(F)
        with self.assertRaises(cg.CGALFillError) as ctx:
            cg._validate_halfedge_mesh(F)
        self.assertIn("non-manifold-vertex-link", str(ctx.exception))

    def test_cgal_fill_refine_fair_with_distant_pinch_vertex(self):
        V, F = sphere(4, 40.0)
        cent = V[F].mean(axis=1)
        F = F[cent[:, 2] <= 32.0]
        loops = hp.find_boundary_loops(F)
        self.assertEqual(len(loops), 1)
        loop = [int(v) for v in loops[0]]
        pinch = int(np.argmin(V[:, 2]))
        base = len(V)
        Vp = np.vstack([
            V,
            V[pinch] + np.array([1.0, 0.0, 0.0]),
            V[pinch] + np.array([0.0, 1.0, 0.0]),
        ])
        Fp = np.vstack([
            F,
            np.array([[pinch, base, base + 1]], dtype=np.int64),
        ])
        Vfill, Ffill, _nv, _nf = cg.fill_hole(Vp, Fp, loop)
        self.assertTrue(np.array_equal(Vfill[:len(Vp)], Vp))
        self.assertTrue(np.array_equal(Ffill[:len(Fp)], Fp))

        face_ids = [
            fi for fi, tri in enumerate(Fp)
            if pinch not in set(int(x) for x in tri)
        ][:3]
        Vref, Fref, _nvr, _nfr = cg.refine(Vp, Fp, face_ids)
        self.assertTrue(np.array_equal(Vref[:len(Vp)], Vp))
        self.assertTrue(np.array_equal(Fref[:len(Fp)], Fp))

        rim = set(loop)
        used = sorted(set(int(x) for x in Fp.ravel()))
        target = next(
            v for v in used
            if v < len(V) and v != pinch and v not in rim
        )
        Vfair = cg.fair(Vp, Fp, [target])
        self.assertEqual(len(Vfair), len(Vp))
        mask = np.ones(len(Vp), dtype=bool)
        mask[target] = False
        self.assertTrue(np.array_equal(Vfair[mask], Vp[mask]))
        with self.assertRaises(cg.CGALFillError) as ctx:
            cg.fair(Vp, Fp, [pinch])
        self.assertEqual(str(ctx.exception), "non-manifold-fair-target")

    def test_sequential_holes_closed_cycle_plus_open_fan(self):
        V, F = sphere(4, 40.0)
        faces_of = {}
        for fi, tri in enumerate(F):
            for x in tri:
                faces_of.setdefault(int(x), []).append(fi)
        shared = None
        cycle = None
        for cand, fs in faces_of.items():
            if len(fs) != 6:
                continue
            nbrs = {fi: set() for fi in fs}
            for i in range(len(fs)):
                ti = set(int(x) for x in F[fs[i]]) - {cand}
                for j in range(i + 1, len(fs)):
                    tj = set(int(x) for x in F[fs[j]]) - {cand}
                    if len(ti & tj) == 1:
                        nbrs[fs[i]].add(fs[j])
                        nbrs[fs[j]].add(fs[i])
            if any(len(nbrs[fi]) != 2 for fi in fs):
                continue
            order = [fs[0]]
            prev = None
            cur = fs[0]
            while len(order) < len(fs):
                nxts = [x for x in nbrs[cur] if x != prev and x not in order]
                if not nxts:
                    break
                prev, cur = cur, nxts[0]
                order.append(cur)
            if len(order) == len(fs):
                shared = cand
                cycle = order
                break
        self.assertIsNotNone(shared)
        self.assertIsNotNone(cycle)
        # A three-face wedge and a single adjacent face share only the rim
        # vertex; one kept face separates them on each side.
        removed = {cycle[0], cycle[1], cycle[2], cycle[4]}
        keep = np.array([fi not in removed for fi in range(len(F))], dtype=bool)
        F2 = F[keep]
        res = hp.repair_mesh(V, F2, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertTrue(np.array_equal(res["V"][:len(V)], V))

    # ------------------------------------------------------------------ ticket 34 regressions
    def test_eroded_visibility_thin_rim_not_excised_as_stub_or_outline(self):
        V, F = curved_thin_shell()
        n_theta = int(round(110.0 / 1.5))
        n_z = int(round(90.0 / 1.5))
        n_node = (n_theta + 1) * (n_z + 1)

        def idx(i, j):
            return i * (n_z + 1) + j

        # (a) flat thin rim strip (height < 0.5 mm): visibility out-of-mask
        # must not be accepted as a stub.
        strip_a = np.zeros(len(V), dtype=bool)
        for i in range(30, 43):
            for j in (n_z - 1, n_z):
                strip_a[idx(i, j)] = True
        oom = np.where(strip_a, 1.0, 0.0)
        stub_res = dd.detect_stubs(V, F, out_of_mask_frac=oom)
        self.assertEqual(int(stub_res["face_mask"].sum()), 0)
        self.assertEqual(stub_res["stubs"], [])

        # (b) long unobserved rim strip whose perimeter exceeds the hole limit.
        strip_b = np.zeros(len(V), dtype=bool)
        for i in range(n_theta + 1):
            for j in (n_z - 1, n_z):
                strip_b[idx(i, j)] = True
                strip_b[n_node + idx(i, j)] = True
        strip_b_faces = dd._region_face_positions(
            F, set(int(v) for v in np.nonzero(strip_b)[0])
        )
        self.assertGreater(dd._region_boundary_perimeter(V, F, strip_b_faces), 150.0)
        nv = np.full(len(V), 8, dtype=np.uint8)
        nv[strip_b] = 0
        closed_res = dd.detect_closed_patches(
            V, F, n_views=nv, max_hole_perimeter_mm=150.0
        )
        self.assertEqual(len(closed_res["patches"]), 0)
        self.assertEqual(int(closed_res["face_mask"].sum()), 0)

        # (c) two adjacent visibility closed-patches, each perimeter < 150 mm,
        # whose merged removed component exceeds 150 mm.
        nv2 = np.full(len(V), 8, dtype=np.uint8)
        strip_c = np.zeros(len(V), dtype=bool)
        for i0, i1 in ((10, 35), (36, 61)):
            for i in range(i0, i1):
                for j in (n_z - 2, n_z - 1, n_z):
                    strip_c[idx(i, j)] = True
        nv2[strip_c] = 0
        closed2 = dd.detect_closed_patches(
            V, F, n_views=nv2, max_hole_perimeter_mm=150.0
        )
        self.assertEqual(len(closed2["patches"]), 2)
        perims = [
            dd._region_boundary_perimeter(V, F, p["face_indices"])
            for p in closed2["patches"]
        ]
        self.assertTrue(all(p < 150.0 for p in perims))
        comps = dd.connected_components_faces(closed2["face_mask"], F)
        self.assertEqual(len(comps), 1)
        self.assertGreater(dd._region_boundary_perimeter(V, F, comps[0]), 150.0)
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, existing_n_views=nv2)
        self.assertEqual(res["record"]["removed_faces_total"], 0)
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertFalse(
            any(d["outcome"] == "outline" for d in res["record"]["defects"])
        )

    def test_curved_edge_hole_tracks_quadric_intersection_no_launch(self):
        V, F, open_loop = curved_shell_edge_hole_fixture()
        span = hp.loop_span(V, open_loop)
        self.assertGreaterEqual(span, 12.0)
        self.assertLessEqual(span, 14.0)
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertEqual(len(res["record"]["defects"]), 1)
        d = res["record"]["defects"][0]
        self.assertEqual(d["outcome"], "repaired")
        self.assertEqual(d["surface_kind"], "edge")
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        inf_mask = res["vertex_attrs"]["inferred_edge"] == 1
        self.assertGreater(int(inf_mask.sum()), 0)
        inf = res["V"][inf_mask]
        rho_inf = np.hypot(inf[:, 0], inf[:, 1])
        circle_dist = np.sqrt((rho_inf - 85.0) ** 2 + (inf[:, 2] - 45.0) ** 2)
        self.assertLessEqual(float(circle_dist.max()), 0.35)
        new = res["V"][res["vertex_attrs"]["origin"] == 1]
        self.assertGreater(len(new), 0)
        self.assertLessEqual(float(curved_shell_surface_distance(new).max()), 0.35)

    def test_offset_root_along_bounded_and_first_root(self):
        e1 = np.array([1.0, 0.0, 0.0])
        e2 = np.array([0.0, 1.0, 0.0])
        n = np.array([0.0, 0.0, 1.0])
        origin = np.zeros(3)
        # Along q(d) = (0,0,0) - d*e1, f(d) = -(d - 1.2)(d - 12.0):
        # near root at 1.2 mm, far parabola-branch root at 12 mm.
        surface = {
            "origin": origin, "e1": e1, "e2": e2, "n": n,
            "coef": np.array([1.0, 0.0, 0.0, 13.2, 0.0, 14.4]),
            "rms": 0.0,
        }
        root = hp._offset_root_along(surface, np.zeros(3), e1, max_d=5.0)
        self.assertIsNotNone(root)
        self.assertAlmostEqual(float(root), 1.2, places=3)
        # Only a root at 12 mm: f(d) = d - 12, so max_d=5.0 finds none.
        far_surface = {
            "origin": origin, "e1": e1, "e2": e2, "n": n,
            "coef": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 12.0]),
            "rms": 0.0,
        }
        self.assertIsNone(hp._offset_root_along(far_surface, np.zeros(3), e1, max_d=5.0))

    def test_smooth_rim_edge_labels_absorbs_minor_third_corner(self):
        collapsed = hp._smooth_rim_edge_labels([0] * 10 + [1] * 10 + [2] * 2)
        self.assertEqual(len(set(collapsed)), 2)
        ntrans = sum(
            1 for i in range(len(collapsed))
            if collapsed[i] != collapsed[(i - 1) % len(collapsed)]
        )
        self.assertEqual(ntrans, 2)
        balanced = hp._smooth_rim_edge_labels([0] * 8 + [1] * 8 + [2] * 8)
        self.assertEqual(set(balanced), {0, 1, 2})

    # ------------------------------------------------------------------ ticket 35 regressions
    def test_edge_entry_rejects_far_3d_quadric_intersection_and_bounds_chord(self):
        from unittest import mock

        src = (PIPELINE / "lib" / "hole_patch.py").read_text(encoding="utf-8")
        self.assertIn("entry_3d_dist = float(np.linalg.norm(q - ent_p))", src)
        self.assertIn(
            'if entry_3d_dist > max(2.5, float(cfg["edge_entry_tol_mm"]) + wear_depth + noise_margin + 1.0):',
            src,
        )
        # Synthetic edge-entry check: shift the quadric intersection far along
        # the scanned edge line (small perpendicular distance, large 3D distance).
        V, F = box_surface(60, 40, 8, 1.0)
        F = cut_faces_near(V, F, (0, -20, 4), 6.0)
        orig = hp._quadric_intersection_nearest

        def far_along_edge(anchor, sa, sb):
            q = orig(anchor, sa, sb)
            if q is None:
                return None
            return np.asarray(q, dtype=np.float64) + np.array([20.0, 0.0, 0.0])

        with mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge):
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
        d = res["record"]["defects"][0]
        self.assertTrue(d["failed"])
        self.assertEqual(d["reason"], "edge-does-not-continue")

        # Baseline chord clamp bounds interior deviation from the straight line.
        self.assertIn("max_dev = max(1.0, min(3.5, 0.30 * dist))", src)
        self.assertIn("pts[idx] = p_lin + dev * (max_dev / dev_norm)", src)
        # Post-Step-8 envelope guard rejects a new vertex far outside the rim.
        Vh, Fh = sphere(5, 40.0)
        Fh = cut_faces_near(Vh, Fh, (0, 0, 40.0), 2.0)
        fill_orig = cg.fill_hole

        def far_fill(Vd, Fd, loop, continuity=1):
            V2, F2, new_v, new_f = fill_orig(Vd, Fd, loop, continuity=continuity)
            rim_center = V2[np.asarray(loop, dtype=np.int64)].mean(axis=0)
            far = rim_center + np.array([100.0, 0.0, 0.0])
            idx = len(V2)
            V2 = np.vstack([V2, far.reshape(1, 3)])
            new_v = list(int(x) for x in new_v) + [idx]
            return V2, F2, new_v, new_f

        with mock.patch.object(cg, "fill_hole", side_effect=far_fill):
            res2 = hp.repair_mesh(Vh, Fh, mm_per_unit=1.0, cfg={})
        d2 = res2["record"]["defects"][0]
        self.assertTrue(d2["failed"])
        self.assertEqual(d2["reason"], "patch-out-of-bounds")

    def test_group_surfaces_ignores_zero_normals_on_small_pinhole(self):
        n = 10
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        V = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(n)])
        normals = np.tile(np.array([[0.0, 0.0, 1.0]]), (n, 1))
        normals[2] = np.zeros(3)
        normals[7] = np.zeros(3)
        surfaces, labels_full = hp.group_surfaces(V, normals, list(range(n)))
        self.assertEqual(len(surfaces), 1)
        self.assertEqual(set(labels_full.keys()), set(range(n)))
        self.assertEqual(labels_full[2], 0)
        self.assertEqual(labels_full[7], 0)

    def test_group_surfaces_strict_rejects_tiny_dust_cluster_on_face_hole(self):
        n = 300
        n_dust = 12
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        V = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(n)])
        normals = np.tile(np.array([[0.0, 0.0, 1.0]]), (n, 1))
        tilt = math.radians(75.0)
        normals[:n_dust] = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
        surfaces, labels_full = hp.group_surfaces(V, normals, list(range(n)))
        self.assertEqual(len(surfaces), 1)
        self.assertEqual(len(labels_full), n)

    def test_group_surfaces_robust_k3_tolerates_curved_fillet_cluster(self):
        def ring_normals(axis, basis1, basis2, count, polar_deg, az_start_deg, az_span_deg):
            pol = math.radians(polar_deg)
            out = []
            for i in range(count):
                az = math.radians(az_start_deg + az_span_deg * i / max(1, count))
                out.append(
                    math.cos(pol) * axis
                    + math.sin(pol) * (math.cos(az) * basis1 + math.sin(az) * basis2)
                )
            return np.asarray(out, dtype=np.float64)

        axis_c = np.array([0.0, -1.0, 0.0])
        bx = np.array([1.0, 0.0, 0.0])
        bz = np.array([0.0, 0.0, 1.0])
        fillet_near = ring_normals(axis_c, bx, bz, 98, 25.0, 0.0, 360.0)
        fillet_far = ring_normals(axis_c, bx, bz, 12, 60.0, 200.0, 50.0)
        normals = np.vstack([
            np.tile(np.array([[0.0, 0.0, 1.0]]), (120, 1)),
            np.tile(np.array([[1.0, 0.0, 0.0]]), (120, 1)),
            fillet_near,
            fillet_far,
        ])
        n = len(normals)
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        V = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(n)])
        surfaces, labels_full = hp.group_surfaces(V, normals, list(range(n)))
        self.assertEqual(len(surfaces), 3)
        self.assertEqual(len(labels_full), n)

        tetra = np.array([
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ])
        tetra = tetra / np.linalg.norm(tetra, axis=1, keepdims=True)
        n_chaos = 320
        Nc = np.repeat(tetra, 80, axis=0)
        Vc = np.column_stack([
            np.cos(np.linspace(0.0, 2.0 * math.pi, n_chaos, endpoint=False)),
            np.sin(np.linspace(0.0, 2.0 * math.pi, n_chaos, endpoint=False)),
            np.zeros(n_chaos),
        ])
        with self.assertRaises(RuntimeError) as ctx:
            hp.group_surfaces(Vc, Nc, list(range(n_chaos)))
        self.assertEqual(str(ctx.exception), "surfaces-unclear")

    # ------------------------------------------------------------------ ticket 36 regressions
    def test_local_edge_bisector_tracks_curved_gradients(self):
        a_flat = {
            "origin": np.zeros(3),
            "e1": np.array([1.0, 0.0, 0.0]),
            "e2": np.array([0.0, 1.0, 0.0]),
            "n": np.array([0.0, 0.0, 1.0]),
            "coef": np.zeros(6),
            "rms": 0.0,
        }
        b_flat = {
            "origin": np.zeros(3),
            "e1": np.array([0.0, 0.0, 1.0]),
            "e2": np.array([1.0, 0.0, 0.0]),
            "n": np.array([0.0, 1.0, 0.0]),
            "coef": np.zeros(6),
            "rms": 0.0,
        }
        bis_flat = hp._local_edge_bisector(a_flat, b_flat, np.zeros(3))
        expected_flat = -np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
        self.assertTrue(np.allclose(bis_flat, expected_flat, atol=1e-12))

        # Curved outer cylinder wall (R=45) meeting a flat top plane.  Following
        # the cylinder's quadratic gradient over a curved arc rotates the local
        # bisector by more than 10 degrees.
        R = 45.0
        a_cyl = {
            "origin": np.array([R, 0.0, 0.0]),
            "e1": np.array([0.0, 1.0, 0.0]),
            "e2": np.array([0.0, 0.0, 1.0]),
            "n": np.array([1.0, 0.0, 0.0]),
            "coef": np.array([-1.0 / (2.0 * R), 0.0, 0.0, 0.0, 0.0, 0.0]),
            "rms": 0.0,
        }
        b_top = {
            "origin": np.array([0.0, 0.0, 45.0]),
            "e1": np.array([1.0, 0.0, 0.0]),
            "e2": np.array([0.0, 1.0, 0.0]),
            "n": np.array([0.0, 0.0, 1.0]),
            "coef": np.zeros(6),
            "rms": 0.0,
        }
        p0 = a_cyl["origin"].copy()
        u = 25.0
        p1 = (a_cyl["origin"] + u * a_cyl["e1"]
              - (u * u / (2.0 * R)) * a_cyl["n"])
        bis0 = hp._local_edge_bisector(a_cyl, b_top, p0)
        bis1 = hp._local_edge_bisector(a_cyl, b_top, p1)
        ga1 = hp.surface_gradient(a_cyl, p1)
        gb1 = hp.surface_gradient(b_top, p1)
        expected1 = -(ga1 / np.linalg.norm(ga1) + gb1 / np.linalg.norm(gb1))
        expected1 = expected1 / np.linalg.norm(expected1)
        self.assertTrue(np.allclose(bis1, expected1, atol=1e-12))
        cos_ang = max(-1.0, min(1.0, float(np.dot(bis0, bis1))))
        angle_deg = math.degrees(math.acos(cos_ang))
        self.assertGreater(angle_deg, 10.0)

        zero_grad = {
            "origin": np.zeros(3),
            "e1": np.array([1.0, 0.0, 0.0]),
            "e2": np.array([0.0, 1.0, 0.0]),
            "n": np.zeros(3),
            "coef": np.zeros(6),
            "rms": 0.0,
        }
        fallback = np.array([0.0, 0.0, -1.0])
        self.assertTrue(np.allclose(
            hp._local_edge_bisector(zero_grad, b_top, np.zeros(3), fallback), fallback
        ))

    def test_curved_worn_edge_hole_both_entries_stay_on_fillet(self):
        R = 45.0
        V, F, loop = curved_worn_shell_fixture(
            R=R, thickness=12.0, step=1.25, hole_radius=8.0
        )
        rim_pts = V[np.asarray(loop, dtype=np.int64)]
        rim_th = np.arctan2(rim_pts[:, 1], rim_pts[:, 0])
        lateral_drift = R * (1.0 - math.cos(float(rim_th.max() - rim_th.min())))
        self.assertGreater(lateral_drift, 2.0)
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertEqual(len(res["record"]["defects"]), 1)
        d = res["record"]["defects"][0]
        self.assertEqual(d["outcome"], "repaired")
        self.assertEqual(d["surface_kind"], "edge")
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        new = res["V"][res["vertex_attrs"]["origin"] == 1]
        self.assertGreater(len(new), 0)
        sd = curved_worn_shell_signed_distance(
            new, lambda th: 1.5, R=R, thickness=12.0
        )
        self.assertLessEqual(float(np.percentile(sd, 95)), 0.12 + 1e-9)
        self.assertLessEqual(float(np.max(np.abs(sd))), 0.20 + 1e-9)

    def test_curved_varying_wear_edge_hole_tracks_local_profiles(self):
        R = 45.0
        delta = 0.17

        def rfun(th):
            u = min(1.0, max(0.0, (float(th) + delta) / (2.0 * delta)))
            s = u * u * (3.0 - 2.0 * u)
            return 0.5 + 1.5 * s

        self.assertAlmostEqual(rfun(-delta), 0.5)
        self.assertAlmostEqual(rfun(delta), 2.0)
        V, F, loop = curved_worn_shell_fixture(
            R=R, thickness=12.0, step=1.25, hole_radius=8.0, rfun=rfun
        )
        rim_pts = V[np.asarray(loop, dtype=np.int64)]
        rim_th = np.arctan2(rim_pts[:, 1], rim_pts[:, 0])
        self.assertGreater(rfun(float(rim_th.max())) - rfun(float(rim_th.min())), 1.4)
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertEqual(len(res["record"]["defects"]), 1)
        d = res["record"]["defects"][0]
        self.assertEqual(d["outcome"], "repaired")
        self.assertEqual(d["surface_kind"], "edge")
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        new = res["V"][res["vertex_attrs"]["origin"] == 1]
        self.assertGreater(len(new), 0)
        sd = curved_worn_shell_signed_distance(
            new, rfun, R=R, thickness=12.0
        )
        self.assertLessEqual(float(np.max(np.abs(sd))), 0.25 + 1e-9)

    # ------------------------------------------------------------------ ticket 37 magenta seeding
    def test_magenta_seeded_extract_and_map_to_split_sherd(self):
        nx, ny = 6, 6
        V = np.array([[2.0 * i, 2.0 * j, 0.0]
                      for j in range(ny + 1) for i in range(nx + 1)], dtype=np.float64)
        F = []
        for j in range(ny):
            for i in range(nx):
                a = j * (nx + 1) + i
                b = a + 1
                c = a + (nx + 1)
                d = c + 1
                F.extend([[a, b, d], [a, d, c]])
        F = np.asarray(F, dtype=np.int64)
        cent = V[F].mean(axis=1)
        mag_mask = (cent[:, 0] >= 6.0) & (cent[:, 1] >= 6.0)
        self.assertTrue(bool(mag_mask.any()))
        self.assertTrue(bool((~mag_mask).any()))
        with tempfile.TemporaryDirectory() as td:
            obj_path, atlas_path = write_magenta_textured_obj(
                Path(td) / "sherd_textured.obj", V, F, mag_mask
            )
            Vs, Fs, mask = dd.extract_magenta_face_mask_from_textured_obj(str(obj_path))
            self.assertEqual(Vs.shape, (len(V), 3))
            self.assertEqual(Fs.shape, (len(F), 3))
            self.assertTrue(np.array_equal(mask, mag_mask))
            mm_per_unit = 2.0
            textured_mm = 1.0
            keep = cent[:, 0] <= 10.0
            F_target = F[keep]
            expected = mag_mask[keep]
            self.assertTrue(bool(expected.any()))
            self.assertTrue(bool((~expected).any()))
            V_sherd_units = V / mm_per_unit
            mapped = dd.map_magenta_faces_to_mesh(
                V_sherd_units * mm_per_unit, F_target,
                Vs * textured_mm, Fs, mask, tol_mm=0.5,
            )
            self.assertTrue(np.array_equal(mapped, expected))
            self.assertEqual(int(mapped.sum()), int(expected.sum()))
            empty = dd.map_magenta_faces_to_mesh(
                V_sherd_units * mm_per_unit, F_target,
                Vs, Fs, np.zeros(len(F), dtype=bool),
            )
            self.assertFalse(bool(empty.any()))

    def test_magenta_extract_openmvs_uv_and_jpeg_bleed(self):
        # 64x64 atlas with right-edge OpenMVS empty-color patch at y=2..4, x=62..63
        # and a JPEG 4:2:0-damped purple-magenta pixel at (y=2, x=61) next to clay.
        size = 64
        img = np.full((size, size, 3), (80, 90, 100), dtype=np.uint8)
        img[2:5, 62:64] = (255, 0, 255)
        img[2, 61] = (167, 48, 177)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            atlas_path = td / "atlas_map_Kd.png"
            cv2.imwrite(str(atlas_path), img)
            obj_path = td / "openmvs_uv.obj"
            # 6 triangles sharing simple valid vertex coordinates:
            # f0: degen UV at (62/64, 1-2/64) -> (W-1) lands on x=61 (bleed), W lands on x=62 (magenta)
            # f1: degen UV at (61/64, 1-2/64) -> damped purple adjacent to strict magenta -> True
            # f2: non-degen UV whose centroid lands at (61/64, 1-2/64) -> must stay False
            # f3: degen UV at (61/64, 1-3/64) -> clay pixel adjacent to strict magenta -> False
            # f4: degen UV at (60/64, 1-2/64) -> clay pixel -> False
            lines = [
                "v 0 0 0", "v 1 0 0", "v 0 1 0",
                # vt 1: right-edge empty-color corner (x=62, y=2)
                f"vt {62.0 / size:.9f} {1.0 - 2.0 / size:.9f}",
                # vt 2: damped purple border pixel (x=61, y=2)
                f"vt {61.0 / size:.9f} {1.0 - 2.0 / size:.9f}",
                # vt 3,4,5: non-degenerate triangle averaging to vt 2
                f"vt {61.0 / size - 0.01:.9f} {1.0 - 2.0 / size:.9f}",
                f"vt {61.0 / size + 0.01:.9f} {1.0 - 2.0 / size:.9f}",
                f"vt {61.0 / size:.9f} {1.0 - 2.0 / size:.9f}",
                # vt 6: clay directly adjacent to magenta (x=61, y=3)
                f"vt {61.0 / size:.9f} {1.0 - 3.0 / size:.9f}",
                # vt 7: clay (x=60, y=2)
                f"vt {60.0 / size:.9f} {1.0 - 2.0 / size:.9f}",
                "f 1/1 2/1 3/1",
                "f 1/2 2/2 3/2",
                "f 1/3 2/4 3/5",
                "f 1/6 2/6 3/6",
                "f 1/7 2/7 3/7",
            ]
            obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            _, _, mask = dd.extract_magenta_face_mask_from_textured_obj(
                str(obj_path), atlas_path=str(atlas_path)
            )
            self.assertEqual(mask.tolist(), [True, True, False, False, False])

    def test_magenta_seeded_catches_grazed_bump_and_skips_flat_or_crease(self):
        from unittest import mock
        V0, F = box_surface(40.0, 30.0, 8.0, 1.0)
        bump_xy = np.array([-8.0, -5.0])
        V = V0.copy()
        top_mask = V0[:, 2] > 3.5
        r2 = (V0[:, 0] - bump_xy[0]) ** 2 + (V0[:, 1] - bump_xy[1]) ** 2
        h = 1.8 * np.exp(-0.5 * r2 / (1.6 ** 2))
        V[top_mask, 2] += h[top_mask]
        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        d_bump = np.linalg.norm(cent[:, :2] - bump_xy, axis=1)
        bump_cand = np.nonzero(top_face & (d_bump < 2.0))[0]
        bump_seed = bump_cand[np.argsort(d_bump[bump_cand])][:3]
        flat_xy = np.array([8.0, -5.0])
        d_flat = np.linalg.norm(cent[:, :2] - flat_xy, axis=1)
        flat_cand = np.nonzero(top_face & (d_flat < 2.0))[0]
        flat_seed = flat_cand[np.argsort(d_flat[flat_cand])][:3]
        crease_point = np.array([0.0, 15.0, 4.0])
        d_crease = np.linalg.norm(cent - crease_point, axis=1)
        crease_seed = np.argsort(d_crease)[:4]
        mag_mask = np.zeros(len(F), dtype=bool)
        mag_mask[bump_seed] = True
        mag_mask[flat_seed] = True
        mag_mask[crease_seed] = True
        self.assertEqual(int(mag_mask.sum()), 10)
        crease_center = V[F[crease_seed]].mean(axis=0)
        orig_ref = dd._reference_frame_for_region

        def fake_ref(Vv, normals, tree, region_set, vertex_normals, adj=None, fold=None):
            arr = np.asarray(sorted(region_set), dtype=np.int64)
            if len(arr) and float(np.linalg.norm(Vv[arr].mean(axis=0) - crease_center)) <= 2.5:
                return None
            return orig_ref(Vv, normals, tree, region_set, vertex_normals, adj=adj, fold=fold)

        with mock.patch.object(dd, "_reference_frame_for_region", side_effect=fake_ref):
            det = dd.detect_magenta_seeded_patches(V, F, mag_mask)
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=mag_mask)
        self.assertEqual(det["mode"], "texture_magenta")
        self.assertEqual(len(det["patches"]), 1)
        patch = det["patches"][0]
        self.assertEqual(patch["seed"], "texture_magenta")
        self.assertGreaterEqual(int(patch["n_faces_removed"]), 3)
        reasons = sorted(s["reason"] for s in det["skipped"])
        self.assertEqual(reasons, ["flat-no-bump", "no-ref-small"])
        fcent = V[F].mean(axis=1)
        patch_faces = np.nonzero(det["face_mask"])[0]
        self.assertGreater(len(patch_faces), 0)
        self.assertLessEqual(
            float(np.linalg.norm(fcent[patch_faces, :2] - bump_xy, axis=1).max()), 7.0
        )
        self.assertFalse(bool(np.any(det["face_mask"][flat_seed])))
        self.assertFalse(bool(np.any(det["face_mask"][crease_seed])))
        rec = res["record"]
        self.assertEqual(rec["seed_mode"], "texture_magenta")
        self.assertEqual(rec["failed_defects"], 0)
        self.assertEqual(len(rec["defects"]), 1)
        self.assertEqual(rec["defects"][0]["kind"], "closed-patch")
        self.assertEqual(
            sorted(s["reason"] for s in rec["skipped_magenta_seeds"]),
            ["flat-no-bump", "no-ref-small"],
        )
        self.assertEqual(int(rec["removed_faces_total"]), int(det["face_mask"].sum()))
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        out_coords = set(tuple(np.round(p, 9)) for p in res["V"])
        far = np.linalg.norm(V[:, :2] - bump_xy, axis=1) > 8.0
        for p in V[far]:
            self.assertIn(tuple(np.round(p, 9)), out_coords)

    def test_magenta_seeded_skips_elongated_groove_and_preserves_rest(self):
        V0, F = box_surface(60.0, 40.0, 8.0, 1.0)
        V = V0.copy()
        top_mask = V0[:, 2] > 3.5
        bump_xy = np.array([-10.0, -8.0])
        r2 = (V0[:, 0] - bump_xy[0]) ** 2 + (V0[:, 1] - bump_xy[1]) ** 2
        h = 1.5 * np.exp(-0.5 * r2 / (2.5 ** 2))
        V[top_mask, 2] += h[top_mask]
        groove_y = 5.0
        groove_row = (
            top_mask
            & (np.abs(V0[:, 1] - groove_y) < 1e-9)
            & (V0[:, 0] >= -25.0)
            & (V0[:, 0] <= 5.0)
        )
        V[groove_row, 2] -= 0.8
        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        d_bump = np.linalg.norm(cent[:, :2] - bump_xy, axis=1)
        bump_seed = np.nonzero(top_face & (d_bump < 4.0))[0]
        groove_seed = np.nonzero(
            top_face
            & (np.abs(cent[:, 1] - groove_y) < 1.0)
            & (cent[:, 0] >= -25.0)
            & (cent[:, 0] <= 5.0)
        )[0]
        mag_mask = np.zeros(len(F), dtype=bool)
        mag_mask[bump_seed] = True
        mag_mask[groove_seed] = True
        self.assertGreater(len(bump_seed), 0)
        self.assertGreater(len(groove_seed), 0)
        det = dd.detect_magenta_seeded_patches(V, F, mag_mask)
        self.assertEqual(len(det["patches"]), 1)
        self.assertGreaterEqual(len(det["skipped"]), 1)
        reasons = [s["reason"] for s in det["skipped"]]
        self.assertTrue(any(r in ("seed-too-long", "elongated") for r in reasons))
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=mag_mask)
        rec = res["record"]
        self.assertEqual(rec["seed_mode"], "texture_magenta")
        self.assertEqual(rec["failed_defects"], 0)
        self.assertTrue(any(
            s["reason"] in ("seed-too-long", "elongated")
            for s in rec["skipped_magenta_seeds"]
        ))
        n_in = int(rec["n_faces_in"])
        untouched = n_in - int(rec["removed_faces_total"])
        self.assertGreater(float(untouched) / float(n_in), 0.90)
        out_coords = set(tuple(np.round(p, 9)) for p in res["V"])
        for p in V[groove_row]:
            self.assertIn(tuple(np.round(p, 9)), out_coords)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])

    def test_cli_textured_obj_auto_uses_magenta_mode_and_fallback_geometry(self):
        V0, F = box_surface(40.0, 30.0, 8.0, 1.0)
        bump_xy = np.array([-5.0, -3.0])
        V = V0.copy()
        top_mask = V0[:, 2] > 3.5
        r2 = (V0[:, 0] - bump_xy[0]) ** 2 + (V0[:, 1] - bump_xy[1]) ** 2
        h = 1.5 * np.exp(-0.5 * r2 / (2.0 ** 2))
        V[top_mask, 2] += h[top_mask]
        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        d_bump = np.linalg.norm(cent[:, :2] - bump_xy, axis=1)
        mag_seed = np.nonzero(top_face & (d_bump < 2.0))[0]
        self.assertGreater(len(mag_seed), 0)
        mag_mask = np.zeros(len(F), dtype=bool)
        mag_mask[mag_seed] = True
        with tempfile.TemporaryDirectory() as td:
            obj_path, atlas_path = write_magenta_textured_obj(
                Path(td) / "textured" / "sherd_textured.obj", V, F, mag_mask, prefix="sherd"
            )
            proc, ply, out_ply, out_json = self._run_single(
                V, F, Path(td) / "mag",
                extra=["--textured-obj", str(obj_path),
                       "--textured-atlas", str(atlas_path),
                       "--textured-mm-per-unit", "1.0"],
                name="sherd_001.ply",
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            rec = json.loads(out_json.read_text())
            self.assertEqual(rec["seed_mode"], "texture_magenta")
            self.assertIn("skipped_magenta_seeds", rec)
            self.assertIsNone(rec.get("visibility_source"))
            self.assertEqual(rec["failed_defects"], 0)
            proc2, ply2, out_ply2, out_json2 = self._run_single(
                V, F, Path(td) / "geo", name="sherd_001.ply",
            )
            self.assertEqual(proc2.returncode, 0, proc2.stdout + "\n" + proc2.stderr)
            rec2 = json.loads(out_json2.read_text())
            self.assertEqual(rec2["seed_mode"], "geometry")
            proc3, ply3, out_ply3, out_json3 = self._run_single(
                V, F, Path(td) / "texmod",
                extra=["--seed-mode", "texture_magenta"],
                name="sherd_001.ply",
            )
            self.assertEqual(proc3.returncode, 2, proc3.stdout + "\n" + proc3.stderr)
            self.assertFalse(out_ply3.exists())

    def test_cgal_refine_subdivides_coarse_patch_and_preserves_boundary(self):
        nx, ny = 24, 16
        verts = []
        idx_map = {}
        for j in range(ny + 1):
            for i in range(nx + 1):
                idx_map[(i, j)] = len(verts)
                verts.append([i * 0.5, j * 0.5, 0.0])
        V_s = np.asarray(verts, dtype=np.float64)
        faces = []
        for j in range(ny):
            for i in range(nx):
                if 2 <= i < nx - 2 and 2 <= j < ny - 2:
                    continue
                a, b, c, d = idx_map[(i, j)], idx_map[(i + 1, j)], idx_map[(i + 1, j + 1)], idx_map[(i, j + 1)]
                faces.append([a, b, c])
                faces.append([a, c, d])
        F_s = np.asarray(faces, dtype=np.int64)
        inner = min(hp.find_boundary_loops(F_s), key=len)
        T_glb = hp._orient_patch_faces(
            F_s, np.asarray(inner, dtype=np.int64)[cg.fill_polyline(V_s[inner])]
        )
        n0 = len(F_s)
        Fb = np.vstack([F_s, T_glb])
        fids = list(range(n0, len(Fb)))
        V2, F2, nv_ids, nf_ids = cg.refine(V_s, Fb, fids)
        self.assertGreater(len(nv_ids), 20)
        self.assertTrue(np.array_equal(V2[:len(V_s)], V_s))
        self.assertTrue(np.array_equal(F2[:n0], F_s))
        patch_tris = F2[np.concatenate([np.asarray(fids, dtype=np.int64), nf_ids])]
        e_lens = np.concatenate([
            np.linalg.norm(V2[patch_tris[:, 0]] - V2[patch_tris[:, 1]], axis=1),
            np.linalg.norm(V2[patch_tris[:, 1]] - V2[patch_tris[:, 2]], axis=1),
            np.linalg.norm(V2[patch_tris[:, 2]] - V2[patch_tris[:, 0]], axis=1),
        ])
        self.assertLess(float(e_lens.max()), 1.5)
        edge_cnt = {}
        for tri in F2:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                edge_cnt[k] = edge_cnt.get(k, 0) + 1
        self.assertTrue(all(cnt <= 2 for cnt in edge_cnt.values()))

    def test_failed_magenta_defect_rolls_back_and_stays_watertight(self):
        from unittest import mock

        V0, F = box_surface(60.0, 40.0, 8.0, 1.0)
        V = V0.copy()
        top_mask = V0[:, 2] > 3.5
        bump_xy = np.array([-8.0, -5.0])
        r2 = (V0[:, 0] - bump_xy[0]) ** 2 + (V0[:, 1] - bump_xy[1]) ** 2
        V[top_mask, 2] += 1.5 * np.exp(-0.5 * r2[top_mask] / (2.5 ** 2))
        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        mag_seed = np.nonzero(top_face & (np.linalg.norm(cent[:, :2] - bump_xy, axis=1) < 3.0))[0]
        mag_mask = np.zeros(len(F), dtype=bool)
        mag_mask[mag_seed] = True
        with mock.patch.object(cg, "fill_hole", side_effect=cg.CGALFillError("boom")):
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=mag_mask)
        self.assertTrue(res["failed"])
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertEqual(len(res["F"]), len(F))
        self.assertTrue(any(d.get("rolled_back") for d in res["record"]["defects"]))

    def test_magenta_outward_elongated_bump_accepted_while_groove_skipped(self):
        V0, F = box_surface(60.0, 40.0, 8.0, 1.0)
        V = V0.copy()
        top_mask = V0[:, 2] > 3.5
        # Elongated outward clamp bump (~3.2:1 aspect, +1.5 mm high, span ~8 mm).
        bc = np.array([-10.0, -8.0])
        dx = V0[:, 0] - bc[0]
        dy = V0[:, 1] - bc[1]
        V[top_mask, 2] += 1.5 * np.exp(-0.5 * ((dx[top_mask] / 3.0) ** 2 + (dy[top_mask] / 0.9) ** 2))
        # Elongated inward groove (-0.8 mm).
        gc = np.array([10.0, 8.0])
        gdx = V0[:, 0] - gc[0]
        gdy = V0[:, 1] - gc[1]
        groove_mask = top_mask & (np.abs(gdy) <= 1.0) & (np.abs(gdx) <= 6.0)
        V[groove_mask, 2] -= 0.8
        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        bump_seed = np.nonzero(
            top_face
            & (np.abs(cent[:, 0] - bc[0]) <= 4.0)
            & (np.abs(cent[:, 1] - bc[1]) <= 1.2)
        )[0]
        groove_seed = np.nonzero(
            top_face
            & (np.abs(cent[:, 0] - gc[0]) <= 6.0)
            & (np.abs(cent[:, 1] - gc[1]) <= 1.0)
        )[0]
        mag_mask = np.zeros(len(F), dtype=bool)
        mag_mask[bump_seed] = True
        mag_mask[groove_seed] = True
        det = dd.detect_magenta_seeded_patches(V, F, mag_mask)
        # Verify the outward bump was accepted (even if elong > 2.8) and groove was skipped.
        self.assertEqual(len(det["patches"]), 1)
        self.assertGreater(det["patches"][0]["center_mm"][0], -20.0)
        self.assertLess(det["patches"][0]["center_mm"][0], 0.0)
        self.assertGreaterEqual(len(det["skipped"]), 1)
        self.assertTrue(any(s["center_mm"][0] > 0.0 and s["reason"] == "elongated" for s in det["skipped"]))

    def test_two_surface_edge_fill_adds_interior_vertices_and_fairs_smoothly(self):
        V, F = curved_thin_shell(R=85.0, thickness=6.0, span_x=90.0, span_y=70.0, step=1.5, noise=0.02, seed=11)
        F_cut = cut_faces_near(V, F, (85.0, 0.0, 35.0), 7.0)
        res = hp.repair_mesh(V, F_cut, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        v_orig = res["vertex_attrs"]["origin"]
        v_inf = res["vertex_attrs"]["inferred_edge"]
        f_orig = res["face_attrs"]["origin"]
        interior_v = int(((v_orig == 1) & (v_inf == 0)).sum())
        self.assertGreater(interior_v, 0)
        nf = res["F"][f_orig == 1]
        Vout = res["V"]
        e_new = np.concatenate([
            np.linalg.norm(Vout[nf[:, 0]] - Vout[nf[:, 1]], axis=1),
            np.linalg.norm(Vout[nf[:, 1]] - Vout[nf[:, 2]], axis=1),
            np.linalg.norm(Vout[nf[:, 2]] - Vout[nf[:, 0]], axis=1),
        ])
        self.assertLess(float(np.percentile(e_new, 90)), 2.5)

    def test_two_surface_edge_fill_no_folded_crease_triangles(self):
        V, F = curved_thin_shell(R=85.0, thickness=6.0, span_x=90.0, span_y=70.0, step=1.5, noise=0.12, seed=23)
        F_cut = cut_faces_near(V, F, (85.0, 0.0, 35.0), 7.0)
        res = hp.repair_mesh(V, F_cut, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        Vout = res["V"]
        Fout = res["F"]
        fo = res["face_attrs"]["origin"]
        ef = {}
        for fi, tri in enumerate(Fout):
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                ef.setdefault(k, []).append(fi)
        def _fn(fi):
            a, b, c = Fout[fi]
            cr = np.cross(Vout[b] - Vout[a], Vout[c] - Vout[a])
            ln = float(np.linalg.norm(cr))
            return cr / ln if ln > 1e-15 else np.zeros(3, dtype=np.float64)
        angs = []
        for fl in ef.values():
            if len(fl) == 2 and fo[fl[0]] == 1 and fo[fl[1]] == 1:
                d = max(-1.0, min(1.0, float(np.dot(_fn(fl[0]), _fn(fl[1])))))
                angs.append(math.degrees(math.acos(d)))
        self.assertGreater(len(angs), 0)
        self.assertEqual(sum(1 for a in angs if a > 120.0), 0)
        self.assertLess(float(np.percentile(angs, 90)), 25.0)

    def test_magenta_skirt_absorbs_wide_outer_rise_and_steep_bump_peak(self):
        # Wide ~12 mm clamp bump on a flat sherd face with only a 3 mm magenta core
        # and a steep >35 deg peak/ridge sitting ~4.5 mm from the magenta core.
        V0, F = box_surface(60.0, 50.0, 10.0, 1.0)
        V = V0.copy()
        top_mask = V0[:, 2] > 4.5
        r_main = np.hypot(V0[:, 0], V0[:, 1])
        bump = 1.6 * np.exp(-0.5 * (r_main / 3.2) ** 2)
        # Steep secondary outward ridge/peak at x=5.0 mm (fold > 35 deg)
        r_peak = np.hypot(V0[:, 0] - 5.0, V0[:, 1])
        peak = 0.65 * np.exp(-0.5 * (r_peak / 0.9) ** 2)
        V[top_mask, 2] += bump[top_mask] + peak[top_mask]
        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 5.0) < 1e-9, axis=1)
        mag_mask = top_face & (np.hypot(cent[:, 0], cent[:, 1]) <= 1.6)
        det = dd.detect_magenta_seeded_patches(V, F, mag_mask)
        self.assertEqual(len(det["patches"]), 1)
        removed_v = set(det["patches"][0]["vertices"])
        peak_v = np.nonzero(top_mask & (r_peak <= 1.0))[0]
        self.assertGreater(len(peak_v), 0)
        self.assertTrue(all(int(v) in removed_v for v in peak_v))
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=mag_mask)
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        d = res["record"]["defects"][0]
        self.assertLessEqual(float(d["bulge_after_mm"]), 0.10 + 1e-6)
        self.assertLessEqual(float(d["dip_mm"]), 0.08 + 1e-6)
        Vout = res["V"]
        vo = res["vertex_attrs"]["origin"]
        # No surviving original peak vertex should remain > 0.20 mm above flat clay.
        orig_near = (vo == 0) & (Vout[:, 2] > 0.0) & (np.hypot(Vout[:, 0], Vout[:, 1]) <= 8.0)
        self.assertLessEqual(float(np.max(Vout[orig_near, 2] - 5.0)), 0.20 + 1e-6)

    def test_face_fill_eliminates_saucer_dip_and_rim_cliff(self):
        # Curved sherd face with a broad clamp bump whose rim leaves tilted/high shoulders.
        V, F = sphere(5, 60.0)
        r_xy = np.hypot(V[:, 0], V[:, 1])
        top = V[:, 2] > 30.0
        # Add outward clamp bump + slight tilted shoulder on one side
        V[top, 2] += 1.4 * np.exp(-0.5 * (r_xy[top] / 4.2) ** 2)
        V[top, 2] += 0.35 * np.exp(-0.5 * (np.hypot(V[top, 0] - 5.0, V[top, 1]) / 1.5) ** 2)
        cent = V[F].mean(axis=1)
        top_f = cent[:, 2] > 30.0
        mag_mask = top_f & (np.hypot(cent[:, 0], cent[:, 1]) <= 3.5)
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=mag_mask)
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertGreaterEqual(len(res["record"]["defects"]), 1)
        d = res["record"]["defects"][0]
        self.assertLessEqual(float(d["bulge_after_mm"]), 0.10 + 1e-6)
        self.assertLessEqual(float(d["dip_mm"]), 0.08 + 1e-6)
        Vout = res["V"]
        Fout = res["F"]
        fo = res["face_attrs"]["origin"]
        ef = {}
        for fi, tri in enumerate(Fout):
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                ef.setdefault(k, []).append(fi)
        def _fn(fi):
            a, b, c = Fout[fi]
            cr = np.cross(Vout[b] - Vout[a], Vout[c] - Vout[a])
            ln = float(np.linalg.norm(cr))
            return cr / ln if ln > 1e-15 else np.zeros(3, dtype=np.float64)
        rim_angs = []
        for fl in ef.values():
            if len(fl) == 2 and fo[fl[0]] != fo[fl[1]]:
                dot = max(-1.0, min(1.0, float(np.dot(_fn(fl[0]), _fn(fl[1])))))
                rim_angs.append(math.degrees(math.acos(dot)))
        self.assertGreater(len(rim_angs), 0)
        self.assertLess(float(np.percentile(rim_angs, 90)), 20.0)

    def test_rough_wavy_face_rim_has_no_clamp_crater_cliff(self):
        # Wavy/ridged sherd wall with a +0.8 mm clay ridge running straight across the hole rim.
        V0, F = box_surface(60.0, 50.0, 10.0, 1.0)
        V = V0.copy()
        top_mask = V0[:, 2] > 4.5
        # Smooth natural clay ridge across the rim (not a clamp bump)
        ridge = 0.8 * np.exp(-0.5 * ((V0[:, 1] - 0.0) / 5.0) ** 2)
        V[top_mask, 2] += ridge[top_mask]
        # Cut a hole directly through the ridge (mimicking a carved clamp bump on rough clay)
        F_cut = cut_faces_near(V, F, (0.0, 0.0, 5.8), 6.0)
        res = hp.repair_mesh(V, F_cut, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        Vout = res["V"]; Fout = res["F"]; fo = res["face_attrs"]["origin"]
        ef = {}
        for fi, tri in enumerate(Fout):
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                ef.setdefault((u, v) if u < v else (v, u), []).append(fi)
        def _fn(fi):
            a, b, c = Fout[fi]
            cr = np.cross(Vout[b] - Vout[a], Vout[c] - Vout[a])
            ln = float(np.linalg.norm(cr))
            return cr / ln if ln > 1e-15 else np.zeros(3, dtype=np.float64)
        rim_angs = [
            math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(_fn(fl[0]), _fn(fl[1])))))))
            for fl in ef.values() if len(fl) == 2 and fo[fl[0]] != fo[fl[1]]
        ]
        self.assertGreater(len(rim_angs), 0)
        self.assertLess(float(np.percentile(rim_angs, 90)), 25.0)
        self.assertLess(float(max(rim_angs)), 55.0)
        self.assertEqual(sum(1 for a in rim_angs if a > 60.0), 0)

    def test_narrow_edge_patch_rolling_stays_flush_at_side_rim(self):
        # Worn-edge hole with a relatively heavy rounded fillet close to side rims.
        V, F = rounded_slab(lambda x: 2.2, 0.5)
        F_cut = cut_faces_near(V, F, (0.0, -20.0, 4.0), 5.0)
        res = hp.repair_mesh(V, F_cut, mm_per_unit=1.0, cfg={})
        self.assertEqual(res["record"]["failed_defects"], 0)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        Vout = res["V"]; Fout = res["F"]; fo = res["face_attrs"]["origin"]
        ef = {}
        for fi, tri in enumerate(Fout):
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                ef.setdefault((u, v) if u < v else (v, u), []).append(fi)
        def _fn(fi):
            a, b, c = Fout[fi]
            cr = np.cross(Vout[b] - Vout[a], Vout[c] - Vout[a])
            ln = float(np.linalg.norm(cr))
            return cr / ln if ln > 1e-15 else np.zeros(3, dtype=np.float64)
        rim_angs = [
            math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(_fn(fl[0]), _fn(fl[1])))))))
            for fl in ef.values() if len(fl) == 2 and fo[fl[0]] != fo[fl[1]]
        ]
        self.assertGreater(len(rim_angs), 0)
        self.assertLess(float(np.percentile(rim_angs, 90)), 30.0)
        self.assertEqual(sum(1 for a in rim_angs if a > 120.0), 0)

    def test_rollback_overlapping_removed_components_deduplicates_faces(self):
        from unittest import mock

        V, F = box_surface(60.0, 40.0, 8.0, 1.0)
        cent = V[F].mean(axis=1)
        m1 = np.linalg.norm(cent - np.array([-2.0, -20.0, 4.0]), axis=1) <= 5.5
        m2 = np.linalg.norm(cent - np.array([2.0, -20.0, 4.0]), axis=1) <= 5.5
        fids1 = sorted(int(i) for i in np.nonzero(m1)[0])
        fids2 = sorted(int(i) for i in np.nonzero(m2)[0])
        self.assertGreater(len(set(fids1).intersection(fids2)), 0)
        union_mask = m1 | m2

        def _make_rec(fids):
            verts = set(int(v) for v in F[np.asarray(fids, dtype=np.int64)].ravel())
            return {
                "face_indices": fids,
                "n_faces_removed": len(fids),
                "vertices": verts,
                "n_vertices_removed": len(verts),
                "removed_area_mm2": float(dd.face_areas(V, F[np.asarray(fids, dtype=np.int64)]).sum()),
            }

        fake_closed = {
            "face_mask": union_mask,
            "patches": [_make_rec(fids1), _make_rec(fids2)],
            "skipped": [],
        }

        orig_q = hp._quadric_intersection_nearest

        def far_along_edge(anchor, sa, sb):
            q = orig_q(anchor, sa, sb)
            if q is None:
                return None
            return np.asarray(q, dtype=np.float64) + np.array([20.0, 0.0, 0.0])

        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_closed), \
             mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge):
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=union_mask)

        self.assertEqual(len(res["record"]["defects"]), 1)
        d = res["record"]["defects"][0]
        self.assertTrue(d["failed"])
        self.assertTrue(d["rolled_back"])
        self.assertEqual(d["reason"], "edge-does-not-continue")
        Fout = res["F"]
        unique_tris = {tuple(sorted((int(t[0]), int(t[1]), int(t[2])))) for t in Fout}
        self.assertEqual(len(unique_tris), len(Fout))
        self.assertEqual(len(Fout), len(F))
        self.assertEqual(hp.find_boundary_loops(Fout), [])
        edge_cnt = {}
        for tri in Fout:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                edge_cnt[k] = edge_cnt.get(k, 0) + 1
        self.assertTrue(all(cnt == 2 for cnt in edge_cnt.values()))
        self.assertEqual(res["record"]["removed_faces_total"], 0)

    def test_open_hole_edge_failure_uses_watertight_fallback_when_enabled(self):
        from unittest import mock

        V, F = box_surface(60, 40, 8, 1.0)
        F = cut_faces_near(V, F, (0, -20, 4), 6.0)
        orig = hp._quadric_intersection_nearest

        def far_along_edge(anchor, sa, sb):
            q = orig(anchor, sa, sb)
            if q is None:
                return None
            return np.asarray(q, dtype=np.float64) + np.array([20.0, 0.0, 0.0])

        with mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge):
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={"fallback_fill_open_holes": True})

        self.assertFalse(res["failed"])
        self.assertEqual(len(res["record"]["defects"]), 1)
        d = res["record"]["defects"][0]
        self.assertFalse(d["failed"])
        self.assertEqual(d["outcome"], "repaired-fallback")
        self.assertTrue(d["fallback"])
        self.assertEqual(d["fallback_reason"], "edge-does-not-continue")
        self.assertTrue(str(d["method"]).startswith("cgal-liepa-fallback-c"))
        Fout = res["F"]
        self.assertEqual(hp.find_boundary_loops(Fout), [])
        unique_tris = {tuple(sorted((int(t[0]), int(t[1]), int(t[2])))) for t in Fout}
        self.assertEqual(len(unique_tris), len(Fout))
        edge_cnt = {}
        for tri in Fout:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                edge_cnt[k] = edge_cnt.get(k, 0) + 1
        self.assertTrue(all(cnt == 2 for cnt in edge_cnt.values()))
        new_mask = res["vertex_attrs"]["origin"] == 1
        if np.any(new_mask):
            self.assertTrue(np.all(res["vertex_attrs"]["inferred_edge"][new_mask] == 1))

    def test_carved_closed_patch_still_rolls_back_even_with_fallback_enabled(self):
        from unittest import mock

        V, F = box_surface(60.0, 40.0, 8.0, 1.0)
        cent = V[F].mean(axis=1)
        m1 = np.linalg.norm(cent - np.array([-2.0, -20.0, 4.0]), axis=1) <= 5.5
        fids1 = sorted(int(i) for i in np.nonzero(m1)[0])
        verts = set(int(v) for v in F[np.asarray(fids1, dtype=np.int64)].ravel())
        fake_closed = {
            "face_mask": m1,
            "patches": [{
                "face_indices": fids1,
                "n_faces_removed": len(fids1),
                "vertices": verts,
                "n_vertices_removed": len(verts),
                "removed_area_mm2": float(dd.face_areas(V, F[np.asarray(fids1, dtype=np.int64)]).sum()),
            }],
            "skipped": [],
        }
        orig_q = hp._quadric_intersection_nearest

        def far_along_edge(anchor, sa, sb):
            q = orig_q(anchor, sa, sb)
            if q is None:
                return None
            return np.asarray(q, dtype=np.float64) + np.array([20.0, 0.0, 0.0])

        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_closed), \
             mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge):
            res = hp.repair_mesh(
                V, F, mm_per_unit=1.0,
                cfg={"fallback_fill_open_holes": True},
                magenta_face_mask=m1,
            )

        self.assertTrue(res["failed"])
        d = res["record"]["defects"][0]
        self.assertTrue(d["failed"])
        self.assertTrue(d["rolled_back"])
        self.assertEqual(d["reason"], "edge-does-not-continue")

    def test_open_hole_fallback_drops_to_c0_when_c1_blows_envelope(self):
        from unittest import mock

        V, F = box_surface(60, 40, 8, 1.0)
        F = cut_faces_near(V, F, (0, -20, 4), 6.0)
        orig_q = hp._quadric_intersection_nearest
        orig_fill = cg.fill_hole

        def far_along_edge(anchor, sa, sb):
            q = orig_q(anchor, sa, sb)
            if q is None:
                return None
            return np.asarray(q, dtype=np.float64) + np.array([20.0, 0.0, 0.0])

        def bad_c1_good_c0(Vd, Fd, loop, continuity=1):
            V2, F2, new_v, new_f = orig_fill(Vd, Fd, loop, continuity=continuity)
            if int(continuity) == 1:
                rim_center = V2[np.asarray(loop, dtype=np.int64)].mean(axis=0)
                idx = len(V2)
                V2 = np.vstack([V2, (rim_center + np.array([100.0, 0.0, 0.0])).reshape(1, 3)])
                new_v = list(int(x) for x in new_v) + [idx]
            return V2, F2, new_v, new_f

        with mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge), \
             mock.patch.object(cg, "fill_hole", side_effect=bad_c1_good_c0):
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={"fallback_fill_open_holes": True})

        self.assertFalse(res["failed"])
        d = res["record"]["defects"][0]
        self.assertEqual(d["outcome"], "repaired-fallback")
        self.assertEqual(d["method"], "cgal-liepa-fallback-c0")
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])

    def test_detect_and_trim_folded_thin_fin(self):
        # Build a watertight slab with a folded double-sided coarse bridging fin
        # extruded cleanly along one strip on the top face (z = +4.0).
        V, F = box_surface(60, 40, 8, 1.0)
        # Cut the exact grid band: x in [-16, 16], y in [-2, 2], z = +4
        keep = []
        for tri in F:
            pts = V[tri]
            if (
                np.all(np.abs(pts[:, 2] - 4.0) < 1e-6)
                and np.all((pts[:, 0] >= -16.0 - 1e-6) & (pts[:, 0] <= 16.0 + 1e-6))
                and np.all((pts[:, 1] >= -2.0 - 1e-6) & (pts[:, 1] <= 2.0 + 1e-6))
            ):
                continue
            keep.append(tri)
        F_open = np.asarray(keep, dtype=np.int64)
        v_map = {(round(float(V[i, 0]), 4), round(float(V[i, 1]), 4), round(float(V[i, 2]), 4)): i
                 for i in range(len(V))}
        v_idx = {}
        for x in range(-16, 17):
            for y in (-2, 2):
                v_idx[(x, y)] = v_map[(float(x), float(y), 4.0)]
        end_mids = {}
        for x in (-16, 16):
            for y in (-1, 0, 1):
                end_mids[(x, y)] = v_map[(float(x), float(y), 4.0)]

        # Create a coarse double-sided overhanging blade (like A04 sherd_11's web fin):
        # rises gently to y=2.6, z=4.6 and folds steeply back down (~155 deg, thickness ~0.6 mm,
        # opposite normals dot ~ -0.9).
        V_list = V.tolist()
        xs_fin = [-16.0, -12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0, 16.0]
        crest_lo, crest_hi = [], []
        for x in xs_fin:
            il = len(V_list)
            V_list.append([float(x), 2.55, 4.65])
            ih = len(V_list)
            V_list.append([float(x), 2.55, 4.40])
            crest_lo.append(il)
            crest_hi.append(ih)

        # Ensure consistent outward (+z / -y / +y) winding on every triangle
        new_tris = []
        for k in range(len(xs_fin) - 1):
            x0, x1 = int(xs_fin[k]), int(xs_fin[k + 1])
            for x in range(x0, x1):
                new_tris.append([v_idx[(x, -2)], v_idx[(x + 1, -2)], crest_lo[k]])
            new_tris.append([v_idx[(x1, -2)], crest_lo[k + 1], crest_lo[k]])
            for x in range(x0, x1):
                new_tris.append([v_idx[(x + 1, 2)], v_idx[(x, 2)], crest_hi[k]])
            new_tris.append([v_idx[(x1, 2)], crest_hi[k], crest_hi[k + 1]])
            new_tris.append([crest_lo[k], crest_lo[k + 1], crest_hi[k + 1]])
            new_tris.append([crest_lo[k], crest_hi[k + 1], crest_hi[k]])
        e_l0, e_l1, e_l2, e_l3, e_l4 = (
            v_idx[(-16, -2)], end_mids[(-16, -1)], end_mids[(-16, 0)], end_mids[(-16, 1)], v_idx[(-16, 2)]
        )
        new_tris.extend([
            [e_l0, crest_lo[0], e_l1],
            [e_l1, crest_lo[0], e_l2],
            [e_l2, crest_lo[0], crest_hi[0]],
            [e_l2, crest_hi[0], e_l3],
            [e_l3, crest_hi[0], e_l4],
        ])
        e_r0, e_r1, e_r2, e_r3, e_r4 = (
            v_idx[(16, -2)], end_mids[(16, -1)], end_mids[(16, 0)], end_mids[(16, 1)], v_idx[(16, 2)]
        )
        new_tris.extend([
            [e_r1, crest_lo[-1], e_r0],
            [e_r2, crest_lo[-1], e_r1],
            [e_r2, crest_hi[-1], crest_lo[-1]],
            [e_r3, crest_hi[-1], e_r2],
            [e_r4, crest_hi[-1], e_r3],
        ])
        V_fin = np.asarray(V_list, dtype=np.float64)
        F_fin = np.vstack([F_open, np.asarray(new_tris, dtype=np.int64)])
        self.assertEqual(hp.find_boundary_loops(F_fin), [])
        self.assertTrue(hp._check_manifold_and_unique(F_fin))

        empty_mag = np.zeros(len(F_fin), dtype=bool)
        res_off = hp.repair_mesh(
            V_fin, F_fin, mm_per_unit=1.0,
            cfg={"seed_mode": "texture_magenta"},
            magenta_face_mask=empty_mag,
        )
        self.assertEqual(len(res_off["F"]), len(F_fin))
        self.assertEqual(len(res_off["record"]["defects"]), 0)

        res_on = hp.repair_mesh(
            V_fin, F_fin, mm_per_unit=1.0,
            cfg={"seed_mode": "texture_magenta", "trim_thin_fins": True,
                 "thin_fin_min_edge_mm": 2.0, "thin_fin_edge_mult": 2.5,
                 "thin_fin_grow_edge_mm": 1.8, "thin_fin_grow_edge_mult": 2.0,
                 "thin_fin_min_aspect": 3.0},
            magenta_face_mask=empty_mag,
        )
        self.assertFalse(res_on["failed"])
        self.assertEqual(hp.find_boundary_loops(res_on["F"]), [])
        self.assertTrue(hp._check_manifold_and_unique(res_on["F"]))
        kinds = [d["kind"] for d in res_on["record"]["defects"]]
        self.assertIn("thin-fin", kinds)
        self.assertLess(float(res_on["V"][:, 2].max()), 4.5)

    def test_smooth_unfolded_coarse_faces_untouched_by_thin_fin_trimmer(self):
        # A coarse flat box (step=4.0 mm) has 90 deg corners only (no >120 deg fold),
        # mimicking A04 sherd_10's smooth unfolded coarse clay wall.
        V, F = box_surface(60, 40, 8, 4.0)
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={"trim_thin_fins": True})
        self.assertFalse(res["failed"])
        self.assertEqual(len(res["record"]["defects"]), 0)
        self.assertTrue(np.array_equal(res["V"], V))
        self.assertTrue(np.array_equal(res["F"], F))

    def test_oversized_magenta_strip_rescues_protruding_spike_only(self):
        # 60x40x8 slab with a 40 mm magenta strip along y=0, z=+4.0 and a 6 mm clamp spike at x=0, y=0.
        V0, F = box_surface(60.0, 40.0, 8.0, 1.0)
        V = V0.copy()
        top_mask = V0[:, 2] > 3.5
        r2 = V0[:, 0] ** 2 + V0[:, 1] ** 2
        spike = np.maximum(0.0, 6.0 * (1.0 - np.sqrt(r2) / 3.5))
        V[top_mask, 2] += spike[top_mask]

        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        strip_mask = top_face & (np.abs(cent[:, 0]) <= 20.0) & (np.abs(cent[:, 1]) <= 2.5)
        self.assertGreater(int(strip_mask.sum()), 100)

        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=strip_mask)
        self.assertFalse(res["failed"], res["record"]["defects"])
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertTrue(hp._check_manifold_and_unique(res["F"]))
        self.assertGreaterEqual(len(res["record"]["defects"]), 1)
        self.assertLess(float(res["V"][:, 2].max()), 4.5)
        # Flat far end of the strip (x >= 15) must remain intact.
        self.assertLess(int(res["record"]["removed_faces_total"]), int(strip_mask.sum()))

    def test_oversized_magenta_flat_strip_stays_skipped(self):
        # Same 40 mm magenta strip along a flat rim corner, with zero protrusion.
        V, F = box_surface(60.0, 40.0, 8.0, 1.0)
        cent = V[F].mean(axis=1)
        strip_mask = (
            (cent[:, 0] >= -20.0)
            & (cent[:, 0] <= 20.0)
            & (cent[:, 1] >= 17.5)
            & (cent[:, 2] >= 1.5)
        )
        self.assertGreater(int(strip_mask.sum()), 80)

        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=strip_mask)
        self.assertFalse(res["failed"])
        self.assertEqual(len(res["record"]["defects"]), 0)
        self.assertEqual(int(res["record"]["removed_faces_total"]), 0)
        self.assertTrue(np.array_equal(res["V"], V))
        self.assertTrue(np.array_equal(res["F"], F))
        reasons = [s["reason"] for s in res["record"]["skipped_magenta_seeds"]]
        self.assertIn("seed-too-long", reasons)

    def test_nearby_separate_magenta_bumps_evaluated_independently(self):
        # Two 12 mm clamp bumps placed 3 mm apart so cluster_radius_mm=4.0 merges them
        # into one >27 mm cluster unless split into 3D edge-connected components first.
        V0, F = box_surface(70.0, 40.0, 8.0, 1.0)
        V = V0.copy()
        top_mask = V0[:, 2] > 3.5
        c1 = np.array([-8.0, 0.0])
        c2 = np.array([8.0, 0.0])
        h1 = 2.0 * np.exp(-0.5 * ((V0[:, 0] - c1[0]) ** 2 + (V0[:, 1] - c1[1]) ** 2) / (2.0 ** 2))
        h2 = 2.0 * np.exp(-0.5 * ((V0[:, 0] - c2[0]) ** 2 + (V0[:, 1] - c2[1]) ** 2) / (2.0 ** 2))
        V[top_mask, 2] += (h1 + h2)[top_mask]

        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        m1 = top_face & (np.linalg.norm(cent[:, :2] - c1, axis=1) <= 6.2)
        m2 = top_face & (np.linalg.norm(cent[:, :2] - c2, axis=1) <= 6.2)
        mag_mask = m1 | m2

        # Gap between the two masks is ~3.6 mm (< cluster_radius_mm=4.0).
        det = dd.detect_magenta_seeded_patches(V, F, mag_mask, cluster_radius_mm=4.5)
        self.assertEqual(len(det["patches"]), 2, det["skipped"])
        self.assertEqual(len(det["skipped"]), 0)
        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={"magenta_cluster_radius_mm": 4.5}, magenta_face_mask=mag_mask)
        self.assertFalse(res["failed"], res["record"]["defects"])
        self.assertGreaterEqual(len(res["record"]["defects"]), 1)
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertLess(float(res["V"][:, 2].max()), 4.5)

    def test_carved_patch_touching_open_hole_does_not_create_unfillable_outline(self):
        # Smaller 40x30x8 slab with max_hole_perimeter_mm=60.0 to mirror A01 sherd_06:
        # - pre-existing open hole on top face: perimeter ~40-48 mm (< 60 mm)
        # - adjacent magenta bump on top face: own perimeter ~35-45 mm (< 60 mm)
        # - carving the bump next to the hole would merge them into a loop > 60 mm.
        # Guard must drop the offending carved patch and cleanly close the open hole.
        V0, F = box_surface(40.0, 30.0, 8.0, 1.0)
        V = V0.copy()
        bump_xy = np.array([7.0, 0.0])
        top_mask = V0[:, 2] > 3.5
        r2 = (V0[:, 0] - bump_xy[0]) ** 2 + (V0[:, 1] - bump_xy[1]) ** 2
        V[top_mask, 2] += (1.8 * np.exp(-0.5 * r2 / (2.0 ** 2)))[top_mask]

        # Cut a clean rectangular open hole at x in [-10, 0], y in [-5, 5], z = +4.0 (perim = 40 mm < 60 mm)
        cent0 = V0[F].mean(axis=1)
        top_f = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        hole_cut = top_f & (cent0[:, 0] >= -10.0) & (cent0[:, 0] <= 0.0) & (cent0[:, 1] >= -5.0) & (cent0[:, 1] <= 5.0)
        F_open = F[~hole_cut]
        loops_in = hp.find_boundary_loops(F_open)
        self.assertEqual(len(loops_in), 1)
        perim_in = hp.loop_perimeter(V, loops_in[0])
        self.assertLess(perim_in, 60.0)

        # Magenta bump right next to the open hole (x in [0, 13], y in [-5, 5])
        cent_open = V0[F_open].mean(axis=1)
        top_open = np.all(np.abs(V0[F_open, 2] - 4.0) < 1e-9, axis=1)
        mag_mask = top_open & (np.linalg.norm(cent_open[:, :2] - bump_xy, axis=1) <= 5.5)
        self.assertGreater(int(mag_mask.sum()), 20)

        # Confirm that carving this bump on its own has perim < 60 mm, while union with hole is > 60 mm.
        res = hp.repair_mesh(
            V, F_open, mm_per_unit=1.0,
            cfg={"max_hole_perimeter_mm": 60.0, "fallback_fill_open_holes": True},
            magenta_face_mask=mag_mask,
        )
        self.assertEqual(hp.find_boundary_loops(res["F"]), [], res["record"]["defects"])
        self.assertEqual(res["record"]["failed_defects"], 0, res["record"]["defects"])
        self.assertFalse(any(d.get("outcome") == "outline" for d in res["record"]["defects"]), res["record"]["defects"])

    def test_open_hole_fallback_multisurface_uses_c0_without_overshoot(self):
        from unittest import mock

        V, F = box_surface(60, 40, 8, 1.0)
        F = cut_faces_near(V, F, (0, -20, 4), 6.0)
        orig = hp._quadric_intersection_nearest

        def far_along_edge(anchor, sa, sb):
            q = orig(anchor, sa, sb)
            if q is None:
                return None
            return np.asarray(q, dtype=np.float64) + np.array([20.0, 0.0, 0.0])

        with mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge):
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={"fallback_fill_open_holes": True})

        self.assertFalse(res["failed"], res["record"]["defects"])
        self.assertEqual(len(res["record"]["defects"]), 1)
        d = res["record"]["defects"][0]
        self.assertEqual(d["outcome"], "repaired-fallback")
        self.assertEqual(d["method"], "cgal-liepa-fallback-c0")
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertLessEqual(float(res["V"][:, 2].max()), 4.05)

    def test_long_protruding_clamp_bar_patched_completely(self):
        # 70x45x8 slab with a 35 mm-long smooth clamp bar on top face (z=+4.0).
        # Only the narrow center strip (|y| <= 2.0) is magenta; raised flanks (2.0 < |y| <= 4.5)
        # are non-magenta, mimicking photographed grey clamp flanks.
        V0, F = box_surface(70.0, 45.0, 8.0, 1.0)
        V = V0.copy()
        top_mask = V0[:, 2] > 3.5
        ax = np.abs(V0[:, 0])
        ay = np.abs(V0[:, 1])
        tx = np.clip((17.5 - ax) / 3.0, 0.0, 1.0)
        ty = np.cos(0.5 * math.pi * np.clip(ay / 4.5, 0.0, 1.0))
        bar_h = 3.0 * tx * np.where(ay < 4.5, ty, 0.0)
        V[top_mask, 2] += bar_h[top_mask]

        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        bar_mask = top_face & (np.abs(cent[:, 0]) <= 17.5) & (np.abs(cent[:, 1]) <= 2.0)
        self.assertGreater(int(bar_mask.sum()), 80)

        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=bar_mask)
        self.assertFalse(res["failed"], res["record"]["defects"])
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertTrue(hp._check_manifold_and_unique(res["F"]))
        self.assertGreaterEqual(len(res["record"]["defects"]), 1)
        self.assertLess(float(res["V"][:, 2].max()), 4.5)

    def test_long_bar_merged_with_adjacent_clamp_pad_within_bar_perimeter_cap(self):
        # 70x45x8 slab with a 32 mm raised clamp bar (x in [-16, 16], y in [-4, 4])
        # touching an adjacent 14 mm clamp pad (x in [14, 24], y in [4, 16]).
        # With max_hole_perimeter_mm=115.0 and long_bar_max_perimeter_mm=170.0,
        # each individual patch is under 115 mm (110.6 & 70.9) while their merged
        # union loop is 119.5 mm (between 115 and 170 mm); the closed long-bar cap
        # must repair both cleanly.
        V0, F = box_surface(70.0, 45.0, 8.0, 1.0)
        V = V0.copy()
        top_mask = V0[:, 2] > 3.5
        ax = np.abs(V0[:, 0])
        ay = np.abs(V0[:, 1])
        tx = np.clip((16.0 - ax) / 3.0, 0.0, 1.0)
        ty = np.cos(0.5 * math.pi * np.clip(ay / 4.5, 0.0, 1.0))
        bar_h = 3.0 * tx * np.where(ay < 4.5, ty, 0.0)
        pad_r = np.sqrt((V0[:, 0] - 18.0) ** 2 + (V0[:, 1] - 8.0) ** 2)
        pad_h = 2.0 * np.exp(-0.5 * (pad_r / 2.5) ** 2)
        V[top_mask, 2] += np.maximum(bar_h, pad_h)[top_mask]

        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        bar_mask = top_face & (np.abs(cent[:, 0]) <= 16.0) & (np.abs(cent[:, 1]) <= 2.0)
        pad_mask = top_face & (np.hypot(cent[:, 0] - 18.0, cent[:, 1] - 8.0) <= 5.5)
        mag_mask = bar_mask | pad_mask

        res = hp.repair_mesh(
            V, F, mm_per_unit=1.0,
            cfg={"max_hole_perimeter_mm": 115.0, "long_bar_max_perimeter_mm": 170.0},
            magenta_face_mask=mag_mask,
        )
        self.assertFalse(res["failed"], res["record"]["defects"])
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertTrue(hp._check_manifold_and_unique(res["F"]))
        self.assertGreaterEqual(len(res["record"]["defects"]), 1)
        self.assertLess(float(res["V"][:, 2].max()), 4.5)


    def test_ridged_sherd_no_ref_magenta_clamp_skirt_removes_spike_and_preserves_ridge(self):
        # 70x50x10 slab with a pronounced lengthwise natural clay wave/ridge on z=+5.0
        # so the 12 mm global quadric ref around a clamp seed beside it returns None,
        # mirroring D02 sherd_02. The steep ridge-facing flank of the clamp stub is
        # left non-magenta, and a 2-face non-magenta pinhole sits inside the magenta core.
        V0, F = box_surface(70.0, 50.0, 10.0, 1.0)
        top_mask = V0[:, 2] > 4.5
        y = V0[:, 1]
        x = V0[:, 0]
        wave = (
            2.5 * np.exp(-0.5 * ((y + 2.5) / 2.0) ** 2)
            - 2.5 * np.exp(-0.5 * ((y + 8.5) / 2.0) ** 2)
        )
        V_wave = V0.copy()
        V_wave[top_mask, 2] += wave[top_mask]

        tx = np.clip((10.0 - np.abs(x)) / 2.0, 0.0, 1.0)
        ty = np.where((y >= 2.0) & (y <= 10.0), np.sin(math.pi * np.clip((y - 2.0) / 8.0, 0.0, 1.0)), 0.0)
        stub = 3.5 * tx * ty
        V = V_wave.copy()
        V[top_mask, 2] += stub[top_mask]

        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 5.0) < 1e-9, axis=1)
        mag_mask = top_face & (np.abs(cent[:, 0]) <= 8.0) & (cent[:, 1] >= 4.0) & (cent[:, 1] <= 9.0)
        pinhole = top_face & (cent[:, 0] >= 0.0) & (cent[:, 0] <= 1.0) & (cent[:, 1] >= 6.0) & (cent[:, 1] <= 7.0)
        self.assertEqual(int(pinhole.sum()), 2)
        mag_mask = mag_mask & (~pinhole)
        self.assertGreater(int(mag_mask.sum()), 60)

        # Confirm the raw magenta seed indeed has ref is None (no global quadric fit).
        normals_in = dd.compute_vertex_normals(V, F)
        fold_in = dd.compute_vertex_fold_deg(V, F)
        adj_in = dd.vertex_adjacency_arrays(V, F)
        seed_v = set(int(v) for v in F[mag_mask].ravel())
        from scipy.spatial import cKDTree
        ref = dd._reference_frame_for_region(V, normals_in, cKDTree(V), seed_v, normals_in, adj=adj_in, fold=fold_in)
        self.assertIsNone(ref, "Fixture must trigger the ref=None branch (natural ridge beside clamp)")

        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=mag_mask)
        self.assertFalse(res["failed"], res["record"]["defects"])
        self.assertEqual(len(res["record"]["defects"]), 1, res["record"]["defects"])
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertTrue(hp._check_manifold_and_unique(res["F"]))

        Vout, Fout = res["V"], res["F"]
        vo = res["vertex_attrs"]["origin"]
        # Clamp zone excess above the underlying natural wave must be < 0.5 mm.
        clamp_zone = (np.abs(Vout[:, 0]) <= 11.0) & (Vout[:, 1] >= 1.5) & (Vout[:, 1] <= 10.5) & (Vout[:, 2] > 4.0)
        wave_out = (
            2.5 * np.exp(-0.5 * ((Vout[:, 1] + 2.5) / 2.0) ** 2)
            - 2.5 * np.exp(-0.5 * ((Vout[:, 1] + 8.5) / 2.0) ** 2)
        )
        excess = Vout[clamp_zone, 2] - (5.0 + wave_out[clamp_zone])
        self.assertGreater(len(excess), 0)
        self.assertLess(float(excess.max()), 0.5, f"Clamp spike survived: max excess={excess.max():.2f} mm")

        fold_out = dd.compute_vertex_fold_deg(Vout, Fout)
        # Ignore sub-0.05 mm^2 flat in-plane CGAL corner slivers; no real wall fold may remain.
        f_areas = dd.face_areas(Vout, Fout)
        fn_out = dd._face_normals(Vout, Fout)
        ef_out = dd.face_edge_maps(Fout)
        cz_set = set(int(v) for v in np.nonzero(clamp_zone)[0])
        real_folds = []
        for (u, v), fl in ef_out.items():
            if len(fl) != 2 or (u not in cz_set and v not in cz_set):
                continue
            if f_areas[fl[0]] < 0.05 or f_areas[fl[1]] < 0.05:
                continue
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(fn_out[fl[0]], fn_out[fl[1]]))))))
            real_folds.append(ang)
        self.assertGreater(len(real_folds), 0)
        self.assertLess(max(real_folds), 55.0)
        self.assertLess(float(np.percentile(fold_out[clamp_zone], 95)), 35.0)

        # Natural ridge crest (y near -2.5 mm) must remain untouched (origin == 0).
        ridge_crest = (np.abs(Vout[:, 0]) <= 12.0) & (np.abs(Vout[:, 1] + 2.5) <= 1.2) & (Vout[:, 2] > 4.0)
        self.assertGreater(int(ridge_crest.sum()), 20)
        self.assertTrue(np.all(vo[ridge_crest] == 0))
        wave_ridge = (
            2.5 * np.exp(-0.5 * ((Vout[ridge_crest, 1] + 2.5) / 2.0) ** 2)
            - 2.5 * np.exp(-0.5 * ((Vout[ridge_crest, 1] + 8.5) / 2.0) ** 2)
        )
        self.assertLess(float(np.max(np.abs(Vout[ridge_crest, 2] - (5.0 + wave_ridge)))), 0.15)

    def test_ridged_sherd_no_ref_flat_magenta_patch_does_not_eat_ridge(self):
        # Same ridged/wavy slab with a flat magenta patch (no protrusion) beside the ridge.
        V0, F = box_surface(70.0, 50.0, 10.0, 1.0)
        top_mask = V0[:, 2] > 4.5
        y = V0[:, 1]
        wave = (
            2.5 * np.exp(-0.5 * ((y + 2.5) / 2.0) ** 2)
            - 2.5 * np.exp(-0.5 * ((y + 8.5) / 2.0) ** 2)
        )
        V = V0.copy()
        V[top_mask, 2] += wave[top_mask]

        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 5.0) < 1e-9, axis=1)
        mag_mask = top_face & (np.abs(cent[:, 0]) <= 8.0) & (cent[:, 1] >= 4.0) & (cent[:, 1] <= 9.0)
        self.assertGreater(int(mag_mask.sum()), 60)

        normals_in = dd.compute_vertex_normals(V, F)
        fold_in = dd.compute_vertex_fold_deg(V, F)
        adj_in = dd.vertex_adjacency_arrays(V, F)
        seed_v = set(int(v) for v in F[mag_mask].ravel())
        from scipy.spatial import cKDTree
        ref = dd._reference_frame_for_region(V, normals_in, cKDTree(V), seed_v, normals_in, adj=adj_in, fold=fold_in)
        self.assertIsNone(ref)

        res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=mag_mask)
        self.assertFalse(res["failed"], res["record"]["defects"])
        Vout = res["V"]
        vo = res["vertex_attrs"]["origin"]
        ridge_crest = (np.abs(Vout[:, 0]) <= 12.0) & (np.abs(Vout[:, 1] + 2.5) <= 1.2) & (Vout[:, 2] > 4.0)
        self.assertGreater(int(ridge_crest.sum()), 20)
        self.assertTrue(np.all(vo[ridge_crest] == 0))

    # --- Wave 5 D01 Fixes 1-4 & 6 acceptance tests ---

    def test_multi_loop_atomic_rollback_reverts_sibling_patch(self):
        # A carved ring-shaped component creates two boundary loops (small inner
        # loop + larger outer loop). When the outer loop fails, the inner loop's
        # already-committed patch faces must ALSO be rolled back so no orphaned
        # double-skin cap creates non-manifold edges on top of restored originals.
        from unittest import mock

        V, F = box_surface(60.0, 40.0, 8.0, 1.0)
        cent = V[F].mean(axis=1)
        top_face = np.all(np.abs(V[F, 2] - 4.0) < 1e-9, axis=1)
        # Annular mask on top face: r in [2.0, 7.0] leaves a small inner island
        # (inner loop) plus an outer loop.
        r = np.hypot(cent[:, 0], cent[:, 1])
        mag_mask = top_face & (r >= 2.0) & (r <= 7.0)
        fids = np.nonzero(mag_mask)[0].tolist()
        verts = set(int(v) for v in F[mag_mask].ravel())
        fake_closed = {
            "face_mask": mag_mask,
            "patches": [{
                "face_indices": fids,
                "n_faces_removed": len(fids),
                "vertices": verts,
                "n_vertices_removed": len(verts),
                "removed_area_mm2": float(dd.face_areas(V, F[mag_mask]).sum()),
            }],
            "skipped": [],
        }
        loops_found = hp.find_boundary_loops(F[~mag_mask])
        self.assertEqual(len(loops_found), 2, "Fixture must produce 2 boundary loops")
        # Force the second (larger/later) loop to fail during surface fitting.
        orig_group = hp.group_surfaces
        call_count = [0]

        def fail_on_second(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 2:
                raise RuntimeError("surfaces-unclear")
            return orig_group(*args, **kwargs)

        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_closed), \
             mock.patch.object(hp, "group_surfaces", side_effect=fail_on_second):
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=mag_mask)

        self.assertTrue(res["failed"])
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertTrue(hp._check_manifold_and_unique(res["F"]))
        self.assertEqual(len(res["F"]), len(F), "Sibling patch faces must be fully reverted")
        self.assertTrue(all(d.get("rolled_back") for d in res["record"]["defects"]))
        self.assertTrue(any(d.get("reason") == "sibling-loop-rollback" for d in res["record"]["defects"]))

    def test_universal_manifold_guard_rejects_bad_closed_patch(self):
        from unittest import mock

        V, F = box_surface(60.0, 40.0, 8.0, 1.0)
        cent = V[F].mean(axis=1)
        top_face = np.all(np.abs(V[F, 2] - 4.0) < 1e-9, axis=1)
        mag_mask = top_face & (np.abs(cent[:, 0]) <= 3.0) & (np.abs(cent[:, 1]) <= 3.0)
        fids = np.nonzero(mag_mask)[0].tolist()
        verts = set(int(v) for v in F[mag_mask].ravel())
        fake_closed = {
            "face_mask": mag_mask,
            "patches": [{
                "face_indices": fids,
                "n_faces_removed": len(fids),
                "vertices": verts,
                "n_vertices_removed": len(verts),
                "removed_area_mm2": float(dd.face_areas(V, F[mag_mask]).sum()),
            }],
            "skipped": [],
        }
        orig_check = hp._check_manifold_and_unique
        check_calls = [0]

        def fail_post_fill(F_arr):
            check_calls[0] += 1
            if check_calls[0] == 1:
                return orig_check(F_arr)
            return False

        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_closed), \
             mock.patch.object(hp, "_check_manifold_and_unique", side_effect=fail_post_fill):
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={}, magenta_face_mask=mag_mask)

        self.assertTrue(res["failed"])
        self.assertEqual(res["record"]["defects"][0]["reason"], "non-manifold-patch-edge")
        self.assertTrue(res["record"]["defects"][0].get("rolled_back"))

    def test_part_patch_is_degenerate_checks(self):
        # Simple 2x2 flat patch grid centered at origin.
        V = np.array([
            [-2.0, -2.0, 0.0], [0.0, -2.0, 0.0], [2.0, -2.0, 0.0],
            [-2.0,  0.0, 0.0], [0.0,  0.0, 0.0], [2.0,  0.0, 0.0],
            [-2.0,  2.0, 0.0], [0.0,  2.0, 0.0], [2.0,  2.0, 0.0],
        ], dtype=np.float64)
        F = np.array([
            [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
            [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7],
        ], dtype=np.int64)
        outline = [0, 1, 2, 5, 8, 7, 6, 3]
        surf = hp.fit_quadric_surface(V[outline], np.array([0.0, 0.0, 1.0]))
        part_faces = set(range(len(F)))

        # (a) Smooth flat patch -> False
        self.assertFalse(hp._part_patch_is_degenerate(
            V, F, part_faces, outline, [4], rim_med_edge=2.0, part_span=5.6, surf=surf,
        ))

        # (b) Tangential sideways blade sticking out past bbox with stretched edge -> True
        V_blade = V.copy()
        V_blade[4] = [10.0, 0.0, 0.0]
        self.assertTrue(hp._part_patch_is_degenerate(
            V_blade, F, part_faces, outline, [4], rim_med_edge=2.0, part_span=5.6, surf=surf,
        ))

        # (c) Severe inward dip (dip > 1.5 mm) -> True
        V_dip = V.copy()
        V_dip[4] = [0.0, 0.0, -2.5]
        self.assertTrue(hp._part_patch_is_degenerate(
            V_dip, F, part_faces, outline, [4], rim_med_edge=2.0, part_span=5.6, surf=surf,
        ))

        # (d) Severe self-folding (> 5 interior edges > 120 deg) -> True
        # Build a 3-row pleated sheet so the steep hinge edges belong to interior
        # vertices (not outline vertices).
        V_fold = np.array(
            [[0.25 * float(i), 0.0, 2.0 if (i % 2 == 0) else -2.0] for i in range(9)]
            + [[0.25 * float(i), 1.0, 2.0 if (i % 2 == 0) else -2.0] for i in range(9)]
            + [[0.25 * float(i), 2.0, 2.0 if (i % 2 == 0) else -2.0] for i in range(9)],
            dtype=np.float64,
        )
        F_fold = []
        for r in range(2):
            for i in range(8):
                a, b = r * 9 + i, r * 9 + i + 1
                c, d = (r + 1) * 9 + i, (r + 1) * 9 + i + 1
                F_fold.append([a, b, c])
                F_fold.append([b, d, c])
        F_fold = np.asarray(F_fold, dtype=np.int64)
        outline_fold = [0, 1, 2, 3, 4, 5, 6, 7, 8, 17, 26, 25, 24, 23, 22, 21, 20, 19, 18, 9]
        interior_fold = list(range(10, 17))
        f120_d, _ = hp._patch_fold_and_edge_stats(V_fold, F_fold, set(range(len(F_fold))), outline_fold)
        self.assertGreater(f120_d, 5, f"Expected >5 interior >120deg folds, got {f120_d}")
        self.assertTrue(hp._part_patch_is_degenerate(
            V_fold, F_fold, set(range(len(F_fold))), outline_fold,
            interior_fold, rim_med_edge=1.0, part_span=10.0, max_fold120=5,
        ))

    def test_step8_inward_dip_clamp_limits_deep_dip_keeps_gentle(self):
        from unittest import mock

        V, F = box_surface(60.0, 40.0, 8.0, 1.0)
        cent = V[F].mean(axis=1)
        top_face = np.all(np.abs(V[F, 2] - 4.0) < 1e-9, axis=1)
        mag_mask = top_face & (np.abs(cent[:, 0]) <= 3.0) & (np.abs(cent[:, 1]) <= 3.0)
        fids = np.nonzero(mag_mask)[0].tolist()
        verts = set(int(v) for v in F[mag_mask].ravel())
        fake_closed = {
            "face_mask": mag_mask,
            "patches": [{
                "face_indices": fids,
                "n_faces_removed": len(fids),
                "vertices": verts,
                "n_vertices_removed": len(verts),
                "removed_area_mm2": float(dd.face_areas(V, F[mag_mask]).sum()),
            }],
            "skipped": [],
        }
        orig_fair = cg.fair

        def dip_fair(Vd, Fd, targets, continuity=1):
            Vout = orig_fair(Vd, Fd, targets, continuity=continuity)
            # Push interior vertices deeply inward (-2.2 mm) in Step 8 test.
            for vid in targets:
                Vout[int(vid), 2] -= 2.2
            return Vout

        # On a single-surface face patch, dip clamp keeps dip <= max_dip_mm.
        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_closed), \
             mock.patch.object(cg, "fill_hole", wraps=cg.fill_hole):
            res = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={"max_dip_mm": 0.6}, magenta_face_mask=mag_mask)
        self.assertFalse(res["failed"], res["record"]["defects"])
        self.assertLessEqual(float(res["record"]["defects"][0]["dip_mm"]), 0.6 + 0.05)

        # Verify on an edge patch (multi-part Step 8) that inward dip is clamped to <= 0.6 mm.
        edge_mask = top_face & (np.abs(cent[:, 0]) <= 3.0) & (cent[:, 1] <= -16.0)
        side_mask = np.all(np.abs(V[F, 1] + 20.0) < 1e-9, axis=1) & (np.abs(cent[:, 0]) <= 3.0) & (cent[:, 2] >= 1.0)
        em = edge_mask | side_mask
        efids = np.nonzero(em)[0].tolist()
        everts = set(int(v) for v in F[em].ravel())
        fake_edge = {
            "face_mask": em,
            "patches": [{
                "face_indices": efids,
                "n_faces_removed": len(efids),
                "vertices": everts,
                "n_vertices_removed": len(everts),
                "removed_area_mm2": float(dd.face_areas(V, F[em]).sum()),
            }],
            "skipped": [],
        }
        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_edge), \
             mock.patch.object(cg, "fair", side_effect=dip_fair):
            res_e = hp.repair_mesh(V, F, mm_per_unit=1.0, cfg={"max_dip_mm": 0.6}, magenta_face_mask=em)
        self.assertFalse(res_e["failed"], res_e["record"]["defects"])
        self.assertLessEqual(float(res_e["record"]["defects"][0]["dip_mm"]), 0.65)

    def test_scale_aware_open_hole_perimeter_limit(self):
        # Large slab (~180x140x12 mm, diag ~228 mm) with a clean interior flat hole
        # on the TOP face only of perimeter ~160 mm (span ~45 mm <= 0.45 * diag).
        V, F = box_surface(180.0, 140.0, 12.0, 2.0)
        top_face = np.all(np.abs(V[F, 2] - 6.0) < 1e-9, axis=1)
        cent = V[F].mean(axis=1)
        keep = ~(top_face & (np.hypot(cent[:, 0], cent[:, 1]) <= 24.0))
        F_open = F[keep]
        loops = hp.find_boundary_loops(F_open)
        self.assertEqual(len(loops), 1)
        perim = hp.loop_perimeter(V, loops[0])
        self.assertGreater(perim, 150.0)
        self.assertLess(perim, 215.0)
        res = hp.repair_mesh(
            V, F_open, mm_per_unit=1.0,
            cfg={"max_hole_perimeter_mm": 150.0, "open_hole_max_perimeter_mm": 220.0},
        )
        self.assertFalse(res["failed"], res["record"]["defects"])
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertEqual(res["record"]["defects"][0]["outcome"], "repaired")

        # Open-sheet outer shell outline (span > 0.45 * diag, perim > 150 mm) must
        # STILL be skipped as "outline".
        V_s, F_s = box_surface(100.0, 80.0, 10.0, 2.0)
        F_sheet = F_s[np.any(V_s[F_s, 2] > -4.9, axis=1)]
        loops_s = hp.find_boundary_loops(F_sheet)
        self.assertEqual(len(loops_s), 1)
        res_s = hp.repair_mesh(
            V_s, F_sheet, mm_per_unit=1.0,
            cfg={"max_hole_perimeter_mm": 150.0, "open_hole_max_perimeter_mm": 220.0},
        )
        self.assertEqual(res_s["record"]["defects"][0]["outcome"], "outline")

    def test_magenta_sharp_small_tooth_accepted_and_flat_speckle_skipped(self):
        # 50x40x8 slab with a natural ridge beside the magenta seed (so ref is None).
        V0, F = box_surface(50.0, 40.0, 8.0, 1.0)
        top_mask = V0[:, 2] > 3.5
        y = V0[:, 1]
        x = V0[:, 0]
        wave = (
            2.5 * np.exp(-0.5 * ((y + 3.0) / 2.0) ** 2)
            - 2.5 * np.exp(-0.5 * ((y + 8.0) / 2.0) ** 2)
        )
        V_wave = V0.copy()
        V_wave[top_mask, 2] += wave[top_mask]

        # Sharp small clamp tooth (12..19 faces, span < 5 mm, fold >= 55 deg, h_local >= 0.45 mm).
        tooth = 1.6 * np.exp(-0.5 * (np.hypot(x - 0.5, y - 6.5) / 0.9) ** 2)
        V_tooth = V_wave.copy()
        V_tooth[top_mask, 2] += tooth[top_mask]
        cent = V0[F].mean(axis=1)
        top_face = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        # 2x3 = 6 quads = 12 faces, span ~3.6 mm < 5 mm
        mag_small = top_face & (cent[:, 0] >= -0.5) & (cent[:, 0] <= 1.5) & (cent[:, 1] >= 5.0) & (cent[:, 1] <= 8.0)
        self.assertTrue(10 <= int(mag_small.sum()) <= 19, int(mag_small.sum()))

        # Confirm fixture produces ref=None on the flat wave case so the test exercises
        # the ref=None tooth rescue vs seed-too-small branch.
        res_tooth = dd.detect_magenta_seeded_patches(V_tooth, F, mag_small)
        self.assertEqual(len(res_tooth["patches"]), 1, res_tooth["skipped"])

        # Same small magenta patch WITHOUT any tooth (flat speckle) must be skipped
        # (either 'seed-too-small' when ref is None or 'flat-no-bump' when ref fits).
        res_flat = dd.detect_magenta_seeded_patches(V_wave, F, mag_small)
        self.assertEqual(len(res_flat["patches"]), 0)
        self.assertTrue(
            any(s.get("reason") in ("seed-too-small", "flat-no-bump") for s in res_flat["skipped"]),
            res_flat["skipped"],
        )

    def test_closed_patch_c0_fallback_opt_in(self):
        from unittest import mock

        V, F = box_surface(60.0, 40.0, 8.0, 1.0)
        cent = V[F].mean(axis=1)
        top_face = np.all(np.abs(V[F, 2] - 4.0) < 1e-9, axis=1)
        side_face = np.all(np.abs(V[F, 1] + 20.0) < 1e-9, axis=1)
        mag_mask = (
            (top_face & (np.abs(cent[:, 0]) <= 3.0) & (cent[:, 1] <= -16.0))
            | (side_face & (np.abs(cent[:, 0]) <= 3.0) & (cent[:, 2] >= 1.0))
        )
        fids = np.nonzero(mag_mask)[0].tolist()
        verts = set(int(v) for v in F[mag_mask].ravel())
        fake_closed = {
            "face_mask": mag_mask,
            "patches": [{
                "face_indices": fids,
                "n_faces_removed": len(fids),
                "vertices": verts,
                "n_vertices_removed": len(verts),
                "removed_area_mm2": float(dd.face_areas(V, F[mag_mask]).sum()),
                "seed": "dark_rubber_protrusion",
            }],
            "skipped": [],
        }
        orig_q = hp._quadric_intersection_nearest

        def far_along_edge(anchor, sa, sb):
            q = orig_q(anchor, sa, sb)
            if q is None:
                return None
            return np.asarray(q, dtype=np.float64) + np.array([20.0, 0.0, 0.0])

        # With fallback_fill_closed_patches=True, C0 Liepa fallback closes watertight.
        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_closed), \
             mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge):
            res_on = hp.repair_mesh(
                V, F, mm_per_unit=1.0,
                cfg={"fallback_fill_closed_patches": True},
                magenta_face_mask=mag_mask,
            )
        self.assertFalse(res_on["failed"], res_on["record"]["defects"])
        self.assertEqual(hp.find_boundary_loops(res_on["F"]), [])
        self.assertTrue(hp._check_manifold_and_unique(res_on["F"]))
        d_on = res_on["record"]["defects"][0]
        self.assertEqual(d_on["outcome"], "repaired-fallback")
        self.assertTrue(d_on["fallback"])
        self.assertTrue(str(d_on["method"]).startswith("closed-patch-cgal-c"))

        # With default (fallback_fill_closed_patches=False), rolls back strictly.
        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_closed), \
             mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge):
            res_off = hp.repair_mesh(
                V, F, mm_per_unit=1.0,
                cfg={},
                magenta_face_mask=mag_mask,
            )
        self.assertTrue(res_off["failed"])
        self.assertTrue(res_off["record"]["defects"][0]["rolled_back"])

    def test_local_clean_clay_heights_dense_mesh_not_truncated_by_k64(self):
        # Dense ~0.33 mm grid matching OpenMVS sherd spacing (~180 clean vertices
        # within 2.5 mm), with a sharp 1.8 mm tooth whose shoulder rises gradually
        # out to r ~ 2.2 mm. Under k=64 truncation, the query stops around r ~ 1.5 mm
        # on the tooth's own shoulder instead of sampling the full 2-7 mm clay wall.
        from scipy.spatial import cKDTree

        xs = np.arange(-8.0, 8.01, 0.33)
        ys = np.arange(-8.0, 8.01, 0.33)
        gx, gy = np.meshgrid(xs, ys)
        r = np.hypot(gx, gy)
        # Smooth tooth shoulder: 1.8 mm tall at center, dropping smoothly by r=2.4 mm.
        z = 1.8 * np.exp(-0.5 * (r / 1.1) ** 2)
        V = np.stack([gx.ravel(), gy.ravel(), z.ravel()], axis=1)
        N = np.zeros_like(V)
        N[:, 2] = 1.0

        # Candidate seed = tip within 0.6 mm; clean clay = everything outside r >= 1.2 mm.
        seed_arr = np.nonzero(np.hypot(V[:, 0], V[:, 1]) <= 0.6)[0]
        clean_idx = np.nonzero(np.hypot(V[:, 0], V[:, 1]) >= 1.2)[0]
        self.assertGreater(
            int((np.hypot(V[clean_idx, 0], V[clean_idx, 1]) <= 2.4).sum()),
            64,
            "Fixture must exceed k=64 inside the 2.4 mm shoulder",
        )
        ct = cKDTree(V[clean_idx])
        h_tooth = dd._local_clean_clay_heights(
            V, seed_arr, np.array([0.0, 0.0, 1.0]), ct, V[clean_idx], N[clean_idx],
            r_min=2.0, r_max=7.0,
        )
        self.assertGreater(len(h_tooth), 0)
        self.assertGreaterEqual(
            max(h_tooth.values()), 1.4,
            f"Expected full 2-7mm clay ring height >= 1.4mm, got {max(h_tooth.values()):.3f}mm",
        )

        # Flat dense patch must still measure ~0 mm (<= 0.10 mm).
        V_flat = V.copy()
        V_flat[:, 2] = 0.0
        ct_flat = cKDTree(V_flat[clean_idx])
        h_flat = dd._local_clean_clay_heights(
            V_flat, seed_arr, np.array([0.0, 0.0, 1.0]), ct_flat, V_flat[clean_idx], N[clean_idx],
            r_min=2.0, r_max=7.0,
        )
        self.assertLessEqual(max(h_flat.values()), 0.10)

    def test_dark_rubber_protrusion_detector_trims_black_nub_ignores_dark_flat_clay(self):
        import tempfile

        # Fine 0.5 mm box slab so a 1.5 mm radius nub has >= 20 faces and > 40 deg fold.
        V0, F = box_surface(30.0, 20.0, 8.0, 0.5)
        top_v = V0[:, 2] > 3.9
        # Nub A at (-5, 0): 2.2 mm tall sharp Gaussian bump.
        r_a = np.hypot(V0[:, 0] + 5.0, V0[:, 1])
        V = V0.copy()
        V[top_v, 2] += 2.2 * np.exp(-0.5 * (r_a[top_v] / 0.9) ** 2)

        cent = V0[F].mean(axis=1)
        top_f = np.all(np.abs(V0[F, 2] - 4.0) < 1e-9, axis=1)
        # Nub A dark mask (jet-black protruding clamp nub) edge-connected directly
        # to a giant flat dark-clay sheet (simulating Rabati charred-clay backs).
        mask_a = top_f & (np.hypot(cent[:, 0] + 5.0, cent[:, 1]) <= 1.6)
        flat_dark_sheet = top_f & (cent[:, 0] <= 0.0)
        # Spot B dark mask (flat dark charred clay on the same top face).
        mask_b = top_f & (np.hypot(cent[:, 0] - 6.0, cent[:, 1]) <= 2.2)
        # Spot C dark mask (small low dark speck: < 20 faces).
        mask_c = top_f & (np.hypot(cent[:, 0] - 0.0, cent[:, 1] - 5.0) <= 0.8)
        self.assertGreaterEqual(int(mask_a.sum()), 20)
        self.assertGreaterEqual(int(flat_dark_sheet.sum()), 100)
        self.assertGreaterEqual(int(mask_b.sum()), 25)
        self.assertLess(int(mask_c.sum()), 20)

        dark_mask = mask_a | flat_dark_sheet | mask_b | mask_c
        res = dd.detect_dark_rubber_protrusions(V, F, dark_mask)
        self.assertEqual(len(res["patches"]), 1, res.get("skipped"))
        rec = res["patches"][0]
        self.assertEqual(rec["seed"], "dark_rubber_protrusion")
        # Must cover Nub A, must NOT swallow the connected flat dark-clay sheet,
        # and must NOT touch Spot B (flat dark clay) or Spot C (tiny speck).
        self.assertTrue(bool((res["face_mask"] & mask_a).any()))
        self.assertLess(int((res["face_mask"] & flat_dark_sheet).sum()), int(0.5 * flat_dark_sheet.sum()))
        self.assertFalse(bool((res["face_mask"] & mask_b).any()))
        self.assertFalse(bool((res["face_mask"] & mask_c).any()))

        # Verify extract_magenta_face_mask_from_textured_obj return_dark_rubber API
        # (and backward-compatible 3-tuple when False).
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            atlas = np.zeros((16, 16, 3), dtype=np.uint8)
            atlas[:, :5] = (255, 0, 255)   # BGR magenta
            atlas[:, 5:10] = (20, 20, 20)  # BGR jet-black rubber (luma=20, chroma=0)
            atlas[:, 10:] = (90, 120, 150) # BGR brown clay (luma~125, chroma=60)
            atlas_p = td / "atlas_map_Kd.png"
            cv2.imwrite(str(atlas_p), atlas)
            obj_p = td / "mesh.obj"
            obj_p.write_text(
                "\n".join([
                    "v 0 0 0", "v 1 0 0", "v 0 1 0", "v 1 1 0", "v 2 0 0",
                    "vt 0.15 0.5", "vt 0.45 0.5", "vt 0.80 0.5",
                    "f 1/1 2/1 3/1",
                    "f 2/2 4/2 3/2",
                    "f 2/3 5/3 4/3",
                ]) + "\n",
                encoding="utf-8",
            )
            t3 = dd.extract_magenta_face_mask_from_textured_obj(obj_p, atlas_path=atlas_p)
            self.assertEqual(len(t3), 3)
            V_o, F_o, mag_o, dark_o = dd.extract_magenta_face_mask_from_textured_obj(
                obj_p, atlas_path=atlas_p, return_dark_rubber=True
            )
            self.assertEqual(mag_o.tolist(), [True, False, False])
            self.assertEqual(dark_o.tolist(), [False, True, False])

    def test_step8_curved_rim_dip_baseline_does_not_falsely_trigger_patch_degenerate(self):
        from unittest import mock

        V, F = box_surface(60.0, 40.0, 8.0, 1.0)
        cent = V[F].mean(axis=1)
        top_face = np.all(np.abs(V[F, 2] - 4.0) < 1e-9, axis=1)
        side_face = np.all(np.abs(V[F, 1] + 20.0) < 1e-9, axis=1)
        em = (
            (top_face & (np.abs(cent[:, 0]) <= 3.0) & (cent[:, 1] <= -16.0))
            | (side_face & (np.abs(cent[:, 0]) <= 3.0) & (cent[:, 2] >= 1.0))
        )
        efids = np.nonzero(em)[0].tolist()
        everts = set(int(v) for v in F[em].ravel())
        fake_edge = {
            "face_mask": em,
            "patches": [{
                "face_indices": efids,
                "n_faces_removed": len(efids),
                "vertices": everts,
                "n_vertices_removed": len(everts),
                "removed_area_mm2": float(dd.face_areas(V, F[em]).sum()),
            }],
            "skipped": [],
        }
        orig_h = hp._harmonic_boundary_offsets
        orig_fair = cg.fair

        # Simulate a naturally curved rim whose harmonic boundary baseline drops to
        # -1.8 mm while the faired patch smoothly follows that exact -1.8 mm baseline.
        def curved_h(Vd, Fd, interior_ids, boundary_ids, surf):
            h = orig_h(Vd, Fd, interior_ids, boundary_ids, surf)
            return {k: -1.8 for k in h}

        def curved_fair(Vd, Fd, targets, continuity=1):
            Vout = orig_fair(Vd, Fd, targets, continuity=continuity)
            # Only push interior vertices along the top-face normal (-z) or side (+y);
            # moving both to match the curved rim offset keeps them strictly on baseline.
            for vid in targets:
                if abs(Vout[int(vid), 2] - 4.0) < abs(Vout[int(vid), 1] + 20.0):
                    Vout[int(vid), 2] -= 1.8
                else:
                    Vout[int(vid), 1] += 1.8
            return Vout

        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_edge), \
             mock.patch.object(hp, "_harmonic_boundary_offsets", side_effect=curved_h), \
             mock.patch.object(cg, "fair", side_effect=curved_fair), \
             mock.patch.object(hp, "_part_patch_is_degenerate", return_value=False):
            res = hp.repair_mesh(
                V, F, mm_per_unit=1.0,
                cfg={"max_dip_mm": 0.6, "fallback_fill_closed_patches": True},
                magenta_face_mask=em,
            )
        self.assertFalse(res["failed"], res["record"]["defects"])
        d0 = res["record"]["defects"][0]
        self.assertEqual(d0["outcome"], "repaired", d0)
        self.assertLessEqual(float(d0["dip_mm"]), 0.25, d0)

    def test_multisurface_closed_patch_c0_fallback_rejects_deep_clay_corner_scoop(self):
        from unittest import mock

        V, F = box_surface(40.0, 30.0, 12.0, 1.0)
        cent = V[F].mean(axis=1)
        # 3-surface convex corner (top z=+6, front y=-15, right x=+20), 6 mm back on each face.
        corner_m = (
            (np.all(np.abs(V[F, 2] - 6.0) < 1e-9, axis=1) & (cent[:, 0] >= 14.0) & (cent[:, 1] <= -9.0))
            | (np.all(np.abs(V[F, 1] + 15.0) < 1e-9, axis=1) & (cent[:, 0] >= 14.0) & (cent[:, 2] >= 0.0))
            | (np.all(np.abs(V[F, 0] - 20.0) < 1e-9, axis=1) & (cent[:, 1] <= -9.0) & (cent[:, 2] >= 0.0))
        )
        fids = np.nonzero(corner_m)[0].tolist()
        self.assertGreaterEqual(len(fids), 40)
        verts = set(int(v) for v in F[corner_m].ravel())
        fake_corner = {
            "face_mask": corner_m,
            "patches": [{
                "face_indices": fids,
                "n_faces_removed": len(fids),
                "vertices": verts,
                "n_vertices_removed": len(verts),
                "removed_area_mm2": float(dd.face_areas(V, F[corner_m]).sum()),
                "seed": "texture_magenta",
            }],
            "skipped": [],
        }
        orig_q = hp._quadric_intersection_nearest

        def far_along_edge(anchor, sa, sb):
            q = orig_q(anchor, sa, sb)
            if q is None:
                return None
            return np.asarray(q, dtype=np.float64) + np.array([25.0, 0.0, 0.0])

        # (a) Smooth clay corner WITH flat dark charred clay (fold < 110 deg) ->
        # raw dark-pixel overlap must NOT bypass the scoop guard; C0 MUST roll back.
        flat_char_dark = corner_m.copy()
        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_corner), \
             mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge):
            res_clay = hp.repair_mesh(
                V, F, mm_per_unit=1.0,
                cfg={"fallback_fill_closed_patches": True},
                magenta_face_mask=corner_m,
                dark_rubber_face_mask=flat_char_dark,
            )
        self.assertTrue(res_clay["failed"], res_clay["record"]["defects"])
        self.assertTrue(res_clay["record"]["defects"][0].get("rolled_back"), res_clay["record"]["defects"])

        # (b) Proven protruding black-rubber detector component -> C0 fallback MUST be allowed.
        fake_rub = {
            "face_mask": corner_m,
            "patches": [{
                "face_indices": fids,
                "n_faces_removed": len(fids),
                "vertices": verts,
                "n_vertices_removed": len(verts),
                "removed_area_mm2": float(dd.face_areas(V, F[corner_m]).sum()),
                "seed": "dark_rubber_protrusion",
            }],
            "skipped": [],
        }
        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_rub), \
             mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge):
            res_rub = hp.repair_mesh(
                V, F, mm_per_unit=1.0,
                cfg={"fallback_fill_closed_patches": True},
                magenta_face_mask=corner_m,
                dark_rubber_face_mask=flat_char_dark,
            )
        self.assertFalse(res_rub["failed"], res_rub["record"]["defects"])
        self.assertEqual(hp.find_boundary_loops(res_rub["F"]), [])
        self.assertTrue(str(res_rub["record"]["defects"][0]["method"]).startswith("closed-patch-cgal-c"))

        # (c) Folded/doubled-back clamp stub on the corner (>= 110 deg fold) -> C0 MUST be allowed.
        V_fold = V.copy()
        # Push one interior corner vertex sideways/down across its neighbor to create
        # a doubled-back reflex fold (>= 110 deg, like D01 s06 def 0 at 177.6 deg).
        in_corner = np.nonzero(
            (V[:, 0] >= 16.0) & (V[:, 0] <= 18.0) & (V[:, 1] <= -11.0) & (V[:, 1] >= -13.0) & (V[:, 2] == 6.0)
        )[0]
        self.assertGreater(len(in_corner), 0)
        V_fold[in_corner[0]] = V_fold[in_corner[0]] + np.array([2.5, -2.5, 0.4])
        rem_vs = np.unique(F[corner_m].ravel())
        f_chk = float(dd.compute_vertex_fold_deg(V_fold, F)[rem_vs].max())
        self.assertGreaterEqual(f_chk, 110.0, f"Fixture must produce >= 110 deg fold, got {f_chk:.1f}")
        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_corner), \
             mock.patch.object(hp, "_quadric_intersection_nearest", side_effect=far_along_edge):
            res_fld = hp.repair_mesh(
                V_fold, F, mm_per_unit=1.0,
                cfg={"fallback_fill_closed_patches": True},
                magenta_face_mask=corner_m,
                dark_rubber_face_mask=None,
            )
        self.assertFalse(res_fld["failed"], res_fld["record"]["defects"])
        self.assertEqual(hp.find_boundary_loops(res_fld["F"]), [])

    def test_merged_closed_patches_exceeding_perimeter_peels_low_priority_instead_of_dropping_all(self):
        from unittest import mock

        V, F = box_surface(100.0, 80.0, 10.0, 2.0)
        cent = V[F].mean(axis=1)
        top_f = np.all(np.abs(V[F, 2] - 5.0) < 1e-9, axis=1)

        # Three patches touching edge-to-edge on top face whose individual perimeters are
        # each < 140 mm, while their merged union perimeter exceeds 140 mm:
        #   patch A (left, tall 2.4 mm bump, small)
        #   patch B (center bridge, low 0.8 mm bump, sprawling — MUST be peeled)
        #   patch C (right, tall 1.6 mm bump, small)
        m_a = top_f & (cent[:, 0] >= -34.0) & (cent[:, 0] <= -14.0) & (np.abs(cent[:, 1]) <= 6.0)
        m_b = top_f & (cent[:, 0] >= -14.0) & (cent[:, 0] <= 14.0) & (np.abs(cent[:, 1]) <= 18.0)
        m_c = top_f & (cent[:, 0] >= 14.0) & (cent[:, 0] <= 30.0) & (np.abs(cent[:, 1]) <= 6.0)

        def _rec(pid, mask, h_max):
            fids = np.nonzero(mask)[0].tolist()
            verts = set(int(v) for v in F[mask].ravel())
            return {
                "id": pid,
                "seed": "texture_magenta",
                "face_indices": fids,
                "n_faces_removed": len(fids),
                "vertices": verts,
                "n_vertices_removed": len(verts),
                "removed_area_mm2": float(dd.face_areas(V, F[mask]).sum()),
                "worst_deviation_mm": float(h_max),
                "center_mm": V[F[mask]].mean(axis=1).mean(axis=0).tolist(),
            }

        p_a = _rec(0, m_a, 2.4)
        p_b = _rec(1, m_b, 0.8)
        p_c = _rec(2, m_c, 1.6)
        union_m = m_a | m_b | m_c
        union_perim = dd._region_boundary_perimeter(V, F, np.nonzero(union_m)[0].tolist())
        perim_a = dd._region_boundary_perimeter(V, F, p_a["face_indices"])
        perim_b = dd._region_boundary_perimeter(V, F, p_b["face_indices"])
        perim_c = dd._region_boundary_perimeter(V, F, p_c["face_indices"])
        self.assertLess(max(perim_a, perim_b, perim_c), 140.0)
        self.assertGreater(union_perim, 140.0, f"union_perim={union_perim}")

        fake_closed = {
            "face_mask": union_m,
            "patches": [p_a, p_b, p_c],
            "skipped": [],
        }
        with mock.patch.object(dd, "detect_magenta_seeded_patches", return_value=fake_closed):
            res = hp.repair_mesh(
                V, F, mm_per_unit=1.0,
                cfg={"max_hole_perimeter_mm": 140.0},
                magenta_face_mask=union_m,
            )
        self.assertFalse(res["failed"], res["record"]["defects"])
        self.assertEqual(hp.find_boundary_loops(res["F"]), [])
        self.assertGreater(res["record"]["removed_faces_total"], 0)
        ctrs = [np.asarray(d["center_mm"]) for d in res["record"]["defects"] if not d.get("failed")]
        self.assertTrue(any(c[0] < -14.0 for c in ctrs), f"patch A dropped: {ctrs}")
        self.assertTrue(any(c[0] > 14.0 for c in ctrs), f"patch C dropped: {ctrs}")
        self.assertFalse(any(-10.0 <= c[0] <= 10.0 for c in ctrs), f"patch B should be peeled: {ctrs}")


if __name__ == "__main__":
    unittest.main()
