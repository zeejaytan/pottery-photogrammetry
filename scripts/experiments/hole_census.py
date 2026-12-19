#!/usr/bin/env python3
"""Census of open boundary loops (clamp holes and open-sheet outlines) on split sherds.

Usage:
    python hole_census.py <sherd_directory> --out <output_directory> \
        --mm-per-unit <finite positive float>

Reads every ``*.ply`` in ``<sherd_directory>`` as a sherd (stable natural filename order),
and writes into ``<output_directory>``:

  * ``hole_census.csv`` with exactly these columns, one row per boundary loop:
      sherd, loop_id, n_rim_vertices, perimeter_mm, span_mm,
      largest_empty_circle_mm, area_estimate_mm2, flip_frac, near_fold_mm,
      n_surfaces, group_means_deg, centre_x_mm, centre_y_mm, centre_z_mm, is_outline
  * ``<sherd>_loops.ply``: the sherd in mm with rim vertices coloured red
    (outline blue) for CloudCompare.
  * ``<sherd>_whole_sherd.png``: a whole-sherd annotated view with every rim drawn
    (also written for a sherd with no open loops).
  * ``<sherd>_hole_<loop_id>.png``: an annotated close-up for every loop that is
    not the outline.

Boundary loops are edge-disjoint simple cycles of single-incident edges.  A shared
rim vertex is therefore kept in every loop that touches it: two loops meeting at
one vertex stay two rows, and no boundary edge is dropped.  ``loop_id`` is assigned
per sherd after sorting loops by decreasing perimeter (then decreasing vertex count,
then smallest vertex index), so ids are stable for the same mesh.

Explicit degenerate/unresolved reporting (the row is always preserved):
  * undefined numeric metrics are written as ``nan``;
  * an unresolved normal grouping is written as ``n_surfaces=unresolved`` and
    ``group_means_deg=unresolved``;
  * for a grouped loop, ``group_means_deg`` holds the sorted pairwise angles between
    the final (post-merge) group means, semicolon-separated; with one surface there
    is no pair, so it is ``nan``.

The largest empty circle is found on dense samples of the actual rim segments in the
rim's least-squares plane: scipy's Voronoi vertices that are finite and strictly inside
the projected rim polygon are candidates, and the circle radius for each candidate is
its exact distance to the actual projected rim segments (not to the sample points).
The reported value is the diameter (twice the largest such radius).

``vertex_fold_deg`` is imported from ``scripts/experiments/render_fold.py`` so the
fold definition is the same one used by the fold measurement.  The z-buffer splat is
adapted from MILo ``scripts/render_mesh.py:30`` ``view()``.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import Voronoi, cKDTree

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
from render_fold import vertex_fold_deg  # noqa: E402  reuse the exact fold definition

CSV_FIELDS = [
    "sherd",
    "loop_id",
    "n_rim_vertices",
    "perimeter_mm",
    "span_mm",
    "largest_empty_circle_mm",
    "area_estimate_mm2",
    "flip_frac",
    "near_fold_mm",
    "n_surfaces",
    "group_means_deg",
    "centre_x_mm",
    "centre_y_mm",
    "centre_z_mm",
    "is_outline",
]

OUTLINE_PERIMETER_MM = 150.0
GROUP_SPREAD_DEG = 45.0
SURFACE_SPLIT_DEG = 60.0
FOLD_THRESHOLD_DEG = 60.0
KMEANS_SEED = 0
VORONOI_TARGET_SAMPLES = 4000
FOLD_DEFINITION_SOURCE = "scripts/experiments/render_fold.py vertex_fold_deg"
VIEW_SOURCE = "MILo scripts/render_mesh.py:30 view()"


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def _fmt(value) -> str:
    """Finite float formatting; undefined numeric metrics are explicit 'nan'."""
    if value is None:
        return "nan"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return "nan"
    return f"{v:.9g}"


def _natural_key(path: Path):
    return [int(tok) if tok.isdigit() else tok.lower()
            for tok in re.split(r"(\d+)", path.name)]


def _as_mesh(path: Path) -> trimesh.Trimesh:
    m = trimesh.load(str(path), process=False, force="mesh")
    if isinstance(m, trimesh.Scene):
        geoms = list(m.geometry.values())
        if not geoms:
            return trimesh.Trimesh(process=False)
        m = trimesh.util.concatenate(tuple(geoms))
    if not isinstance(m, trimesh.Trimesh):
        raise ValueError(f"{path} is not a single mesh")
    return m


def _normalise_rows(rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1)
    ok = norms > 1e-12
    out = np.zeros_like(arr)
    if np.any(ok):
        out[ok] = arr[ok] / norms[ok, None]
    return out, ok


# --------------------------------------------------------------------------------------
# Boundary loops: closed cycles of single-incident edges, split at shared vertices
# --------------------------------------------------------------------------------------
def extract_boundary_cycles(faces: np.ndarray) -> List[List[int]]:
    """Return edge-disjoint simple closed cycles of single-incident mesh edges.

    An edge is single-incident when its canonical vertex pair occurs in exactly one
    face.  Shared boundary vertices (for example two loops touching at one vertex) are
    not fused: each cycle is extracted as a simple cycle and every boundary edge is
    removed exactly once.  If any single-incident edge does not lie on a closed cycle,
    this raises rather than silently dropping the edge.
    """
    faces = np.asarray(faces, dtype=np.int64)
    if faces.size == 0:
        return []
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    edges = np.sort(edges, axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = uniq[counts == 1]
    if len(boundary) == 0:
        return []

    adj: Dict[int, set] = defaultdict(set)
    unused = set()
    for a, b in boundary:
        a_i, b_i = int(a), int(b)
        if a_i == b_i:
            raise RuntimeError(
                f"degenerate single-incident self-edge at vertex {a_i}; "
                "not a closed loop"
            )
        key = (a_i, b_i) if a_i < b_i else (b_i, a_i)
        unused.add(key)
        adj[a_i].add(b_i)
        adj[b_i].add(a_i)

    total_boundary_edges = len(unused)
    cycles: List[List[int]] = []
    while unused:
        # Deterministic starting edge: smallest canonical pair.
        u, v = min(unused)
        # Shortest simple path from v back to u through unused edges other than (u,v).
        # A simple path plus (u,v) is a simple cycle, so two loops sharing a vertex
        # cannot be fused into one figure-eight walk.
        prev: Dict[int, Optional[int]] = {v: None}
        queue = deque([v])
        found = False
        while queue and not found:
            x = queue.popleft()
            for y in sorted(adj[x]):
                key = (x, y) if x < y else (y, x)
                if key not in unused or key == (u, v):
                    continue
                if y in prev:
                    continue
                prev[y] = x
                if y == u:
                    found = True
                    break
                queue.append(y)
        if not found:
            raise RuntimeError(
                f"boundary graph has {len(unused)} single-incident edge(s) not forming "
                f"a closed cycle (first edge {u}-{v} has no return path)"
            )

        path = []
        cur: Optional[int] = u
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()  # [v, ..., u]
        cycle = [u] + path[:-1]
        if len(cycle) < 3:
            raise RuntimeError(
                f"degenerate boundary cycle with {len(cycle)} vertices at edge {u}-{v}"
            )
        k = len(cycle)
        for i in range(k):
            a, b = cycle[i], cycle[(i + 1) % k]
            key = (a, b) if a < b else (b, a)
            if key not in unused:
                raise RuntimeError(
                    f"internal boundary-cycle error: edge {a}-{b} already used"
                )
            unused.remove(key)
        cycles.append(cycle)

    covered = sum(len(c) for c in cycles)
    if covered != total_boundary_edges:
        raise RuntimeError(
            f"boundary edge accounting failed: {covered} edges in cycles of "
            f"{total_boundary_edges} single-incident edges"
        )
    return cycles


# --------------------------------------------------------------------------------------
# Planar geometry and largest empty circle
# --------------------------------------------------------------------------------------
def least_squares_plane(points: np.ndarray):
    """Return (centroid, e1, e2, normal, valid_plane) for points in mm."""
    P = np.asarray(points, dtype=np.float64)
    if len(P) == 0:
        return np.zeros(3), None, None, None, False
    centre = P.mean(axis=0)
    if len(P) < 3:
        return centre, None, None, None, False
    X = P - centre
    try:
        _, sv, vt = np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return centre, None, None, None, False
    if len(sv) < 2 or sv[0] <= 0.0 or sv[1] <= max(1e-12, sv[0] * 1e-10):
        return centre, None, None, None, False
    e1 = vt[0]
    e2 = vt[1]
    normal = vt[2] if vt.shape[0] >= 3 else np.cross(e1, e2)
    n_norm = np.linalg.norm(normal)
    if n_norm <= 1e-12:
        return centre, None, None, None, False
    normal = normal / n_norm
    # Make the plane frame right-handed.
    if np.dot(np.cross(e1, e2), normal) < 0:
        e2 = -e2
    return centre, e1, e2, normal, True


def _shoelace_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _points_in_polygon(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorised ray-casting point-in-polygon for candidate points."""
    if len(points) == 0 or len(poly) < 3:
        return np.zeros(len(points), dtype=bool)
    x = points[:, 0]
    y = points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > y) != (y2 > y)
        denom = y2 - y1
        if denom == 0:
            continue
        x_cross = (x2 - x1) * (y - y1) / denom + x1
        inside ^= cond & (x < x_cross)
    return inside


def _min_distance_to_segments(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from each candidate point to actual polygon segments."""
    if len(points) == 0:
        return np.zeros(0, dtype=np.float64)
    A = poly
    B = np.roll(poly, -1, axis=0)
    ab = B - A
    ab2 = np.sum(ab * ab, axis=1)
    safe_ab2 = np.where(ab2 > 0.0, ab2, 1.0)
    out = np.empty(len(points), dtype=np.float64)
    # Bound work per chunk for large loops while keeping the exact segment distance.
    max_elems = 4_000_000
    chunk = max(1, min(len(points), max_elems // max(len(poly), 1)))
    for start in range(0, len(points), chunk):
        pts = points[start:start + chunk]
        ap = pts[:, None, :] - A[None, :, :]
        t = np.sum(ap * ab[None, :, :], axis=2) / safe_ab2[None, :]
        t = np.clip(t, 0.0, 1.0)
        closest = A[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.sum((pts[:, None, :] - closest) ** 2, axis=2)
        out[start:start + len(pts)] = np.sqrt(d2.min(axis=1))
    return out


def largest_empty_circle_diameter(poly: np.ndarray, label: str) -> float:
    """Diameter of the largest empty circle in a 2D projected rim polygon.

    Uses dense samples of the actual rim segments to build a scipy Voronoi diagram,
    keeps only finite vertices strictly inside the polygon, and measures each
    candidate's clearance to the actual rim segments.  Returns nan (explicit) if the
    polygon is degenerate or has no finite interior candidate.
    """
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 3:
        print(f"WARNING {label}: fewer than 3 rim vertices; largest empty circle is nan",
              file=sys.stderr)
        return float("nan")
    area = _shoelace_area(poly)
    if not math.isfinite(area) or area <= 1e-12:
        print(f"WARNING {label}: degenerate projected rim polygon (area={area:.6g}); "
              "largest empty circle is nan", file=sys.stderr)
        return float("nan")

    seg = np.roll(poly, -1, axis=0) - poly
    seg_len = np.linalg.norm(seg, axis=1)
    perimeter = float(seg_len.sum())
    if perimeter <= 1e-12:
        print(f"WARNING {label}: zero projected rim perimeter; largest empty circle is nan",
              file=sys.stderr)
        return float("nan")
    step = perimeter / float(VORONOI_TARGET_SAMPLES)
    sample_blocks = []
    for i in range(len(poly)):
        if seg_len[i] <= 1e-12:
            continue
        k = max(1, int(math.ceil(seg_len[i] / step)))
        t = np.arange(k, dtype=np.float64) / float(k)
        sample_blocks.append(poly[i] + t[:, None] * seg[i])
    if not sample_blocks:
        print(f"WARNING {label}: no rim segment samples; largest empty circle is nan",
              file=sys.stderr)
        return float("nan")
    samples = np.vstack(sample_blocks)
    # Exact duplicate points can make Qhull unhappy; keep one copy.
    samples = np.unique(samples, axis=0)
    if len(samples) < 3:
        print(f"WARNING {label}: fewer than 3 boundary samples; largest empty circle is nan",
              file=sys.stderr)
        return float("nan")
    try:
        vor = Voronoi(samples)
    except Exception as exc:
        print(f"WARNING {label}: Voronoi failed for rim polygon ({exc}); "
              "largest empty circle is nan", file=sys.stderr)
        return float("nan")
    candidates = np.asarray(vor.vertices, dtype=np.float64)
    if candidates.size == 0:
        print(f"WARNING {label}: Voronoi produced no vertices; largest empty circle is nan",
              file=sys.stderr)
        return float("nan")
    finite = np.isfinite(candidates).all(axis=1)
    candidates = candidates[finite]
    if len(candidates) == 0:
        print(f"WARNING {label}: Voronoi produced no finite vertices; "
              "largest empty circle is nan", file=sys.stderr)
        return float("nan")
    interior = candidates[_points_in_polygon(candidates, poly)]
    if len(interior) == 0:
        print(f"WARNING {label}: no finite interior Voronoi candidate; "
              "largest empty circle is nan", file=sys.stderr)
        return float("nan")
    dist = _min_distance_to_segments(interior, poly)
    dist = dist[np.isfinite(dist)]
    if len(dist) == 0:
        print(f"WARNING {label}: no finite distance candidate; "
              "largest empty circle is nan", file=sys.stderr)
        return float("nan")
    return 2.0 * float(dist.max())


# --------------------------------------------------------------------------------------
# Fixed-seed spherical k-means normal grouping (ticket 03 step 4)
# --------------------------------------------------------------------------------------
def _spherical_kmeans(X: np.ndarray, k: int):
    """Deterministic fixed-seed spherical k-means on unit normals.

    Returns (labels, centres, max_spread_deg, inertia), or None if clustering cannot
    produce k non-empty groups.  The best valid start (lowest inertia) is returned;
    callers check max_spread_deg against the 45 degree rule.
    """
    n = len(X)
    if n == 0 or k < 1 or k > n:
        return None
    if k == 1:
        mean = X.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if norm <= 1e-12:
            return None
        centre = mean / norm
        labels = np.zeros(n, dtype=np.int64)
        dots = X @ centre
        max_angle = float(np.degrees(np.arccos(np.clip(dots.min(), -1.0, 1.0))))
        inertia = float(np.sum(1.0 - dots))
        return labels, centre[None, :], max_angle, inertia

    rng = np.random.default_rng(KMEANS_SEED + k)
    best_any = None
    best_valid = None
    for _ in range(12):
        # Spherical k-means++ initialisation.
        centres = [X[int(rng.integers(n))]]
        for _j in range(1, k):
            C = np.asarray(centres, dtype=np.float64)
            d2 = np.maximum(0.0, 1.0 - (X @ C.T)).min(axis=1)
            total = float(d2.sum())
            if total <= 1e-12:
                idx = int(rng.integers(n))
            else:
                probs = d2 / total
                idx = int(rng.choice(n, p=probs))
            centres.append(X[idx])
        centres_arr = np.asarray(centres, dtype=np.float64)
        labels = None
        for _it in range(100):
            sims = X @ centres_arr.T
            new_labels = np.argmax(sims, axis=1)
            new_centres = np.zeros((k, 3), dtype=np.float64)
            valid = True
            for j in range(k):
                members = X[new_labels == j]
                if len(members) == 0:
                    valid = False
                    break
                mean = members.mean(axis=0)
                norm = float(np.linalg.norm(mean))
                if norm <= 1e-12:
                    valid = False
                    break
                new_centres[j] = mean / norm
            if not valid:
                labels = None
                break
            if (labels is not None and np.array_equal(new_labels, labels)
                    and np.allclose(new_centres, centres_arr, atol=1e-10, rtol=0.0)):
                labels = new_labels
                centres_arr = new_centres
                break
            labels = new_labels
            centres_arr = new_centres
        if labels is None:
            continue
        # One final centre/label consistency pass.
        final_centres = np.zeros((k, 3), dtype=np.float64)
        valid = True
        for j in range(k):
            members = X[labels == j]
            if len(members) == 0:
                valid = False
                break
            mean = members.mean(axis=0)
            norm = float(np.linalg.norm(mean))
            if norm <= 1e-12:
                valid = False
                break
            final_centres[j] = mean / norm
        if not valid:
            continue
        centres_arr = final_centres
        labels = np.argmax(X @ centres_arr.T, axis=1)
        if any(np.sum(labels == j) == 0 for j in range(k)):
            continue
        # Recompute centres for the final labels so dots use matching means.
        final_centres = np.zeros((k, 3), dtype=np.float64)
        valid = True
        for j in range(k):
            members = X[labels == j]
            if len(members) == 0:
                valid = False
                break
            mean = members.mean(axis=0)
            norm = float(np.linalg.norm(mean))
            if norm <= 1e-12:
                valid = False
                break
            final_centres[j] = mean / norm
        if not valid:
            continue
        centres_arr = final_centres
        dots = np.sum(X * centres_arr[labels], axis=1)
        max_angle = float(np.degrees(np.arccos(np.clip(dots.min(), -1.0, 1.0))))
        inertia = float(np.sum(1.0 - dots))
        candidate = (labels, centres_arr, max_angle, inertia)
        if best_any is None or inertia < best_any[3]:
            best_any = candidate
        if max_angle <= GROUP_SPREAD_DEG + 1e-7:
            if best_valid is None or inertia < best_valid[3]:
                best_valid = candidate
    return best_valid if best_valid is not None else best_any


def group_normals(normals: np.ndarray, label: str):
    """Apply ticket 03 step 4 normal grouping.

    Returns (n_surfaces, group_means_deg_string, labels, unresolved).
    labels has one entry per input normal; -1 means unresolved.
    """
    X = np.asarray(normals, dtype=np.float64)
    if len(X) == 0:
        print(f"WARNING {label}: no rim/ring vertices for normal grouping; unresolved",
              file=sys.stderr)
        return "unresolved", "unresolved", np.full(0, -1, dtype=np.int64), True
    norms = np.linalg.norm(X, axis=1)
    if np.any(norms <= 1e-12):
        print(f"WARNING {label}: zero vertex normal in rim/rings; "
              "normal grouping unresolved", file=sys.stderr)
        return "unresolved", "unresolved", np.full(len(X), -1, dtype=np.int64), True
    X = X / norms[:, None]

    chosen = None
    for k in (1, 2, 3):
        result = _spherical_kmeans(X, k)
        if result is None:
            continue
        labels, centres, max_angle, _inertia = result
        if max_angle <= GROUP_SPREAD_DEG + 1e-7:
            chosen = (labels, centres)
            break
    if chosen is None:
        print(f"WARNING {label}: no k in 1..3 meets the {GROUP_SPREAD_DEG:g} degree "
              "group-spread rule; n_surfaces=unresolved", file=sys.stderr)
        return "unresolved", "unresolved", np.full(len(X), -1, dtype=np.int64), True

    labels, centres = chosen
    labels = np.asarray(labels, dtype=np.int64).copy()
    centres = np.asarray(centres, dtype=np.float64).copy()

    # Merge groups whose means are within 60 degrees, recomputing merged means.
    while len(centres) > 1:
        best_pair = None
        best_angle = 181.0
        for i in range(len(centres)):
            for j in range(i + 1, len(centres)):
                cosv = float(np.clip(centres[i] @ centres[j], -1.0, 1.0))
                ang = float(np.degrees(np.arccos(cosv)))
                if ang < best_angle - 1e-12:
                    best_angle = ang
                    best_pair = (i, j)
        if best_pair is None or best_angle > SURFACE_SPLIT_DEG + 1e-7:
            break
        i, j = best_pair
        # Remap j into i and shift higher group ids down by one.
        labels[labels == j] = i
        labels[labels > j] -= 1
        k_now = len(centres) - 1
        new_centres = np.zeros((k_now, 3), dtype=np.float64)
        for g in range(k_now):
            members = X[labels == g]
            if len(members) == 0:
                print(f"WARNING {label}: empty merged normal group; grouping unresolved",
                      file=sys.stderr)
                return "unresolved", "unresolved", np.full(len(X), -1, dtype=np.int64), True
            mean = members.mean(axis=0)
            norm = float(np.linalg.norm(mean))
            if norm <= 1e-12:
                print(f"WARNING {label}: zero merged normal mean; grouping unresolved",
                      file=sys.stderr)
                return "unresolved", "unresolved", np.full(len(X), -1, dtype=np.int64), True
            new_centres[g] = mean / norm
        centres = new_centres
        # Labels keep their merged membership; means are recomputed from members so
        # no group can become empty through arbitrary reassignment.

    pairwise = []
    for i in range(len(centres)):
        for j in range(i + 1, len(centres)):
            cosv = float(np.clip(centres[i] @ centres[j], -1.0, 1.0))
            pairwise.append(float(np.degrees(np.arccos(cosv))))
    pairwise.sort()
    angles = ";".join(f"{a:.3f}" for a in pairwise) if pairwise else "nan"
    return int(len(centres)), angles, labels, False


# --------------------------------------------------------------------------------------
# Rendering: orthographic z-buffer vertex splat adapted from MILo render_mesh.py:30 view()
# --------------------------------------------------------------------------------------
BG_COLOR = (42, 46, 54)
SURFACE_COLOR = np.array([0.72, 0.78, 0.86], dtype=np.float32)
RIM_COLOR = np.array([1.00, 0.06, 0.04], dtype=np.float32)
OUTLINE_COLOR = np.array([0.10, 0.35, 1.00], dtype=np.float32)
GROUP_COLORS = [
    np.array([0.18, 0.78, 0.32], dtype=np.float32),
    np.array([0.98, 0.58, 0.12], dtype=np.float32),
    np.array([0.70, 0.38, 0.92], dtype=np.float32),
]
UNRESOLVED_RING_COLOR = np.array([0.86, 0.76, 0.24], dtype=np.float32)
LIGHT_CAM = np.array([0.30, 0.35, -0.89], dtype=np.float64)
LIGHT_CAM = LIGHT_CAM / np.linalg.norm(LIGHT_CAM)


def _font(size: int = 18):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        try:
            return ImageFont.load_default(size)  # type: ignore[call-arg]
        except Exception:
            return ImageFont.load_default()


def _camera_basis(fwd: np.ndarray):
    fwd = np.asarray(fwd, dtype=np.float64)
    norm = float(np.linalg.norm(fwd))
    if not math.isfinite(norm) or norm <= 1e-12:
        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        fwd = fwd / norm
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(fwd @ up_ref)) > 0.95:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(up_ref, fwd)
    rnorm = float(np.linalg.norm(right))
    if rnorm <= 1e-12:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / rnorm
    up = np.cross(fwd, right)
    unorm = float(np.linalg.norm(up))
    if unorm > 1e-12:
        up = up / unorm
    return right, up, fwd


def _project_points(V, right, up, fwd, center_world, span, W, H):
    Rm = np.stack([right, up, fwd])
    P = np.asarray(V, dtype=np.float64) @ Rm.T
    ctr = np.asarray(center_world, dtype=np.float64) @ Rm.T
    s = (W - 60.0) / max(float(span), 1e-12)
    px = ((P[:, 0] - ctr[0]) * s + W / 2.0).astype(np.int64)
    py = (H / 2.0 - (P[:, 1] - ctr[1]) * s).astype(np.int64)
    return px, py, P[:, 2], Rm, s


def _draw_text_box(draw: ImageDraw.ImageDraw, xy, text_lines, font, fill=(255, 255, 255)):
    line_h = 24
    try:
        bbox = draw.multiline_textbbox((0, 0), "\n".join(text_lines), font=font, spacing=4)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except Exception:
        w, h = 520, line_h * len(text_lines)
    x, y = xy
    draw.rectangle((x - 6, y - 4, x + w + 8, y + h + 8), fill=(10, 10, 12))
    draw.multiline_text((x, y), "\n".join(text_lines), fill=fill, font=font, spacing=4)


def _draw_scale_bar(draw: ImageDraw.ImageDraw, W: int, H: int, px_per_mm: float,
                    font, label: str = "5 mm", length_mm: float = 5.0):
    length_px = float(length_mm) * float(px_per_mm)
    x0 = 46.0
    x1 = x0 + length_px
    y0 = float(H - 38)
    draw.rectangle((x0 - 12, y0 - 44, min(W - 8, x1 + 14), y0 + 14),
                   fill=(10, 10, 12))
    draw.line((x0, y0, x1, y0), fill=(245, 245, 245), width=4)
    draw.line((x0, y0 - 9, x0, y0 + 9), fill=(245, 245, 245), width=4)
    draw.line((x1, y0 - 9, x1, y0 + 9), fill=(245, 245, 245), width=4)
    draw.text((x0, y0 - 30), label, fill=(245, 245, 245), font=font)


def _splat_view(V, N, fwd, center_world, span, colors, W=800, H=800):
    """Orthographic z-buffer vertex splat.

    Adapted from MILo ``scripts/render_mesh.py:30`` ``view()`` (nearest-z splat shaded
    by normal), generalised to an arbitrary camera direction, per-vertex colours and a
    splat radius sized to the vertex density so small close-up patches stay readable.
    """
    V = np.asarray(V, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    cols = np.asarray(colors, dtype=np.float32)
    right, up, fwd_u = _camera_basis(fwd)
    px, py, z, Rm, scale = _project_points(V, right, up, fwd_u, center_world,
                                          span, W, H)
    if len(V) == 0:
        img = np.empty((H, W, 3), dtype=np.uint8)
        img[:] = np.array(BG_COLOR, dtype=np.uint8)
        return Image.fromarray(img, "RGB"), px, py

    inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    if not np.any(inb):
        img = np.empty((H, W, 3), dtype=np.uint8)
        img[:] = np.array(BG_COLOR, dtype=np.uint8)
        return Image.fromarray(img, "RGB"), px, py

    Ncam = N @ Rm.T
    Nn, ok = _normalise_rows(Ncam)
    lit = 0.36 + 0.64 * np.abs(Nn @ LIGHT_CAM)
    lit = np.where(ok, lit, 0.60)
    lit = np.clip(lit, 0.0, 1.0)
    shade = np.power(lit, 1.0 / 2.2)
    vertex_rgb = np.clip(cols * shade[:, None], 0.0, 1.0)

    # Vertex-pixel density: on dense meshes one pixel per vertex suffices; on small
    # close-up patches splat a small square so the surface reads as a surface.
    spacing = math.sqrt(float(W * H) / max(len(V), 1))
    radius = max(1, min(30, int(round(spacing / 2.0))))
    offsets = [(dy, dx) for dy in range(-radius, radius + 1)
               for dx in range(-radius, radius + 1)]

    pxv = px[inb]
    pyv = py[inb]
    zv = z[inb]
    rgbv = vertex_rgb[inb]
    zbuf = np.full(W * H, np.inf, dtype=np.float64)

    shifted = []
    for dy, dx in offsets:
        x2 = pxv + dx
        y2 = pyv + dy
        ok2 = (x2 >= 0) & (x2 < W) & (y2 >= 0) & (y2 < H)
        if not np.any(ok2):
            continue
        flat2 = (y2[ok2] * W + x2[ok2]).astype(np.int64)
        z2 = zv[ok2]
        np.minimum.at(zbuf, flat2, z2)
        shifted.append((flat2, z2, ok2))

    img = np.empty((W * H, 3), dtype=np.float32)
    img[:] = np.asarray(BG_COLOR, dtype=np.float32) / 255.0
    for flat2, z2, ok2 in shifted:
        win = z2 <= zbuf[flat2] + 1e-9
        if np.any(win):
            img[flat2[win]] = rgbv[ok2][win]
    out = np.clip(img.reshape(H, W, 3), 0.0, 1.0)
    return Image.fromarray((out * 255.0).astype(np.uint8), "RGB"), px, py


def _draw_polyline(draw, coords, colour, width=3, closed=True, points=False):
    if len(coords) == 0:
        return
    pts = [(int(round(float(x))), int(round(float(y)))) for x, y in coords]
    if closed and len(pts) >= 2:
        pts = pts + [pts[0]]
    if len(pts) >= 2:
        draw.line(pts, fill=tuple(int(c) for c in colour), width=width)
    if points:
        r = max(2, width)
        for (x, y) in pts[:-1] if closed and len(pts) > 1 else pts:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=tuple(int(c) for c in colour))


# --------------------------------------------------------------------------------------
# Per-loop measurements
# --------------------------------------------------------------------------------------
def _span_mm(P: np.ndarray) -> float:
    n = len(P)
    if n < 2:
        return float("nan")
    if n <= 4000:
        diff = P[:, None, :] - P[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        return float(math.sqrt(max(0.0, float(d2.max()))))
    # Large loops: farthest pair lies on the 3D convex hull; chunked fallback.
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(P)
        H = P[hull.vertices]
        if len(H) < 2:
            return float("nan")
        d2 = np.sum((H[:, None, :] - H[None, :, :]) ** 2, axis=2)
        return float(math.sqrt(max(0.0, float(d2.max()))))
    except Exception:
        best = 0.0
        for start in range(0, n, 512):
            blk = P[start:start + 512]
            d2 = np.sum((blk[:, None, :] - P[None, :, :]) ** 2, axis=2)
            best = max(best, float(d2.max()))
        return float(math.sqrt(max(0.0, best)))


def analyse_loop(mesh: trimesh.Trimesh, V_mm: np.ndarray, N_unit: np.ndarray,
                 N_valid: np.ndarray, adj: Dict[int, set], fold_idx: np.ndarray,
                 loop: Sequence[int], label: str) -> Dict:
    rim = np.asarray(loop, dtype=np.int64)
    n_rim = len(rim)
    P = V_mm[rim]

    if n_rim >= 2:
        perimeter = float(np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1).sum())
    else:
        perimeter = 0.0
    span = _span_mm(P)
    centre, e1, e2, plane_normal, plane_ok = least_squares_plane(P)
    if plane_ok:
        poly = np.column_stack(((P - centre) @ e1, (P - centre) @ e2))
        area = _shoelace_area(poly)
        lec = largest_empty_circle_diameter(poly, label)
    else:
        poly = None
        area = 0.0
        lec = float("nan")
        if n_rim >= 3:
            print(f"WARNING {label}: rim vertices are collinear/degenerate; "
                  "largest empty circle is nan", file=sys.stderr)

    # flip_frac: share of rim vertex normals > 90 degrees from mean rim normal.
    rim_normals = N_unit[rim]
    if not np.all(N_valid[rim]):
        mean_rim = np.zeros(3, dtype=np.float64)
    else:
        mean_rim = rim_normals.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_rim))
    if mean_norm > 1e-12:
        mean_rim = mean_rim / mean_norm
        dots = rim_normals @ mean_rim
        flip_frac = float(np.mean(dots < 0.0))
    else:
        mean_rim = None
        flip_frac = float("nan")
        print(f"WARNING {label}: mean rim normal is undefined; flip_frac is nan",
              file=sys.stderr)

    # Rings around the rim for normal grouping and ring colouring.
    rim_set = set(int(v) for v in rim)
    ring1 = set()
    for v in rim_set:
        ring1.update(adj.get(v, ()))
    ring1 -= rim_set
    ring2 = set()
    for v in ring1:
        ring2.update(adj.get(v, ()))
    ring2 -= rim_set
    ring2 -= ring1
    selected = sorted(rim_set | ring1 | ring2)
    ring_set = ring1 | ring2
    sel_normals = N_unit[np.asarray(selected, dtype=np.int64)] if selected else np.zeros((0, 3))
    if selected and not np.all(N_valid[np.asarray(selected, dtype=np.int64)]):
        # group_normals would catch zero normals only if rows are zeroed; keep explicit.
        sel_normals = N_unit[np.asarray(selected, dtype=np.int64)]
    n_surfaces, group_means, group_labels, unresolved = group_normals(sel_normals, label)
    vertex_group: Dict[int, int] = {}
    for vid, lab in zip(selected, group_labels):
        vertex_group[int(vid)] = int(lab)

    # near_fold_mm: nearest rim vertex to any >60 deg fold vertex outside this rim.
    eligible = fold_idx[~np.isin(fold_idx, rim)] if len(fold_idx) else fold_idx
    if len(eligible) == 0:
        near_fold = float("nan")
    else:
        tree = cKDTree(V_mm[eligible])
        dist, _ = tree.query(P, k=1)
        near_fold = float(np.min(dist)) if len(dist) else float("nan")

    return {
        "n_rim_vertices": int(n_rim),
        "perimeter_mm": perimeter,
        "span_mm": span,
        "largest_empty_circle_mm": lec,
        "area_estimate_mm2": area,
        "flip_frac": flip_frac,
        "near_fold_mm": near_fold,
        "n_surfaces": n_surfaces,
        "group_means_deg": group_means,
        "centre": centre,
        "rim": rim,
        "ring1": ring1,
        "ring2": ring2,
        "ring_set": ring_set,
        "vertex_group": vertex_group,
        "unresolved": unresolved,
        "mean_rim_normal": mean_rim,
        "plane_normal": plane_normal,
        "poly": poly,
        "e1": e1,
        "e2": e2,
        "label": label,
    }


# --------------------------------------------------------------------------------------
# Close-up and whole-sherd renders
# --------------------------------------------------------------------------------------
def render_hole_closeup(stem: str, loop_id: int, info: Dict, V_mm: np.ndarray,
                        N_unit: np.ndarray, out_path: Path):
    rim = info["rim"]
    centre = info["centre"]
    P_rim = V_mm[rim]
    lec = info["largest_empty_circle_mm"]
    if info["mean_rim_normal"] is not None:
        fwd = info["mean_rim_normal"]
    elif info["plane_normal"] is not None:
        fwd = info["plane_normal"]
    else:
        fwd = np.array([0.0, 0.0, 1.0])

    right, up, fwd_u = _camera_basis(fwd)
    rel_rim = P_rim - centre
    u_rim = rel_rim @ right
    v_rim = rel_rim @ up
    rim_proj_extent = float(np.sqrt(u_rim * u_rim + v_rim * v_rim).max()) if len(rim) else 0.0
    rim_dist = np.linalg.norm(P_rim - centre, axis=1) if len(rim) else np.zeros(0)
    max_rim_dist = float(rim_dist.max()) if len(rim) else 0.0

    if math.isfinite(lec) and lec > 0.0:
        local_r = 3.0 * (lec / 2.0)
    else:
        local_r = max(max_rim_dist, 1.0)

    # Preserve the 3-radius local view whenever the whole rim fits inside it; if the
    # rim is longer/narrower than that, widen the frame just enough to show every rim
    # vertex (never crop a long narrow hole).
    if rim_proj_extent <= local_r:
        span = 2.0 * local_r
        include_radius = local_r
    else:
        span = 2.0 * rim_proj_extent * 1.06
        include_radius = max(local_r, max_rim_dist * 1.02)
    if not math.isfinite(span) or span <= 1e-9:
        span = max(local_r * 2.0, 1.0)

    dist = np.linalg.norm(V_mm - centre, axis=1)
    keep = dist <= include_radius + 1e-9
    keep[rim] = True
    keep_idx = np.where(keep)[0]
    orig_to_local = {int(v): i for i, v in enumerate(keep_idx)}

    colors = np.tile(SURFACE_COLOR, (len(keep_idx), 1))
    for orig_v in info["ring_set"]:
        loc = orig_to_local.get(int(orig_v))
        if loc is None:
            continue
        lab = info["vertex_group"].get(int(orig_v), -1)
        if lab >= 0:
            colors[loc] = GROUP_COLORS[lab % len(GROUP_COLORS)]
        else:
            colors[loc] = UNRESOLVED_RING_COLOR
    for orig_v in rim:
        loc = orig_to_local.get(int(orig_v))
        if loc is not None:
            colors[loc] = RIM_COLOR

    Vsub = V_mm[keep_idx]
    Nsub = N_unit[keep_idx]
    # Leave room for an actual 5 mm bar; never shorten the bar and keep its label.
    span = max(span, 6.0)
    img, px, py = _splat_view(Vsub, Nsub, -fwd_u, centre, span, colors, W=800, H=800)
    draw = ImageDraw.Draw(img)
    font = _font(19)
    small_font = _font(15)

    # Draw the whole rim as a red polyline/markers on top, using the same projection.
    rim_px = []
    for v in rim:
        loc = orig_to_local.get(int(v))
        if loc is not None:
            rim_px.append((px[loc], py[loc]))
    _draw_polyline(draw, rim_px, (255, 30, 20), width=3, closed=True, points=True)

    text = [
        f"{stem}, loop_id={loop_id}, span_mm={_fmt(info['span_mm'])}, "
        f"n_surfaces={info['n_surfaces']}, flip_frac={_fmt(info['flip_frac'])}",
        f"perimeter_mm={_fmt(info['perimeter_mm'])}, "
        f"largest_empty_circle_mm={_fmt(lec)}",
    ]
    _draw_text_box(draw, (16, 14), text, small_font)
    # 5 mm scale bar: W - 60 pixels cover `span` mm.
    px_per_mm = (800.0 - 60.0) / max(float(span), 1e-12)
    _draw_scale_bar(draw, 800, 800, px_per_mm, font, label="5 mm", length_mm=5.0)
    img.save(out_path, "PNG")


def render_whole_sherd(stem: str, V_mm: np.ndarray, N_unit: np.ndarray,
                       loop_infos: List[Dict], out_path: Path):
    if len(V_mm) == 0:
        img = Image.new("RGB", (800, 800), BG_COLOR)
        draw = ImageDraw.Draw(img)
        _draw_text_box(draw, (16, 14), [f"{stem}: empty mesh"], _font(19))
        img.save(out_path, "PNG")
        return

    centre0 = V_mm.mean(axis=0)
    fwd = np.array([0.0, 0.0, 1.0])
    if len(V_mm) >= 3:
        try:
            _, sv, vt = np.linalg.svd(V_mm - centre0, full_matrices=False)
            if len(sv) >= 3 and np.isfinite(vt).all():
                fwd = vt[2]
                # Prefer the face-on view direction; sign does not matter for splat.
        except np.linalg.LinAlgError:
            pass
    right, up, fwd_u = _camera_basis(fwd)
    # Absolute camera-plane coordinates, matching _project_points().
    u = V_mm @ right
    v = V_mm @ up
    uc = 0.5 * (float(u.min()) + float(u.max()))
    vc = 0.5 * (float(v.min()) + float(v.max()))
    width = float(u.max() - u.min())
    height = float(v.max() - v.min())
    centre_world = right * uc + up * vc  # + 0 * fwd_u
    span = max(max(width, height) * 1.08, 12.0)

    colors = np.tile(SURFACE_COLOR, (len(V_mm), 1))
    for info in loop_infos:
        for vid in info["rim"]:
            colors[int(vid)] = RIM_COLOR
    for info in loop_infos:
        if info.get("is_outline"):
            for vid in info["rim"]:
                colors[int(vid)] = OUTLINE_COLOR

    img, px, py = _splat_view(V_mm, N_unit, fwd_u, centre_world, span, colors,
                              W=800, H=800)
    draw = ImageDraw.Draw(img)
    font = _font(18)
    small_font = _font(15)
    for info in loop_infos:
        rim = info["rim"]
        coords = [(int(px[int(v)]), int(py[int(v)])) for v in rim]
        col = (255, 90, 60) if info.get("is_outline") else (255, 30, 20)
        if info.get("is_outline"):
            col = (40, 110, 255)
        _draw_polyline(draw, coords, col, width=3, closed=True, points=True)

    n_loops = len(loop_infos)
    n_holes = sum(1 for x in loop_infos if not x.get("is_outline"))
    n_outline = sum(1 for x in loop_infos if x.get("is_outline"))
    lines = [
        f"{stem}: {n_loops} rim loop(s), {n_holes} hole(s), {n_outline} outline(s)",
        f"extent_mm=({_fmt(width)}, {_fmt(height)}), scale bar 10 mm",
    ]
    _draw_text_box(draw, (16, 14), lines, small_font)
    px_per_mm = (800.0 - 60.0) / max(float(span), 1e-12)
    _draw_scale_bar(draw, 800, 800, px_per_mm, font, label="10 mm", length_mm=10.0)
    img.save(out_path, "PNG")


def write_loops_ply(stem: str, V_mm: np.ndarray, faces: np.ndarray,
                    loop_infos: List[Dict], out_path: Path):
    colours = np.zeros((len(V_mm), 4), dtype=np.uint8)
    colours[:, :3] = (185, 190, 200)
    colours[:, 3] = 255
    for info in loop_infos:
        for vid in info["rim"]:
            colours[int(vid), :3] = (255, 0, 0)
    for info in loop_infos:
        if info.get("is_outline"):
            for vid in info["rim"]:
                colours[int(vid), :3] = (0, 0, 255)
    out = trimesh.Trimesh(vertices=np.asarray(V_mm, dtype=np.float64),
                          faces=np.asarray(faces, dtype=np.int64), process=False)
    out.visual.vertex_colors = colours
    out.export(str(out_path))


# --------------------------------------------------------------------------------------
# Per-sherd processing
# --------------------------------------------------------------------------------------
def process_sherd(path: Path, out_dir: Path, mm_per_unit: float) -> List[Dict]:
    mesh = _as_mesh(path)
    V_raw = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    V_mm = V_raw * float(mm_per_unit)

    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    N_unit, N_valid = _normalise_rows(normals) if len(normals) else (
        np.zeros((0, 3)), np.zeros(0, dtype=bool))

    # Mesh adjacency (rim rings).
    adj: Dict[int, set] = defaultdict(set)
    if faces.size:
        edge_arr = np.concatenate(
            [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
        )
        for a, b in edge_arr:
            ai, bi = int(a), int(b)
            if ai != bi:
                adj[ai].add(bi)
                adj[bi].add(ai)

    # Fold definition reused directly from render_fold.vertex_fold_deg.
    try:
        fold_deg = np.asarray(vertex_fold_deg(mesh), dtype=np.float64)
        fold_idx = np.where(fold_deg > FOLD_THRESHOLD_DEG)[0]
    except Exception as exc:
        print(f"WARNING {path.name}: vertex_fold_deg failed ({exc}); near_fold_mm is nan",
              file=sys.stderr)
        fold_idx = np.zeros(0, dtype=np.int64)

    cycles = extract_boundary_cycles(faces)
    # Stable sort by decreasing perimeter, then vertex count, then smallest vertex id.
    prelim = []
    for cyc in cycles:
        rim = np.asarray(cyc, dtype=np.int64)
        P = V_mm[rim]
        if len(P) >= 2:
            perim = float(np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1).sum())
        else:
            perim = 0.0
        prelim.append((-perim, -len(cyc), min(cyc), cyc))
    prelim.sort(key=lambda x: (x[0], x[1], x[2], tuple(x[3])))

    loop_infos: List[Dict] = []
    for loop_id, (_nper, _nlen, _minv, cyc) in enumerate(prelim):
        label = f"{path.stem} loop {loop_id}"
        info = analyse_loop(mesh, V_mm, N_unit, N_valid, adj, fold_idx, cyc, label)
        info["loop_id"] = loop_id
        info["is_outline"] = False
        loop_infos.append(info)

    # is_outline: at most the single longest loop, only when > 150 mm.
    if loop_infos:
        longest_idx = max(range(len(loop_infos)),
                          key=lambda i: (loop_infos[i]["perimeter_mm"],
                                         -loop_infos[i]["loop_id"]))
        if loop_infos[longest_idx]["perimeter_mm"] > OUTLINE_PERIMETER_MM:
            loop_infos[longest_idx]["is_outline"] = True

    # Write outputs for this sherd.
    write_loops_ply(path.stem, V_mm, faces, loop_infos, out_dir / f"{path.stem}_loops.ply")
    render_whole_sherd(path.stem, V_mm, N_unit, loop_infos,
                       out_dir / f"{path.stem}_whole_sherd.png")
    for info in loop_infos:
        if info["is_outline"]:
            continue
        render_hole_closeup(path.stem, info["loop_id"], info, V_mm, N_unit,
                            out_dir / f"{path.stem}_hole_{info['loop_id']}.png")

    rows: List[Dict] = []
    for info in loop_infos:
        c = info["centre"]
        row = {
            "sherd": path.stem,
            "loop_id": int(info["loop_id"]),
            "n_rim_vertices": int(info["n_rim_vertices"]),
            "perimeter_mm": _fmt(info["perimeter_mm"]),
            "span_mm": _fmt(info["span_mm"]),
            "largest_empty_circle_mm": _fmt(info["largest_empty_circle_mm"]),
            "area_estimate_mm2": _fmt(info["area_estimate_mm2"]),
            "flip_frac": _fmt(info["flip_frac"]),
            "near_fold_mm": _fmt(info["near_fold_mm"]),
            "n_surfaces": (int(info["n_surfaces"])
                           if not info["unresolved"] else "unresolved"),
            "group_means_deg": info["group_means_deg"],
            "centre_x_mm": _fmt(c[0]),
            "centre_y_mm": _fmt(c[1]),
            "centre_z_mm": _fmt(c[2]),
            "is_outline": "true" if info["is_outline"] else "false",
        }
        rows.append(row)
    return rows


def _positive_finite_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}")
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError(
            f"must be a finite positive float, got {text!r}")
    return value


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Count and classify open boundary loops on split sherd PLY meshes."
    )
    parser.add_argument("sherd_directory", type=Path,
                        help="directory of split sherd *.ply files")
    parser.add_argument("--out", type=Path, required=True,
                        help="output directory (CSV, PNGs, *_loops.ply)")
    parser.add_argument("--mm-per-unit", type=_positive_finite_float, required=True,
                        help="finite positive millimetres per mesh unit")
    args = parser.parse_args(argv)

    sherd_dir: Path = args.sherd_directory
    if not sherd_dir.is_dir():
        print(f"ERROR: sherd directory not found: {sherd_dir}", file=sys.stderr)
        return 1
    plys = [p for p in sherd_dir.glob("*.ply") if p.is_file()]
    if not plys:
        print(f"ERROR: no split sherd PLYs found in {sherd_dir}", file=sys.stderr)
        return 1
    plys.sort(key=_natural_key)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict] = []
    for ply in plys:
        print(f"Processing {ply.name} ...", flush=True)
        try:
            rows = process_sherd(ply, out_dir, args.mm_per_unit)
        except Exception as exc:
            print(f"ERROR: failed on {ply}: {exc}", file=sys.stderr)
            raise
        all_rows.extend(rows)

    csv_path = out_dir / "hole_census.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Wrote {csv_path} ({len(all_rows)} row(s) from {len(plys)} sherd(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
