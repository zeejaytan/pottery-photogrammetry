#!/usr/bin/env python3
"""Offline unittest suite for Ticket 04 validation scripts (no Spartan, no PIL).

Run with:  python -m unittest scripts/experiments/test_validate_patch.py -v
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PIPELINE_DIR = REPO_ROOT / "pipeline"
for _p in (str(HERE), str(PIPELINE_DIR), str(PIPELINE_DIR / "bin")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import validate_patch_known_answer as vka  # noqa: E402
import validate_patch_sfs_downstream as vps  # noqa: E402
import render_patch_contact_sheet as rpc  # noqa: E402
from lib import hole_patch as hp  # noqa: E402

SCRIPTS = [
    HERE / "validate_patch_known_answer.py",
    HERE / "validate_patch_sfs_downstream.py",
    HERE / "render_patch_contact_sheet.py",
]


def sphere(subdiv=5, radius=40.0):
    m = trimesh.creation.icosphere(subdivisions=subdiv)
    V = np.asarray(m.vertices, dtype=np.float64) * radius
    F = np.asarray(m.faces, dtype=np.int64)
    return V, F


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


def rounded_slab_coarse(step=1.5, arc_segments=2):
    L, W, H = 60.0, 40.0, 8.0
    nx = int(round(L / step))
    xs = np.linspace(-L / 2, L / 2, nx + 1)
    y0, y1, z0, z1 = -W / 2, W / 2, -H / 2, H / 2
    rr = 2.5
    n_top = int(round(40.0 / step))
    n_arc = int(arc_segments)
    n_side = int(round(8.0 / step))
    n_bot = int(round(40.0 / step))
    n_right = int(round(8.0 / step))
    sections = []
    for x in xs:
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


def write_ascii_pcd(path, xyz, normals=None, token_fmt="%.6f"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float64)
    if normals is None:
        normals = np.zeros_like(xyz)
    normals = np.asarray(normals, dtype=np.float64)
    lines = [
        "# .PCD v0.7 - Point Cloud Data file format",
        "VERSION 0.7",
        "FIELDS x y z normal_x normal_y normal_z",
        "SIZE 4 4 4 4 4 4",
        "TYPE F F F F F F",
        "COUNT 1 1 1 1 1 1",
        "WIDTH %d" % len(xyz),
        "HEIGHT 1",
        "VIEWPOINT 0 0 0 1 0 0 0",
        "POINTS %d" % len(xyz),
        "DATA ascii",
    ]
    for p, n in zip(xyz, normals):
        lines.append(" ".join(token_fmt % v for v in [p[0], p[1], p[2], n[0], n[1], n[2]]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_pcd_lines(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    idx = 0
    for i, ln in enumerate(lines):
        if ln.strip().upper().startswith("DATA"):
            idx = i + 1
            break
    return [ln for ln in lines[:idx] if ln.strip()], [ln for ln in lines[idx:] if ln.strip()]


def export_obj(path, V, F):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=np.asarray(V, float), faces=np.asarray(F, np.int64), process=False).export(
        str(path), file_type="obj"
    )
    return path


def write_attrs_ply(path, V, F, origin, inferred, face_origin):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hp.write_ply_with_attributes(
        path, np.asarray(V, float), np.asarray(F, np.int64),
        {"origin": np.asarray(origin, np.uint8), "inferred_edge": np.asarray(inferred, np.uint8)},
        {"origin": np.asarray(face_origin, np.uint8)},
    )
    return path


class Test1KnownAnswer(unittest.TestCase):
    def test_pass_gate_and_signed_distance_metrics(self):
        self.assertTrue(vka.case_pass_gate("hole_face", "repaired", False, 0.04, 0.05))
        self.assertFalse(vka.case_pass_gate("hole_face", "repaired", False, 0.06, 0.05))
        self.assertFalse(vka.case_pass_gate("hole_face", "failed: x", False, 0.01, 0.05))
        self.assertFalse(vka.case_pass_gate("hole_face", "repaired", True, 0.01, 0.05))
        self.assertFalse(vka.case_pass_gate("hole_edge", "repaired", False, 0.01, 0.05, 0, 0.1, 0.0))
        self.assertFalse(vka.case_pass_gate("hole_edge", "repaired", False, 0.01, 0.05, 2, 0.6, 0.0))
        self.assertFalse(vka.case_pass_gate("hole_edge", "repaired", False, 0.01, 0.05, 2, 0.3, 0.2))
        self.assertTrue(vka.case_pass_gate("hole_edge", "repaired", False, 0.01, 0.05, 2, 0.3, -0.04))
        # distances to segments: point above the middle of a unit segment
        d = vka.distances_to_segments(np.array([[0.5, 1.0, 0.0]]),
                                      np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
        self.assertAlmostEqual(float(d[0]), 1.0, places=9)
        # pooled vertex-weighted RMS
        noise, rms_list = vka.pooled_scan_noise_mm([
            {"rms_mm": 0.02, "n_ring_vertices": 10},
            {"rms_mm": 0.04, "n_ring_vertices": 30},
        ])
        self.assertAlmostEqual(noise, math.sqrt((10 * 0.02 ** 2 + 30 * 0.04 ** 2) / 40), places=12)
        self.assertEqual(len(rms_list), 2)
        self.assertEqual(vka.canonical_kind("hole_through_wall"), "through-wall")
        self.assertEqual(vka.size_bucket(4.0), "small")
        self.assertEqual(vka.size_bucket(10.0), "medium")
        self.assertEqual(vka.size_bucket(20.0), "large")

    def test_case_metrics_signed_plane(self):
        with tempfile.TemporaryDirectory() as td:
            case_dir = Path(td) / "case"
            case_dir.mkdir()
            # removed plane z=0 with +z normal (one triangle not needed: grid of 2 triangles)
            Vr = np.array([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0]], float)
            Fr = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
            trimesh.Trimesh(vertices=Vr, faces=Fr, process=False).export(
                str(case_dir / "removed.ply"), file_type="ply")
            # after: 3 original grey + 4 patched with signed z = 0, .05, .10, -.02
            Va = np.array([[0, 0, -1], [1, 0, -1], [0, 1, -1],
                           [0.2, 0.2, 0.0], [0.3, 0.2, 0.05], [0.2, 0.3, 0.10], [0.3, 0.3, -0.02]], float)
            Fa = np.array([[0, 1, 2], [3, 4, 5], [3, 5, 6]], np.int64)
            origin = np.array([0, 0, 0, 1, 1, 1, 1], np.uint8)
            inferred = np.zeros(len(Va), np.uint8)
            face_origin = np.array([0, 1, 1], np.uint8)
            write_attrs_ply(case_dir / "after.ply", Va, Fa, origin, inferred, face_origin)
            rec = {"defects": [{
                "id": 0, "kind": "hole", "outcome": "repaired", "failed": False,
                "n_surfaces": 1, "span_mm": 8.0, "large": False, "surface_kind": "face",
                "repaired_smoothness_rms_mm": 0.01, "surrounding_face_rms_mm": 0.02,
                "surfaces": [{"rms_mm": 0.05, "n_ring_vertices": 8}],
            }]}
            (case_dir / "record.json").write_text(json.dumps(rec), encoding="utf-8")
            meta = {"case_id": "c1", "sherd": "s1", "kind": "hole_face",
                    "size_bucket": "medium", "target_diameter_mm": 8.0}
            row = vka.compute_case_metrics(case_dir, meta)
            signed = np.array([0.0, 0.05, 0.10, -0.02])
            self.assertAlmostEqual(row["median_abs_dev_mm"], float(np.median(np.abs(signed))), places=6)
            self.assertAlmostEqual(row["p95_outward_mm"], float(np.percentile(signed, 95)), places=6)
            self.assertAlmostEqual(row["max_outward_mm"], 0.10, places=6)
            self.assertAlmostEqual(row["deepest_dip_mm"], -0.02, places=6)
            self.assertAlmostEqual(row["scan_noise_mm"], 0.05, places=9)
            self.assertFalse(row["passed"])   # p95 ~0.095 > 0.05
            self.assertEqual(len(meta["surface_rms_list_mm"]), 1)
            self.assertTrue(row["smoothness_ok"])

    def test_case_metrics_ignores_distant_unrelated_defect(self):
        with tempfile.TemporaryDirectory() as td:
            case_dir = Path(td) / "case"
            case_dir.mkdir()
            Vr = np.array([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0]], float)
            Fr = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
            trimesh.Trimesh(vertices=Vr, faces=Fr, process=False).export(
                str(case_dir / "removed.ply"), file_type="ply")
            # Local clean patch (z=0.01) + unrelated distant defect 35 mm away
            Va = np.array([
                [0, 0, -1], [1, 0, -1], [0, 1, -1],
                [0.2, 0.2, 0.01], [0.3, 0.2, 0.01], [0.2, 0.3, 0.01],
                [35.0, 0.0, -25.0], [36.0, 0.0, -25.0], [35.0, 1.0, -25.0],
            ], float)
            Fa = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], np.int64)
            origin = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1], np.uint8)
            inferred = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1], np.uint8)
            face_origin = np.array([0, 1, 1], np.uint8)
            write_attrs_ply(case_dir / "after.ply", Va, Fa, origin, inferred, face_origin)
            rec = {"defects": [{
                "id": 0, "kind": "hole", "outcome": "repaired", "failed": False,
                "n_surfaces": 1, "span_mm": 8.0, "large": False, "surface_kind": "face",
                "repaired_smoothness_rms_mm": 0.01, "surrounding_face_rms_mm": 0.02,
                "surfaces": [{"rms_mm": 0.05, "n_ring_vertices": 8}],
            }]}
            (case_dir / "record.json").write_text(json.dumps(rec), encoding="utf-8")
            meta = {"case_id": "c_dist", "sherd": "s1", "kind": "hole_face",
                    "size_bucket": "medium", "target_diameter_mm": 8.0}
            row = vka.compute_case_metrics(case_dir, meta)
            self.assertEqual(row["n_patched_verts"], 3)
            self.assertEqual(row["n_inferred_edge_verts"], 0)
            self.assertLessEqual(row["median_abs_dev_mm"], 0.02)
            self.assertGreaterEqual(row["deepest_dip_mm"], -0.05)
            self.assertTrue(row["passed"])

    def test_seam_edge_extracts_worn_edge_below_40deg(self):
        with tempfile.TemporaryDirectory() as td:
            case_dir = Path(td) / "case"
            case_dir.mkdir()
            # Build a smooth rounded edge between n=[0,0,1] and n=[0,-1,0]
            # with 4 strips over 90 deg -> max fold per vertex is 22.5 deg (< 40 deg).
            xs = np.linspace(-5.0, 5.0, 6)
            r = 2.0
            angles = [math.radians(90.0 - 22.5 * k) for k in range(5)]
            Vr = []
            for x in xs:
                for ang in angles:
                    Vr.append([x, -r * math.cos(ang), r * math.sin(ang)])
            Vr = np.asarray(Vr, dtype=np.float64)
            nang = len(angles)
            Fr = []
            for i in range(len(xs) - 1):
                for j in range(nang - 1):
                    a = i * nang + j
                    b = i * nang + j + 1
                    c = (i + 1) * nang + j
                    d = (i + 1) * nang + j + 1
                    Fr.extend([[a, c, b], [b, c, d]])
            Fr = np.asarray(Fr, dtype=np.int64)
            # Confirm fallback fold>=40 returns 0 points
            fb_pts, fb_segs = vka._fallback_removed_edge(Vr, Fr)
            self.assertEqual(len(fb_pts), 0)
            self.assertEqual(len(fb_segs), 0)
            surfaces = [
                {"normal": [0.0, 0.0, 1.0], "rms_mm": 0.05, "n_ring_vertices": 10},
                {"normal": [0.0, -1.0, 0.0], "rms_mm": 0.05, "n_ring_vertices": 10},
            ]
            s_pts, s_segs = vka._seam_edge_from_removed_and_surfaces(Vr, Fr, surfaces)
            self.assertGreater(len(s_pts), 0)
            self.assertGreater(len(s_segs), 0)
            # Verify compute_case_metrics uses the seam polyline for edge_dist_median_mm
            trimesh.Trimesh(vertices=Vr, faces=Fr, process=False).export(
                str(case_dir / "removed.ply"), file_type="ply")
            mid_ang = math.radians(45.0)
            seam_y, seam_z = -r * math.cos(mid_ang), r * math.sin(mid_ang)
            Va = np.array([
                [0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0],
                [-2.0, seam_y, seam_z], [0.0, seam_y, seam_z], [2.0, seam_y, seam_z],
            ], float)
            Fa = np.array([[0, 1, 2], [3, 4, 5]], np.int64)
            origin = np.array([0, 0, 0, 1, 1, 1], np.uint8)
            inferred = np.array([0, 0, 0, 1, 1, 1], np.uint8)
            face_origin = np.array([0, 1], np.uint8)
            write_attrs_ply(case_dir / "after.ply", Va, Fa, origin, inferred, face_origin)
            rec = {"defects": [{
                "id": 0, "kind": "hole", "outcome": "repaired", "failed": False,
                "n_surfaces": 2, "span_mm": 10.0, "large": True, "surface_kind": "edge",
                "repaired_smoothness_rms_mm": 0.01, "surrounding_face_rms_mm": 0.02,
                "surfaces": surfaces,
            }]}
            (case_dir / "record.json").write_text(json.dumps(rec), encoding="utf-8")
            meta = {"case_id": "c_seam", "sherd": "s1", "kind": "hole_edge",
                    "size_bucket": "medium", "target_diameter_mm": 10.0,
                    "real_edge_points": [], "real_edge_segments": []}
            row = vka.compute_case_metrics(case_dir, meta)
            self.assertIsNotNone(row["edge_dist_median_mm"])
            self.assertLessEqual(row["edge_dist_median_mm"], 0.05)

    def test_known_answer_cli_small_sherds(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sherd_dir = td / "sherds"
            sherd_dir.mkdir()
            for name, (V, F) in (
                ("slab.ply", box_surface(60, 40, 8, 1.5)),
                ("worn_slab.ply", rounded_slab_coarse(1.5, 2)),
            ):
                trimesh.Trimesh(vertices=V, faces=F, process=False).export(
                    str(sherd_dir / name), file_type="ply")
            out_dir = td / "out"
            r = subprocess.run([
                sys.executable, str(SCRIPTS[0]),
                "--sherd-dir", str(sherd_dir), "--mm-per-unit", "1",
                "--out-dir", str(out_dir), "--max-sherds", "0", "--seed", "42",
            ], capture_output=True, text=True, cwd=str(REPO_ROOT))
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            csv_path = out_dir / "test1_results.csv"
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, vka.CSV_FIELDS)
                rows = list(reader)
            self.assertGreater(len(rows), 0)
            kinds = set(row["kind"] for row in rows)
            self.assertIn("hole_face", kinds)
            self.assertIn("hole_edge", kinds)
            self.assertIn("synthetic_stub", kinds)
            self.assertIn("synthetic_closed_patch", kinds)
            # Through-wall is feasible on the 60x40x8 slab(s).
            self.assertIn("hole_through_wall", kinds)
            # sharp and worn edge cuts both occur when a worn run is available
            edge_types = set()
            for row in rows:
                case_dir = out_dir / "cases" / row["case_id"]
                self.assertTrue((case_dir / "before.ply").is_file(), row["case_id"])
                self.assertTrue((case_dir / "after.ply").is_file(), row["case_id"])
                self.assertTrue((case_dir / "removed.ply").is_file(), row["case_id"])
                self.assertTrue((case_dir / "record.json").is_file(), row["case_id"])
                meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
                if row["kind"] == "hole_edge":
                    edge_types.add(meta.get("edge_type"))
                if row["kind"] in ("hole_edge", "hole_through_wall") and row["outcome"] == "repaired":
                    self.assertNotEqual(row["edge_dist_median_mm"], "")
            self.assertIn("sharp", edge_types)
            self.assertIn("worn", edge_types)
            # hole_face spans at least 3 distinct target diameters
            face_diams = set(round(float(row["target_diameter_mm"]), 3) for row in rows if row["kind"] == "hole_face")
            self.assertGreaterEqual(len(face_diams), 3)
            # summary grouped by (kind, size_bucket), never averaged across kinds
            summary = json.loads((out_dir / "test1_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["n_cases"], len(rows))
            self.assertIn("groups", summary)
            self.assertIn("cases", summary)
            for g in summary["groups"]:
                self.assertIn("kind", g)
                self.assertIn("size_bucket", g)
                self.assertIn("passed", g)
                self.assertIn("total", g)
                self.assertNotIn("mean", g)


class Test2PrepareEvaluate(unittest.TestCase):
    def _make_corpus_piece(self, root, mesh_V, mesh_F, cloud_xyz=None, normals=None,
                           pot="Pot_Test", piece="Pot_Test_Piece_01"):
        corpus = Path(root) / "corpus"
        (corpus / "Mesh" / pot).mkdir(parents=True, exist_ok=True)
        (corpus / "Point" / pot).mkdir(parents=True, exist_ok=True)
        (corpus / "Axes").mkdir(parents=True, exist_ok=True)
        export_obj(corpus / "Mesh" / pot / (piece + "_Mesh.obj"), mesh_V, mesh_F)
        if cloud_xyz is None:
            rng = np.random.default_rng(7)
            m = trimesh.Trimesh(vertices=mesh_V, faces=mesh_F, process=False)
            pts, fid = trimesh.sample.sample_surface(m, 2500, seed=7)
            cloud_xyz = np.asarray(pts, float)
            normals = np.asarray(m.face_normals[fid], float)
        write_ascii_pcd(corpus / "Point" / pot / (piece + "_Point.pcd"), cloud_xyz, normals)
        (corpus / "Axes" / (piece + "_Axis.xyz")).write_text("0 0 0 0 0 1\n", encoding="utf-8")
        return corpus, pot, piece

    def _slab_with_hole(self):
        V, F = box_surface(60, 40, 8, 2.0)
        cent = V[F].mean(axis=1)
        keep = np.linalg.norm(cent - np.array([0.0, 0.0, 4.0]), axis=1) > 3.0
        return V, F[keep]

    def test_prepare_refuses_metre_scale(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            V, F = self._slab_with_hole()
            corpus, pot, piece = self._make_corpus_piece(td, V * 0.001, F)
            work = td / "work"
            r = subprocess.run([
                sys.executable, str(SCRIPTS[1]), "prepare",
                "--corpus", str(corpus), "--pot", pot, "--piece", piece,
                "--work-dir", str(work),
            ], capture_output=True, text=True, cwd=str(REPO_ROOT))
            self.assertNotEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            rep = json.loads((work / (piece + "_gap_report.json")).read_text(encoding="utf-8"))
            self.assertEqual(rep["status"], "refused-units")
            self.assertFalse((work / "patched_corpus").exists())

    def test_prepare_fail_stop_on_failed_defect(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            V, F = self._slab_with_hole()
            # open hole + duplicate reversed face: non-manifold edge with a boundary loop
            F_bad = np.vstack([F, [F[0][0], F[0][2], F[0][1]]]).astype(np.int64)
            corpus, pot, piece = self._make_corpus_piece(td, V, F_bad)
            work = td / "work"
            r = subprocess.run([
                sys.executable, str(SCRIPTS[1]), "prepare",
                "--corpus", str(corpus), "--pot", pot, "--piece", piece,
                "--work-dir", str(work),
            ], capture_output=True, text=True, cwd=str(REPO_ROOT))
            self.assertEqual(r.returncode, 3, msg=r.stdout + r.stderr)
            rep = json.loads((work / (piece + "_gap_report.json")).read_text(encoding="utf-8"))
            self.assertEqual(rep["status"], "failed")
            self.assertGreater(rep["n_failed"], 0)
            self.assertFalse((work / "patched_corpus").exists())

    def test_prepare_preserves_cloud_and_samples_patch(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            V, F = self._slab_with_hole()
            corpus, pot, piece = self._make_corpus_piece(td, V, F)
            work = td / "work"
            before_md5 = {
                str(p): vps.md5_file(p) for p in sorted(corpus.rglob("*")) if p.is_file()
            }
            r = subprocess.run([
                sys.executable, str(SCRIPTS[1]), "prepare",
                "--corpus", str(corpus), "--pot", pot, "--piece", piece,
                "--work-dir", str(work),
            ], capture_output=True, text=True, cwd=str(REPO_ROOT))
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            rep = json.loads((work / (piece + "_gap_report.json")).read_text(encoding="utf-8"))
            self.assertEqual(rep["status"], "patched")
            self.assertGreaterEqual(rep["n_repaired"], 1)
            self.assertEqual(rep["n_failed"], 0)
            self.assertTrue((work / (piece + "_patched.ply")).is_file())
            self.assertTrue((work / "patched_corpus" / "Axes" / (piece + "_Axis.xyz")).is_file())
            self.assertTrue((work / "patched_corpus" / "Mesh" / pot / (piece + "_Mesh.obj")).is_file())
            pcd_out = work / "patched_corpus" / "Point" / pot / (piece + "_Point.pcd")
            self.assertTrue(pcd_out.is_file())
            header, data_lines = read_pcd_lines(pcd_out)
            htext = "\n".join(header)
            self.assertIn("FIELDS x y z normal_x normal_y normal_z", htext)
            self.assertIn("DATA ascii", htext)
            self.assertEqual(rep["point_counts"]["output"], len(data_lines))
            self.assertGreater(rep["point_counts"]["patched_sampled"], 0)
            # original corpus cloud preserved bit-for-bit as the leading lines
            orig_lines = Path(corpus / "Point" / pot / (piece + "_Point.pcd")).read_text(encoding="utf-8").splitlines()
            orig_data = [ln for ln in orig_lines if ln and not ln.startswith("#") and not ln.split()[0].isalpha()][:rep["point_counts"]["original"]]
            kept_n = rep["point_counts"]["kept_original"]
            self.assertEqual(data_lines[:kept_n], orig_data[:kept_n])
            # patch samples have unit normals
            for ln in data_lines[kept_n:]:
                vals = [float(x) for x in ln.split()]
                self.assertEqual(len(vals), 6)
                n = np.array(vals[3:6])
                self.assertAlmostEqual(float(np.linalg.norm(n)), 1.0, places=4)
            # corpus unchanged
            after_md5 = {
                str(p): vps.md5_file(p) for p in sorted(corpus.rglob("*")) if p.is_file()
            }
            self.assertEqual(before_md5, after_md5)
            self.assertEqual(rep["corpus_md5"], rep["corpus_md5_after"])

    def test_read_pcd_binary(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bin.pcd"
            header = "\n".join([
                "# .PCD v0.7",
                "VERSION 0.7",
                "FIELDS x y z normal_x normal_y normal_z",
                "SIZE 4 4 4 4 4 4",
                "TYPE F F F F F F",
                "COUNT 1 1 1 1 1 1",
                "WIDTH 2", "HEIGHT 1", "VIEWPOINT 0 0 0 1 0 0 0",
                "POINTS 2", "DATA binary",
            ]).encode("ascii") + b"\n"
            arr = np.array([[1.5, 2.5, 3.5, 0.0, 0.0, 1.0],
                            [-4.0, 5.0, 6.0, 1.0, 0.0, 0.0]], dtype="<f4")
            p.write_bytes(header + arr.tobytes())
            d = vps.read_pcd(p, keep_tokens=True)
            self.assertEqual(d["n_points"], 2)
            self.assertTrue(np.allclose(d["xyz"], arr[:, :3].astype(np.float64)))
            self.assertTrue(np.allclose(d["normals"], arr[:, 3:].astype(np.float64)))
            self.assertEqual(len(d["tokens"]), 2)
            self.assertIn("1.5", d["tokens"][0])

    def _evaluate_fixture(self, td, patched_build_extra=None, patched_ply_inferred=False):
        td = Path(td)
        xs = np.linspace(-20.0, 20.0, 21)
        ys = np.linspace(-20.0, 20.0, 21)
        X, Y = np.meshgrid(xs, ys)
        V = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
        ny = len(ys)
        F = []
        for iy in range(ny - 1):
            for ix in range(ny - 1):
                a = iy * ny + ix
                b = a + 1
                c = a + ny
                d = c + 1
                F.append([a, b, d])
                F.append([a, d, c])
        F = np.asarray(F, np.int64)
        inside = (np.abs(V[:, 0]) <= 4.0 + 1e-6) & (np.abs(V[:, 1]) <= 4.0 + 1e-6)
        origin = inside.astype(np.uint8)
        face_origin = np.all(inside[F], axis=1).astype(np.uint8)
        inferred = np.zeros(len(V), np.uint8)
        if patched_ply_inferred:
            # mark the line x in [-4, 4], y = 0 as an inferred edge
            inferred = ((np.abs(V[:, 1]) < 1e-6) & (np.abs(V[:, 0]) <= 4.0 + 1e-6) & (V[:, 2] == 0)).astype(np.uint8)
        orig_ply = td / "orig_mesh.ply"
        trimesh.Trimesh(vertices=V, faces=F, process=False).export(str(orig_ply), file_type="ply")
        patched_ply = td / "patched.ply"
        write_attrs_ply(patched_ply, V, F, origin, inferred, face_origin)
        orig_obj = export_obj(td / "orig.obj", V, F)
        gap_report = td / "gap_report.json"
        gap_report.write_text(json.dumps({"piece": "Pot_Test_Piece_01", "n_defects": 1, "n_repaired": 1, "defects": []}), encoding="utf-8")
        orig_paths = []
        for b in range(3):
            xs_gap = np.linspace(-4.0, 4.0, 17)
            pts = np.stack([xs_gap, np.full_like(xs_gap, 0.01 * b), np.zeros_like(xs_gap)], axis=1)
            pp = td / ("orig_bl0_%d.pcd" % (b + 1))
            write_ascii_pcd(pp, pts)
            orig_paths.append(pp)
        patched_paths = []
        for b in range(3):
            far = np.stack([np.linspace(-18.0, -8.0, 11), np.full(11, 0.01 * b), np.zeros(11)], axis=1)
            extra = []
            if patched_build_extra and b in patched_build_extra:
                extra = patched_build_extra[b]
            pts = np.vstack([far, np.asarray(extra, float).reshape((-1, 3))]) if len(extra) else far
            pp = td / ("patched_bl0_%d.pcd" % (b + 1))
            write_ascii_pcd(pp, pts)
            patched_paths.append(pp)
        out = td / "eval_out"
        args = [
            "evaluate", "--piece", "Pot_Test_Piece_01",
            "--orig-mesh", str(orig_obj), "--patched-ply", str(patched_ply),
            "--gap-report", str(gap_report),
            "--orig-bl0", str(orig_paths[0]), str(orig_paths[1]), str(orig_paths[2]),
            "--patched-bl0", str(patched_paths[0]), str(patched_paths[1]), str(patched_paths[2]),
            "--out-dir", str(out),
        ]
        r = subprocess.run([sys.executable, str(SCRIPTS[1])] + args,
                           capture_output=True, text=True, cwd=str(REPO_ROOT))
        ev = json.loads((out / "Pot_Test_Piece_01_eval.json").read_text(encoding="utf-8"))
        return r, ev, out

    def test_evaluate_passes_when_gap_gone_all_three(self):
        with tempfile.TemporaryDirectory() as td:
            r, ev, out = self._evaluate_fixture(td)
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            self.assertTrue(ev["passed"])
            self.assertTrue(ev["false_gap"]["present_all_orig"])
            self.assertTrue(ev["false_gap"]["absent_all_patched"])
            self.assertTrue(ev["new_rim"]["zero_all_patched"])
            self.assertIn("orig_spread", ev)
            self.assertGreater(ev["orig_spread_mm"], 0.0)
            self.assertLess(ev["orig_spread_mm"], 0.1)
            self.assertEqual(len(ev["false_gap"]["orig_builds"]), 3)
            self.assertEqual(len(ev["false_gap"]["patched_builds"]), 3)
            png = out / "Pot_Test_Piece_01_bl0_compare.png"
            self.assertTrue(png.is_file())
            self.assertGreaterEqual(png.stat().st_size, 10 * 1024)
            self.assertFalse(ev["inferred_edge"]["touches_real_break"])

    def test_evaluate_fails_when_gap_remains_in_one_build(self):
        with tempfile.TemporaryDirectory() as td:
            r, ev, _out = self._evaluate_fixture(
                td, patched_build_extra={1: [[0.0, 0.0, 0.0]]})
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            self.assertFalse(ev["passed"])
            self.assertTrue(ev["false_gap"]["patched_builds"][1]["present"])

    def test_evaluate_fails_when_new_rim_segment_appears(self):
        with tempfile.TemporaryDirectory() as td:
            r, ev, _out = self._evaluate_fixture(
                td, patched_build_extra={2: [[0.0, 4.2, 0.0]]})
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            self.assertFalse(ev["passed"])
            self.assertTrue(ev["new_rim"]["zero_all_patched"] is False)
            self.assertEqual(ev["new_rim"]["patched_builds"][2]["point_count"], 1)

    def test_evaluate_reports_inferred_edge_separately(self):
        with tempfile.TemporaryDirectory() as td:
            r, ev, _out = self._evaluate_fixture(td, patched_ply_inferred=True)
            self.assertTrue(ev["inferred_edge"]["touches_real_break"])
            self.assertGreater(ev["inferred_edge"]["n_inferred_edge_vertices"], 0)
            self.assertEqual(len(ev["inferred_edge"]["patched_builds"]), 3)
            # inferred-edge zone is excluded from the false-gap metric
            texts = json.dumps(ev)
            self.assertIn("never mixed into the edgeline score", texts)


class Test3ContactSheet(unittest.TestCase):
    def _write_case(self, root, case_id, kind, span, large, outcome="repaired"):
        d = Path(root) / "cases" / case_id
        d.mkdir(parents=True, exist_ok=True)
        V, F = sphere(4, 20.0)
        center = np.array([0.0, 0.0, 20.0])
        normal = np.array([0.0, 0.0, 1.0])
        if kind == "through-wall":
            center = np.array([20.0, 0.0, 0.0])
            normal = np.array([1.0, 0.0, 0.0])
        dist = np.linalg.norm(V - center[None, :], axis=1)
        origin = (dist <= 5.0).astype(np.uint8)
        face_origin = np.any(origin[F] == 1, axis=1).astype(np.uint8)
        inferred = np.zeros(len(V), np.uint8)
        sel = (origin == 1) & (np.abs(V[:, 0] - center[0]) < 1.8)
        inferred[sel] = 1
        # before: uncoloured scan mesh
        trimesh.Trimesh(vertices=V, faces=F, process=False).export(
            str(d / "before.ply"), file_type="ply")
        write_attrs_ply(d / "after.ply", V, F, origin, inferred, face_origin)
        meta = {
            "case_id": case_id, "sherd": "sphere", "kind": kind,
            "display_kind": kind, "span_mm": float(span), "large": bool(large),
            "outcome": outcome, "center_mm": center.tolist(),
            "normal": normal.tolist(),
        }
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return meta

    def test_contact_sheet_ordering_views_colours_and_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            test1 = td / "test1"
            self._write_case(test1, "face_small", "face", 6.0, False)
            self._write_case(test1, "edge_large", "edge", 20.0, True)
            self._write_case(test1, "edge_mid", "edge", 12.0, False)
            self._write_case(test1, "through_small", "through-wall", 10.0, False)
            out = td / "sheet"
            r = subprocess.run([
                sys.executable, str(SCRIPTS[2]),
                "--test1-dir", str(test1), "--out-dir", str(out),
            ], capture_output=True, text=True, cwd=str(REPO_ROOT))
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            sheet = out / "sheet_01_large.png"
            self.assertTrue(sheet.is_file())
            sz = sheet.stat().st_size
            self.assertGreaterEqual(sz, 10 * 1024)
            self.assertLess(sz, 8 * 1024 * 1024)
            # every PNG output meets the size bounds
            for png in out.rglob("*.png"):
                self.assertGreaterEqual(png.stat().st_size, 10 * 1024, str(png))
                self.assertLess(png.stat().st_size, 8 * 1024 * 1024, str(png))
            man = out / "manifest.csv"
            self.assertTrue(man.is_file())
            with man.open("r", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                fields = reader.fieldnames
                rows = list(reader)
            for col in ("case_id", "kind", "span_mm", "large", "outcome",
                        "n_views", "sheet_file", "panel_file"):
                self.assertIn(col, fields)
            order = [row["case_id"] for row in rows]
            self.assertEqual(order, ["edge_large", "edge_mid", "through_small", "face_small"])
            by_id = {row["case_id"]: row for row in rows}
            self.assertEqual(by_id["edge_large"]["large"], "True")
            self.assertEqual(int(by_id["edge_large"]["n_views"]), 2)
            self.assertEqual(int(by_id["through_small"]["n_views"]), 2)
            self.assertEqual(int(by_id["face_small"]["n_views"]), 1)
            for row in rows:
                self.assertTrue((out / row["panel_file"]).is_file())
                self.assertTrue((out / row["sheet_file"]).is_file())
                if row["case_id"] != "edge_large":
                    self.assertEqual(row["large"], "False")
            # edge/through-wall cases rendered 2 Before/After views (4 images), face 2
            for cid, nv in (("edge_large", 2), ("edge_mid", 2),
                            ("through_small", 2), ("face_small", 1)):
                for vi in range(nv):
                    pb = out / "before_after" / ("%s_view%d_before.png" % (cid, vi))
                    pa = out / "before_after" / ("%s_view%d_after.png" % (cid, vi))
                    self.assertTrue(pb.is_file(), str(pb))
                    self.assertTrue(pa.is_file(), str(pa))
                self.assertFalse((out / "before_after" / ("%s_view%d_before.png" % (cid, nv))).exists())
            idx = json.loads((out / "index.json").read_text(encoding="utf-8"))
            self.assertTrue(idx["large_first"])
            self.assertEqual(idx["n_cases"], 4)
            self.assertEqual(idx["ordering"], order)
            self.assertGreaterEqual(len(idx["sheets"]), 1)
            # orange patch colour on an after image (BGR ~ 35,130,235)
            img = cv2.imread(str(out / "before_after" / "face_small_view0_after.png"), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img)
            orange = ((img[:, :, 2] > 120) & (img[:, :, 1] > 55) &
                      (img[:, :, 0] < 110) & (img[:, :, 2] > img[:, :, 1] + 25))
            self.assertGreater(int(orange.sum()), 50)
            before = cv2.imread(str(out / "before_after" / "face_small_view0_before.png"), cv2.IMREAD_COLOR)
            orange_b = ((before[:, :, 2] > 120) & (before[:, :, 1] > 55) &
                        (before[:, :, 0] < 110) & (before[:, :, 2] > before[:, :, 1] + 25))
            self.assertEqual(int(orange_b.sum()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)