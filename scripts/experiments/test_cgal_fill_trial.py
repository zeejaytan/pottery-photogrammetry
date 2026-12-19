import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "cgal_fill_trial.py"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cgal_fill_trial as cft


def _run_script(args, env=None):
    return subprocess.run(
        [sys.executable, str(SCRIPT)] + [str(a) for a in args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(HERE),
    )


def _read_json(path):
    with open(str(path), "r", encoding="utf-8") as f:
        return json.load(f)


class CutSphereTests(unittest.TestCase):
    def test_cut_sphere_geometry(self):
        mesh, rim_indices, meta = cft.make_cut_sphere()
        V = np.asarray(mesh.vertices, dtype=np.float64)
        F = np.asarray(mesh.faces, dtype=np.int64)
        radii = np.linalg.norm(V, axis=1)
        self.assertLess(float(np.max(np.abs(radii - 40.0))), 1e-12)
        self.assertTrue(mesh.is_winding_consistent)
        loops = cft.find_boundary_loops(F)
        self.assertEqual(len(loops), 1)
        self.assertEqual(meta["boundary_loop_count"], 1)
        self.assertEqual(meta["rim_vertex_count"], len(rim_indices))
        self.assertGreater(len(rim_indices), 0)
        self.assertEqual(len(rim_indices), len(set(int(i) for i in rim_indices)))
        self.assertGreaterEqual(meta["hole_span_mm"], 5.0)
        self.assertLessEqual(meta["hole_span_mm"], 7.0)
        self.assertLess(meta["face_count"], meta["input_face_count"])
        self.assertGreater(meta["removed_face_count"], 0)

    def test_half_rim_bridge_polyline(self):
        mesh, rim_indices, meta = cft.make_cut_sphere()
        V = np.asarray(mesh.vertices, dtype=np.float64)
        rim = V[np.asarray(rim_indices, dtype=np.int64)]
        poly = cft.build_half_rim_bridge_polyline(rim)
        self.assertEqual(poly.shape[1], 3)
        self.assertGreaterEqual(len(poly), 4)
        self.assertTrue(np.all(np.isfinite(poly)))
        self.assertTrue(np.allclose(poly[0], rim[0]))
        n_half = len(rim) // 2 + 1
        self.assertTrue(np.allclose(poly[:n_half], rim[:n_half]))
        # Closed by implicit wrap-around; every cyclic edge has positive length.
        edges = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)
        self.assertGreater(float(edges.min()), 1e-9)
        # Non-degenerate: at least one pair of edges is not parallel.
        v1 = poly[1] - poly[0]
        v2 = poly[2] - poly[1]
        self.assertGreater(float(np.linalg.norm(np.cross(v1, v2))), 1e-9)
        self.assertFalse(np.allclose(poly[0], poly[-1]))

    def test_export_input_only_cli(self):
        with tempfile.TemporaryDirectory() as td:
            r = _run_script(["--out-dir", td, "--export-input-only"])
            self.assertEqual(r.returncode, 0, msg=r.stderr)
            path = Path(td) / "input_hole_sphere.ply"
            self.assertTrue(path.is_file())
            V, F = cft.load_mesh_arrays(path)
            self.assertEqual(len(V), 10235)
            self.assertEqual(len(F), 20452)
            # Every vertex must be referenced (unconnected vertices crash CGAL Polyhedron_3).
            self.assertEqual(len(np.unique(F.ravel())), len(V))
            radii = np.linalg.norm(V, axis=1)
            self.assertLess(float(np.max(np.abs(radii - 40.0))), 1e-9)
            self.assertEqual(len(cft.find_boundary_loops(F)), 1)


class RadialErrorTests(unittest.TestCase):
    def test_strictly_inside(self):
        m = cft.radial_error_metrics(np.array([[0.0, 0.0, 39.0], [0.0, 0.0, 38.0]]))
        self.assertAlmostEqual(m["max_abs_radial_error_mm"], 2.0)
        self.assertAlmostEqual(m["max_outward_mm"], -1.0)
        self.assertAlmostEqual(m["min_signed_radial_mm"], -2.0)
        self.assertFalse(m["any_outside_sphere"])

    def test_on_sphere(self):
        m = cft.radial_error_metrics(np.array([[0.0, 0.0, 40.0], [40.0, 0.0, 0.0]]))
        self.assertAlmostEqual(m["max_abs_radial_error_mm"], 0.0)
        self.assertAlmostEqual(m["max_outward_mm"], 0.0)
        self.assertAlmostEqual(m["min_signed_radial_mm"], 0.0)
        self.assertFalse(m["any_outside_sphere"])

    def test_protruding_outside(self):
        m = cft.radial_error_metrics(np.array([[0.0, 0.0, 41.0], [0.0, 0.0, 39.5]]))
        self.assertAlmostEqual(m["max_abs_radial_error_mm"], 1.0)
        self.assertAlmostEqual(m["max_outward_mm"], 1.0)
        self.assertAlmostEqual(m["min_signed_radial_mm"], -0.5)
        self.assertTrue(m["any_outside_sphere"])

    def test_tolerance_edge(self):
        m = cft.radial_error_metrics(np.array([[0.0, 0.0, 40.0 + 5e-7]]))
        self.assertFalse(m["any_outside_sphere"])
        m2 = cft.radial_error_metrics(np.array([[0.0, 0.0, 40.0 + 2e-6]]))
        self.assertTrue(m2["any_outside_sphere"])


class CgalFailureTests(unittest.TestCase):
    def test_missing_cgal_writes_results_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as td:
            blocker = Path(td) / "blocker"
            blocker.mkdir()
            (blocker / "sitecustomize.py").write_text(
                "import sys\n"
                "from importlib.abc import MetaPathFinder\n"
                "class _BlockCGAL(MetaPathFinder):\n"
                "    def find_spec(self, fullname, path=None, target=None):\n"
                "        if fullname == 'CGAL' or fullname.startswith('CGAL.'):\n"
                "            raise ModuleNotFoundError(\"No module named 'CGAL'\")\n"
                "        return None\n"
                "sys.meta_path.insert(0, _BlockCGAL())\n",
                encoding="utf-8",
            )
            out = Path(td) / "out"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(blocker)
            r = _run_script(["--out-dir", out], env=env)
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            jpath = out / "trial_results.json"
            self.assertTrue(jpath.is_file())
            res = _read_json(jpath)
            self.assertTrue((out / "input_hole_sphere.ply").is_file())
            self.assertIsInstance(res["available_symbols"], list)
            self.assertIn("sphere_meta", res)
            for name in (
                "triangulate_refine_and_fair_hole",
                "triangulate_hole_polyline",
                "refine",
                "fair",
            ):
                self.assertIn(name, res)
                entry = res[name]
                self.assertIs(entry["ran"], False)
                self.assertIsNone(entry["runtime_s"])
                self.assertIsInstance(entry["error_verbatim"], str)
                self.assertIn("No module named 'CGAL'", entry["error_verbatim"])

    def test_failing_cgal_import_runtime_error(self):
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td) / "fake"
            (fake_root / "CGAL").mkdir(parents=True)
            msg = "synthetic CGAL import failure (ticket 05 test)"
            (fake_root / "CGAL" / "__init__.py").write_text(
                "raise RuntimeError(%r)\n" % msg,
                encoding="utf-8",
            )
            out = Path(td) / "out"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(fake_root)
            r = _run_script(["--out-dir", out], env=env)
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            res = _read_json(out / "trial_results.json")
            self.assertIn(msg, res["import_error"] or "")
            self.assertIsInstance(res["available_symbols"], list)
            self.assertEqual(res["sphere_meta"]["rim_vertex_count"], 16)
            for name in (
                "triangulate_refine_and_fair_hole",
                "triangulate_hole_polyline",
                "refine",
                "fair",
            ):
                entry = res[name]
                self.assertIs(entry["ran"], False)
                self.assertIsNone(entry["runtime_s"])
                self.assertIsInstance(entry["error_verbatim"], str)
                self.assertIn(msg, entry["error_verbatim"])
                self.assertIn("RuntimeError: " + msg, entry["error_verbatim"])


class EvalExternalPlyTests(unittest.TestCase):
    def _make_input(self, out_dir):
        r = _run_script(["--out-dir", out_dir, "--export-input-only"])
        self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
        in_ply = Path(out_dir) / "input_hole_sphere.ply"
        V, F = cft.load_mesh_arrays(in_ply)
        return in_ply, V, F

    def test_eval_inside_patch(self):
        with tempfile.TemporaryDirectory() as td:
            in_ply, V, F = self._make_input(td)
            added = np.array([[0.0, 0.0, 39.0], [0.0, 0.0, 38.0], [0.0, 0.0, 39.5]])
            V_out = np.vstack([V, added])
            F_out = np.vstack([F, [[len(V), len(V) + 1, len(V) + 2]]])
            out_ply = Path(td) / "inside.ply"
            cft.write_ply(out_ply, V_out, F_out)
            json_path = Path(td) / "inside.json"
            before_bytes = in_ply.read_bytes()
            r = _run_script([
                "--eval-external-ply", in_ply, out_ply,
                "--out-json", json_path,
            ])
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            self.assertEqual(in_ply.read_bytes(), before_bytes)
            res = _read_json(json_path)
            self.assertEqual(res["delta_vertices"], 3)
            self.assertEqual(res["delta_faces"], 1)
            self.assertAlmostEqual(res["max_abs_radial_error_mm"], 2.0, places=9)
            self.assertAlmostEqual(res["max_outward_mm"], -0.5, places=9)
            self.assertAlmostEqual(res["min_signed_radial_mm"], -2.0, places=9)
            self.assertIs(res["any_outside_sphere"], False)
            self.assertIs(res["orig_vertices_unchanged"], True)
            self.assertLess(res["orig_max_move_mm"], 1e-12)
            self.assertTrue(res["input_ply_unchanged"])

    def test_eval_outside_patch(self):
        with tempfile.TemporaryDirectory() as td:
            in_ply, V, F = self._make_input(td)
            added = np.array([[0.0, 0.0, 41.0], [0.0, 0.0, 40.5], [0.0, 0.0, 39.5]])
            V_out = np.vstack([V, added])
            F_out = np.vstack([F, [[len(V), len(V) + 1, len(V) + 2]]])
            out_ply = Path(td) / "outside.ply"
            cft.write_ply(out_ply, V_out, F_out)
            json_path = Path(td) / "outside.json"
            before_bytes = in_ply.read_bytes()
            r = _run_script([
                "--eval-external-ply", in_ply, out_ply,
                "--out-json", json_path,
            ])
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            self.assertEqual(in_ply.read_bytes(), before_bytes)
            res = _read_json(json_path)
            self.assertEqual(res["delta_vertices"], 3)
            self.assertEqual(res["delta_faces"], 1)
            self.assertAlmostEqual(res["max_abs_radial_error_mm"], 1.0, places=9)
            self.assertAlmostEqual(res["max_outward_mm"], 1.0, places=9)
            self.assertAlmostEqual(res["min_signed_radial_mm"], -0.5, places=9)
            self.assertIs(res["any_outside_sphere"], True)
            self.assertIs(res["orig_vertices_unchanged"], True)
            self.assertLess(res["orig_max_move_mm"], 1e-12)
            self.assertTrue(res["input_ply_unchanged"])

    def test_reordered_external_output_falls_back(self):
        # Graceful fallback: output vertices are reversed plus one outside vertex.
        V_in = np.array([[0.0, 0.0, 40.0], [40.0, 0.0, 0.0], [0.0, 40.0, 0.0]])
        F_in = np.array([[0, 1, 2]])
        V_out = np.array([[0.0, 40.0, 0.0], [40.0, 0.0, 0.0], [0.0, 0.0, 40.0], [0.0, 0.0, 41.0]])
        F_out = np.array([[0, 1, 2], [0, 1, 3]])
        res = cft.evaluate_arrays(V_in, F_in, V_out, F_out)
        self.assertFalse(res["orig_vertices_unchanged"])
        self.assertIsNotNone(res["orig_max_move_mm"])
        self.assertGreater(res["orig_max_move_mm"], 1.0)
        self.assertAlmostEqual(res["max_outward_mm"], 1.0, places=9)
        self.assertIs(res["any_outside_sphere"], True)
        self.assertEqual(res["delta_vertices"], 1)
        self.assertEqual(res["delta_faces"], 1)


if __name__ == "__main__":
    unittest.main()
