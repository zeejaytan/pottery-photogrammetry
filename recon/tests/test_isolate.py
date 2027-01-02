"""Unit tests for recon.isolate (trimmed Umeyama, wing detector, offline plan/CLI)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from recon import isolate

REPO_ROOT = Path(__file__).resolve().parents[2]


class IsolateTests(unittest.TestCase):
    def test_trimmed_umeyama_recovers_exact_transform_despite_outliers(self):
        rng = np.random.default_rng(7)
        src = rng.normal(0.0, 2.0, size=(150, 3))
        # Known proper rotation + scale + translation
        angle = 0.65
        R_true = np.array([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        s_true = 435.0
        t_true = np.array([12.0, -34.0, 56.0], dtype=np.float64)
        dst = s_true * (src @ R_true.T) + t_true
        # Corrupt 10 cameras with massive 500 mm outliers
        dst[:10] += rng.normal(0.0, 500.0, size=(10, 3))

        res = isolate.trimmed_umeyama_similarity(src, dst)
        self.assertGreater(res["raw_rms_mm"], 100.0)
        self.assertLess(res["trimmed_rms_mm"], 1e-6)
        self.assertAlmostEqual(res["s"], s_true, places=5)
        self.assertLess(np.max(np.abs(np.asarray(res["R"]) - R_true)), 1e-6)
        self.assertLess(np.max(np.abs(np.asarray(res["t"]) - t_true)), 1e-4)
        self.assertGreaterEqual(res["n_inliers"], 135)
        self.assertLess(res["baseline_scale_iqr_pct"], 1e-4)

    def test_detect_suspected_wing_mismatch_flags_winged_and_ignores_clean_or_fallback(self):
        # Classic winged failure (like original D04 sherd_02)
        flagged, why = isolate.detect_suspected_wing_mismatch(
            {"watertight": False, "non_manifold_edges": 194, "boundary_edges": 194},
            {"n_failed": 2, "n_rolled_back": 2},
        )
        self.assertTrue(flagged)
        self.assertIn("non_manifold_edges=194", why)

        # Clean watertight sherd
        ok_flag, ok_why = isolate.detect_suspected_wing_mismatch(
            {"watertight": True, "non_manifold_edges": 0, "boundary_edges": 0},
            {"n_failed": 0, "n_rolled_back": 0},
        )
        self.assertFalse(ok_flag)
        self.assertIsNone(ok_why)

        # Watertight fallback sherd (like D04 sherd_03)
        fb_flag, _ = isolate.detect_suspected_wing_mismatch(
            {"watertight": True, "non_manifold_edges": 0, "boundary_edges": 0},
            {"n_failed": 0, "n_rolled_back": 0, "n_fallback": 1},
        )
        self.assertFalse(fb_flag)

        # Small open defect below wing threshold
        sm_flag, _ = isolate.detect_suspected_wing_mismatch(
            {"watertight": False, "non_manifold_edges": 0, "boundary_edges": 12},
            {"n_failed": 0, "n_rolled_back": 0},
        )
        self.assertFalse(sm_flag)

        # Single clean interior open hole (like D01 sherd_01: 0 non-manifold edges, 51 boundary edges)
        hole_flag, _ = isolate.detect_suspected_wing_mismatch(
            {"watertight": False, "non_manifold_edges": 0, "boundary_edges": 51},
            {"n_failed": 0, "n_rolled_back": 0},
        )
        self.assertFalse(hole_flag)

        # Sherd that was watertight BEFORE patching (like D01 sherd_09 rollback bug)
        wt_before_flag, _ = isolate.detect_suspected_wing_mismatch(
            {"watertight": False, "non_manifold_edges": 20, "boundary_edges": 0},
            {"n_failed": 2, "n_rolled_back": 2},
            before_stats={"watertight": True},
        )
        self.assertFalse(wt_before_flag)

        # Genuine winged sherd (open before AND non-manifold/rolled-back after)
        wing_flag, wing_why = isolate.detect_suspected_wing_mismatch(
            {"watertight": False, "non_manifold_edges": 25, "boundary_edges": 40},
            {"n_failed": 1, "n_rolled_back": 1},
            before_stats={"watertight": False},
        )
        self.assertTrue(wing_flag)
        self.assertIn("non_manifold_edges=25", wing_why)

    def test_build_isolate_plan_dry_run_valid_bash_and_zero_ssh(self):
        plan = isolate.build_isolate_plan(
            "20261227-0126_02f3909_default",
            "sherd_02",
            exclude_frames=["DSC_7116.JPG", "DSC_7134.JPG"],
            rotated_frames=["DSC_7108.JPG", "DSC_7109.JPG"],
            swap_into_parent=True,
            partition="auto",
        )
        self.assertIn("new_run.sh", plan.new_run_command)
        self.assertIn("COLMAP_TOOLS", plan.stage_a_script)
        self.assertIn("sfm-4.2.1", plan.stage_a_script)
        self.assertIn("--swap-into-parent", plan.stage_b_script)
        self.assertIn("DSC_7116.JPG,DSC_7134.JPG", plan.stage_a_script)
        self.assertEqual(plan.partition, "gpu-a100-mig")

        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        bash = str(git_bash) if git_bash.is_file() else shutil.which("bash")
        if bash and Path(bash).exists():
            with tempfile.TemporaryDirectory() as td:
                for idx, body in enumerate((plan.stage_a_script, plan.stage_b_script)):
                    sp = Path(td) / f"stage_{idx}.sbatch"
                    sp.write_bytes(body.replace("\r\n", "\n").encode("utf-8"))
                    proc = subprocess.run([bash, "-n", sp.as_posix()], capture_output=True, text=True)
                    self.assertEqual(proc.returncode, 0, proc.stderr)

        proc = subprocess.run(
            [sys.executable, "-m", "recon", "isolate", "20261227-0126_02f3909_default", "sherd_02", "--dry-run", "--json"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertTrue(doc["dry_run"])
        self.assertEqual(doc["sherd_id"], "sherd_02")
        self.assertEqual(doc["parent_run_id"], "20261227-0126_02f3909_default")


if __name__ == "__main__":
    unittest.main()
