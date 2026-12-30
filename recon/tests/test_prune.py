"""Tests for recon.prune (Hard Rule 3 guarded cleanup) and textured fetch."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from recon import fetch, prune


def _populate_run(runs_dir: Path, run_id: str, *, include_textured: bool = True) -> Path:
    run = runs_dir / run_id
    (run / "out" / "records").mkdir(parents=True)
    (run / "out" / "renders").mkdir(parents=True)
    (run / "logs").mkdir(parents=True)
    (run / "keep").mkdir(parents=True)
    (run / "scripts").mkdir(parents=True)
    (run / "run.json").write_text('{"runid":"' + run_id + '"}\n', encoding="utf-8")
    (run / "out" / "run_summary.json").write_text(
        json.dumps({"schema_version": "1.0", "run_id": run_id, "capture": "17062026/D04", "overall_status": "WARN"}),
        encoding="utf-8",
    )
    (run / "out" / "qa_manifest.json").write_text(
        json.dumps({"schema_version": "1.0", "run_id": run_id, "overall_badge": "WARN", "sherds": []}),
        encoding="utf-8",
    )
    # Keepers
    (run / "work" / "patched").mkdir(parents=True)
    (run / "work" / "patched" / "sherd_01_comp000_patched.ply").write_bytes(b"ply-data")
    (run / "work" / "patched" / "sherd_01_comp000_patched.scale.json").write_text('{"units":"millimetres"}', encoding="utf-8")
    (run / "work" / "split_sherds_mm").mkdir(parents=True)
    (run / "work" / "split_sherds_mm" / "sherd_01_comp000.ply").write_bytes(b"split")
    (run / "work" / "mesh_mm").mkdir(parents=True)
    (run / "work" / "mesh_mm" / "scene_refined_mesh_mm.ply").write_bytes(b"mesh")
    (run / "work" / "dense" / "sparse").mkdir(parents=True)
    (run / "work" / "dense" / "sparse" / "cameras.bin").write_bytes(b"cam")
    (run / "work" / "dense" / "scene_refined_mesh.ply").write_bytes(b"refined")
    if include_textured:
        td = run / "work" / "textured_sherds"
        td.mkdir(parents=True)
        (td / "sherd_01_comp000_patched.obj").write_text("v 0 0 0\n", encoding="utf-8")
        (td / "sherd_01_comp000_patched.mtl").write_text("newmtl m\nmap_Kd atlas_00.jpg\n", encoding="utf-8")
        (td / "atlas_00.jpg").write_bytes(b"\xff\xd8\xff")
    # Disposables
    (run / "work" / "dense" / "images").mkdir(parents=True)
    (run / "work" / "dense" / "images" / "a.jpg").write_bytes(b"1" * 1000)
    (run / "work" / "dense" / "masks" / "openmvs").mkdir(parents=True)
    (run / "work" / "dense" / "masks" / "openmvs" / "a.mask.png").write_bytes(b"m" * 200)
    (run / "work" / "masks").mkdir(parents=True)
    (run / "work" / "masks" / "m.png").write_bytes(b"m" * 100)
    (run / "work" / "texture_cpu_work").mkdir(parents=True)
    (run / "work" / "texture_cpu_work" / "cameras.mvs").write_bytes(b"c" * 300)
    (run / "work" / "texture_mm_final").mkdir(parents=True)
    (run / "work" / "texture_mm_final" / "refined_textured_source.obj").write_bytes(b"o" * 500)
    (run / "work" / "texture_mm_final" / "refined_textured_mm.obj").write_bytes(b"k" * 400)
    (run / "work" / "database.db").write_bytes(b"d" * 600)
    (run / "work" / "dense" / "scene_dense.ply").write_bytes(b"p" * 700)
    (run / "work" / "dense" / "scene_dense_mesh.ply").write_bytes(b"q" * 250)
    (run / "work" / "dense" / "leftover.dmap").write_bytes(b"z" * 150)
    return run


def _local_bash_runner(script: str) -> subprocess.CompletedProcess[bytes]:
    # Extract python payload directly so tests run identically on Windows without bash.
    marker = "<<'PY'\n"
    idx = script.index(marker)
    py_code = script[idx + len(marker) :].rsplit("\nPY", 1)[0]
    header_line = script.splitlines()[3]
    import shlex
    parts = shlex.split(header_line)
    # ['python3', '-', run_id, runs_dir, index_path, apply, force, keep_dense, local_accepted]
    args = parts[2:9]
    return subprocess.run(
        [sys.executable, "-c", py_code, *args],
        capture_output=True,
        timeout=30,
    )


class PruneTests(unittest.TestCase):
    def test_dry_run_default_never_deletes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            res = prune.prune_run(
                rid, apply=False, runner=_local_bash_runner,
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertTrue(res["ok"], res)
            self.assertFalse(res["applied"])
            self.assertFalse(res["signoff_ok"])
            self.assertGreater(res["reclaimable_bytes"], 3000)
            self.assertTrue((run / "work" / "dense" / "images" / "a.jpg").is_file())
            self.assertFalse((run / "out" / "records" / "prune_index.json").exists())
            text = prune.format_prune_report(res)
            self.assertIn("DRY-RUN", text)
            self.assertIn("reclaimable:", text)

    def test_apply_refuses_without_signoff(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            res = prune.prune_run(
                rid, apply=True, runner=_local_bash_runner,
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["returncode"], 10)
            self.assertTrue((run / "work" / "database.db").is_file())

    def test_apply_with_local_accept_writes_index_and_preserves_keepers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            art = root / "artifacts" / rid
            art.mkdir(parents=True)
            (art / "qa_review.json").write_text(json.dumps({"run_id": rid, "verdict": "accept"}), encoding="utf-8")
            res = prune.prune_run(
                rid, apply=True, runner=_local_bash_runner,
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["applied"])
            self.assertTrue((run / "out" / "records" / "prune_index.json").is_file())
            idx = json.loads((run / "out" / "records" / "prune_index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx["run_id"], rid)
            # Disposables gone
            for rel in ("work/dense/images", "work/dense/masks", "work/masks", "work/texture_cpu_work",
                        "work/texture_mm_final/refined_textured_source.obj", "work/database.db",
                        "work/dense/scene_dense.ply", "work/dense/scene_dense_mesh.ply",
                        "work/dense/leftover.dmap"):
                self.assertFalse((run / rel).exists(), rel)
            # Keepers preserved
            for rel in ("out/run_summary.json", "out/qa_manifest.json",
                        "work/patched/sherd_01_comp000_patched.ply",
                        "work/textured_sherds/sherd_01_comp000_patched.obj",
                        "work/textured_sherds/atlas_00.jpg",
                        "work/split_sherds_mm/sherd_01_comp000.ply",
                        "work/mesh_mm/scene_refined_mesh_mm.ply",
                        "work/dense/sparse/cameras.bin",
                        "work/dense/scene_refined_mesh.ply",
                        "work/texture_mm_final/refined_textured_mm.obj"):
                self.assertTrue((run / rel).exists(), rel)

    def test_apply_keep_dense_and_missing_keeper_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            # Delete a required scale sidecar -> apply must refuse (rc 12) even with --force.
            (run / "work" / "patched" / "sherd_01_comp000_patched.scale.json").unlink()
            res = prune.prune_run(
                rid, apply=True, force=True, keep_dense=True, runner=_local_bash_runner,
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["returncode"], 12)
            self.assertTrue((run / "work" / "database.db").is_file())
            # Restore sidecar -> keep_dense keeps scene_dense.ply.
            (run / "work" / "patched" / "sherd_01_comp000_patched.scale.json").write_text('{"units":"mm"}', encoding="utf-8")
            res2 = prune.prune_run(
                rid, apply=True, force=True, keep_dense=True, runner=_local_bash_runner,
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertTrue(res2["ok"], res2)
            self.assertTrue((run / "work" / "dense" / "scene_dense.ply").is_file())
            self.assertFalse((run / "work" / "database.db").exists())

    def test_fetch_script_includes_textured_sherds(self):
        script = fetch.build_fetch_script("20261227-0126_02f3909_default")
        self.assertIn("work/textured_sherds", script)
        self.assertIn("*.obj|*.mtl|*.jpg|*.png|*.scale.json", script)


if __name__ == "__main__":
    unittest.main()
