"""Tests for recon.prune (Hard Rule 3 guarded cleanup) and textured fetch."""

from __future__ import annotations

import base64
import io
import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from recon import fetch, prune

# Minimal valid 1x1 RGB JPEG fallback if Pillow is absent in the test environment.
_TINY_JPEG_BYTES = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwg"
    "JC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIy"
    "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAABAAEDASIAAhEBAxEB/8QAFQAB"
    "AQAAAAAAAAAAAAAAAAAAAAf/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAA"
    "AAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCdABmX/9k="
)


def _valid_jpeg_bytes() -> bytes:
    try:
        from PIL import Image  # type: ignore

        buf = io.BytesIO()
        Image.new("RGB", (2, 2), (160, 120, 95)).save(buf, format="JPEG", quality=95)
        return buf.getvalue()
    except ImportError:
        return _TINY_JPEG_BYTES


def _write_slurm_stub(bin_dir: Path, name: str, stdout: str = "", stderr: str = "", rc: int = 0) -> Path:
    """Create a cross-platform stub executable for squeue or sacct."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        py_path = bin_dir / f"_{name}_stub.py"
        py_path.write_text(
            "import sys\n"
            f"sys.stdout.write({stdout!r})\n"
            f"sys.stderr.write({stderr!r})\n"
            f"sys.exit({rc})\n",
            encoding="utf-8",
        )
        cmd_path = bin_dir / f"{name}.cmd"
        cmd_path.write_text(f'@echo off\n"{sys.executable}" "{py_path}" %*\n', encoding="utf-8")
        return cmd_path
    sh_path = bin_dir / name
    sh_path.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.stdout.write({stdout!r})\n"
        f"sys.stderr.write({stderr!r})\n"
        f"sys.exit({rc})\n",
        encoding="utf-8",
    )
    sh_path.chmod(sh_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return sh_path


def _make_stub_runner(path_dir: Path | None):
    def _runner(script: str) -> subprocess.CompletedProcess[bytes]:
        marker = "<<'PY'\n"
        idx = script.index(marker)
        py_code = script[idx + len(marker) :].rsplit("\nPY", 1)[0]
        header_line = script.splitlines()[3]
        parts = shlex.split(header_line)
        # ['python3', '-', run_id, runs_dir, index_path, apply, force, keep_dense, local_accepted, allow_untextured]
        args = parts[2:10]
        env = os.environ.copy()
        if path_dir is not None:
            env["PATH"] = str(path_dir)
        return subprocess.run(
            [sys.executable, "-c", py_code, *args],
            capture_output=True,
            env=env,
            timeout=30,
        )

    return _runner


def _populate_run(runs_dir: Path, run_id: str, *, include_textured: bool = True) -> Path:
    run = runs_dir / run_id
    (run / "out" / "records").mkdir(parents=True)
    (run / "out" / "renders").mkdir(parents=True)
    (run / "logs").mkdir(parents=True)
    (run / "keep").mkdir(parents=True)
    (run / "scripts").mkdir(parents=True)
    (run / "run.json").write_text('{"runid":"' + run_id + '"}\n', encoding="utf-8")
    (run / "out" / "records" / "recon_jobs.tsv").write_text("post\t999001\n", encoding="utf-8")
    (run / "out" / "run_summary.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "run_id": run_id,
            "capture": "17062026/D04",
            "overall_status": "WARN",
            "stages": {"post": {"job_id": "999001", "state": "COMPLETED"}},
        }),
        encoding="utf-8",
    )
    (run / "out" / "qa_manifest.json").write_text(
        json.dumps({"schema_version": "1.0", "run_id": run_id, "overall_badge": "WARN", "sherds": []}),
        encoding="utf-8",
    )
    # Keepers
    (run / "work" / "patched").mkdir(parents=True)
    (run / "work" / "patched" / "sherd_01_comp000_patched.ply").write_bytes(
        b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0 0 0\n"
    )
    (run / "work" / "patched" / "sherd_01_comp000_patched.scale.json").write_text(
        '{"units":"millimetres"}', encoding="utf-8"
    )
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
        (td / "sherd_01_comp000_patched.obj").write_text(
            "mtllib sherd_01_comp000_patched.mtl\n"
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vt 0 0\nvt 1 0\nvt 0 1\n"
            "usemtl m\nf 1/1 2/2 3/3\n",
            encoding="utf-8",
        )
        (td / "sherd_01_comp000_patched.mtl").write_text(
            "newmtl m\nmap_Kd atlas_00.jpg\n", encoding="utf-8"
        )
        (td / "atlas_00.jpg").write_bytes(_valid_jpeg_bytes())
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


def _make_clean_bins(root: Path) -> Path:
    bdir = root / "bins_clean"
    _write_slurm_stub(bdir, "squeue", stdout="", rc=0)
    _write_slurm_stub(bdir, "sacct", stdout="999001|COMPLETED\n", rc=0)
    return bdir


class PruneTests(unittest.TestCase):
    def test_dry_run_default_never_deletes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            bdir = _make_clean_bins(root)
            res = prune.prune_run(
                rid, apply=False, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertTrue(res["ok"], res)
            self.assertFalse(res["applied"])
            self.assertFalse(res["signoff_ok"])
            self.assertEqual(res["slurm_check_errors"], [])
            self.assertEqual(res["active_jobs"], [])
            self.assertEqual(res["keeper_errors"], [])
            self.assertEqual(
                res["verified_deliverables"],
                {"patched_plys": 1, "textured_objs": 1, "textured_mtls": 1, "textured_atlases": 1},
            )
            self.assertGreater(res["reclaimable_bytes"], 3000)
            self.assertTrue((run / "work" / "dense" / "images" / "a.jpg").is_file())
            self.assertFalse((run / "out" / "records" / "prune_index.json").exists())
            text = prune.format_prune_report(res)
            self.assertIn("DRY-RUN", text)
            self.assertIn("reclaimable:", text)
            self.assertIn("verified deliverables:", text)

    def test_apply_refuses_without_signoff(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            bdir = _make_clean_bins(root)
            res = prune.prune_run(
                rid, apply=True, runner=_make_stub_runner(bdir),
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
            bdir = _make_clean_bins(root)
            art = root / "artifacts" / rid
            art.mkdir(parents=True)
            (art / "qa_review.json").write_text(json.dumps({"run_id": rid, "verdict": "accept"}), encoding="utf-8")
            res = prune.prune_run(
                rid, apply=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["applied"])
            self.assertTrue((run / "out" / "records" / "prune_index.json").is_file())
            idx = json.loads((run / "out" / "records" / "prune_index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx["run_id"], rid)
            self.assertEqual(idx["verified_deliverables"]["textured_atlases"], 1)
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

    def test_apply_keep_dense_preserves_dense_and_dmaps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            bdir = _make_clean_bins(root)
            # Delete a required scale sidecar -> apply must refuse (rc 12) even with --force.
            (run / "work" / "patched" / "sherd_01_comp000_patched.scale.json").unlink()
            res = prune.prune_run(
                rid, apply=True, force=True, keep_dense=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["returncode"], 12)
            self.assertTrue((run / "work" / "database.db").is_file())
            # Restore sidecar -> keep_dense keeps scene_dense.ply, scene_dense_mesh.ply, and *.dmap.
            (run / "work" / "patched" / "sherd_01_comp000_patched.scale.json").write_text('{"units":"mm"}', encoding="utf-8")
            res2 = prune.prune_run(
                rid, apply=True, force=True, keep_dense=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertTrue(res2["ok"], res2)
            self.assertTrue((run / "work" / "dense" / "scene_dense.ply").is_file())
            self.assertTrue((run / "work" / "dense" / "scene_dense_mesh.ply").is_file())
            self.assertTrue((run / "work" / "dense" / "leftover.dmap").is_file())
            kept_rels = {k["rel_path"] for k in res2["keepers"]}
            self.assertIn("work/dense/leftover.dmap", kept_rels)
            self.assertIn("work/dense/scene_dense.ply", kept_rels)
            self.assertIn("work/dense/scene_dense_mesh.ply", kept_rels)
            self.assertFalse((run / "work" / "database.db").exists())

    def test_slurm_squeue_failure_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            bdir = root / "bins_sq_fail"
            _write_slurm_stub(bdir, "squeue", stderr="slurmctld unreachable", rc=1)
            _write_slurm_stub(bdir, "sacct", stdout="999001|COMPLETED\n", rc=0)
            res = prune.prune_run(
                rid, apply=True, force=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["returncode"], 11)
            self.assertTrue(any("squeue failed" in e for e in res["slurm_check_errors"]))
            self.assertIn("slurm check errors:", prune.format_prune_report(res))
            self.assertTrue((run / "work" / "database.db").is_file())

    def test_slurm_squeue_missing_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            empty_bin = root / "empty_bin"
            empty_bin.mkdir()
            res = prune.prune_run(
                rid, apply=True, force=True, runner=_make_stub_runner(empty_bin),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["returncode"], 11)
            self.assertTrue(any("squeue not found" in e for e in res["slurm_check_errors"]))
            self.assertTrue((run / "work" / "database.db").is_file())

    def test_slurm_squeue_active_job_refuses(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            bdir = root / "bins_sq_active"
            _write_slurm_stub(bdir, "squeue", stdout="999001 RUNNING recon-post /tmp\n", rc=0)
            _write_slurm_stub(bdir, "sacct", stdout="999001|COMPLETED\n", rc=0)
            res = prune.prune_run(
                rid, apply=True, force=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["returncode"], 11)
            self.assertTrue(any("999001" in j for j in res["active_jobs"]))
            self.assertTrue((run / "work" / "database.db").is_file())

    def test_slurm_sacct_failure_and_running_refuse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid)
            bdir_fail = root / "bins_sacct_fail"
            _write_slurm_stub(bdir_fail, "squeue", stdout="", rc=0)
            _write_slurm_stub(bdir_fail, "sacct", stderr="slurmdbd down", rc=1)
            res = prune.prune_run(
                rid, apply=True, force=True, runner=_make_stub_runner(bdir_fail),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["returncode"], 11)
            self.assertTrue(any("sacct failed" in e for e in res["slurm_check_errors"]))
            self.assertTrue((run / "work" / "database.db").is_file())

            bdir_run = root / "bins_sacct_run"
            _write_slurm_stub(bdir_run, "squeue", stdout="", rc=0)
            _write_slurm_stub(bdir_run, "sacct", stdout="999001|RUNNING\n", rc=0)
            res2 = prune.prune_run(
                rid, apply=True, force=True, runner=_make_stub_runner(bdir_run),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res2["ok"])
            self.assertEqual(res2["returncode"], 11)
            self.assertTrue(any("RUNNING" in j for j in res2["active_jobs"]))
            self.assertTrue((run / "work" / "database.db").is_file())

    def test_missing_textured_sherds_refused_unless_allow_untextured(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            rid = "20261227-0126_02f3909_default"
            run = _populate_run(runs_dir, rid, include_textured=False)
            bdir = _make_clean_bins(root)
            res = prune.prune_run(
                rid, apply=True, force=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["returncode"], 12)
            self.assertTrue(any("textured_sherds" in e for e in res["keeper_errors"]))
            self.assertTrue((run / "work" / "database.db").is_file())

            res2 = prune.prune_run(
                rid, apply=True, force=True, allow_untextured=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertTrue(res2["ok"], res2)
            self.assertTrue(res2["applied"])
            self.assertFalse((run / "work" / "database.db").exists())

    def test_corrupt_atlas_and_broken_obj_and_missing_sherd_obj_refuse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            bdir = _make_clean_bins(root)

            # 1) Corrupt/truncated atlas
            rid1 = "20261227-0126_02f3909_corrupt"
            run1 = _populate_run(runs_dir, rid1)
            (run1 / "work" / "textured_sherds" / "atlas_00.jpg").write_bytes(b"\xff\xd8\xff\xe0bad-truncated")
            res1 = prune.prune_run(
                rid1, apply=True, force=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res1["ok"])
            self.assertEqual(res1["returncode"], 12)
            self.assertTrue(any("atlas_00.jpg" in e for e in res1["keeper_errors"]))

            # 2) Broken OBJ (missing mtllib and f)
            rid2 = "20261227-0126_02f3909_badobj"
            run2 = _populate_run(runs_dir, rid2)
            (run2 / "work" / "textured_sherds" / "sherd_01_comp000_patched.obj").write_text(
                "v 0 0 0\nvt 0 0\n", encoding="utf-8"
            )
            res2 = prune.prune_run(
                rid2, apply=True, force=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res2["ok"])
            self.assertEqual(res2["returncode"], 12)
            self.assertTrue(any("missing faces" in e for e in res2["keeper_errors"]))
            self.assertTrue(any("missing mtllib" in e for e in res2["keeper_errors"]))

            # 3) Missing textured OBJ for a patched sherd stem
            rid3 = "20261227-0126_02f3909_missobj"
            run3 = _populate_run(runs_dir, rid3)
            (run3 / "work" / "patched" / "sherd_02_comp001_patched.ply").write_bytes(
                b"ply\nformat ascii 1.0\nend_header\n"
            )
            (run3 / "work" / "patched" / "sherd_02_comp001_patched.scale.json").write_text(
                '{"units":"mm"}', encoding="utf-8"
            )
            res3 = prune.prune_run(
                rid3, apply=True, force=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res3["ok"])
            self.assertEqual(res3["returncode"], 12)
            self.assertTrue(any("missing textured OBJ for sherd_02_comp001_patched" in e for e in res3["keeper_errors"]))

    def test_fetch_script_includes_textured_sherds(self):
        script = fetch.build_fetch_script("20261227-0126_02f3909_default")
        self.assertIn("work/textured_sherds", script)
        self.assertIn("*.obj|*.mtl|*.jpg|*.png|*.scale.json", script)

    def test_clay_only_per_sherd_textured_sherds_accepted_and_missing_clay_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            bdir = _make_clean_bins(root)
            rid = "20261227-0126_02f3909_clayonly"
            run = _populate_run(runs_dir, rid, include_textured=False)
            # Mark sherd_01_comp000 as plate; add clay sherd_02_comp001.
            (run / "out" / "qa_manifest.json").write_text(
                json.dumps({
                    "schema_version": "1.0",
                    "run_id": rid,
                    "overall_badge": "WARN",
                    "sherds": [
                        {"sherd_id": "sherd_01", "stem": "sherd_01_comp000", "is_plate_guess": True},
                        {"sherd_id": "sherd_02", "stem": "sherd_02_comp001", "is_plate_guess": False},
                    ],
                }),
                encoding="utf-8",
            )
            (run / "work" / "patched" / "sherd_02_comp001_patched.ply").write_bytes(
                b"ply\nformat ascii 1.0\nend_header\n"
            )
            (run / "work" / "patched" / "sherd_02_comp001_patched.scale.json").write_text(
                '{"units":"mm"}', encoding="utf-8"
            )
            tex_dir = run / "work" / "textured_sherds"
            tex_dir.mkdir(parents=True)
            (tex_dir / "sherd_02_comp001_patched.obj").write_text(
                "mtllib sherd_02_comp001_patched.mtl\n"
                "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                "vt 0 0\nvt 1 0\nvt 0 1\n"
                "usemtl material_0\nf 1/1 2/2 3/3\n",
                encoding="utf-8",
            )
            (tex_dir / "sherd_02_comp001_patched.mtl").write_text(
                "newmtl material_0\nmap_Kd sherd_02_comp001_patched.jpg\n",
                encoding="utf-8",
            )
            (tex_dir / "sherd_02_comp001_patched.jpg").write_bytes(_valid_jpeg_bytes())

            res = prune.prune_run(
                rid, apply=True, force=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(
                res["verified_deliverables"],
                {"patched_plys": 2, "textured_objs": 1, "textured_mtls": 1, "textured_atlases": 1},
            )

            # Corrupt the clay sherd's per-sherd JPG -> must refuse (rc 12).
            rid2 = "20261227-0126_02f3909_claybad"
            run2 = _populate_run(runs_dir, rid2, include_textured=False)
            (run2 / "out" / "qa_manifest.json").write_text(
                json.dumps({
                    "schema_version": "1.0",
                    "run_id": rid2,
                    "overall_badge": "WARN",
                    "sherds": [
                        {"sherd_id": "sherd_01", "stem": "sherd_01_comp000", "is_plate_guess": True},
                        {"sherd_id": "sherd_02", "stem": "sherd_02_comp001", "is_plate_guess": False},
                    ],
                }),
                encoding="utf-8",
            )
            (run2 / "work" / "patched" / "sherd_02_comp001_patched.ply").write_bytes(
                b"ply\nformat ascii 1.0\nend_header\n"
            )
            (run2 / "work" / "patched" / "sherd_02_comp001_patched.scale.json").write_text(
                '{"units":"mm"}', encoding="utf-8"
            )
            tex2 = run2 / "work" / "textured_sherds"
            tex2.mkdir(parents=True)
            (tex2 / "sherd_02_comp001_patched.obj").write_text(
                "mtllib sherd_02_comp001_patched.mtl\nv 0 0 0\nvt 0 0\nf 1/1 1/1 1/1\n", encoding="utf-8"
            )
            (tex2 / "sherd_02_comp001_patched.mtl").write_text(
                "newmtl material_0\nmap_Kd sherd_02_comp001_patched.jpg\n", encoding="utf-8"
            )
            (tex2 / "sherd_02_comp001_patched.jpg").write_bytes(b"\xff\xd8bad")
            res2 = prune.prune_run(
                rid2, apply=True, force=True, runner=_make_stub_runner(bdir),
                runs_dir=str(runs_dir), index_path=str(runs_dir / "index.tsv"),
                artifacts_root=root / "artifacts",
            )
            self.assertFalse(res2["ok"])
            self.assertEqual(res2["returncode"], 12)
            self.assertTrue(any("sherd_02_comp001_patched.jpg" in e for e in res2["keeper_errors"]))


if __name__ == "__main__":
    unittest.main()
