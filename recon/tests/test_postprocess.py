"""Unit and contract tests for recon.postprocess (Ticket 10)."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

from recon import postprocess
from recon.schemas import QAManifest, RunSummary


def write_ascii_ply(path: Path, vertices, faces) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["ply", "format ascii 1.0", f"element vertex {len(vertices)}",
             "property float x", "property float y", "property float z",
             f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
    for v in vertices:
        lines.append(f"{v[0]} {v[1]} {v[2]}")
    for f in faces:
        lines.append(f"3 {f[0]} {f[1]} {f[2]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


TETRA_V = [(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)]
TETRA_F = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]


def write_tetra(path: Path, duplicate_face: bool = False) -> None:
    faces = list(TETRA_F) + ([TETRA_F[0]] if duplicate_face else [])
    write_ascii_ply(path, TETRA_V, faces)


BOX_V = [
    (0, 0, 0), (45, 0, 0), (45, 210, 0), (0, 210, 0),
    (0, 0, 156), (45, 0, 156), (45, 210, 156), (0, 210, 156),
]
# Open-bottom plate: four side faces, no top/bottom.
BOX_F_OPEN = [(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]


def write_config(tmp: Path, remove_depth_maps: bool | None = True) -> Path:
    cfg = tmp / "config.yaml"
    if remove_depth_maps is None:
        cfg.write_text("project:\n  root: /tmp\n", encoding="utf-8")
    else:
        cfg.write_text(
            "openmvs:\n  cleanup:\n    remove_depth_maps: " + ("true" if remove_depth_maps else "false") + "\n",
            encoding="utf-8",
        )
    return cfg


def make_scale(run_dir: Path, doc: dict | None = None) -> Path:
    path = run_dir / "work" / "mesh_mm" / "scene_refined_mesh_mm.scale.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc if doc is not None else {
        "accepted": True, "mm_per_unit": 400.0, "mode": "blue",
        "source": "blue base plate", "units": "millimetres",
    }), encoding="utf-8")
    return path


def make_dense(run_dir: Path, dmaps: int = 2) -> list[Path]:
    dense = run_dir / "work" / "dense"
    dense.mkdir(parents=True, exist_ok=True)
    (dense / "scene_refined_mesh.ply").write_bytes(b"ply\n" + b"0" * 1_100_000)
    (dense / "scene_dense.ply").write_bytes(b"keep me")
    (dense / "scene_dense.mvs").write_bytes(b"keep me too")
    created = []
    for i in range(dmaps):
        p = dense / f"img_{i:02d}.dmap"
        p.write_bytes(b"d" * (100 + i))
        created.append(p)
    nested = dense / "nested"
    nested.mkdir(exist_ok=True)
    (nested / "nested.dmap").write_bytes(b"nested")
    created.append(nested / "nested.dmap")
    return created


def make_split_and_patch(run_dir: Path, count: int = 1, *, describe=None) -> list[str]:
    """Create split sherds and clean patched copies; describe(stem, idx) may override JSON."""
    split_dir = run_dir / "work" / "split_sherds_mm"
    patched_dir = run_dir / "work" / "patched"
    split_dir.mkdir(parents=True, exist_ok=True)
    patched_dir.mkdir(parents=True, exist_ok=True)
    stems = []
    for i in range(1, count + 1):
        stem = f"sherd_{i:02d}_comp{i - 1:03d}"
        stems.append(stem)
        write_tetra(split_dir / f"{stem}.ply")
        write_tetra(patched_dir / f"{stem}_patched.ply")
        (split_dir / f"{stem}.scale.json").write_text(json.dumps({"units": "millimetres", "mm_per_unit": 400.0}), encoding="utf-8")
        (patched_dir / f"{stem}_patched.scale.json").write_text(json.dumps({"units": "millimetres", "mm_per_unit": 400.0}), encoding="utf-8")
        pdoc = {"defects": [], "seed_mode": "texture_magenta"}
        if describe is not None:
            override = describe(stem, i)
            if override is not None:
                pdoc = override
        (patched_dir / f"{stem}_patched.json").write_text(json.dumps(pdoc), encoding="utf-8")
    (split_dir / "manifest.json").write_text(json.dumps({"summary": {"kept_components": count}}), encoding="utf-8")
    return stems


def make_textured_box(run_dir: Path, atlas_rgb=(190, 195, 196)) -> Path:
    tex = run_dir / "work" / "texture_mm_final"
    tex.mkdir(parents=True, exist_ok=True)
    atlas = tex / "refined_textured_source_material_00_map_Kd.png"
    Image.new("RGB", (8, 8), atlas_rgb).save(atlas)
    mtl = tex / "refined_textured_source.mtl"
    mtl.write_text("newmtl material_0\nKa 1 1 1\nKd 1 1 1\nmap_Kd " + atlas.name + "\n", encoding="utf-8")
    obj = tex / "refined_textured_mm.obj"
    lines = ["mtllib " + mtl.name, "usemtl material_0"]
    for v in BOX_V:
        lines.append(f"v {v[0]} {v[1]} {v[2]}")
    # Two UV corners inside the grey pixel; exercise W/H indexing.
    lines += ["vt 0.5 0.5", "vt 0.6 0.5", "vt 0.5 0.6"]
    for f in BOX_F_OPEN:
        lines.append(f"f {f[0]+1}/1 {f[1]+1}/2 {f[2]+1}/3")
    obj.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return obj


class PostprocessTests(unittest.TestCase):
    def test_dry_run_prints_locked_flags_and_never_deletes_dmap(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            dmaps = make_dense(run)
            buf = StringIO()
            with redirect_stdout(buf):
                rc = postprocess.main(["--run-dir", str(run), "--capture", "03072025/N01", "--dry-run"])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            for token in ("16711935", "--ignore-mask-label", "0", "--global-seam-leveling",
                          "--local-seam-leveling", "--decimate", "--close-holes", "--max-threads",
                          "--no-bridge-break", "--min-faces", "5000", "--max-elongation", "25.0",
                          "--textured-obj", "--seed-mode", "auto", "InterfaceCOLMAP", "TextureMesh"):
                self.assertIn(token, out)
            self.assertTrue(dmaps[0].exists())
            self.assertFalse((run / "out" / "qa_manifest.json").exists())

    def test_patch_rc3_one_rollback_of_ten_is_nonfatal_needs_eye(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            dmaps = make_dense(run)
            make_textured_box(run)
            def describe(stem, i):
                if i == 3:
                    return {
                        "failed_defects": 1,
                        "defects": [{"id": 0, "kind": "boundary-loop", "failed": True,
                                     "rolled_back": True, "outcome": "failed: edge-does-not-continue"}],
                    }
                return None
            make_split_and_patch(run, 10, describe=describe)
            with mock.patch.object(postprocess.subprocess, "run", return_value=SimpleNamespace(returncode=3, stdout="", stderr="")):
                rc = postprocess.main(["--run-dir", str(run), "--from", "patch", "--capture", "03072025/N01"])
            self.assertEqual(rc, 0)
            manifest = QAManifest.model_validate(json.loads((run / "out" / "qa_manifest.json").read_text(encoding="utf-8")))
            summary = RunSummary.model_validate(json.loads((run / "out" / "run_summary.json").read_text(encoding="utf-8")))
            self.assertEqual(manifest.schema_version, "1.0")
            self.assertEqual(summary.schema_version, "1.0")
            self.assertIn(summary.overall_status, ("NEEDS_EYE", "WARN"))
            self.assertIn(manifest.overall_badge, ("NEEDS_EYE", "WARN"))
            self.assertEqual(len(manifest.sherds), 10)
            affected = [s for s in manifest.sherds if s.sherd_id == "sherd_03"]
            self.assertEqual(len(affected), 1)
            self.assertEqual(affected[0].badge, "NEEDS_EYE")
            self.assertTrue(any("rolled_back" in r for r in affected[0].badge_reasons))
            for sherd in manifest.sherds:
                if sherd.sherd_id != "sherd_03":
                    self.assertEqual(sherd.badge, "PASS", sherd.badge_reasons)
                    self.assertIsNotNone(sherd.patched_ply)
            self.assertTrue((run / "out" / "renders" / "overview_sherd_03.png").exists())
            self.assertFalse(dmaps[0].exists())

    def test_patch_rc2_hard_fails_and_skips_depth_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            dmaps = make_dense(run)
            make_split_and_patch(run, 1)
            err = StringIO()
            with mock.patch.object(postprocess.subprocess, "run", return_value=SimpleNamespace(returncode=2, stdout="", stderr="")), redirect_stderr(err):
                rc = postprocess.main(["--run-dir", str(run), "--from", "patch"])
            self.assertNotEqual(rc, 0)
            self.assertIn("HARD STOP", err.getvalue())
            self.assertTrue(dmaps[0].exists())
            self.assertFalse((run / "out" / "qa_manifest.json").exists())

    def test_duplicate_face_and_nonmanifold_and_nonwatertight_badges(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            make_dense(run)
            split_dir = run / "work" / "split_sherds_mm"
            patched_dir = run / "work" / "patched"
            split_dir.mkdir(parents=True)
            patched_dir.mkdir(parents=True)
            # duplicate_faces == 1
            write_tetra(split_dir / "sherd_01_comp000.ply", duplicate_face=True)
            write_tetra(patched_dir / "sherd_01_comp000_patched.ply", duplicate_face=True)
            # non-manifold (three faces share an edge) and non-watertight open sheet
            split_dir_2 = split_dir / "sherd_02_comp001.ply"
            write_ascii_ply(split_dir_2, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
            write_ascii_ply(patched_dir / "sherd_02_comp001_patched.ply", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
            for stem in ("sherd_01_comp000", "sherd_02_comp001"):
                (patched_dir / f"{stem}_patched.json").write_text(json.dumps({"defects": []}), encoding="utf-8")
            (split_dir / "manifest.json").write_text(json.dumps({"summary": {"kept_components": 2}}), encoding="utf-8")
            with mock.patch.object(postprocess.subprocess, "run") as run_mock:
                rc = postprocess.main(["--run-dir", str(run), "--from", "qa"])
            self.assertEqual(rc, 0)
            run_mock.assert_not_called()
            manifest = QAManifest.model_validate(json.loads((run / "out" / "qa_manifest.json").read_text(encoding="utf-8")))
            by_id = {s.sherd_id: s for s in manifest.sherds}
            dup = by_id["sherd_01"]
            self.assertIn(dup.badge, ("WARN", "NEEDS_EYE"))
            self.assertIn("duplicate_faces=1", dup.badge_reasons)
            self.assertEqual(dup.duplicate_faces, 1)
            self.assertTrue(any("non_manifold_edges" in r for r in dup.badge_reasons))
            open_sherd = by_id["sherd_02"]
            self.assertEqual(open_sherd.badge, "NEEDS_EYE")
            self.assertFalse(open_sherd.watertight_after)
            self.assertTrue(any("watertight" in r for r in open_sherd.badge_reasons))
            self.assertTrue(any("boundary_edges" in r for r in open_sherd.badge_reasons))
            self.assertFalse(any("non_manifold_edges" in r for r in open_sherd.badge_reasons))

    def test_mesh_stats_separates_non_manifold_from_boundary_edges(self):
        with tempfile.TemporaryDirectory() as td:
            open_ply = Path(td) / "open.ply"
            write_ascii_ply(open_ply, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
            st_open = postprocess.mesh_stats(open_ply)
            self.assertFalse(st_open["watertight"])
            self.assertEqual(st_open["non_manifold_edges"], 0)
            self.assertEqual(st_open["boundary_edges"], 3)

            nm_ply = Path(td) / "nm.ply"
            write_ascii_ply(
                nm_ply,
                [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)],
                [(0, 1, 2), (0, 1, 3), (0, 1, 4)],
            )
            st_nm = postprocess.mesh_stats(nm_ply)
            self.assertFalse(st_nm["watertight"])
            self.assertEqual(st_nm["non_manifold_edges"], 1)
            self.assertEqual(st_nm["boundary_edges"], 6)

    def test_grey_d05_plate_is_classified_plate(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            make_dense(run)
            make_textured_box(run)
            split_dir = run / "work" / "split_sherds_mm"
            patched_dir = run / "work" / "patched"
            write_ascii_ply(split_dir / "sherd_01_comp000.ply", BOX_V, BOX_F_OPEN)
            write_ascii_ply(patched_dir / "sherd_01_comp000_patched.ply", BOX_V, BOX_F_OPEN)
            (patched_dir / "sherd_01_comp000_patched.json").write_text(json.dumps({"defects": []}), encoding="utf-8")
            (split_dir / "manifest.json").write_text(json.dumps({"summary": {"kept_components": 1}}), encoding="utf-8")
            with mock.patch.object(postprocess.subprocess, "run") as run_mock:
                rc = postprocess.main(["--run-dir", str(run), "--from", "qa", "--capture", "18062026/D05_tidy20261226"])
            self.assertEqual(rc, 0)
            run_mock.assert_not_called()
            manifest = QAManifest.model_validate(json.loads((run / "out" / "qa_manifest.json").read_text(encoding="utf-8")))
            plate = manifest.sherds[0]
            self.assertTrue(plate.is_plate_guess)
            self.assertEqual(plate.role_guess, "PLATE")
            self.assertAlmostEqual(plate.extent_mm[1], 210.0, places=1)
            direct = postprocess.is_plate_guess([196.1, 195.0, 189.9], [45.01, 210.97, 156.29], False)
            self.assertTrue(direct["is_plate_guess"])
            self.assertEqual(direct["role_guess"], "PLATE")
            # D01 thick grey plate (mid_dim=212.9 mm) must classify as PLATE, not SHERD.
            d01_plate = postprocess.is_plate_guess([193.9, 189.4, 179.7], [45.3, 212.9, 235.4], False)
            self.assertTrue(d01_plate["is_plate_guess"])
            self.assertEqual(d01_plate["role_guess"], "PLATE")
            # M04 large plate (mid_dim=225.6 mm) must also classify as PLATE.
            m04_plate = postprocess.is_plate_guess([116.0, 97.0, 55.0], [45.7, 225.6, 232.0], False)
            self.assertTrue(m04_plate["is_plate_guess"])
            # Large closed clay sherd stays SHERD.
            clay = postprocess.is_plate_guess([110.0, 130.0, 160.0], [116.5, 154.4, 130.0], True)
            self.assertFalse(clay["is_plate_guess"])
            self.assertEqual(clay["role_guess"], "SHERD")

    def test_uv_endpoints_and_scale_obj_preserve(self):
        self.assertEqual(postprocess.uv_pixel_index(10, 20, 0.0, 0.0), (0, 19))
        self.assertEqual(postprocess.uv_pixel_index(10, 20, 1.0, 1.0), (9, 0))
        self.assertEqual(postprocess.uv_pixel_index(10, 20, 1.0, 0.0), (9, 19))
        self.assertEqual(postprocess.uv_pixel_index(10, 20, 0.0, 1.0), (0, 0))
        self.assertEqual(postprocess.uv_pixel_index(10, 20, 2.0, -1.0), (9, 19))
        arr = np.full((4, 4, 3), (255, 0, 255), dtype=np.uint8)
        for u in (0.0, 1.0):
            for v in (0.0, 1.0):
                bgr = postprocess.sample_atlas_pixel(arr, u, v)
                self.assertEqual(len(bgr), 3)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            atlas = td / "atlas.png"
            Image.new("RGB", (4, 4), (10, 20, 30)).save(atlas)
            self.assertEqual(postprocess.sample_atlas_pixel(atlas, 1.0, 1.0), (30.0, 20.0, 10.0))
            src = td / "src.obj"
            dst = td / "dst.obj"
            src.write_text("\n".join([
                "mtllib src.mtl",
                "o mesh",
                "v 1.0 2.0 3.0",
                "v 4.0 5.0 6.0",
                "vt 0.25 0.75",
                "vn 0 0 1",
                "usemtl material_0",
                "f 1/1/1 2/1/1 1/1/1",
            ]) + "\n", encoding="utf-8")
            postprocess.scale_obj_preserve(src, dst, 2.5)
            out_lines = dst.read_text(encoding="utf-8").splitlines()
            verts = [line.split() for line in out_lines if line.startswith("v ")]
            self.assertAlmostEqual(float(verts[0][1]), 2.5)
            self.assertAlmostEqual(float(verts[0][2]), 5.0)
            self.assertAlmostEqual(float(verts[0][3]), 7.5)
            self.assertIn("mtllib src.mtl", out_lines)
            self.assertIn("usemtl material_0", out_lines)
            self.assertTrue(any(line.startswith("vt ") for line in out_lines))
            self.assertTrue(any(line.startswith("vn ") for line in out_lines))
            self.assertTrue(any(line.startswith("f ") for line in out_lines))

    def test_missing_corrupt_refused_invalid_scale_hard_stop_before_texture_and_cleanup(self):
        cases = [
            ("missing", None),
            ("corrupt", "{not json"),
            ("refused", {"accepted": False, "mm_per_unit": 400.0}),
            ("invalid", {"accepted": True, "mm_per_unit": 0}),
            ("nonnumeric", {"accepted": True, "mm_per_unit": "abc"}),
        ]
        for label, content in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                run = Path(td) / "run"
                make_dense(run)
                side = run / "work" / "mesh_mm" / "scene_refined_mesh_mm.scale.json"
                side.parent.mkdir(parents=True, exist_ok=True)
                if content is not None:
                    side.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
                with mock.patch.object(postprocess.subprocess, "run") as run_mock, redirect_stderr(StringIO()):
                    rc = postprocess.main(["--run-dir", str(run), "--from", "texture"])
                self.assertNotEqual(rc, 0)
                run_mock.assert_not_called()
                self.assertTrue((run / "work" / "dense" / "img_00.dmap").exists())
                self.assertFalse((run / "out" / "qa_manifest.json").exists())

    def test_depth_cleanup_only_dmap_and_disabled_when_configured_false(self):
        # Disabled when remove_depth_maps=False.
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            dmaps = make_dense(run)
            make_split_and_patch(run, 1)
            cfg = write_config(Path(td), remove_depth_maps=False)
            with mock.patch.object(postprocess.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
                rc = postprocess.main(["--run-dir", str(run), "--from", "patch", "--config", str(cfg)])
            self.assertEqual(rc, 0)
            self.assertTrue(dmaps[0].exists())
            summary = json.loads((run / "out" / "run_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(any("remove_depth_maps=False" in m for m in summary["stages"]["post"]["gate_messages"]))
            # Enabled: only direct *.dmap files are deleted; all other artefacts remain.
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            dmaps = make_dense(run)
            make_split_and_patch(run, 1)
            (run / "work" / "patched" / "sentinel.txt").write_text("keep", encoding="utf-8")
            (run / "out" / "records").mkdir(parents=True, exist_ok=True)
            (run / "out" / "records" / "keep.txt").write_text("keep", encoding="utf-8")
            with mock.patch.object(postprocess.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
                rc = postprocess.main(["--run-dir", str(run), "--from", "patch"])
            self.assertEqual(rc, 0)
            self.assertFalse(dmaps[0].exists())
            self.assertFalse(dmaps[1].exists())
            self.assertTrue(dmaps[2].exists())  # nested .dmap untouched
            self.assertTrue((run / "work" / "dense" / "scene_dense.ply").exists())
            self.assertTrue((run / "work" / "dense" / "scene_dense.mvs").exists())
            self.assertTrue((run / "work" / "patched" / "sentinel.txt").exists())
            self.assertTrue((run / "out" / "records" / "keep.txt").exists())
            self.assertTrue((run / "work" / "split_sherds_mm").is_dir())
            summary = json.loads((run / "out" / "run_summary.json").read_text(encoding="utf-8"))
            msgs = summary["stages"]["post"]["gate_messages"]
            self.assertTrue(any("removed 2 *.dmap" in m and "bytes" in m for m in msgs), msgs)
            self.assertTrue(any("depth-map cleanup" in m for m in msgs))

    def test_atomic_json_outputs_pass_pydantic_validation(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            make_dense(run, dmaps=1)
            make_split_and_patch(run, 1)
            with mock.patch.object(postprocess.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
                rc = postprocess.main(["--run-dir", str(run), "--from", "patch", "--capture", "03072025/N01"])
            self.assertEqual(rc, 0)
            qa_raw = json.loads((run / "out" / "qa_manifest.json").read_text(encoding="utf-8"))
            sum_raw = json.loads((run / "out" / "run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(qa_raw["schema_version"], "1.0")
            self.assertEqual(sum_raw["schema_version"], "1.0")
            QAManifest.model_validate(qa_raw)
            summary = RunSummary.model_validate(sum_raw)
            self.assertEqual(summary.stages["post"].state, "COMPLETED")
            self.assertEqual(summary.stages["post"].exit_code, 0)
            self.assertEqual(summary.scale.accepted, True)
            self.assertEqual(summary.scale.mm_per_unit, 400.0)
            leftovers = list((run / "out").glob(".*.tmp"))
            self.assertEqual(leftovers, [])
            for png in ("sfm_camera_ring.png", "sam3_overlays_sample.png", "base_dense_face.png",
                        "base_dense_side.png", "scene_photo_overview.png", "overview_sherd_01.png"):
                self.assertTrue((run / "out" / "renders" / png).is_file(), png)

    def test_full_texture_flow_invokes_cpu_binaries_and_locked_flags(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            dmaps = make_dense(run, dmaps=1)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                if "InterfaceCOLMAP" in str(cmd[0]):
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                if "TextureMesh" in str(cmd[0]):
                    out = Path(cmd[cmd.index("-o") + 1])
                    make_textured_box(run)
                    # Rename to the exact requested output name so the source OBJ exists.
                    tex = out.parent
                    src = tex / "refined_textured_source.obj"
                    shutil_copy = (tex / "refined_textured_mm.obj").read_text(encoding="utf-8")
                    src.write_text(shutil_copy, encoding="utf-8")
                    mtl = tex / "refined_textured_source.mtl"
                    mtl.write_text("newmtl material_0\nmap_Kd refined_textured_source_material_00_map_Kd.png\n", encoding="utf-8")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                if "split_sherds.py" in str(cmd[1]):
                    out = Path(cmd[cmd.index("--out") + 1])
                    out.mkdir(parents=True, exist_ok=True)
                    write_tetra(out / "sherd_01_comp000.ply")
                    (out / "manifest.json").write_text(json.dumps({"summary": {"kept_components": 1}}), encoding="utf-8")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                if "patch_clamp_holes.py" in str(cmd[1]):
                    out = Path(cmd[cmd.index("--out-dir") + 1])
                    out.mkdir(parents=True, exist_ok=True)
                    write_tetra(out / "sherd_01_comp000_patched.ply")
                    (out / "sherd_01_comp000_patched.json").write_text(json.dumps({"defects": []}), encoding="utf-8")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(postprocess.subprocess, "run", side_effect=fake_run):
                rc = postprocess.main(["--run-dir", str(run), "--from", "texture"])
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(len(calls), 4)
            interface_cmd = calls[0]
            texture_cmd = calls[1]
            self.assertIn("/openmvs-2.4.0-colmap4.2.1-cpu/bin/InterfaceCOLMAP", interface_cmd[0])
            self.assertIn("/openmvs-2.4.0-colmap4.2.1-cpu/bin/TextureMesh", texture_cmd[0])
            for i in range(0, len(postprocess.LOCKED_TEXTURE_FLAGS), 2):
                flag, value = postprocess.LOCKED_TEXTURE_FLAGS[i], postprocess.LOCKED_TEXTURE_FLAGS[i + 1]
                self.assertIn(flag, texture_cmd)
                self.assertEqual(texture_cmd[texture_cmd.index(flag) + 1], value)
            split_cmd = calls[2]
            for flag in ("--no-bridge-break", "--min-faces", "5000", "--max-elongation", "25.0"):
                self.assertIn(flag, split_cmd)
            patch_cmd = calls[3]
            self.assertIn("--textured-obj", patch_cmd)
            self.assertIn("--seed-mode", patch_cmd)
            self.assertEqual(patch_cmd[patch_cmd.index("--seed-mode") + 1], "auto")
            self.assertIn("--mm-per-unit", patch_cmd)
            self.assertTrue((run / "work" / "texture_mm_final" / "refined_textured_mm.obj").is_file())
            self.assertFalse(dmaps[0].exists())
            summary = RunSummary.model_validate(json.loads((run / "out" / "run_summary.json").read_text(encoding="utf-8")))
            self.assertIn(summary.overall_status, ("PASS", "WARN", "NEEDS_EYE"))

    def test_missing_atlas_hard_stops_before_split_and_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            dmaps = make_dense(run, dmaps=1)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                if "InterfaceCOLMAP" in str(cmd[0]):
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                if "TextureMesh" in str(cmd[0]):
                    out = Path(cmd[cmd.index("-o") + 1])
                    tex = out.parent
                    tex.mkdir(parents=True, exist_ok=True)
                    (tex / "refined_textured_source.mtl").write_text("newmtl m\nmap_Kd no_such_atlas.png\n", encoding="utf-8")
                    (tex / "refined_textured_source.obj").write_text(
                        "mtllib refined_textured_source.mtl\nusemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.5 0.5\nf 1/1 2/1 3/1\n",
                        encoding="utf-8",
                    )
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(postprocess.subprocess, "run", side_effect=fake_run), redirect_stderr(StringIO()):
                rc = postprocess.main(["--run-dir", str(run), "--from", "texture"])
            self.assertNotEqual(rc, 0)
            self.assertEqual(len(calls), 2)  # no split/patch call after the atlas hard stop
            self.assertTrue(dmaps[0].exists())
            self.assertFalse((run / "out" / "qa_manifest.json").exists())

    def test_zero_kept_split_components_hard_stops(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            dmaps = make_dense(run, dmaps=1)
            make_textured_box(run)
            with mock.patch.object(postprocess.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as run_mock, redirect_stderr(StringIO()):
                rc = postprocess.main(["--run-dir", str(run), "--from", "split"])
            self.assertNotEqual(rc, 0)
            self.assertEqual(run_mock.call_count, 1)  # split only, no patch
            self.assertTrue(dmaps[0].exists())
            self.assertFalse((run / "out" / "qa_manifest.json").exists())

    def test_patch_mm_per_unit_uses_sidecar_factor_when_units_absent(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run, {"accepted": True, "mm_per_unit": 2.5})
            make_dense(run, dmaps=1)
            make_split_and_patch(run, 1)
            captured = {}

            def fake_run(cmd, **kwargs):
                captured["cmd"] = list(cmd)
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(postprocess.subprocess, "run", side_effect=fake_run):
                rc = postprocess.main(["--run-dir", str(run), "--from", "patch"])
            self.assertEqual(rc, 0)
            cmd = captured["cmd"]
            self.assertEqual(cmd[cmd.index("--mm-per-unit") + 1], "2.5")

    def test_stage_texture_images_replaces_dir_symlink_and_stages_masks(self):
        import os
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dense = root / "dense"
            (dense / "images").mkdir(parents=True)
            (dense / "masks" / "openmvs").mkdir(parents=True)
            img = dense / "images" / "DSC_0001.JPG"
            msk = dense / "masks" / "openmvs" / "DSC_0001.mask.png"
            img.write_bytes(b"jpg")
            msk.write_bytes(b"png")
            tex_images = root / "texture_cpu_work" / "images"
            tex_images.parent.mkdir(parents=True)
            # Simulate stale directory symlink from failed earlier runs.
            try:
                os.symlink(str(dense / "images"), str(tex_images), target_is_directory=True)
            except OSError:
                tex_images.mkdir(parents=True)
            postprocess._stage_texture_images(dense, tex_images)
            self.assertFalse(tex_images.is_symlink())
            self.assertTrue((tex_images / "DSC_0001.JPG").is_file())
            self.assertTrue((tex_images / "DSC_0001.mask.png").is_file())
            # Calling a second time is idempotent.
            postprocess._stage_texture_images(dense, tex_images)
            self.assertTrue((tex_images / "DSC_0001.JPG").is_file())
            self.assertTrue((tex_images / "DSC_0001.mask.png").is_file())

    def test_render_scene_plots_copies_newest_plate_scale_and_overwrites_placeholder(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            renders = run / "out" / "renders"
            renders.mkdir(parents=True)
            (renders / "base_dense_face.png").write_bytes(b"tiny-placeholder")
            older = run / "work" / "plate-scale-10000"
            newer = run / "work" / "plate-scale-12345"
            older.mkdir(parents=True)
            newer.mkdir(parents=True)
            (older / "base_dense_face.png").write_bytes(b"OLD_IMG")
            (newer / "base_dense_face.png").write_bytes(b"NEW_REAL_FACE_PNG")
            (newer / "base_dense_side.png").write_bytes(b"NEW_REAL_SIDE_PNG")
            postprocess.render_scene_plots(run, renders)
            self.assertEqual((renders / "base_dense_face.png").read_bytes(), b"NEW_REAL_FACE_PNG")
            self.assertEqual((renders / "base_dense_side.png").read_bytes(), b"NEW_REAL_SIDE_PNG")
            # Two-panel overview & zoomed defect closeup render cleanly.
            import numpy as np
            v = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], dtype=np.float64)
            f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
            sh = postprocess.render_sherd_plots(
                run, renders, "sherd_01", {"V": v, "F": f},
                [{"defect_id": 2, "outcome": "repaired", "method": "fair", "center_x_mm": 1.0, "center_y_mm": 2.0, "center_z_mm": 3.0, "span_mm": 10.0}],
                [], 0,
            )
            self.assertTrue((run / sh.overview).is_file())
            self.assertEqual(sh.kept_closeups, ["out/renders/kept_closeup_sherd_01_2.png"])
            self.assertTrue((run / sh.kept_closeups[0]).is_file())

    def test_watertight_fallback_sherd_gets_warn_badge(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            make_dense(run)
            make_textured_box(run)

            def describe(stem, i):
                if i == 1:
                    return {
                        "failed_defects": 0,
                        "defects": [{
                            "id": 1,
                            "kind": "hole",
                            "outcome": "repaired-fallback",
                            "failed": False,
                            "fallback": True,
                            "fallback_reason": "edge-does-not-continue",
                            "method": "cgal-liepa-fallback-c1",
                        }],
                    }
                return None

            make_split_and_patch(run, 2, describe=describe)
            with mock.patch.object(postprocess.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
                rc = postprocess.main(["--run-dir", str(run), "--from", "patch", "--capture", "17062026/D04"])
            self.assertEqual(rc, 0)
            manifest = QAManifest.model_validate(json.loads((run / "out" / "qa_manifest.json").read_text(encoding="utf-8")))
            s1 = next(s for s in manifest.sherds if s.sherd_id == "sherd_01")
            s2 = next(s for s in manifest.sherds if s.sherd_id == "sherd_02")
            self.assertEqual(s1.badge, "WARN")
            self.assertEqual(s1.n_failed, 0)
            self.assertTrue(any("fallback_fill=1 (edge-does-not-continue)" in r for r in s1.badge_reasons))
            self.assertEqual(s2.badge, "PASS")
            self.assertEqual(manifest.overall_badge, "WARN")

    def test_non_watertight_rolled_back_sherd_flags_suspected_wing_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            make_dense(run)
            make_textured_box(run, atlas_rgb=(175, 115, 75))
            make_split_and_patch(run, 1, describe=lambda stem, i: {
                "failed_defects": 2,
                "n_rolled_back": 2,
                "defects": [
                    {"id": 0, "kind": "hole", "failed": True, "rolled_back": True, "outcome": "failed: edge-does-not-continue"},
                    {"id": 1, "kind": "hole", "failed": True, "rolled_back": True, "outcome": "failed: edge-does-not-continue"},
                ],
            })
            # Overwrite before & patched meshes with open non-watertight faces (clay-sized)
            clay_v = [(0, 0, 0), (40, 0, 0), (40, 40, 0), (0, 40, 0), (0, 0, 12), (40, 0, 12), (40, 40, 12), (0, 40, 12)]
            write_ascii_ply(run / "work" / "split_sherds_mm" / "sherd_01_comp000.ply", clay_v, BOX_F_OPEN)
            write_ascii_ply(run / "work" / "patched" / "sherd_01_comp000_patched.ply", clay_v, BOX_F_OPEN)
            with mock.patch.object(postprocess.subprocess, "run", return_value=SimpleNamespace(returncode=3, stdout="", stderr="")):
                rc = postprocess.main(["--run-dir", str(run), "--from", "patch", "--capture", "17062026/D04"])
            self.assertEqual(rc, 0)
            manifest = QAManifest.model_validate(json.loads((run / "out" / "qa_manifest.json").read_text(encoding="utf-8")))
            s1 = manifest.sherds[0]
            self.assertEqual(s1.badge, "NEEDS_EYE")
            self.assertTrue(any("suspected_wing_mismatch" in r and "recon isolate" in r for r in s1.badge_reasons))

    def test_retexture_stage_inpainting_export_and_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run, {"accepted": True, "mm_per_unit": 10.0, "mode": "blue", "source": "blue plate", "units": "millimetres"})
            dense = run / "work" / "dense"
            (dense / "images").mkdir(parents=True, exist_ok=True)
            (dense / "masks" / "openmvs").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), (180, 120, 80)).save(dense / "images" / "DSC_0001.JPG")
            Image.new("L", (8, 8), 255).save(dense / "masks" / "openmvs" / "DSC_0001.mask.png")
            (dense / "scene_refined_mesh.ply").write_bytes(b"ply\n" + b"0" * 1_100_000)
            tex_work = run / "work" / "texture_cpu_work"
            tex_work.mkdir(parents=True, exist_ok=True)
            (tex_work / "cameras.mvs").write_bytes(b"mvs")
            make_textured_box(run)

            # Create 1 clay sherd (x in 0..10) and 1 plate (x in 200..245) in work/patched.
            split_dir = run / "work" / "split_sherds_mm"
            patched_dir = run / "work" / "patched"
            split_dir.mkdir(parents=True, exist_ok=True)
            patched_dir.mkdir(parents=True, exist_ok=True)
            clay_v = [(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)]
            clay_f = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]
            plate_v = [(200, 0, 0), (245, 0, 0), (245, 210, 0), (200, 210, 0),
                       (200, 0, 156), (245, 0, 156), (245, 210, 156), (200, 210, 156)]
            for stem, vv, ff in (("sherd_01_comp000", clay_v, clay_f), ("sherd_02_comp001", plate_v, BOX_F_OPEN)):
                write_ascii_ply(split_dir / f"{stem}.ply", vv, ff)
                write_ascii_ply(patched_dir / f"{stem}_patched.ply", vv, ff)
                (patched_dir / f"{stem}_patched.scale.json").write_text(json.dumps({"units": "millimetres", "mm_per_unit": 10.0}), encoding="utf-8")
                (patched_dir / f"{stem}_patched.json").write_text(json.dumps({"defects": []}), encoding="utf-8")
            (split_dir / "manifest.json").write_text(json.dumps({"summary": {"kept_components": 2}}), encoding="utf-8")

            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                if "TextureMesh" in str(cmd[0]):
                    out_obj = Path(cmd[cmd.index("-o") + 1])
                    out_obj.parent.mkdir(parents=True, exist_ok=True)
                    # Build a 64x64 atlas: left half clay (180,120,80) with a magenta spot;
                    # right half bright blue plate (20,70,220).
                    atlas_arr = np.zeros((64, 64, 3), dtype=np.uint8)
                    atlas_arr[:, :32] = (180, 120, 80)
                    atlas_arr[10:22, 10:22] = (255, 0, 255)  # sentinel magenta inside clay chart
                    atlas_arr[:, 32:] = (20, 70, 220)        # blue plate chart
                    atlas_arr[2:5, 60:63] = (255, 0, 255)    # stray gutter/edge magenta
                    atlas_path = out_obj.with_name(out_obj.stem + "_material_00_map_Kd.jpg")
                    Image.fromarray(atlas_arr, mode="RGB").save(atlas_path, format="JPEG", quality=95)
                    mtl_path = out_obj.with_suffix(".mtl")
                    mtl_path.write_text(f"newmtl material_0\nKa 1 1 1\nKd 1 1 1\nmap_Kd {atlas_path.name}\n", encoding="utf-8")
                    # Unscaled vertices = mm / 10.0
                    lines = [f"mtllib {mtl_path.name}"]
                    for x, y, z in clay_v + plate_v:
                        lines.append(f"v {x/10.0} {y/10.0} {z/10.0}")
                    # Clay UV covers [0.05..0.45, 0.05..0.95] (inside left half).
                    # Plate UV covers [0.55..0.95, 0.05..0.95] (inside right half).
                    lines += [
                        "vt 0.05 0.05", "vt 0.45 0.05", "vt 0.45 0.95", "vt 0.05 0.95",
                        "vt 0.55 0.05", "vt 0.95 0.05", "vt 0.95 0.95", "vt 0.55 0.95",
                        "usemtl material_0",
                    ]
                    for f in clay_f:
                        lines.append(f"f {f[0]+1}/{(f[0]%4)+1} {f[1]+1}/{(f[1]%4)+1} {f[2]+1}/{(f[2]%4)+1}")
                    for f in BOX_F_OPEN:
                        lines.append(f"f {f[0]+5}/{(f[0]%4)+5} {f[1]+5}/{(f[1]%4)+5} {f[2]+5}/{(f[2]%4)+5}")
                    out_obj.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(postprocess.subprocess, "run", side_effect=fake_run):
                rc = postprocess.main(["--run-dir", str(run), "--from", "retexture", "--capture", "17062025/A04"])
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            tex_cmd = calls[0]
            self.assertEqual(tex_cmd[tex_cmd.index("-w") + 1], str(tex_work))
            self.assertIn("--global-seam-leveling", tex_cmd)
            self.assertEqual(tex_cmd[tex_cmd.index("--global-seam-leveling") + 1], "0")
            self.assertIn("--local-seam-leveling", tex_cmd)
            self.assertEqual(tex_cmd[tex_cmd.index("--local-seam-leveling") + 1], "0")
            self.assertIn("--ignore-mask-label", tex_cmd)
            self.assertEqual(tex_cmd[tex_cmd.index("--ignore-mask-label") + 1], "0")
            self.assertIn("--cost-smoothness-ratio", tex_cmd)
            self.assertEqual(tex_cmd[tex_cmd.index("--cost-smoothness-ratio") + 1], "0.02")
            self.assertIn("--virtual-face-images", tex_cmd)
            self.assertEqual(tex_cmd[tex_cmd.index("--virtual-face-images") + 1], "3")

            # Temp work dir cleaned up
            self.assertFalse((run / "work" / "sherd_texture_work").exists())

            tex_dir = run / "work" / "textured_sherds"
            # Base plate excluded from exported textured_sherds/ (only clay sherd_01 exported).
            self.assertFalse((tex_dir / "atlas_00.jpg").exists())
            self.assertFalse((tex_dir / "sherd_02_comp001_patched.obj").exists())
            self.assertFalse((tex_dir / "sherd_02_comp001_patched.jpg").exists())

            atlas_clean = tex_dir / "sherd_01_comp000_patched.jpg"
            self.assertTrue(atlas_clean.is_file())
            clean_rgb = np.asarray(Image.open(atlas_clean).convert("RGB"))
            # 0 magenta pixels remaining anywhere in sherd texture
            self.assertEqual(int(postprocess._magenta_mask_rgb(clean_rgb).sum()), 0)
            # No blue plate bleed anywhere in sherd texture
            self.assertEqual(int(((clean_rgb[..., 2].astype(int) - clean_rgb[..., 0].astype(int)) > 20).sum()), 0)
            # Sherd texture stays warm clay
            self.assertGreater(float(clean_rgb[..., 0].mean()), float(clean_rgb[..., 2].mean()))

            # Per-sherd OBJ, MTL, scale.json exist and OBJ is scaled back to mm
            s1_obj = tex_dir / "sherd_01_comp000_patched.obj"
            s1_mtl = tex_dir / "sherd_01_comp000_patched.mtl"
            self.assertTrue(s1_obj.is_file())
            self.assertTrue(s1_mtl.is_file())
            self.assertIn("map_Kd sherd_01_comp000_patched.jpg", s1_mtl.read_text(encoding="utf-8"))
            self.assertTrue((tex_dir / "sherd_01_comp000_patched.scale.json").is_file())
            v_lines = [ln.split() for ln in s1_obj.read_text(encoding="utf-8").splitlines() if ln.startswith("v ")]
            max_coord = max(abs(float(tok)) for row in v_lines for tok in row[1:4])
            self.assertAlmostEqual(max_coord, 10.0, places=2)

            manifest = QAManifest.model_validate(json.loads((run / "out" / "qa_manifest.json").read_text(encoding="utf-8")))
            s1 = next(s for s in manifest.sherds if s.sherd_id == "sherd_01")
            s2 = next(s for s in manifest.sherds if s.sherd_id == "sherd_02")
            self.assertEqual(s1.textured_obj, "work/textured_sherds/sherd_01_comp000_patched.obj")
            self.assertEqual(s1.textured_mtl, "work/textured_sherds/sherd_01_comp000_patched.mtl")
            self.assertEqual(s1.textured_atlas, "work/textured_sherds/sherd_01_comp000_patched.jpg")
            self.assertIsNone(s2.textured_obj)
            self.assertEqual(manifest.scene_renders.textured_overview, "out/renders/textured_sherds_overview.png")
            self.assertTrue((run / "out" / "renders" / "textured_sherds_overview.png").is_file())
            summary = json.loads((run / "out" / "run_summary.json").read_text(encoding="utf-8"))
            retex_msgs = [m for m in summary["stages"]["post"]["gate_messages"] if m.startswith("retexture:")]
            self.assertEqual(len(retex_msgs), 1)
            self.assertIn("1 plate(s) excluded", retex_msgs[0])
            self.assertIn("black=", retex_msgs[0])
            self.assertIn("white=", retex_msgs[0])

    def test_retexture_shared_degenerate_uv_isolates_clay_from_plate(self):
        """Plate + 2 clay sherds share one collapsed 0-area UV pixel (0.5, 0.5).

        Each clay sherd must get its own compact JPG, zero plate files, zero magenta,
        zero blue plate pixels, and unseen faces must match its own surrounding clay.
        """
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            tex_work = td / "tex_work"
            out_dir = td / "textured_sherds"
            patched_dir = td / "patched"
            tex_work.mkdir(parents=True)
            patched_dir.mkdir(parents=True)
            # Stale files from an earlier shared-atlas export must be removed.
            out_dir.mkdir(parents=True)
            (out_dir / "atlas_00.jpg").write_bytes(b"stale")
            (out_dir / "sherd_01_comp000_patched.obj").write_text("stale", encoding="utf-8")

            # Raw 128x128 OpenMVS atlas:
            # - top-left quadrant: blue plate [20, 70, 220]
            # - bottom-left quadrant: warm terracotta sherd A [180, 110, 75]
            # - bottom-right quadrant: pale buff sherd B [210, 190, 160]
            # - exact collapsed degenerate pixel (64, 64) == sentinel magenta [255, 0, 255]
            atlas = np.zeros((128, 128, 3), dtype=np.uint8)
            atlas[:64, :64] = (20, 70, 220)
            atlas[64:, :64] = (180, 110, 75)
            atlas[64:, 64:] = (210, 190, 160)
            atlas[:64, 64:] = (128, 128, 128)
            atlas[64, 64] = (255, 0, 255)
            atlas_p = tex_work / "scene_material_00_map_Kd.png"
            Image.fromarray(atlas).save(atlas_p)
            mtl_p = tex_work / "scene.mtl"
            mtl_p.write_text(f"newmtl m0\nmap_Kd {atlas_p.name}\n", encoding="utf-8")

            # 3 components: plate (4 faces), sherd A (4 faces, 1 unseen), sherd B (4 faces, 1 unseen)
            V_plate = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 1]], dtype=np.float64)
            F_plate = np.array([[0, 1, 2], [0, 2, 3], [0, 1, 4], [1, 2, 4]], dtype=np.int64)
            V_a = np.array([[100, 0, 0], [110, 0, 0], [100, 10, 0], [100, 0, 10]], dtype=np.float64)
            F_a = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.int64)
            V_b = np.array([[200, 0, 0], [210, 0, 0], [200, 10, 0], [200, 0, 10]], dtype=np.float64)
            F_b = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.int64)

            V_all = np.vstack([V_plate, V_a, V_b])
            comp_ranges = [
                ("sherd_01_comp000", 0, 5),
                ("sherd_02_comp001", 5, 9),
                ("sherd_03_comp002", 9, 13),
            ]
            # Write combined OBJ with collapsed shared UV (0.5, 0.5) on:
            # - plate face 3
            # - sherd A face 3 (unseen clamp face)
            # - sherd B face 3 (unseen clamp face)
            lines = [f"mtllib {mtl_p.name}"]
            for x, y, z in V_all:
                lines.append(f"v {x} {y} {z}")
            # vt 1..3: plate blue region (top-left: u in 0.05..0.4, v in 0.6..0.95)
            # vt 4..6: terracotta region (bottom-left: u in 0.05..0.4, v in 0.05..0.4)
            # vt 7..9: pale buff region (bottom-right: u in 0.55..0.95, v in 0.05..0.4)
            # vt 10: shared collapsed magenta pixel (0.5, 0.5)
            lines += [
                "vt 0.05 0.60", "vt 0.40 0.60", "vt 0.20 0.90",
                "vt 0.05 0.05", "vt 0.40 0.05", "vt 0.20 0.38",
                "vt 0.55 0.05", "vt 0.95 0.05", "vt 0.75 0.38",
                "vt 0.50 0.50",
                "usemtl m0",
            ]
            for i, f in enumerate(F_plate):
                if i == 3:
                    lines.append(f"f {f[0]+1}/10 {f[1]+1}/10 {f[2]+1}/10")
                else:
                    lines.append(f"f {f[0]+1}/1 {f[1]+1}/2 {f[2]+1}/3")
            for i, f in enumerate(F_a):
                if i == 3:
                    lines.append(f"f {f[0]+6}/10 {f[1]+6}/10 {f[2]+6}/10")
                else:
                    lines.append(f"f {f[0]+6}/4 {f[1]+6}/5 {f[2]+6}/6")
            for i, f in enumerate(F_b):
                if i == 3:
                    lines.append(f"f {f[0]+10}/10 {f[1]+10}/10 {f[2]+10}/10")
                else:
                    lines.append(f"f {f[0]+10}/7 {f[1]+10}/8 {f[2]+10}/9")
            obj_p = tex_work / "scene.obj"
            obj_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

            exported, stats = postprocess._split_and_export_textured_sherds(
                obj_p, V_all, comp_ranges, 1.0, out_dir, patched_dir,
                exclude_stems={"sherd_01_comp000"},
            )
            self.assertEqual(set(exported.keys()), {"sherd_02_comp001", "sherd_03_comp002"})
            self.assertEqual(stats["n_plates_excluded"], 1)
            # Stale files gone
            self.assertFalse((out_dir / "atlas_00.jpg").exists())
            self.assertFalse((out_dir / "sherd_01_comp000_patched.obj").exists())

            # Check sherd A (warm terracotta) and sherd B (pale buff)
            for stem, exp_rgb in (
                ("sherd_02_comp001", (180, 110, 75)),
                ("sherd_03_comp002", (210, 190, 160)),
            ):
                p = exported[stem]["atlas"]
                obj = exported[stem]["obj"]
                self.assertTrue(p.is_file())
                arr = np.asarray(Image.open(p).convert("RGB"))
                self.assertEqual(int(postprocess._magenta_mask_rgb(arr).sum()), 0)
                # Zero blue-plate pixels anywhere in clay JPG
                self.assertEqual(int(((arr[..., 2].astype(int) - arr[..., 0].astype(int)) > 15).sum()), 0)
                # Every face (including face 3, formerly collapsed magenta!) samples this sherd's own clay
                parsed = postprocess._parse_textured_obj_with_materials(obj)
                H, W = arr.shape[:2]
                uvs = parsed["VT"][parsed["FT"][3]]
                cx = int(np.clip(round(uvs[:, 0].mean() * W), 0, W - 1))
                cy = int(np.clip(round((1.0 - uvs[:, 1].mean()) * H), 0, H - 1))
                px = arr[cy, cx].astype(float)
                self.assertLess(np.linalg.norm(px - np.array(exp_rgb, dtype=float)), 18.0, (stem, px, exp_rgb))
                if stem == "sherd_02_comp001":
                    self.assertGreater(px[0], px[2] + 50.0)

    def test_explicit_retexture_hard_stops_without_dense_images(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_scale(run)
            make_dense(run, dmaps=1)
            make_split_and_patch(run, 1)
            err = StringIO()
            with redirect_stderr(err):
                rc = postprocess.main(["--run-dir", str(run), "--from", "retexture"])
            self.assertNotEqual(rc, 0)
            self.assertIn("dense/images missing", err.getvalue())


if __name__ == "__main__":
    unittest.main()
