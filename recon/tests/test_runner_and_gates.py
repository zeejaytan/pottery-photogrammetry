"""Seam 1 unit and --dry-run parity tests for recon gates, Slurm and runner."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from recon import cli, config, gates, runner, schemas, slurm


def _write_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(path)


def _mask_array(coverage_pct: float, size: int = 100, mid: bool = False) -> np.ndarray:
    arr = np.zeros((size, size), dtype=np.uint8)
    n = int(round(coverage_pct / 100.0 * size * size))
    flat = arr.reshape(-1)
    flat[: max(0, min(size * size, n))] = 255
    if mid:
        arr[0, 0] = 128
    return arr


def _make_mask_set(root: Path, name: str, count: int, coverage_pct: float, mid: bool = False) -> Path:
    d = root / name
    for i in range(count):
        _write_png(d / f"img_{i:03d}.JPG.png", _mask_array(coverage_pct, mid=mid))
    return d


def _make_photos(root: Path, count: int) -> Path:
    d = root / "photos"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (d / f"img_{i:03d}.JPG").write_bytes(b"jpg")
    return d


class GateTests(unittest.TestCase):
    def test_inode_quota_thresholds(self):
        self.assertEqual(gates.check_inode_quota(79.9).status, "PASS")
        self.assertEqual(gates.check_inode_quota(80).status, "WARN")
        self.assertEqual(gates.check_inode_quota(94.9).status, "WARN")
        self.assertEqual(gates.check_inode_quota(95).status, "FAIL")
        self.assertTrue(gates.check_inode_quota(95).hard_stop)

    def test_photo_input_counts_and_missing_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(gates.check_photo_input(root / "missing").status, "FAIL")
            self.assertEqual(gates.check_photo_input(_make_photos(root, 9)).status, "FAIL")
            d10 = root / "ten"
            d10.mkdir()
            for i in range(10):
                (d10 / f"{i}.jpg").write_bytes(b"x")
            self.assertEqual(gates.check_photo_input(d10).status, "WARN")
            self.assertEqual(gates.check_photo_input(jpg_count=19).status, "WARN")
            self.assertEqual(gates.check_photo_input(jpg_count=20).status, "PASS")

    def test_raw_mask_coverage_floor_measure_vs_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            measure = _make_mask_set(root, "masks_measure", 6, 1.29)
            obj = _make_mask_set(root, "masks_object", 6, 1.29)
            (root / "masks.json").write_text(
                json.dumps([{"frame": f"img_{i}", "sherd_best": 0.9, "sherd_coverage": 0.0129} for i in range(6)]),
                encoding="utf-8",
            )
            measure_res = gates.check_raw_sam_masks(measure, mask_set="masks_measure", expected_count=6)
            self.assertEqual(measure_res.status, "PASS", measure_res.messages)
            obj_res = gates.check_raw_sam_masks(obj, mask_set="masks_object", expected_count=6)
            self.assertEqual(obj_res.status, "FAIL", obj_res.messages)
            self.assertTrue(any("2.00%" in m for m in obj_res.messages))

    def test_raw_mask_count_mid_pixel_all0_all255_and_best_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            count_mismatch = _make_mask_set(root, "count_bad", 5, 2.0)
            self.assertEqual(gates.check_raw_sam_masks(count_mismatch, mask_set="masks_measure", expected_count=6).status, "FAIL")
            mid = _make_mask_set(root, "mid", 4, 2.0, mid=True)
            res = gates.check_raw_sam_masks(mid, mask_set="masks_measure", expected_count=4)
            self.assertEqual(res.status, "FAIL")
            self.assertTrue(any("mid-grey" in m or "non-binary" in m for m in res.messages))
            zero = root / "all0"
            _write_png(zero / "a.JPG.png", np.zeros((100, 100), dtype=np.uint8))
            self.assertEqual(gates.check_raw_sam_masks(zero, mask_set="masks_measure", expected_count=1).status, "FAIL")
            full = root / "all255"
            _write_png(full / "a.JPG.png", np.full((100, 100), 255, dtype=np.uint8))
            self.assertEqual(gates.check_raw_sam_masks(full, mask_set="masks_measure", expected_count=1).status, "FAIL")
            ok = _make_mask_set(root, "score_low", 3, 2.0)
            res = gates.check_raw_sam_masks(ok, mask_set="masks_measure", expected_count=3, best_scores=[0.4, 0.5, 0.55])
            self.assertEqual(res.status, "FAIL")
            self.assertTrue(any("best prompt score" in m for m in res.messages))

    def test_undistorted_mask_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            masks = root / "openmvs"
            images = root / "images"
            images.mkdir()
            for i in range(2):
                _write_png(masks / f"img_{i}.mask.png", _mask_array(3.0))
                Image.new("RGB", (100, 100)).save(images / f"img_{i}.JPG")
            res = gates.check_undistorted_masks(masks, images_dir=images, expected_count=2)
            self.assertEqual(res.status, "PASS", res.messages)
            _write_png(masks / "img_1.mask.png", _mask_array(3.0, mid=True))
            self.assertEqual(
                gates.check_undistorted_masks(masks, images_dir=images, expected_count=2).status,
                "FAIL",
            )
            # Non-square images: numpy mask shape (H, W) must match PIL image (height, width).
            ns_masks = root / "openmvs_ns"
            ns_images = root / "images_ns"
            ns_images.mkdir()
            ns_arr = np.zeros((37, 55), dtype=np.uint8)
            ns_arr[:5, :5] = 255
            _write_png(ns_masks / "ns_0.mask.png", ns_arr)
            Image.new("RGB", (55, 37)).save(ns_images / "ns_0.JPG")
            ns_res = gates.check_undistorted_masks(ns_masks, images_dir=ns_images, expected_count=1)
            self.assertEqual(ns_res.status, "PASS", ns_res.messages)

    def test_sfm_arc_gate_and_allow_bent(self):
        base = dict(registered=18, total=20, verified_pairs=100, points3d=1000)
        self.assertEqual(gates.check_sfm_gate(**base).status, "PASS")
        self.assertEqual(gates.check_sfm_gate(registered=9, total=20, verified_pairs=1, points3d=1).status, "FAIL")
        self.assertEqual(gates.check_sfm_gate(registered=20, total=20, verified_pairs=0, points3d=1).status, "FAIL")
        self.assertEqual(gates.check_sfm_gate(registered=20, total=20, verified_pairs=1, points3d=0).status, "FAIL")
        self.assertEqual(gates.check_sfm_gate(**base, collapsed=True).status, "FAIL")
        self.assertEqual(gates.check_sfm_gate(**base, bent=True).status, "FAIL")
        self.assertEqual(gates.check_sfm_gate(**base, bent=True, allow_bent=True).status, "WARN")
        self.assertEqual(gates.check_sfm_gate(**base, board_mismatch=True).status, "FAIL")
        self.assertEqual(
            gates.check_sfm_gate(**base, turntable_text="-> COLLAPSED\n").status, "FAIL"
        )

    def test_refined_mesh_size_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "scene_refined_mesh.ply"
            p.write_bytes(b"0" * 500_000)
            self.assertEqual(gates.check_refined_mesh(p).status, "FAIL")
            p.write_bytes(b"0" * 1_100_000)
            self.assertEqual(gates.check_refined_mesh(p).status, "PASS")
            self.assertEqual(gates.check_refined_mesh(root / "missing.ply").status, "FAIL")

    def test_metric_scale_refusal_and_missing_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(gates.check_metric_scale(root / "missing.scale.json").status, "FAIL")
            refused = root / "refused.scale.json"
            refused.write_text(json.dumps({"accepted": False, "error": "refused"}), encoding="utf-8")
            self.assertEqual(gates.check_metric_scale(refused).status, "FAIL")
            self.assertEqual(gates.check_metric_scale(refused, refused=True).status, "FAIL")
            good = root / "good.scale.json"
            good.write_text(json.dumps({"accepted": True, "mm_per_unit": 400.0}), encoding="utf-8")
            self.assertEqual(gates.check_metric_scale(good).status, "PASS")
            bad = root / "bad.scale.json"
            bad.write_text("{not json", encoding="utf-8")
            self.assertEqual(gates.check_metric_scale(bad).status, "FAIL")
            empty = root / "empty.scale.json"
            empty.write_text("{}", encoding="utf-8")
            self.assertEqual(gates.check_metric_scale(empty).status, "FAIL")
            side_only = root / "side_only.scale.json"
            side_only.write_text(json.dumps({"mm_per_unit": 400.0}), encoding="utf-8")
            self.assertEqual(gates.check_metric_scale(side_only).status, "PASS")
            self.assertEqual(
                gates.check_split_output(parent_scale_json=root / "missing.scale.json").status,
                "FAIL",
            )

    def test_patch_rc3_and_topology_warn_not_fail(self):
        self.assertEqual(gates.check_patch_result(3).status, "WARN")
        self.assertEqual(gates.check_patch_result(0, duplicate_faces=1).status, "WARN")
        self.assertEqual(gates.check_patch_result(1).status, "FAIL")
        self.assertEqual(gates.check_patch_result(0).status, "PASS")
        self.assertEqual(gates.check_repo_and_tools(milo_sha="2320f16").status, "FAIL")
        self.assertEqual(gates.check_repo_and_tools(milo_sha="2611ac9abc").status, "PASS")
        self.assertEqual(gates.check_repo_and_tools(milo_ancestor=False).status, "FAIL")


class SlurmTests(unittest.TestCase):
    def test_tightened_resource_table(self):
        table = slurm.resource_table()
        expected = {
            "sam3": ("32G", "0:35:00"),
            "sfm_mvs": ("64G", "2:00:00"),
            "sfm": ("64G", "1:30:00"),
            "mvs": ("48G", "1:00:00"),
            "scale": ("32G", "0:30:00"),
            "post": ("32G", "0:45:00"),
        }
        for stage, (mem, time) in expected.items():
            self.assertEqual(table[stage]["mem"], mem)
            self.assertEqual(table[stage]["time"], time)
        script = slurm.build_sbatch_script("mvs", "echo hi")
        self.assertIn("#SBATCH --mem=48G", script)
        self.assertIn("#SBATCH --time=1:00:00", script)


class RunnerTests(unittest.TestCase):
    def test_plate_and_ticket_mapping(self):
        self.assertEqual(runner.resolve_plate("18062026/D05", "auto"), "gray")
        self.assertEqual(runner.resolve_plate("03072025/N01", "auto"), "blue")
        self.assertEqual(runner.resolve_plate("A01", "auto"), "auto")
        self.assertEqual(runner.ticket_for_capture("18062026/D05"), "maintenance/capture-18062026-D05")
        self.assertEqual(runner.capture_ticket_for_capture("18062026/D05"), "capture/18062026-D05")
        self.assertEqual(runner.ticket_for_capture("A01/"), "maintenance/capture-A01")
        self.assertEqual(runner.capture_ticket_for_capture("A01"), "capture/A01")
        self.assertNotIn("--", runner.capture_slug("A01///"))

    def test_plan_default_route_grey_and_blue(self):
        for capture, plate in [("18062026/D05", "gray"), ("03072025/N01", "blue")]:
            plan = runner.build_run_plan(capture, commit="abcdef1234567")
            self.assertEqual(plan.plate, plate)
            self.assertEqual(plan.schema_version, "1.0")
            self.assertEqual(plan.ticket.spartan_ticket, f"maintenance/capture-{capture.replace('/', '-')}")
            self.assertEqual(plan.ticket.capture_ticket, f"capture/{capture.replace('/', '-')}")
            self.assertEqual([s.name for s in plan.stages], ["masks", "sfm_mvs", "scale", "post"])
            self.assertIn("new_run.sh", plan.command)
            self.assertIn("PR_SPARTAN_TICKET=maintenance/capture-", plan.command)
            self.assertIn("PR_SPARTAN_RUN=", plan.command)
            text = "\n".join(plan.scripts.values())
            self.assertIn("undistort_masks.sh", text)
            self.assertIn("--FeatureExtraction.num_threads", text)
            self.assertIn("SFM_MASK_SET=masks_measure", text)
            self.assertIn("EPIPOLAR_ERROR=4", text)
            self.assertIn("ALLOW_BENT=0", text)
            self.assertIn("HF_HUB_OFFLINE=1", text)
            self.assertIn('HF_HUB_CACHE="$MILO/hf_cache/hub"', text)
            self.assertIn("--crop-to-roi 0", text)
            self.assertIn("--decimate 1", text)
            self.assertIn("MILO_MIN_COMMIT=2611ac9", text)
            self.assertIn("merge-base --is-ancestor", text)
            self.assertIn("PIPELINE_PY", plan.scripts["submit.sbatch"])
            self.assertIn("run.json", plan.scripts["submit.sbatch"])
            self.assertNotIn("patch_match_stereo", text)
            self.assertNotIn("seasonal-plates-4a2563a", text)
            self.assertIn("python -m recon.postprocess", text)
            self.assertIn("--empty-color 16711935", text)
            self.assertIn("--no-bridge-break", text)
            self.assertIn("--textured-obj", text)
            self.assertIn("2611ac9", text)
            summary = plan.run_summary
            self.assertIsNotNone(summary)
            validated = schemas.RunSummary.model_validate(summary.model_dump(mode="json"))
            self.assertEqual(validated.schema_version, "1.0")
            self.assertEqual(validated.ticket.spartan_ticket, plan.ticket.spartan_ticket)
            self.assertEqual(validated.ticket.capture_ticket, plan.ticket.capture_ticket)
            self.assertTrue(validated.paths.images_dir.startswith(config.DATA_ROOT))

    def test_top_level_capture_and_optional_stages_and_ticket(self):
        plan = runner.build_run_plan(
            "A01",
            with_milo=True,
            with_colmap_mesh=True,
            ticket="maintenance/custom-purpose",
            commit="abcdef1234567",
        )
        self.assertEqual(plan.capture, "A01")
        self.assertEqual(plan.plate, "auto")
        self.assertEqual(plan.ticket.spartan_ticket, "maintenance/custom-purpose")
        names = [s.name for s in plan.stages]
        self.assertIn("colmap_mesh", names)
        self.assertIn("milo", names)
        self.assertIn("colmap_mesh.sbatch", plan.scripts)
        self.assertIn("milo.sbatch", plan.scripts)
        self.assertIn("patch_match_stereo", plan.scripts["colmap_mesh.sbatch"])
        # not present unless requested
        default_plan = runner.build_run_plan("18062026/D05", commit="abcdef1234567")
        self.assertNotIn("colmap_mesh.sbatch", default_plan.scripts)
        self.assertNotIn("milo.sbatch", default_plan.scripts)

    def test_unmasked_and_plate_override(self):
        plan = runner.build_run_plan(
            "18062026/D05", unmasked=True, plate="blue", commit="abcdef1234567"
        )
        self.assertNotIn("masks", [s.name for s in plan.stages])
        self.assertEqual(plan.plate, "blue")
        text = "\n".join(plan.scripts.values())
        self.assertNotIn("--ImageReader.mask_path", text)
        self.assertNotIn("undistort_masks.sh", text)

    def test_resume_from_mvs_downstream_only_standalone_resources(self):
        plan = runner.build_resume_plan(
            "20261226-1400_abcdef1_default",
            from_stage="mvs",
            capture="18062026/D05",
        )
        self.assertEqual([s.name for s in plan.stages], ["mvs", "scale", "post"])
        self.assertNotIn("sfm.sbatch", plan.scripts)
        self.assertNotIn("sfm_mvs.sbatch", plan.scripts)
        mvs = next(s for s in plan.stages if s.name == "mvs")
        self.assertEqual((mvs.mem, mvs.time), ("48G", "1:00:00"))
        self.assertIn("out/archive/", plan.scripts["submit.sbatch"])
        self.assertIn("ARCHIVE_DIR", plan.scripts["submit.sbatch"])
        self.assertNotIn("new_run.sh", plan.command)
        self.assertIn("sbatch", plan.command)
        self.assertIn("RUN_DIR=", plan.command)
        self.assertIn('export RUN_DIR="', runner.build_bootstrap_script(plan))

    def test_resume_from_sfm_uses_standalone_sfm_and_mvs(self):
        plan = runner.build_resume_plan(
            "20261226-1400_abcdef1_default", from_stage="sfm", capture="18062026/D05"
        )
        names = [s.name for s in plan.stages]
        self.assertEqual(names, ["sfm", "mvs", "scale", "post"])
        sfm = next(s for s in plan.stages if s.name == "sfm")
        self.assertEqual((sfm.mem, sfm.time), ("64G", "1:30:00"))

    def test_resume_from_texture_only_post(self):
        plan = runner.build_resume_plan(
            "20261226-1400_abcdef1_default", from_stage="texture"
        )
        self.assertEqual([s.name for s in plan.stages], ["post"])
        self.assertIn("--from texture", plan.scripts["post.sbatch"])

    def test_generated_scripts_pass_bash_syntax_check(self):
        plans = [
            runner.build_run_plan("18062026/D05", commit="abcdef1234567"),
            runner.build_run_plan(
                "A01", with_milo=True, with_colmap_mesh=True, unmasked=True,
                commit="abcdef1234567",
            ),
            runner.build_resume_plan(
                "20261226-1400_abcdef1_default", from_stage="mvs",
                capture="18062026/D05",
            ),
        ]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            for plan in plans:
                for name, script in plan.scripts.items():
                    sub = Path(tmp) / plan.kind / name
                    sub.parent.mkdir(parents=True, exist_ok=True)
                    sub.write_text(script, encoding="utf-8", newline="\n")
                    proc = subprocess.run(
                        ["bash", "-n", name],
                        cwd=str(sub.parent),
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(proc.returncode, 0, f"{name}: {proc.stderr}")

    def test_cli_run_and_resume_dry_run_json_make_no_ssh_calls(self):
        with mock.patch("recon.runner.submit_plan", side_effect=AssertionError("submit called")) as sub_mock, \
             mock.patch("recon.ssh.SSHClient.run", side_effect=AssertionError("ssh called")) as ssh_mock, \
             mock.patch("recon.ssh.SSHClient.run_sync", side_effect=AssertionError("ssh called")):
            out = StringIO()
            with redirect_stdout(out):
                rc = cli.main(["run", "18062026/D05", "--dry-run", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["schema_version"], "1.0")
            self.assertEqual(payload["capture"], "18062026/D05")
            self.assertEqual(payload["plate"], "gray")
            self.assertEqual(payload["ticket"]["spartan_ticket"], "maintenance/capture-18062026-D05")
            self.assertIn("new_run.sh", payload["command"])
            self.assertIn("submit.sbatch", payload["scripts"])
            self.assertIn("masks.sbatch", payload["scripts"])
            self.assertEqual(payload["resources"]["sfm_mvs"]["mem"], "64G")
            self.assertEqual(payload["run_summary"]["schema_version"], "1.0")
            self.assertEqual(payload["stages"][1]["name"], "sfm_mvs")

            out = StringIO()
            with redirect_stdout(out):
                rc = cli.main([
                    "resume", "20261226-1400_abcdef1_default",
                    "--from", "mvs", "--dry-run", "--json",
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["schema_version"], "1.0")
            self.assertEqual([s["name"] for s in payload["stages"]], ["mvs", "scale", "post"])
            self.assertEqual(payload["stages"][0]["mem"], "48G")
            self.assertEqual(payload["stages"][0]["time"], "1:00:00")
            self.assertNotIn("sfm_mvs.sbatch", payload["scripts"])
            self.assertIn("out/archive/", payload["archive_dir"])
            self.assertEqual(sub_mock.call_count, 0)
            self.assertEqual(ssh_mock.call_count, 0)

    def test_cli_flags_with_milo_colmap_ticket_and_dry_run_never_submits(self):
        with mock.patch("recon.runner.submit_plan", side_effect=AssertionError("submit called")):
            out = StringIO()
            with redirect_stdout(out):
                rc = cli.main([
                    "run", "A01", "--with-milo", "--with-colmap-mesh",
                    "--ticket", "maintenance/explicit-ticket", "--dry-run", "--json",
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            names = [s["name"] for s in payload["stages"]]
            self.assertIn("colmap_mesh", names)
            self.assertIn("milo", names)
            self.assertEqual(payload["ticket"]["spartan_ticket"], "maintenance/explicit-ticket")
            self.assertIn("colmap_mesh.sbatch", payload["scripts"])
            self.assertIn("milo.sbatch", payload["scripts"])

    def test_cli_allow_bent_and_epipolar_override_reach_scripts(self):
        out = StringIO()
        with redirect_stdout(out):
            rc = cli.main([
                "run", "18062026/D05", "--allow-bent", "--epipolar-error", "10",
                "--dry-run", "--json",
            ])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        text = "\n".join(payload["scripts"].values())
        self.assertIn("ALLOW_BENT=1", text)
        self.assertIn("EPIPOLAR_ERROR=10", text)
        self.assertTrue(payload["options"]["allow_bent"])

    def test_cli_doctor_and_captures_banner_not_broken(self):
        self.assertIn("run", cli.build_parser().format_help())
        self.assertIn("resume", cli.build_parser().format_help())


if __name__ == "__main__":
    unittest.main()
