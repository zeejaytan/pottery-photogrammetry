"""Unit tests for recon schemas, atomic writes, SSH client, doctor and captures."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from recon import captures, cli, config, doctor, schemas, ssh


def run_summary_example():
    return {
        "schema_version": "1.0",
        "run_id": "20261226-1400_abcdef1_default",
        "capture": "16062025/A01",
        "tag": "default",
        "created_utc": "2026-12-26T03:00:00Z",
        "updated_utc": "2026-12-26T06:15:00Z",
        "overall_status": "PASS",
        "git": {
            "photogrammetry_commit": "abcdef1",
            "milo_commit": "2611ac9",
        },
        "ticket": {
            "spartan_ticket": "maintenance/capture-16062025-A01",
            "capture_ticket": "capture/16062025-A01",
        },
        "paths": {
            "run_dir": "/runs/20261226-1400_abcdef1_default",
            "work_dir": "/runs/20261226-1400_abcdef1_default/work",
            "images_dir": "/data/Rabati2025/16062025/A01",
            "records_dir": "/runs/20261226-1400_abcdef1_default/out/records",
            "renders_dir": "/runs/20261226-1400_abcdef1_default/out/renders",
            "sherds_dir": "/runs/20261226-1400_abcdef1_default/work/patched",
        },
        "options": {
            "plate": "auto",
            "with_milo": False,
            "with_colmap_mesh": False,
            "unmasked": False,
            "epipolar_error": 4,
            "allow_bent": False,
            "from_stage": "masks",
        },
        "stages": {
            "masks": {
                "job_id": "37700001",
                "state": "COMPLETED",
                "exit_code": "0:0",
                "started_utc": "2026-12-26T03:00:00Z",
                "finished_utc": "2026-12-26T03:07:18Z",
                "elapsed_s": 438,
                "gate_status": "PASS",
                "gate_messages": [],
                "artifacts": [],
            },
            "sfm_mvs": {"job_id": "37700002", "state": "COMPLETED", "exit_code": "0:0"},
            "scale": {"job_id": "37700003", "state": "COMPLETED", "exit_code": "0:0"},
            "post": {"job_id": "37700004", "state": "COMPLETED", "exit_code": "0:0"},
        },
        "scale": {
            "mode": "blue",
            "accepted": True,
            "mm_per_unit": 394.945145,
            "source": "blue base plate",
            "caveat": "precision ~1%",
            "disagreement_pct": 0.4,
            "sparse_rejected_pct": 7.16,
            "sidecar_path": "/runs/x/work/mesh_mm/scene_refined_mesh_mm.scale.json",
        },
        "defects": {
            "patch_exit_code": 0,
            "n_components": 11,
            "n_sherds": 10,
            "n_plate_components": 1,
            "total_kept": 31,
            "total_repaired": 30,
            "total_failed": 0,
            "total_rolled_back": 0,
            "total_skipped_magenta": 25,
            "n_non_watertight_sherds": 0,
            "n_duplicate_face_sherds": 0,
        },
    }


def qa_manifest_example():
    return {
        "schema_version": "1.0",
        "run_id": "20261226-1400_abcdef1_default",
        "capture": "16062025/A01",
        "overall_badge": "PASS",
        "scene_renders": {
            "camera_ring": "out/renders/camera_ring.png",
            "sam3_overlays": "out/renders/sam3_overlays.png",
            "plate_fit": ["out/renders/plate_fit.png"],
            "scene_photo_overview": "out/renders/scene_photo_overview.png",
        },
        "sherds": [
            {
                "sherd_id": "sherd_02",
                "stem": "sherd_02_comp001",
                "is_plate_guess": False,
                "role_guess": "SHERD",
                "badge": "PASS",
                "badge_reasons": [],
                "before_ply": "work/split_sherds_mm/sherd_02_comp001.ply",
                "patched_ply": "work/patched/sherd_02_comp001_patched.ply",
                "scale_json": "work/patched/sherd_02_comp001_patched.scale.json",
                "patch_json": "work/patched/sherd_02_comp001_patched.json",
                "vertices_before": 100,
                "faces_before": 180,
                "vertices_after": 120,
                "faces_after": 200,
                "watertight_before": False,
                "watertight_after": True,
                "non_manifold_edges": 0,
                "duplicate_faces": 0,
                "extent_mm": [40.0, 50.0, 12.0],
                "seed_mode": "texture_magenta",
                "mag_faces": 0,
                "n_kept_defects": 0,
                "n_repaired": 0,
                "n_failed": 0,
                "n_rolled_back": 0,
                "patch_quality": {
                    "interior_vertices": 0,
                    "chord_vertices": 0,
                    "new_edge_med_mm": 0.0,
                    "new_edge_p90_mm": 0.0,
                    "new_edge_max_mm": 0.0,
                    "fold120_chord": 0,
                    "fold120_away": 0,
                    "dihedral_p90_chord_deg": 0.0,
                    "dihedral_p90_away_deg": 0.0,
                },
                "renders": {
                    "overview": "out/renders/overview_sherd_02.png",
                    "kept_closeups": [],
                    "skipped_closeups": [],
                    "dark_luma_closeups": [],
                },
            }
        ],
        "visual_qa_bundle": None,
    }


def qa_review_example():
    return {
        "schema_version": "1.0",
        "run_id": "20261226-1400_abcdef1_default",
        "verdict": "accept",
        "human_note": "clean sherds",
        "sherd_notes": {"sherd_02": "check rim cap in MeshLab"},
        "role_overrides": {"sherd_01": "PLATE"},
        "updated_utc": "2026-12-26T07:00:00Z",
        "synced_to_index_utc": None,
    }


def doctor_output(**overrides):
    values = {
        "photogrammetry_clean": "1",
        "milo_ok": "1",
        "milo_sha": "2611ac9abcdef0123456789abcdef0123456789a",
        "colmap": "1",
        "openmvs": "1",
        "openmvs_cpu_interface": "1",
        "openmvs_cpu_texture": "1",
        "sam3_python": "1",
        "pipeline_python": "1",
        "hf_cache": "1",
        "inode_pct": "50",
    }
    values.update(overrides)
    lines = [doctor.DOCTOR_BEGIN]
    lines.extend(f"{key}={value}" for key, value in values.items())
    lines.append(doctor.DOCTOR_END)
    return "\n".join(lines) + "\n"


CAPTURE_OUTPUT = "\n".join(
    [
        captures.CAPTURES_BEGIN,
        "CAPTURE\tA01\t12",
        "CAPTURE\t03072025/M04\t120",
        "CAPTURE\t18062026/D05\t160",
        "RUN\t20261225-1600_7de3fe1_smoke-M04\t03072025/M04",
        "RUN\t20261225-1600_7de3fe1_smoke-D05\t18062026/D05",
        "RUN\t20261226-1700_a35aba8_d05-tidy\t18062026/D05",
        captures.CAPTURES_END,
    ]
) + "\n"


class FakeClock:
    def __init__(self, start=100.0):
        self.now = start
        self.sleeps = []

    def time(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeSSHResult:
    pass


class SchemasTests(unittest.TestCase):
    def test_run_summary_validates_schema_v1(self):
        summary = schemas.RunSummary.model_validate(run_summary_example())
        self.assertEqual(summary.schema_version, "1.0")
        self.assertEqual(summary.overall_status, "PASS")
        self.assertEqual(summary.git.photogrammetry_commit, "abcdef1")
        self.assertEqual(summary.git.milo_commit, "2611ac9")
        self.assertEqual(summary.ticket.spartan_ticket, "maintenance/capture-16062025-A01")
        self.assertEqual(summary.ticket.capture_ticket, "capture/16062025-A01")
        self.assertEqual(summary.stages["masks"].exit_code, "0:0")
        self.assertEqual(summary.stages["masks"].elapsed_s, 438)
        self.assertEqual(summary.scale.mode, "blue")
        self.assertTrue(summary.scale.accepted)
        self.assertAlmostEqual(summary.defects.total_kept, 31)

    def test_run_summary_rejects_bad_schema_version_and_enum(self):
        bad = run_summary_example()
        bad["schema_version"] = "2.0"
        with self.assertRaises(ValidationError):
            schemas.RunSummary.model_validate(bad)
        bad = run_summary_example()
        bad["overall_status"] = "GOOD"
        with self.assertRaises(ValidationError):
            schemas.RunSummary.model_validate(bad)

    def test_qa_manifest_validates_schema_v1(self):
        manifest = schemas.QAManifest.model_validate(qa_manifest_example())
        self.assertEqual(manifest.schema_version, "1.0")
        self.assertEqual(manifest.overall_badge, "PASS")
        self.assertEqual(len(manifest.sherds), 1)
        sherd = manifest.sherds[0]
        self.assertEqual(sherd.sherd_id, "sherd_02")
        self.assertEqual(sherd.role_guess, "SHERD")
        self.assertTrue(sherd.watertight_after)
        self.assertEqual(sherd.patch_quality.new_edge_max_mm, 0.0)
        self.assertEqual(sherd.renders.overview, "out/renders/overview_sherd_02.png")

    def test_qa_manifest_rejects_bad_badge_and_role(self):
        bad = qa_manifest_example()
        bad["sherds"][0]["badge"] = "OK"
        with self.assertRaises(ValidationError):
            schemas.QAManifest.model_validate(bad)
        bad = qa_manifest_example()
        bad["sherds"][0]["role_guess"] = "BASE"
        with self.assertRaises(ValidationError):
            schemas.QAManifest.model_validate(bad)

    def test_qa_review_and_doctor_and_capture_models(self):
        review = schemas.QAReview.model_validate(qa_review_example())
        self.assertEqual(review.verdict, "accept")
        self.assertEqual(review.role_overrides, {"sherd_01": "PLATE"})
        bad = qa_review_example()
        bad["verdict"] = "maybe"
        with self.assertRaises(ValidationError):
            schemas.QAReview.model_validate(bad)

        report = schemas.DoctorReport(
            overall_status="WARN",
            ssh_ok=True,
            checks=[schemas.DoctorCheck(name="inode_quota", status="WARN", detail="80%")],
        )
        self.assertEqual(report.exit_code, 0)
        self.assertTrue(report.ok)
        fail_report = schemas.DoctorReport(
            overall_status="FAIL",
            checks=[schemas.DoctorCheck(name="colmap", status="FAIL", detail="missing")],
        )
        self.assertEqual(fail_report.exit_code, 1)
        with self.assertRaises(ValidationError):
            schemas.DoctorCheck(name="x", status="SKIP")

        info = schemas.CaptureInfo(
            capture="18062026/D05",
            photo_count=160,
            plate_guess="gray",
            previous_runs=["r1"],
            date="18062026",
            tree="D05",
        )
        self.assertEqual(info.plate_guess, "gray")

    def test_atomic_write_json_writes_atomically_and_leaves_no_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "run_summary.json"
            model = schemas.RunSummary.model_validate(run_summary_example())
            with mock.patch("recon.schemas.os.fsync", wraps=os.fsync) as fsync_mock:
                result = schemas.atomic_write_json(target, model)
            self.assertEqual(result, target)
            fsync_mock.assert_called_once()
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["schema_version"], "1.0")
            self.assertEqual([p.name for p in target.parent.iterdir()], ["run_summary.json"])

            schemas.atomic_write_json(target, {"schema_version": "1.0", "ok": True})
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8")),
                {"schema_version": "1.0", "ok": True},
            )
            self.assertEqual([p.name for p in target.parent.iterdir()], ["run_summary.json"])

    def test_atomic_write_json_cleans_temp_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "x.json"
            with mock.patch("recon.schemas.os.replace", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    schemas.atomic_write_json(target, {"a": 1})
            self.assertEqual(list(Path(tmp).iterdir()), [])


class SSHClientTests(unittest.TestCase):
    def test_command_is_one_shot_ssh_bash_and_script_is_lf_only(self):
        seen = []
        client = ssh.SSHClient(runner=lambda script: seen.append(script) or {"returncode": 0, "stdout": "OK"})
        result = asyncio.run(client.run("echo one\r\necho two\r\n"))
        self.assertTrue(result.ok)
        self.assertEqual(ssh.build_ssh_command("spartan"), ["ssh", "spartan", "bash -s"])
        self.assertEqual(seen, ["echo one\necho two\n"])
        self.assertNotIn("\r", seen[0])

    def test_default_runner_passes_lf_only_bytes_to_one_shot_ssh(self):
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return subprocess.CompletedProcess(cmd, 0, b"ok\n", b"")

        with mock.patch("recon.ssh.subprocess.run", side_effect=fake_run):
            result = ssh.SSHClient().run_sync("echo a\r\necho b\r\n")
        self.assertTrue(result.ok)
        self.assertEqual(captured["cmd"], ["ssh", "spartan", "bash -s"])
        self.assertEqual(captured["kwargs"]["input"], b"echo a\necho b\n")
        self.assertNotIn(b"\r", captured["kwargs"]["input"])
        self.assertNotIn("text", captured["kwargs"])

    def test_asyncio_lock_serializes_and_enforces_three_second_cooldown(self):
        clock = FakeClock()
        state = {"active": 0, "max_active": 0}

        async def runner(script):
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
            await asyncio.sleep(0)
            state["active"] -= 1
            return {"returncode": 0, "stdout": script}

        client = ssh.SSHClient(runner=runner, clock=clock.time, sleep=clock.sleep)

        async def scenario():
            await asyncio.gather(client.run("a"), client.run("b"), client.run("c"))

        asyncio.run(scenario())
        self.assertEqual(client.call_count, 3)
        self.assertEqual(state["max_active"], 1)
        gaps = [b - a for a, b in zip(client.call_times, client.call_times[1:])]
        self.assertTrue(all(gap >= 3.0 for gap in gaps), gaps)
        self.assertEqual(clock.sleeps, [3.0, 3.0])

    def test_kex_backoff_sequence_and_reset_on_success(self):
        clock = FakeClock()
        kex = {
            "returncode": 255,
            "stdout": "",
            "stderr": "ssh: connect to host spartan port 22: kex_exchange_identification: Connection closed by remote host\n",
        }
        ok = {"returncode": 0, "stdout": "OK\n", "stderr": ""}
        responses = [kex, kex, kex, kex, ok, kex]
        client = ssh.SSHClient(runner=lambda script: responses.pop(0), clock=clock.time, sleep=clock.sleep)

        async def scenario():
            delays = []
            for _ in range(4):
                result = await client.run("echo probe")
                self.assertTrue(result.rate_limited)
                self.assertFalse(result.ok)
                self.assertEqual(result.error, "rate_limited")
                self.assertEqual(result.status, "rate_limited")
                delays.append(result.retry_after_s)
                self.assertEqual(result.to_dict()["retry_after_s"], result.retry_after_s)
                clock.now += result.retry_after_s
            self.assertEqual(delays, [15, 30, 60, 120])
            success = await client.run("echo probe")
            self.assertTrue(success.ok)
            again = await client.run("echo probe")
            self.assertTrue(again.rate_limited)
            self.assertEqual(again.retry_after_s, 15)
            return client.call_count

        count = asyncio.run(scenario())
        self.assertEqual(count, 6)

    def test_disk_cache_hit_and_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = FakeClock()
            calls = []

            def runner(script):
                calls.append(script)
                return {"returncode": 0, "stdout": "cached-value\n"}

            client = ssh.SSHClient(runner=runner, clock=clock.time, sleep=clock.sleep, cache_dir=tmp)
            first = asyncio.run(client.run("echo cache", cache_key="probe"))
            self.assertTrue(first.ok)
            cache_file = Path(tmp) / "probe.json"
            self.assertTrue(cache_file.exists())
            self.assertEqual(json.loads(cache_file.read_text(encoding="utf-8"))["stdout"], "cached-value\n")
            second = asyncio.run(client.run("echo cache", cache_key="probe"))
            self.assertTrue(second.cached)
            self.assertEqual(second.stdout, "cached-value\n")
            self.assertEqual(len(calls), 1)
            third = asyncio.run(client.run("echo cache", cache_key="probe", refresh=True))
            self.assertFalse(third.cached)
            self.assertEqual(len(calls), 2)

    def test_rate_limited_result_is_not_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ssh.SSHClient(
                runner=lambda script: {"returncode": 255, "stderr": "kex_exchange_identification"},
                cache_dir=tmp,
            )
            result = asyncio.run(client.run("echo x", cache_key="probe"))
            self.assertTrue(result.rate_limited)
            self.assertFalse((Path(tmp) / "probe.json").exists())

    def test_default_cache_root_matches_artifacts_recon_cache(self):
        expected = config.REPO_ROOT / "artifacts" / "recon" / ".cache"
        self.assertEqual(config.LOCAL_CACHE_DIR, expected)
        self.assertEqual(config.LOCAL_CACHE_DIR.parts[-3:], ("artifacts", "recon", ".cache"))


class DoctorTests(unittest.TestCase):
    def test_script_contains_all_required_checks(self):
        script = doctor.build_doctor_script()
        for needle in [
            "tools/sfm-4.2.1/bin/colmap",
            "tools/openmvs-2.4.0-colmap4.2.1/bin/OpenMVS",
            "tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/InterfaceCOLMAP",
            "tools/openmvs-2.4.0-colmap4.2.1-cpu/bin/TextureMesh",
            "tools/sam3/bin/python",
            "Photogrammetry/envs/pipeline/bin/python",
            "MILo/hf_cache/hub",
            "df --output=ipcent",
            "status --porcelain",
            config.MILO_MIN_COMMIT,
            doctor.DOCTOR_BEGIN,
            doctor.DOCTOR_END,
        ]:
            self.assertIn(needle, script)
        self.assertNotIn("nohup", script)

    def test_all_pass_exit_zero_and_reports_tools(self):
        report = doctor.parse_doctor_output(doctor_output())
        self.assertEqual(report.overall_status, "PASS")
        self.assertEqual(report.exit_code, 0)
        self.assertTrue(report.ssh_ok)
        statuses = {check.name: check.status for check in report.checks}
        for name in [
            "ssh",
            "photogrammetry_clean",
            "milo_commit",
            "colmap",
            "openmvs",
            "openmvs_cpu_interface",
            "openmvs_cpu_texture",
            "sam3_python",
            "pipeline_python",
            "hf_cache",
            "inode_quota",
        ]:
            self.assertEqual(statuses.get(name), "PASS", name)
        milo = next(check for check in report.checks if check.name == "milo_commit")
        self.assertIn("2611ac9", milo.value)
        self.assertIn("2611ac9", milo.detail)

    def test_inode_quota_thresholds_warn_and_fail(self):
        warn80 = doctor.parse_doctor_output(doctor_output(inode_pct="80"))
        self.assertEqual(warn80.overall_status, "WARN")
        self.assertEqual(warn80.exit_code, 0)
        self.assertEqual(
            next(c for c in warn80.checks if c.name == "inode_quota").status, "WARN"
        )
        warn949 = doctor.parse_doctor_output(doctor_output(inode_pct="94.9"))
        self.assertEqual(warn949.overall_status, "WARN")
        self.assertEqual(warn949.exit_code, 0)
        pass79 = doctor.parse_doctor_output(doctor_output(inode_pct="79.9"))
        self.assertEqual(pass79.overall_status, "PASS")
        fail95 = doctor.parse_doctor_output(doctor_output(inode_pct="95"))
        self.assertEqual(fail95.overall_status, "FAIL")
        self.assertEqual(fail95.exit_code, 1)
        self.assertEqual(
            next(c for c in fail95.checks if c.name == "inode_quota").status, "FAIL"
        )

    def test_milo_below_min_commit_or_missing_fails_with_sha(self):
        below = doctor.parse_doctor_output(
            doctor_output(milo_ok="0", milo_sha="2320f16abcdef")
        )
        self.assertEqual(below.overall_status, "FAIL")
        self.assertEqual(below.exit_code, 1)
        check = next(c for c in below.checks if c.name == "milo_commit")
        self.assertEqual(check.status, "FAIL")
        self.assertIn("2320f16abcdef", check.detail)
        self.assertEqual(check.value, "2320f16abcdef")

        missing = doctor.parse_doctor_output(doctor_output(milo_ok="0", milo_sha=""))
        self.assertEqual(missing.overall_status, "FAIL")
        check = next(c for c in missing.checks if c.name == "milo_commit")
        self.assertIn("missing", check.detail)

    def test_missing_tool_or_dirty_checkout_fails(self):
        for key in [
            "colmap",
            "openmvs",
            "openmvs_cpu_interface",
            "openmvs_cpu_texture",
            "sam3_python",
            "pipeline_python",
            "hf_cache",
        ]:
            report = doctor.parse_doctor_output(doctor_output(**{key: "0"}))
            self.assertEqual(report.overall_status, "FAIL", key)
            self.assertEqual(report.exit_code, 1, key)
            self.assertEqual(next(c for c in report.checks if c.name == key).status, "FAIL")
        dirty = doctor.parse_doctor_output(doctor_output(photogrammetry_clean="0"))
        self.assertEqual(dirty.overall_status, "FAIL")
        self.assertEqual(
            next(c for c in dirty.checks if c.name == "photogrammetry_clean").status, "FAIL"
        )

    def test_rate_limited_doctor_report(self):
        report = doctor.parse_doctor_output(
            "", ssh_ok=False, rate_limited=True, retry_after_s=15
        )
        self.assertEqual(report.overall_status, "FAIL")
        self.assertTrue(report.rate_limited)
        self.assertEqual(report.retry_after_s, 15)
        ssh_check = report.checks[0]
        self.assertEqual(ssh_check.status, "FAIL")
        self.assertIn("rate limited", ssh_check.detail)

    def test_run_doctor_uses_one_batched_ssh_call(self):
        calls = []

        class FakeClient:
            async def run(self, script):
                calls.append(script)
                return ssh.SSHResult(returncode=0, stdout=doctor_output())

        report = asyncio.run(doctor.run_doctor(FakeClient()))
        self.assertEqual(len(calls), 1)
        self.assertIn(doctor.DOCTOR_BEGIN, calls[0])
        self.assertEqual(report.overall_status, "PASS")

    def test_cli_doctor_json_valid_on_pass_warn_and_fail(self):
        outputs = [doctor_output(inode_pct="50"), doctor_output(inode_pct="80"), doctor_output(inode_pct="95")]

        async def fake_run(self, script, **kwargs):
            return ssh.SSHResult(returncode=0, stdout=outputs.pop(0))

        with mock.patch.object(ssh.SSHClient, "run", fake_run):
            for expected_status, expected_rc in [("PASS", 0), ("WARN", 0), ("FAIL", 1)]:
                out = StringIO()
                with redirect_stdout(out):
                    rc = cli.main(["doctor", "--json"])
                self.assertEqual(rc, expected_rc)
                payload = json.loads(out.getvalue())
                self.assertEqual(payload["schema_version"], "1.0")
                self.assertEqual(payload["overall_status"], expected_status)
                self.assertTrue(payload["checks"])


class CapturesTests(unittest.TestCase):
    def test_detect_plate_prefixes(self):
        self.assertEqual(captures.detect_plate("03072025/M04"), "blue")
        self.assertEqual(captures.detect_plate("18062026/D05"), "gray")
        self.assertEqual(captures.detect_plate("16062025/A01"), "auto")
        self.assertEqual(captures.detect_plate("A01"), "auto")

    def test_parse_captures_output(self):
        parsed = captures.parse_captures_output(CAPTURE_OUTPUT)
        self.assertTrue(parsed["complete"])
        counts = {row["capture"]: row["photo_count"] for row in parsed["captures"]}
        self.assertEqual(counts, {"A01": 12, "03072025/M04": 120, "18062026/D05": 160})
        self.assertEqual(parsed["runs"]["03072025/M04"], ["20261225-1600_7de3fe1_smoke-M04"])
        self.assertEqual(len(parsed["runs"]["18062026/D05"]), 2)

    def test_scan_captures_lists_top_level_dated_counts_plates_runs_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            async def run(self, script, **kwargs):
                calls.append(script)
                return ssh.SSHResult(returncode=0, stdout=CAPTURE_OUTPUT)

            fake = ssh.SSHClient(runner=lambda _: CAPTURE_OUTPUT)
            fake.run = run.__get__(fake, ssh.SSHClient)

            first = asyncio.run(captures.scan_captures(fake, cache_dir=tmp))
            self.assertEqual(len(calls), 1)
            self.assertFalse(first.cached)
            names = [info.capture for info in first.captures]
            self.assertEqual(names, ["03072025/M04", "18062026/D05", "A01"])
            by_name = {info.capture: info for info in first.captures}
            self.assertEqual(by_name["A01"].photo_count, 12)
            self.assertEqual(by_name["A01"].plate_guess, "auto")
            self.assertEqual(by_name["A01"].previous_runs, [])
            self.assertEqual(by_name["03072025/M04"].plate_guess, "blue")
            self.assertEqual(by_name["03072025/M04"].photo_count, 120)
            self.assertEqual(
                by_name["03072025/M04"].previous_runs,
                ["20261225-1600_7de3fe1_smoke-M04"],
            )
            self.assertEqual(by_name["18062026/D05"].plate_guess, "gray")
            self.assertEqual(by_name["18062026/D05"].date, "18062026")
            self.assertEqual(by_name["18062026/D05"].tree, "D05")
            self.assertEqual(
                by_name["18062026/D05"].previous_runs,
                [
                    "20261225-1600_7de3fe1_smoke-D05",
                    "20261226-1700_a35aba8_d05-tidy",
                ],
            )
            self.assertTrue((Path(tmp) / "captures.json").exists())

            second = asyncio.run(captures.scan_captures(fake, cache_dir=tmp))
            self.assertEqual(len(calls), 1)
            self.assertTrue(second.cached)
            self.assertEqual(second.source, "cache")
            self.assertEqual([i.capture for i in second.captures], names)

            third = asyncio.run(captures.scan_captures(fake, refresh=True, cache_dir=tmp))
            self.assertEqual(len(calls), 2)
            self.assertFalse(third.cached)

    def test_scan_captures_rate_limited_error(self):
        async def run(self, script, **kwargs):
            return ssh.SSHResult(
                returncode=255,
                error="rate_limited",
                rate_limited=True,
                retry_after_s=15,
            )

        fake = ssh.SSHClient()
        fake.run = run.__get__(fake, ssh.SSHClient)
        with tempfile.TemporaryDirectory() as tmp:
            report = asyncio.run(captures.scan_captures(fake, cache_dir=tmp))
            self.assertTrue(report.rate_limited)
            self.assertEqual(report.error, "rate_limited")
            self.assertEqual(report.retry_after_s, 15)
            self.assertEqual(report.captures, [])
            self.assertFalse((Path(tmp) / "captures.json").exists())

    @unittest.skipUnless(shutil.which("bash"), "bash required for remote script probe")
    def test_remote_capture_script_lists_captures_read_only(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            data_root = root / "Rabati2025"
            runs_dir = root / "Photogrammetry" / "runs"
            for rel in [
                "A01/one.JPG",
                "A01/two.jpg",
                "03072025/M04/img1.JPG",
                "03072025/M04/img2.JPG",
                "03072025/M04/img3.jpg",
                "18062026/D05/only.JPG",
            ]:
                path = data_root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"jpg")
            (data_root / "03072025" / "Empty").mkdir(parents=True, exist_ok=True)
            r1 = runs_dir / "20261225-1600_abc1234_smoke-M04"
            r1.mkdir(parents=True, exist_ok=True)
            (r1 / "run.json").write_text(
                json.dumps({"params": {"capture": "03072025/M04"}}), encoding="utf-8"
            )
            r2 = runs_dir / "20261226-1700_def5678_d05-tidy"
            (r2 / "out").mkdir(parents=True, exist_ok=True)
            (r2 / "out" / "run_summary.json").write_text(
                json.dumps({"capture": "18062026/D05"}), encoding="utf-8"
            )
            r3 = runs_dir / "20261226-1200_abc1234_a01"
            (r3 / "out").mkdir(parents=True, exist_ok=True)
            (r3 / "out" / "run_summary.json").write_text(
                json.dumps({"capture": "A01"}), encoding="utf-8"
            )
            before = sorted(str(p.relative_to(data_root)) for p in data_root.rglob("*"))
            script = captures.build_captures_script(
                "Rabati2025", "Photogrammetry/runs"
            )
            proc = subprocess.run(
                ["bash"],
                input=script.encode("utf-8"),
                capture_output=True,
                cwd=str(root),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
            after = sorted(str(p.relative_to(data_root)) for p in data_root.rglob("*"))
            self.assertEqual(before, after)
            parsed = captures.parse_captures_output(
                proc.stdout.decode("utf-8", "replace")
            )
            self.assertTrue(parsed["complete"])
            counts = {row["capture"]: row["photo_count"] for row in parsed["captures"]}
            self.assertEqual(
                counts,
                {"A01": 2, "03072025/M04": 3, "18062026/D05": 1},
            )
            self.assertEqual(
                parsed["runs"],
                {
                    "03072025/M04": ["20261225-1600_abc1234_smoke-M04"],
                    "18062026/D05": ["20261226-1700_def5678_d05-tidy"],
                    "A01": ["20261226-1200_abc1234_a01"],
                },
            )

    def test_cli_captures_json_uses_cache_unless_refresh_and_valid_on_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            async def fake_run(self, script, **kwargs):
                calls.append(script)
                return ssh.SSHResult(returncode=0, stdout=CAPTURE_OUTPUT)

            with mock.patch.dict(os.environ, {"RECON_CACHE_DIR": tmp}), mock.patch.object(
                ssh.SSHClient, "run", fake_run
            ):
                out1 = StringIO()
                with redirect_stdout(out1):
                    rc1 = cli.main(["captures", "--json"])
                self.assertEqual(rc1, 0)
                payload1 = json.loads(out1.getvalue())
                self.assertEqual(payload1["schema_version"], "1.0")
                self.assertEqual(len(payload1["captures"]), 3)
                self.assertFalse(payload1["cached"])
                self.assertEqual(len(calls), 1)

                out2 = StringIO()
                with redirect_stdout(out2):
                    rc2 = cli.main(["captures", "--json"])
                self.assertEqual(rc2, 0)
                payload2 = json.loads(out2.getvalue())
                self.assertTrue(payload2["cached"])
                self.assertEqual(payload2["source"], "cache")
                self.assertEqual(len(calls), 1)

                out3 = StringIO()
                with redirect_stdout(out3):
                    rc3 = cli.main(["captures", "--refresh", "--json"])
                self.assertEqual(rc3, 0)
                payload3 = json.loads(out3.getvalue())
                self.assertFalse(payload3["cached"])
                self.assertEqual(len(calls), 2)

        with tempfile.TemporaryDirectory() as tmp:

            async def limited_run(self, script, **kwargs):
                return ssh.SSHResult(
                    returncode=255,
                    error="rate_limited",
                    rate_limited=True,
                    retry_after_s=15,
                )

            with mock.patch.dict(os.environ, {"RECON_CACHE_DIR": tmp}), mock.patch.object(
                ssh.SSHClient, "run", limited_run
            ):
                out = StringIO()
                with redirect_stdout(out):
                    rc = cli.main(["captures", "--json"])
                self.assertEqual(rc, 1)
                payload = json.loads(out.getvalue())
                self.assertEqual(payload["schema_version"], "1.0")
                self.assertTrue(payload["rate_limited"])
                self.assertEqual(payload["captures"], [])


class PackageContractTests(unittest.TestCase):
    def test_pyproject_console_script_and_dependencies(self):
        text = (config.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('recon = "recon.cli:main"', text)
        self.assertIn('requires-python = ">=3.10"', text)
        for dep in ["pydantic>=2", "pyyaml", "fastapi", "uvicorn"]:
            self.assertIn(dep, text)


if __name__ == "__main__":
    unittest.main()
