"""Unit tests for status, tar-over-SSH fetch, qa review and index sync."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from recon import cli, config, fetch, review, schemas, ssh, status


_GIT_BASH = Path("C:/Program Files/Git/bin/bash.exe")


def _find_bash() -> str:
    if _GIT_BASH.is_file():
        return str(_GIT_BASH)
    found = shutil.which("bash")
    if not found:
        raise unittest.SkipTest("bash not available")
    return found


def _is_wsl_bash(bash_path: str) -> bool:
    norm = str(bash_path).replace("\\", "/").lower()
    return norm.endswith("/bash.exe") and ("/system32/" in norm or "/windowsapps/" in norm)


def _bash_path(path: "str | Path", bash_path: str) -> str:
    raw = path.as_posix() if isinstance(path, Path) else str(path).replace("\\", "/")
    if _is_wsl_bash(bash_path):
        match = re.match(r"^([A-Za-z]):/(.*)$", raw)
        if match:
            return f"/mnt/{match.group(1).lower()}/{match.group(2)}"
    return raw


def _run_bash(script: str, bash_path: str, *args: str):
    return subprocess.run(
        [bash_path, *args],
        input=script.encode("utf-8"),
        capture_output=True,
    )


def _summary(run_id: str) -> dict:
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "capture": "16062025/A01",
        "tag": "default",
        "created_utc": "2026-12-26T03:00:00Z",
        "updated_utc": "2026-12-26T03:05:00Z",
        "overall_status": "PENDING",
        "stages": {
            "masks": {"job_id": "101", "state": "PENDING", "gate_status": "PASS"},
            "sfm_mvs": {"job_id": "102", "state": "PENDING", "gate_status": "PASS"},
            "scale": {"job_id": "103", "state": "PENDING", "gate_status": "PASS"},
            "post": {"job_id": "104", "state": "PENDING", "gate_status": "PASS"},
        },
        "scale": {
            "mode": "blue",
            "accepted": True,
            "mm_per_unit": 394.945145,
            "source": "blue base plate",
            "disagreement_pct": 0.4,
            "sparse_rejected_pct": 7.16,
        },
        "defects": {
            "patch_exit_code": 0,
            "n_components": 11,
            "n_sherds": 10,
            "n_plate_components": 1,
            "total_kept": 31,
            "total_repaired": 30,
        },
    }


def _status_output(
    runs: list[str],
    run_id: str = "",
    summary: dict | None = None,
    *,
    qa: dict | None = None,
    squeue: str = "",
    sacct: str = "",
    inode: str = "42.0",
) -> str:
    lines = [status.STATUS_BEGIN, "RUNS_BEGIN", *runs, "RUNS_END", f"RUN_ID={run_id}"]
    if run_id:
        lines.append(f"RUN_DIR=/data/runs/{run_id}")
        lines.append("RUN_SUMMARY_BEGIN")
        if summary is not None:
            lines.append(json.dumps(summary))
        lines.append("RUN_SUMMARY_END")
        if qa is not None:
            lines += ["QA_MANIFEST_BEGIN", json.dumps(qa), "QA_MANIFEST_END"]
        lines += ["SQUEUE_BEGIN", *squeue.splitlines(), "SQUEUE_END"]
        lines += ["SACCT_BEGIN", *sacct.splitlines(), "SACCT_END"]
    lines += ["INODE_BEGIN", inode, "INODE_END", status.STATUS_END]
    return "\n".join(lines) + "\n"


class CountingSSH:
    def __init__(self, stdout: str):
        self.stdout = stdout
        self.calls: list[str] = []

    async def run(self, script: str) -> ssh.SSHResult:
        self.calls.append(script)
        return ssh.SSHResult(returncode=0, stdout=self.stdout, stderr="")


def _tar_bytes(entries: list[dict]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for entry in entries:
            info = tarfile.TarInfo(entry["name"])
            kind = entry.get("type", "file")
            if kind == "dir":
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tf.addfile(info)
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = entry.get("linkname", "../outside")
                tf.addfile(info)
            elif kind == "hardlink":
                info.type = tarfile.LNKTYPE
                info.linkname = entry.get("linkname", "../outside")
                tf.addfile(info)
            else:
                data = entry.get("data", b"")
                if isinstance(data, str):
                    data = data.encode("utf-8")
                info.size = len(data)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class StatusTests(unittest.TestCase):
    def test_single_batched_ssh_merges_live_slurm_and_defaults_to_latest_run(self):
        older = "20261225-1000_aaaaaaa_default"
        latest = "20261226-1400_bbbbbbb_default"
        output = _status_output(
            [older, latest],
            latest,
            _summary(latest),
            qa={"schema_version": "1.0", "run_id": latest, "overall_badge": "WARN"},
            squeue="101|RUNNING|recon-masks",
            sacct="102|COMPLETED|0:0|438|2026-12-26T03:00:00|2026-12-26T03:07:18",
            inode="42.0",
        )
        client = CountingSSH(output)
        report = asyncio.run(status.get_status(client=client))
        self.assertEqual(len(client.calls), 1)
        script = client.calls[0]
        for token in ("squeue", "sacct", "out/run_summary.json", "out/qa_manifest.json", "df --output=ipcent"):
            self.assertIn(token, script)
        self.assertTrue(report.found)
        self.assertEqual(report.run_id, latest)
        self.assertEqual(report.latest_run_id, latest)
        self.assertEqual(report.stages["masks"].state, "RUNNING")
        self.assertEqual(report.stages["sfm_mvs"].state, "COMPLETED")
        self.assertEqual(report.stages["sfm_mvs"].exit_code, "0:0")
        self.assertEqual(report.stages["sfm_mvs"].elapsed_s, 438)
        self.assertEqual(report.overall_status, "RUNNING")
        self.assertEqual(report.inode_quota_pct, 42.0)
        self.assertIsNotNone(report.qa_manifest)
        text = status.format_status_report(report)
        for label in (
            "1. Masks",
            "2. Camera solve",
            "3. Dense mesh",
            "4. Scale",
            "5. Texture / split / patch / QA",
            "Scale provenance",
            "Defects",
            "inode quota",
            "394.945145",
        ):
            self.assertIn(label, text)

    def test_cli_status_zero_runs_plain_message_and_valid_json(self):
        output = _status_output([], "", inode="")
        async def fake_run(self, script):
            return ssh.SSHResult(returncode=0, stdout=output, stderr="")
        with mock.patch.object(ssh.SSHClient, "run", fake_run):
            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["status", "--json"])
            self.assertEqual(rc, 0)
            doc = json.loads(buf.getvalue())
            self.assertEqual(doc["schema_version"], "1.0")
            self.assertFalse(doc["found"])
            self.assertEqual(doc["runs"], [])
        with mock.patch.object(ssh.SSHClient, "run", fake_run):
            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["status"])
            self.assertEqual(rc, 0)
            self.assertIn("No runs found", buf.getvalue())

    def test_invalid_run_id_rejected_for_status(self):
        with self.assertRaises(ValueError):
            asyncio.run(status.get_status("..", client=CountingSSH("")))

    def test_superseded_sfm_mvs_and_preresume_sfm_do_not_clobber_overall_status(self):
        run_id = "20261227-0126_02f3909_default"
        # Case 1: D04-like — sfm_mvs CANCELLED, sfm FAILED (old gate), mvs/scale/post COMPLETED, NEEDS_EYE.
        s1 = _summary(run_id)
        s1["overall_status"] = "NEEDS_EYE"
        s1["stages"] = {
            "masks": {"job_id": "10", "state": "PENDING", "gate_status": "PASS", "gate_messages": [], "artifacts": []},
            "sfm_mvs": {"job_id": "11", "state": "PENDING", "gate_status": "PASS", "gate_messages": [], "artifacts": []},
            "sfm": {"job_id": "12", "state": "PENDING", "gate_status": "PASS", "gate_messages": [], "artifacts": []},
            "mvs": {"job_id": "13", "state": "PENDING", "gate_status": "PASS", "gate_messages": [], "artifacts": []},
            "scale": {"job_id": "14", "state": "PENDING", "gate_status": "PASS", "gate_messages": [], "artifacts": []},
            "post": {"job_id": "15", "state": "COMPLETED", "exit_code": 0, "gate_status": "NEEDS_EYE", "gate_messages": [], "artifacts": []},
        }
        sacct_d04 = "\n".join([
            "10|COMPLETED|0:0|349|2026-12-27T01:00:00|2026-12-27T01:05:49",
            "11|CANCELLED by 18130|0:0|0|None|None",
            "12|FAILED|1:0|1120|2026-12-28T01:16:01|2026-12-28T01:34:41",
            "13|COMPLETED|0:0|936|2026-12-28T04:56:12|2026-12-28T05:11:48",
            "14|COMPLETED|0:0|49|2026-12-28T08:39:49|2026-12-28T08:40:38",
            "15|COMPLETED|0:0|898|2026-12-28T09:00:15|2026-12-28T09:15:13",
        ])
        r1 = status.parse_status_output(_status_output([run_id], run_id, s1, sacct=sacct_d04))
        self.assertEqual(r1.overall_status, "NEEDS_EYE")
        self.assertEqual(r1.stages["sfm_mvs"].state, "CANCELLED by 18130")
        self.assertEqual(r1.stages["mvs"].state, "COMPLETED")
        self.assertEqual(r1.stages["post"].state, "COMPLETED")

        # Case 2: A04-like — sfm_mvs CANCELLED, standalone sfm/mvs/scale/post COMPLETED, PASS.
        s2 = _summary(run_id)
        s2["overall_status"] = "PASS"
        s2["stages"] = {
            "sfm_mvs": {"job_id": "21", "state": "PENDING", "gate_status": "PASS", "gate_messages": [], "artifacts": []},
            "sfm": {"job_id": "22", "state": "PENDING", "gate_status": "PASS", "gate_messages": [], "artifacts": []},
            "mvs": {"job_id": "23", "state": "PENDING", "gate_status": "PASS", "gate_messages": [], "artifacts": []},
            "post": {"job_id": None, "state": "COMPLETED", "exit_code": 0, "gate_status": "PASS", "gate_messages": [], "artifacts": []},
        }
        sacct_a04 = "\n".join([
            "21|CANCELLED|0:0|0|None|None",
            "22|COMPLETED|0:0|449|2026-12-28T02:35:28|2026-12-28T02:42:57",
            "23|COMPLETED|0:0|1182|2026-12-28T05:11:51|2026-12-28T05:31:33",
        ])
        r2 = status.parse_status_output(_status_output([run_id], run_id, s2, sacct=sacct_a04))
        self.assertEqual(r2.overall_status, "PASS")

        # Case 3: Genuine active failure — mvs FAILED, no completed post -> FAILED.
        s3 = _summary(run_id)
        s3["overall_status"] = "PENDING"
        s3["stages"] = {
            "sfm": {"job_id": "31", "state": "PENDING", "gate_status": "PASS", "gate_messages": [], "artifacts": []},
            "mvs": {"job_id": "32", "state": "PENDING", "gate_status": "PASS", "gate_messages": [], "artifacts": []},
        }
        sacct_fail = "\n".join([
            "31|COMPLETED|0:0|449|2026-12-28T02:35:28|2026-12-28T02:42:57",
            "32|FAILED|1:0|120|2026-12-28T05:11:51|2026-12-28T05:13:51",
        ])
        r3 = status.parse_status_output(_status_output([run_id], run_id, s3, sacct=sacct_fail))
        self.assertEqual(r3.overall_status, "FAILED")
        with self.assertRaises(ValueError):
            asyncio.run(status.get_status("a/b", client=CountingSSH("")))
        buf = StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["status", "..", "--json"])
        self.assertNotEqual(rc, 0)
        json.loads(buf.getvalue())


class FetchTests(unittest.TestCase):
    def test_fetch_single_tar_stream_preserves_local_qa_review(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        run_dir = tmp / "run1"
        run_dir.mkdir(parents=True)
        existing_review = '{"schema_version": "1.0", "run_id": "run1", "verdict": "accept"}\n'
        (run_dir / "qa_review.json").write_text(existing_review, encoding="utf-8")
        archive = _tar_bytes([
            {"name": "out/run_summary.json", "data": json.dumps(_summary("run1"))},
            {"name": "out/qa_manifest.json", "data": "{}"},
            {"name": "out/renders/overview.png", "data": b"PNG"},
            {"name": "work/patched/sherd_01_comp001.ply", "data": b"ply"},
            {"name": "work/patched/sherd_01_comp001.scale.json", "data": "{}"},
            {"name": "work/split_sherds_mm/sherd_01_comp001.ply", "data": b"ply"},
            {"name": "qa_review.json", "data": '{"verdict": "reject"}'},
        ])
        calls: list[str] = []

        def runner(script: str):
            calls.append(script)
            return {"returncode": 0, "stdout": archive, "stderr": ""}

        result = fetch.fetch_run("run1", runner=runner, artifacts_root=tmp)
        self.assertEqual(len(calls), 1)
        script = calls[0]
        for token in (
            "tar", "out/run_summary.json", "out/qa_manifest.json", "out/renders",
            "work/patched", "work/split_sherds_mm", "sherd_",
        ):
            self.assertIn(token, script)
        self.assertTrue(result["ok"])
        self.assertEqual((run_dir / "qa_review.json").read_text(encoding="utf-8"), existing_review)
        self.assertIn("qa_review.json", result["skipped"])
        self.assertTrue((run_dir / "out" / "run_summary.json").is_file())
        self.assertTrue((run_dir / "work" / "patched" / "sherd_01_comp001.ply").is_file())
        self.assertTrue((run_dir / "work" / "split_sherds_mm" / "sherd_01_comp001.ply").is_file())
        self.assertTrue((run_dir / "out" / "renders" / "overview.png").is_file())

    def test_malicious_tar_members_rejected_before_extraction(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        bad_entries = [
            {"name": "../escape.txt", "data": b"bad"},
            {"name": "/etc/passwd", "data": b"bad"},
            {"name": "C:/evil.txt", "data": b"bad"},
            {"name": "../..\\escape.txt", "data": b"bad"},
            {"name": "link", "type": "symlink", "linkname": "../../outside"},
            {"name": "hard", "type": "hardlink", "linkname": "../outside"},
        ]
        for entry in bad_entries:
            data = _tar_bytes([
                {"name": "good.txt", "data": b"good"},
                entry,
            ])
            dest = tmp / "extract"
            with self.assertRaises(ValueError):
                fetch.extract_tar_bytes(data, dest)
            self.assertFalse((dest / "good.txt").exists())
            self.assertFalse((tmp / "escape.txt").exists())
        evil = tmp / "outside_should_not_exist"
        self.assertFalse(evil.exists())

    def test_invalid_fetch_run_id_rejected_cleanly(self):
        with self.assertRaises(ValueError):
            fetch.fetch_run("..", runner=lambda script: b"")
        with self.assertRaises(ValueError):
            fetch.fetch_run("a/b", runner=lambda script: b"")
        buf = StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["fetch", "..", "--json"])
        self.assertNotEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertFalse(doc["ok"])

    def test_cli_fetch_json_contract(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        archive = _tar_bytes([{"name": "out/run_summary.json", "data": "{}"}])
        with mock.patch.object(fetch, "subprocess") as sp, \
             mock.patch.object(config, "LOCAL_ARTIFACTS_ROOT", tmp):
            sp.run.return_value = subprocess.CompletedProcess([], 0, archive, b"")
            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["fetch", "run1", "--json"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["run_id"], "run1")
        self.assertTrue((tmp / "run1" / "out" / "run_summary.json").is_file())


class ReviewTests(unittest.TestCase):
    def test_save_and_load_review_atomic_and_synced_untouched(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        qa = schemas.QAReview(
            run_id="run1",
            verdict="accept",
            human_note="looks good",
            sherd_notes={"sherd_01": "check rim"},
            role_overrides={"sherd_01": "PLATE"},
        )
        with mock.patch.object(review, "stage_visual_qa", side_effect=AssertionError("not on save")):
            saved = review.save_review(qa, artifacts_root=tmp)
        self.assertIsNone(saved.synced_to_index_utc)
        path = review.review_path("run1", tmp)
        self.assertTrue(path.is_file())
        self.assertEqual(path.read_text(encoding="utf-8").count('"schema_version": "1.0"'), 1)
        leftovers = [p.name for p in path.parent.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])
        loaded = review.load_review("run1", artifacts_root=tmp)
        self.assertEqual(loaded.verdict, "accept")
        self.assertEqual(loaded.human_note, "looks good")
        self.assertEqual(loaded.sherd_notes, {"sherd_01": "check rim"})
        self.assertEqual(loaded.role_overrides, {"sherd_01": "PLATE"})
        self.assertIsNone(loaded.synced_to_index_utc)
        loaded.synced_to_index_utc = "2026-12-26T01:02:03Z"
        schemas.atomic_write_json(path, loaded.model_dump(mode="json"))
        fresh = schemas.QAReview(run_id="run1", verdict="reject", human_note="second")
        with mock.patch.object(review, "stage_visual_qa", side_effect=AssertionError("not on save")):
            saved2 = review.save_review(fresh, artifacts_root=tmp)
        self.assertEqual(saved2.synced_to_index_utc, "2026-12-26T01:02:03Z")
        self.assertEqual(saved2.verdict, "reject")
        loaded2 = review.load_review("run1", artifacts_root=tmp)
        self.assertEqual(loaded2.synced_to_index_utc, "2026-12-26T01:02:03Z")
        conflicting = schemas.QAReview(
            run_id="run1", verdict="accept", human_note="third",
            synced_to_index_utc="2099-01-01T00:00:00Z",
        )
        with mock.patch.object(review, "stage_visual_qa", side_effect=AssertionError("not on save")):
            saved3 = review.save_review(conflicting, artifacts_root=tmp)
        self.assertEqual(saved3.synced_to_index_utc, "2026-12-26T01:02:03Z")
        self.assertEqual(
            review.load_review("run1", artifacts_root=tmp).synced_to_index_utc,
            "2026-12-26T01:02:03Z",
        )
        fresh_new = schemas.QAReview(
            run_id="run2", verdict="accept", synced_to_index_utc="2099-01-01T00:00:00Z"
        )
        saved_new = review.save_review(fresh_new, artifacts_root=tmp)
        self.assertIsNone(saved_new.synced_to_index_utc)

    def test_invalid_run_id_rejected_by_review_status_and_fetch_entry_points(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        for run_id in ("..", "a/b", "a\\b"):
            with self.subTest(run_id=run_id):
                with self.assertRaises(ValueError):
                    review.load_review(run_id, artifacts_root=tmp)
                with self.assertRaises(ValueError):
                    review.save_review(
                        schemas.QAReview(run_id="valid", verdict="accept"),
                        run_id=run_id, artifacts_root=tmp,
                    )
                with self.assertRaises(ValueError):
                    review.open_run_folder(run_id, launcher=lambda _p: None, artifacts_root=tmp)
                with self.assertRaises(ValueError):
                    review.stage_visual_qa(run_id, runner=lambda _c: {"returncode": 0}, artifacts_root=tmp)
                with self.assertRaises(ValueError):
                    review.sync_verdict_to_index(run_id, runner=lambda _s: {"returncode": 0}, artifacts_root=tmp)
                with self.assertRaises(ValueError):
                    asyncio.run(status.get_status(run_id, client=CountingSSH("")))
                with self.assertRaises(ValueError):
                    fetch.fetch_run(run_id, runner=lambda _s: b"")

    def test_open_run_folder_injectable_launcher(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        seen: list[str] = []
        path = review.open_run_folder("run1", artifacts_root=tmp, launcher=seen.append)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0], path)
        self.assertTrue(Path(path).is_dir())
        self.assertTrue(path.replace("\\", "/").endswith("/run1"))

    def test_stage_visual_qa_on_demand_pair_and_single(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        art = tmp / "artifacts"
        vqa = tmp / "visual-qa"
        run_dir = art / "run1"
        (run_dir / "out").mkdir(parents=True)
        (run_dir / "work" / "patched").mkdir(parents=True)
        (run_dir / "work" / "split_sherds_mm").mkdir(parents=True)
        before = run_dir / "work" / "split_sherds_mm" / "sherd_01_comp001.ply"
        patched = run_dir / "work" / "patched" / "sherd_01_comp001.ply"
        scale = run_dir / "work" / "patched" / "sherd_01_comp001.scale.json"
        before.write_bytes(b"before")
        patched.write_bytes(b"patched")
        scale.write_text(json.dumps({"mm_per_unit": 394.0}), encoding="utf-8")
        manifest = {
            "schema_version": "1.0",
            "run_id": "run1",
            "capture": "16062025/A01",
            "sherds": [{
                "sherd_id": "sherd_01",
                "stem": "sherd_01_comp001",
                "before_ply": "/remote/run/work/split_sherds_mm/sherd_01_comp001.ply",
                "patched_ply": "/remote/run/work/patched/sherd_01_comp001.ply",
                "scale_json": "/remote/run/work/patched/sherd_01_comp001.scale.json",
            }],
        }
        (run_dir / "out" / "qa_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        calls: list[list[str]] = []

        def runner(cmd):
            calls.append(cmd)
            return {"returncode": 0, "stdout": "ok", "stderr": ""}

        result = review.stage_visual_qa(
            "run1", sherd="sherd_01", artifacts_root=art, visual_qa_root=vqa, runner=runner
        )
        self.assertEqual(len(calls), 1)
        self.assertIn("stage_pair.py", " ".join(calls[0]))
        self.assertTrue(Path(result["desc"]).is_file())
        desc = json.loads(Path(result["desc"]).read_text(encoding="utf-8"))
        self.assertIn("left", desc)
        self.assertIn("right", desc)
        self.assertNotIn("single", desc)
        self.assertIn("split_sherds_mm", desc["left"]["src"])
        self.assertIn("work/patched", desc["right"]["src"].replace("\\", "/"))
        (before).unlink()
        result_single = review.stage_visual_qa(
            "run1", sherd="sherd_01", artifacts_root=art,
            visual_qa_root=tmp / "visual-qa-single", runner=runner,
        )
        desc_single = json.loads(Path(result_single["desc"]).read_text(encoding="utf-8"))
        self.assertIn("single", desc_single)
        self.assertNotIn("left", desc_single)

    def test_cli_review_saves_without_auto_staging_and_without_auto_sync(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        with mock.patch.object(config, "LOCAL_ARTIFACTS_ROOT", tmp), \
             mock.patch.object(review, "stage_visual_qa", side_effect=AssertionError("auto stage")), \
             mock.patch.object(review, "sync_verdict_to_index", side_effect=AssertionError("auto sync")):
            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli.main([
                    "review", "run1", "--verdict", "needs-rerun", "--note", "retry patch",
                    "--sherd-note", "sherd_01=check rim", "--role-override", "sherd_01=PLATE",
                    "--json",
                ])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["review"]["verdict"], "needs-rerun")
        self.assertEqual(doc["review"]["human_note"], "retry patch")
        self.assertEqual(doc["review"]["sherd_notes"], {"sherd_01": "check rim"})
        self.assertEqual(doc["review"]["role_overrides"], {"sherd_01": "PLATE"})
        self.assertIsNone(doc["review"]["synced_to_index_utc"])
        saved = review.load_review("run1", artifacts_root=tmp)
        self.assertEqual(saved.verdict, "needs-rerun")
        buf = StringIO()
        with mock.patch.object(config, "LOCAL_ARTIFACTS_ROOT", tmp), redirect_stdout(buf):
            rc_bad = cli.main(["review", "run1", "--role-override", "sherd_01=WRONG", "--json"])
        self.assertNotEqual(rc_bad, 0)

    def test_sync_verdict_to_index_flock_script_updates_only_target_row(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        art = tmp / "art"
        review.save_review(
            schemas.QAReview(run_id="target_run", verdict="accept", human_note="initial"),
            artifacts_root=art,
        )
        index = tmp / "index.tsv"
        header = b"runid\tjobid\tcommit\ttag\tverdict\thuman_note\n"
        other = b"other_run\t456\t1111111\tblue\taccept\tkeep this row intact\n"
        target = b"target_run\t123\tabcdef1\tdefault\t\t\n"
        index.write_bytes(header + other + target)
        lock = tmp / ".index.lock"
        captured: list[str] = []
        bash_path = _find_bash()
        index_arg = _bash_path(index, bash_path)
        lock_arg = _bash_path(lock, bash_path)

        def run_local(script: str):
            captured.append(script)
            return _run_bash(script, bash_path, "-s")

        note = 'He said "ok"\tline1\nline2\r\nend'
        result = review.sync_verdict_to_index(
            "target_run", human_note=note, runner=run_local,
            artifacts_root=art, index_path=index_arg, lock_path=lock_arg,
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["returncode"], 0)
        self.assertIn("flock", captured[0])
        self.assertIn(".index.lock", captured[0])
        lines = index.read_bytes().splitlines(keepends=True)
        self.assertEqual(lines[0], header)
        self.assertEqual(lines[1], other)
        fields = lines[2].rstrip(b"\n").split(b"\t")
        self.assertEqual(len(fields), 6)
        self.assertEqual(fields[:4], [b"target_run", b"123", b"abcdef1", b"default"])
        self.assertEqual(fields[4], b"accept")
        self.assertEqual(fields[5], b'He said "ok" line1 line2 end')
        self.assertTrue(lines[2].endswith(b"\n"))
        loaded = review.load_review("target_run", artifacts_root=art)
        self.assertEqual(loaded.synced_to_index_utc, result["synced_to_index_utc"])
        self.assertIsNotNone(loaded.synced_to_index_utc)
        self.assertTrue(lock.exists())

    def test_sync_missing_run_id_fails_cleanly_and_does_not_touch_timestamp(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        art = tmp / "art"
        review.save_review(
            schemas.QAReview(run_id="missing_run", verdict="reject", human_note="no row"),
            artifacts_root=art,
        )
        index = tmp / "index.tsv"
        original = b"runid\tjobid\tcommit\ttag\tverdict\thuman_note\nother_run\t1\taaaaaaa\tdefault\t\t\n"
        index.write_bytes(original)
        bash_path = _find_bash()
        index_arg = _bash_path(index, bash_path)
        lock_arg = _bash_path(tmp / ".index.lock", bash_path)

        def run_local(script: str):
            return _run_bash(script, bash_path, "-s")

        result = review.sync_verdict_to_index(
            "missing_run", runner=run_local, artifacts_root=art,
            index_path=index_arg, lock_path=lock_arg,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["returncode"], 3)
        self.assertIn("run_id not found", result.get("error", ""))
        self.assertEqual(index.read_bytes(), original)
        loaded = review.load_review("missing_run", artifacts_root=art)
        self.assertIsNone(loaded.synced_to_index_utc)
        # SSH failure also leaves an existing timestamp untouched.
        loaded.synced_to_index_utc = "2026-12-26T00:00:00Z"
        schemas.atomic_write_json(review.review_path("missing_run", art), loaded.model_dump(mode="json"))
        failed = review.sync_verdict_to_index(
            "missing_run", runner=lambda script: {"returncode": 1, "stdout": "", "stderr": "boom"},
            artifacts_root=art, index_path=index_arg, lock_path=lock_arg,
        )
        self.assertFalse(failed["ok"])
        still = review.load_review("missing_run", artifacts_root=art)
        self.assertEqual(still.synced_to_index_utc, "2026-12-26T00:00:00Z")


class ShellExecutionTests(unittest.TestCase):
    def test_generated_ssh_scripts_pass_bash_syntax_check(self):
        bash_path = _find_bash()
        scripts = {
            "status": status.build_status_script("20261226-1400_abcdef1_default"),
            "list_runs": status.build_list_runs_script(),
            "fetch": fetch.build_fetch_script("20261226-1400_abcdef1_default"),
            "sync": review.build_sync_script("20261226-1400_abcdef1_default", "accept", "note"),
        }
        for name, script in scripts.items():
            with self.subTest(script=name):
                proc = _run_bash(script, bash_path, "-n")
                self.assertEqual(
                    proc.returncode, 0,
                    proc.stderr.decode("utf-8", errors="replace"),
                )

    def test_status_script_selects_latest_run_from_disk(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        runs_dir = tmp / "runs"
        older = "20261225-1000_aaaaaaa_default"
        latest = "20261226-1400_bbbbbbb_default"
        (runs_dir / older / "out").mkdir(parents=True)
        (runs_dir / latest / "out").mkdir(parents=True)
        (runs_dir / older / "out" / "run_summary.json").write_text(
            json.dumps(_summary(older)), encoding="utf-8"
        )
        (runs_dir / latest / "out" / "run_summary.json").write_text(
            json.dumps(_summary(latest)), encoding="utf-8"
        )
        (runs_dir / latest / "out" / "qa_manifest.json").write_text(
            json.dumps({"schema_version": "1.0", "run_id": latest, "overall_badge": "PASS"}),
            encoding="utf-8",
        )
        bash_path = _find_bash()
        stubs = "\n".join([
            "squeue() { echo '101|RUNNING|recon-masks'; }",
            "sacct() { echo '102|COMPLETED|0:0|438|start|end'; }",
            "df() { echo 'Filesystem Inodes IUsed IFree IUse%'; echo '42%'; }",
        ])
        script = stubs + "\n" + status.build_status_script(
            None,
            runs_dir=_bash_path(runs_dir, bash_path),
            project_root=_bash_path(tmp, bash_path),
        )
        proc = _run_bash(script, bash_path, "-s")
        self.assertEqual(
            proc.returncode, 0,
            proc.stderr.decode("utf-8", errors="replace"),
        )
        report = status.parse_status_output(
            proc.stdout.decode("utf-8", errors="replace")
        )
        self.assertTrue(report.found, report)
        self.assertEqual(report.run_id, latest)
        self.assertEqual(report.latest_run_id, latest)
        self.assertEqual(report.stages["masks"].state, "RUNNING")
        self.assertEqual(report.stages["sfm_mvs"].state, "COMPLETED")
        self.assertEqual(report.inode_quota_pct, 42.0)


class CliRegressionTests(unittest.TestCase):
    def test_all_verbs_registered_and_help_exits_zero(self):
        parser = cli.build_parser()
        sub = next(
            action for action in parser._actions
            if action.dest == "command"
        )
        names = set(sub.choices.keys())
        for verb in ("doctor", "captures", "run", "resume", "status", "fetch", "review"):
            self.assertIn(verb, names)
        proc = subprocess.run(
            [sys.executable, "-m", "recon", "--help"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for verb in ("doctor", "captures", "run", "resume", "status", "fetch", "review"):
            self.assertIn(verb, proc.stdout)
            proc_verb = subprocess.run(
                [sys.executable, "-m", "recon", verb, "--help"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc_verb.returncode, 0, proc_verb.stderr)


if __name__ == "__main__":
    unittest.main()
