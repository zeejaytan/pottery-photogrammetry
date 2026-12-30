"""FastAPI TestClient contract tests for recon ui (mocked deps, zero live SSH)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from recon import cli, config
from recon.schemas import (
    CaptureInfo,
    CapturesReport,
    DefectSummary,
    DoctorCheck,
    DoctorReport,
    QAManifest,
    QAReview,
    RunSummary,
    ScaleProvenance,
    SceneRenders,
    SherdQA,
    SherdRenders,
    StageState,
)
from recon.ssh import SSHResult
from recon.status import StatusReport
from recon.ui import server

REPO_ROOT = Path(__file__).resolve().parents[2]
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


class FakeSSH:
    def __init__(self, result: SSHResult):
        self.result = result
        self.calls: list[str] = []

    async def run(self, script: str, **kwargs):
        self.calls.append(script)
        return self.result

    def run_sync(self, script: str, **kwargs):
        self.calls.append(script)
        return self.result


class RaisingSSH:
    def __init__(self, message: str):
        self.message = message
        self.calls: list[str] = []

    async def run(self, script: str, **kwargs):
        self.calls.append(script)
        raise RuntimeError(self.message)


def _sample_summary() -> RunSummary:
    return RunSummary(
        run_id="run1",
        capture="16062025/A01",
        tag="default",
        created_utc="2026-12-26T03:00:00Z",
        updated_utc="2026-12-26T06:15:00Z",
        overall_status="PASS",
        stages={
            "masks": StageState(job_id="101", state="COMPLETED", gate_status="PASS"),
            "sfm_mvs": StageState(job_id="102", state="COMPLETED", gate_status="PASS"),
            "scale": StageState(job_id="103", state="COMPLETED", gate_status="PASS"),
            "post": StageState(job_id="104", state="COMPLETED", gate_status="PASS"),
        },
        scale=ScaleProvenance(
            mode="blue", accepted=True, mm_per_unit=394.945, source="blue base plate"
        ),
        defects=DefectSummary(
            patch_exit_code=0, n_components=3, n_sherds=2, n_plate_components=1,
            total_kept=1, total_repaired=1,
        ),
    )


def _sample_manifest() -> dict:
    manifest = QAManifest(
        run_id="run1",
        capture="16062025/A01",
        overall_badge="NEEDS_EYE",
        scene_renders=SceneRenders(
            camera_ring="out/renders/camera_ring.png",
            sam3_overlays="out/renders/sam3.png",
            plate_fit=["out/renders/plate_fit.png"],
            scene_photo_overview="out/renders/overview.png",
        ),
        sherds=[
            SherdQA(
                sherd_id="sherd_01", stem="sherd_01_comp000", is_plate_guess=True,
                role_guess="PLATE", badge="PASS",
                renders=SherdRenders(overview="out/renders/plate.png"),
            ),
            SherdQA(
                sherd_id="sherd_02", stem="sherd_02_comp001", badge="WARN",
                badge_reasons=["duplicate_faces=2"], duplicate_faces=2,
                renders=SherdRenders(
                    overview="out/renders/sherd_02.png",
                    kept_closeups=["out/renders/sherd_02_kept.png"],
                    skipped_closeups=["out/renders/sherd_02_skipped.png"],
                    dark_luma_closeups=["out/renders/sherd_02_dark.png"],
                ),
            ),
            SherdQA(
                sherd_id="sherd_03", stem="sherd_03_comp002", badge="FAIL",
                badge_reasons=["patch_rc=3"],
            ),
            SherdQA(
                sherd_id="sherd_04", stem="sherd_04_comp003", badge="NEEDS_EYE",
                badge_reasons=["non_watertight"],
            ),
        ],
    )
    return manifest.model_dump(mode="json")


class UiApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.artifacts = self.tmp / "artifacts"
        self.artifacts.mkdir(parents=True)
        self.cache_dir = self.tmp / "cache"
        self.cache_dir.mkdir()
        self._old_cache_env = os.environ.get("RECON_CACHE_DIR")
        os.environ["RECON_CACHE_DIR"] = str(self.cache_dir)
        # Local fetched run1 with summary, manifest, renders, and a secret outside root.
        self.run_dir = self.artifacts / "run1"
        renders = self.run_dir / "out" / "renders"
        renders.mkdir(parents=True)
        (renders / "overview.png").write_bytes(PNG_BYTES)
        (self.run_dir / "out" / "run_summary.json").write_text(
            json.dumps(_sample_summary().model_dump(mode="json"), indent=2), encoding="utf-8"
        )
        (self.run_dir / "out" / "qa_manifest.json").write_text(
            json.dumps(_sample_manifest(), indent=2), encoding="utf-8"
        )
        self.secret = self.tmp / "secret.txt"
        self.secret.write_text("TOP SECRET", encoding="utf-8")
        # Recorder lists for injected services.
        self.calls = {"captures": [], "submit": [], "fetch": [], "stage": [], "sync": []}
        self.opened: list[str] = []
        self.summary = _sample_summary()
        self.manifest = _sample_manifest()

    def tearDown(self):
        if self._old_cache_env is None:
            os.environ.pop("RECON_CACHE_DIR", None)
        else:
            os.environ["RECON_CACHE_DIR"] = self._old_cache_env
        self._tmp.cleanup()

    def _status_result(self, run_id=None, client=None):
        if run_id is None:
            return StatusReport(
                run_id="", capture="", found=False, runs=["run1"],
                latest_run_id="run1", inode_quota_pct=42.0,
            )
        return StatusReport(
            **self.summary.model_dump(),
            found=True,
            runs=["run1"],
            latest_run_id="run1",
            requested_run_id=run_id,
            inode_quota_pct=42.0,
            qa_manifest=self.manifest,
        )

    def _fake_captures(self, refresh=False, client=None, **kwargs):
        self.calls["captures"].append(bool(refresh))
        return CapturesReport(
            source="ssh",
            captures=[
                CaptureInfo(capture="16062025/A01", photo_count=24, plate_guess="blue", previous_runs=["run1"]),
                CaptureInfo(capture="18062026/D05", photo_count=30, plate_guess="gray"),
            ],
        )

    def _fake_submit(self, plan=None, client=None):
        self.calls["submit"].append(plan)
        return {
            "schema_version": "1.0",
            "ok": True,
            "run_id": getattr(plan, "run_id", "run1"),
            "returncode": 0,
            "stdout": "12345\n",
            "stderr": "",
            "error": None,
        }

    def _fake_fetch(self, run_id=None, runner=None, artifacts_root=None, **kwargs):
        self.calls["fetch"].append((run_id, str(artifacts_root)))
        return {
            "schema_version": "1.0",
            "ok": True,
            "run_id": run_id,
            "dest": str(Path(artifacts_root) / run_id),
            "file_count": 3,
            "extracted": ["out/run_summary.json"],
            "skipped": [],
        }

    def _fake_stage(self, run_id=None, sherd=None, **kwargs):
        self.calls["stage"].append((run_id, sherd))
        return {
            "schema_version": "1.0",
            "ok": True,
            "run_id": run_id,
            "sherd_id": sherd or "sherd_01",
            "desc": str(self.tmp / "pair.json"),
            "command": ["python", "stage_pair.py"],
            "returncode": 0,
        }

    def _fake_sync(self, run_id=None, verdict=None, human_note=None, **kwargs):
        self.calls["sync"].append((run_id, verdict, human_note))
        return {
            "schema_version": "1.0",
            "ok": True,
            "run_id": run_id,
            "verdict": verdict or "accept",
            "human_note": human_note or "",
            "synced_to_index_utc": "2026-12-26T07:00:00Z",
        }

    def _make_app(self, **overrides):
        kwargs = {
            "artifacts_root": self.artifacts,
            "cache_dir": self.cache_dir,
            "doctor": lambda client=None: DoctorReport(
                checked_utc="2026-12-26T00:00:00Z",
                overall_status="PASS",
                ssh_ok=True,
                checks=[DoctorCheck(name="ssh", status="PASS", detail="mocked")],
            ),
            "scan_captures": self._fake_captures,
            "get_status": self._status_result,
            "build_run_plan": None,
            "submit_plan": self._fake_submit,
            "fetch_run": self._fake_fetch,
            "stage_visual_qa": self._fake_stage,
            "sync_verdict": self._fake_sync,
            "launcher": self.opened.append,
        }
        kwargs.update(overrides)
        # Drop explicit None entries so the real wrapper is used.
        clean = {k: v for k, v in kwargs.items() if v is not None}
        return server.create_app(**clean)

    # ---- 1. static assets
    def test_index_static_assets_return_200_and_no_external_cdn(self):
        client = TestClient(self._make_app())
        for path in ("/", "/static/style.css", "/static/app.js"):
            resp = client.get(path)
            self.assertEqual(resp.status_code, 200, path)
            text = resp.text
            self.assertNotRegex(text, r"https?://", path)
            self.assertNotRegex(text, r"//cdn\.", path)
        html = client.get("/").text
        for label in ("Captures &amp; Run", "Run Status", "Before/After QA Gallery", "CLI Preview"):
            self.assertIn(label, html)
        self.assertIn("/static/style.css", html)
        self.assertIn("/static/app.js", html)
        self.assertRegex(html, r'id="toggle-autorefresh" type="checkbox"\s*/>')
        for flag in ("--with-milo", "--with-colmap-mesh", "--unmasked", "--plate", "--tag", "--from", "--ticket", "--epipolar-error", "--allow-bent"):
            self.assertIn(flag, html)

    # ---- 2. doctor & captures
    def test_doctor_and_captures_routes(self):
        client = TestClient(self._make_app())
        doctor = client.get("/api/doctor")
        self.assertEqual(doctor.status_code, 200)
        self.assertEqual(doctor.json()["overall_status"], "PASS")
        self.assertTrue(doctor.json()["ssh_ok"])
        captures = client.get("/api/captures")
        self.assertEqual(captures.status_code, 200)
        self.assertEqual(len(captures.json()["captures"]), 2)
        self.assertEqual(captures.json()["captures"][0]["plate_guess"], "blue")
        refreshed = client.post("/api/captures/refresh")
        self.assertEqual(refreshed.status_code, 200)
        self.assertEqual(len(refreshed.json()["captures"]), 2)
        self.assertEqual(self.calls["captures"], [False, True])

    # ---- 3. runs list / detail / refresh
    def test_runs_list_detail_and_refresh_routes(self):
        client = TestClient(self._make_app())
        listed = client.get("/api/runs")
        self.assertEqual(listed.status_code, 200)
        data = listed.json()
        self.assertIn("run1", [r["run_id"] for r in data["runs"]])
        self.assertEqual(data["latest_run_id"], "run1")
        detail = client.get("/api/runs/run1")
        self.assertEqual(detail.status_code, 200)
        body = detail.json()
        self.assertTrue(body["found"])
        self.assertEqual(body["run_summary"]["run_id"], "run1")
        self.assertEqual(body["qa_manifest"]["sherds"][0]["sherd_id"], "sherd_01")
        self.assertIsNone(body["qa_review"]["synced_to_index_utc"])
        refreshed = client.post("/api/runs/run1/refresh")
        self.assertEqual(refreshed.status_code, 200)
        self.assertEqual(refreshed.json()["stages"]["masks"]["state"], "COMPLETED")
        self.assertEqual(refreshed.json()["defects"]["n_sherds"], 2)
        invalid = client.get("/api/runs/bad..id")
        self.assertEqual(invalid.status_code, 400)

    # ---- 4. dry-run zero SSH
    def test_dry_run_returns_plan_with_zero_ssh(self):
        fake_ssh = FakeSSH(SSHResult(returncode=0, stdout="SHOULD NOT BE CALLED"))
        client = TestClient(self._make_app(ssh=fake_ssh, submit_plan=self._fake_submit))
        resp = client.post("/api/runs/dry-run", json={"capture": "16062025/A01"})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["dry_run"])
        self.assertEqual(body["capture"], "16062025/A01")
        self.assertEqual(body["plate"], "blue")
        self.assertTrue(body["stages"])
        self.assertIn("recon run", body["text"])
        self.assertIn("plate", body)
        self.assertEqual(fake_ssh.calls, [])
        self.assertEqual(self.calls["submit"], [])

    # ---- 5. live submit
    def test_run_submit_route_calls_submit_plan(self):
        client = TestClient(self._make_app())
        resp = client.post("/api/runs", json={"capture": "18062026/D05", "tag": "ui-test"})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["command"], "run")
        self.assertEqual(len(self.calls["submit"]), 1)
        plan = self.calls["submit"][0]
        self.assertEqual(plan.capture, "18062026/D05")
        self.assertEqual(plan.plate, "gray")
        self.assertEqual(plan.tag, "ui-test")
        self.assertFalse(plan.dry_run)
        bad = client.post("/api/runs", json={})
        self.assertEqual(bad.status_code, 400)

    # ---- 6. resume
    def test_resume_route_builds_and_submits_from_stage(self):
        client = TestClient(self._make_app())
        resp = client.post("/api/runs/run1/resume", json={"from_stage": "scale"})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["command"], "resume")
        plan = self.calls["submit"][-1]
        self.assertEqual(plan.kind, "resume")
        self.assertEqual(plan.from_stage, "scale")
        self.assertEqual(plan.capture, "16062025/A01")
        bad = client.post("/api/runs/run1/resume", json={"from_stage": "nonsense"})
        self.assertEqual(bad.status_code, 400)
        # dry_run on resume does not submit
        before = len(self.calls["submit"])
        dry = client.post("/api/runs/run1/resume", json={"from_stage": "scale", "dry_run": True})
        self.assertEqual(dry.status_code, 200, dry.text)
        self.assertTrue(dry.json()["dry_run"])
        self.assertEqual(len(self.calls["submit"]), before)

    # ---- 7. fetch / open-folder / stage-visual-qa
    def test_fetch_open_folder_and_stage_visual_qa_routes(self):
        client = TestClient(self._make_app())
        fetched = client.post("/api/runs/run1/fetch")
        self.assertEqual(fetched.status_code, 200, fetched.text)
        self.assertTrue(fetched.json()["ok"])
        self.assertEqual(self.calls["fetch"], [("run1", str(self.artifacts))])
        opened = client.post("/api/runs/run1/open-folder")
        self.assertEqual(opened.status_code, 200, opened.text)
        self.assertTrue(opened.json()["ok"])
        self.assertEqual(len(self.opened), 1)
        self.assertTrue(self.opened[0].endswith("run1"))
        staged = client.post("/api/runs/run1/stage-visual-qa", json={"sherd_id": "sherd_02"})
        self.assertEqual(staged.status_code, 200, staged.text)
        self.assertTrue(staged.json()["ok"])
        self.assertEqual(self.calls["stage"], [("run1", "sherd_02")])
        invalid = client.post("/api/runs/bad..id/fetch")
        self.assertEqual(invalid.status_code, 400)

    # ---- 8. review local save vs explicit sync
    def test_review_save_local_never_triggers_sync_or_stage_then_explicit_sync(self):
        client = TestClient(self._make_app())
        put = client.put(
            "/api/runs/run1/review",
            json={
                "verdict": "accept",
                "human_note": "looks good in close-ups",
                "sherd_notes": {"sherd_02": "check rim cap"},
                "role_overrides": {"sherd_01": "PLATE"},
            },
        )
        self.assertEqual(put.status_code, 200, put.text)
        body = put.json()
        self.assertTrue(body["saved"])
        self.assertEqual(body["review"]["verdict"], "accept")
        self.assertIsNone(body["review"]["synced_to_index_utc"])
        self.assertIsNone(body["synced_to_index_utc"])
        self.assertEqual(body["review"]["sherd_notes"]["sherd_02"], "check rim cap")
        self.assertEqual(body["review"]["role_overrides"]["sherd_01"], "PLATE")
        saved_path = self.artifacts / "run1" / "qa_review.json"
        self.assertTrue(saved_path.is_file())
        disk = json.loads(saved_path.read_text(encoding="utf-8"))
        self.assertEqual(disk["verdict"], "accept")
        self.assertIsNone(disk["synced_to_index_utc"])
        self.assertEqual(self.calls["sync"], [])
        self.assertEqual(self.calls["stage"], [])
        # A second local save still does not sync and updates atomically.
        put2 = client.put("/api/runs/run1/review", json={"verdict": "needs-rerun", "human_note": "retry patch"})
        self.assertEqual(put2.status_code, 200, put2.text)
        self.assertEqual(put2.json()["review"]["verdict"], "needs-rerun")
        self.assertEqual(self.calls["sync"], [])
        self.assertEqual(len(list((self.artifacts / "run1").glob(".qa_review.json.*"))), 0)
        # Explicit sync button action is the only thing that calls sync.
        sync = client.post("/api/runs/run1/sync-verdict", json={})
        self.assertEqual(sync.status_code, 200, sync.text)
        self.assertTrue(sync.json()["ok"])
        self.assertEqual(len(self.calls["sync"]), 1)
        self.assertEqual(self.calls["sync"][0][0], "run1")
        bad_verdict = client.put("/api/runs/run1/review", json={"verdict": "maybe"})
        self.assertEqual(bad_verdict.status_code, 400)

    # ---- 9. artifacts route: valid + traversal + unknown
    def test_artifacts_serves_valid_png_and_rejects_traversal_and_unknown_run(self):
        client = TestClient(self._make_app())
        ok = client.get("/artifacts/run1/out/renders/overview.png")
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.headers.get("content-type"), "image/png")
        self.assertEqual(ok.content, PNG_BYTES)
        probes = [
            "/artifacts/run1/../secret.txt",
            "/artifacts/run1/%2e%2e/secret.txt",
            "/artifacts/run1/..%2fsecret.txt",
            "/artifacts/run1/%2e%2e%2fsecret.txt",
            "/artifacts/run1/..%5csecret.txt",
            "/artifacts/run1/..\\secret.txt",
            "/artifacts/run1/C:/Windows/win.ini",
            "/artifacts/run1//etc/passwd",
            "/artifacts/run1/%2Fetc%2Fpasswd",
            "/artifacts/run1/out/../../secret.txt",
            "/artifacts/unknown_run/out/renders/overview.png",
            "/artifacts/bad..id/overview.png",
        ]
        for probe in probes:
            resp = client.get(probe)
            self.assertEqual(resp.status_code, 404, f"{probe} -> {resp.status_code}")
            self.assertNotIn(b"TOP SECRET", resp.content)
        self.assertEqual(client.get("/artifacts/run1/missing.png").status_code, 404)
        self.assertEqual(client.get("/artifacts/run1/out").status_code, 404)

    # ---- 10. symlink / junction escape
    def test_artifacts_rejects_symlink_escaping_root(self):
        outside_dir = self.tmp / "outside_dir"
        outside_dir.mkdir()
        (outside_dir / "secret.txt").write_text("TOP SECRET", encoding="utf-8")
        file_link = self.run_dir / "escape.txt"
        dir_link = self.run_dir / "escape_dir"
        created_kind = None
        created_path = None
        try:
            os.symlink(self.secret, file_link)
            created_kind, created_path = "file", file_link
        except (OSError, NotImplementedError):
            try:
                os.symlink(outside_dir, dir_link, target_is_directory=True)
                created_kind, created_path = "dir", dir_link
            except (OSError, NotImplementedError):
                if os.name == "nt":
                    proc = subprocess.run(
                        ["cmd", "/c", "mklink", "/J", str(dir_link), str(outside_dir)],
                        capture_output=True, text=True,
                    )
                    if proc.returncode == 0 and dir_link.exists():
                        created_kind, created_path = "dir", dir_link
        if created_kind is None:
            self.skipTest("neither symlink nor Windows junction creation is permitted on this host")
        try:
            client = TestClient(self._make_app())
            if created_kind == "file":
                resp = client.get("/artifacts/run1/escape.txt")
            else:
                resp = client.get("/artifacts/run1/escape_dir/secret.txt")
            self.assertEqual(resp.status_code, 404)
            self.assertNotIn(b"TOP SECRET", resp.content)
        finally:
            if created_kind == "file":
                if created_path.exists() or os.path.lexists(created_path):
                    os.unlink(created_path)
            elif created_path is not None and (created_path.exists() or os.path.lexists(created_path)):
                os.rmdir(created_path)

    # ---- 11. rate limit structured JSON
    def test_rate_limited_ssh_returns_structured_json_with_retry_after(self):
        rate_result = SSHResult(
            returncode=255,
            stdout="",
            stderr="kex_exchange_identification: Connection closed by remote host",
            error="rate_limited",
            rate_limited=True,
            retry_after_s=15,
        )
        app = server.create_app(
            artifacts_root=self.artifacts,
            cache_dir=self.cache_dir,
            ssh=FakeSSH(rate_result),
        )
        client = TestClient(app)
        doctor = client.get("/api/doctor")
        self.assertEqual(doctor.status_code, 200)
        payload = doctor.json()
        self.assertTrue(payload.get("rate_limited"))
        self.assertEqual(payload.get("retry_after_s"), 15)
        captures = client.post("/api/captures/refresh")
        self.assertEqual(captures.status_code, 200)
        self.assertTrue(captures.json().get("rate_limited"))
        self.assertEqual(captures.json().get("retry_after_s"), 15)
        listed = client.get("/api/runs")
        self.assertEqual(listed.status_code, 200)
        self.assertTrue(listed.json().get("rate_limited"))
        self.assertEqual(listed.json().get("retry_after_s"), 15)
        # Raising kex error also yields structured JSON, never HTTP 500.
        app2 = server.create_app(
            artifacts_root=self.artifacts,
            cache_dir=self.cache_dir,
            ssh=RaisingSSH("Warning: remote host kex_exchange_identification failed"),
        )
        resp = TestClient(app2).get("/api/doctor")
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json().get("rate_limited"))
        self.assertEqual(resp.json().get("retry_after_s"), 15)

    # ---- 12. CLI verbs and ui help
    def test_cli_registers_nine_verbs_and_ui_help(self):
        parser = cli.build_parser()
        sub = next(action for action in parser._actions if action.dest == "command")
        names = set(sub.choices.keys())
        self.assertEqual(
            names,
            {"doctor", "captures", "run", "resume", "status", "fetch", "review", "isolate", "prune", "ui"},
        )
        proc = subprocess.run(
            [sys.executable, "-m", "recon", "ui", "--help"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--port", proc.stdout)
        self.assertIn("--no-open", proc.stdout)
        self.assertIn("8765", proc.stdout)
        for verb in ("doctor", "captures", "run", "resume", "status", "fetch", "review"):
            help_proc = subprocess.run(
                [sys.executable, "-m", "recon", verb, "--help"],
                cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(help_proc.returncode, 0, help_proc.stderr)

    # ---- 13. loopback binding + no_open + Ctrl+C
    def test_ui_binds_strictly_to_loopback_and_no_open(self):
        import uvicorn

        captured: dict = {}

        def fake_run(app, **kwargs):
            captured.update(kwargs)
            captured["app"] = app
            return None

        app = self._make_app()
        with mock.patch.object(uvicorn, "run", side_effect=fake_run), \
                mock.patch.object(server.webbrowser, "open") as m_open:
            rc = server.run_ui(port=8877, no_open=True, app=app)
        self.assertEqual(rc, 0)
        self.assertEqual(captured["host"], "127.0.0.1")
        self.assertEqual(captured["port"], 8877)
        self.assertIs(captured["app"], app)
        m_open.assert_not_called()
        with mock.patch.object(uvicorn, "run", side_effect=fake_run), \
                mock.patch.object(server.webbrowser, "open") as m_open:
            server.run_ui(port=8878, no_open=False, app=app)
        m_open.assert_called_once_with("http://127.0.0.1:8878/")
        with mock.patch.object(uvicorn, "run", side_effect=KeyboardInterrupt):
            self.assertEqual(server.run_ui(port=8879, no_open=True, app=app), 0)
        with self.assertRaises(ValueError):
            server.run_ui(port=0, no_open=True, app=app)
        source = (REPO_ROOT / "recon" / "ui" / "server.py").read_text(encoding="utf-8")
        self.assertNotIn("0.0.0.0", source)
        cli_source = (REPO_ROOT / "recon" / "cli.py").read_text(encoding="utf-8")
        self.assertNotIn("0.0.0.0", cli_source)

    # ---- 14. static source contracts for JS / skill / launcher
    def test_static_source_contracts_app_js_skill_and_ps1(self):
        app_js = (REPO_ROOT / "recon" / "ui" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertNotRegex(app_js, r"https?://")
        for token in (
            "visibilityState",
            "PENDING",
            "RUNNING",
            "60000",
            "AUTO_REFRESH_MIN_SECONDS = 60",
            "retry_after_s",
            "FAIL",
            "NEEDS_EYE",
            "WARN",
            "is_plate_guess",
            "role_overrides",
            "PLATE",
            "sortSherds",
            "/review",
            "/sync-verdict",
            "/stage-visual-qa",
            "/open-folder",
            "/fetch",
            "Saved locally",
            "Sync verdict to Spartan",
        ):
            self.assertIn(token, app_js, token)
        # Ordering constants and plate partition exist.
        self.assertIn("FAIL: 0, NEEDS_EYE: 1, WARN: 2", app_js)
        self.assertIn("isPlateSherd", app_js)
        html = (REPO_ROOT / "recon" / "ui" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotRegex(html, r"https?://")
        self.assertNotRegex(html, r"<link[^>]+href=\"https?")
        self.assertNotRegex(html, r"<script[^>]+src=\"https?")
        self.assertIn("Sync verdict to Spartan", html)
        for label in ("1. Masks", "2. Camera solve", "3. Dense mesh", "4. Scale", "5. Texture / split / patch / QA"):
            self.assertIn(label, app_js)
        self.assertIn("COLMAP mesh", app_js)
        self.assertIn("MILo 3DGS", app_js)
        skill = (REPO_ROOT / "skills" / "recon" / "SKILL.md").read_text(encoding="utf-8")
        self.assertLessEqual(len(skill.splitlines()), 120)
        self.assertTrue(skill.startswith("---\nname: recon\n"))
        self.assertIn("recon <verb> --json", skill)
        self.assertIn("--dry-run", skill)
        self.assertIn("recon --help", skill)
        for forbidden in ("--epipolar-error", "--allow-bent", "--with-colmap-mesh"):
            self.assertNotIn(forbidden, skill)
        ps1 = (REPO_ROOT / "scripts" / "recon-ui.ps1").read_text(encoding="utf-8")
        self.assertIn("param(", ps1)
        self.assertIn("-Port", ps1)
        self.assertIn("-NoOpen", ps1)
        self.assertIn("recon", ps1)
        self.assertIn("ui", ps1)
        self.assertIn("pip install -e", ps1)
        self.assertIn("127.0.0.1", ps1)
        for label in ("Run default pipeline", "Dry-run preview", "Fetch sherds", "Open folder (MeshLab)", "Stage in visual-qa"):
            self.assertIn(label, html)

    # ---- 15. newest-first ordering, local_fetched and rate-limit QA preservation
    def test_runs_and_captures_ordered_newest_first_and_rate_limit_keeps_local_qa(self):
        from recon.schemas import CaptureInfo, CapturesReport
        for rid, cap in [
            ("20261225-1000_aaa_old", "17062025/A01"),
            ("20261227-0126_bbb_new", "17062026/D04"),
            ("20261227-0125_ccc_mid", "17062025/A04"),
        ]:
            rdir = self.artifacts / rid / "out"
            (rdir / "renders").mkdir(parents=True, exist_ok=True)
            (rdir / "run_summary.json").write_text(
                json.dumps({
                    "schema_version": "1.0", "run_id": rid, "capture": cap,
                    "tag": "default", "created_utc": "2026-12-27T00:00:00Z",
                    "updated_utc": "2026-12-27T00:00:00Z", "overall_status": "PASS",
                    "paths": {"run_dir": str(rdir.parent), "work_dir": "", "images_dir": "", "records_dir": "", "renders_dir": str(rdir / "renders"), "sherds_dir": ""},
                    "stages": {},
                }),
                encoding="utf-8",
            )
            (rdir / "qa_manifest.json").write_text(
                json.dumps({"schema_version": "1.0", "run_id": rid, "capture": cap, "overall_badge": "PASS", "sherds": []}),
                encoding="utf-8",
            )
            if rid != "20261225-1000_aaa_old":
                (rdir / "renders" / "overview_sherd_01.png").write_bytes(b"png")

        def fake_captures(**kwargs):
            return CapturesReport(
                generated_utc="2026-12-27T00:00:00Z", source="cache", cached=True,
                captures=[
                    CaptureInfo(capture="01012025/Z99", photo_count=10, plate_guess="blue", previous_runs=[]),
                    CaptureInfo(capture="17062025/A04", photo_count=160, plate_guess="blue", previous_runs=["20261227-0125_ccc_mid"]),
                    CaptureInfo(capture="17062026/D04", photo_count=165, plate_guess="gray", previous_runs=["20261227-0126_bbb_new"]),
                    CaptureInfo(capture="18062026/E01", photo_count=120, plate_guess="gray", previous_runs=[]),
                ],
            )

        def rate_limited_status(run_id=None, client=None, **kwargs):
            return {
                "schema_version": "1.0", "found": False, "run_id": run_id or "",
                "runs": ["20261225-1000_aaa_old", "20261227-0125_ccc_mid", "20261227-0126_bbb_new"],
                "rate_limited": True, "retry_after_s": 15, "error": "rate_limited",
            }

        app = server.create_app(
            artifacts_root=self.artifacts,
            captures=fake_captures,
            status=rate_limited_status,
            list_runs=lambda **kw: ["20261225-1000_aaa_old", "20261227-0125_ccc_mid", "20261227-0126_bbb_new"],
        )
        client = TestClient(app)

        runs_resp = client.get("/api/runs").json()
        self.assertEqual(runs_resp["run_ids"][:3], [
            "20261227-0126_bbb_new",
            "20261227-0125_ccc_mid",
            "20261225-1000_aaa_old",
        ])
        self.assertEqual(runs_resp["latest_run_id"], "20261227-0126_bbb_new")
        by_id = {r["run_id"]: r for r in runs_resp["runs"]}
        self.assertTrue(by_id["20261227-0126_bbb_new"]["local_fetched"])
        self.assertFalse(by_id["20261225-1000_aaa_old"]["local_fetched"])

        caps_resp = client.get("/api/captures").json()
        self.assertEqual([c["capture"] for c in caps_resp["captures"]], [
            "17062026/D04",
            "17062025/A04",
            "18062026/E01",
            "01012025/Z99",
        ])

        det = client.get("/api/runs/20261227-0126_bbb_new").json()
        self.assertTrue(det["rate_limited"])
        self.assertEqual(det["qa_manifest"]["run_id"], "20261227-0126_bbb_new")
        self.assertTrue(det["local_fetched"])

        html = (REPO_ROOT / "recon" / "ui" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("gallery-run-selector", html)
        self.assertIn("cli-run-selector", html)
        app_js = (REPO_ROOT / "recon" / "ui" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn("syncRunSelectors", app_js)
        self.assertIn("local_fetched", app_js)
        self.assertIn("Isolate & rematch", app_js)

    # ---- 16. isolate route dry-run, submit, and validation
    def test_isolate_route_dry_run_and_submit(self):
        submitted = []

        def fake_submit(plan, client=None):
            submitted.append((plan.parent_run_id, plan.sherd_id, plan.exclude_frames))
            return {
                "ok": True,
                "parent_run_id": plan.parent_run_id,
                "sherd_id": plan.sherd_id,
                "isolate_run_id": "20261228-1900_abc_isolate-sherd02",
                "job_a": "9001",
                "job_b": "9002",
            }

        app = server.create_app(artifacts_root=self.artifacts, isolate_submit=fake_submit)
        client = TestClient(app)

        # Invalid sherd rejected with 400
        bad = client.post("/api/runs/20261227-0126_02f3909_default/isolate", json={"sherd": "bad;rm"})
        self.assertEqual(bad.status_code, 400)

        # Dry-run never calls submit
        dr = client.post(
            "/api/runs/20261227-0126_02f3909_default/isolate",
            json={"sherd": "sherd_02", "exclude_frames": ["DSC_7116.JPG"], "dry_run": True},
        )
        self.assertEqual(dr.status_code, 200)
        self.assertTrue(dr.json()["dry_run"])
        self.assertEqual(len(submitted), 0)

        # Live submit forwards plan cleanly
        ok = client.post(
            "/api/runs/20261227-0126_02f3909_default/isolate",
            json={"sherd": "sherd_02", "exclude_frames": ["DSC_7116.JPG"], "dry_run": False},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertTrue(ok.json()["ok"])
        self.assertEqual(ok.json()["job_a"], "9001")
        self.assertEqual(ok.json()["job_b"], "9002")
        self.assertEqual(submitted, [("20261227-0126_02f3909_default", "sherd_02", ["DSC_7116.JPG"])])


if __name__ == "__main__":
    unittest.main()
