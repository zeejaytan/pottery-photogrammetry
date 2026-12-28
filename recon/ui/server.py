"""Local-only FastAPI backend for `recon ui` (127.0.0.1, zero Spartan daemon)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import mimetypes
import os
import re
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Callable, Mapping

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import config
from .. import doctor as doctor_mod
from .. import captures as captures_mod
from .. import fetch as fetch_mod
from .. import review as review_mod
from .. import runner as runner_mod
from .. import status as status_mod
from ..schemas import (
    CapturesReport,
    DoctorReport,
    QAReview,
    atomic_write_json,
)
from ..ssh import SSHClient, SSHResult, _coerce_result

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
STATIC_DIR = Path(__file__).resolve().parent / "static"

_DRIVE_RE = re.compile(r"(^|/)[A-Za-z]:")


# --------------------------------------------------------------------------- thin wrappers
# Endpoints call these module-level wrappers; tests may monkeypatch either the wrapper
# here or the underlying recon module function.
def run_doctor(*args: Any, **kwargs: Any) -> Any:
    return doctor_mod.run_doctor(*args, **kwargs)


def scan_captures(*args: Any, **kwargs: Any) -> Any:
    return captures_mod.scan_captures(*args, **kwargs)


def get_status(*args: Any, **kwargs: Any) -> Any:
    return status_mod.get_status(*args, **kwargs)


def list_runs(*args: Any, **kwargs: Any) -> Any:
    return status_mod.list_runs(*args, **kwargs)


def fetch_run(*args: Any, **kwargs: Any) -> Any:
    return fetch_mod.fetch_run(*args, **kwargs)


def build_run_plan(*args: Any, **kwargs: Any) -> Any:
    return runner_mod.build_run_plan(*args, **kwargs)


def build_resume_plan(*args: Any, **kwargs: Any) -> Any:
    return runner_mod.build_resume_plan(*args, **kwargs)


def submit_plan(*args: Any, **kwargs: Any) -> Any:
    return runner_mod.submit_plan(*args, **kwargs)


def format_plan(*args: Any, **kwargs: Any) -> Any:
    return runner_mod.format_plan(*args, **kwargs)


def open_run_folder(*args: Any, **kwargs: Any) -> Any:
    return review_mod.open_run_folder(*args, **kwargs)


def stage_visual_qa(*args: Any, **kwargs: Any) -> Any:
    return review_mod.stage_visual_qa(*args, **kwargs)


def load_review(*args: Any, **kwargs: Any) -> Any:
    return review_mod.load_review(*args, **kwargs)


def save_review(*args: Any, **kwargs: Any) -> Any:
    return review_mod.save_review(*args, **kwargs)


def sync_verdict_to_index(*args: Any, **kwargs: Any) -> Any:
    return review_mod.sync_verdict_to_index(*args, **kwargs)


def review_path(*args: Any, **kwargs: Any) -> Any:
    return review_mod.review_path(*args, **kwargs)


def format_status_report(*args: Any, **kwargs: Any) -> Any:
    return status_mod.format_status_report(*args, **kwargs)


_ORIGINAL_WRAPPER_LIST_RUNS = list_runs
_ORIGINAL_STATUS_LIST_RUNS = status_mod.list_runs
_ORIGINAL_STATUS_GET_STATUS = status_mod.get_status


def _dynamic_default(name: str) -> Callable[..., Any]:
    def _delegate(*args: Any, **kwargs: Any) -> Any:
        return globals()[name](*args, **kwargs)
    return _delegate


# --------------------------------------------------------------------------- injection helpers
def _run_awaitable_sync(value: Any) -> Any:
    """Resolve a possibly-awaitable value from synchronous code."""
    if not inspect.isawaitable(value):
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(value)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, value).result()


class _SSHAdapter:
    """Normalize injected fake/sync/async SSH clients into SSHResult objects."""

    def __init__(self, target: Any) -> None:
        self.target = target
        self.last_result: SSHResult | None = None

    def reset(self) -> None:
        self.last_result = None

    def _finish(self, raw: Any) -> SSHResult:
        result = _coerce_result(raw)
        combined = f"{result.stdout}\n{result.stderr}\n{result.error or ''}"
        if not result.rate_limited:
            if _is_rate_limit_text(combined) or (result.retry_after_s is not None and result.returncode != 0):
                result.rate_limited = True
                if not result.error:
                    result.error = "rate_limited"
        if result.rate_limited and result.retry_after_s is None:
            result.retry_after_s = config.SSH_BACKOFF_S[0]
        self.last_result = result
        return result

    def _runner(self) -> Callable[[str], Any] | None:
        run = getattr(self.target, "run", None)
        if callable(run):
            return run
        run_sync = getattr(self.target, "run_sync", None)
        if callable(run_sync):
            return run_sync
        if callable(self.target):
            return self.target
        return None

    async def run(self, script: str, *args: Any, **kwargs: Any) -> SSHResult:
        runner = self._runner()
        if runner is None:
            raise TypeError("injected SSH dependency has neither run nor run_sync")
        raw = runner(script)
        if inspect.isawaitable(raw):
            raw = await raw
        return self._finish(raw)

    def run_sync(self, script: str, *args: Any, **kwargs: Any) -> SSHResult:
        run_sync = getattr(self.target, "run_sync", None)
        if callable(run_sync):
            return self._finish(run_sync(script))
        runner = self._runner()
        if runner is None:
            raise TypeError("injected SSH dependency has neither run nor run_sync")
        raw = runner(script)
        if inspect.isawaitable(raw):
            raw = _run_awaitable_sync(raw)
        return self._finish(raw)


def _as_json(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(k): _as_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call a sync/async dependency, filtering kwargs to its signature when possible."""
    call_args = list(args)
    call_kwargs = dict(kwargs)
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        positional_capacity = sum(
            1 for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        if not has_var_pos and len(call_args) > positional_capacity:
            call_args = call_args[:positional_capacity]
        if not has_var_kw:
            allowed = {
                p.name for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            call_kwargs = {k: v for k, v in call_kwargs.items() if k in allowed}
    except (TypeError, ValueError):
        pass
    result = fn(*call_args, **call_kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result


def _json_response(payload: Any, status_code: int = 200) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=jsonable_encoder(_as_json(payload)))


def _error_response(status_code: int, message: str, *, run_id: str | None = None, **extra: Any) -> JSONResponse:
    body: dict[str, Any] = {"schema_version": "1.0", "ok": False, "error": message}
    if run_id is not None:
        body["run_id"] = run_id
    body.update(extra)
    return _json_response(body, status_code)


def _rate_limited_response(message: str, retry_after_s: float | None, run_id: str | None = None, **extra: Any) -> JSONResponse:
    delay = retry_after_s if retry_after_s is not None else config.SSH_BACKOFF_S[0]
    body: dict[str, Any] = {
        "schema_version": "1.0",
        "ok": False,
        "rate_limited": True,
        "retry_after_s": delay,
        "error": message or "rate_limited",
    }
    if run_id is not None:
        body["run_id"] = run_id
    body.update(extra)
    return _json_response(body, 200)


def _is_rate_limit_text(text: str) -> bool:
    lowered = (text or "").lower()
    return config.KEX_ERROR_MARKER.lower() in lowered or "rate_limited" in lowered or "rate limited" in lowered


def _exception_response(exc: BaseException, *, run_id: str | None = None) -> JSONResponse:
    text = f"{type(exc).__name__}: {exc}"
    if _is_rate_limit_text(text):
        return _rate_limited_response(text, config.SSH_BACKOFF_S[0], run_id)
    if isinstance(exc, FileNotFoundError):
        return _error_response(404, str(exc) or "not found", run_id=run_id)
    if isinstance(exc, ValueError):
        return _error_response(400, str(exc), run_id=run_id)
    return _error_response(502, text, run_id=run_id)


def _augment_rate_limit(deps: dict[str, Any], payload: Any) -> Any:
    adapter = deps.get("ssh_adapter")
    if adapter is None or adapter.last_result is None:
        return payload
    result = adapter.last_result
    if not getattr(result, "rate_limited", False):
        return payload
    data = _as_json(payload)
    if not isinstance(data, dict):
        data = {"data": data}
    data.setdefault("ok", False)
    data["rate_limited"] = True
    if data.get("retry_after_s") is None:
        data["retry_after_s"] = getattr(result, "retry_after_s", None) or config.SSH_BACKOFF_S[0]
    return data


def _reset_ssh(deps: dict[str, Any]) -> None:
    adapter = deps.get("ssh_adapter")
    if adapter is not None:
        adapter.reset()


async def _read_json_body(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw:
        return {}
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"invalid JSON body: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("JSON body must be an object")
    return data


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _as_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"epipolar_error must be a number; got {value!r}") from exc


def _extract_options(payload: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    nested = payload.get("options")
    if isinstance(nested, dict):
        merged.update(nested)
    for key, value in payload.items():
        if key != "options":
            merged[key] = value
    return merged


def _run_plan_kwargs(payload: dict[str, Any], *, dry_run: bool) -> dict[str, Any]:
    opts = _extract_options(payload)
    capture = opts.get("capture", "")
    if capture is None:
        capture = ""
    from_stage = opts.get("from_stage", opts.get("from", "masks")) or "masks"
    ticket = opts.get("ticket")
    if isinstance(ticket, str) and not ticket.strip():
        ticket = None
    return {
        "capture": str(capture),
        "plate": str(opts.get("plate", "auto") or "auto"),
        "tag": str(opts.get("tag", "default") or "default"),
        "from_stage": str(from_stage),
        "with_milo": _as_bool(opts.get("with_milo"), False),
        "with_colmap_mesh": _as_bool(opts.get("with_colmap_mesh"), False),
        "unmasked": _as_bool(opts.get("unmasked"), False),
        "ticket": ticket,
        "epipolar_error": _as_float(opts.get("epipolar_error"), float(config.DEFAULT_EPIPOLAR_ERROR)),
        "allow_bent": _as_bool(opts.get("allow_bent"), False),
        "dry_run": dry_run,
    }


def _resume_plan_kwargs(payload: dict[str, Any], *, dry_run: bool) -> dict[str, Any]:
    opts = _extract_options(payload)
    from_stage = opts.get("from_stage", opts.get("from", "masks")) or "masks"
    ticket = opts.get("ticket")
    if isinstance(ticket, str) and not ticket.strip():
        ticket = None
    kwargs: dict[str, Any] = {
        "from_stage": str(from_stage),
        "dry_run": dry_run,
        "plate": str(opts.get("plate", "auto") or "auto"),
        "with_milo": _as_bool(opts.get("with_milo"), False),
        "with_colmap_mesh": _as_bool(opts.get("with_colmap_mesh"), False),
        "unmasked": _as_bool(opts.get("unmasked"), False),
        "ticket": ticket,
        "epipolar_error": _as_float(opts.get("epipolar_error"), float(config.DEFAULT_EPIPOLAR_ERROR)),
        "allow_bent": _as_bool(opts.get("allow_bent"), False),
    }
    capture = opts.get("capture")
    if isinstance(capture, str) and capture.strip():
        kwargs["capture"] = capture
    return kwargs


def _plan_payload(plan: Any) -> tuple[dict[str, Any], str]:
    data = _as_json(plan)
    if not isinstance(data, dict):
        data = {"plan": data}
    text = ""
    try:
        text = format_plan(plan)
    except Exception:  # noqa: BLE001 - injected plan stubs may not be real RunPlan
        text = str(data.get("text", ""))
    if not text:
        text = json.dumps(data, indent=2)
    return data, text


def _validate_run_id(run_id: str) -> tuple[str | None, JSONResponse | None]:
    try:
        return config.validate_run_id(run_id), None
    except ValueError as exc:
        return None, _error_response(400, str(exc), run_id=run_id)


def _local_run_dir(artifacts_root: Path, run_id: str) -> Path:
    return artifacts_root / run_id


def _read_json_file(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _local_summary(artifacts_root: Path, run_id: str) -> dict[str, Any] | None:
    run_dir = _local_run_dir(artifacts_root, run_id)
    for candidate in (run_dir / "out" / "run_summary.json", run_dir / "run_summary.json"):
        doc = _read_json_file(candidate)
        if isinstance(doc, dict):
            return doc
    return None


def _local_manifest(artifacts_root: Path, run_id: str) -> dict[str, Any] | None:
    run_dir = _local_run_dir(artifacts_root, run_id)
    for candidate in (run_dir / "out" / "qa_manifest.json", run_dir / "qa_manifest.json"):
        doc = _read_json_file(candidate)
        if isinstance(doc, dict):
            return doc
    return None


async def _read_local_review(deps: dict[str, Any], run_id: str) -> dict[str, Any]:
    try:
        fn = deps.get("load_review") or globals()["load_review"]
        loaded = await _call(fn, run_id=run_id, artifacts_root=deps["artifacts_root"])
        data = _as_json(loaded)
        if isinstance(data, dict):
            return data
    except Exception:  # noqa: BLE001 - fall back to a clean default review
        pass
    return QAReview(run_id=run_id, updated_utc=review_mod.utc_now()).model_dump(mode="json")


def _local_capture_for_run(artifacts_root: Path, run_id: str) -> str | None:
    summary = _local_summary(artifacts_root, run_id)
    if isinstance(summary, dict):
        capture = summary.get("capture")
        if isinstance(capture, str) and capture:
            return capture
    return None


def _local_renders_present(artifacts_root: Path, run_id: str) -> bool:
    renders_dir = _local_run_dir(artifacts_root, run_id) / "out" / "renders"
    if not renders_dir.is_dir():
        return False
    try:
        return any(
            p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
            for p in renders_dir.iterdir()
        )
    except OSError:
        return False


def _parse_capture_date_key(capture_name: str) -> str:
    head = (capture_name or "").split("/", 1)[0]
    if len(head) == 8 and head.isdigit():
        dd, mm, yyyy = head[0:2], head[2:4], head[4:8]
        return f"{yyyy}{mm}{dd}"
    return ""


def _enrich_and_sort_captures_payload(payload: Any, artifacts_path: Path) -> Any:
    data = _as_json(payload)
    if not isinstance(data, dict) or not isinstance(data.get("captures"), list):
        return data
    local_runs: dict[str, list[str]] = {}
    if artifacts_path.is_dir():
        try:
            for entry in artifacts_path.iterdir():
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                summary = _local_summary(artifacts_path, entry.name)
                cap = summary.get("capture") if isinstance(summary, dict) else None
                if isinstance(cap, str) and cap.strip():
                    norm = config.normalise_capture(cap)
                    local_runs.setdefault(norm, []).append(entry.name)
        except OSError:
            pass
    with_runs: list[dict[str, Any]] = []
    without_runs: list[dict[str, Any]] = []
    for raw in data["captures"]:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        cap = config.normalise_capture(str(item.get("capture") or ""))
        merged = list(item.get("previous_runs") or []) + local_runs.get(cap, [])
        dedup = sorted({str(r) for r in merged if r}, reverse=True)
        item["previous_runs"] = dedup
        if dedup:
            with_runs.append(item)
        else:
            without_runs.append(item)
    with_runs.sort(key=lambda c: str(c.get("capture") or ""))
    with_runs.sort(key=lambda c: c["previous_runs"][0], reverse=True)
    without_runs.sort(key=lambda c: str(c.get("capture") or ""))
    without_runs.sort(key=lambda c: _parse_capture_date_key(str(c.get("capture") or "")), reverse=True)
    data["captures"] = with_runs + without_runs
    return data


# --------------------------------------------------------------------------- app factory
def create_app(
    *,
    ssh: Any | None = None,
    ssh_client: Any | None = None,
    client: Any | None = None,
    ssh_runner: Callable[[str], Any] | None = None,
    runner: Callable[[str], Any] | None = None,
    artifacts_root: str | Path | None = None,
    visual_qa_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    doctor: Callable[..., Any] | None = None,
    run_doctor: Callable[..., Any] | None = None,
    captures: Callable[..., Any] | None = None,
    scan_captures: Callable[..., Any] | None = None,
    status: Callable[..., Any] | None = None,
    get_status: Callable[..., Any] | None = None,
    list_runs: Callable[..., Any] | None = None,
    fetch: Callable[..., Any] | None = None,
    fetch_run: Callable[..., Any] | None = None,
    build_run_plan: Callable[..., Any] | None = None,
    submit_plan: Callable[..., Any] | None = None,
    build_resume_plan: Callable[..., Any] | None = None,
    open_folder: Callable[..., Any] | None = None,
    open_run_folder: Callable[..., Any] | None = None,
    stage_visual_qa: Callable[..., Any] | None = None,
    load_review: Callable[..., Any] | None = None,
    save_review: Callable[..., Any] | None = None,
    sync_verdict: Callable[..., Any] | None = None,
    sync_verdict_to_index: Callable[..., Any] | None = None,
    launcher: Callable[[str], Any] | None = None,
    stage_runner: Callable[[list[str]], Any] | None = None,
    fetch_runner: Callable[[str], Any] | None = None,
    static_dir: str | Path | None = None,
    services: Mapping[str, Any] | None = None,
    **extra: Any,
) -> FastAPI:
    """Build the FastAPI app with injectable, test-friendly dependencies."""
    defaults = {
        name: _dynamic_default(name)
        for name in (
            "run_doctor", "scan_captures", "get_status", "list_runs", "fetch_run",
            "build_run_plan", "build_resume_plan", "submit_plan", "format_plan",
            "open_run_folder", "stage_visual_qa", "load_review", "save_review",
            "sync_verdict_to_index", "review_path", "format_status_report",
        )
    }
    selected_ssh = ssh if ssh is not None else (ssh_client if ssh_client is not None else client)
    if selected_ssh is None:
        selected_ssh = extra.get("fake_ssh") or extra.get("ssh_dep")
    passed_runner = ssh_runner if ssh_runner is not None else runner
    adapter: _SSHAdapter | None = None
    if selected_ssh is not None:
        adapter = selected_ssh if isinstance(selected_ssh, _SSHAdapter) else _SSHAdapter(selected_ssh)
    elif callable(passed_runner):
        adapter = _SSHAdapter(SSHClient(runner=passed_runner, cache_dir=cache_dir))

    registry: dict[str, Any] = dict(services or {})
    for key, value in extra.items():
        if key in {
            "doctor_func", "captures_func", "status_func", "fetch_func", "save_review_func",
            "sync_verdict_func", "stage_visual_qa_func", "open_folder_func", "resume_plan_func",
            "doctor", "captures", "status", "fetch", "submit", "submit_plan", "resume",
            "build_run_plan", "build_resume_plan", "open", "stage", "sync", "list_runs",
        }:
            registry[key] = value
    artifacts_path = Path(artifacts_root) if artifacts_root is not None else config.LOCAL_ARTIFACTS_ROOT
    visual_path = Path(visual_qa_root) if visual_qa_root is not None else None
    static_path = Path(static_dir) if static_dir is not None else STATIC_DIR
    if cache_dir is not None:
        cache_path: Path | None = Path(cache_dir)
    elif artifacts_root is not None:
        cache_path = artifacts_path / ".cache"
    else:
        cache_path = None

    deps: dict[str, Any] = {
        "ssh": adapter,
        "ssh_adapter": adapter,
        "default_ssh": SSHClient(cache_dir=cache_path) if adapter is None else None,
        "artifacts_root": artifacts_path,
        "visual_qa_root": visual_path,
        "cache_dir": cache_path,
        "doctor": doctor or run_doctor or registry.get("doctor") or registry.get("doctor_func") or defaults["run_doctor"],
        "scan_captures": captures or scan_captures or registry.get("captures") or registry.get("scan_captures") or registry.get("captures_func") or defaults["scan_captures"],
        "get_status": status or get_status or registry.get("status") or registry.get("get_status") or registry.get("status_func") or defaults["get_status"],
        "list_runs": list_runs or registry.get("list_runs") or registry.get("runs"),
        "fetch_run": fetch or fetch_run or registry.get("fetch") or registry.get("fetch_func") or defaults["fetch_run"],
        "build_run_plan": build_run_plan or registry.get("build_run_plan"),
        "submit_plan": submit_plan or registry.get("submit_plan") or registry.get("submit"),
        "build_resume_plan": build_resume_plan or registry.get("build_resume_plan") or registry.get("resume") or registry.get("resume_plan_func"),
        "open_folder": open_folder or open_run_folder or registry.get("open") or registry.get("open_folder_func"),
        "stage_visual_qa": stage_visual_qa or registry.get("stage") or registry.get("stage_visual_qa_func"),
        "isolate_plan": registry.get("isolate_plan") or extra.get("isolate_plan"),
        "isolate_submit": registry.get("isolate_submit") or extra.get("isolate_submit"),
        "load_review": load_review,
        "save_review": save_review or registry.get("save_review") or registry.get("save_review_func"),
        "sync_verdict": sync_verdict or sync_verdict_to_index or registry.get("sync") or registry.get("sync_verdict_to_index") or registry.get("sync_verdict_func"),
        "launcher": launcher,
        "stage_runner": stage_runner,
        "fetch_runner": fetch_runner,
        "raw_runner": passed_runner,
        "static_dir": static_path,
    }

    app = FastAPI(title="recon ui", version="0.1.0")
    app.state.recon_deps = deps
    app.state.deps = deps

    if static_path.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

    @app.get("/")
    def index() -> Any:
        index_path = static_path / "index.html"
        if not index_path.is_file():
            return _error_response(404, "static index.html not found")
        return FileResponse(str(index_path), media_type="text/html")

    def _ssh_client() -> Any:
        return adapter if adapter is not None else deps.get("default_ssh")

    # ---- doctor
    @app.get("/api/doctor")
    async def api_doctor() -> Any:
        _reset_ssh(deps)
        try:
            fn = deps.get("doctor") or defaults["run_doctor"]
            result = await _call(fn, client=_ssh_client())
            payload = _as_json(result)
            if adapter is not None and adapter.last_result is not None:
                if adapter.last_result.rate_limited and isinstance(payload, dict):
                    payload.setdefault("rate_limited", True)
                    if payload.get("retry_after_s") is None:
                        payload["retry_after_s"] = adapter.last_result.retry_after_s
            return _json_response(payload)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc)

    # ---- captures
    @app.get("/api/captures")
    async def api_captures() -> Any:
        _reset_ssh(deps)
        try:
            fn = deps.get("scan_captures") or defaults["scan_captures"]
            kwargs: dict[str, Any] = {"client": _ssh_client(), "refresh": False}
            if deps.get("cache_dir") is not None:
                kwargs["cache_dir"] = deps["cache_dir"]
            result = await _call(fn, **kwargs)
            enriched = _enrich_and_sort_captures_payload(_augment_rate_limit(deps, result), artifacts_path)
            return _json_response(enriched)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc)

    @app.post("/api/captures/refresh")
    async def api_captures_refresh() -> Any:
        _reset_ssh(deps)
        try:
            fn = deps.get("scan_captures") or defaults["scan_captures"]
            kwargs = {"client": _ssh_client(), "refresh": True}
            if deps.get("cache_dir") is not None:
                kwargs["cache_dir"] = deps["cache_dir"]
            result = await _call(fn, **kwargs)
            enriched = _enrich_and_sort_captures_payload(_augment_rate_limit(deps, result), artifacts_path)
            return _json_response(enriched)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc)

    # ---- runs list
    @app.get("/api/runs")
    async def api_runs() -> Any:
        _reset_ssh(deps)
        try:
            names: list[str] = []
            rate_limited = False
            retry_after: float | None = None
            report_doc: dict[str, Any] = {}
            injected_list = deps.get("list_runs")
            list_patched = (
                globals().get("list_runs") is not _ORIGINAL_WRAPPER_LIST_RUNS
                or getattr(status_mod, "list_runs", None) is not _ORIGINAL_STATUS_LIST_RUNS
            )
            if injected_list is not None or list_patched:
                list_fn = injected_list if injected_list is not None else defaults["list_runs"]
                listed = await _call(list_fn, client=_ssh_client())
                if isinstance(listed, Mapping):
                    listed = listed.get("runs", [])
                for item in listed or []:
                    if isinstance(item, Mapping):
                        rid = item.get("run_id") or item.get("id")
                        if rid:
                            names.append(str(rid))
                    else:
                        names.append(str(item))
                if adapter is not None and adapter.last_result is not None and adapter.last_result.rate_limited:
                    rate_limited = True
                    retry_after = adapter.last_result.retry_after_s
            else:
                fn = deps.get("get_status") or defaults["get_status"]
                report = await _call(fn, run_id=None, client=_ssh_client())
                report_doc = _as_json(report) if report is not None else {}
                if isinstance(report_doc, dict):
                    raw_runs = report_doc.get("runs") or []
                    names = [str(x) for x in raw_runs]
                    rate_limited = bool(report_doc.get("rate_limited"))
                    retry_after = report_doc.get("retry_after_s")
                if adapter is not None and adapter.last_result is not None and adapter.last_result.rate_limited:
                    rate_limited = True
                    if retry_after is None:
                        retry_after = adapter.last_result.retry_after_s
            local_names: list[str] = []
            if artifacts_path.is_dir():
                try:
                    local_names = [
                        p.name for p in artifacts_path.iterdir()
                        if p.is_dir() and not p.name.startswith(".")
                    ]
                except OSError:
                    local_names = []
            merged_names: list[str] = []
            for name in local_names + names:
                if name and name not in merged_names and not name.startswith("."):
                    try:
                        config.validate_run_id(name)
                    except ValueError:
                        continue
                    merged_names.append(name)
            merged_names.sort(
                key=lambda n: (1 if re.match(r"^\d{8}", n) else 0, n),
                reverse=True,
            )
            items: list[dict[str, Any]] = []
            for name in merged_names:
                summary = _local_summary(artifacts_path, name) or {}
                manifest = _local_manifest(artifacts_path, name)
                items.append({
                    "run_id": name,
                    "capture": summary.get("capture", ""),
                    "tag": summary.get("tag", "default"),
                    "overall_status": summary.get("overall_status", "UNKNOWN"),
                    "updated_utc": summary.get("updated_utc", ""),
                    "has_qa": manifest is not None,
                    "local": _local_run_dir(artifacts_path, name).is_dir(),
                    "local_fetched": _local_renders_present(artifacts_path, name),
                })
            payload: dict[str, Any] = {
                "schema_version": "1.0",
                "ok": True,
                "runs": items,
                "run_ids": merged_names,
                "latest_run_id": merged_names[0] if merged_names else None,
                "rate_limited": rate_limited,
                "retry_after_s": retry_after,
            }
            return _json_response(_augment_rate_limit(deps, payload))
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc)

    # ---- run detail
    @app.get("/api/runs/{run_id}")
    async def api_run_detail(run_id: str) -> Any:
        valid, err = _validate_run_id(run_id)
        if err is not None:
            return err
        _reset_ssh(deps)
        try:
            fn = deps.get("get_status") or defaults["get_status"]
            report = await _call(fn, run_id=run_id, client=_ssh_client())
            status_doc = _as_json(report) if report is not None else {}
            if not isinstance(status_doc, dict):
                status_doc = {"status": status_doc}
            if adapter is not None and adapter.last_result is not None and adapter.last_result.rate_limited:
                status_doc["rate_limited"] = True
                if status_doc.get("retry_after_s") is None:
                    status_doc["retry_after_s"] = adapter.last_result.retry_after_s
            local_summary = _local_summary(artifacts_path, run_id)
            local_qa = _local_manifest(artifacts_path, run_id)
            local_fetched = _local_renders_present(artifacts_path, run_id)
            if status_doc.get("rate_limited"):
                enriched = _augment_rate_limit(deps, status_doc)
                if local_summary is not None or local_qa is not None:
                    review_doc = await _read_local_review(deps, run_id)
                    enriched.setdefault("run_id", run_id)
                    if local_summary is not None:
                        enriched.setdefault("run_summary", local_summary)
                        enriched.setdefault("status", local_summary)
                    if local_qa is not None:
                        enriched.setdefault("qa_manifest", local_qa)
                    enriched.setdefault("qa_review", review_doc)
                    enriched["local_fetched"] = local_fetched
                return _json_response(enriched)
            found = bool(status_doc.get("found", True))
            if not found and local_summary is None:
                detail = status_doc.get("error") or f"run {run_id} not found"
                return _error_response(404, str(detail), run_id=run_id)
            summary_doc = status_doc if found else dict(local_summary or {})
            if not found and local_summary is not None:
                status_doc = dict(status_doc)
                status_doc.update(local_summary)
                status_doc["found"] = True
                summary_doc = status_doc
            qa_doc = status_doc.get("qa_manifest") if isinstance(status_doc, dict) else None
            if not isinstance(qa_doc, dict):
                qa_doc = local_qa
            review_doc = await _read_local_review(deps, run_id)
            payload = {
                "schema_version": "1.0",
                "ok": True,
                "found": True,
                "run_id": run_id,
                "run_summary": summary_doc,
                "status": summary_doc,
                "qa_manifest": qa_doc,
                "qa_review": review_doc,
                "local_fetched": local_fetched,
                "rate_limited": False,
            }
            return _json_response(payload)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc, run_id=run_id)

    # ---- dry-run
    @app.post("/api/runs/dry-run")
    async def api_dry_run(request: Request) -> Any:
        try:
            payload = await _read_json_body(request)
            plan_kwargs = _run_plan_kwargs(payload, dry_run=True)
            fn = deps.get("build_run_plan") or defaults["build_run_plan"]
            plan = await _call(fn, **plan_kwargs)
            plan_doc, text = _plan_payload(plan)
            response = {
                "schema_version": "1.0",
                "ok": True,
                **plan_doc,
                "plan": plan_doc,
                "detected_plate": plan_doc.get("plate", plan_kwargs.get("plate")),
                "text": text,
            }
            return _json_response(response)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc)

    # ---- live submit
    @app.post("/api/runs")
    async def api_run_submit(request: Request) -> Any:
        _reset_ssh(deps)
        try:
            payload = await _read_json_body(request)
            plan_kwargs = _run_plan_kwargs(payload, dry_run=False)
            plan_fn = deps.get("build_run_plan") or defaults["build_run_plan"]
            plan = await _call(plan_fn, **plan_kwargs)
            submit_fn = deps.get("submit_plan") or defaults["submit_plan"]
            result = await _call(submit_fn, plan=plan, client=_ssh_client())
            result_doc = _as_json(result)
            if not isinstance(result_doc, dict):
                result_doc = {"result": result_doc}
            plan_doc, text = _plan_payload(plan)
            response = {
                "schema_version": "1.0",
                "command": "run",
                "run_id": result_doc.get("run_id") or plan_doc.get("run_id", ""),
                **result_doc,
                "plan": plan_doc,
                "text": text,
            }
            response = _augment_rate_limit(deps, response)
            return _json_response(response)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc)

    # ---- refresh
    @app.post("/api/runs/{run_id}/refresh")
    async def api_run_refresh(run_id: str) -> Any:
        valid, err = _validate_run_id(run_id)
        if err is not None:
            return err
        _reset_ssh(deps)
        try:
            fn = deps.get("get_status") or defaults["get_status"]
            report = await _call(fn, run_id=run_id, client=_ssh_client())
            status_doc = _as_json(report) if report is not None else {}
            if not isinstance(status_doc, dict):
                status_doc = {"status": status_doc}
            if adapter is not None and adapter.last_result is not None and adapter.last_result.rate_limited:
                status_doc["rate_limited"] = True
                if status_doc.get("retry_after_s") is None:
                    status_doc["retry_after_s"] = adapter.last_result.retry_after_s
            local_qa = _local_manifest(artifacts_path, run_id)
            local_fetched = _local_renders_present(artifacts_path, run_id)
            if status_doc.get("rate_limited"):
                enriched = _augment_rate_limit(deps, status_doc)
                enriched["local_fetched"] = local_fetched
                if local_qa is not None and not isinstance(enriched.get("qa_manifest"), dict):
                    enriched["qa_manifest"] = local_qa
                return _json_response(enriched)
            found = bool(status_doc.get("found", True))
            if not found and _local_summary(artifacts_path, run_id) is None:
                detail = status_doc.get("error") or f"run {run_id} not found"
                return _error_response(404, str(detail), run_id=run_id, **{"status": status_doc})
            if not isinstance(status_doc.get("qa_manifest"), dict) and local_qa is not None:
                status_doc["qa_manifest"] = local_qa
            status_doc["qa_review"] = await _read_local_review(deps, run_id)
            status_doc["local_fetched"] = local_fetched
            return _json_response(status_doc)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc, run_id=run_id)

    # ---- resume
    @app.post("/api/runs/{run_id}/resume")
    async def api_run_resume(run_id: str, request: Request) -> Any:
        valid, err = _validate_run_id(run_id)
        if err is not None:
            return err
        _reset_ssh(deps)
        try:
            payload = await _read_json_body(request)
            opts = _extract_options(payload)
            if not opts.get("capture"):
                local_capture = _local_capture_for_run(artifacts_path, run_id)
                if local_capture:
                    payload.setdefault("capture", local_capture)
            dry_run = _as_bool(opts.get("dry_run"), False)
            plan_kwargs = _resume_plan_kwargs(payload, dry_run=dry_run)
            plan_fn = deps.get("build_resume_plan") or defaults["build_resume_plan"]
            if deps.get("build_resume_plan") is not None:
                plan = await _call(deps["build_resume_plan"], run_id=run_id, **plan_kwargs)
            else:
                plan = await _call(plan_fn, run_id=run_id, **plan_kwargs)
            plan_doc, text = _plan_payload(plan)
            if dry_run:
                response = {
                    "schema_version": "1.0",
                    "ok": True,
                    "command": "resume",
                    **plan_doc,
                    "plan": plan_doc,
                    "text": text,
                }
                return _json_response(response)
            submit_fn = deps.get("submit_plan") or defaults["submit_plan"]
            result = await _call(submit_fn, plan=plan, client=_ssh_client())
            result_doc = _as_json(result)
            if not isinstance(result_doc, dict):
                result_doc = {"result": result_doc}
            response = {
                "schema_version": "1.0",
                "command": "resume",
                "run_id": run_id,
                **result_doc,
                "plan": plan_doc,
                "text": text,
            }
            return _json_response(_augment_rate_limit(deps, response))
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc, run_id=run_id)

    # ---- fetch
    @app.post("/api/runs/{run_id}/fetch")
    async def api_run_fetch(run_id: str) -> Any:
        valid, err = _validate_run_id(run_id)
        if err is not None:
            return err
        _reset_ssh(deps)
        try:
            fn = deps.get("fetch_run") or defaults["fetch_run"]
            runner_fn = deps.get("fetch_runner")
            if runner_fn is None and deps.get("raw_runner") is not None:
                runner_fn = deps["raw_runner"]
            if runner_fn is None and adapter is not None:
                runner_fn = lambda script: adapter.run_sync(script)  # noqa: E731
            result = await _call(
                fn,
                run_id=run_id,
                runner=runner_fn,
                artifacts_root=artifacts_path,
            )
            payload = _as_json(result)
            if not isinstance(payload, dict):
                payload = {"result": payload}
            payload.setdefault("schema_version", "1.0")
            payload.setdefault("run_id", run_id)
            payload.setdefault("ok", True)
            return _json_response(_augment_rate_limit(deps, payload))
        except Exception as exc:  # noqa: BLE001
            text = str(exc)
            if _is_rate_limit_text(text):
                return _rate_limited_response(text, config.SSH_BACKOFF_S[0], run_id)
            if "not found" in text.lower():
                return _error_response(404, text, run_id=run_id)
            return _exception_response(exc, run_id=run_id)

    # ---- open folder
    @app.post("/api/runs/{run_id}/open-folder")
    async def api_open_folder(run_id: str) -> Any:
        valid, err = _validate_run_id(run_id)
        if err is not None:
            return err
        try:
            fn = deps.get("open_folder") or defaults["open_run_folder"]
            launcher_fn = deps.get("launcher")
            if launcher_fn is None and os.name != "nt":
                launcher_fn = lambda _path: None  # noqa: E731
            kwargs: dict[str, Any] = {"run_id": run_id, "artifacts_root": artifacts_path}
            if launcher_fn is not None:
                kwargs["launcher"] = launcher_fn
            result = await _call(fn, **kwargs)
            if isinstance(result, (str, Path)):
                path_str = str(result)
                return _json_response({"schema_version": "1.0", "ok": True, "opened": True, "run_id": run_id, "path": path_str})
            data = _as_json(result)
            if not isinstance(data, dict):
                data = {"result": data}
            data.setdefault("schema_version", "1.0")
            data.setdefault("ok", True)
            data.setdefault("opened", True)
            data.setdefault("run_id", run_id)
            return _json_response(data)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc, run_id=run_id)

    # ---- stage visual-qa
    @app.post("/api/runs/{run_id}/stage-visual-qa")
    async def api_stage_visual_qa(run_id: str, request: Request) -> Any:
        valid, err = _validate_run_id(run_id)
        if err is not None:
            return err
        try:
            payload = await _read_json_body(request)
            sherd = payload.get("sherd_id") or payload.get("sherd")
            if sherd is not None:
                sherd = str(sherd)
            fn = deps.get("stage_visual_qa") or defaults["stage_visual_qa"]
            kwargs: dict[str, Any] = {
                "run_id": run_id,
                "sherd": sherd,
                "artifacts_root": artifacts_path,
            }
            if deps.get("stage_runner") is not None:
                kwargs["runner"] = deps["stage_runner"]
            if deps.get("visual_qa_root") is not None:
                kwargs["visual_qa_root"] = deps["visual_qa_root"]
            result = await _call(fn, **kwargs)
            data = _as_json(result)
            if not isinstance(data, dict):
                data = {"result": data}
            data.setdefault("schema_version", "1.0")
            data.setdefault("run_id", run_id)
            data.setdefault("ok", True)
            return _json_response(data)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc, run_id=run_id)

    # ---- local review save (NEVER syncs or stages visual-qa)
    @app.put("/api/runs/{run_id}/review")
    async def api_save_review(run_id: str, request: Request) -> Any:
        valid, err = _validate_run_id(run_id)
        if err is not None:
            return err
        try:
            payload = await _read_json_body(request)
            body = dict(payload)
            if isinstance(body.get("review"), dict):
                merged = dict(body["review"])
                merged.update({k: v for k, v in body.items() if k != "review"})
                body = merged
            has_verdict = "verdict" in body
            verdict_value = body.get("verdict") if has_verdict else None
            if isinstance(verdict_value, str):
                verdict_value = verdict_value.strip() or None
            if verdict_value not in (None, "accept", "needs-rerun", "reject"):
                return _error_response(400, f"invalid verdict {verdict_value!r}", run_id=run_id)
            if "human_note" in body:
                note_value = body.get("human_note")
            elif "note" in body:
                note_value = body.get("note")
            else:
                note_value = None
            if note_value is not None:
                note_value = str(note_value)
            sherd_notes = body.get("sherd_notes")
            if sherd_notes is not None and not isinstance(sherd_notes, Mapping):
                return _error_response(400, "sherd_notes must be an object", run_id=run_id)
            role_overrides = body.get("role_overrides")
            if role_overrides is not None and not isinstance(role_overrides, Mapping):
                return _error_response(400, "role_overrides must be an object", run_id=run_id)
            fn = deps.get("save_review") or defaults["save_review"]
            if has_verdict and verdict_value is None:
                # Explicit clear: load current, clear verdict, then save preserving other fields.
                current_fn = deps.get("load_review") or defaults["load_review"]
                current = await _call(current_fn, run_id=run_id, artifacts_root=artifacts_path)
                current_doc = _as_json(current)
                if isinstance(current_doc, dict):
                    current_doc["verdict"] = None
                    kwargs_save: dict[str, Any] = {
                        "review": current_doc,
                        "run_id": run_id,
                        "artifacts_root": artifacts_path,
                    }
                    if note_value is not None:
                        kwargs_save["human_note"] = note_value
                    if sherd_notes is not None:
                        kwargs_save["sherd_notes"] = dict(sherd_notes)
                    if role_overrides is not None:
                        kwargs_save["role_overrides"] = dict(role_overrides)
                    saved = await _call(fn, **kwargs_save)
                else:
                    raise ValueError("could not load current qa_review.json to clear verdict")
            else:
                kwargs_save = {
                    "review": run_id,
                    "run_id": run_id,
                    "artifacts_root": artifacts_path,
                }
                if has_verdict:
                    kwargs_save["verdict"] = verdict_value
                if note_value is not None:
                    kwargs_save["human_note"] = note_value
                if sherd_notes is not None:
                    kwargs_save["sherd_notes"] = dict(sherd_notes)
                if role_overrides is not None:
                    kwargs_save["role_overrides"] = dict(role_overrides)
                saved = await _call(fn, **kwargs_save)
            review_doc = _as_json(saved)
            if not isinstance(review_doc, dict):
                review_doc = {"review": review_doc}
            try:
                path_fn = deps.get("review_path") or defaults["review_path"]
                path_value = await _call(path_fn, run_id=run_id, artifacts_root=artifacts_path)
                path_str = str(path_value)
            except Exception:  # noqa: BLE001
                path_str = str(artifacts_path / run_id / "qa_review.json")
            payload_out = {
                "schema_version": "1.0",
                "ok": True,
                "saved": True,
                "run_id": run_id,
                "path": path_str,
                "review": review_doc,
                "verdict": review_doc.get("verdict"),
                "human_note": review_doc.get("human_note", ""),
                "synced_to_index_utc": review_doc.get("synced_to_index_utc"),
            }
            return _json_response(payload_out)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc, run_id=run_id)

    # ---- explicit opt-in sync
    @app.post("/api/runs/{run_id}/sync-verdict")
    async def api_sync_verdict(run_id: str, request: Request) -> Any:
        valid, err = _validate_run_id(run_id)
        if err is not None:
            return err
        _reset_ssh(deps)
        try:
            payload = await _read_json_body(request)
            verdict_value = payload.get("verdict") if "verdict" in payload else None
            if isinstance(verdict_value, str):
                verdict_value = verdict_value.strip() or None
            if verdict_value not in (None, "accept", "needs-rerun", "reject"):
                return _error_response(400, f"invalid verdict {verdict_value!r}", run_id=run_id)
            human_note = None
            if "human_note" in payload:
                human_note = payload.get("human_note")
            elif "note" in payload:
                human_note = payload.get("note")
            if human_note is not None:
                human_note = str(human_note)
            fn = deps.get("sync_verdict") or defaults["sync_verdict_to_index"]
            kwargs: dict[str, Any] = {
                "run_id": run_id,
                "verdict": verdict_value,
                "human_note": human_note,
                "client": _ssh_client(),
                "artifacts_root": artifacts_path,
            }
            result = await _call(fn, **kwargs)
            data = _as_json(result)
            if not isinstance(data, dict):
                data = {"result": data}
            data.setdefault("schema_version", "1.0")
            data.setdefault("run_id", run_id)
            data.setdefault("ok", False)
            if adapter is not None and adapter.last_result is not None and adapter.last_result.rate_limited:
                data["rate_limited"] = True
                if data.get("retry_after_s") is None:
                    data["retry_after_s"] = adapter.last_result.retry_after_s
                data["ok"] = False
            return _json_response(data)
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc, run_id=run_id)

    # ---- isolate & rematch one moved/winged sherd
    @app.post("/api/runs/{run_id}/isolate")
    async def api_isolate_sherd(run_id: str, request: Request) -> Any:
        from .. import isolate as iso_mod  # noqa: PLC0415

        valid, err = _validate_run_id(run_id)
        if err is not None:
            return err
        _reset_ssh(deps)
        try:
            payload = await _read_json_body(request)
            raw_sherd = str(payload.get("sherd") or payload.get("sherd_id") or "").strip()
            sherd_id = iso_mod.validate_sherd_id(raw_sherd)
            dry_run = _as_bool(payload.get("dry_run"), False)
            plan_fn = deps.get("isolate_plan") or iso_mod.build_isolate_plan
            plan = await _call(
                plan_fn,
                run_id=run_id,
                sherd_id=sherd_id,
                exclude_frames=payload.get("exclude_frames") or [],
                rotated_frames=payload.get("rotated_frames") or [],
                swap_into_parent=_as_bool(payload.get("swap_into_parent"), True),
                partition=str(payload.get("partition") or "auto"),
                ticket=payload.get("ticket") or None,
                tag=payload.get("tag") or None,
            )
            if dry_run:
                pdata = _as_json(plan)
                if not isinstance(pdata, dict):
                    pdata = {"plan": pdata}
                pdata.setdefault("schema_version", "1.0")
                pdata.setdefault("ok", True)
                pdata["dry_run"] = True
                return _json_response(pdata)
            submit_fn = deps.get("isolate_submit") or iso_mod.submit_isolate_plan
            result = await _call(submit_fn, plan=plan, client=_ssh_client())
            data = _as_json(result)
            if not isinstance(data, dict):
                data = {"result": data}
            data.setdefault("schema_version", "1.0")
            data.setdefault("parent_run_id", run_id)
            data.setdefault("sherd_id", sherd_id)
            data.setdefault("ok", False)
            return _json_response(_augment_rate_limit(deps, data))
        except Exception as exc:  # noqa: BLE001
            return _exception_response(exc, run_id=run_id)

    # ---- guarded artifact serving
    @app.get("/artifacts/{run_id}/{path:path}")
    async def api_artifact(run_id: str, path: str, request: Request) -> Any:
        try:
            config.validate_run_id(run_id)
        except ValueError:
            return _error_response(404, "artifact not found")
        raw_path = ""
        try:
            raw_bytes = request.scope.get("raw_path") or b""
            raw_path = raw_bytes.decode("latin-1") if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
        except Exception:  # noqa: BLE001
            raw_path = ""
        decoded_raw = raw_path
        for _ in range(3):
            decoded_raw = urllib.parse.unquote(decoded_raw)
        probe = f"{path}\n{decoded_raw}\n{raw_path}"
        if ".." in probe or "\\" in probe:
            return _error_response(404, "artifact not found")
        if _DRIVE_RE.search(decoded_raw.replace("\\", "/")) or _DRIVE_RE.search(path.replace("\\", "/")):
            return _error_response(404, "artifact not found")
        if not path or path.startswith("/") or path.startswith("//") or os.path.isabs(path):
            return _error_response(404, "artifact not found")
        if re.match(r"^[A-Za-z]:", path) or re.match(r"^[A-Za-z]:", decoded_raw):
            return _error_response(404, "artifact not found")
        root_base = artifacts_path.resolve()
        run_root = (artifacts_path / run_id)
        if not run_root.is_dir():
            return _error_response(404, "artifact not found")
        try:
            resolved_run_root = run_root.resolve(strict=True)
        except OSError:
            return _error_response(404, "artifact not found")
        if os.path.commonpath([
            os.path.normcase(str(root_base)),
            os.path.normcase(str(resolved_run_root)),
        ]) != os.path.normcase(str(root_base)):
            return _error_response(404, "artifact not found")
        rel_parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
        if any(part == ".." or ":" in part for part in rel_parts):
            return _error_response(404, "artifact not found")
        try:
            target = resolved_run_root.joinpath(*rel_parts)
            resolved_target = target.resolve(strict=True)
        except (OSError, RuntimeError):
            return _error_response(404, "artifact not found")
        try:
            common = os.path.commonpath([
                os.path.normcase(str(resolved_run_root)),
                os.path.normcase(str(resolved_target)),
            ])
        except ValueError:
            return _error_response(404, "artifact not found")
        if common != os.path.normcase(str(resolved_run_root)):
            return _error_response(404, "artifact not found")
        if not resolved_target.is_file():
            return _error_response(404, "artifact not found")
        media_type = mimetypes.guess_type(str(resolved_target))[0]
        return FileResponse(str(resolved_target), media_type=media_type)

    return app


# --------------------------------------------------------------------------- launcher
def run_ui(
    port: int = DEFAULT_PORT,
    no_open: bool = False,
    *,
    host: str = DEFAULT_HOST,
    app: FastAPI | None = None,
    open_browser: bool | None = None,
    **uvicorn_kwargs: Any,
) -> int:
    """Start the local UI bound strictly to 127.0.0.1, with clean Ctrl+C exit."""
    import uvicorn

    try:
        numeric_port = int(port)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid port {port!r}") from exc
    if not (1 <= numeric_port <= 65535):
        raise ValueError(f"port must be in 1..65535; got {numeric_port}")
    application = app if app is not None else create_app()
    should_open = (not no_open) if open_browser is None else bool(open_browser)
    if should_open:
        try:
            webbrowser.open(f"http://127.0.0.1:{numeric_port}/")
        except Exception:  # noqa: BLE001 - browser open is best effort
            pass
    run_kwargs: dict[str, Any] = {"host": "127.0.0.1", "port": numeric_port, "log_level": "info"}
    run_kwargs.update(uvicorn_kwargs)
    run_kwargs["host"] = "127.0.0.1"
    try:
        uvicorn.run(application, **run_kwargs)
    except KeyboardInterrupt:
        return 0
    return 0


serve_ui = run_ui
run_server = run_ui
serve = run_ui
launch = run_ui


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="recon ui", description="Local-only recon web UI (127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="local port (default: 8765)")
    parser.add_argument("--no-open", action="store_true", dest="no_open", help="do not open a browser")
    args = parser.parse_args(argv)
    return run_ui(port=args.port, no_open=args.no_open)


__all__ = [
    "DEFAULT_HOST", "DEFAULT_PORT", "STATIC_DIR", "create_app", "run_ui", "serve_ui",
    "run_server", "serve", "launch", "main",
]
