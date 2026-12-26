"""Serialized, rate-limit-safe one-shot SSH client (zero Spartan daemon)."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import subprocess
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config
from .schemas import atomic_write_json


def normalize_script(script: str) -> str:
    """Normalise script line endings to LF so bash never sees a trailing CR."""
    return script.replace("\r\n", "\n").replace("\r", "\n")


def build_ssh_command(host: str = config.SSH_HOST) -> list[str]:
    """One-shot ssh invocation: script is piped to remote bash over stdin."""
    return ["ssh", host, "bash -s"]


@dataclass
class SSHResult:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    error: str | None = None
    rate_limited: bool = False
    retry_after_s: float | None = None
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.rate_limited and self.error is None

    @property
    def status(self) -> str:
        if self.rate_limited:
            return "rate_limited"
        if self.error:
            return self.error
        return "ok" if self.returncode == 0 else "error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ok": self.ok,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "error": self.error,
            "rate_limited": self.rate_limited,
            "retry_after_s": self.retry_after_s,
            "cached": self.cached,
        }

    as_dict = to_dict

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def _decode(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _coerce_result(raw: Any) -> SSHResult:
    if isinstance(raw, SSHResult):
        return raw
    if raw is None:
        return SSHResult()
    if isinstance(raw, (str, bytes)):
        return SSHResult(returncode=0, stdout=_decode(raw))
    if isinstance(raw, dict):
        rc = raw.get("returncode", raw.get("rc", 0))
        return SSHResult(
            returncode=int(rc or 0),
            stdout=_decode(raw.get("stdout")),
            stderr=_decode(raw.get("stderr")),
            error=raw.get("error"),
            rate_limited=bool(raw.get("rate_limited", False)),
            retry_after_s=raw.get("retry_after_s"),
            cached=bool(raw.get("cached", False)),
        )
    if isinstance(raw, tuple) and len(raw) >= 3:
        return SSHResult(
            returncode=int(raw[0] or 0),
            stdout=_decode(raw[1]),
            stderr=_decode(raw[2]),
        )
    if hasattr(raw, "returncode") or hasattr(raw, "stdout") or hasattr(raw, "stderr"):
        return SSHResult(
            returncode=int(getattr(raw, "returncode", 0) or 0),
            stdout=_decode(getattr(raw, "stdout", "")),
            stderr=_decode(getattr(raw, "stderr", "")),
        )
    return SSHResult(returncode=0, stdout=_decode(raw))


def _cache_document_path(cache_dir: Path, name: str) -> Path:
    filename = name if name.endswith(".json") else f"{name}.json"
    return cache_dir / filename


class SSHClient:
    """Serialized one-shot SSH runner with cooldown, cache and kex backoff.

    `runner(script: str)` and `clock()` and `sleep(seconds)` may be injected for
    deterministic tests. The default runner invokes `ssh spartan 'bash -s'` once
    per call with LF-only UTF-8 bytes on stdin.
    """

    def __init__(
        self,
        host: str = config.SSH_HOST,
        *,
        runner: Callable[[str], Any] | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Any] | None = None,
        cache_dir: str | Path | None = None,
        cooldown_s: float = config.SSH_COOLDOWN_S,
        backoff_s: Sequence[float] = config.SSH_BACKOFF_S,
        timeout_s: float = 120.0,
    ) -> None:
        self.host = host
        self._runner = runner
        self._clock = clock or time.monotonic
        self._sleep = sleep
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cooldown_s = float(cooldown_s)
        self.backoff_s = tuple(float(value) for value in backoff_s)
        self.timeout_s = float(timeout_s)
        self._lock = asyncio.Lock()
        self._last_call_at: float | None = None
        self._kex_attempt = 0
        self.call_times: list[float] = []
        self.call_count = 0
        self.last_script: str | None = None

    @property
    def lock(self) -> asyncio.Lock:
        return self._lock

    @property
    def backoff_index(self) -> int:
        return self._kex_attempt

    @property
    def next_backoff_s(self) -> float:
        return self.backoff_s[min(self._kex_attempt, len(self.backoff_s) - 1)]

    def _resolve_cache_dir(self) -> Path:
        if self._cache_dir is not None:
            return self._cache_dir
        return config.get_cache_dir()

    def cache_path(self, name: str) -> Path:
        return _cache_document_path(self._resolve_cache_dir(), name)

    def read_cache(self, name: str) -> Any | None:
        path = self.cache_path(name)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def write_cache(self, name: str, data: Any) -> Path:
        return atomic_write_json(self.cache_path(name), data)

    @staticmethod
    def _script_sha(script: str) -> str:
        return hashlib.sha256(script.encode("utf-8")).hexdigest()

    def _load_run_cache(self, name: str, script: str) -> SSHResult | None:
        doc = self.read_cache(name)
        if not isinstance(doc, dict):
            return None
        if doc.get("script_sha256") not in (None, self._script_sha(script)):
            return None
        return SSHResult(
            returncode=int(doc.get("returncode", 0) or 0),
            stdout=_decode(doc.get("stdout")),
            stderr=_decode(doc.get("stderr")),
            cached=True,
        )

    def _store_run_cache(self, name: str, script: str, result: SSHResult) -> None:
        self.write_cache(
            name,
            {
                "schema_version": "1.0",
                "script_sha256": self._script_sha(script),
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            },
        )

    def _default_runner(self, script: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            build_ssh_command(self.host),
            input=script.encode("utf-8"),
            capture_output=True,
            timeout=self.timeout_s,
        )

    async def _invoke_runner(self, script: str) -> Any:
        runner = self._runner
        if runner is None:
            try:
                return self._default_runner(script)
            except subprocess.TimeoutExpired as exc:
                return SSHResult(
                    returncode=124,
                    error="timeout",
                    stderr=f"SSH command timed out after {self.timeout_s}s: {exc}",
                )
            except FileNotFoundError as exc:
                return SSHResult(
                    returncode=127,
                    error="ssh_not_found",
                    stderr=str(exc),
                )
        try:
            raw = runner(script)
            if inspect.isawaitable(raw):
                raw = await raw
            return raw
        except subprocess.TimeoutExpired as exc:
            return SSHResult(
                returncode=124,
                error="timeout",
                stderr=f"SSH command timed out after {self.timeout_s}s: {exc}",
            )
        except FileNotFoundError as exc:
            return SSHResult(returncode=127, error="ssh_not_found", stderr=str(exc))
        except Exception as exc:  # noqa: BLE001 - structured failure for callers
            return SSHResult(
                returncode=255,
                error="runner_error",
                stderr=f"{type(exc).__name__}: {exc}",
            )

    async def _do_sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self._sleep is None:
            await asyncio.sleep(seconds)
            return
        result = self._sleep(seconds)
        if inspect.isawaitable(result):
            await result

    async def run(
        self,
        script: str,
        *,
        cache_key: str | None = None,
        refresh: bool = False,
    ) -> SSHResult:
        """Run one script over a single one-shot SSH call (serialized)."""
        lf_script = normalize_script(script)
        self.last_script = lf_script
        if cache_key is not None and not refresh:
            cached = self._load_run_cache(cache_key, lf_script)
            if cached is not None:
                return cached

        async with self._lock:
            now = float(self._clock())
            if self._last_call_at is not None:
                wait = self.cooldown_s - (now - self._last_call_at)
                if wait > 0:
                    await self._do_sleep(wait)
                    now = float(self._clock())
            self._last_call_at = now
            self.call_times.append(now)
            self.call_count += 1
            raw = await self._invoke_runner(lf_script)
            result = _coerce_result(raw)

        combined = f"{result.stdout}\n{result.stderr}"
        marker = config.KEX_ERROR_MARKER.lower()
        if marker in combined.lower():
            index = min(self._kex_attempt, len(self.backoff_s) - 1)
            delay = self.backoff_s[index]
            self._kex_attempt = min(index + 1, len(self.backoff_s) - 1)
            return SSHResult(
                returncode=255,
                stdout=result.stdout,
                stderr=result.stderr,
                error="rate_limited",
                rate_limited=True,
                retry_after_s=delay,
            )

        if result.returncode == 0 and not result.error:
            self._kex_attempt = 0
            if cache_key is not None:
                self._store_run_cache(cache_key, lf_script, result)
        return result

    def run_sync(self, script: str, **kwargs: Any) -> SSHResult:
        return asyncio.run(self.run(script, **kwargs))


def read_cache_json(name: str, cache_dir: str | Path | None = None) -> Any | None:
    directory = Path(cache_dir) if cache_dir is not None else config.get_cache_dir()
    path = _cache_document_path(directory, name)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_cache_json(name: str, data: Any, cache_dir: str | Path | None = None) -> Path:
    directory = Path(cache_dir) if cache_dir is not None else config.get_cache_dir()
    return atomic_write_json(_cache_document_path(directory, name), data)


__all__ = [
    "SSHClient", "SSHResult", "build_ssh_command", "normalize_script",
    "read_cache_json", "write_cache_json",
]
