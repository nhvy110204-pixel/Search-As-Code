from __future__ import annotations

import asyncio
import hmac
import os
import re
import secrets
import signal
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
RUNNER_TOKEN = os.environ.get("SANDBOX_RUNNER_TOKEN", "")
WORKSPACE_ROOT = Path(os.environ.get("SANDBOX_WORKSPACE_ROOT", "/workspace")).resolve()
MAX_CODE_BYTES = 256_000
#: Grace between SIGTERM and SIGKILL when a process ignores termination.
TERMINATE_GRACE_SECONDS = 0.5


class ExecRequest(BaseModel):
    task_id: uuid.UUID
    turn_number: int = Field(ge=1, le=100)
    script: str = Field(min_length=1, max_length=MAX_CODE_BYTES)
    timeout_seconds: int = Field(default=60, ge=1, le=120)
    sdk_url: str = Field(min_length=8, max_length=500)
    sdk_token: str = Field(min_length=20, max_length=4096)


def _require_runner_token(token: str | None) -> None:
    if not RUNNER_TOKEN or not token or not hmac.compare_digest(token, RUNNER_TOKEN):
        raise HTTPException(status_code=401, detail="Unauthorized")


@dataclass
class _ActiveExecution:
    task_id: str
    proc: asyncio.subprocess.Process | None = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)


_ACTIVE: dict[str, _ActiveExecution] = {}


async def _signal_process_group(proc: asyncio.subprocess.Process, sig: int) -> None:
    """Signal the whole process group (POSIX) or process tree (Windows)."""
    if proc.returncode is not None:
        return
    if os.name == "nt":
        # Windows has no POSIX process groups; taskkill /T /F terminates the
        # whole tree rooted at the child (dev-machine parity with killpg).
        try:
            await asyncio.to_thread(
                subprocess.run,
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=10,
            )
            return
        except Exception:
            pass  # fall through to proc-level signalling
    if os.name == "posix" and hasattr(os, "killpg") and hasattr(os, "getpgid"):
        try:
            pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, PermissionError, OSError):
            pgid = None
        if pgid is not None:
            try:
                os.killpg(pgid, sig)
                return
            except ProcessLookupError:
                return
            except PermissionError:
                pass  # fall through to proc-level signalling
    if sig == signal.SIGKILL:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    else:
        try:
            proc.terminate()
        except ProcessLookupError:
            pass


async def _kill_process_group(proc: asyncio.subprocess.Process) -> bool:
    """SIGTERM the group, escalate to SIGKILL after the grace window.

    Returns True when escalation to SIGKILL was required.
    """
    if proc.returncode is not None:
        return False
    await _signal_process_group(proc, signal.SIGTERM)
    try:
        await asyncio.wait_for(proc.wait(), timeout=TERMINATE_GRACE_SECONDS)
        return False
    except asyncio.TimeoutError:
        pass
    await _signal_process_group(proc, signal.SIGKILL)
    await proc.wait()
    return True


async def _wait_for_disconnect(request: Request) -> bool:
    """Poll the ASGI disconnect signal until the client goes away."""
    while True:
        try:
            if await request.is_disconnected():
                return True
        except Exception:
            # A broken disconnect probe must not kill the watcher task (the
            # /cancel endpoint remains as the explicit fallback path).
            await asyncio.sleep(0.05)
            continue
        await asyncio.sleep(0.05)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/cancel/{task_id}")
async def cancel_execution(
    task_id: uuid.UUID,
    x_runner_token: str | None = Header(default=None),
):
    """Explicit cancellation fallback when TCP disconnect is delayed."""
    _require_runner_token(x_runner_token)
    active = _ACTIVE.get(str(task_id))
    if active is None:
        return {"task_id": str(task_id), "found": False, "cancelling": False}
    active.cancel_event.set()
    return {"task_id": str(task_id), "found": True, "cancelling": True}


@app.post("/exec")
async def execute(
    payload: ExecRequest,
    request: Request,
    x_runner_token: str | None = Header(default=None),
):
    _require_runner_token(x_runner_token)
    if not re.fullmatch(r"https?://[a-zA-Z0-9._:-]+(?:/[a-zA-Z0-9._/-]*)?", payload.sdk_url):
        raise HTTPException(status_code=422, detail="Invalid SDK endpoint")
    task_dir = (WORKSPACE_ROOT / str(payload.task_id)).resolve()
    if WORKSPACE_ROOT not in task_dir.parents:
        raise HTTPException(status_code=422, detail="Invalid task workspace")
    task_dir.mkdir(parents=True, exist_ok=True)
    script_path = task_dir / f"runner_{payload.turn_number}_{secrets.token_hex(8)}.py"
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        # Minimal system vars so CPython can initialise on Windows dev hosts
        # (missing SYSTEMROOT breaks Winsock/asyncio import with WinError 10106).
        **{
            key: os.environ[key]
            for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP")
            if key in os.environ
        },
        "HOME": str(task_dir),
        "PYTHONPATH": "/app",
        "STATE_DIR": str(task_dir),
        "TASK_ID": str(payload.task_id),
        "TURN_NUMBER": str(payload.turn_number),
        "SAC_SDK_URL": payload.sdk_url.rstrip("/"),
        "SAC_SDK_TOKEN": payload.sdk_token,
    }
    script_path.write_text(payload.script, encoding="utf-8")
    active = _ActiveExecution(task_id=str(payload.task_id))
    _ACTIVE[active.task_id] = active
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(script_path),
            cwd=str(task_dir), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        active.proc = proc
        communicate_task = asyncio.create_task(proc.communicate())
        disconnect_task = asyncio.create_task(_wait_for_disconnect(request))
        cancel_task = asyncio.create_task(active.cancel_event.wait())
        watchers = {communicate_task, disconnect_task, cancel_task}
        settlement = "completed"
        stdout = b""
        stderr = b""
        try:
            done, _pending = await asyncio.wait(
                watchers,
                timeout=payload.timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                # Execution timeout: kill the whole process group.
                settlement = "timed_out"
                escalated = await _kill_process_group(proc)
                if escalated:
                    settlement = "killed"
                stdout, stderr = await communicate_task
                if not stderr:
                    stderr = b"Sandbox execution timed out."
            elif communicate_task in done:
                settlement = "completed"
                stdout, stderr = communicate_task.result()
            else:
                # Client disconnect or explicit /cancel won the race.
                settlement = "cancelled"
                escalated = await _kill_process_group(proc)
                if escalated:
                    settlement = "killed"
                stdout, stderr = await communicate_task
        except asyncio.CancelledError:
            # The runner task itself is being torn down (shutdown): never
            # leave the child running.
            settlement = "cancelled"
            await _kill_process_group(proc)
            raise
        finally:
            for watcher in watchers:
                watcher.cancel()
            await asyncio.gather(*watchers, return_exceptions=True)
        return {
            "stdout": stdout.decode(errors="replace")[-100_000:],
            "stderr": stderr.decode(errors="replace")[-100_000:],
            "returncode": proc.returncode if settlement == "completed" else -1,
            "settlement": settlement,
        }
    finally:
        _ACTIVE.pop(active.task_id, None)
        script_path.unlink(missing_ok=True)
