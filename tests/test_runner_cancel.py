"""Phase 2 contract tests: runner /exec cancellation semantics.

Drives the real ``runner/server.py`` endpoint coroutines directly with a
fake ASGI request: client disconnect and explicit ``POST /cancel/{task_id}``
must kill the whole process tree (parent + grandchild), report settlement,
and never hang. Timeout and normal completion are covered too.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from fastapi import HTTPException

RUNNER_PATH = Path(__file__).resolve().parent.parent / "runner" / "server.py"
_spec = importlib.util.spec_from_file_location("runner_server_under_test", RUNNER_PATH)
runner = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = runner  # dataclasses resolve __module__ via sys.modules
_spec.loader.exec_module(runner)

SLEEP_SCRIPT = """
import asyncio
import subprocess
import sys
import os

async def main():
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    with open(os.path.join(os.environ["STATE_DIR"], "child.pid"), "w") as fh:
        fh.write(str(child.pid))
    with open(os.path.join(os.environ["STATE_DIR"], "parent.pid"), "w") as fh:
        fh.write(str(os.getpid()))
    await asyncio.sleep(30)

asyncio.run(main())
"""

QUICK_SCRIPT = "print('quick-complete')\n"


class FakeRequest:
    def __init__(self):
        self.disconnected = asyncio.Event()

    async def is_disconnected(self) -> bool:
        return self.disconnected.is_set()


@pytest.fixture
def runner_env(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUNNER_TOKEN", "runner-token-for-tests")
    monkeypatch.setattr(runner, "WORKSPACE_ROOT", tmp_path)
    return tmp_path


def _payload(script: str, *, timeout: int = 30) -> runner.ExecRequest:
    return runner.ExecRequest(
        task_id=uuid.uuid4(),
        turn_number=1,
        script=script,
        timeout_seconds=timeout,
        sdk_url="http://sdk.internal:8000",
        sdk_token="sdk-token-value-at-least-20-chars",
    )


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return str(pid) in result.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def _wait_for_pids(task_dir: Path, timeout: float = 10.0) -> tuple[int, int]:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        child = task_dir / "child.pid"
        parent = task_dir / "parent.pid"
        if child.exists() and parent.exists():
            return int(parent.read_text()), int(child.read_text())
        await asyncio.sleep(0.05)
    raise AssertionError(f"script did not start in {task_dir}")


@pytest.mark.anyio
async def test_client_disconnect_kills_process_group(runner_env):
    payload = _payload(SLEEP_SCRIPT)
    request = FakeRequest()
    exec_task = asyncio.create_task(
        runner.execute(payload, request, x_runner_token="runner-token-for-tests")
    )
    task_dir = runner_env / str(payload.task_id)
    parent_pid, child_pid = await _wait_for_pids(task_dir)
    assert _pid_alive(parent_pid) and _pid_alive(child_pid)

    request.disconnected.set()
    result = await asyncio.wait_for(exec_task, timeout=10.0)

    assert result["settlement"] in {"cancelled", "killed"}
    assert result["returncode"] == -1
    await asyncio.sleep(0.2)
    assert not _pid_alive(parent_pid)
    assert not _pid_alive(child_pid)  # grandchild cleaned up too
    assert str(payload.task_id) not in runner._ACTIVE


@pytest.mark.anyio
async def test_post_cancel_endpoint_kills_execution(runner_env):
    payload = _payload(SLEEP_SCRIPT)
    request = FakeRequest()  # TCP stays open: disconnect never fires
    exec_task = asyncio.create_task(
        runner.execute(payload, request, x_runner_token="runner-token-for-tests")
    )
    task_dir = runner_env / str(payload.task_id)
    parent_pid, child_pid = await _wait_for_pids(task_dir)

    cancel_result = await runner.cancel_execution(
        payload.task_id, x_runner_token="runner-token-for-tests"
    )
    assert cancel_result["found"] is True
    assert cancel_result["cancelling"] is True

    result = await asyncio.wait_for(exec_task, timeout=10.0)
    assert result["settlement"] in {"cancelled", "killed"}
    await asyncio.sleep(0.2)
    assert not _pid_alive(parent_pid)
    assert not _pid_alive(child_pid)


@pytest.mark.anyio
async def test_cancel_unknown_task_is_a_noop(runner_env):
    result = await runner.cancel_execution(
        uuid.uuid4(), x_runner_token="runner-token-for-tests"
    )
    assert result["found"] is False


@pytest.mark.anyio
async def test_cancel_requires_the_runner_token(runner_env):
    with pytest.raises(HTTPException) as excinfo:
        await runner.cancel_execution(uuid.uuid4(), x_runner_token="wrong")
    assert excinfo.value.status_code == 401


@pytest.mark.anyio
async def test_normal_completion_is_not_killed(runner_env):
    payload = _payload(QUICK_SCRIPT)
    result = await runner.execute(
        payload, FakeRequest(), x_runner_token="runner-token-for-tests"
    )
    assert result["settlement"] == "completed"
    assert result["returncode"] == 0
    assert "quick-complete" in result["stdout"]
    assert str(payload.task_id) not in runner._ACTIVE


PARTIAL_SCRIPT = """
import asyncio
import os
import sys

async def main():
    print("partial-out", flush=True)
    with open(os.path.join(os.environ["STATE_DIR"], "parent.pid"), "w") as fh:
        fh.write(str(os.getpid()))
    await asyncio.sleep(30)

asyncio.run(main())
"""

IGNORE_TERM_SCRIPT = """
import asyncio
import os
import signal

signal.signal(signal.SIGTERM, signal.SIG_IGN)

async def main():
    with open(os.path.join(os.environ["STATE_DIR"], "parent.pid"), "w") as fh:
        fh.write(str(os.getpid()))
    await asyncio.sleep(30)

asyncio.run(main())
"""


@pytest.mark.anyio
async def test_partial_stdout_is_preserved_on_kill(runner_env):
    payload = _payload(PARTIAL_SCRIPT)
    request = FakeRequest()
    exec_task = asyncio.create_task(
        runner.execute(payload, request, x_runner_token="runner-token-for-tests")
    )
    task_dir = runner_env / str(payload.task_id)
    deadline = asyncio.get_running_loop().time() + 10
    while not (task_dir / "parent.pid").exists():
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.05)
    request.disconnected.set()
    result = await asyncio.wait_for(exec_task, timeout=10.0)
    assert result["settlement"] in {"cancelled", "killed"}
    assert "partial-out" in result["stdout"]


@pytest.mark.skipif(os.name != "posix", reason="SIGTERM-ignore escalation is POSIX-specific")
@pytest.mark.anyio
async def test_sigterm_ignoring_process_escalates_to_killed(runner_env):
    payload = _payload(IGNORE_TERM_SCRIPT)
    request = FakeRequest()
    exec_task = asyncio.create_task(
        runner.execute(payload, request, x_runner_token="runner-token-for-tests")
    )
    task_dir = runner_env / str(payload.task_id)
    deadline = asyncio.get_running_loop().time() + 10
    while not (task_dir / "parent.pid").exists():
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.05)
    parent_pid = int((task_dir / "parent.pid").read_text())
    request.disconnected.set()
    result = await asyncio.wait_for(exec_task, timeout=15.0)
    assert result["settlement"] == "killed"
    await asyncio.sleep(0.2)
    assert not _pid_alive(parent_pid)


@pytest.mark.anyio
async def test_execution_timeout_kills_and_reports_timed_out(runner_env):
    payload = _payload(SLEEP_SCRIPT, timeout=1)
    result = await asyncio.wait_for(
        runner.execute(
            payload, FakeRequest(), x_runner_token="runner-token-for-tests"
        ),
        timeout=15.0,
    )
    assert result["settlement"] in {"timed_out", "killed"}
    assert result["returncode"] == -1
    assert "timed out" in result["stderr"].lower()
