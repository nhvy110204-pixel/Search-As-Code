"""Phase 2 contract tests: SandboxExecutor cancellation via fake runner.

The fake HTTP client never completes ``/exec`` (sleeps), so a cancel must
resolve in well under a second, fire ``POST /cancel/{task_id}``, and always
release the sandbox slot.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from types import SimpleNamespace

import pytest

import app.guardrails.sandbox as sandbox_module
from app.config.settings import settings
from app.guardrails.sandbox import SandboxExecutor

SLEEP_CODE = "import asyncio\nawait asyncio.sleep(30)\nprint('done')\n"
QUICK_CODE = "print('quick')\n"


class FakeSlotLimiter:
    instances: list["FakeSlotLimiter"] = []

    def __init__(self):
        self.acquired_with = None
        self.released_with = None
        FakeSlotLimiter.instances.append(self)

    def acquire(self, user_id, task_id):
        self.acquired_with = (user_id, task_id)
        return f"slot:{task_id}"

    def release(self, user_id, slot_id):
        self.released_with = (user_id, slot_id)


class FakeRunnerClient:
    def __init__(self, *, hang: bool = True, cancel_fails: bool = False):
        self.hang = hang
        self.cancel_fails = cancel_fails
        self.exec_calls = 0
        self.cancel_calls: list[str] = []

    async def post(self, url, json=None, headers=None, timeout=None):
        if url.endswith("/exec"):
            self.exec_calls += 1
            if self.hang:
                await asyncio.sleep(30)
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "stdout": "quick\n",
                    "stderr": "",
                    "returncode": 0,
                    "settlement": "completed",
                },
            )
        if "/cancel/" in url:
            self.cancel_calls.append(url)
            if self.cancel_fails:
                raise RuntimeError("runner unreachable")
            return SimpleNamespace(status_code=200, json=lambda: {"found": True})
        raise AssertionError(f"unexpected runner url {url}")


@pytest.fixture
def runner_setup(monkeypatch, tmp_path):
    FakeSlotLimiter.instances.clear()
    user_id = str(uuid.uuid4())
    task_id = str(uuid.uuid4())
    monkeypatch.setattr(settings, "SANDBOX_RUNTIME", "runner")
    monkeypatch.setattr(settings, "SANDBOX_RUNNER_URL", "http://runner.test")
    monkeypatch.setattr(settings, "SANDBOX_RUNNER_TOKEN", "runner-token")
    monkeypatch.setattr(settings, "INTERNAL_SDK_BASE_URL", "http://sdk.test")
    monkeypatch.setattr(settings, "INTERNAL_SDK_TOKEN_SECRET", "sdk-secret")
    # sandbox.py binds both names at import time (top-level imports), so the
    # patch target is where they are used, not where they are defined.
    monkeypatch.setattr(
        sandbox_module, "SandboxSlotLimiter", FakeSlotLimiter
    )
    monkeypatch.setattr(
        sandbox_module,
        "issue_sdk_task_token",
        lambda **kwargs: "sdk-task-token-value-1234567890",
    )

    def make_executor(client: FakeRunnerClient) -> SandboxExecutor:
        monkeypatch.setattr(
            sandbox_module, "_get_runner_http_client", lambda: client
        )
        return SandboxExecutor(
            task_id=task_id,
            state_dir=tmp_path,
            project_id=str(uuid.uuid4()),
            user_id=user_id,
        )

    return make_executor, task_id, user_id


@pytest.mark.anyio
async def test_cancel_event_stops_hanging_execution_under_one_second(runner_setup):
    make_executor, task_id, _user_id = runner_setup
    client = FakeRunnerClient(hang=True)
    executor = make_executor(client)
    cancel_event = asyncio.Event()

    started = time.perf_counter()
    task = asyncio.create_task(
        executor.execute(SLEEP_CODE, timeout=60, cancel_event=cancel_event)
    )
    # Wait until /exec is actually in flight, then cancel.
    for _ in range(100):
        if client.exec_calls:
            break
        await asyncio.sleep(0.01)
    assert client.exec_calls == 1

    cancel_event.set()
    result = await asyncio.wait_for(task, timeout=2.0)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0
    assert result.returncode == -4
    assert result.settlement == "cancelled"
    # Explicit fallback endpoint was called with this task id.
    assert len(client.cancel_calls) == 1
    assert f"/cancel/{task_id}" in client.cancel_calls[0]

    limiter = FakeSlotLimiter.instances[-1]
    assert limiter.acquired_with is not None
    assert limiter.released_with is not None
    assert limiter.released_with[1] == f"slot:{task_id}"


@pytest.mark.anyio
async def test_task_cancellation_fires_runner_cancel_and_releases_slot(runner_setup):
    make_executor, task_id, _user_id = runner_setup
    client = FakeRunnerClient(hang=True)
    executor = make_executor(client)

    task = asyncio.create_task(executor.execute(SLEEP_CODE, timeout=60))
    for _ in range(100):
        if client.exec_calls:
            break
        await asyncio.sleep(0.01)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # The fallback cancel post is scheduled; give it a moment to run.
    for _ in range(100):
        if client.cancel_calls:
            break
        await asyncio.sleep(0.01)
    assert client.cancel_calls and f"/cancel/{task_id}" in client.cancel_calls[0]

    limiter = FakeSlotLimiter.instances[-1]
    for _ in range(100):
        if limiter.released_with is not None:
            break
        await asyncio.sleep(0.01)
    assert limiter.released_with is not None


@pytest.mark.anyio
async def test_normal_runner_completion_releases_slot(runner_setup):
    make_executor, task_id, _user_id = runner_setup
    client = FakeRunnerClient(hang=False)
    executor = make_executor(client)

    result = await executor.execute(QUICK_CODE, timeout=60)

    assert result.returncode == 0
    assert result.settlement == "completed"
    assert "quick" in result.stdout
    assert client.cancel_calls == []
    limiter = FakeSlotLimiter.instances[-1]
    assert limiter.released_with is not None
    assert limiter.released_with[1] == f"slot:{task_id}"


@pytest.mark.anyio
async def test_cancel_post_failure_is_swallowed_and_slot_released(runner_setup):
    make_executor, task_id, _user_id = runner_setup
    client = FakeRunnerClient(hang=True, cancel_fails=True)
    executor = make_executor(client)
    cancel_event = asyncio.Event()

    task = asyncio.create_task(
        executor.execute(SLEEP_CODE, timeout=60, cancel_event=cancel_event)
    )
    for _ in range(100):
        if client.exec_calls:
            break
        await asyncio.sleep(0.01)
    cancel_event.set()
    result = await asyncio.wait_for(task, timeout=2.0)

    assert result.returncode == -4
    assert result.settlement == "cancelled"
    limiter = FakeSlotLimiter.instances[-1]
    assert limiter.released_with is not None
    assert limiter.released_with[1] == f"slot:{task_id}"


@pytest.mark.anyio
async def test_pre_cancelled_event_never_acquires_a_slot(runner_setup):
    make_executor, _task_id, _user_id = runner_setup
    client = FakeRunnerClient(hang=True)
    executor = make_executor(client)
    cancel_event = asyncio.Event()
    cancel_event.set()

    result = await executor.execute(SLEEP_CODE, timeout=60, cancel_event=cancel_event)

    assert result.returncode == -4
    assert result.settlement == "cancelled"
    assert client.exec_calls == 0
    assert FakeSlotLimiter.instances == [] or all(
        inst.acquired_with is None for inst in FakeSlotLimiter.instances
    )
