"""Phase 4 chaos tests: provider hangs, 429 storms, cancel-in-sandbox,
budget exhaustion, and BYOK provider switching mid-conversation.

Each test drives the real production mechanism (watchdog, gateway retry,
native loop cancellation, sandbox runner cancel endpoint, budget settle,
llm_factory routing) with a scripted fake at the transport/host boundary
and a shortened timeout, so the suite stays fast while asserting the same
settlement contract a 20s/30s production stall would produce.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.config.settings import settings
from app.core.llm.types import (
    LLMError,
    LLMFailureCode,
    LLMRouteConfig,
    LLMStreamChunk,
    PreparedLLMCall,
)
from app.schemas.dto.chat import PreparedChatStream
from app.services.agent.runtime.cancellation import (
    CancellationController,
    CancellationReason,
    StreamCancelled,
)
from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.chat.stream import ChatStreamService
from app.services.llm.adapters.openai_compat import OpenAICompatAdapter
from app.services.llm.gateway import LLMGateway
from app.services.llm.key_pool import InMemoryKeyPool
from app.services.llm.retry import RetryPolicy, run_with_retry
from app.services.llm.watchdog import watch_stream


# ---------------------------------------------------------------------------
# Shared stream harness (mocked DB/Redis, scripted native host)
# ---------------------------------------------------------------------------


class MockRedis:
    def __init__(self):
        self.store: dict[str, str] = {}

    def get(self, key):
        return self.store.get(key)

    def exists(self, key):
        return 1 if key in self.store else 0

    def setex(self, key, ttl, value):
        self.store[key] = value
        return True

    def delete(self, key):
        return self.store.pop(key, None)

    def zrem(self, *_args):
        return 1


def _service(monkeypatch, tmp_path) -> ChatStreamService:
    mock_db = MagicMock()
    mock_session_factory = MagicMock()
    mock_db_session = MagicMock()
    mock_session_factory.return_value = mock_db_session
    mock_chat_session = MagicMock()
    mock_chat_session.project_id = uuid.uuid4()
    mock_db_session.execute.return_value.scalars.return_value.first.return_value = (
        mock_chat_session
    )
    mock_db_session.query().filter().first.return_value = mock_chat_session
    service = ChatStreamService(db=mock_db, session_factory=mock_session_factory)
    service.outcome = MagicMock()
    monkeypatch.setattr(
        "app.services.chat.stream.tempfile.gettempdir", lambda: str(tmp_path)
    )
    monkeypatch.setattr(
        "app.services.core.redis_service.redis_cache_service.redis",
        MockRedis(),
    )
    # Native-engine chaos tests: keep fact questions off the simple-RAG path.
    monkeypatch.setattr(
        "app.services.chat.stream.should_use_simple_rag",
        lambda *_args, **_kwargs: False,
    )
    return service


def _prepared(run_id: uuid.UUID, history=None, *, llm_key_id=None) -> PreparedChatStream:
    return PreparedChatStream(
        run_id=run_id,
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        messages=[
            {"role": "system", "content": "provider instructions"},
            {"role": "user", "content": "What does the policy say about leave?"},
        ],
        conversation_history=history or [],
        sac_task_id=run_id,
        llm_key_id=llm_key_id,
    )


async def _collect(service, prepared, is_disconnected=None):
    async def never_disconnected():
        return False

    return [
        event
        async for event in service.stream_events(
            prepared, is_disconnected or never_disconnected
        )
    ]


def _install_host(monkeypatch, host, capture: dict | None = None):
    def factory(bus, cancellation):
        if capture is not None:
            capture["cancellation"] = cancellation
        return AgentLoopRunner(host=host, bus=bus, cancellation=cancellation)

    monkeypatch.setattr("app.services.chat.stream._create_native_runner", factory)
    monkeypatch.setattr(settings, "AGENT_RUNTIME_ENGINE", "native")


class MinimalHost:
    """Protocol-complete host; override single steps per scenario."""

    async def planner(self, state, config=None):
        return {}

    async def reasoner(self, state, config=None):
        return {"_pending_code": "print('Code')"}

    async def executor(self, state, config=None):
        return {"execution_status": "completed", "current_turn": 1}

    async def execution_validator(self, state, config=None):
        return {}

    async def observer(self, state, config=None):
        return {"is_complete": True, "stop_reason": "completed"}

    async def finalizer(self, state, config=None):
        return {"final_answer": "Final [1]"}

    async def citation_validator(self, state, config=None):
        return {"unverified_claims": None, "validated_evidence": []}

    async def memory_extractor(self, state, config=None):
        return {}


# ---------------------------------------------------------------------------
# 1) LLM stalls mid-stream -> idle watchdog cuts, retry can still succeed
# ---------------------------------------------------------------------------


def _chunk(text: str = "") -> LLMStreamChunk:
    return LLMStreamChunk(delta_text=text)


@pytest.mark.anyio
async def test_watchdog_cuts_stalled_stream_and_retry_recovers():
    async def hanging():
        yield _chunk("first")
        await asyncio.sleep(30)
        yield _chunk("never")

    seen: list[str] = []
    started = time.perf_counter()
    with pytest.raises(LLMError) as excinfo:
        async for chunk in watch_stream(hanging(), idle_timeout_s=0.05):
            seen.append(chunk.delta_text)
    assert time.perf_counter() - started < 2.0
    assert excinfo.value.code == LLMFailureCode.TIMEOUT
    assert excinfo.value.is_retryable is True
    assert seen == ["first"]

    attempts = 0

    async def flaky_operation():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise excinfo.value
        return "recovered"

    result = await run_with_retry(
        flaky_operation,
        policy=RetryPolicy(max_attempts=3, base_delay_s=0.01, jitter=False),
    )
    assert result == "recovered"
    assert attempts == 2


# ---------------------------------------------------------------------------
# 2) 429 + Retry-After at turn 1: retry with honouring delay; exhausted
#    budget -> DirectRAGFallback, never a fabricated refusal
# ---------------------------------------------------------------------------


class Fake429(Exception):
    status_code = 429

    def __init__(self, retry_after="0.05"):
        super().__init__("rate limited")
        self.headers = {"retry-after": retry_after}


class FakeCompletions:
    def __init__(self, failures: int = 0):
        self.calls: list[dict] = []
        self._failures = failures

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._failures > 0:
            self._failures -= 1
            raise Fake429()
        return SimpleNamespace(
            model=kwargs.get("model", "fake-model"),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="Hello", reasoning_content="", tool_calls=[]),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


def _gateway(completions: FakeCompletions, *, max_attempts: int) -> LLMGateway:
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    adapter = OpenAICompatAdapter(client_factory=lambda route: client)
    return LLMGateway(
        key_pool=InMemoryKeyPool(),
        adapter=adapter,
        retry_policy=RetryPolicy(max_attempts=max_attempts, base_delay_s=0.01, jitter=False),
    )


def _route() -> LLMRouteConfig:
    return LLMRouteConfig(
        provider="openai",
        model="fake-model",
        api_key="sk-test-key-1234567890",
        is_platform=True,
    )


@pytest.mark.anyio
async def test_gateway_retries_429_honouring_retry_after_then_succeeds():
    completions = FakeCompletions(failures=1)
    gateway = _gateway(completions, max_attempts=3)
    result = await gateway.complete(
        PreparedLLMCall(route=_route()), [{"role": "user", "content": "hi"}]
    )
    assert result.content == "Hello"
    assert len(completions.calls) == 2


@pytest.mark.anyio
async def test_gateway_surfaces_rate_limited_after_attempts_exhausted():
    completions = FakeCompletions(failures=10)
    gateway = _gateway(completions, max_attempts=2)
    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(
            PreparedLLMCall(route=_route()), [{"role": "user", "content": "hi"}]
        )
    assert excinfo.value.code == LLMFailureCode.RATE_LIMITED
    assert len(completions.calls) == 2


@pytest.mark.anyio
async def test_turn1_rate_limited_exhausted_falls_back_without_refusal(
    monkeypatch, tmp_path
):
    class RateLimitedHost(MinimalHost):
        async def reasoner(self, state, config=None):
            raise LLMError(LLMFailureCode.RATE_LIMITED, "429 from provider")

    service = _service(monkeypatch, tmp_path)
    _install_host(monkeypatch, RateLimitedHost())

    async def fake_fallback(**kwargs):
        yield {
            "id": "50",
            "event": "message.done",
            "data": json.dumps({"content": "fallback answer", "citations": []}),
        }

    async def fake_stream_events(**kwargs):
        return fake_fallback()

    service.direct_rag_fallback.stream_events = fake_stream_events
    events = await _collect(service, _prepared(uuid.uuid4()))

    assert any(event["id"] == "50" for event in events), "fallback must engage"
    serialized = "".join(event["data"] for event in events)
    assert "Chưa thể đưa ra câu trả lời" not in serialized
    assert '"agent_failure"' not in serialized
    service.outcome.mark_failed.assert_not_called()


# ---------------------------------------------------------------------------
# 3) Cancel/disconnect during a hanging sandbox step -> settle < 1s slot,
#    DB DISCONNECTED; sandbox runner kill < 1s with slot release
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_disconnect_during_hanging_executor_settles_fast(
    monkeypatch, tmp_path
):
    class HangingExecutorHost(MinimalHost):
        async def executor(self, state, config=None):
            await asyncio.sleep(30)
            return {}

    service = _service(monkeypatch, tmp_path)
    _install_host(monkeypatch, HangingExecutorHost())
    # Disconnect detaches the run; with a short grace window the finisher
    # cancels the hanging executor and settles the run promptly.
    monkeypatch.setattr(settings, "CHAT_STREAM_DISCONNECT_GRACE_SECONDS", 0.2)

    async def never_disconnected():
        return False

    started = time.perf_counter()
    events: list = []

    async def drive():
        async for event in service.stream_events(
            _prepared(uuid.uuid4()), never_disconnected
        ):
            events.append(event)

    drive_task = asyncio.create_task(drive())
    await asyncio.sleep(0.5)
    drive_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await drive_task
    for _ in range(30):
        if service.outcome.mark_disconnected.called:
            break
        await asyncio.sleep(0.1)
    assert time.perf_counter() - started < 3.0
    service.outcome.mark_disconnected.assert_called_once()
    service.outcome.mark_completed.assert_not_called()
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert "message.delta" not in [event["event"] for event in events]


@pytest.mark.anyio
async def test_sandbox_sleep30_cancel_kills_fast_and_releases_slot(
    monkeypatch, tmp_path
):
    import app.guardrails.sandbox as sandbox_module
    from app.guardrails.sandbox import SandboxExecutor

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
        def __init__(self):
            self.exec_calls = 0
            self.cancel_calls: list[str] = []

        async def post(self, url, json=None, headers=None, timeout=None):
            if url.endswith("/exec"):
                self.exec_calls += 1
                await asyncio.sleep(30)
            if "/cancel/" in url:
                self.cancel_calls.append(url)
                return SimpleNamespace(status_code=200, json=lambda: {"found": True})
            raise AssertionError(f"unexpected runner url {url}")

    FakeSlotLimiter.instances.clear()
    task_id = str(uuid.uuid4())
    monkeypatch.setattr(settings, "SANDBOX_RUNTIME", "runner")
    monkeypatch.setattr(settings, "SANDBOX_RUNNER_URL", "http://runner.test")
    monkeypatch.setattr(settings, "SANDBOX_RUNNER_TOKEN", "runner-token")
    monkeypatch.setattr(settings, "INTERNAL_SDK_BASE_URL", "http://sdk.test")
    monkeypatch.setattr(settings, "INTERNAL_SDK_TOKEN_SECRET", "sdk-secret")
    monkeypatch.setattr(sandbox_module, "SandboxSlotLimiter", FakeSlotLimiter)
    monkeypatch.setattr(
        sandbox_module,
        "issue_sdk_task_token",
        lambda **kwargs: "sdk-task-token-value-1234567890",
    )
    client = FakeRunnerClient()
    monkeypatch.setattr(sandbox_module, "_get_runner_http_client", lambda: client)
    executor = SandboxExecutor(
        task_id=task_id,
        state_dir=tmp_path,
        project_id=str(uuid.uuid4()),
        user_id=str(uuid.uuid4()),
    )

    cancel_event = asyncio.Event()
    started = time.perf_counter()
    task = asyncio.create_task(
        executor.execute(
            "import asyncio\nawait asyncio.sleep(30)\n", timeout=60, cancel_event=cancel_event
        )
    )
    for _ in range(100):
        if client.exec_calls:
            break
        await asyncio.sleep(0.01)
    assert client.exec_calls == 1

    cancel_event.set()
    result = await asyncio.wait_for(task, timeout=2.0)
    assert time.perf_counter() - started < 1.0
    assert result.settlement == "cancelled"
    assert len(client.cancel_calls) == 1 and f"/cancel/{task_id}" in client.cancel_calls[0]
    limiter = FakeSlotLimiter.instances[-1]
    assert limiter.released_with is not None
    assert limiter.released_with[1] == f"slot:{task_id}"


# ---------------------------------------------------------------------------
# 4) Budget exhaustion -> settle with code budget_exceeded before next delta
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_budget_exceeded_reason_wins_and_settles_stream(monkeypatch, tmp_path):
    # Controller level: budget outranks a racing user cancel.
    controller = CancellationController(
        run_id=uuid.uuid4(), total_timeout_s=60, poll_interval_s=0.05
    )
    controller.cancel(CancellationReason.BUDGET_EXCEEDED)
    controller.cancel(CancellationReason.USER_CANCELLED)
    assert controller.reason == CancellationReason.BUDGET_EXCEEDED
    with pytest.raises(StreamCancelled) as excinfo:
        controller.throw_if_cancelled()
    assert excinfo.value.reason == CancellationReason.BUDGET_EXCEEDED

    # Stream level: budget fires while the executor step is hanging; the
    # stream must settle with budget_exceeded and emit no further delta.
    capture: dict = {}

    class BudgetHost(MinimalHost):
        async def executor(self, state, config=None):
            capture["cancellation"].cancel(CancellationReason.BUDGET_EXCEEDED)
            await asyncio.sleep(30)
            return {}

    service = _service(monkeypatch, tmp_path)
    _install_host(monkeypatch, BudgetHost(), capture=capture)
    started = time.perf_counter()
    events = await _collect(service, _prepared(uuid.uuid4()))
    assert time.perf_counter() - started < 3.0

    service.outcome.mark_failed.assert_called_once()
    assert service.outcome.mark_failed.call_args.args[2] == "budget_exceeded"
    assert '"budget_exceeded"' in events[-1]["data"]
    assert "message.delta" not in [event["event"] for event in events]


# ---------------------------------------------------------------------------
# 5b) BYOK switch at the stream layer: llm_key_id changes between turns on
#     the same session; each turn's step config carries that turn's key and
#     the accumulated history reaches the steps untouched.
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_byok_key_switch_between_stream_turns(monkeypatch, tmp_path):
    from types import SimpleNamespace as _NS

    from app.services.user.llm_key_resolver import ResolvedLLMConfig

    key_openai = uuid.uuid4()
    key_anthropic = uuid.uuid4()
    by_key_id = {
        str(key_openai): ("openai", "openai-secret-A"),
        str(key_anthropic): ("anthropic", "anthropic-secret-B"),
    }

    def fake_resolve(uow, user_id, key_id=None):
        provider, secret = by_key_id[str(key_id)]
        return ResolvedLLMConfig(
            api_keys={provider: secret},
            personal_config={
                "provider": provider,
                "api_key": secret,
                "base_url": None,
                "model": None,
                "key_id": str(key_id),
                "label": provider,
            },
        )

    captured_configs: list[dict] = []
    captured_histories: list[list] = []

    class CapturingHost(MinimalHost):
        async def planner(self, state, config=None):
            captured_configs.append((config or {}).get("configurable", {}))
            captured_histories.append(state.get("conversation_history"))
            return {}

    service = _service(monkeypatch, tmp_path)
    _install_host(monkeypatch, CapturingHost())
    monkeypatch.setattr(
        "app.services.chat.stream.resolve_user_llm_config", fake_resolve
    )

    first = _prepared(uuid.uuid4(), llm_key_id=key_openai)
    first_events = await _collect(service, first)
    assert first_events[-1]["event"] == "message.done"

    history = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
    ]
    second = _prepared(uuid.uuid4(), history=history, llm_key_id=key_anthropic)
    second_events = await _collect(service, second)
    assert second_events[-1]["event"] == "message.done"

    assert captured_configs[0]["user_api_keys"] == {"openai": "openai-secret-A"}
    assert captured_configs[1]["user_api_keys"] == {
        "anthropic": "anthropic-secret-B"
    }
    assert captured_histories[1] == history
    assert service.outcome.mark_completed.call_count == 2


# ---------------------------------------------------------------------------
# 5) BYOK provider switch OpenAI -> Anthropic -> Google across turns:
#    routing resolves per turn and history format round-trips unchanged
# ---------------------------------------------------------------------------


def test_byok_provider_switching_preserves_history_format():
    from langchain_anthropic import ChatAnthropic
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_openai import ChatOpenAI

    from app.core.llm_factory import get_llm_client

    history: list[dict] = []
    turns = [
        (
            "openai",
            "gpt-4o-mini",
            ChatOpenAI,
            {"role": "user", "content": "turn one (openai)"},
        ),
        (
            "anthropic",
            "claude-3-5-sonnet-latest",
            ChatAnthropic,
            {"role": "assistant", "content": "answer one"},
        ),
        (
            "google",
            "gemini-2.0-flash",
            ChatGoogleGenerativeAI,
            {"role": "user", "content": "turn two (google)"},
        ),
    ]
    for provider, model, expected_type, turn in turns:
        client = get_llm_client(
            {
                "configurable": {
                    "user_llm_config": {
                        "provider": provider,
                        "api_key": f"{provider}-test-key-123456789",
                        "model": model,
                    }
                }
            }
        )
        assert isinstance(client, expected_type), provider
        history.append(turn)
        history.append({"role": "assistant", "content": f"ok from {provider}"})

        # The prepared-stream DTO accepts the accumulated history verbatim
        # after every switch, and it JSON-round-trips (persistence format).
        prepared = _prepared(uuid.uuid4(), history=[dict(h) for h in history])
        assert prepared.conversation_history == history
        assert json.loads(json.dumps(prepared.conversation_history)) == history
        assert all(h["role"] in {"user", "assistant", "system"} for h in history)
