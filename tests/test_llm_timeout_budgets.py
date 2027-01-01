"""Timeout budgets: overall complete() budget, stream attempt deadline,
and SDK client timeouts for the native Anthropic/Google adapters.

The incident behind this slice: a turn hung for ~282s because one
gateway.complete() call could stretch across attempts x SDK read timeouts
x backoff with no overall bound, and the Google/Anthropic SDK clients were
constructed without any timeout at all.
"""
from __future__ import annotations

import asyncio
import time
import uuid

import httpx
import pytest

from app.config.settings import settings
from app.core.llm.adapters.anthropic import AnthropicAdapter
from app.core.llm.adapters.google import GoogleAdapter
from app.core.llm.retry import RetryPolicy
from app.core.llm.types import LLMError, LLMFailureCode, LLMResult, LLMRouteConfig, PreparedLLMCall
from app.core.llm.watchdog import watch_stream
from app.services.chat.direct_rag_fallback import _translate_retrieval_query
from app.services.llm.gateway import LLMGateway


def _route(**overrides) -> LLMRouteConfig:
    values = {
        "provider": "openai",
        "model": "fake-model",
        "api_key": "sk-test-key-1234567890",
        "is_platform": True,
    }
    values.update(overrides)
    return LLMRouteConfig(**values)


def _chunk(text: str = ""):
    from app.core.llm.types import LLMStreamChunk

    return LLMStreamChunk(delta_text=text)


# -- watchdog total deadline ----------------------------------------------------

@pytest.mark.anyio
async def test_watchdog_total_deadline_cuts_a_slow_dripping_stream():
    async def dripping():
        for _ in range(100):
            yield _chunk("x")
            await asyncio.sleep(0.02)

    seen = 0
    started = time.perf_counter()
    with pytest.raises(LLMError) as excinfo:
        async for _ in watch_stream(dripping(), idle_timeout_s=5.0, total_timeout_s=0.09):
            seen += 1
    elapsed = time.perf_counter() - started
    assert excinfo.value.code == LLMFailureCode.TIMEOUT
    assert "total timeout" in str(excinfo.value)
    # Chunks were flowing (idle timer never fired); the total bound cut it.
    assert seen >= 2
    assert elapsed < 2


@pytest.mark.anyio
async def test_watchdog_without_total_deadline_drains_finite_stream():
    async def finite():
        for _ in range(3):
            yield _chunk("x")
            await asyncio.sleep(0.01)

    chunks = [c async for c in watch_stream(finite(), idle_timeout_s=5.0)]
    assert len(chunks) == 3


# -- gateway complete() overall budget ------------------------------------------


class _HangingAdapter:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, route, messages, **kwargs):
        self.calls += 1
        await asyncio.sleep(30)
        return LLMResult(content="never")

    async def stream(self, route, messages, **kwargs):  # pragma: no cover
        raise AssertionError("unused")


class _InstantAdapter:
    async def complete(self, route, messages, **kwargs):
        return LLMResult(content="ok", usage={"input_tokens": 1, "output_tokens": 1})

    async def stream(self, route, messages, **kwargs):  # pragma: no cover
        raise AssertionError("unused")


@pytest.mark.anyio
async def test_complete_budget_bounds_the_whole_call_including_retries(monkeypatch):
    monkeypatch.setattr(settings, "LLM_COMPLETE_TIMEOUT_SECONDS", 0.3)
    adapter = _HangingAdapter()
    gateway = LLMGateway(adapter=adapter)
    started = time.perf_counter()
    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(
            PreparedLLMCall(route=_route()), [{"role": "user", "content": "hi"}]
        )
    elapsed = time.perf_counter() - started
    assert excinfo.value.code == LLMFailureCode.TIMEOUT
    assert excinfo.value.is_retryable is False
    assert "budget" in str(excinfo.value)
    # One hanging attempt was cancelled by the budget; no retry storm.
    assert adapter.calls == 1
    assert elapsed < 3


@pytest.mark.anyio
async def test_complete_within_budget_returns_normally(monkeypatch):
    monkeypatch.setattr(settings, "LLM_COMPLETE_TIMEOUT_SECONDS", 5.0)
    gateway = LLMGateway(adapter=_InstantAdapter())
    result = await gateway.complete(
        PreparedLLMCall(route=_route()), [{"role": "user", "content": "hi"}]
    )
    assert result.content == "ok"


class _RetryableFailureAdapter:
    """Fails immediately with a retryable provider error."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, route, messages, **kwargs):
        self.calls += 1
        raise TimeoutError("provider stalled")

    async def stream(self, route, messages, **kwargs):  # pragma: no cover
        raise AssertionError("unused")


@pytest.mark.anyio
async def test_complete_attempt_timeout_is_retryable_and_bounded(monkeypatch):
    """One stalled attempt is cut by the per-attempt bound, then retried."""
    monkeypatch.setattr(settings, "LLM_COMPLETE_TIMEOUT_SECONDS", 5.0)
    monkeypatch.setattr(settings, "LLM_COMPLETE_ATTEMPT_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(settings, "LLM_RETRY_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(settings, "LLM_RETRY_BASE_DELAY_SECONDS", 0.01)
    monkeypatch.setattr(settings, "LLM_RETRY_MAX_DELAY_SECONDS", 0.01)
    adapter = _HangingAdapter()
    gateway = LLMGateway(adapter=adapter)
    started = time.perf_counter()
    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(
            PreparedLLMCall(route=_route()), [{"role": "user", "content": "hi"}]
        )
    elapsed = time.perf_counter() - started
    assert excinfo.value.code == LLMFailureCode.TIMEOUT
    # The attempt timeout is retryable: the gateway retried once inside the
    # overall budget instead of failing on the first stall.
    assert adapter.calls == 2
    assert elapsed < 3


@pytest.mark.anyio
async def test_complete_total_budget_cuts_the_retry_backoff(monkeypatch):
    """A long Retry-After style backoff cannot outlive the total budget."""
    monkeypatch.setattr(settings, "LLM_COMPLETE_TIMEOUT_SECONDS", 0.4)
    monkeypatch.setattr(settings, "LLM_COMPLETE_ATTEMPT_TIMEOUT_SECONDS", 5.0)
    monkeypatch.setattr(settings, "LLM_RETRY_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(settings, "LLM_RETRY_BASE_DELAY_SECONDS", 30.0)
    monkeypatch.setattr(settings, "LLM_RETRY_MAX_DELAY_SECONDS", 30.0)
    adapter = _RetryableFailureAdapter()
    gateway = LLMGateway(
        adapter=adapter,
        retry_policy=RetryPolicy(
            max_attempts=3, base_delay_s=30.0, max_delay_s=30.0, jitter=False
        ),
    )
    started = time.perf_counter()
    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(
            PreparedLLMCall(route=_route()), [{"role": "user", "content": "hi"}]
        )
    elapsed = time.perf_counter() - started
    assert excinfo.value.code == LLMFailureCode.TIMEOUT
    assert "budget" in str(excinfo.value)
    assert elapsed < 3
    # The first attempt failed fast; the 30s backoff was cancelled.
    assert adapter.calls == 1


# -- gateway stream attempt deadline -----------------------------------------------


class _HangingStreamAdapter:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, route, messages, **kwargs):  # pragma: no cover
        raise AssertionError("unused")

    async def stream(self, route, messages, **kwargs):
        # Async generator function (like the real adapters): the body only
        # runs once the gateway starts pulling chunks.
        self.calls += 1
        await asyncio.sleep(30)
        yield _chunk("never")


@pytest.mark.anyio
async def test_gateway_stream_attempt_total_timeout(monkeypatch):
    monkeypatch.setattr(settings, "LLM_STREAM_ATTEMPT_TIMEOUT_SECONDS", 0.25)
    monkeypatch.setattr(settings, "LLM_RETRY_MAX_ATTEMPTS", 1)
    adapter = _HangingStreamAdapter()
    gateway = LLMGateway(adapter=adapter)
    started = time.perf_counter()
    with pytest.raises(LLMError) as excinfo:
        async for _ in gateway.stream(
            PreparedLLMCall(route=_route(), idle_timeout_s=30.0),
            [{"role": "user", "content": "hi"}],
        ):
            pass
    elapsed = time.perf_counter() - started
    assert excinfo.value.code == LLMFailureCode.TIMEOUT
    assert "total timeout" in str(excinfo.value)
    assert adapter.calls == 1
    assert elapsed < 3


# -- fallback path ----------------------------------------------------------------


@pytest.mark.anyio
async def test_direct_rag_fallback_translation_is_budget_bounded(monkeypatch):
    """The direct-RAG fallback's translation helper cannot hang forever."""
    monkeypatch.setattr(settings, "LLM_COMPLETE_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(settings, "LLM_COMPLETE_ATTEMPT_TIMEOUT_SECONDS", 0.3)
    gateway = LLMGateway(adapter=_HangingAdapter())
    monkeypatch.setattr(
        gateway,
        "prepare_call",
        lambda **kwargs: PreparedLLMCall(route=_route()),
    )
    monkeypatch.setattr(
        "app.services.chat.direct_rag_fallback.get_llm_gateway", lambda: gateway
    )
    started = time.perf_counter()
    with pytest.raises(LLMError) as excinfo:
        await _translate_retrieval_query(
            f"câu hỏi {uuid.uuid4()}", str(uuid.uuid4()), {}, None
        )
    elapsed = time.perf_counter() - started
    assert excinfo.value.code == LLMFailureCode.TIMEOUT
    assert elapsed < 3


# -- SDK client timeouts ----------------------------------------------------------


@pytest.mark.anyio
async def test_anthropic_client_built_with_pool_timeout(monkeypatch):
    captured: dict = {}

    class FakeAsyncAnthropic:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("anthropic.AsyncAnthropic", FakeAsyncAnthropic)
    adapter = AnthropicAdapter()
    await adapter._client(_route(provider="anthropic", model="claude-test"))
    assert captured["max_retries"] == 0
    timeout = captured["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.read == 120.0
    assert timeout.connect == 10.0


@pytest.mark.anyio
async def test_google_client_built_with_pool_timeout_in_ms(monkeypatch):
    captured: dict = {}

    class FakeGenAIClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("google.genai.Client", FakeGenAIClient)
    adapter = GoogleAdapter()
    await adapter._client(_route(provider="google", model="gemini-test"))
    # google.genai HttpOptions.timeout is milliseconds.
    assert captured["http_options"].timeout == 120_000
