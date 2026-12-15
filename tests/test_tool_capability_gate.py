"""Tool-capability gate tests: per-model catalog + runtime route probing.

Covers ``catalog.supports_tool_calling`` (which model families are known
to reject tools vs. default True) and the gateway's runtime probe: a
tools-related 400 marks only that (provider, model, base_url) route,
the current call is retried plain without consuming an attempt or
tripping the circuit breaker, later calls to the same route drop tools
up front, and unrelated 400s / tool-less calls behave exactly as before.
"""
from __future__ import annotations

import logging

import pytest

from app.core.llm.catalog import supports_tool_calling
from app.core.llm.circuit_breaker import CircuitBreakerRegistry, breaker_key_for_route
from app.core.llm.types import (
    LLMError,
    LLMFailureCode,
    LLMResult,
    LLMRouteConfig,
    LLMStreamChunk,
    PreparedLLMCall,
)
from app.services.llm.gateway import LLMGateway
from app.services.llm.key_pool import InMemoryKeyPool
from app.services.llm.retry import RetryPolicy

_SCHEMA = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a thing",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
}

# -- (a) catalog ---------------------------------------------------------------


@pytest.mark.parametrize(
    "provider,model",
    [
        ("openai", "gpt-4o"),
        ("openai_compat", "gpt-4o-mini"),
        ("anthropic", "claude-sonnet-4-5"),
        ("google", "gemini-2.5-flash"),
        ("deepseek", "deepseek-chat"),
        ("deepseek", "deepseek-v4-pro"),  # reasoning efforts, but a chat model
        ("azure", "gpt-4o"),
        # Unknown models on OpenAI-compat routes default True on purpose
        # (custom/vLLM/Ollama endpoints cannot be enumerated statically);
        # the gateway runtime probe protects these.
        ("custom", "totally-unknown-model"),
        ("vllm", "some/local-model"),
        ("ollama", "llama3.1"),
    ],
)
def test_catalog_defaults_chat_and_compat_models_to_true(provider, model):
    assert supports_tool_calling(provider, model) is True


@pytest.mark.parametrize(
    "provider,model",
    [
        ("deepseek", "deepseek-reasoner"),  # reasoning-only, no function calling
        ("openai", "text-embedding-3-small"),
        ("openai", "text-embedding-3-large"),
        ("openai", "text-embedding-ada-002"),
        ("google", "text-embedding-004"),  # embedding check beats provider default
        ("custom", "bge-small-en-v1.5"),  # BGE embedding family
        ("custom", "BAAI/bge-m3"),  # namespaced BGE id
        ("mystery-provider", "whatever"),  # unknown provider fails closed
    ],
)
def test_catalog_rejects_known_non_tool_models(provider, model):
    assert supports_tool_calling(provider, model) is False


# -- fake adapter --------------------------------------------------------------


class _StatusError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code
        self.headers = {}


class _FakeAdapter:
    """Records the tools each attempt carried; rejects per ``mode``.

    ``tools_reject``: any call carrying tools fails with a tools-related
    400 (the shape real compat endpoints return), plain calls succeed.
    ``bad_request``: every call fails with a non-tools 400.
    """

    def __init__(self, mode: str = "tools_reject"):
        self.mode = mode
        self.complete_calls: list[tuple] = []
        self.stream_calls: list[tuple] = []

    async def complete(self, route, messages, **kwargs):
        tools = tuple(kwargs.get("tools") or ())
        self.complete_calls.append(tools)
        if self.mode == "bad_request":
            raise _StatusError("'max_tokens' must be a positive integer")
        if tools:
            raise _StatusError(
                "Invalid value for 'tools': this model does not support tools"
            )
        return LLMResult(
            content="plain-ok",
            usage={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            model=route.model,
            provider=route.provider,
        )

    async def stream(self, route, messages, **kwargs):
        tools = tuple(kwargs.get("tools") or ())
        self.stream_calls.append(tools)
        if tools:
            raise _StatusError(
                "Invalid value for 'tools': this model does not support tools"
            )
        yield LLMStreamChunk(
            delta_text="plain-", model=route.model, provider=route.provider
        )
        yield LLMStreamChunk(
            delta_text="ok",
            finish_reason="stop",
            model=route.model,
            provider=route.provider,
        )


def _gateway(adapter, **overrides) -> LLMGateway:
    kwargs = {
        "key_pool": InMemoryKeyPool(),
        "adapter": adapter,
        "retry_policy": RetryPolicy(max_attempts=3, base_delay_s=0.0, jitter=False),
    }
    kwargs.update(overrides)
    return LLMGateway(**kwargs)


def _route(**overrides) -> LLMRouteConfig:
    values = {
        "provider": "custom",
        "model": "some-unknown-model",
        "api_key": "sk-test-key-1234567890",
        "base_url": "http://localhost:9/v1",
        "is_platform": False,
    }
    values.update(overrides)
    return LLMRouteConfig(**values)


def _prepared(route=None, *, tools=(_SCHEMA,)) -> PreparedLLMCall:
    return PreparedLLMCall(route=route or _route(), tools=tools)


_MESSAGES = [{"role": "user", "content": "hi"}]


# -- (b) runtime probe: complete -------------------------------------------------


@pytest.mark.anyio
async def test_tools_rejection_retries_plain_and_remembers_route(caplog):
    adapter = _FakeAdapter()
    # Threshold 1: a single counted breaker failure would open it, so a
    # CLOSED breaker afterwards proves the probe did not record one.
    registry = CircuitBreakerRegistry(failure_threshold=1, recovery_timeout_s=60)
    gateway = _gateway(adapter, circuit_breakers=registry)
    route = _route()
    prepared = _prepared(route)

    with caplog.at_level(logging.WARNING, logger="app.services.llm.gateway"):
        result = await gateway.complete(prepared, _MESSAGES)

    assert result.content == "plain-ok"
    # First attempt carried tools and was rejected; the retry went plain.
    assert adapter.complete_calls == [(_SCHEMA,), ()]
    assert "tools-unsupported" in caplog.text
    breaker = registry.get_or_create(breaker_key_for_route(route))
    assert breaker.state.value == "closed"
    assert breaker.snapshot()["total_failures"] == 0

    # Later call to the same route: tools dropped from the start.
    result = await gateway.complete(prepared, _MESSAGES)
    assert result.content == "plain-ok"
    assert adapter.complete_calls == [(_SCHEMA,), (), ()]

    # Same provider+model on a different base URL is a different route:
    # tools are attempted there (and only there re-probed).
    other = _prepared(_route(base_url="http://localhost:10/v1"))
    result = await gateway.complete(other, _MESSAGES)
    assert result.content == "plain-ok"
    assert adapter.complete_calls == [(_SCHEMA,), (), (), (_SCHEMA,), ()]


@pytest.mark.anyio
async def test_probe_retry_does_not_consume_attempt_budget():
    adapter = _FakeAdapter()
    gateway = _gateway(
        adapter,
        retry_policy=RetryPolicy(max_attempts=1, base_delay_s=0.0, jitter=False),
    )
    result = await gateway.complete(_prepared(), _MESSAGES)
    assert result.content == "plain-ok"
    assert adapter.complete_calls == [(_SCHEMA,), ()]


# -- (b) runtime probe: stream ----------------------------------------------------


@pytest.mark.anyio
async def test_stream_tools_rejection_retries_plain_and_remembers_route():
    adapter = _FakeAdapter()
    gateway = _gateway(adapter)
    prepared = _prepared()

    chunks = [chunk async for chunk in gateway.stream(prepared, _MESSAGES)]
    assert "".join(c.delta_text for c in chunks) == "plain-ok"
    assert adapter.stream_calls == [(_SCHEMA,), ()]

    chunks = [chunk async for chunk in gateway.stream(prepared, _MESSAGES)]
    assert "".join(c.delta_text for c in chunks) == "plain-ok"
    assert adapter.stream_calls == [(_SCHEMA,), (), ()]


# -- (c) unrelated 400: no marking, behavior unchanged ----------------------------


@pytest.mark.anyio
async def test_non_tools_400_does_not_mark_route():
    adapter = _FakeAdapter(mode="bad_request")
    gateway = _gateway(adapter)
    prepared = _prepared()

    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(prepared, _MESSAGES)
    assert excinfo.value.code == LLMFailureCode.INVALID_REQUEST
    # Non-retryable: exactly one attempt, no plain retry snuck in.
    assert adapter.complete_calls == [(_SCHEMA,)]

    # Route was not marked: a later call still tries with tools.
    with pytest.raises(LLMError):
        await gateway.complete(prepared, _MESSAGES)
    assert adapter.complete_calls == [(_SCHEMA,), (_SCHEMA,)]


# -- (d) no tools: regression ------------------------------------------------------


@pytest.mark.anyio
async def test_no_tools_path_is_unchanged_and_marks_nothing():
    adapter = _FakeAdapter()
    gateway = _gateway(adapter)
    plain = _prepared(tools=())

    result = await gateway.complete(plain, _MESSAGES)
    assert result.content == "plain-ok"
    assert adapter.complete_calls == [()]

    chunks = [chunk async for chunk in gateway.stream(plain, _MESSAGES)]
    assert "".join(c.delta_text for c in chunks) == "plain-ok"
    assert adapter.stream_calls == [()]

    # Nothing was marked by the tool-less calls: tools are still
    # attempted first on a later tool call (rejected, probed, plain).
    result = await gateway.complete(_prepared(), _MESSAGES)
    assert result.content == "plain-ok"
    assert adapter.complete_calls == [(), (_SCHEMA,), ()]
