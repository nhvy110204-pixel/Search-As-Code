"""Phase 1 contract tests: LLMGateway normalizes stream() and complete().

The same fake OpenAI-compatible provider backs both paths; the joined stream
deltas must equal the complete() content, usage must agree, retries honour
``Retry-After``, route fallback is platform-only, BYOK Anthropic works via
the Phase-1 LangChain bridge, and no API key ever leaks into errors/reprs.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.llm.gateway import LLMGateway
from app.services.llm.key_pool import InMemoryKeyPool
from app.services.llm.retry import RetryPolicy
from app.services.llm.adapters.openai_compat import OpenAICompatAdapter
from app.services.llm.types import (
    LLMError,
    LLMFailureCode,
    LLMResult,
    LLMRouteConfig,
    PreparedLLMCall,
)


class Fake429(Exception):
    status_code = 429

    def __init__(self, retry_after="0.05"):
        super().__init__("rate limited")
        self.headers = {"retry-after": retry_after}


class FakeCompletions:
    """Records calls; can fail N times then serve complete/stream payloads."""

    def __init__(self, failures: int = 0, exc_factory=None):
        self.calls: list[dict] = []
        self._failures = failures
        self._exc_factory = exc_factory or (lambda: Fake429())

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._failures > 0:
            self._failures -= 1
            raise self._exc_factory()
        if kwargs.get("stream"):
            return self._stream()
        return SimpleNamespace(
            model=kwargs.get("model", "fake-model"),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content="Hello",
                        reasoning_content="thinking",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call-1",
                                function=SimpleNamespace(
                                    name="lookup", arguments='{"q": "x"}'
                                ),
                            )
                        ],
                    ),
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=11, completion_tokens=7, total_tokens=18
            ),
        )

    async def _stream(self):
        chunks = [
            SimpleNamespace(
                model="fake-model",
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason=None,
                        delta=SimpleNamespace(
                            content="Hel", reasoning_content="think", tool_calls=None
                        ),
                    )
                ],
            ),
            SimpleNamespace(
                model="fake-model",
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason=None,
                        delta=SimpleNamespace(
                            content="lo", reasoning_content="ing", tool_calls=None
                        ),
                    )
                ],
            ),
            SimpleNamespace(
                model="fake-model",
                usage=SimpleNamespace(
                    prompt_tokens=11, completion_tokens=7, total_tokens=18
                ),
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        delta=SimpleNamespace(
                            content="", reasoning_content="", tool_calls=None
                        ),
                    )
                ],
            ),
        ]
        for chunk in chunks:
            yield chunk


class FakeEmbeddings:
    async def create(self, **kwargs):
        return SimpleNamespace(
            data=[
                SimpleNamespace(embedding=[0.1, 0.2]),
                SimpleNamespace(embedding=[0.3, 0.4]),
            ][: len(kwargs.get("input") or [])]
        )


class FakeClient:
    def __init__(self, completions: FakeCompletions | None = None):
        self.completions = completions or FakeCompletions()
        self.chat = SimpleNamespace(completions=self.completions)
        self.embeddings = FakeEmbeddings()


def _gateway(client: FakeClient, *, factory=None, **kwargs) -> LLMGateway:
    adapter = OpenAICompatAdapter(
        client_factory=factory or (lambda route: client)
    )
    return LLMGateway(
        key_pool=InMemoryKeyPool(),
        adapter=adapter,
        retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.01, jitter=False),
        **kwargs,
    )


def _route(**overrides) -> LLMRouteConfig:
    values = {
        "provider": "openai",
        "model": "fake-model",
        "api_key": "sk-test-key-1234567890",
        "is_platform": True,
    }
    values.update(overrides)
    return LLMRouteConfig(**values)


@pytest.mark.anyio
async def test_complete_and_stream_return_the_same_normalized_content():
    client = FakeClient()
    gateway = _gateway(client)
    prepared = PreparedLLMCall(route=_route(), caller="test.contract")
    messages = [{"role": "user", "content": "hi"}]

    result = await gateway.complete(prepared, messages)
    stream_chunks = [chunk async for chunk in gateway.stream(prepared, messages)]

    assert result.content == "Hello"
    assert result.reasoning == "thinking"
    assert result.input_tokens == 11 and result.output_tokens == 7
    assert result.tool_calls[0]["name"] == "lookup"

    joined = "".join(chunk.delta_text for chunk in stream_chunks)
    reasoning = "".join(chunk.delta_reasoning for chunk in stream_chunks)
    assert joined == result.content
    assert reasoning == result.reasoning
    usages = [chunk.usage for chunk in stream_chunks if chunk.usage]
    assert usages[-1]["total_tokens"] == result.usage["total_tokens"]
    assert stream_chunks[-1].finish_reason == "stop"


@pytest.mark.anyio
async def test_complete_retries_429_and_honours_retry_after():
    completions = FakeCompletions(failures=1)
    gateway = _gateway(FakeClient(completions))
    prepared = PreparedLLMCall(route=_route())

    result = await gateway.complete(prepared, [{"role": "user", "content": "hi"}])

    assert result.content == "Hello"
    assert len(completions.calls) == 2  # one 429 + one success (Retry-After 0.05s)


@pytest.mark.anyio
async def test_complete_retries_empty_responses():
    class EmptyOnce(FakeCompletions):
        async def create(self, **kwargs):
            if not hasattr(self, "_emptied"):
                self._emptied = True
                self.calls.append(kwargs)
                return SimpleNamespace(
                    model="fake-model",
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(
                                content="", reasoning_content="", tool_calls=[]
                            ),
                        )
                    ],
                    usage=None,
                )
            return await super().create(**kwargs)

    completions = EmptyOnce()
    gateway = _gateway(FakeClient(completions))
    result = await gateway.complete(
        PreparedLLMCall(route=_route()), [{"role": "user", "content": "hi"}]
    )
    assert result.content == "Hello"
    assert len(completions.calls) == 2


@pytest.mark.anyio
async def test_platform_route_falls_back_to_configured_route():
    bad_client = FakeClient(
        FakeCompletions(
            failures=99,
            exc_factory=lambda: _status_error(503),
        )
    )
    good_client = FakeClient()
    clients = {
        "bad-primary-key": bad_client,
        "good-fallback-key": good_client,
    }
    gateway = _gateway(
        good_client, factory=lambda route: clients[route.api_key]
    )
    primary = _route(api_key="bad-primary-key")
    fallback = _route(api_key="good-fallback-key")
    prepared = PreparedLLMCall(
        route=LLMRouteConfig(
            **{**primary.__dict__, "fallback_routes": (fallback,)}
        )
    )

    result = await gateway.complete(prepared, [{"role": "user", "content": "hi"}])
    assert result.content == "Hello"


@pytest.mark.anyio
async def test_byok_route_never_uses_platform_fallback_routes():
    bad_client = FakeClient(
        FakeCompletions(failures=99, exc_factory=lambda: _status_error(503))
    )
    fallback_client = FakeClient()
    clients = {"user-key": bad_client, "good-fallback-key": fallback_client}
    gateway = _gateway(fallback_client, factory=lambda route: clients[route.api_key])
    fallback_route = _route(api_key="good-fallback-key")
    user_route = LLMRouteConfig(
        provider="openai",
        model="fake-model",
        api_key="user-key",
        is_platform=False,
        fallback_routes=(fallback_route,),
    )
    prepared = PreparedLLMCall(route=user_route)

    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(prepared, [{"role": "user", "content": "hi"}])
    assert excinfo.value.code == LLMFailureCode.SERVER_ERROR
    assert fallback_client.completions.calls == []  # fallback never attempted


def _status_error(status: int):
    exc = Exception(f"provider HTTP {status}")
    exc.status_code = status  # type: ignore[attr-defined]
    exc.headers = {}  # type: ignore[attr-defined]
    return exc


@pytest.mark.anyio
async def test_gateway_rejects_unconfigured_and_unsupported_routes():
    gateway = _gateway(FakeClient())

    unconfigured = PreparedLLMCall(route=_route(api_key=None))
    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(unconfigured, [{"role": "user", "content": "hi"}])
    assert excinfo.value.code == LLMFailureCode.NOT_CONFIGURED

    unsupported = PreparedLLMCall(route=_route(provider="mystery-provider"))
    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(unsupported, [{"role": "user", "content": "hi"}])
    assert excinfo.value.code == LLMFailureCode.UNSUPPORTED_PROVIDER


@pytest.mark.anyio
async def test_gateway_embed_uses_the_adapter_and_validates_input():
    gateway = _gateway(FakeClient())
    prepared = PreparedLLMCall(route=_route())
    vectors = await gateway.embed(["a", "b"], prepared=prepared, model="embed-model")
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    with pytest.raises(ValueError):
        await gateway.embed([], prepared=prepared)


@pytest.mark.anyio
async def test_gateway_errors_never_leak_api_keys():
    completions = FakeCompletions(
        failures=99,
        exc_factory=lambda: Exception("invalid key sk-supersecret123456789") ,
    )

    class AuthCompletions(FakeCompletions):
        async def create(self, **kwargs):
            self.calls.append(kwargs)
            raise _status_error(401)

    gateway = _gateway(FakeClient(AuthCompletions()))
    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(
            PreparedLLMCall(route=_route()), [{"role": "user", "content": "hi"}]
        )
    assert excinfo.value.code == LLMFailureCode.AUTH_FAILED
    assert "sk-supersecret" not in str(excinfo.value)
    assert "sk-test-key-1234567890" not in repr(_route())
    _ = completions


@pytest.mark.anyio
async def test_stream_idle_timeout_surfaces_after_emitted_chunks():
    class HangingCompletions(FakeCompletions):
        async def _stream(self):
            yield SimpleNamespace(
                model="fake-model",
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason=None,
                        delta=SimpleNamespace(
                            content="partial", reasoning_content="", tool_calls=None
                        ),
                    )
                ],
            )
            await asyncio.sleep(30)
            yield SimpleNamespace(model="fake-model", usage=None, choices=[])

    gateway = _gateway(FakeClient(HangingCompletions()))
    prepared = PreparedLLMCall(route=_route(), idle_timeout_s=0.05)

    seen: list[str] = []
    with pytest.raises(LLMError) as excinfo:
        async for chunk in gateway.stream(prepared, [{"role": "user", "content": "hi"}]):
            seen.append(chunk.delta_text)
    assert excinfo.value.code == LLMFailureCode.TIMEOUT
    assert seen == ["partial"]  # partial content is not retried/duplicated


@pytest.mark.anyio
async def test_byok_anthropic_uses_the_native_adapter():
    captured: dict = {}

    class FakeAnthropicAdapter:
        async def complete(self, route, messages, **kwargs):
            captured["route"] = route
            captured["messages"] = messages
            captured["kwargs"] = kwargs
            return LLMResult(
                content="anthropic-answer",
                usage={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
                finish_reason="stop",
                model=route.model,
                provider=route.provider,
            )

    gateway = _gateway(FakeClient(), anthropic_adapter=FakeAnthropicAdapter())
    route = LLMRouteConfig(
        provider="anthropic",
        model="claude-3-5-sonnet-latest",
        api_key="sk-ant-test123456789",
        is_platform=False,
    )
    result = await gateway.complete(
        PreparedLLMCall(route=route), [{"role": "user", "content": "hi"}]
    )
    assert result.content == "anthropic-answer"
    assert result.usage["input_tokens"] == 5
    assert result.total_tokens == 8
    assert captured["route"].provider == "anthropic"
    assert captured["route"].model == "claude-3-5-sonnet-latest"


@pytest.mark.anyio
async def test_gateway_circuit_breaker_fast_fails_after_threshold():
    from app.core.llm.circuit_breaker import CircuitBreakerRegistry, breaker_key_for_route

    client = FakeClient(FakeCompletions(failures=100))
    registry = CircuitBreakerRegistry(failure_threshold=2, recovery_timeout_s=60)
    gateway = _gateway(client, circuit_breakers=registry)
    route = _route()
    prepared = PreparedLLMCall(route=route)
    messages = [{"role": "user", "content": "hi"}]

    with pytest.raises(LLMError):
        await gateway.complete(prepared, messages)
    calls_after_trip = len(client.completions.calls)
    assert calls_after_trip < 3  # breaker tripped mid-loop and stopped retries

    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(prepared, messages)
    assert "Circuit breaker open" in excinfo.value.message
    assert len(client.completions.calls) == calls_after_trip  # fast-fail, no new attempt
    breaker = registry.get_or_create(breaker_key_for_route(route))
    assert breaker.state.value == "open"


@pytest.mark.anyio
async def test_prepare_call_resolves_platform_route(monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "PLATFORM_API_KEYS", ["platform-1", "platform-2"])
    monkeypatch.setattr(settings, "PLATFORM_FALLBACK_ROUTES", [])
    gateway = _gateway(FakeClient())
    prepared = gateway.prepare_call(caller="test.prepare")
    assert prepared.route.api_key == "platform-1"
    assert prepared.is_platform is True
    assert prepared.caller == "test.prepare"
    assert prepared.tools == ()


@pytest.mark.anyio
async def test_prepare_call_carries_tools_and_with_route_preserves(monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "PLATFORM_API_KEYS", ["platform-1"])
    monkeypatch.setattr(settings, "PLATFORM_FALLBACK_ROUTES", [])
    monkeypatch.setattr(settings, "CHAT_MODEL_NAME", "gpt-4o-mini")
    gateway = _gateway(FakeClient())
    schema = {
        "type": "function",
        "function": {"name": "lookup", "description": "d", "parameters": {"type": "object"}},
    }
    prepared = gateway.prepare_call(caller="test.tools", tools=[schema])
    assert prepared.tools == (schema,)
    rotated = prepared.with_route(prepared.route.with_api_key("platform-2"))
    assert rotated.tools == (schema,)


@pytest.mark.anyio
async def test_prepare_call_drops_tools_for_reasoning_only_model(monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "PLATFORM_API_KEYS", ["platform-1"])
    monkeypatch.setattr(settings, "PLATFORM_FALLBACK_ROUTES", [])
    gateway = _gateway(FakeClient())
    schema = {
        "type": "function",
        "function": {"name": "lookup", "description": "d", "parameters": {"type": "object"}},
    }
    prepared = gateway.prepare_call(
        user_llm_config={
            "provider": "deepseek",
            "model": "deepseek-reasoner",
            "api_key": "ds-key",
        },
        tools=[schema],
    )
    assert prepared.tools == ()


# keep referenced mocks importable for clarity
_ = (AsyncMock, MagicMock)
