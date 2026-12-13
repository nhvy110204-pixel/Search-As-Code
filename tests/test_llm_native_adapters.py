"""Native Anthropic/Google adapter + gateway dispatch tests (Phase 1b).

Fake SDK clients are injected via ``client_factory`` and record the kwargs
they receive, mirroring ``test_llm_reasoning_effort``'s OpenAI fake.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.core.llm.adapters.anthropic import AnthropicAdapter
from app.core.llm.adapters.google import GoogleAdapter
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


def _run(coro):
    return asyncio.run(coro)


async def _collect(aiter):
    return [chunk async for chunk in aiter]


# -- Anthropic fake ------------------------------------------------------------

class FakeAnthropicMessages:
    def __init__(self):
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return self._events()
        return SimpleNamespace(
            model=kwargs.get("model"),
            stop_reason="tool_use",
            content=[
                SimpleNamespace(type="thinking", thinking="pondering"),
                SimpleNamespace(type="text", text="Hello"),
                SimpleNamespace(
                    type="tool_use", id="toolu_1", name="lookup", input={"q": "x"}
                ),
            ],
            usage=SimpleNamespace(
                input_tokens=11, output_tokens=7, cache_read_input_tokens=3
            ),
        )

    async def _events(self):
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                model="claude-sonnet-4-5",
                usage=SimpleNamespace(input_tokens=11, output_tokens=1),
            ),
        )
        yield SimpleNamespace(
            type="content_block_delta", index=0,
            delta=SimpleNamespace(type="thinking_delta", thinking="think"),
        )
        yield SimpleNamespace(
            type="content_block_delta", index=1,
            delta=SimpleNamespace(type="text_delta", text="Hel"),
        )
        yield SimpleNamespace(
            type="content_block_start", index=2,
            content_block=SimpleNamespace(type="tool_use", id="toolu_1", name="lookup", input={}),
        )
        yield SimpleNamespace(
            type="content_block_delta", index=2,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"q": "x"}'),
        )
        yield SimpleNamespace(
            type="content_block_delta", index=1,
            delta=SimpleNamespace(type="text_delta", text="lo"),
        )
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
        )
        yield SimpleNamespace(type="message_stop")


def _anthropic_adapter():
    messages = FakeAnthropicMessages()
    client = SimpleNamespace(messages=messages)
    return AnthropicAdapter(client_factory=lambda route: client), messages


def _anthropic_route(model="claude-sonnet-4-5", **overrides):
    values = {"provider": "anthropic", "model": model, "api_key": "sk-ant-test-1234567890"}
    values.update(overrides)
    return LLMRouteConfig(**values)


def test_anthropic_complete_maps_text_thinking_tool_use_and_usage():
    adapter, messages = _anthropic_adapter()
    route = _anthropic_route()
    result = _run(
        adapter.complete(
            route,
            [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "hi"}],
        )
    )
    assert result.content == "Hello"
    assert result.reasoning == "pondering"
    assert result.tool_calls == (
        {"index": 2, "id": "toolu_1", "name": "lookup", "arguments": '{"q": "x"}'},
    )
    assert result.usage["input_tokens"] == 11
    assert result.usage["output_tokens"] == 7
    assert result.usage["cached_tokens"] == 3
    assert result.finish_reason == "tool_use"
    assert result.provider == "anthropic"
    kwargs = messages.calls[0]
    assert kwargs["system"] == "Be terse."
    assert kwargs["messages"] == [{"role": "user", "content": "hi"}]
    assert kwargs["max_tokens"] == 4096  # Anthropic requires it; default applied
    assert "thinking" not in kwargs


def test_anthropic_stream_maps_deltas_tool_fragments_and_usage():
    adapter, messages = _anthropic_adapter()
    chunks = _run(
        _collect(
            adapter.stream(
                _anthropic_route(),
                [{"role": "user", "content": "hi"}],
                max_tokens=8192,
            )
        )
    )
    assert messages.calls[0]["stream"] is True
    assert "".join(c.delta_text for c in chunks) == "Hello"
    assert "".join(c.delta_reasoning for c in chunks) == "think"
    tool_calls = [call for c in chunks for call in c.tool_calls]
    assert tool_calls[0]["name"] == "lookup" and tool_calls[0]["id"] == "toolu_1"
    assert "".join(call["arguments"] or "" for call in tool_calls) == '{"q": "x"}'
    usages = [c.usage for c in chunks if c.usage]
    assert usages[-1] == {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
    assert chunks[-1].finish_reason == "tool_use"


@pytest.mark.parametrize(
    "model,effort,expected_thinking,temperature_kept",
    [
        ("claude-opus-4-7", "adaptive", {"type": "adaptive"}, False),
        ("claude-opus-4-5", "low", {"type": "enabled", "budget_tokens": 1024}, False),
        ("claude-opus-4-5", "medium", {"type": "enabled", "budget_tokens": 4096}, False),
        ("claude-opus-4-5", "high", {"type": "enabled", "budget_tokens": 8192}, False),
        ("claude-sonnet-4-5", "none", {"type": "disabled"}, True),
        ("claude-opus-4-7", "none", {"type": "disabled"}, True),
        # Unsupported for the family: dropped entirely, temperature kept.
        ("claude-opus-4-7", "low", None, True),
        ("claude-3-5-sonnet-latest", "high", None, True),
    ],
)
def test_anthropic_effort_mapping(model, effort, expected_thinking, temperature_kept):
    adapter, messages = _anthropic_adapter()
    _run(
        adapter.complete(
            _anthropic_route(model=model),
            [{"role": "user", "content": "hi"}],
            temperature=0.7,
            max_tokens=16384,
            reasoning_effort=effort,
        )
    )
    kwargs = messages.calls[0]
    if expected_thinking is None:
        assert "thinking" not in kwargs
    else:
        assert kwargs["thinking"] == expected_thinking
    assert ("temperature" in kwargs) is temperature_kept


def test_anthropic_max_tokens_raised_above_thinking_budget():
    adapter, messages = _anthropic_adapter()
    _run(
        adapter.complete(
            _anthropic_route(model="claude-opus-4-5"),
            [{"role": "user", "content": "hi"}],
            max_tokens=2048,
            reasoning_effort="high",
        )
    )
    assert messages.calls[0]["max_tokens"] > 8192


def test_anthropic_not_configured_without_api_key():
    adapter, _ = _anthropic_adapter()
    with pytest.raises(LLMError) as excinfo:
        _run(
            adapter.complete(
                _anthropic_route(api_key=None),
                [{"role": "user", "content": "hi"}],
            )
        )
    assert excinfo.value.code == LLMFailureCode.NOT_CONFIGURED


# -- Google fake ---------------------------------------------------------------

class FakeGoogleModels:
    def __init__(self):
        self.calls: list[dict] = []

    def _response(self, parts, usage=True):
        return SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=parts),
                    finish_reason="STOP",
                )
            ],
            usage_metadata=(
                SimpleNamespace(
                    prompt_token_count=10,
                    candidates_token_count=5,
                    total_token_count=15,
                    cached_content_token_count=2,
                )
                if usage
                else None
            ),
            model_version="gemini-2.5-flash",
            text=None,
        )

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self._response(
            [
                SimpleNamespace(text="pondering", thought=True, function_call=None),
                SimpleNamespace(text="Hello", thought=None, function_call=None),
                SimpleNamespace(
                    text=None,
                    thought=None,
                    function_call=SimpleNamespace(id="fc-1", name="lookup", args={"q": "x"}),
                ),
            ]
        )

    async def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        yield self._response(
            [SimpleNamespace(text="think", thought=True, function_call=None)], usage=False
        )
        yield self._response(
            [SimpleNamespace(text="Hel", thought=None, function_call=None)], usage=False
        )
        yield self._response(
            [
                SimpleNamespace(text="lo", thought=None, function_call=None),
                SimpleNamespace(
                    text=None,
                    thought=None,
                    function_call=SimpleNamespace(id=None, name="lookup", args={"q": "x"}),
                ),
            ]
        )


def _google_adapter():
    models = FakeGoogleModels()
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return GoogleAdapter(client_factory=lambda route: client), models


def _google_route(model="gemini-2.5-flash", **overrides):
    values = {"provider": "google", "model": model, "api_key": "AIza-test-key-1234567890"}
    values.update(overrides)
    return LLMRouteConfig(**values)


def test_google_complete_maps_text_thought_function_call_and_usage():
    adapter, models = _google_adapter()
    result = _run(
        adapter.complete(
            _google_route(),
            [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "hi"}],
            temperature=0.3,
            max_tokens=1024,
        )
    )
    assert result.content == "Hello"
    assert result.reasoning == "pondering"
    assert result.tool_calls == (
        {"index": 2, "id": "fc-1", "name": "lookup", "arguments": '{"q": "x"}'},
    )
    assert result.usage["input_tokens"] == 10
    assert result.usage["output_tokens"] == 5
    assert result.usage["total_tokens"] == 15
    assert result.usage["cached_tokens"] == 2
    assert result.finish_reason == "stop"
    kwargs = models.calls[0]
    assert kwargs["config"]["system_instruction"] == "Be terse."
    assert kwargs["config"]["temperature"] == 0.3
    assert kwargs["config"]["max_output_tokens"] == 1024
    assert kwargs["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]


def test_google_stream_maps_thought_text_and_usage():
    adapter, models = _google_adapter()
    chunks = _run(
        _collect(adapter.stream(_google_route(), [{"role": "user", "content": "hi"}]))
    )
    assert "".join(c.delta_text for c in chunks) == "Hello"
    assert "".join(c.delta_reasoning for c in chunks) == "think"
    tool_calls = [call for c in chunks for call in c.tool_calls]
    assert tool_calls and tool_calls[0]["name"] == "lookup"
    assert chunks[-1].usage["total_tokens"] == 15


@pytest.mark.parametrize(
    "model,effort,expected",
    [
        ("gemini-2.5-flash", "none", {"thinking_budget": 0}),
        ("gemini-2.5-flash", "medium", {"thinking_budget": 4096, "include_thoughts": True}),
        ("gemini-2.5-pro", "minimal", {"thinking_budget": 1024, "include_thoughts": True}),
        (
            "gemini-3-flash-preview",
            "low",
            {"thinking_level": "low", "include_thoughts": True},
        ),
        # "minimal" is not in gemini-2.5-flash's catalog set: dropped.
        ("gemini-2.5-flash", "minimal", None),
    ],
)
def test_google_effort_mapping(model, effort, expected):
    adapter, models = _google_adapter()
    _run(
        adapter.complete(
            _google_route(model=model),
            [{"role": "user", "content": "hi"}],
            reasoning_effort=effort,
        )
    )
    config = models.calls[0]["config"]
    if expected is None:
        assert "thinking_config" not in config
    else:
        assert config["thinking_config"] == expected


def test_google_not_configured_without_api_key():
    adapter, _ = _google_adapter()
    with pytest.raises(LLMError) as excinfo:
        _run(
            adapter.complete(
                _google_route(api_key=None),
                [{"role": "user", "content": "hi"}],
            )
        )
    assert excinfo.value.code == LLMFailureCode.NOT_CONFIGURED


# -- Gateway dispatch ----------------------------------------------------------

class _RecordingAdapter:
    def __init__(self, content="native-ok", exc=None):
        self.calls: list[dict] = []
        self.content = content
        self.exc = exc

    async def complete(self, route, messages, **kwargs):
        self.calls.append({"route": route, **kwargs})
        if self.exc is not None:
            raise self.exc
        return LLMResult(
            content=self.content,
            usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            finish_reason="stop",
            model=route.model,
            provider=route.provider,
        )

    async def stream(self, route, messages, **kwargs):
        self.calls.append({"route": route, **kwargs})
        yield LLMStreamChunk(delta_text=self.content, finish_reason="stop")


def _status_error(status: int):
    exc = Exception(f"provider HTTP {status}")
    exc.status_code = status  # type: ignore[attr-defined]
    return exc


def _gateway(**adapter_kwargs):
    return LLMGateway(
        key_pool=InMemoryKeyPool(),
        retry_policy=RetryPolicy(max_attempts=1, base_delay_s=0.0, jitter=False),
        **adapter_kwargs,
    )


def test_gateway_dispatches_anthropic_and_google_to_native_adapters():
    anthropic = _RecordingAdapter("anthropic-native")
    google = _RecordingAdapter("google-native")
    gateway = _gateway(anthropic_adapter=anthropic, google_adapter=google)

    anthropic_route = LLMRouteConfig(
        provider="anthropic", model="claude-sonnet-4-5", api_key="sk-ant-x", is_platform=False
    )
    google_route = LLMRouteConfig(
        provider="google", model="gemini-2.5-flash", api_key="AIza-x", is_platform=False
    )
    messages = [{"role": "user", "content": "hi"}]

    _run(gateway.complete(PreparedLLMCall(route=anthropic_route), messages))
    _run(gateway.complete(PreparedLLMCall(route=google_route), messages))
    chunks = _run(_collect(gateway.stream(PreparedLLMCall(route=google_route), messages)))

    assert [c["route"].provider for c in anthropic.calls] == ["anthropic"]
    assert [c["route"].provider for c in google.calls] == ["google", "google"]
    assert "".join(c.delta_text for c in chunks) == "google-native"


def test_gateway_byok_anthropic_error_never_falls_back_to_platform():
    failing = _RecordingAdapter(exc=_status_error(503))
    google = _RecordingAdapter("should-not-run")
    gateway = _gateway(anthropic_adapter=failing, google_adapter=google)
    platform_fallback = LLMRouteConfig(
        provider="openai", model="gpt-4o-mini", api_key="platform-key", is_platform=True
    )
    byok_route = LLMRouteConfig(
        provider="anthropic",
        model="claude-sonnet-4-5",
        api_key="sk-ant-user",
        is_platform=False,
        fallback_routes=(platform_fallback,),
    )
    with pytest.raises(LLMError) as excinfo:
        _run(
            gateway.complete(
                PreparedLLMCall(route=byok_route), [{"role": "user", "content": "hi"}]
            )
        )
    assert excinfo.value.code == LLMFailureCode.SERVER_ERROR
    assert len(failing.calls) == 1
    assert google.calls == []
