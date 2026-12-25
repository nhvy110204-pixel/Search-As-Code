"""Native Anthropic/Google adapter + gateway dispatch tests (Phase 1b).

Fake SDK clients are injected via ``client_factory`` and record the kwargs
they receive, mirroring ``test_llm_reasoning_effort``'s OpenAI fake.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.core.llm.adapters.anthropic import AnthropicAdapter
from app.core.llm.adapters.google import GoogleAdapter
from app.core.llm.adapters.openai_compat import OpenAICompatAdapter, normalize_messages
from app.core.llm.catalog import supports_tool_calling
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


#: Neutral (OpenAI function) schema used across provider translation tests;
#: the ``$schema`` keyword must be dropped by Anthropic/Google adapters.
_TOOL_PARAMS = {
    "type": "object",
    "properties": {"q": {"type": "string"}},
    "required": ["q"],
}
_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a thing",
        "parameters": {"$schema": "http://json-schema.org/draft-07/schema#", **_TOOL_PARAMS},
    },
}


# -- Anthropic fake ------------------------------------------------------------

class FakeAnthropicMessages:
    def __init__(self, *, broken_tool_json: bool = False):
        self.calls: list[dict] = []
        self.broken_tool_json = broken_tool_json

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
            delta=SimpleNamespace(
                type="input_json_delta",
                partial_json='{"q": ' if self.broken_tool_json else '{"q": "x"}',
            ),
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


def _anthropic_adapter(*, broken_tool_json: bool = False):
    messages = FakeAnthropicMessages(broken_tool_json=broken_tool_json)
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
    assert result.finish_reason == "tool_calls"  # tool_use stop label mapped
    assert result.provider == "anthropic"
    kwargs = messages.calls[0]
    assert kwargs["system"] == "Be terse."
    assert kwargs["messages"] == [{"role": "user", "content": "hi"}]
    assert kwargs["max_tokens"] == 4096  # Anthropic requires it; default applied
    assert "thinking" not in kwargs
    assert "tools" not in kwargs  # no tools negotiated -> request unchanged


def test_anthropic_stream_maps_deltas_completed_tool_and_usage():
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
    assert "tools" not in messages.calls[0]
    assert "".join(c.delta_text for c in chunks) == "Hello"
    assert "".join(c.delta_reasoning for c in chunks) == "think"
    # Blocks are accumulated and emitted once, complete, on the finishing
    # chunk — never as per-delta fragments.
    tool_calls = [call for c in chunks for call in c.tool_calls]
    assert tool_calls == [
        {"index": 2, "id": "toolu_1", "name": "lookup", "arguments": '{"q": "x"}'}
    ]
    assert json.loads(tool_calls[0]["arguments"]) == {"q": "x"}
    assert all(not c.tool_calls for c in chunks[:-1])
    assert chunks[-1].tool_calls == tuple(tool_calls)
    usages = [c.usage for c in chunks if c.usage]
    assert usages[-1] == {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
    assert chunks[-1].finish_reason == "tool_calls"


def test_anthropic_tools_translated_and_broken_json_surfaced_as_raw():
    adapter, messages = _anthropic_adapter()
    _run(
        adapter.complete(
            _anthropic_route(),
            [{"role": "user", "content": "hi"}],
            tools=[_TOOL_SCHEMA],
        )
    )
    assert messages.calls[0]["tools"] == [
        {"name": "lookup", "description": "Look up a thing", "input_schema": _TOOL_PARAMS}
    ]

    broken_adapter, _ = _anthropic_adapter(broken_tool_json=True)
    chunks = _run(
        _collect(
            broken_adapter.stream(
                _anthropic_route(),
                [{"role": "user", "content": "hi"}],
                tools=[_TOOL_SCHEMA],
            )
        )
    )
    tool_calls = [call for c in chunks for call in c.tool_calls]
    assert tool_calls == [
        {"index": 2, "id": "toolu_1", "name": "lookup", "arguments": {"_raw": '{"q": '}}
    ]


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
    assert "tools" not in kwargs["config"]  # no tools -> request unchanged


def test_google_stream_maps_thought_text_and_usage():
    adapter, models = _google_adapter()
    chunks = _run(
        _collect(adapter.stream(_google_route(), [{"role": "user", "content": "hi"}]))
    )
    assert "tools" not in models.calls[0]["config"]
    assert "".join(c.delta_text for c in chunks) == "Hello"
    assert "".join(c.delta_reasoning for c in chunks) == "think"
    tool_calls = [call for c in chunks for call in c.tool_calls]
    assert tool_calls == [
        {"index": 1, "id": None, "name": "lookup", "arguments": '{"q": "x"}'}
    ]
    assert chunks[-1].usage["total_tokens"] == 15


def test_google_tools_translated_to_function_declarations():
    adapter, models = _google_adapter()
    _run(
        adapter.complete(
            _google_route(),
            [{"role": "user", "content": "hi"}],
            tools=[_TOOL_SCHEMA],
        )
    )
    assert models.calls[0]["config"]["tools"] == [
        {
            "function_declarations": [
                {
                    "name": "lookup",
                    "description": "Look up a thing",
                    "parameters": _TOOL_PARAMS,  # $schema dropped, rest verbatim
                }
            ]
        }
    ]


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


# -- OpenAI-compat fake ----------------------------------------------------------

class _FakeOpenAICompletions:
    def __init__(self, *, broken_arguments: bool = False):
        self.calls: list[dict] = []
        self.broken_arguments = broken_arguments

    def _arguments(self) -> str:
        return '{"q": ' if self.broken_arguments else '{"q": "x"}'

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return self._stream()
        return SimpleNamespace(
            model=kwargs.get("model"),
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call-1",
                                function=SimpleNamespace(
                                    name="lookup", arguments=self._arguments()
                                ),
                            )
                        ],
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
        )

    @staticmethod
    def _fragment(index, call_id, name, arguments):
        return SimpleNamespace(
            index=index,
            id=call_id,
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    async def _stream(self):
        pieces = ['{"q": ', ""] if self.broken_arguments else ['{"q": ', '"x"}']
        yield SimpleNamespace(
            model="gpt-4o-mini", usage=None,
            choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(
                content="Hel", reasoning_content="", tool_calls=None))],
        )
        yield SimpleNamespace(
            model="gpt-4o-mini", usage=None,
            choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(
                content="lo", reasoning_content="",
                tool_calls=[self._fragment(0, "call-1", "lookup", pieces[0])]))],
        )
        yield SimpleNamespace(
            model="gpt-4o-mini", usage=None,
            choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(
                content="", reasoning_content="",
                tool_calls=[self._fragment(0, None, None, pieces[1])]))],
        )
        yield SimpleNamespace(
            model="gpt-4o-mini",
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
            choices=[SimpleNamespace(finish_reason="tool_calls", delta=SimpleNamespace(
                content="", reasoning_content="", tool_calls=None))],
        )


def _openai_adapter(*, broken_arguments: bool = False):
    completions = _FakeOpenAICompletions(broken_arguments=broken_arguments)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    adapter = OpenAICompatAdapter(client_factory=lambda route: client)
    return adapter, completions


def _openai_route(**overrides):
    values = {"provider": "openai", "model": "gpt-4o-mini", "api_key": "sk-test-key-1234567890"}
    values.update(overrides)
    return LLMRouteConfig(**values)


def test_openai_tools_sent_verbatim_and_stream_fragments_aggregated():
    adapter, completions = _openai_adapter()
    chunks = _run(
        _collect(
            adapter.stream(
                _openai_route(),
                [{"role": "user", "content": "hi"}],
                tools=[_TOOL_SCHEMA],
            )
        )
    )
    assert completions.calls[0]["tools"] == [_TOOL_SCHEMA]
    assert "".join(c.delta_text for c in chunks) == "Hello"
    tool_calls = [call for c in chunks for call in c.tool_calls]
    assert tool_calls == [
        {"index": 0, "id": "call-1", "name": "lookup", "arguments": '{"q": "x"}'}
    ]
    assert json.loads(tool_calls[0]["arguments"]) == {"q": "x"}
    # Completed calls ride the finishing chunk only (watchdog-safe).
    assert all(not c.tool_calls for c in chunks[:-1])
    assert chunks[-1].finish_reason == "tool_calls"


def test_openai_complete_reads_tool_calls_and_no_tools_regression():
    adapter, completions = _openai_adapter()
    route = _openai_route()
    messages = [{"role": "user", "content": "hi"}]

    _run(adapter.complete(route, messages))
    _run(_collect(adapter.stream(route, messages)))
    assert all("tools" not in call for call in completions.calls)

    result = _run(adapter.complete(route, messages, tools=[_TOOL_SCHEMA]))
    assert completions.calls[-1]["tools"] == [_TOOL_SCHEMA]
    assert result.tool_calls == (
        {"index": 0, "id": "call-1", "name": "lookup", "arguments": '{"q": "x"}'},
    )
    assert result.finish_reason == "tool_calls"


def test_openai_broken_arguments_surfaced_as_raw_not_dropped():
    adapter, _ = _openai_adapter(broken_arguments=True)
    route = _openai_route()
    messages = [{"role": "user", "content": "hi"}]

    result = _run(adapter.complete(route, messages, tools=[_TOOL_SCHEMA]))
    assert result.tool_calls == (
        {"index": 0, "id": "call-1", "name": "lookup", "arguments": {"_raw": '{"q": '}},
    )

    chunks = _run(_collect(adapter.stream(route, messages, tools=[_TOOL_SCHEMA])))
    tool_calls = [call for c in chunks for call in c.tool_calls]
    assert tool_calls == [
        {"index": 0, "id": "call-1", "name": "lookup", "arguments": {"_raw": '{"q": '}}
    ]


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
    # Nothing prepared -> adapters still receive the (empty) tools tuple.
    assert anthropic.calls[0]["tools"] == ()
    assert google.calls[0]["tools"] == ()


def test_gateway_tools_survive_rotation_fallback_and_stream():
    failing = _RecordingAdapter(exc=_status_error(503))
    google = _RecordingAdapter("fallback-ok")
    gateway = _gateway(anthropic_adapter=failing, google_adapter=google)
    fallback_route = LLMRouteConfig(
        provider="google", model="gemini-2.5-flash", api_key="AIza-fallback", is_platform=True
    )
    primary_route = LLMRouteConfig(
        provider="anthropic",
        model="claude-sonnet-4-5",
        api_key="sk-ant-primary",
        is_platform=True,
        fallback_routes=(fallback_route,),
    )
    messages = [{"role": "user", "content": "hi"}]
    prepared = PreparedLLMCall(route=primary_route, tools=(_TOOL_SCHEMA,))

    result = _run(gateway.complete(prepared, messages))
    assert result.content == "fallback-ok"
    assert failing.calls[0]["tools"] == (_TOOL_SCHEMA,)
    assert google.calls[0]["tools"] == (_TOOL_SCHEMA,)

    # with_route (key rotation) keeps the prepared tools intact.
    rotated = prepared.with_route(primary_route.with_api_key("sk-ant-rotated"))
    assert rotated.tools == (_TOOL_SCHEMA,)
    chunks = _run(
        _collect(
            gateway.stream(
                PreparedLLMCall(route=fallback_route, tools=(_TOOL_SCHEMA,)), messages
            )
        )
    )
    assert "".join(c.delta_text for c in chunks) == "fallback-ok"
    assert google.calls[-1]["tools"] == (_TOOL_SCHEMA,)


def test_supports_tool_calling_catalog_gate():
    assert supports_tool_calling("openai", "gpt-4o") is True
    assert supports_tool_calling("openai_compat", "gpt-4o-mini") is True
    assert supports_tool_calling("anthropic", "claude-sonnet-4-5") is True
    assert supports_tool_calling("google", "gemini-2.5-flash") is True
    assert supports_tool_calling("deepseek", "deepseek-chat") is True
    assert supports_tool_calling("deepseek", "deepseek-reasoner") is False
    assert supports_tool_calling("mystery-provider", "whatever") is False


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


# -- Tool-result messages upstream (every provider) ------------------------------

_TOOL_WIRE_CALL_1 = {
    "id": "call-1",
    "type": "function",
    "function": {"name": "lookup", "arguments": '{"q": "x"}'},
}
_TOOL_WIRE_CALL_2 = {
    "id": "call-2",
    "type": "function",
    "function": {"name": "lookup", "arguments": '{"q": "y"}'},
}


def test_openai_normalize_messages_tool_role_and_assistant_tool_calls():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    messages = [
        {"role": "system", "content": "Be terse."},
        HumanMessage(content="hi"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "lookup", "args": {"q": "x"}, "id": "call-1", "type": "function"}
            ],
        ),
        ToolMessage(content="first result", tool_call_id="call-1", name="lookup"),
        {"role": "assistant", "content": "", "tool_calls": [_TOOL_WIRE_CALL_2]},
        {"role": "tool", "tool_call_id": "call-2", "content": "second result"},
        # Neutral (adapter-normalized) call shape is lifted to wire form too.
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"index": 0, "id": "call-3", "name": "lookup", "arguments": {"q": "z"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-3", "content": "third result"},
    ]
    assert normalize_messages(messages) == [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q": "x"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": "first result",
            "name": "lookup",
        },
        {"role": "assistant", "content": "", "tool_calls": [_TOOL_WIRE_CALL_2]},
        {"role": "tool", "tool_call_id": "call-2", "content": "second result"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-3",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q": "z"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-3", "content": "third result"},
    ]


def test_openai_normalize_messages_without_tools_is_unchanged():
    plain = [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    assert normalize_messages(plain) == plain

    # The same messages reach the OpenAI wire verbatim through complete().
    adapter, completions = _openai_adapter()
    _run(adapter.complete(_openai_route(), plain, tools=[_TOOL_SCHEMA]))
    assert completions.calls[0]["messages"] == plain


def test_openai_tool_messages_sent_as_tool_role_through_adapter():
    from langchain_core.messages import ToolMessage

    adapter, completions = _openai_adapter()
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [_TOOL_WIRE_CALL_1]},
        ToolMessage(content="first result", tool_call_id="call-1"),
    ]
    _run(adapter.complete(_openai_route(), messages, tools=[_TOOL_SCHEMA]))
    assert completions.calls[0]["messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [_TOOL_WIRE_CALL_1]},
        {"role": "tool", "tool_call_id": "call-1", "content": "first result"},
    ]


def test_anthropic_tool_results_grouped_into_one_user_message():
    from langchain_core.messages import ToolMessage

    adapter, messages_fake = _anthropic_adapter()
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_TOOL_WIRE_CALL_1, _TOOL_WIRE_CALL_2],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "first result"},
        ToolMessage(content="second result", tool_call_id="call-2"),
        {"role": "user", "content": "continue"},
    ]
    _run(adapter.complete(_anthropic_route(), messages, tools=[_TOOL_SCHEMA]))
    assert messages_fake.calls[0]["messages"] == [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "call-1", "name": "lookup", "input": {"q": "x"}},
                {"type": "tool_use", "id": "call-2", "name": "lookup", "input": {"q": "y"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call-1", "content": "first result"},
                {"type": "tool_result", "tool_use_id": "call-2", "content": "second result"},
            ],
        },
        {"role": "user", "content": "continue"},
    ]


def test_anthropic_messages_without_tools_unchanged():
    adapter, messages_fake = _anthropic_adapter()
    _run(
        adapter.complete(
            _anthropic_route(),
            [
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        )
    )
    assert messages_fake.calls[0]["system"] == "Be terse."
    assert messages_fake.calls[0]["messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_google_tool_messages_become_function_response_parts():
    adapter, models = _google_adapter()
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_TOOL_WIRE_CALL_1, _TOOL_WIRE_CALL_2],
        },
        # No name on the tool dicts: resolved from the assistant calls above.
        {"role": "tool", "tool_call_id": "call-1", "content": "first result"},
        {"role": "tool", "tool_call_id": "call-2", "content": "second result"},
    ]
    _run(adapter.complete(_google_route(), messages, tools=[_TOOL_SCHEMA]))
    assert models.calls[0]["contents"] == [
        {"role": "user", "parts": [{"text": "hi"}]},
        {
            "role": "model",
            "parts": [
                {"function_call": {"name": "lookup", "args": {"q": "x"}}},
                {"function_call": {"name": "lookup", "args": {"q": "y"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": "lookup",
                        "response": {"result": "first result"},
                    }
                },
                {
                    "function_response": {
                        "name": "lookup",
                        "response": {"result": "second result"},
                    }
                },
            ],
        },
    ]


def test_google_messages_without_tools_unchanged():
    adapter, models = _google_adapter()
    _run(
        adapter.complete(
            _google_route(),
            [
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        )
    )
    assert models.calls[0]["config"]["system_instruction"] == "Be terse."
    assert models.calls[0]["contents"] == [
        {"role": "user", "parts": [{"text": "hi"}]},
        {"role": "model", "parts": [{"text": "hello"}]},
    ]


def test_google_merges_trailing_user_text_into_function_response_turn():
    adapter, models = _google_adapter()
    messages = [
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_TOOL_WIRE_CALL_1],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "result-1"},
        {"role": "user", "content": "working memory + next instruction"},
    ]
    _run(adapter.complete(_google_route(), messages, tools=[_TOOL_SCHEMA]))
    contents = models.calls[0]["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[2]["parts"] == [
        {"function_response": {"name": "lookup", "response": {"result": "result-1"}}},
        {"text": "working memory + next instruction"},
    ]
