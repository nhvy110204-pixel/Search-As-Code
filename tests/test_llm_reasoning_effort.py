import asyncio
from types import SimpleNamespace

from app.core.llm.adapters.openai_compat import OpenAICompatAdapter, reasoning_kwargs
from app.core.llm.types import LLMRouteConfig
from app.schemas.dto.chat import ChatStreamRequest
from app.services.llm.gateway import LLMGateway


def _gateway():
    return LLMGateway(langchain_factory=lambda *a, **kw: None)


def _prepare(gateway, provider, model, effort):
    return gateway.prepare_call(
        user_llm_config={"provider": provider, "api_key": "sk-test", "model": model, "base_url": None},
        reasoning_effort=effort,
    )


def test_prepare_call_keeps_supported_effort_and_drops_the_rest():
    gateway = _gateway()
    assert _prepare(gateway, "openai", "gpt-5", "high").reasoning_effort == "high"
    # gpt-4o-mini accepts no reasoning effort at all.
    assert _prepare(gateway, "openai", "gpt-4o-mini", "high").reasoning_effort is None
    # A level outside the model's set is dropped, not forwarded to a 400.
    assert _prepare(gateway, "openai", "gpt-5", "max").reasoning_effort is None
    assert _prepare(gateway, "anthropic", "claude-opus-4-7", "adaptive").reasoning_effort == "adaptive"
    assert _prepare(gateway, "deepseek", "deepseek-reasoner", "minimal").reasoning_effort == "minimal"
    assert _prepare(gateway, "deepseek", "deepseek-chat", "high").reasoning_effort is None


def test_reasoning_kwargs_wire_mapping():
    assert reasoning_kwargs("openai", None) == {}
    assert reasoning_kwargs("openai", "xhigh") == {"reasoning_effort": "xhigh"}
    assert reasoning_kwargs("deepseek", "minimal") == {
        "extra_body": {"thinking": {"type": "disabled"}}
    }
    assert reasoning_kwargs("deepseek", "high") == {
        "reasoning_effort": "high",
        "extra_body": {"thinking": {"type": "enabled"}},
    }


class _RecordingCompletions:
    def __init__(self):
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        message = SimpleNamespace(content="ok", reasoning_content="", tool_calls=None)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None, model=kwargs.get("model"))


def test_adapter_complete_forwards_reasoning_effort():
    completions = _RecordingCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    adapter = OpenAICompatAdapter(client_factory=lambda route: client)
    route = LLMRouteConfig(provider="openai", model="gpt-5", api_key="sk-test")

    result = asyncio.run(
        adapter.complete(
            route,
            [{"role": "user", "content": "hi"}],
            reasoning_effort="high",
        )
    )

    assert result.content == "ok"
    assert completions.kwargs["reasoning_effort"] == "high"


def test_adapter_complete_without_effort_sends_no_reasoning_field():
    completions = _RecordingCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    adapter = OpenAICompatAdapter(client_factory=lambda route: client)
    route = LLMRouteConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test")

    asyncio.run(adapter.complete(route, [{"role": "user", "content": "hi"}]))

    assert "reasoning_effort" not in completions.kwargs
    assert "extra_body" not in completions.kwargs


def test_chat_stream_request_carries_reasoning_effort():
    import uuid

    request = ChatStreamRequest(
        session_id=uuid.uuid4(), message="hi", reasoning_effort="high"
    )
    assert request.reasoning_effort == "high"
    assert ChatStreamRequest(session_id=uuid.uuid4(), message="hi").reasoning_effort is None
