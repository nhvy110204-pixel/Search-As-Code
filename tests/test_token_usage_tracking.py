"""Run-scoped token usage collection: collector, gateway recording,
embed recording, and registry delta attribution.

Pattern follows DeepTutor's usage ledger (durable per-call records,
canonical prompt/completion/cache counts, cache-hit rate) adapted to the
existing gateway/audit surfaces.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from app.core.llm.adapters.openai_compat import OpenAICompatAdapter
from app.core.llm.key_pool import InMemoryKeyPool
from app.core.llm.retry import RetryPolicy
from app.core.llm.types import LLMRouteConfig, PreparedLLMCall
from app.core.llm.usage_tracking import (
    TokenUsageCollector,
    get_token_usage_collector,
    record_usage,
    token_node,
    token_usage_scope,
)
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolResult
from app.services.agent.tools.registry import AgentToolRegistry
from app.services.llm.gateway import LLMGateway


def test_collector_totals_by_node_and_model_with_cache_rate():
    collector = TokenUsageCollector()
    with token_usage_scope(collector):
        with token_node("planner"):
            record_usage(
                "openai", "gpt-4o-mini",
                {"input_tokens": 1000, "output_tokens": 100, "cached_tokens": 400},
            )
        with token_node("tool:answer.compose_facet"):
            record_usage(
                "openai", "gpt-4o-mini",
                {"prompt_tokens": 500, "completion_tokens": 50,
                 "prompt_tokens_details": {"cached_tokens": 250}},
            )
    totals = collector.totals()
    assert totals["input_tokens"] == 1500
    assert totals["output_tokens"] == 150
    assert totals["cached_tokens"] == 650
    assert totals["total_tokens"] == 1650
    assert totals["calls"] == 2
    assert totals["cache_hit_rate"] == 650 / 1500
    assert totals["by_node"]["planner"]["input_tokens"] == 1000
    assert totals["by_node"]["tool:answer.compose_facet"]["calls"] == 1
    assert totals["by_model"]["openai:gpt-4o-mini"]["output_tokens"] == 150


def test_record_usage_noop_without_scope_and_skips_zero_usage():
    record_usage("openai", "m", {"input_tokens": 10, "output_tokens": 1})
    assert get_token_usage_collector() is None
    collector = TokenUsageCollector()
    with token_usage_scope(collector):
        record_usage("openai", "m", {"input_tokens": 0, "output_tokens": 0})
        record_usage("openai", "m", None)
    assert collector.records == []


class _FakeCompletions:
    async def create(self, **kwargs):
        if kwargs.get("stream"):
            return self._stream()
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="hello", reasoning_content=None, tool_calls=None),
                finish_reason="stop",
            )],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
        )

    async def _stream(self):
        chunks = [
            SimpleNamespace(
                model="fake-model",
                usage=SimpleNamespace(prompt_tokens=11, completion_tokens=0, total_tokens=11),
                choices=[SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(content="hel", reasoning_content="", tool_calls=None),
                )],
            ),
            SimpleNamespace(
                model="fake-model",
                usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
                choices=[SimpleNamespace(
                    finish_reason="stop",
                    delta=SimpleNamespace(content="lo", reasoning_content="", tool_calls=None),
                )],
            ),
        ]
        for chunk in chunks:
            yield chunk


class _FakeEmbeddings:
    async def create(self, **kwargs):
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2])],
            usage=SimpleNamespace(prompt_tokens=5, total_tokens=5),
        )


class _FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_FakeCompletions())
        self.embeddings = _FakeEmbeddings()


def _gateway(client: _FakeClient) -> LLMGateway:
    adapter = OpenAICompatAdapter(client_factory=lambda route: client)
    return LLMGateway(
        key_pool=InMemoryKeyPool(),
        adapter=adapter,
        retry_policy=RetryPolicy(max_attempts=1, base_delay_s=0.01, jitter=False),
    )


def _route() -> LLMRouteConfig:
    return LLMRouteConfig(provider="openai", model="fake-model", api_key="sk-test", is_platform=True)


@pytest.mark.anyio
async def test_gateway_complete_records_usage_under_current_node():
    gateway = _gateway(_FakeClient())
    prepared = PreparedLLMCall(route=_route(), caller="test.usage")
    collector = TokenUsageCollector()
    with token_usage_scope(collector):
        with token_node("planner"):
            result = await gateway.complete(prepared, [{"role": "user", "content": "hi"}])
    assert result.content == "hello"
    assert len(collector.records) == 1
    record = collector.records[0]
    assert (record.node, record.input_tokens, record.output_tokens) == ("planner", 11, 7)
    assert record.duration_ms is not None


@pytest.mark.anyio
async def test_gateway_stream_records_usage_once_from_final_chunk():
    gateway = _gateway(_FakeClient())
    prepared = PreparedLLMCall(route=_route(), caller="test.usage.stream", stream=True)
    collector = TokenUsageCollector()
    with token_usage_scope(collector):
        with token_node("tool:answer.compose_facet"):
            text = ""
            async for chunk in gateway.stream(prepared, [{"role": "user", "content": "hi"}]):
                text += chunk.delta_text or ""
    assert text == "hello"
    assert len(collector.records) == 1
    assert collector.records[0].output_tokens == 7


@pytest.mark.anyio
async def test_adapter_embed_records_embedding_usage():
    adapter = OpenAICompatAdapter(client_factory=lambda route: _FakeClient())
    collector = TokenUsageCollector()
    with token_usage_scope(collector):
        with token_node("tool:retrieval.fanout"):
            vectors = await adapter.embed(_route(), ["hello"], model="text-embedding-3-small")
    assert vectors == [[0.1, 0.2]]
    assert len(collector.records) == 1
    record = collector.records[0]
    assert record.node == "tool:retrieval.fanout"
    assert record.input_tokens == 5
    assert record.model == "text-embedding-3-small"


class _Args(BaseModel):
    q: str = ""


@pytest.mark.anyio
async def test_registry_attributes_handler_gateway_usage_by_delta():
    async def _handler(ctx, args):
        # Simulate an embedding/LLM call inside the handler that does not
        # report usage on its ToolResult (retrieval-style handler).
        record_usage("openai", "text-embedding-3-small", {"input_tokens": 42})
        return ToolResult(content="hit")

    registry = AgentToolRegistry()
    registry.register(ToolDefinition(
        name="retrieval.query", description="fake", args_model=_Args, handler=_handler,
    ))
    collector = TokenUsageCollector()
    with token_usage_scope(collector):
        result = await registry.execute("retrieval.query", ToolContext(), {"q": "x"})
    assert result.success
    assert result.input_tokens == 42
    assert collector.records[0].node == "tool:retrieval.query"
