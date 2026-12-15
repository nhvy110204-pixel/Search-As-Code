"""Lát A (SPEED_ACCURACY_PLAN): LLM token usage flows handler -> ToolResult
-> registry settle -> tool-call audit writer.

Handlers with a real gateway result carrying ``usage`` must land the exact
input/output/cached counts on the audit row; handlers whose gateway reports
no usage keep 0 (regression: audit rows used to be all-zero).
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from app.core.llm.types import LLMResult, LLMStreamChunk
from app.models.agent_tool_call import AgentToolCall
from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolResult
from app.services.agent.tools.registry import AgentToolRegistry


class _AuditFake:
    rows = []

    @staticmethod
    async def record_start(**kwargs):
        row = {"id": uuid.uuid4(), **kwargs, "status": "started"}
        _AuditFake.rows.append(row)
        return row["id"]

    @staticmethod
    async def settle(call_id, **kwargs):
        for row in _AuditFake.rows:
            if row["id"] == call_id:
                row.update(kwargs)
        return True


@pytest.fixture(autouse=True)
def _fake_audit(monkeypatch):
    _AuditFake.rows = []
    monkeypatch.setattr(
        "app.services.agent.tools.registry.ToolCallAuditService", _AuditFake
    )


class _FakePrepared:
    provider = "fake"
    model = "fake-model"


def _ctx(gateway=None):
    return ToolContext(
        user_id=uuid.uuid4(), project_id=uuid.uuid4(),
        run_id=uuid.uuid4(), task_id=uuid.uuid4(), turn_number=1,
        prepared_call_factory=(
            (lambda caller: (gateway, _FakePrepared())) if gateway is not None else None
        ),
    )


def _last_row():
    assert _AuditFake.rows
    return _AuditFake.rows[-1]


USAGE = {"input_tokens": 111, "output_tokens": 22, "cached_tokens": 33, "total_tokens": 144}


class _PlanGateway:
    """complete() returning an LLMResult with (or without) usage."""

    def __init__(self, content, usage=None):
        self.content = content
        self.usage = usage

    async def complete(self, prepared, messages, **kwargs):
        if self.usage is None:
            return SimpleNamespace(content=self.content)
        return LLMResult(content=self.content, usage=dict(self.usage))


class _ComposeGateway:
    """stream() whose final chunk carries cumulative usage."""

    def __init__(self, usage=None):
        self.usage = usage

    async def stream(self, prepared, messages):
        yield LLMStreamChunk(delta_text="alpha ")
        yield LLMStreamChunk(delta_text="answered [1].")
        if self.usage is not None:
            yield LLMStreamChunk(delta_text="", usage=dict(self.usage), finish_reason="stop")
        else:
            yield SimpleNamespace(delta_text="", delta_reasoning="", tool_calls=())


class _VerifyGateway:
    def __init__(self, content, usage=None, *, attr_usage=False):
        self.content = content
        self.usage = usage
        self.attr_usage = attr_usage

    async def complete(self, prepared, messages, **kwargs):
        if self.attr_usage:
            return SimpleNamespace(content=self.content, **(self.usage or {}))
        if self.usage is None:
            return SimpleNamespace(content=self.content)
        return LLMResult(content=self.content, usage=dict(self.usage))


_EVIDENCE = [{"evidence_index": 1, "title": "D", "page_number": 1, "content": "alpha beta"}]


@pytest.mark.anyio
async def test_facet_plan_usage_forwarded_to_audit():
    registry = build_default_registry()
    gateway = _PlanGateway(json.dumps({"facets": ["alpha beta"]}), usage=USAGE)
    result = await registry.execute(
        "facet.plan", _ctx(gateway), {"directive": "alpha beta?"}
    )
    assert result.metadata["fallback"] is False
    assert (result.input_tokens, result.output_tokens, result.cached_tokens) == (111, 22, 33)
    row = _last_row()
    assert row["status"] == "completed"
    assert (row["input_tokens"], row["output_tokens"], row["cached_tokens"]) == (111, 22, 33)


@pytest.mark.anyio
async def test_facet_plan_fallback_keeps_spent_tokens():
    registry = build_default_registry()
    gateway = _PlanGateway("not json", usage=USAGE)
    result = await registry.execute(
        "facet.plan", _ctx(gateway), {"directive": "alpha beta?"}
    )
    assert result.metadata["fallback"] is True
    assert (result.input_tokens, result.output_tokens, result.cached_tokens) == (111, 22, 33)


@pytest.mark.anyio
async def test_compose_stream_usage_from_final_chunk_forwarded_to_audit():
    registry = build_default_registry()
    gateway = _ComposeGateway(usage={"input_tokens": 444, "output_tokens": 55, "cached_tokens": 66})
    result = await registry.execute(
        "answer.compose_facet", _ctx(gateway),
        {"facet": "alpha beta", "directive": "q", "evidence": _EVIDENCE},
    )
    assert result.content == "alpha answered [1]."
    assert (result.input_tokens, result.output_tokens, result.cached_tokens) == (444, 55, 66)
    row = _last_row()
    assert (row["input_tokens"], row["output_tokens"], row["cached_tokens"]) == (444, 55, 66)


@pytest.mark.anyio
async def test_verify_usage_forwarded_to_audit():
    registry = build_default_registry()
    gateway = _VerifyGateway(
        '{"supported": true}',
        usage={"input_tokens": 777, "output_tokens": 88, "cached_tokens": 99},
    )
    result = await registry.execute(
        "citation.verify_facet", _ctx(gateway),
        {"facet": "alpha beta", "draft": "alpha beta answered [1].", "evidence": _EVIDENCE},
    )
    assert result.metadata["verdict"] == "supported"
    assert (result.input_tokens, result.output_tokens, result.cached_tokens) == (777, 88, 99)
    row = _last_row()
    assert (row["input_tokens"], row["output_tokens"], row["cached_tokens"]) == (777, 88, 99)


@pytest.mark.anyio
async def test_verify_unsupported_and_attr_style_usage():
    registry = build_default_registry()
    gateway = _VerifyGateway(
        '{"supported": false, "reason": "not entailed"}',
        usage={"input_tokens": 10, "output_tokens": 20, "cached_tokens": 30},
        attr_usage=True,
    )
    result = await registry.execute(
        "citation.verify_facet", _ctx(gateway),
        {"facet": "alpha beta", "draft": "alpha beta answered [1].", "evidence": _EVIDENCE},
    )
    assert result.metadata["verdict"] == "unsupported"
    assert (result.input_tokens, result.output_tokens, result.cached_tokens) == (10, 20, 30)
    row = _last_row()
    assert (row["input_tokens"], row["output_tokens"], row["cached_tokens"]) == (10, 20, 30)


@pytest.mark.anyio
async def test_no_usage_keeps_zero_for_all_llm_handlers():
    registry = build_default_registry()
    plan = await registry.execute(
        "facet.plan",
        _ctx(_PlanGateway(json.dumps({"facets": ["alpha beta"]}))),
        {"directive": "alpha beta?"},
    )
    compose = await registry.execute(
        "answer.compose_facet", _ctx(_ComposeGateway()),
        {"facet": "alpha beta", "directive": "q", "evidence": _EVIDENCE},
    )
    verify = await registry.execute(
        "citation.verify_facet",
        _ctx(_VerifyGateway('{"supported": true}')),
        {"facet": "alpha beta", "draft": "alpha beta answered [1].", "evidence": _EVIDENCE},
    )
    for result in (plan, compose, verify):
        assert (result.input_tokens, result.output_tokens, result.cached_tokens) == (0, 0, 0)
    assert len(_AuditFake.rows) == 3
    for row in _AuditFake.rows:
        assert (row["input_tokens"], row["output_tokens"], row["cached_tokens"]) == (0, 0, 0)


class _TokenArgs(BaseModel):
    text: str = ""


@pytest.mark.anyio
async def test_registry_settle_forwards_tool_result_tokens():
    async def _handler(ctx, args):
        return ToolResult(content="ok", input_tokens=10, output_tokens=20, cached_tokens=30)

    registry = AgentToolRegistry()
    registry.register(ToolDefinition(
        name="token.tool", description="t", args_model=_TokenArgs, handler=_handler,
    ))
    result = await registry.execute("token.tool", _ctx(), {"text": "x"})
    assert result.success is True
    row = _last_row()
    assert (row["input_tokens"], row["output_tokens"], row["cached_tokens"]) == (10, 20, 30)


def test_tool_result_token_defaults_and_audit_model_column():
    result = ToolResult(content="x")
    assert (result.input_tokens, result.output_tokens, result.cached_tokens) == (0, 0, 0)
    assert "cached_tokens" in AgentToolCall.__table__.c
    assert AgentToolCall.__table__.c["cached_tokens"].nullable is True
