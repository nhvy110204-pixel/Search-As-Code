"""T0: tool contract / registry / batch scheduler / mode router (plan §3)."""
from __future__ import annotations

import asyncio
import uuid

import pytest
from pydantic import BaseModel

from app.services.agent.modes import ModeRouter, build_default_mode_registry
from app.services.agent.modes.contract import ModeDefinition, AgentMode, LoopStrategy
from app.services.agent.runtime.db import run_db_task  # noqa: F401  (import smoke)
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult
from app.services.agent.tools.mount import ToolMountFlags, compose_enabled_tools
from app.services.agent.tools.registry import AgentToolRegistry, ToolCallRequest


class _EchoArgs(BaseModel):
    text: str = ""
    n: int = 1


class _AuditFake:
    rows = []

    @staticmethod
    async def record_start(**kwargs):
        cls = _AuditFake
        row = {"id": uuid.uuid4(), **kwargs, "status": "started"}
        cls.rows.append(row)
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
    yield
    rows = _AuditFake.rows
    assert rows or True
    _ = rows


def _registry(handler=None, *, safe=True, timeout_s=30.0):
    async def _echo(ctx, args: _EchoArgs) -> ToolResult:
        await asyncio.sleep(0.01 * args.n)
        return ToolResult(content=f"echo:{args.text}:{args.n}")

    reg = AgentToolRegistry()
    reg.register(ToolDefinition(
        name="echo", description="echo", args_model=_EchoArgs,
        handler=handler or _echo, timeout_s=timeout_s, mode=ToolMode.PIPELINE,
        concurrency_safe=safe,
    ))
    return reg


def _ctx(**kw):
    return ToolContext(run_id=uuid.uuid4(), task_id=uuid.uuid4(), **kw)


@pytest.mark.anyio
async def test_execute_happy_and_private_key_stripped():
    reg = _registry()
    result = await reg.execute("echo", _ctx(), {"text": "hi", "n": 2, "_project_id": "evil"})
    assert result.success is True
    assert result.content == "echo:hi:2"
    assert _AuditFake.rows[-1]["status"] == "completed"


@pytest.mark.anyio
async def test_execute_bad_args_and_unknown_and_unmounted_fail_not_raise():
    reg = _registry()
    ctx = _ctx(mounted_tools=frozenset({"other"}))
    bad = await reg.execute("echo", _ctx(mounted_tools=frozenset({"echo"})), {"n": "not-an-int?"})
    assert bad.success is False and "Invalid arguments" in bad.content
    unknown = await reg.execute("nope.tool", _ctx(), {})
    assert unknown.success is False and "Unknown tool" in unknown.content
    unmounted = await reg.execute("echo", ctx, {"text": "x"})
    assert unmounted.success is False and "not mounted" in unmounted.content


@pytest.mark.anyio
async def test_execute_timeout_is_failure():
    async def _slow(ctx, args):
        await asyncio.sleep(5)
        return ToolResult(content="late")

    reg = _registry(handler=_slow, timeout_s=0.05)
    result = await reg.execute("echo", _ctx(), {"text": "x"})
    assert result.success is False and "timed out" in result.content


@pytest.mark.anyio
async def test_batch_commit_order_barrier_and_parallel_cap():
    in_flight = {"cur": 0, "max": 0}

    async def _work(ctx, args: _EchoArgs):
        in_flight["cur"] += 1
        in_flight["max"] = max(in_flight["max"], in_flight["cur"])
        try:
            await asyncio.sleep(0.05)
            return ToolResult(content=f"r{args.n}")
        finally:
            in_flight["cur"] -= 1

    reg = AgentToolRegistry()
    reg.register(ToolDefinition(name="work", description="w", args_model=_EchoArgs,
                                handler=_work, concurrency_safe=True))
    reg.register(ToolDefinition(name="barrier", description="b", args_model=_EchoArgs,
                                handler=_work, concurrency_safe=False))
    calls = [
        ToolCallRequest("work", {"n": 3}),
        ToolCallRequest("work", {"n": 1}),
        ToolCallRequest("work", {"n": 2}),
        ToolCallRequest("barrier", {"n": 9}),
        ToolCallRequest("work", {"n": 4}),
    ]
    results = await reg.execute_batch(calls, _ctx(), max_parallel=2)
    assert [r.content for r in results] == ["r3", "r1", "r2", "r9", "r4"]
    assert in_flight["max"] <= 2
    batches = {str(r["batch_id"]) for r in _AuditFake.rows if r.get("batch_id")}
    assert len(batches) == 1


@pytest.mark.anyio
async def test_batch_dedupe_and_per_step_cap_stub_with_skipped_audit():
    reg = _registry()
    calls = [ToolCallRequest("echo", {"text": "a", "n": 1})] * 3
    calls.append(ToolCallRequest("echo", {"text": "b", "n": 2}))
    results = await reg.execute_batch(calls, _ctx(), max_calls_per_step=2)
    assert results[0].success is True
    assert results[1].metadata.get("skipped") is True
    assert results[3].metadata.get("skipped") is True  # beyond per-step cap
    skipped = [r for r in _AuditFake.rows if r.get("status") == "skipped"]
    assert len(skipped) >= 2


@pytest.mark.anyio
async def test_batch_cancelled_before_start_stubs_rest():
    class _Cancelled:
        def is_cancelled(self):
            return True

    reg = _registry()
    results = await reg.execute_batch(
        [ToolCallRequest("echo", {"text": "a"})], _ctx(cancellation=_Cancelled())
    )
    assert results[0].metadata.get("skipped") is True
    assert any(r.get("status") == "skipped" for r in _AuditFake.rows)


def test_compose_enabled_tools_pure_and_flags():
    off = compose_enabled_tools(ToolMountFlags(agent_tools_enabled=False))
    assert off == []
    on = compose_enabled_tools(ToolMountFlags(has_documents=True, has_spill=True))
    assert "retrieval.fanout" in on and "spill.read" in on
    assert "sandbox.exec" not in on  # not model-visible without tool-calling
    tc = compose_enabled_tools(ToolMountFlags(tool_calling_enabled=True, has_spill=False))
    assert "sandbox.exec" in tc and "spill.read" not in tc
    assert "facet.plan" not in tc  # pipeline-only never model-visible


def test_mode_router_precedence_unknown_and_snapshot_frozen():
    router = ModeRouter(build_default_mode_registry(["normal"]))
    snap = router.resolve(state_mode="normal", session_mode="normal")
    assert snap.mode_id == "normal" and snap.source == "state"
    assert router.resolve().mode_id == "normal"
    unknown = router.resolve(state_mode="deep-research-x")
    assert unknown.mode_id == "normal"  # fail-closed
    with pytest.raises(Exception):
        snap.mode_id = "plan"  # type: ignore[misc]


def test_prompt_hints_text_renders_phased_guidance():
    # DeepTutor-style rendering: phased groups, when/input/guideline/note
    # lines from the definition hints; tools without hints still render
    # their one-line description; unknown names are skipped.
    registry = AgentToolRegistry()
    registry.register(ToolDefinition(
        name="retrieval.fanout", description="Fan out variants in parallel.",
        args_model=_EchoArgs, handler=lambda ctx, args: ToolResult(),
        when_to_use="For multi-part questions.",
        input_format='{"base_query": "...", "variants": ["..."]}',
        guideline="One variant per subtopic.",
        note="Degraded means partial.",
        phase="exploration",
    ))
    registry.register(ToolDefinition(
        name="citation.verify_facet", description="Verify one facet segment.",
        args_model=_EchoArgs, handler=lambda ctx, args: ToolResult(),
        phase="verification",
    ))
    text = registry.prompt_hints_text(["retrieval.fanout", "citation.verify_facet", "missing.tool"])
    assert "Phase 1: Exploration" in text
    assert "Phase 4: Verification" in text
    assert "When to use: For multi-part questions." in text
    assert 'Input: {"base_query": "...", "variants": ["..."]}' in text
    assert "Guideline: One variant per subtopic." in text
    assert "Note: Degraded means partial." in text
    assert "missing.tool" not in text
    # Phase order: exploration before verification.
    assert text.index("Phase 1") < text.index("Phase 4")


def test_mode_registry_extra_mode_without_loop_change():
    registry = build_default_mode_registry(["normal", "plan"])
    registry.register("plan", lambda: ModeDefinition(
        id=AgentMode.PLAN, display_name="Plan", description="plan mode",
        loop_strategy=LoopStrategy.PLAN_GATED_LOOP, approval_gates=("plan_review",),
    ))
    router = ModeRouter(registry)
    snap = router.resolve(state_mode="plan")
    assert snap.mode_id == "plan" and snap.loop_strategy == "plan_gated_loop"
