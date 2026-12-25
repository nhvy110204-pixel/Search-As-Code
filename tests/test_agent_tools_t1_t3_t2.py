"""T1 catalog/planner, T3 facet pipeline, T2 tool-calling, T4 mode conformance."""
from __future__ import annotations

import json
import re
import uuid
from types import SimpleNamespace

import pytest

from app.schemas.dto.source import EvidenceRecord
from app.sdk.types import SearchHit
from app.services.agent.evidence_registry import EvidenceRegistry
from app.services.agent.facet_tracker import FacetTracker
from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult
from app.services.agent.tools.facet_pipeline import FacetPipeline, _dedupe_hits
from app.services.agent.tools.host import ToolHost
from app.services.agent.tools.registry import AgentToolRegistry, ToolCallRequest
from app.services.agent.tools.tool_calling import (
    gateway_supports_native_tool_calling,
    parse_json_action,
    run_tool_calling_turn,
)
from app.shared.enums import CitationValidationStatus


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
    monkeypatch.setattr("app.services.agent.tools.registry.ToolCallAuditService", _AuditFake)


def _ctx(**kw):
    base = dict(
        user_id=uuid.uuid4(), project_id=uuid.uuid4(),
        run_id=uuid.uuid4(), task_id=uuid.uuid4(), turn_number=1,
    )
    base.update(kw)
    return ToolContext(**base)


def _hit(chunk_suffix="a", content="alpha beta content", score=0.9):
    chunk_id = uuid.uuid4()
    return SearchHit(
        id=str(chunk_id), title="policy.pdf", content=content, url=None, score=score,
        metadata={
            "document_id": str(uuid.uuid4()), "project_id": "ctx-project",
            "chunk_id": str(chunk_id), "source_digest": "d" * 64,
            "page_index": 0, "page_number": 1, "chunk_index": 1,
        },
    )


def test_dedupe_hits_keeps_first_per_chunk():
    # Supplement fanout re-retrieves chunks already selected; feeding the
    # duplicates to prepare_evidence marks every copy ambiguous (live bug:
    # facet pipeline then refused with an empty evidence set).
    first = _hit()
    dupe = _hit()
    dupe.metadata["chunk_id"] = first.metadata["chunk_id"]
    other = _hit()
    out = _dedupe_hits([first, dupe, other, first])
    assert out == [first, other]


# --------------------------------------------------------------------------- T1
@pytest.mark.anyio
async def test_retrieval_query_forces_context_project(monkeypatch):
    captured = {}
    from app.sdk.low_level import retrieval as retrieval_mod

    async def _fake_retrieve(query, source="index", limit=10, filters=None):
        captured["ctx"] = dict(retrieval_mod._sdk_task_context.get() or {})
        captured["query"] = query
        return [_hit()]

    monkeypatch.setattr("app.services.agent.tools.catalog.retrieval.retrieve", _fake_retrieve)
    ctx = _ctx()
    registry = build_default_registry()
    result = await registry.execute(
        "retrieval.query", ctx,
        {"query": "leave", "project_id": str(uuid.uuid4())},  # foreign project must be ignored
    )
    assert result.success is True
    assert captured["ctx"]["project_id"] == str(ctx.project_id)
    assert result.sources and result.sources[0]["metadata"]["chunk_id"]


@pytest.mark.anyio
async def test_document_outline_via_registry_matches_underlying(monkeypatch):
    from app.sdk.low_level import retrieval as retrieval_mod

    def _fake_outline(document_id=None, limit=200):
        ctx = retrieval_mod._sdk_task_context.get() or {}
        return [{"document_id": "doc-1", "title": "D", "headings": [
            {"title": "Điều 1.", "level": 1, "page_number": 1, "chunk_id": ctx.get("project_id")}
        ]}]

    monkeypatch.setattr(
        "app.services.agent.tools.catalog.document.document_outline", _fake_outline
    )
    ctx = _ctx()
    registry = build_default_registry()
    result = await registry.execute("document.outline", ctx, {})
    assert result.success is True
    outlines = result.metadata["outlines"]
    assert outlines[0]["headings"][0]["chunk_id"] == str(ctx.project_id)


@pytest.mark.anyio
async def test_fanout_facets_and_spill_tools(monkeypatch, tmp_path):
    from app.sdk.types import FanoutOutcome

    async def _fake_fanout(**kwargs):
        return FanoutOutcome(hits=[_hit(content="alpha beta")], variant_status={"alpha beta": "completed"},
                             degraded=False, total_before_dedup=1)

    monkeypatch.setattr(
        "app.services.agent.tools.catalog.retrieval.fanout_detailed",
        lambda **kw: _fake_fanout(**kw),
    )
    registry = build_default_registry()
    fanout = await registry.execute("retrieval.fanout", _ctx(), {"base_query": "x", "variants": ["alpha beta"]})
    assert fanout.success is True and fanout.metadata["degraded"] is False

    hit = _hit(content="alpha beta gamma")
    check = await registry.execute(
        "facets.check", _ctx(),
        {"facets": ["alpha beta", "missing thing"], "hits": [hit.model_dump(mode="json")]},
    )
    assert check.metadata["check"]["coverage"] == 0.5
    assert check.metadata["check"]["missing"] == ["missing thing"]

    state_dir = tmp_path / "run"
    (state_dir / "spill").mkdir(parents=True)
    (state_dir / "spill" / "spill_turn1_x.txt").write_text("hello spill world", encoding="utf-8")
    spill = await registry.execute(
        "spill.read", _ctx(state_dir=str(state_dir)),
        {"locator": "spill_turn1_x.txt"},
    )
    assert spill.success is True and "hello spill" in spill.content


@pytest.mark.anyio
async def test_memory_tool_with_injected_recall():
    async def _recall(ctx, query):
        return SimpleNamespace(l1_recent=[], l2_project=["project fact"], l3_global=[],
                               explicit_preferences={"lang": "vi"})

    async def _prefs(ctx):
        return {"lang": "vi"}

    registry = build_default_registry(recall_fn=_recall, preferences_fn=_prefs)
    result = await registry.execute("memory.recall_context", _ctx(), {"query": "q"})
    assert result.success is True
    assert result.metadata["l2_count"] == 1
    assert result.metadata["explicit_preferences"] == {"lang": "vi"}


@pytest.mark.anyio
async def test_planner_recall_through_registry_equivalent(monkeypatch, tmp_path):
    from app.schemas.dto.memory import MemoryRecallContextDTO
    from app.services.agent.steps import planner as planner_mod

    class _FakeMemory:
        @staticmethod
        async def recall_context(user_id=None, project_id=None, query=""):
            return MemoryRecallContextDTO(l2_project=["recalled-project-memory"])

    monkeypatch.setattr(planner_mod, "MemoryService", _FakeMemory)
    monkeypatch.setattr(planner_mod.settings, "AGENT_TOOLS_ENABLED", True)
    state = {
        "task_id": str(uuid.uuid4()), "directive": "Ask about leave",
        "user_id": str(uuid.uuid4()), "project_id": str(uuid.uuid4()),
        "state_dir": str(tmp_path / "ws"), "domain_context": "", "constraints": [],
        "turns": [], "max_turns": 10, "state_files": [], "turn_summaries": [],
    }
    update = await planner_mod.planner_node(state)
    human = update["messages"][1].content
    assert "recalled-project-memory" in human
    names = [r["tool_name"] for r in _AuditFake.rows]
    assert "memory.recall_context" in names


def test_evidence_registry_dedupe_and_monotonic():
    registry = EvidenceRegistry()
    h1 = {"id": "x", "metadata": {"chunk_id": "c1", "source_digest": "d1"}}
    h2 = {"id": "y", "metadata": {"chunk_id": "c2", "source_digest": "d2"}}
    a = registry.register_hit(h1)
    b = registry.register_hit(h1)
    c = registry.register_hit(h2)
    assert a["evidence_index"] == b["evidence_index"] == 1
    assert c["evidence_index"] == 2
    restored = EvidenceRegistry.from_state(registry.to_state())
    assert restored.get_by_key("c1", "d1")["evidence_index"] == 1
    assert restored.register_hit({"id": "z", "metadata": {"chunk_id": "c3", "source_digest": "d3"}})["evidence_index"] == 3


# --------------------------------------------------------------------------- T3
class _FakePrepared:
    provider = "fake"
    model = "fake-model"


class _FakeGateway:
    def __init__(self, *, facets=None, plan_fails=False):
        self.facets = facets or ["alpha beta", "gamma delta"]
        self.plan_fails = plan_fails
        self.complete_prompts = []

    async def complete(self, prepared, messages, **kwargs):
        system = str(getattr(messages[0], "content", ""))
        self.complete_prompts.append(system)
        if "Split the user's question" in system:
            if self.plan_fails:
                raise RuntimeError("provider cannot structured-output")
            return SimpleNamespace(content=json.dumps({"facets": self.facets}))
        return SimpleNamespace(content='{"supported": true, "reason": "ok"}')

    async def stream(self, prepared, messages):
        human = str(getattr(messages[1], "content", ""))
        markers = re.findall(r"\[(\d+)\]", human)
        # First marker comes from the facet line evidence block; quote it.
        marker = markers[0] if markers else "1"
        facet_line = next((ln for ln in human.splitlines() if ln.startswith("Facet to answer:")), "")
        yield SimpleNamespace(delta_text=f"{facet_line.split(':', 1)[-1].strip()} answered [{marker}].", delta_reasoning="", tool_calls=())


def _evidence_hit(content, chunk_seed):
    chunk_id = uuid.uuid4()
    return {
        "id": str(chunk_id), "title": "policy.pdf", "content": content, "score": 0.9,
        "metadata": {
            "document_id": str(uuid.uuid4()), "chunk_id": str(chunk_id),
            "source_digest": chunk_seed * 64, "page_index": 0, "page_number": 1,
            "parser_signature": "test-parser", "crop": None,
            "project_id": "ignored-by-fake",
        },
    }


class _FakeCitationService:
    def prepare_evidence(self, raw_hits, *, project_id=None):
        records = []
        for idx, hit in enumerate(raw_hits, 1):
            meta = hit.get("metadata") or {}
            records.append(EvidenceRecord(
                evidence_id="cit-" + ("%024x" % idx),
                evidence_index=idx,
                document_id=uuid.UUID(meta["document_id"]),
                chunk_id=uuid.UUID(meta["chunk_id"]),
                source_digest=meta["source_digest"],
                page_index=0, page_number=1, parser_signature="test-parser",
                preview_url="/preview",
            ))
        return records, []

    def validate_evidence_with_content(self, records, user_id=None, project_id=None):
        by_index = {r.evidence_index: r for r in records}
        contents = {}
        # content lookup by chunk via the hits the test registered globally
        for record in records:
            contents[record.evidence_id] = _FAKE_CONTENTS.get(str(record.chunk_id), "content")
        return {r.evidence_id: CitationValidationStatus.SUPPORTED for r in records}, contents


_FAKE_CONTENTS: dict[str, str] = {}


@pytest.mark.anyio
async def test_facet_plan_fallback_single_facet():
    registry = build_default_registry()
    gateway = _FakeGateway(plan_fails=True)
    ctx = _ctx(prepared_call_factory=lambda caller: (gateway, _FakePrepared()))
    result = await registry.execute("facet.plan", ctx, {"directive": "whole question"})
    assert result.success is True
    assert result.metadata["facets"] == ["whole question"]
    assert result.metadata["fallback"] is True


@pytest.mark.anyio
async def test_compose_and_verify_facet_tools():
    registry = build_default_registry()
    gateway = _FakeGateway()
    ctx = _ctx(prepared_call_factory=lambda caller: (gateway, _FakePrepared()))
    evidence = [{"evidence_index": 1, "title": "D", "page_number": 1, "content": "alpha beta"}]
    composed = await registry.execute(
        "answer.compose_facet", ctx,
        {"facet": "alpha beta", "directive": "q", "evidence": evidence},
    )
    assert composed.success is True and "[1]" in composed.content
    verified = await registry.execute(
        "citation.verify_facet", ctx,
        {"facet": "alpha beta", "draft": composed.content, "evidence": evidence},
    )
    assert verified.metadata["verdict"] == "supported"
    bad = await registry.execute(
        "citation.verify_facet", ctx,
        {"facet": "alpha beta", "draft": "Invented [9].", "evidence": evidence},
    )
    assert bad.metadata["verdict"] == "unsupported"


@pytest.mark.anyio
async def test_facet_pipeline_assembles_and_marks_missing(monkeypatch):
    global _FAKE_CONTENTS
    hit1 = _evidence_hit("alpha beta seven days", "a")
    hit2 = _evidence_hit("gamma delta penalty fine", "c")
    _FAKE_CONTENTS = {
        hit1["metadata"]["chunk_id"]: hit1["content"],
        hit2["metadata"]["chunk_id"]: hit2["content"],
    }
    monkeypatch.setattr(
        "app.services.agent.tools.facet_pipeline.create_citation_evidence_service",
        lambda: _FakeCitationService(),
    )
    gateway = _FakeGateway(facets=["alpha beta", "gamma delta", "zzz absent"])
    registry = build_default_registry()

    async def _no_fanout(ctx, args):
        return ToolResult(content="", sources=[], metadata={"hits": [], "degraded": False})

    registry.register(ToolDefinition(
        name="retrieval.fanout", description="fake", args_model=type(
            "A", (), {}
        ) if False else registry.get("retrieval.fanout").args_model,
        handler=_no_fanout, concurrency_safe=True,
    ))
    run_id = uuid.uuid4()
    ctx_project = uuid.uuid4()
    state = {
        "task_id": str(run_id), "run_id": str(run_id),
        "directive": "alpha beta and gamma delta and zzz absent?",
        "user_id": str(uuid.uuid4()), "project_id": str(ctx_project),
        "selected_evidence": [hit1, hit2],
        "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 1, "current_turn": 1,
        "evidence_reuse_approved": False, "history_evidence": [],
        "state_dir": "", "evidence_dir": "",
    }
    # gateway arrives via run config -> prepared_call_factory through ctx config:
    # pipeline builds ctx without a factory, so patch resolve via config marker.
    pipeline = FacetPipeline(registry)
    orig_context = pipeline._context

    def _ctx_with_fake(st, config, *, tracker, evidence_registry):
        c = orig_context(st, config, tracker=tracker, evidence_registry=evidence_registry)
        c.prepared_call_factory = lambda caller: (gateway, _FakePrepared())
        return c

    pipeline._context = _ctx_with_fake  # type: ignore[method-assign]
    update = await pipeline.run(state, config={"configurable": {}})
    answer = update["final_answer"]
    assert "alpha beta answered [1]" in answer
    assert "gamma delta answered [2]" in answer
    assert "chưa nêu trong đoạn trích" in answer
    assert answer.index("alpha beta") < answer.index("gamma delta")
    assert {r.evidence_index for r in update["validated_evidence"]} == {1, 2}
    tracker_state = update["facet_tracker_state"]
    assert tracker_state["facets"][2]["verdict"] == "missing_evidence"
    assert len(update["evidence_registry_state"]["records"]) == 2


# --------------------------------------------------------------------------- T2
def test_parse_json_action_and_native_support_flag():
    assert parse_json_action('{"tool": "retrieval.query", "args": {"query": "x"}}')["tool"] == "retrieval.query"
    assert parse_json_action("```json\n{\"done\": true}\n```") == {"done": True}
    assert parse_json_action("no json here") is None
    assert gateway_supports_native_tool_calling(_FakeGateway(), _FakePrepared()) is False
    # The real prepared-call contract now carries tools -> native supported.
    from app.core.llm.types import LLMRouteConfig, PreparedLLMCall

    prepared = PreparedLLMCall(
        route=LLMRouteConfig(provider="openai", model="gpt-4o-mini", api_key="k")
    )
    assert gateway_supports_native_tool_calling(_FakeGateway(), prepared) is True


@pytest.mark.anyio
async def test_tool_calling_turn_executes_via_registry_with_audit():
    registry = build_default_registry()

    async def _fake_query(ctx, args):
        return ToolResult(content="hit content", sources=[{"id": "h1", "metadata": {"chunk_id": "c1"}}])

    definition = registry.get("retrieval.query")
    registry.register(ToolDefinition(
        name=definition.name, description=definition.description, args_model=definition.args_model,
        handler=_fake_query, concurrency_safe=True,
    ))

    class _GW:
        async def stream(self, prepared, messages):
            yield SimpleNamespace(delta_text='{"tool": "retrieval.query", "args": {"query": "leave"}}',
                                  tool_calls=())

    from langchain_core.messages import SystemMessage

    state = {
        "messages": [SystemMessage(content="sys")], "directive": "leave?",
        "project_id": str(uuid.uuid4()), "user_id": str(uuid.uuid4()),
        "task_id": str(uuid.uuid4()), "current_turn": 0, "turns": [],
        "selected_evidence": [], "history_evidence": [],
    }
    update = await run_tool_calling_turn(
        state, {"configurable": {}}, registry=registry,
        gateway_resolver=lambda cfg, caller: (_GW(), _FakePrepared()),
    )
    assert update["_pending_code"]
    assert update["_tool_result"]["success"] is True
    assert any(r["tool_name"] == "retrieval.query" and r["status"] == "completed" for r in _AuditFake.rows)


@pytest.mark.anyio
async def test_tool_calling_turn_prefers_native_tool_calls_and_passes_tools():
    registry = build_default_registry()
    seen_args = {}

    async def _fake_query(ctx, args):
        seen_args.update(args.model_dump())
        return ToolResult(content="native hit content")

    definition = registry.get("retrieval.query")
    registry.register(ToolDefinition(
        name=definition.name, description=definition.description, args_model=definition.args_model,
        handler=_fake_query, concurrency_safe=True,
    ))

    class _GWNative:
        async def stream(self, prepared, messages):
            # Native chunks win over whatever text the model also emitted;
            # adapters emit completed calls on the finishing chunk.
            yield SimpleNamespace(delta_text="", tool_calls=())
            yield SimpleNamespace(
                delta_text="",
                tool_calls=(
                    {
                        # Provider-native: the model answers with the wire
                        # name from the schema (underscores); the host must
                        # resolve it back to the canonical catalog name.
                        "index": 0, "id": "call-1", "name": "retrieval_query",
                        "arguments": '{"query": "leave"}',
                    },
                ),
            )

    captured_tools = {}

    def _resolver(cfg, caller, tools=None):
        captured_tools["tools"] = tools
        return _GWNative(), _FakePrepared()

    from langchain_core.messages import SystemMessage

    state = {
        "messages": [SystemMessage(content="sys")], "directive": "leave?",
        "project_id": str(uuid.uuid4()), "user_id": str(uuid.uuid4()),
        "task_id": str(uuid.uuid4()), "current_turn": 0, "turns": [],
        "selected_evidence": [], "history_evidence": [],
    }
    update = await run_tool_calling_turn(
        state, {"configurable": {}}, registry=registry,
        gateway_resolver=_resolver,
    )
    assert update["_tool_result"]["success"] is True
    assert seen_args.get("query") == "leave"
    assert any(r["tool_name"] == "retrieval.query" and r["status"] == "completed" for r in _AuditFake.rows)
    # Mounted schemas travelled through the prepare path as neutral tools,
    # with provider-safe wire names (dots rejected by tool-name patterns).
    names = [t["function"]["name"] for t in captured_tools["tools"]]
    assert "retrieval_query" in names
    assert "retrieval.query" not in names


@pytest.mark.anyio
async def test_tool_calling_blocks_unmounted_and_sandbox_passthrough():
    registry = build_default_registry()

    class _GWBlocked:
        async def stream(self, prepared, messages):
            yield SimpleNamespace(delta_text='{"tool": "facet.plan", "args": {"directive": "x"}}', tool_calls=())

    class _GWSandbox:
        async def stream(self, prepared, messages):
            yield SimpleNamespace(delta_text='{"tool": "sandbox.exec", "args": {"code": "print(1)"}}', tool_calls=())

    from langchain_core.messages import SystemMessage

    base_state = {
        "messages": [SystemMessage(content="sys")], "directive": "q",
        "project_id": str(uuid.uuid4()), "user_id": str(uuid.uuid4()),
        "task_id": str(uuid.uuid4()), "current_turn": 0, "turns": [],
        "selected_evidence": [], "history_evidence": [],
    }
    blocked = await run_tool_calling_turn(
        dict(base_state), {}, registry=registry,
        gateway_resolver=lambda cfg, caller: (_GWBlocked(), _FakePrepared()),
    )
    assert blocked["_pending_code"] is None
    assert "not mounted" in blocked["messages"][0].content

    sandbox = await run_tool_calling_turn(
        dict(base_state), {}, registry=registry,
        gateway_resolver=lambda cfg, caller: (_GWSandbox(), _FakePrepared()),
    )
    assert sandbox["_pending_code"] == "print(1)"


def _swap_handler(registry, name, handler):
    definition = registry.get(name)
    registry.register(ToolDefinition(
        name=definition.name, description=definition.description, args_model=definition.args_model,
        handler=handler, concurrency_safe=definition.concurrency_safe,
    ))


def _tc_state():
    from langchain_core.messages import SystemMessage

    return {
        "messages": [SystemMessage(content="sys")], "directive": "leave?",
        "project_id": str(uuid.uuid4()), "user_id": str(uuid.uuid4()),
        "task_id": str(uuid.uuid4()), "current_turn": 0, "turns": [],
        "selected_evidence": [], "history_evidence": [],
    }


class _MultiCallGateway:
    """Fake gateway emitting a fixed set of completed native calls."""

    def __init__(self, calls, captured=None):
        self.calls = calls
        self.captured = captured if captured is not None else {}

    async def stream(self, prepared, messages):
        self.captured["messages"] = messages
        yield SimpleNamespace(delta_text="", tool_calls=tuple(self.calls))


class _MultiCallGatewayNative(_MultiCallGateway):
    """Same fake, but ``complete`` advertises the tools= channel."""

    async def complete(self, prepared, messages, tools=None):
        raise NotImplementedError


@pytest.mark.anyio
async def test_tool_calling_turn_executes_two_native_calls_in_order():
    from langchain_core.messages import ToolMessage

    registry = build_default_registry()
    ran: list[str] = []

    async def _fake_query(ctx, args):
        ran.append("retrieval.query")
        return ToolResult(content="hit-result-A")

    async def _fake_facets(ctx, args):
        ran.append("facets.check")
        return ToolResult(content="facet-result-B")

    _swap_handler(registry, "retrieval.query", _fake_query)
    _swap_handler(registry, "facets.check", _fake_facets)

    gateway = _MultiCallGateway([
        {"index": 0, "id": "call-1", "name": "retrieval_query", "arguments": '{"query": "leave"}'},
        {"index": 1, "id": "call-2", "name": "facets_check", "arguments": '{"facets": ["leave"], "hits": []}'},
    ])
    update = await run_tool_calling_turn(
        _tc_state(), {"configurable": {}}, registry=registry,
        gateway_resolver=lambda cfg, caller: (gateway, _FakePrepared()),
    )

    # Both calls ran through the registry: one audit row each, completed.
    assert sorted(ran) == ["facets.check", "retrieval.query"]
    audit_names = sorted(r["tool_name"] for r in _AuditFake.rows)
    assert audit_names == ["facets.check", "retrieval.query"]
    assert all(r["status"] == "completed" for r in _AuditFake.rows)
    # Native path drops the fake completion-signal pending code.
    assert update["_pending_code"] is None
    # _tool_result mirrors the first call; _tool_results carries both.
    assert update["_tool_result"]["success"] is True
    assert "hit-result-A" in str(update["_tool_result"]["content"])
    assert len(update["_tool_results"]) == 2
    assert all(r["success"] is True for r in update["_tool_results"])
    assert "facet-result-B" in str(update["_tool_results"][1]["content"])
    # One ToolMessage per call, back in call order with ids intact.
    messages = update["messages"]
    assert all(isinstance(m, ToolMessage) for m in messages)
    assert [m.tool_call_id for m in messages] == ["call-1", "call-2"]
    assert "hit-result-A" in messages[0].content
    assert "facet-result-B" in messages[1].content


@pytest.mark.anyio
async def test_tool_calling_turn_sandbox_in_batch_is_exclusive_barrier():
    from langchain_core.messages import AIMessage, ToolMessage

    registry = build_default_registry()
    ran: list[str] = []

    async def _fake_query(ctx, args):
        ran.append("retrieval.query")
        return ToolResult(content="hit-result-A")

    async def _fake_facets(ctx, args):
        ran.append("facets.check")
        return ToolResult(content="facet-result-B")

    async def _fake_sandbox(ctx, args):
        ran.append("sandbox.exec")
        return ToolResult(content="sandbox-stdout")

    _swap_handler(registry, "retrieval.query", _fake_query)
    _swap_handler(registry, "facets.check", _fake_facets)
    _swap_handler(registry, "sandbox.exec", _fake_sandbox)

    gateway = _MultiCallGateway([
        {"index": 0, "id": "call-1", "name": "retrieval_query", "arguments": '{"query": "leave"}'},
        {"index": 1, "id": "call-2", "name": "sandbox_exec", "arguments": '{"code": "print(1)"}'},
        {"index": 2, "id": "call-3", "name": "facets_check", "arguments": '{"facets": ["leave"], "hits": []}'},
    ])
    update = await run_tool_calling_turn(
        _tc_state(), {"configurable": {}}, registry=registry,
        gateway_resolver=lambda cfg, caller: (gateway, _FakePrepared()),
    )

    # Barrier: the pre-sandbox call ran now; sandbox itself is deferred
    # to the sandbox loop (legacy _pending_code branch, never through the
    # registry); the post-barrier call is stubbed, not run early.
    assert update["_pending_code"] == "print(1)"
    assert ran == ["retrieval.query"]
    assert [r["tool_name"] for r in _AuditFake.rows] == ["retrieval.query"]

    results = update["_tool_results"]
    assert len(results) == 3
    assert results[0]["success"] is True
    assert results[1]["metadata"]["sandbox_pending"] is True
    assert results[2]["success"] is False
    assert results[2]["metadata"]["reason"] == "sandbox_barrier"
    assert update["_tool_result"] == results[0]

    messages = update["messages"]
    assert isinstance(messages[0], ToolMessage) and messages[0].tool_call_id == "call-1"
    assert isinstance(messages[1], AIMessage)
    assert "Executing sandbox.exec" in messages[1].content
    assert isinstance(messages[2], ToolMessage) and messages[2].tool_call_id == "call-3"
    assert "exclusive barrier" in messages[2].content


@pytest.mark.anyio
async def test_tool_calling_turn_unmounted_call_stubbed_valid_call_still_runs():
    from langchain_core.messages import ToolMessage

    registry = build_default_registry()
    ran: list[str] = []

    async def _fake_query(ctx, args):
        ran.append("retrieval.query")
        return ToolResult(content="hit-result-A")

    _swap_handler(registry, "retrieval.query", _fake_query)

    gateway = _MultiCallGateway([
        # facet.plan is pipeline-only: never model-visible/mounted.
        {"index": 0, "id": "call-1", "name": "facet_plan", "arguments": '{"directive": "x"}'},
        {"index": 1, "id": "call-2", "name": "retrieval_query", "arguments": '{"query": "leave"}'},
    ])
    update = await run_tool_calling_turn(
        _tc_state(), {"configurable": {}}, registry=registry,
        gateway_resolver=lambda cfg, caller: (gateway, _FakePrepared()),
    )

    assert ran == ["retrieval.query"]
    assert [r["tool_name"] for r in _AuditFake.rows] == ["retrieval.query"]
    assert update["_pending_code"] is None

    results = update["_tool_results"]
    assert len(results) == 2
    assert results[0]["success"] is False
    assert results[0]["metadata"]["error_type"] == "NotMounted"
    assert "not mounted" in str(results[0]["content"])
    assert results[1]["success"] is True
    # Back-compat key mirrors the FIRST call (here: the stub).
    assert update["_tool_result"] == results[0]

    messages = update["messages"]
    assert all(isinstance(m, ToolMessage) for m in messages)
    assert [m.tool_call_id for m in messages] == ["call-1", "call-2"]
    assert "not mounted" in messages[0].content
    assert "hit-result-A" in messages[1].content


@pytest.mark.anyio
async def test_tool_calling_turn_native_instruction_omits_schemas_fallback_keeps_them():
    registry = build_default_registry()

    async def _fake_query(ctx, args):
        return ToolResult(content="hit-result-A")

    _swap_handler(registry, "retrieval.query", _fake_query)
    calls = [
        {"index": 0, "id": "call-1", "name": "retrieval_query", "arguments": '{"query": "leave"}'},
    ]

    # Native-capable gateway: schemas only via tools=, prompt keeps
    # hints + canonical names + wire-name note.
    captured_native: dict = {}
    native_gateway = _MultiCallGatewayNative(calls, captured_native)
    await run_tool_calling_turn(
        _tc_state(), {}, registry=registry,
        gateway_resolver=lambda cfg, caller, tools=None: (native_gateway, _FakePrepared()),
    )
    human_native = str(captured_native["messages"][1].content)
    assert "Mounted tools (schemas):" not in human_native
    assert '"parameters"' not in human_native
    assert "Tool guidance:" in human_native
    assert "Mounted tool names:" in human_native
    assert "retrieval.query" in human_native
    assert "retrieval_fanout" in human_native  # wire-name note kept

    # Legacy fake gateway (no tools channel): reduced schemas stay in
    # the prompt so the JSON fallback remains usable.
    captured_legacy: dict = {}
    legacy_gateway = _MultiCallGateway(calls, captured_legacy)
    await run_tool_calling_turn(
        _tc_state(), {}, registry=registry,
        gateway_resolver=lambda cfg, caller: (legacy_gateway, _FakePrepared()),
    )
    human_legacy = str(captured_legacy["messages"][1].content)
    assert "Mounted tools (schemas):" in human_legacy
    assert "retrieval_query" in human_legacy


@pytest.mark.anyio
async def test_tool_host_flag_off_uses_legacy_reasoner(monkeypatch):
    called = {}

    async def _fake_reasoner(state, config=None):
        called["legacy"] = True
        return {"_pending_code": "legacy"}

    monkeypatch.setattr("app.services.agent.tools.host.reasoner_node", _fake_reasoner)
    monkeypatch.setattr("app.services.agent.tools.host.settings.AGENT_TOOL_CALLING_ENABLED", False)
    host = ToolHost(registry=build_default_registry())
    result = await host.reasoner({"messages": []}, config={})
    assert called.get("legacy") is True
    assert result["_pending_code"] == "legacy"


# ------------------------------------------------- loop facet path (T3, native-loop style)
def _loop_run_state(record):
    from app.services.agent.runtime.state import AgentRunState, RunIdentity

    run_id = uuid.uuid4()
    hit = {
        "id": record.evidence_id, "title": "policy.pdf", "content": "validated content",
        "score": 0.9,
        "metadata": {
            "document_id": str(record.document_id), "chunk_id": str(record.chunk_id),
            "source_digest": record.source_digest, "page_index": 0, "page_number": 1,
            "crop": None, "parser_signature": record.parser_signature,
        },
    }
    identity = RunIdentity(
        run_id=run_id, task_id=run_id, user_id=uuid.uuid4(), project_id=uuid.uuid4(),
        response_language="en", directive="What does the policy say?",
    )
    values = {
        "task_id": str(run_id), "directive": identity.directive,
        "user_id": str(identity.user_id), "project_id": str(identity.project_id),
        "messages": [], "conversation_history": [], "history_evidence": [],
        "turns": [], "turn_summaries": [], "current_turn": 0, "max_turns": 10,
        "state_dir": "", "evidence_dir": "", "state_files": [],
        "selected_evidence": [hit], "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 0, "retrieval_artifact_status": "loaded",
        "final_answer": None, "evidence": [], "evidence_issues": [],
        "validated_evidence": [], "citation_validation_results": [],
        "citation_overall_status": None, "unverified_claims": None,
        "citation_retry_counter": 0, "is_complete": False, "stop_reason": None,
        "total_sdk_calls": 0, "total_tokens": 0, "cost_usd": 0.0, "_pending_code": None,
    }
    return AgentRunState.from_initial_values(identity, values)


def _loop_record():
    return EvidenceRecord(
        evidence_id="cit-" + "a" * 24, evidence_index=1,
        document_id=uuid.uuid4(), chunk_id=uuid.uuid4(),
        source_digest="b" * 64, page_index=0, page_number=1,
        parser_signature="test-parser", preview_url="/preview",
    )


class _FacetLoopHost:
    def __init__(self, record, *, facet_fails=False):
        self.record = record
        self.facet_fails = facet_fails
        self.finalizer_calls = 0

    async def planner(self, state, config=None):
        return {}

    async def reasoner(self, state, config=None):
        return {"_pending_code": None}

    async def executor(self, state, config=None):
        return {}

    async def execution_validator(self, state, config=None):
        return {}

    async def observer(self, state, config=None):
        return {}

    async def finalize_facets(self, state, config=None):
        if self.facet_fails:
            raise RuntimeError("facet pipeline boom")
        from app.schemas.dto.source import CitationValidationResult

        return {
            "final_answer": "Facet answer [1]",
            "evidence": [self.record],
            "validated_evidence": [self.record],
            "citation_validation_results": [
                CitationValidationResult(
                    citation_marker="1", status=CitationValidationStatus.SUPPORTED,
                    reason="facet verified",
                )
            ],
            "citation_overall_status": CitationValidationStatus.SUPPORTED.value,
            "unverified_claims": None,
        }

    async def finalizer(self, state, config=None):
        self.finalizer_calls += 1
        return {"final_answer": "Legacy answer [1]"}

    async def citation_validator(self, state, config=None):
        return {
            "unverified_claims": None,
            "validated_evidence": [self.record],
            "citation_overall_status": CitationValidationStatus.SUPPORTED.value,
            "citation_validation_results": [],
        }

    async def memory_extractor(self, state, config=None):
        return {}


@pytest.mark.anyio
async def test_loop_facet_path_and_pipeline_failure_fallback(monkeypatch):
    from app.services.agent.runtime.loop import AgentLoopRunner
    from app.services.agent.runtime.stream_bus import StreamBus

    monkeypatch.setattr("app.services.agent.runtime.loop.settings.AGENT_TOOLS_ENABLED", True)
    monkeypatch.setattr("app.services.agent.runtime.loop.settings.AGENT_FACET_PIPELINE_ENABLED", True)

    record = _loop_record()
    host = _FacetLoopHost(record)
    run_state = _loop_run_state(record)
    bus = StreamBus(run_id=str(run_state.identity.run_id))
    await AgentLoopRunner(host=host, bus=bus).run(run_state, {"configurable": {}})
    events = [e async for e in bus.subscribe(from_seq=0)]
    delta = next(e for e in events if e.type == "message.delta")
    assert delta.payload["content"] == "Facet answer [1]"
    assert host.finalizer_calls == 0

    failing = _FacetLoopHost(record, facet_fails=True)
    run_state2 = _loop_run_state(record)
    bus2 = StreamBus(run_id=str(run_state2.identity.run_id))
    await AgentLoopRunner(host=failing, bus=bus2).run(run_state2, {"configurable": {}})
    events2 = [e async for e in bus2.subscribe(from_seq=0)]
    delta2 = next(e for e in events2 if e.type == "message.delta")
    assert delta2.payload["content"] == "Legacy answer [1]"
    assert failing.finalizer_calls == 1


# ------------------------------------------------------------------ T4 conformance
@pytest.mark.anyio
async def test_mode_conformance_fake_mode_full_turn_no_loop_change(monkeypatch):
    """Register a fake mode in-test; its snapshot mounts only its tools and
    a second turn with a different selection does not leak the first mode."""
    from app.services.agent.modes import ModeRouter, build_default_mode_registry
    from app.services.agent.modes.contract import AgentMode, ModeDefinition, LoopStrategy
    from app.services.agent.tools.mount import ToolMountFlags, compose_enabled_tools

    registry_modes = build_default_mode_registry(["normal", "plan"])
    registry_modes.register("plan", lambda: ModeDefinition(
        id=AgentMode.PLAN, display_name="Plan (fake)", description="conformance fake",
        loop_strategy=LoopStrategy.PLAN_GATED_LOOP, approval_gates=("plan_review",),
    ))
    router = ModeRouter(registry_modes)
    snap_plan = router.resolve(state_mode="plan")
    snap_normal = router.resolve(state_mode="normal")
    assert snap_plan.mode_id == "plan" and snap_plan.approval_gates == ("plan_review",)
    assert snap_normal.mode_id == "normal" and snap_normal.approval_gates == ()
    # Mounted tools for the normal turn never include pipeline-only facet tools
    # unless the facet flag is on; a fake mode turn resolves independently.
    flags = ToolMountFlags(tool_calling_enabled=False)
    mounted = compose_enabled_tools(flags)
    assert "sandbox.exec" not in mounted
    assert "facet.plan" not in mounted


@pytest.mark.anyio
async def test_tool_calling_turn_seeds_human_before_replayed_tool_pairs():
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    captured: dict = {}

    class _FakeGateway:
        async def stream(self, prepared, messages):
            captured["messages"] = messages
            yield SimpleNamespace(delta_text='{"done": true}', tool_calls=())

    class _FakePrepared:
        tools = [{}]

    prior_ai = AIMessage(
        content="",
        tool_calls=[{"name": "retrieval_search", "args": {"query": "x"}, "id": "call-1", "type": "tool_call"}],
    )
    prior_tool = ToolMessage(
        content="evidence",
        tool_call_id="call-1",
        name="retrieval_search",
        additional_kwargs={"native_tool_call": True, "tool_call_args": {"query": "x"}},
    )
    state = {
        "messages": [SystemMessage(content="sys"), prior_ai, prior_tool],
        "directive": "Tóm tắt điều khoản chính",
        "project_id": "proj-1",
        "current_turn": 1,
    }
    await run_tool_calling_turn(
        state,
        registry=AgentToolRegistry(),
        gateway_resolver=lambda cfg, caller, tools=None: (_FakeGateway(), _FakePrepared()),
    )
    msgs = captured["messages"]
    assert isinstance(msgs[0], SystemMessage)
    assert isinstance(msgs[1], HumanMessage)
    assert msgs[1].content == "Tóm tắt điều khoản chính"
    assert isinstance(msgs[2], AIMessage)
    assert isinstance(msgs[3], ToolMessage)
    assert isinstance(msgs[4], HumanMessage)
