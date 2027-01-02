"""Slice G: backend command registry + structured ``command`` field.

Covers: registry resolve/list (available + beta-unavailable ids), the
DTO rejecting unknown commands, citation-mode resolve order (explicit
field > command suggestion > settings default), the formatting
instruction reaching *every* ``answer.compose_facet`` call in the facet
pipeline (initial batch, unsupported retry and the money repair),
``/find`` exhaustive loading overriding a zero canary constant, and the
``GET /chat/commands`` endpoint — verified by calling the route handler
directly plus inspecting the router table, avoiding TestClient/auth/DB
setup.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.api.controllers.chat import list_chat_commands, router as chat_router
from app.config.settings import settings
from app.schemas.dto.chat import ChatStreamRequest
from app.services.agent.commands import (
    list_commands,
    merge_command_citation_mode,
    merge_command_exhaustive,
    merge_command_instructions,
    resolve_command,
    resolve_commands,
)
from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools import facet_pipeline as facet_pipeline_module
from app.services.agent.tools.facet_pipeline import FacetPipeline
from app.services.chat.stream import _resolve_citation_mode
from app.services.chat.stream_preflight import resolve_turn_mode, scope_gate_applies
from tests.test_citation_mode import (
    CORRECT_MONEY_DRAFT,
    SALARY_DIRECTIVE,
    SALARY_EVIDENCE,
    SALARY_FACET,
    WRONG_MONEY_DRAFT,
)
from tests.test_citation_mode import _FakeCitationService as _MoneyCitationService
from tests.test_citation_mode import _evidence_hit as _money_evidence_hit
from tests.test_exhaustive_evidence import (
    DIRECTIVE as EXHAUSTIVE_DIRECTIVE,
    FACET as EXHAUSTIVE_FACET,
    HIDDEN_CONTENT,
    _PROJECT_ID,
    _CapturingGateway,
    _FakeCatalog,
    _big_catalog,
)
from tests.test_facet_grouping import _FakeCitationService as _ExhaustiveCitationService
from tests.test_facet_grouping import _FakePrepared


# --------------------------------------------------------------------- fakes
class _AuditFake:
    rows = []

    @staticmethod
    async def record_start(**kwargs):
        row = {"id": uuid.uuid4(), **kwargs, "status": "started"}
        _AuditFake.rows.append(row)
        return row["id"]

    @staticmethod
    async def settle(call_id, **kwargs):
        return True


@pytest.fixture(autouse=True)
def _fake_audit(monkeypatch):
    _AuditFake.rows = []
    monkeypatch.setattr(
        "app.services.agent.tools.registry.ToolCallAuditService", _AuditFake
    )


INSTRUCTION = "Trình bày theo cấu trúc kiểm chứng của lát G."


class _MoneyGateway:
    """Plan returns the salary facet; compose is scripted; systems captured."""

    def __init__(self, *, compose_handler, verify_script=None):
        self.compose_handler = compose_handler
        self.verify_script = list(verify_script or [])
        self.systems: list[str] = []
        self.compose_calls = 0

    async def complete(self, prepared, messages, **kwargs):
        system = str(getattr(messages[0], "content", ""))
        if "Split the user's question" in system:
            return SimpleNamespace(
                content=json.dumps({"facets": [SALARY_FACET]}, ensure_ascii=False)
            )
        if system.startswith("You verify one answer segment"):
            supported = self.verify_script.pop(0) if self.verify_script else True
            return SimpleNamespace(content=json.dumps(
                {"supported": supported, "reason": "scripted"}
            ))
        return SimpleNamespace(content='{"supported": true, "reason": "ok"}')

    async def stream(self, prepared, messages):
        system = str(getattr(messages[0], "content", ""))
        human = str(getattr(messages[1], "content", ""))
        self.systems.append(system)
        self.compose_calls += 1
        repairing = "Previous attempt failed verification" in system
        facet_line = next(
            (ln for ln in human.splitlines() if ln.startswith("Facet to answer:")), ""
        )
        facet = facet_line.split(":", 1)[-1].strip()
        yield SimpleNamespace(
            delta_text=self.compose_handler(facet=facet, repairing=repairing),
            delta_reasoning="",
            tool_calls=(),
        )


async def _run_money_pipeline(monkeypatch, gateway, *, extra_state):
    monkeypatch.setattr(
        "app.services.agent.tools.facet_pipeline.create_citation_evidence_service",
        lambda: _MoneyCitationService(),
    )
    registry = build_default_registry()
    recorded_args: list[dict] = []
    orig_execute = registry.execute

    def _recording_execute(name, *args, **kwargs):
        if name == "answer.compose_facet":
            payload = args[1] if len(args) > 1 else kwargs.get("args")
            if isinstance(payload, dict):
                recorded_args.append(dict(payload))
        return orig_execute(name, *args, **kwargs)

    registry.execute = _recording_execute  # type: ignore[method-assign]
    pipeline = FacetPipeline(registry)
    orig_context = pipeline._context

    def _ctx_with_fake(st, config, *, tracker, evidence_registry):
        ctx = orig_context(st, config, tracker=tracker, evidence_registry=evidence_registry)
        ctx.prepared_call_factory = lambda caller: (gateway, _FakePrepared())
        return ctx

    pipeline._context = _ctx_with_fake  # type: ignore[method-assign]
    run_id = uuid.uuid4()
    hit = _money_evidence_hit(SALARY_EVIDENCE + " lương cơ bản ngạch B", "a")
    state = {
        "task_id": str(run_id), "run_id": str(run_id),
        "directive": SALARY_DIRECTIVE,
        "user_id": str(uuid.uuid4()), "project_id": str(uuid.uuid4()),
        "selected_evidence": [hit],
        "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 1, "current_turn": 1,
        "evidence_reuse_approved": False, "history_evidence": [],
        "state_dir": "", "evidence_dir": "",
        **extra_state,
    }
    update = await pipeline.run(state, config={"configurable": {}})
    return update, recorded_args


# ---------------------------------------------------------------- registry
def test_registry_resolve_available_commands():
    explain = resolve_command("explain")
    assert explain is not None
    assert explain.citation_mode == "verified"
    assert explain.available is True
    assert explain.instruction == (
        "Trình bày theo cấu trúc: trích dẫn/định nghĩa gốc, giải thích "
        "ý nghĩa, cách áp dụng thực tế, trường hợp ngoại lệ nếu có. "
        "Mỗi ý một câu kèm trích dẫn."
    )
    # Case-insensitive lookup.
    assert resolve_command("EXPLAIN") is explain
    assert resolve_command(" Explain ") is explain

    compare = resolve_command("compare")
    assert compare is not None and compare.citation_mode == "verified"
    assert compare.instruction == (
        "So sánh theo bảng markdown: mỗi hàng một tiêu chí, có trích "
        "dẫn trong từng hàng; sau bảng kết luận khác biệt chính và ý "
        "nghĩa thực tế, câu kết luận cũng phải kết thúc bằng marker "
        "trích dẫn của cả hai văn bản đã nêu."
    )

    find = resolve_command("find")
    assert find is not None and find.citation_mode == "verified"
    assert find.exhaustive is True
    assert find.instruction == (
        "Liệt kê mọi điều khoản liên quan đến chủ đề, mỗi điều khoản "
        "một mục kèm trích dẫn; không bỏ sót điều khoản liên quan "
        "trong tài liệu."
    )

    table = resolve_command("table")
    assert table is not None and table.citation_mode is None
    assert table.exhaustive is False
    assert table.instruction == (
        "Trả lời chủ yếu dạng bảng markdown: mỗi hàng một mục, cột "
        "cuối 'Nguồn' chứa marker trích dẫn của hàng đó; hạn chế văn "
        "xuôi ngoài bảng."
    )


def test_registry_unknown_and_unavailable_ids():
    assert resolve_command("banana") is None
    assert resolve_command("") is None
    assert resolve_command(None) is None
    for beta_id in ("goal", "browser", "debug", "terminal"):
        definition = resolve_command(beta_id)
        assert definition is not None
        assert definition.available is False
        assert definition.instruction == ""


def test_list_commands_shape():
    payload = list_commands()
    assert [c["id"] for c in payload["commands"]] == [
        "explain", "compare", "find", "table", "compact", "sac", "plan",
    ]
    assert [c["id"] for c in payload["unavailable"]] == [
        "goal", "browser", "debug", "terminal",
    ]
    for entry in payload["commands"]:
        assert set(entry) == {"id", "label", "detail", "available", "mode", "applicable_modes"}
        assert entry["available"] is True
        assert entry["label"] and entry["detail"]
    for entry in payload["unavailable"]:
        assert set(entry) == {"id", "label", "detail", "available", "mode", "applicable_modes"}
        assert entry["available"] is False
        assert "beta" in entry["detail"].lower()
    by_id = {c["id"]: c for c in payload["commands"]}
    assert by_id["explain"]["applicable_modes"] == ["normal"]
    assert by_id["table"]["applicable_modes"] == ["normal", "chat"]
    assert by_id["sac"]["applicable_modes"] == []
    assert by_id["plan"]["applicable_modes"] == ["normal", "chat", "sac"]


# --------------------------------------------------------------------- DTO
def test_dto_command_pattern():
    req = ChatStreamRequest.model_validate({
        "session_id": str(uuid.uuid4()), "message": "hi", "command": "explain",
    })
    assert req.command == "explain"
    assert ChatStreamRequest.model_validate({
        "session_id": str(uuid.uuid4()), "message": "hi",
    }).command is None
    for bad in ("goal", "banana", "EXPLAIN"):
        with pytest.raises(ValidationError):
            ChatStreamRequest.model_validate({
                "session_id": str(uuid.uuid4()), "message": "hi", "command": bad,
            })


# --------------------------------------------------------- citation resolve
def test_resolve_citation_mode_order(monkeypatch):
    explain = resolve_command("explain")
    table = resolve_command("table")
    monkeypatch.setattr(
        "app.services.admin.runtime_config_service.get_runtime_str",
        lambda _key, _default="": settings.CITATION_MODE_DEFAULT,
    )
    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "off")
    # Explicit field beats the command suggestion.
    assert _resolve_citation_mode("off", explain) == "off"
    assert _resolve_citation_mode("verified", table) == "verified"
    # Command suggestion beats the settings default (definition or id).
    assert _resolve_citation_mode(None, explain) == "verified"
    assert _resolve_citation_mode(None, "explain") == "verified"
    # A command without a suggestion falls through to the default.
    assert _resolve_citation_mode(None, table) == "off"
    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "verified")
    assert _resolve_citation_mode(None, table) == "verified"
    assert _resolve_citation_mode(None, "banana") == "verified"


def test_resolve_turn_mode_command_plan_creates_plan_and_gates():
    resolved = resolve_turn_mode("normal", "plan", {})
    assert resolved["effective_mode"] == "plan"
    assert resolved["doc_existing"] is None
    assert resolved["plan_active"] is False
    assert scope_gate_applies(
        resolved["effective_mode"], resolved["doc_existing"], resolved["execution_content"]
    ) is True


def test_resolve_turn_mode_existing_doc_revision_via_command_is_not_gated():
    doc = {"revision": 1, "content": "old plan", "status": "draft"}
    resolved = resolve_turn_mode("normal", "plan", {"doc": doc, "active": False})
    assert resolved["effective_mode"] == "plan"
    assert resolved["doc_existing"] is doc
    assert scope_gate_applies(
        resolved["effective_mode"], resolved["doc_existing"], resolved["execution_content"]
    ) is False


def test_resolve_turn_mode_precedence_matrix():
    doc = {"revision": 1, "content": "approved body", "status": "approved"}
    pending = resolve_turn_mode(
        "chat", "plan", {"doc": doc, "active": False, "pending_execution": True}
    )
    assert pending["effective_mode"] == "normal"
    assert pending["execution_content"] == "approved body"
    assert pending["doc_existing"] is None
    assert scope_gate_applies("normal", None, "approved body") is False

    active = resolve_turn_mode("chat", None, {"doc": doc, "active": True})
    assert active["effective_mode"] == "plan"
    assert active["doc_existing"] is doc
    assert scope_gate_applies("plan", doc, None) is False

    assert resolve_turn_mode("chat", None, {})["effective_mode"] == "chat"
    assert scope_gate_applies("chat", None, None) is True
    assert resolve_turn_mode("normal", None, {})["effective_mode"] == "normal"
    assert scope_gate_applies("normal", None, None) is False
    assert resolve_turn_mode("sac", "plan", {})["effective_mode"] == "plan"
    assert resolve_turn_mode(None, None, {})["effective_mode"] is None


# ------------------------------------------------- pipeline: instruction
@pytest.mark.anyio
async def test_instruction_reaches_batch_and_money_repair(monkeypatch):
    def handler(*, facet, repairing):
        return CORRECT_MONEY_DRAFT if repairing else WRONG_MONEY_DRAFT

    gateway = _MoneyGateway(compose_handler=handler)
    update, recorded = await _run_money_pipeline(
        monkeypatch, gateway,
        extra_state={
            "citation_mode": "off",
            "command_instruction": INSTRUCTION,
        },
    )
    # Initial batch compose + exactly one money repair recompose.
    assert gateway.compose_calls == 2
    assert CORRECT_MONEY_DRAFT in update["final_answer"]
    # Every recorded compose_facet call carried the instruction...
    assert len(recorded) == 2
    assert all(args.get("instruction") == INSTRUCTION for args in recorded)
    # ...and the compose handler injected it into every system prompt.
    section = f"Yêu cầu định dạng từ lệnh người dùng: {INSTRUCTION}"
    assert len(gateway.systems) == 2
    assert all(section in system for system in gateway.systems)
    assert "Previous attempt failed verification" in gateway.systems[1]


@pytest.mark.anyio
async def test_instruction_reaches_unsupported_retry(monkeypatch):
    gateway = _MoneyGateway(
        compose_handler=lambda *, facet, repairing: CORRECT_MONEY_DRAFT,
        verify_script=[False, True],
    )
    update, recorded = await _run_money_pipeline(
        monkeypatch, gateway,
        extra_state={
            "citation_mode": "verified",
            "command_instruction": INSTRUCTION,
        },
    )
    # Batch compose + unsupported retry recompose, then supported.
    assert gateway.compose_calls == 2
    assert CORRECT_MONEY_DRAFT in update["final_answer"]
    assert len(recorded) == 2
    assert all(args.get("instruction") == INSTRUCTION for args in recorded)
    section = f"Yêu cầu định dạng từ lệnh người dùng: {INSTRUCTION}"
    assert all(section in system for system in gateway.systems)


@pytest.mark.anyio
async def test_no_command_instruction_no_section(monkeypatch):
    gateway = _MoneyGateway(
        compose_handler=lambda *, facet, repairing: CORRECT_MONEY_DRAFT,
    )
    _update, recorded = await _run_money_pipeline(
        monkeypatch, gateway, extra_state={"citation_mode": "off"},
    )
    assert gateway.compose_calls == 1
    assert all(
        "Yêu cầu định dạng từ lệnh người dùng" not in system
        for system in gateway.systems
    )
    assert recorded and all(args.get("instruction", "") == "" for args in recorded)


# ------------------------------------------------------ pipeline: exhaustive
@pytest.mark.anyio
async def test_find_exhaustive_overrides_zero_canary(monkeypatch):
    # Canary constant pinned at 0 (its shipped default): without the
    # command flag exhaustive loading never runs.
    monkeypatch.setattr(facet_pipeline_module, "EXHAUSTIVE_MAX_CHUNKS", 0)
    monkeypatch.setattr(
        "app.services.agent.tools.facet_pipeline.create_citation_evidence_service",
        lambda: _ExhaustiveCitationService(),
    )
    catalog, topk_hit, hidden_hit, doc2_id = _big_catalog()
    assert isinstance(catalog, _FakeCatalog)
    gateway = _CapturingGateway()
    registry = build_default_registry()
    catalog.install(registry)
    pipeline = FacetPipeline(registry)
    orig_context = pipeline._context

    def _ctx_with_fake(st, config, *, tracker, evidence_registry):
        ctx = orig_context(st, config, tracker=tracker, evidence_registry=evidence_registry)
        ctx.prepared_call_factory = lambda caller: (gateway, _FakePrepared())
        return ctx

    pipeline._context = _ctx_with_fake  # type: ignore[method-assign]
    run_id = uuid.uuid4()
    find = resolve_command("find")
    state = {
        "task_id": str(run_id), "run_id": str(run_id),
        "directive": EXHAUSTIVE_DIRECTIVE,
        "user_id": str(uuid.uuid4()), "project_id": str(_PROJECT_ID),
        "facets": [EXHAUSTIVE_FACET],
        "selected_evidence": [topk_hit],
        "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 1, "current_turn": 1,
        "evidence_reuse_approved": False, "history_evidence": [],
        "state_dir": "", "evidence_dir": "",
        "command_exhaustive": bool(find and find.exhaustive),
        "command_instruction": find.instruction if find else "",
    }
    update = await pipeline.run(state, config={"configurable": {}})
    assert catalog.list_calls == 1
    doc2_offsets = [off for doc, off, _lim in catalog.read_calls if doc == str(doc2_id)]
    assert doc2_offsets == [0, 20]
    assert HIDDEN_CONTENT in "\n".join(gateway.humans)
    assert update["exhaustive_evidence_chunks"] == 26
    selected_ids = [h["id"] for h in update["selected_evidence"]]
    assert hidden_hit["id"] in selected_ids
    assert f"{EXHAUSTIVE_FACET} answered" in update["final_answer"]


# ------------------------------------------------------- multi-command merge
def test_resolve_commands_registry_order_dedupe_and_skip_unavailable():
    defs = resolve_commands(["table", "find", "table", "goal", "bogus", None])
    # Registry order wins over client order; duplicates/unavailable drop.
    assert [d.id for d in defs] == ["find", "table"]
    assert merge_command_exhaustive(defs) is True
    joined = merge_command_instructions(defs)
    assert joined.index("Liệt kê mọi điều khoản") < joined.index("Trả lời chủ yếu dạng bảng")
    assert merge_command_citation_mode(defs) == "verified"


def test_resolve_commands_filters_by_mode():
    # Chat (Thường/free loop): verified commands and /sac drop, the
    # formatting-only /table and the mode-switching /plan stay.
    assert [d.id for d in resolve_commands(["explain", "find", "table", "plan", "sac"], "chat")] == ["table", "plan"]
    # Tài liệu (normal): verified commands run; /sac never resolves by slash.
    assert [d.id for d in resolve_commands(["explain", "table", "plan", "sac"], "normal")] == ["explain", "table", "plan"]
    # Already in Plan: QA instruction commands and /plan itself drop.
    assert [d.id for d in resolve_commands(["explain", "table", "plan"], "plan")] == []
    # Legacy callers without a mode keep unfiltered behaviour (incl. sac).
    assert [d.id for d in resolve_commands(["sac", "explain"])] == ["explain", "sac"]


def test_merge_citation_mode_strongest_wins():
    assert merge_command_citation_mode(resolve_commands(["table"])) is None
    assert merge_command_citation_mode(resolve_commands(["table", "explain"])) == "verified"
    assert merge_command_exhaustive(resolve_commands(["table", "compare"])) is False


def test_dto_commands_list_validation():
    base = {"session_id": uuid.uuid4(), "message": "hi"}
    ok = ChatStreamRequest(**base, commands=["find", "table"])
    assert ok.commands == ["find", "table"]
    with pytest.raises(ValidationError):
        ChatStreamRequest(**base, commands=["banana"])
    with pytest.raises(ValidationError):
        ChatStreamRequest(**base, commands=["find", "table", "compare", "explain"])


def test_resolve_citation_mode_with_command_list():
    defs = resolve_commands(["find", "table"])
    assert _resolve_citation_mode(None, defs) == "verified"
    # Explicit per-turn field still wins over every command suggestion.
    assert _resolve_citation_mode("off", defs) == "off"


# ---------------------------------------------------------------- endpoint
def test_commands_endpoint_handler_and_route():
    # Direct handler invocation (no TestClient/auth/DB): the handler
    # ignores the user and returns the registry payload verbatim.
    payload = list_chat_commands(current_user=SimpleNamespace(id=uuid.uuid4()))
    assert payload == list_commands()
    routes = {
        (route.path, frozenset(route.methods or ()))
        for route in chat_router.routes
    }
    assert ("/chat/commands", frozenset({"GET"})) in routes
