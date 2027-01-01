"""Slice F: citation by command (`citation_mode` off|verified).

Off mode must skip every LLM ``citation.verify_facet`` call in the facet
pipeline (initial verify and repair rounds) while the deterministic
checkers (here: the money-premise checker, QL1 sample from
test_band_consistency) still repair exactly once. Verified mode and the
missing-key legacy path keep calling the verifier as before. The legacy
synthesis loop gets the same treatment: off runs the finalizer once and
never calls ``citation_validator``.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config.settings import settings
from app.schemas.dto.chat import ChatStreamRequest
from app.schemas.dto.source import EvidenceRecord
from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.agent.runtime.state import AgentRunState, RunIdentity
from app.services.agent.runtime.stream_bus import StreamBus
from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools.facet_pipeline import FacetPipeline
from app.services.chat.stream import _resolve_citation_mode
from app.shared.enums import CitationValidationStatus

MISSING = object()

# ------------------------------------------------------------ money fixtures
# Same QL1 sample as tests/test_band_consistency.py.
SALARY_DIRECTIVE = (
    "Một nhân viên thuộc ngạch B, thâm niên công tác 6 năm, xếp loại KPI "
    "tháng này là loại A. Hãy tính: (1) lương cơ bản tháng này? "
    "(2) tiền thưởng KPI tháng này? (3) tổng thu nhập tháng này?"
)
SALARY_EVIDENCE = (
    "Ngạch B (chuyên viên): 20.000.000 đồng/tháng. Nhân viên có thâm niên "
    "từ đủ 5 năm trở lên được cộng hệ số thâm niên 10% vào lương cơ bản. "
    "Loại A: thưởng 150% lương cơ bản của tháng."
)
WRONG_MONEY_DRAFT = (
    "(1) Lương cơ bản tháng này của nhân viên là 20.000.000 đồng, đã gồm "
    "hệ số thâm niên 10% ([1]). (2) Tiền thưởng KPI tháng này là 150% lương "
    "cơ bản, tức là 150% x 20.000.000 = 30.000.000 đồng ([1]). "
    "(3) Tổng thu nhập tháng này là 20.000.000 + 30.000.000 = 50.000.000 đồng ([1])."
)
CORRECT_MONEY_DRAFT = (
    "(1) Lương cơ bản là 22.000.000 đồng (20.000.000 + 10% hệ số thâm niên) [1]. "
    "(2) Tiền thưởng KPI là 33.000.000 đồng (150% x 22.000.000) [1]. "
    "(3) Tổng thu nhập là 55.000.000 đồng [1]."
)
SALARY_FACET = (
    "lương cơ bản, tiền thưởng KPI và tổng thu nhập của nhân viên "
    "ngạch B thâm niên 6 năm xếp loại A"
)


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
    monkeypatch.setattr("app.services.agent.tools.registry.ToolCallAuditService", _AuditFake)


class _FakePrepared:
    provider = "fake"
    model = "fake-model"


class _FakeGateway:
    """Plan returns a fixed payload; compose is scripted; verify is counted."""

    def __init__(self, *, plan_payload, compose_handler):
        self.plan_payload = plan_payload
        self.compose_handler = compose_handler
        self.compose_facets: list[str] = []
        self.compose_repairing: list[bool] = []
        self.compose_calls = 0
        self.verify_gateway_calls = 0
        self.verify_tool_calls = 0

    async def complete(self, prepared, messages, **kwargs):
        system = str(getattr(messages[0], "content", ""))
        if "Split the user's question" in system:
            return SimpleNamespace(content=json.dumps(self.plan_payload, ensure_ascii=False))
        if system.startswith("You verify one answer segment"):
            self.verify_gateway_calls += 1
        return SimpleNamespace(content='{"supported": true, "reason": "ok"}')

    async def stream(self, prepared, messages):
        system = str(getattr(messages[0], "content", ""))
        human = str(getattr(messages[1], "content", ""))
        self.compose_calls += 1
        repairing = "Previous attempt failed verification" in system
        self.compose_repairing.append(repairing)
        facet_line = next((ln for ln in human.splitlines() if ln.startswith("Facet to answer:")), "")
        facet = facet_line.split(":", 1)[-1].strip()
        self.compose_facets.append(facet)
        yield SimpleNamespace(
            delta_text=self.compose_handler(facet=facet, repairing=repairing),
            delta_reasoning="",
            tool_calls=(),
        )


_FAKE_CONTENTS: dict[str, str] = {}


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
        contents = {r.evidence_id: _FAKE_CONTENTS.get(str(r.chunk_id), "content") for r in records}
        return {r.evidence_id: CitationValidationStatus.SUPPORTED for r in records}, contents


def _evidence_hit(content, chunk_marker):
    chunk_id = uuid.uuid4()
    _FAKE_CONTENTS[str(chunk_id)] = content
    return {
        "id": str(chunk_id), "title": "policy.pdf", "content": content, "score": 0.9,
        "metadata": {
            "document_id": str(uuid.uuid4()), "chunk_id": str(chunk_id),
            "source_digest": chunk_marker * 64, "page_index": 0, "page_number": 1,
            "parser_signature": "test-parser", "crop": None,
            "project_id": "ignored-by-fake",
        },
    }


async def _run_pipeline(monkeypatch, gateway, hits, directive, *, citation_mode=MISSING):
    monkeypatch.setattr(
        "app.services.agent.tools.facet_pipeline.create_citation_evidence_service",
        lambda: _FakeCitationService(),
    )
    registry = build_default_registry()
    orig_execute = registry.execute

    def _counting_execute(name, *args, **kwargs):
        if name == "citation.verify_facet":
            gateway.verify_tool_calls += 1
        return orig_execute(name, *args, **kwargs)

    registry.execute = _counting_execute  # type: ignore[method-assign]
    pipeline = FacetPipeline(registry)
    orig_context = pipeline._context

    def _ctx_with_fake(st, config, *, tracker, evidence_registry):
        ctx = orig_context(st, config, tracker=tracker, evidence_registry=evidence_registry)
        ctx.prepared_call_factory = lambda caller: (gateway, _FakePrepared())
        return ctx

    pipeline._context = _ctx_with_fake  # type: ignore[method-assign]
    run_id = uuid.uuid4()
    state = {
        "task_id": str(run_id), "run_id": str(run_id),
        "directive": directive,
        "user_id": str(uuid.uuid4()), "project_id": str(uuid.uuid4()),
        "selected_evidence": hits,
        "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 1, "current_turn": 1,
        "evidence_reuse_approved": False, "history_evidence": [],
        "state_dir": "", "evidence_dir": "",
    }
    if citation_mode is not MISSING:
        state["citation_mode"] = citation_mode
    return await pipeline.run(state, config={"configurable": {}})


def _salary_gateway(handler):
    return _FakeGateway(plan_payload={"facets": [SALARY_FACET]}, compose_handler=handler)


def _salary_hit():
    return _evidence_hit(SALARY_EVIDENCE + " lương cơ bản ngạch B thâm niên thưởng KPI", "a")


# ----------------------------------------------------------- pipeline: off
@pytest.mark.anyio
async def test_off_mode_correct_draft_passes_without_any_verify(monkeypatch):
    gateway = _salary_gateway(lambda *, facet, repairing: CORRECT_MONEY_DRAFT)
    update = await _run_pipeline(
        monkeypatch, gateway, [_salary_hit()], directive=SALARY_DIRECTIVE,
        citation_mode="off",
    )
    assert gateway.verify_tool_calls == 0
    assert gateway.verify_gateway_calls == 0
    assert gateway.compose_calls == 1
    assert CORRECT_MONEY_DRAFT in update["final_answer"]
    assert "[1]" in update["final_answer"]
    assert not update.get("numeric_consistency_warnings")


@pytest.mark.anyio
async def test_off_mode_money_checker_still_repairs_once_without_verify(monkeypatch):
    def handler(*, facet, repairing):
        return CORRECT_MONEY_DRAFT if repairing else WRONG_MONEY_DRAFT

    gateway = _salary_gateway(handler)
    update = await _run_pipeline(
        monkeypatch, gateway, [_salary_hit()], directive=SALARY_DIRECTIVE,
        citation_mode="off",
    )
    # No LLM verify anywhere, yet the pure-code money checker recomposed
    # exactly once with its violation as feedback.
    assert gateway.verify_tool_calls == 0
    assert gateway.verify_gateway_calls == 0
    assert gateway.compose_calls == 2
    assert gateway.compose_repairing == [False, True]
    assert CORRECT_MONEY_DRAFT in update["final_answer"]
    assert "50.000.000" not in update["final_answer"]
    assert not update.get("numeric_consistency_warnings")


# ------------------------------------------------------ pipeline: verified
@pytest.mark.anyio
async def test_verified_mode_still_calls_verify(monkeypatch):
    gateway = _salary_gateway(lambda *, facet, repairing: CORRECT_MONEY_DRAFT)
    update = await _run_pipeline(
        monkeypatch, gateway, [_salary_hit()], directive=SALARY_DIRECTIVE,
        citation_mode="verified",
    )
    assert gateway.verify_tool_calls == 1
    assert gateway.verify_gateway_calls == 1
    assert gateway.compose_calls == 1
    assert CORRECT_MONEY_DRAFT in update["final_answer"]


@pytest.mark.anyio
async def test_missing_citation_mode_key_keeps_legacy_verify(monkeypatch):
    gateway = _salary_gateway(lambda *, facet, repairing: CORRECT_MONEY_DRAFT)
    update = await _run_pipeline(
        monkeypatch, gateway, [_salary_hit()], directive=SALARY_DIRECTIVE,
    )
    assert gateway.verify_tool_calls == 1
    assert gateway.verify_gateway_calls == 1
    assert gateway.compose_calls == 1
    assert CORRECT_MONEY_DRAFT in update["final_answer"]


# --------------------------------------------------- resolution + DTO shape
def test_resolve_citation_mode_payload_then_settings_default(monkeypatch):
    monkeypatch.setattr(
        "app.services.admin.runtime_config_service.get_runtime_str",
        lambda _key, _default="": settings.CITATION_MODE_DEFAULT,
    )
    assert _resolve_citation_mode("verified") == "verified"
    assert _resolve_citation_mode("off") == "off"
    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "verified")
    assert _resolve_citation_mode(None) == "verified"
    assert _resolve_citation_mode("off") == "off"
    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "off")
    assert _resolve_citation_mode(None) == "off"
    # Soft validation: a strange setting value counts as "off".
    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "banana")
    assert _resolve_citation_mode(None) == "off"


def test_backend_does_not_parse_cite_prefix_from_message_text(monkeypatch):
    monkeypatch.setattr(
        "app.services.admin.runtime_config_service.get_runtime_str",
        lambda _key, _default="": settings.CITATION_MODE_DEFAULT,
    )
    # Point 1 of the /cite design: the backend only ever reads the
    # structured field. A "/cite" prefix left in the message text (the
    # frontend is responsible for stripping it) must not change the mode.
    req = ChatStreamRequest(
        session_id=uuid.uuid4(), message="/cite hãy giải thích quy chế nghỉ phép",
    )
    assert req.citation_mode is None
    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "off")
    assert _resolve_citation_mode(req.citation_mode) == "off"
    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "verified")
    assert _resolve_citation_mode(req.citation_mode) == "verified"


def test_chat_stream_request_citation_mode_pattern():
    req = ChatStreamRequest(
        session_id=uuid.uuid4(), message="hi", citation_mode="verified",
    )
    assert req.citation_mode == "verified"
    assert ChatStreamRequest(
        session_id=uuid.uuid4(), message="hi",
    ).citation_mode is None
    with pytest.raises(ValidationError):
        ChatStreamRequest(
            session_id=uuid.uuid4(), message="hi", citation_mode="banana",
        )


# ------------------------------------------- legacy loop: citation_validator
def _loop_record() -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id="cit-" + "a" * 24,
        evidence_index=1,
        document_id=uuid.uuid4(),
        chunk_id=uuid.uuid4(),
        source_digest="b" * 64,
        page_index=0, page_number=1,
        parser_signature="test-parser",
        preview_url="/preview",
    )


def _loop_hit(record: EvidenceRecord) -> dict:
    return {
        "id": record.evidence_id,
        "title": "policy.pdf",
        "content": "validated content",
        "score": 0.9,
        "metadata": {
            "document_id": str(record.document_id),
            "chunk_id": str(record.chunk_id),
            "source_digest": record.source_digest,
            "page_index": record.page_index,
            "page_number": record.page_number,
            "crop": None,
            "parser_signature": record.parser_signature,
        },
    }


class _LoopHost:
    """Minimal host: only the two synthesis steps the legacy loop drives."""

    def __init__(self, record: EvidenceRecord):
        self.record = record
        self.calls: dict[str, int] = {}

    async def finalizer(self, state, config=None):
        self.calls["finalizer"] = self.calls.get("finalizer", 0) + 1
        return {"final_answer": "Final answer [1]", "evidence": [self.record]}

    async def citation_validator(self, state, config=None):
        self.calls["citation_validator"] = self.calls.get("citation_validator", 0) + 1
        return {
            "unverified_claims": None,
            "validated_evidence": [self.record],
            "final_answer": state.get("final_answer"),
        }


def _loop_run_state(record: EvidenceRecord, *, citation_mode=MISSING) -> AgentRunState:
    run_id = uuid.uuid4()
    identity = RunIdentity(
        run_id=run_id,
        task_id=run_id,
        user_id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        response_language="en",
        directive="What does the policy say about leave?",
    )
    values = {
        "task_id": str(run_id),
        "directive": identity.directive,
        "user_id": str(identity.user_id),
        "project_id": str(identity.project_id),
        "messages": [],
        "conversation_history": [],
        "history_evidence": [],
        "history_reuse_approved": False,
        "turns": [],
        "current_turn": 1,
        "selected_evidence": [_loop_hit(record)],
        "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 1,
        "evidence_reuse_approved": False,
        "state_dir": "",
        "evidence_dir": "",
        "final_answer": None,
        "evidence": [],
        "evidence_issues": [],
        "validated_evidence": [],
        "citation_validation_results": [],
        "unverified_claims": None,
        "citation_retry_counter": 0,
        "is_complete": False,
        "stop_reason": None,
    }
    if citation_mode is not MISSING:
        values["citation_mode"] = citation_mode
    return AgentRunState.from_initial_values(identity, values)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("mode", "expected_validator_calls"),
    [("off", 0), ("verified", 1), (MISSING, 1)],
)
async def test_legacy_synthesis_skips_validator_only_when_off(mode, expected_validator_calls):
    record = _loop_record()
    host = _LoopHost(record)
    run_state = _loop_run_state(record, citation_mode=mode)
    runner = AgentLoopRunner(
        host=host, bus=StreamBus(run_id=str(run_state.identity.run_id)),
    )
    await runner._synthesis_loop(run_state, {"configurable": {}})

    assert host.calls.get("finalizer") == 1
    assert host.calls.get("citation_validator", 0) == expected_validator_calls
    # Marker and source panel survive in every mode.
    assert run_state.synthesis.validated_final_answer == "Final answer [1]"
    assert run_state.synthesis.validated_evidence == [record]
    assert len(run_state.synthesis.citations) == 1
