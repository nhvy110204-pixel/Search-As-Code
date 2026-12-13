"""Phase 4 parity tests: native loop contract vs the golden SSE fixture.

Pre-cleanup (Phase 4 gate), this file ran the same scripted scenario
through BOTH engines — the native ``AgentLoopRunner`` and the legacy graph
engine behind ``AGENT_RUNTIME_ENGINE`` — and compared them by public
contract (event-type set, mandatory ordering, payload keys, delta-after-
validation invariant, whitespace-normalized final content, normalized
citations, and the outcome-handler DB-state boundary). Both engines
passed identically, which authorized the cleanup that removed the legacy
engine.

Post-cleanup, this file locks the surviving native engine against the
golden fixture (``tests/fixtures/sse/sac_success.json``, whose event types,
final content and citations are unchanged; the only regeneration delta is
that ``agent.validating_citations`` now also emits ``started`` — which the
real legacy graph emitted too, but its golden mock omitted — and the final
answer arrives as one delta instead of three chunks) and against the
outcome-handler boundary that writes ChatStreamRun/ChatMessage/SACTask
terminal state. Timestamps, durations, ids and absolute token counts are
never compared.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.schemas.dto.chat import PreparedChatStream
from app.schemas.dto.source import EvidenceRecord
from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.chat.stream import ChatStreamService

SNAPSHOT_FILE = Path(__file__).parent / "fixtures" / "sse" / "sac_success.json"
_UUID_PATTERN = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_EVIDENCE_ID_PATTERN = re.compile(r"cit-[0-9a-f]{24}")


class MockRedis:
    def __init__(self):
        self.store: dict[str, str] = {}

    def get(self, key):
        return self.store.get(key)

    def exists(self, key):
        return 1 if key in self.store else 0

    def setex(self, key, ttl, value):
        self.store[key] = value
        return True

    def delete(self, key):
        return self.store.pop(key, None)

    def zrem(self, *_args):
        return 1


def _service(monkeypatch, tmp_path) -> ChatStreamService:
    mock_db = MagicMock()
    mock_session_factory = MagicMock()
    mock_db_session = MagicMock()
    mock_session_factory.return_value = mock_db_session
    mock_chat_session = MagicMock()
    mock_chat_session.project_id = uuid.uuid4()
    mock_db_session.execute.return_value.scalars.return_value.first.return_value = (
        mock_chat_session
    )
    mock_db_session.query().filter().first.return_value = mock_chat_session
    service = ChatStreamService(db=mock_db, session_factory=mock_session_factory)
    service.outcome = MagicMock()
    monkeypatch.setattr(
        "app.services.chat.stream.tempfile.gettempdir", lambda: str(tmp_path)
    )
    monkeypatch.setattr(
        "app.services.core.redis_service.redis_cache_service.redis",
        MockRedis(),
    )
    # Native-engine contract tests: keep fact questions off the simple-RAG path.
    monkeypatch.setattr(
        "app.services.chat.stream.should_use_simple_rag",
        lambda *_args, **_kwargs: False,
    )
    return service


def _prepared(run_id: uuid.UUID) -> PreparedChatStream:
    return PreparedChatStream(
        run_id=run_id,
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        messages=[
            {"role": "system", "content": "provider instructions"},
            {"role": "user", "content": "What does the policy say about leave?"},
        ],
        conversation_history=[],
        sac_task_id=run_id,
    )


async def _collect(service, prepared):
    async def is_disconnected():
        return False

    return [event async for event in service.stream_events(prepared, is_disconnected)]


def _normalize(value):
    if isinstance(value, dict):
        return {key: _normalize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, str):
        value = _EVIDENCE_ID_PATTERN.sub("<evidence_id>", value)
        return _UUID_PATTERN.sub("<uuid>", value)
    return value


def _normalize_text(text: str) -> str:
    return " ".join((text or "").split())


def _payload_key_unions(events) -> dict[str, set[str]]:
    unions: dict[str, set[str]] = {}
    for event in events:
        payload = json.loads(event["data"])
        unions.setdefault(event["event"], set()).update(payload.keys())
    return unions


class ParityFakeHost:
    """Scripted native host replaying the golden two-draft scenario."""

    def __init__(self):
        self.document_id = uuid.uuid4()
        self.chunk_id = uuid.uuid4()
        self.record = EvidenceRecord(
            evidence_id="cit-" + "a" * 24,
            evidence_index=1,
            document_id=self.document_id,
            chunk_id=self.chunk_id,
            source_digest="b" * 64,
            page_index=0,
            page_number=1,
            parser_signature="phase8-test-parser",
            preview_url=(
                f"/api/v1/source-preview/documents/{self.document_id}/pages/0"
                f"?source_digest={'b' * 64}"
            ),
        )
        self.finalizer_calls = 0
        self.validator_calls = 0
        self.always_fail_validation = False

    def _hit(self) -> dict:
        return {
            "title": r"C:\private\document.pdf",
            "content": "Validated source text sk-abcdefghijklmnop",
            "score": 0.9,
            "file_path": r"C:\private\document.pdf",
            "metadata": {
                "storage_path": r"C:\private\document.pdf",
                "document_id": str(self.document_id),
                "chunk_id": str(self.chunk_id),
                "source_digest": "b" * 64,
                "page_index": 0,
                "crop": None,
                "parser_signature": "phase8-test-parser",
            },
        }

    async def planner(self, state, config=None):
        return {}

    async def reasoner(self, state, config=None):
        return {"_pending_code": "print('Code')"}

    async def executor(self, state, config=None):
        return {
            "turns": [
                *(state.get("turns") or []),
                {
                    "turn_number": 1,
                    "generated_code": "print('Code')",
                    "stdout": "Output",
                    "stderr": "",
                    "returncode": 0,
                    "sdk_calls": 0,
                    "state_files": [],
                    "action_summary": "run",
                    "outcome_summary": "ok",
                },
            ],
            "turn_summaries": [
                *(state.get("turn_summaries") or []),
                {"turn": 1, "action": "run", "outcome": "ok"},
            ],
            "current_turn": 1,
            "execution_status": "completed",
            "selected_evidence": [self._hit()],
            "selected_evidence_run_id": str(state.get("task_id")),
            "selected_evidence_turn": 1,
            "retrieval_artifact_status": "loaded",
            "state_files": [],
        }

    async def execution_validator(self, state, config=None):
        return {}

    async def observer(self, state, config=None):
        return {"is_complete": True, "stop_reason": "completed"}

    async def finalizer(self, state, config=None):
        self.finalizer_calls += 1
        if self.always_fail_validation:
            return {"final_answer": "Draft with bad citation [9]"}
        answer = (
            "Unverified draft [2]"
            if self.finalizer_calls == 1
            else "Final response [1]"
        )
        return {"final_answer": answer}

    async def citation_validator(self, state, config=None):
        self.validator_calls += 1
        if self.always_fail_validation or self.validator_calls == 1:
            return {
                "unverified_claims": ["9"] if self.always_fail_validation else ["2"],
                "citation_retry_counter": self.validator_calls,
                "final_answer": state.get("final_answer"),
            }
        return {
            "unverified_claims": None,
            "validated_evidence": [self.record],
            "final_answer": state.get("final_answer"),
        }

    async def memory_extractor(self, state, config=None):
        return {}


def _install_host(monkeypatch, host: ParityFakeHost):
    def factory(bus, cancellation):
        return AgentLoopRunner(host=host, bus=bus, cancellation=cancellation)

    monkeypatch.setattr("app.services.chat.stream._create_native_runner", factory)


@pytest.mark.anyio
async def test_parity_success_scenario_matches_golden_fixture(monkeypatch, tmp_path):
    snapshot = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
    service = _service(monkeypatch, tmp_path)
    _install_host(monkeypatch, ParityFakeHost())

    events = await _collect(service, _prepared(uuid.uuid4()))

    types = [event["event"] for event in events]
    assert types[0] == "message.created"
    assert types[-1] == "message.done"
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)

    validated = [
        index
        for index, event in enumerate(events)
        if event["event"] == "agent.validating_citations"
        and json.loads(event["data"]).get("status") == "completed"
    ]
    assert validated
    deltas = [i for i, name in enumerate(types) if name == "message.delta"]
    assert deltas and min(deltas) > max(validated)
    assert "".join(
        json.loads(event["data"])["content"]
        for event in events
        if event["event"] == "message.delta"
    ) == "Final response [1]"

    serialized = json.dumps([json.loads(event["data"]) for event in events])
    assert "Unverified draft" not in serialized

    # Contract comparison against the golden fixture (no byte comparison).
    assert set(types) == set(snapshot["event_types"])
    unions = _payload_key_unions(events)
    for event_type, expected in snapshot["payloads"].items():
        assert unions.get(event_type) == set(expected["keys"]), event_type

    done = json.loads(events[-1]["data"])
    assert _normalize_text(done["content"]) == _normalize_text(snapshot["final_content"])
    assert _normalize(done["citations"]) == snapshot["final_citations"]

    # DB-state boundary: exactly one completion settlement carrying the
    # same content + validated evidence the fixture froze.
    service.outcome.mark_completed.assert_called_once()
    service.outcome.mark_failed.assert_not_called()
    service.outcome.mark_disconnected.assert_not_called()
    call = service.outcome.mark_completed.call_args
    assert _normalize_text(call.args[1]) == _normalize_text(snapshot["final_content"])
    evidence = call.kwargs.get("citation_evidence")
    if evidence is None and len(call.args) > 6:
        evidence = call.args[6]
    serialized_evidence = [
        _normalize(record.model_dump(mode="json") if hasattr(record, "model_dump") else record)
        for record in (evidence or [])
    ]
    assert len(serialized_evidence) == 1
    assert serialized_evidence[0]["evidence_index"] == 1


@pytest.mark.anyio
async def test_parity_citation_failure_never_leaks_unverified_draft(
    monkeypatch, tmp_path
):
    """Validation always fails: orphan suppression replaces the answer with
    a safe refusal; the bad draft text never reaches the client."""
    service = _service(monkeypatch, tmp_path)
    host = ParityFakeHost()
    host.always_fail_validation = True
    _install_host(monkeypatch, host)

    events = await _collect(service, _prepared(uuid.uuid4()))

    types = [e["event"] for e in events]
    serialized = json.dumps([json.loads(e["data"]) for e in events])
    assert "Draft with bad citation" not in serialized
    assert types[-1] == "message.done"
    done = json.loads(events[-1]["data"])
    assert done["citations"] == []
    streamed = "".join(
        json.loads(e["data"])["content"]
        for e in events
        if e["event"] == "message.delta"
    )
    assert streamed == done["content"]
    assert "could not verify" in done["content"]
    service.outcome.mark_completed.assert_called_once()
    service.outcome.mark_failed.assert_not_called()
