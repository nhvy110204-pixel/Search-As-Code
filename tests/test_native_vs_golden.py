"""Phase 3 contract tests: engine flag selection + native-vs-golden parity."""
from __future__ import annotations

import asyncio
import json
import re
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.settings import Settings, settings
from app.schemas.dto.chat import PreparedChatStream
from app.schemas.dto.source import EvidenceRecord
from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.chat.stream import ChatStreamService

SNAPSHOT_FILE = (
    Path(__file__).parent / "fixtures" / "sse" / "sac_success.json"
)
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


def _service(monkeypatch, tmp_path, project_id: uuid.UUID) -> ChatStreamService:
    mock_db = MagicMock()
    mock_session_factory = MagicMock()
    mock_db_session = MagicMock()
    mock_session_factory.return_value = mock_db_session
    mock_chat_session = MagicMock()
    mock_chat_session.project_id = project_id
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


class GoldenFakeHost:
    """Scripted host replaying the golden two-draft citation scenario."""

    def __init__(self, run_id: uuid.UUID):
        self.run_id = run_id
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
        answer = (
            "Unverified draft [2]"
            if self.finalizer_calls == 1
            else "Final response [1]"
        )
        return {"final_answer": answer}

    async def citation_validator(self, state, config=None):
        self.validator_calls += 1
        if self.validator_calls == 1:
            return {
                "unverified_claims": ["2"],
                "citation_retry_counter": 1,
                "final_answer": state.get("final_answer"),
            }
        return {
            "unverified_claims": None,
            "validated_evidence": [self.record],
            "final_answer": state.get("final_answer"),
        }

    async def memory_extractor(self, state, config=None):
        return {}


def _install_native_host(monkeypatch, service: ChatStreamService, host: GoldenFakeHost):
    def factory(bus, cancellation):
        return AgentLoopRunner(host=host, bus=bus, cancellation=cancellation)

    monkeypatch.setattr(
        "app.services.chat.stream._create_native_runner", factory
    )
    monkeypatch.setattr(settings, "AGENT_RUNTIME_ENGINE", "native")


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


@pytest.mark.anyio
async def test_native_engine_runs_end_to_end(monkeypatch, tmp_path):
    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)
    host = GoldenFakeHost(run_id)
    _install_native_host(monkeypatch, service, host)

    events = await _collect(service, prepared)

    types = [event["event"] for event in events]
    assert types[0] == "message.created"
    assert types[-1] == "message.done"
    assert "agent.plan" in types
    assert "agent.code" in types
    assert "agent.sandbox_output" in types
    done = json.loads(events[-1]["data"])
    assert done["content"] == "Final response [1]"
    assert done["citations"], "validated citation must be present"
    assert done["citations"][0]["evidence_index"] == 1
    service.outcome.mark_completed.assert_called_once()
    # Unverified first draft never reaches the client.
    assert "Unverified draft" not in "".join(e["data"] for e in events)


@pytest.mark.anyio
async def test_native_matches_golden_contract(monkeypatch, tmp_path):
    snapshot = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)
    host = GoldenFakeHost(run_id)
    _install_native_host(monkeypatch, service, host)

    events = await _collect(service, prepared)
    types = [event["event"] for event in events]

    # Mandatory ordering (the golden contract's core assertions).
    assert types[0] == "message.created"
    assert types[-1] == "message.done"
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    validated_index = max(
        index
        for index, event in enumerate(events)
        if event["event"] == "agent.validating_citations"
        and json.loads(event["data"]).get("status") == "completed"
    )
    delta_indexes = [i for i, t in enumerate(types) if t == "message.delta"]
    assert delta_indexes and min(delta_indexes) > validated_index

    # Event-type set: native may add nothing and must not drop golden types.
    assert set(types) == set(snapshot["event_types"])

    # Payload key contract per event type (union across occurrences).
    actual: dict[str, set[str]] = {}
    for event in events:
        payload = json.loads(event["data"])
        actual.setdefault(event["event"], set()).update(payload.keys())
    for event_type, expected in snapshot["payloads"].items():
        assert actual.get(event_type) == set(expected["keys"]), event_type

    done = json.loads(events[-1]["data"])
    assert done["content"] == snapshot["final_content"]
    assert _normalize(done["citations"]) == snapshot["final_citations"]


class HangingGoldenHost(GoldenFakeHost):
    async def reasoner(self, state, config=None):
        await asyncio.sleep(30)
        return {"_pending_code": "print('never')"}


@pytest.mark.anyio
async def test_native_cancel_settles_with_monotonic_ids(monkeypatch, tmp_path):
    """Phase 3 review fix: native settle event id follows the adapter counter."""
    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)
    host = HangingGoldenHost(run_id)
    _install_native_host(monkeypatch, service, host)
    # Disconnect detaches the run (no settle event is yielded to the gone
    # client); the grace watchdog settles it after the window expires.
    # Simulate the ASGI drop by cancelling the consuming task.
    monkeypatch.setattr(settings, "CHAT_STREAM_DISCONNECT_GRACE_SECONDS", 0.2)

    async def never_disconnected():
        return False

    events: list = []

    async def drive():
        async for event in service.stream_events(prepared, never_disconnected):
            events.append(event)

    drive_task = asyncio.create_task(drive())
    await asyncio.sleep(0.5)
    drive_task.cancel()
    try:
        await drive_task
    except asyncio.CancelledError:
        pass
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    for _ in range(30):
        if service.outcome.mark_disconnected.called:
            break
        await asyncio.sleep(0.1)
    service.outcome.mark_disconnected.assert_called_once()
    service.outcome.mark_completed.assert_not_called()
    # No unverified delta may leak on the cancel path.
    assert "message.delta" not in [e["event"] for e in events]


@pytest.mark.anyio
async def test_native_deadline_interrupts_hung_reasoner(monkeypatch, tmp_path):
    import time as _time

    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)
    host = HangingGoldenHost(run_id)
    _install_native_host(monkeypatch, service, host)
    monkeypatch.setattr(settings, "CHAT_STREAM_TOTAL_TIMEOUT_SECONDS", 0.05)

    started = _time.perf_counter()
    events = await _collect(service, prepared)
    assert _time.perf_counter() - started < 3.0
    service.outcome.mark_failed.assert_called_once()
    assert service.outcome.mark_failed.call_args.args[2] == "stream_timeout"
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert '"stream_timeout"' in "".join(e["data"] for e in events)


@pytest.mark.anyio
async def test_native_llm_error_turn1_maps_to_recoverable_fallback(
    monkeypatch, tmp_path
):
    from app.core.llm.types import LLMError, LLMFailureCode

    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)

    class FailingHost(GoldenFakeHost):
        async def reasoner(self, state, config=None):
            raise LLMError(LLMFailureCode.RATE_LIMITED, "429")

    host = FailingHost(run_id)
    _install_native_host(monkeypatch, service, host)

    async def fake_fallback_events(**kwargs):
        yield {"id": "50", "event": "message.done", "data": "{}"}

    async def fake_stream_events(**kwargs):
        return fake_fallback_events()

    service.direct_rag_fallback.stream_events = fake_stream_events

    events = await _collect(service, prepared)

    # Recoverable mapping engaged the direct-RAG fallback instead of a
    # terminal agent_failure settlement.
    assert any(event["id"] == "50" for event in events)
    service.outcome.mark_failed.assert_not_called()
    service.outcome.mark_completed.assert_not_called()


@pytest.mark.anyio
async def test_native_is_the_default_engine(monkeypatch, tmp_path):
    """Phase 4: the declared default is native and the native runner runs
    even if a stale env value still names the removed legacy engine."""
    assert Settings.model_fields["AGENT_RUNTIME_ENGINE"].default == "native"
    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)
    host = GoldenFakeHost(run_id)
    _install_native_host(monkeypatch, service, host)
    # A stale env value naming the removed engine must not switch engines.
    monkeypatch.setattr(settings, "AGENT_RUNTIME_ENGINE", "langgraph")

    events = await _collect(service, prepared)

    assert events[-1]["event"] == "message.done"
    service.outcome.mark_completed.assert_called_once()
