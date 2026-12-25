"""API-level SSE stream test through ChatStreamService on the native loop.

Phase 4: the legacy graph engine was removed; this test drives the same
scripted scenario (first draft fails citation validation, retry passes)
through a native step host and asserts the public SSE contract the
frontend consumes.
"""
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.schemas.dto.chat import PreparedChatStream
from app.schemas.dto.source import EvidenceRecord
from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.chat.stream import ChatStreamService


class MockRedis:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def exists(self, key):
        return 1 if key in self.store else 0

    def setex(self, key, ttl, value):
        self.store[key] = value
        return 1

    def delete(self, key):
        if key in self.store:
            del self.store[key]
            return 1
        return 0

    def zrem(self, *_args):
        return 1


class ScriptedHost:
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
        self.planner_state = None

    def _hit(self):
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
        self.planner_state = dict(state)
        return {}

    async def reasoner(self, state, config=None):
        return {"_pending_code": "print('Code')"}

    async def executor(self, state, config=None):
        return {
            "turns": [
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
                }
            ],
            "turn_summaries": [{"turn": 1, "action": "run", "outcome": "ok"}],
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
        draft = (
            "Invalid draft [2]"
            if self.finalizer_calls == 1
            else "Final response [1]"
        )
        return {"final_answer": draft}

    async def citation_validator(self, state, config=None):
        self.validator_calls += 1
        if self.validator_calls == 1:
            return {
                "unverified_claims": ["2"],
                "citation_retry_counter": 1,
                "citation_overall_status": "UNSUPPORTED",
                "final_answer": state.get("final_answer"),
            }
        return {
            "unverified_claims": None,
            "citation_overall_status": "SUPPORTED",
            "validated_evidence": [self.record],
            "final_answer": state.get("final_answer"),
        }

    async def memory_extractor(self, state, config=None):
        return {}


@pytest.mark.anyio
async def test_stream_sac_events_success(monkeypatch, tmp_path):
    run_id = uuid.uuid4()
    host = ScriptedHost()

    def factory(bus, cancellation):
        return AgentLoopRunner(host=host, bus=bus, cancellation=cancellation)

    monkeypatch.setattr("app.services.chat.stream._create_native_runner", factory)
    monkeypatch.setattr(
        "app.services.core.redis_service.redis_cache_service.redis",
        MockRedis(),
    )

    prepared = PreparedChatStream(
        run_id=run_id,
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        messages=[
            {"role": "system", "content": "provider instructions"},
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer [1]"},
            {"role": "user", "content": "Query"},
        ],
        conversation_history=[
            {"role": "user", "content": "Earlier question", "citations": []},
            {"role": "assistant", "content": "Earlier answer [1]", "citations": []},
        ],
    )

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
    monkeypatch.setattr(
        "app.services.chat.stream.tempfile.gettempdir", lambda: str(tmp_path)
    )
    service.outcome = MagicMock()

    async def is_disconnected():
        return False

    events = []
    async for event in service.stream_events(prepared, is_disconnected):
        events.append(event)

    event_names = [e["event"] for e in events]
    assert "message.created" in event_names
    assert "agent.plan" in event_names
    assert "agent.code" in event_names
    assert "agent.code.delta" not in event_names
    assert all("Invalid draft [2]" not in event["data"] for event in events)
    assert "agent.sandbox_output" in event_names
    assert "message.delta" in event_names
    assert "message.done" in event_names

    # The loop's initial state carries the prepared directive/history.
    assert host.planner_state["directive"] == "Query"
    assert host.planner_state["conversation_history"] == prepared.conversation_history

    plan_event = [e for e in events if e["event"] == "agent.plan" and "completed" in e["data"]][0]
    plan_data = json.loads(plan_event["data"])
    assert "plan" not in plan_data
    assert "Planning to search." not in plan_event["data"]
    assert "duration_ms" in plan_data

    code_event = [e for e in events if e["event"] == "agent.code" and "completed" in e["data"]][0]
    code_data = json.loads(code_event["data"])
    assert code_data["code"] == "print('Code')"

    output_event = [e for e in events if e["event"] == "agent.sandbox_output"][0]
    output_data = json.loads(output_event["data"])
    assert output_data["stdout"] == "Output"

    done_event = [e for e in events if e["event"] == "message.done"][0]
    done_data = json.loads(done_event["data"])
    assert done_data["content"] == "Final response [1]"
    assert "sac_final_state_load" in done_data["stage_timings_ms"]
    assert "sac_answer_repair" in done_data["stage_timings_ms"]
    assert "sac_citation_validation" in done_data["stage_timings_ms"]
    assert "sac_response_persistence" in done_data["stage_timings_ms"]
    assert "message.reset" not in event_names

    validated_idx = max(
        i
        for i, event in enumerate(events)
        if event["event"] == "agent.validating_citations"
        and json.loads(event["data"]).get("status") == "completed"
    )
    answer_deltas = [
        json.loads(event["data"])["content"]
        for event in events[validated_idx + 1:]
        if event["event"] == "message.delta"
    ]
    assert "".join(answer_deltas) == "Final response [1]"

    retrieval_events = [e for e in events if e["event"] == "agent.retrieval"]
    # A preview chip is emitted first, then replaced by the validated event.
    validated_retrieval = [
        e for e in retrieval_events if not json.loads(e["data"]).get("preview")
    ]
    assert len(validated_retrieval) == 1
    retrieval_event = json.loads(validated_retrieval[0]["data"])
    assert retrieval_event["page_number"] == 1
    assert retrieval_event["evidence_index"] == 1
    assert retrieval_event["preview_url"].startswith("/api/v1/source-preview/")
    assert retrieval_event["document_id"] == str(host.document_id)
    assert retrieval_event["chunk_id"] == str(host.chunk_id)
    assert retrieval_event["source_digest"] == "b" * 64
    assert retrieval_event["title"] == "document.pdf"
    assert "[redacted]" in retrieval_event["snippet"]
    assert not {
        "file_path",
        "storage_path",
        "file_content",
        "embedding",
        "vector",
        "cache_path",
    } & retrieval_event.keys()
    assert done_data["citations"] == [retrieval_event]
    assert [int(event["id"]) for event in events] == sorted(
        int(event["id"]) for event in events
    )


async def _run_cache_scenario(monkeypatch, tmp_path, *, query_hash="cache-hash-1"):
    host = ScriptedHost()
    executor = host.executor

    async def executor_with_usage(state, config=None):
        result = await executor(state, config)
        return {
            **result,
            "total_tokens": 12,
            "token_usage": {"input_tokens": 10, "output_tokens": 2},
        }

    host.executor = executor_with_usage
    monkeypatch.setattr(
        "app.services.chat.stream.record_task_usage_async",
        AsyncMock(return_value=False),
    )
    monkeypatch.setattr(
        "app.services.chat.stream.record_platform_daily_usage_async",
        AsyncMock(return_value=False),
    )

    def factory(bus, cancellation):
        return AgentLoopRunner(host=host, bus=bus, cancellation=cancellation)

    monkeypatch.setattr("app.services.chat.stream._create_native_runner", factory)
    monkeypatch.setattr(
        "app.services.core.redis_service.redis_cache_service.redis",
        MockRedis(),
    )

    prepared = PreparedChatStream(
        run_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        messages=[
            {"role": "system", "content": "provider instructions"},
            {"role": "user", "content": "Query"},
        ],
        conversation_history=[],
        query_hash=query_hash,
        # Only a verified turn may enter the cache (Slice F).
        citation_mode="verified",
    )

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
    monkeypatch.setattr(
        "app.services.chat.stream.tempfile.gettempdir", lambda: str(tmp_path)
    )
    service.outcome = MagicMock()

    async def is_disconnected():
        return False

    events = [
        event async for event in service.stream_events(prepared, is_disconnected)
    ]
    return events, service


@pytest.mark.anyio
async def test_native_enqueues_semantic_cache_and_keeps_lock(monkeypatch, tmp_path):
    """A validated native answer is persisted in Redis before completion;
    vector indexing remains asynchronous and the cache lock is released."""
    release_lock = AsyncMock()
    with patch(
        "app.services.chat.stream.semantic_cache.save_sync",
        return_value=True,
    ) as save_sync, patch(
        "app.services.chat.stream.save_semantic_cache.delay"
    ) as delay, patch(
        "app.services.chat.stream.semantic_cache.release_lock_async", release_lock
    ):
        events, service = await _run_cache_scenario(monkeypatch, tmp_path)

    assert events[-1]["event"] == "message.done"
    service.outcome.mark_completed.assert_called_once()
    save_sync.assert_called_once()
    assert save_sync.call_args.kwargs["prompt_tokens"] == 12
    assert save_sync.call_args.kwargs["completion_tokens"] == 0
    assert save_sync.call_args.kwargs["index_vector"] is False
    delay.assert_called_once()
    args = delay.call_args.args
    assert args[0] == "Query"
    assert args[1] == "Final response [1]"
    assert args[2] == 12
    assert args[3] == 0
    assert args[4] == "cache-hash-1"
    assert args[7] and args[7][0]["evidence_index"] == 1
    release_lock.assert_not_called()


@pytest.mark.anyio
async def test_native_semantic_cache_enqueue_failure_does_not_fail_stream(
    monkeypatch, tmp_path
):
    """Broker down on enqueue: the answered stream still completes."""
    with patch(
        "app.services.chat.stream.semantic_cache.save_sync",
        return_value=True,
    ), patch(
        "app.services.chat.stream.save_semantic_cache.delay",
        side_effect=RuntimeError("broker unavailable"),
    ):
        events, service = await _run_cache_scenario(monkeypatch, tmp_path)

    assert events[-1]["event"] == "message.done"
    done = json.loads(events[-1]["data"])
    assert done["content"] == "Final response [1]"
    service.outcome.mark_completed.assert_called_once()
    service.outcome.mark_failed.assert_not_called()
