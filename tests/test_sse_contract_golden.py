"""Golden SSE contract test for the public chat streaming API.

This test locks the public SSE transcript so that later refactors (notably the
Phase 4 removal of LangGraph) cannot silently change the client contract.

Snapshot rules (deliberately narrow):
* Timestamps, durations, run/message/document identifiers, and absolute token
  counts are normalized away before comparison.
* Only the *set* of event types and the mandatory ordering are snapshotted.
  Optional event ordering is asserted separately as an invariant, not frozen
  into the snapshot.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.schemas.dto.chat import PreparedChatStream
from app.schemas.dto.source import EvidenceRecord
from app.services.chat.stream import ChatStreamService

SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "sse"
SNAPSHOT_FILE = SNAPSHOT_DIR / "sac_success.json"
# Set UPDATE_SSE_SNAPSHOT=1 to regenerate the committed reference transcript.
UPDATE_SNAPSHOT = os.environ.get("UPDATE_SSE_SNAPSHOT") == "1"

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

    def delete(self, key):
        return self.store.pop(key, None)

    def setex(self, key, ttl, value):
        self.store[key] = value
        return True


def _normalize(value):
    """Replace volatile identifiers with stable placeholders."""
    if isinstance(value, dict):
        return {key: _normalize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, str):
        value = _EVIDENCE_ID_PATTERN.sub("<evidence_id>", value)
        value = _UUID_PATTERN.sub("<uuid>", value)
    return value


# Payload fields whose *values* are volatile. The key itself stays in the
# snapshot because its presence is part of the public contract.
_VOLATILE_VALUE_KEYS = {
    "duration_ms",
    "tps",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
}


def _normalized_payload(event: dict) -> dict:
    payload = json.loads(event["data"])
    normalized = _normalize(payload)
    result = {}
    for key, value in normalized.items():
        if key in _VOLATILE_VALUE_KEYS:
            result[key] = "<volatile>"
        elif key == "stage_timings_ms" and isinstance(value, dict):
            # Keep the stage names (contract shape) but drop the measurements.
            result[key] = {stage: "<volatile>" for stage in sorted(value)}
        else:
            result[key] = value
    return result


def _payload_contract(payloads: dict[str, list[dict]]) -> dict:
    """Reduce per-event payloads to a stable, comparable contract.

    * ``keys`` is the union of payload keys across every occurrence of the
      event type, so a new lifecycle variant (started/completed) is visible.
    * ``values`` keeps only the fields whose value is identical in every
      occurrence, which pins the public constants without freezing volatile
      measurements.
    """
    contract: dict[str, dict] = {}
    for event_type, entries in payloads.items():
        union_keys = sorted({key for entry in entries for key in entry})
        stable_values = {}
        for key in union_keys:
            values = [entry[key] for entry in entries if key in entry]
            if not values:
                continue
            first = values[0]
            if all(value == first for value in values):
                stable_values[key] = first
        contract[event_type] = {
            "keys": union_keys,
            "values": stable_values,
        }
    return contract


def _event_types(events: list[dict]) -> list[str]:
    return [event["event"] for event in events]


def _build_service(tmp_path, monkeypatch, project_id: uuid.UUID) -> ChatStreamService:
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
    return service


async def _collect(service: ChatStreamService, prepared: PreparedChatStream):
    async def is_disconnected():
        return False

    events = []
    async for event in service.stream_events(prepared, is_disconnected):
        events.append(event)
    return events


def _prepared(run_id: uuid.UUID, *, messages=None) -> PreparedChatStream:
    return PreparedChatStream(
        run_id=run_id,
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        messages=messages
        or [
            {"role": "system", "content": "provider instructions"},
            {"role": "user", "content": "What does the policy say about leave?"},
        ],
        conversation_history=[],
    )


def _success_graph_events():
    """LangGraph lifecycle events for a successful, citation-validated run."""
    from langchain_core.messages import AIMessage

    async def generator(*args, **kwargs):
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "planner"},
            "data": {},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "planner"},
            "data": {"output": {"messages": [AIMessage(content="Planning to search.")]}},
        }
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "reasoner"},
            "data": {},
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "reasoner"},
            "data": {"chunk": "Internal reasoning that must not leak"},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "reasoner"},
            "data": {"output": {"_pending_code": "print('Code')"}},
        }
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "executor"},
            "data": {},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "executor"},
            "data": {"output": {"turns": [{"stdout": "Output", "stderr": "", "returncode": 0}]}},
        }
        # First draft fails citation validation and is discarded.
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {},
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"chunk": "Unverified draft [2]"},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"output": {"final_answer": "Unverified draft [2]"}},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "citation_validator"},
            "data": {"output": {"unverified_claims": ["2"], "citation_retry_counter": 1}},
        }
        # Second draft passes citation validation.
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {},
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"chunk": "Final "},
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"chunk": "response "},
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"chunk": "[1]"},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"output": {"final_answer": "Final response [1]"}},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "citation_validator"},
            "data": {"output": {"unverified_claims": None, "final_answer": "Final response [1]"}},
        }

    return generator


def _final_state(run_id: uuid.UUID, document_id: uuid.UUID, chunk_id: uuid.UUID):
    state = MagicMock()
    state.values = {
        "final_answer": "Final response [1]",
        "total_tokens": 150,
        "current_turn": 1,
        "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 1,
        "selected_evidence": [
            {
                "title": r"C:\private\document.pdf",
                "content": "Validated source text sk-abcdefghijklmnop",
                "score": 0.9,
                "file_path": r"C:\private\document.pdf",
                "metadata": {
                    "storage_path": r"C:\private\document.pdf",
                    "document_id": str(document_id),
                    "chunk_id": str(chunk_id),
                    "source_digest": "b" * 64,
                    "page_index": 0,
                    "crop": None,
                    "parser_signature": "phase8-test-parser",
                },
            }
        ],
        "evidence_reuse_approved": False,
        "validated_evidence": [
            EvidenceRecord(
                evidence_id="cit-" + "a" * 24,
                evidence_index=1,
                document_id=document_id,
                chunk_id=chunk_id,
                source_digest="b" * 64,
                page_index=0,
                page_number=1,
                parser_signature="phase8-test-parser",
                preview_url=(
                    f"/api/v1/source-preview/documents/{document_id}/pages/0"
                    f"?source_digest={'b' * 64}"
                ),
            )
        ],
    }
    return state


@pytest.mark.anyio
async def test_sse_contract_matches_golden_snapshot(tmp_path, monkeypatch):
    run_id = uuid.uuid4()
    document_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    project_id = uuid.uuid4()

    service = _build_service(tmp_path, monkeypatch, project_id)
    prepared = _prepared(run_id)

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=_success_graph_events(),
    ), patch(
        "app.graph.graphs.agent_graph.agent_graph.aget_state",
        new=AsyncMock(return_value=_final_state(run_id, document_id, chunk_id)),
    ):
        events = await _collect(service, prepared)

    assert events, "the stream must emit at least one event"

    # --- Mandatory ordering invariants -------------------------------------
    event_types = _event_types(events)
    assert event_types[0] == "message.created"
    created_index = event_types.index("message.created")
    agent_indexes = [
        index for index, name in enumerate(event_types) if name.startswith("agent.")
    ]
    assert agent_indexes, "the transcript must contain agent.* progress events"
    assert min(agent_indexes) > created_index

    # message.done must be the final event (or the stream must end in error).
    terminal = event_types[-1]
    assert terminal in {"message.done", "error"}, (
        f"the stream must terminate with message.done or error, got {terminal!r}"
    )
    if "message.done" in event_types:
        assert event_types.index("message.done") == len(event_types) - 1

    # Event ids must be strictly increasing.
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)

    # --- Golden snapshot ---------------------------------------------------
    actual_payloads: dict[str, list[dict]] = {}
    for event in events:
        actual_payloads.setdefault(event["event"], []).append(
            _normalized_payload(event)
        )
    done_event = [event for event in events if event["event"] == "message.done"]
    assert done_event, "a successful run must emit message.done"
    done_payload = json.loads(done_event[0]["data"])

    if UPDATE_SNAPSHOT:
        snapshot = {
            "event_types": sorted({event["event"] for event in events}),
            "payloads": _payload_contract(actual_payloads),
            "final_content": done_payload["content"],
            "final_citations": _normalize(done_payload["citations"]),
        }
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        SNAPSHOT_FILE.write_text(
            json.dumps(snapshot, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return

    snapshot = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
    assert set(event_types) == set(snapshot["event_types"]), (
        "the set of public SSE event types changed"
    )

    actual_contract = _payload_contract(actual_payloads)
    for event_type, expected in snapshot["payloads"].items():
        produced = actual_contract.get(event_type)
        assert produced is not None, f"expected at least one {event_type} event"
        assert produced["keys"] == expected["keys"], (
            f"payload keys for {event_type} changed: "
            f"{produced['keys']} != {expected['keys']}"
        )
        for key, expected_value in expected["values"].items():
            assert produced["values"].get(key) == expected_value, (
                f"payload value for {event_type}.{key} changed"
            )

    assert done_payload["content"] == snapshot["final_content"]
    assert _normalize(done_payload["citations"]) == snapshot["final_citations"]

    # No unverified draft or private reasoning may reach the client.
    for event in events:
        assert "Unverified draft [2]" not in event["data"]
        assert "Internal reasoning that must not leak" not in event["data"]


@pytest.mark.anyio
async def test_no_message_delta_before_citation_validation_passes(tmp_path, monkeypatch):
    run_id = uuid.uuid4()
    document_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    project_id = uuid.uuid4()

    service = _build_service(tmp_path, monkeypatch, project_id)
    prepared = _prepared(run_id)

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=_success_graph_events(),
    ), patch(
        "app.graph.graphs.agent_graph.agent_graph.aget_state",
        new=AsyncMock(return_value=_final_state(run_id, document_id, chunk_id)),
    ):
        events = await _collect(service, prepared)

    event_types = _event_types(events)
    validated_index = max(
        index
        for index, event in enumerate(events)
        if event["event"] == "agent.validating_citations"
        and json.loads(event["data"]).get("status") == "completed"
    )
    delta_indexes = [
        index for index, name in enumerate(event_types) if name == "message.delta"
    ]
    assert delta_indexes, "a successful run must emit message.delta events"
    assert min(delta_indexes) > validated_index, (
        "message.delta must never be emitted before citation validation passes"
    )

    deltas = [
        json.loads(event["data"])["content"]
        for event in events
        if event["event"] == "message.delta"
    ]
    assert "".join(deltas) == "Final response [1]"


@pytest.mark.anyio
async def test_citation_failure_once_emits_no_delta_and_ends_in_error(
    tmp_path, monkeypatch
):
    """One citation failure retries the finalizer; the failed draft never streams."""
    from langchain_core.messages import AIMessage

    async def generator(*args, **kwargs):
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "planner"},
            "data": {},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "planner"},
            "data": {"output": {"messages": [AIMessage(content="Planning.")]}},
        }
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "reasoner"},
            "data": {},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "reasoner"},
            "data": {"output": {"_pending_code": "print('Code')"}},
        }
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "executor"},
            "data": {},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "executor"},
            "data": {"output": {"turns": [{"stdout": "Output", "stderr": "", "returncode": 0}]}},
        }
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {},
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"chunk": "Draft with bad citation [9]"},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"output": {"final_answer": "Draft with bad citation [9]"}},
        }
        # Citation validation fails and the graph stops without a validated answer.
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "citation_validator"},
            "data": {"output": {"unverified_claims": ["9"], "citation_retry_counter": 1}},
        }

    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, project_id)
    prepared = _prepared(run_id)

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=generator,
    ), patch(
        "app.graph.graphs.agent_graph.agent_graph.aget_state",
        new=AsyncMock(return_value=_final_state(run_id, uuid.uuid4(), uuid.uuid4())),
    ):
        events = await _collect(service, prepared)

    event_types = _event_types(events)
    assert "message.delta" not in event_types, (
        "an unvalidated draft must never be streamed to the client"
    )
    assert event_types[-1] == "error"
    assert "Draft with bad citation [9]" not in json.dumps(
        [json.loads(event["data"]) for event in events]
    )
    service.outcome.mark_failed.assert_called_once()


@pytest.mark.anyio
async def test_citation_failure_twice_yields_safe_refusal_or_partial_answer(
    tmp_path, monkeypatch
):
    """After two citation failures the client gets a safe, non-leaking answer."""
    from langchain_core.messages import AIMessage

    async def generator(*args, **kwargs):
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "planner"},
            "data": {},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "planner"},
            "data": {"output": {"messages": [AIMessage(content="Planning.")]}},
        }
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "reasoner"},
            "data": {},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "reasoner"},
            "data": {"output": {"_pending_code": "print('Code')"}},
        }
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "executor"},
            "data": {},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "executor"},
            "data": {"output": {"turns": [{"stdout": "Output", "stderr": "", "returncode": 0}]}},
        }
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {},
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"chunk": "Unsupported claim [7]"},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"output": {"final_answer": "Unsupported claim [7]"}},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "citation_validator"},
            "data": {"output": {"unverified_claims": ["7"], "citation_retry_counter": 2}},
        }

    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, project_id)
    prepared = _prepared(run_id)

    state = MagicMock()
    state.values = {
        "final_answer": (
            "Chưa thể đưa ra câu trả lời đã kiểm chứng vì các nhận định không gắn được "
            "với trích dẫn phù hợp trong tài liệu."
        ),
        "total_tokens": 90,
        "current_turn": 1,
        "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 1,
        "selected_evidence": [],
        "evidence_reuse_approved": False,
        "validated_evidence": [],
    }

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=generator,
    ), patch(
        "app.graph.graphs.agent_graph.agent_graph.aget_state",
        new=AsyncMock(return_value=state),
    ):
        events = await _collect(service, prepared)

    event_types = _event_types(events)
    serialized = json.dumps([json.loads(event["data"]) for event in events])

    # The unsafe claim never reaches the client.
    assert "Unsupported claim [7]" not in serialized

    if event_types[-1] == "error":
        # A hard failure is acceptable as long as it is a safe terminal error.
        error_payload = json.loads(events[-1]["data"])
        assert error_payload["code"] in {"agent_failure", "budget_exceeded"}
        assert "message.delta" not in event_types
    else:
        assert event_types[-1] == "message.done"
        done_payload = json.loads(events[-1]["data"])
        assert done_payload["content"]
        assert done_payload["citations"] == []
        # Any streamed delta must be part of the safe final answer.
        streamed = "".join(
            json.loads(event["data"])["content"]
            for event in events
            if event["event"] == "message.delta"
        )
        assert streamed == done_payload["content"]
