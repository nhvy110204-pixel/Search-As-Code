import pytest
import uuid
import json
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock
from app.schemas.dto.chat import PreparedChatStream
from app.services.chat.stream import ChatStreamService
from app.models.chat_session import ChatSession
from app.services.chat.stream_state import stream_state_manager

class MockRedis:
    def __init__(self):
        self.store = {}
    def get(self, key):
        return self.store.get(key)
    def exists(self, key):
        return 1 if key in self.store else 0
    def delete(self, key):
        if key in self.store:
            del self.store[key]
            return 1
        return 0

@pytest.mark.anyio
@patch("app.services.core.redis_service.redis_cache_service.redis", new_callable=MockRedis)
@patch("app.graph.graphs.agent_graph.agent_graph.aget_state", new_callable=AsyncMock)
@patch("app.graph.graphs.agent_graph.agent_graph.astream_events")
async def test_stream_sac_events_success(mock_astream_events, mock_aget_state, mock_redis, tmp_path, monkeypatch):
    # Setup mock events
    async def mock_events_generator(*args, **kwargs):
        # 1. Planner starts and ends
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "planner"},
            "data": {}
        }
        from langchain_core.messages import AIMessage
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "planner"},
            "data": {"output": {"messages": [AIMessage(content="Planning to search.")]}}
        }
        # 2. Reasoner starts and ends with code
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "reasoner"},
            "data": {}
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "reasoner"},
            "data": {"chunk": "Internal reasoning before the script"},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "reasoner"},
            "data": {"output": {"_pending_code": "print('Code')"}}
        }
        # 3. Executor starts and ends
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "executor"},
            "data": {}
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "executor"},
            "data": {"output": {"turns": [{"stdout": "Output", "stderr": "", "returncode": 0}]}}
        }
        # 4. Unverified drafts stay buffered and are discarded on validation failure.
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {}
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"chunk": "Invalid draft [2]"}
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"output": {"final_answer": "Invalid draft [2]"}}
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "citation_validator"},
            "data": {"output": {"unverified_claims": ["2"], "citation_retry_counter": 1}}
        }
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {}
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"chunk": "Final "}
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"chunk": "response "}
        }
        yield {
            "event": "on_llm_stream",
            "metadata": {"langgraph_node": "finalizer"},
            "data": {"chunk": "[1]"}
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "citation_validator"},
            "data": {"output": {"unverified_claims": None, "final_answer": "Final response [1]"}}
        }
    
    mock_astream_events.side_effect = mock_events_generator
    
    # Setup mock final state
    run_id = uuid.uuid4()
    document_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    state_dir = tmp_path / "sac_states" / str(run_id)
    state_dir.mkdir(parents=True)
    (state_dir / "final_results.json").write_text(
        json.dumps(
            {
                "evidence": [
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
                ]
            }
        ),
        encoding="utf-8",
    )
    from app.schemas.dto.source import EvidenceRecord

    mock_state_obj = MagicMock()
    mock_state_obj.values = {
        "final_answer": "Final response [1]",
        "total_tokens": 150,
        "current_turn": 1,
        "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 1,
        "selected_evidence": json.loads(
            (state_dir / "final_results.json").read_text(encoding="utf-8")
        )["evidence"],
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
                preview_url=f"/api/v1/source-preview/documents/{document_id}/pages/0?source_digest={'b' * 64}",
            )
        ],
    }
    mock_aget_state.return_value = mock_state_obj

    # Prepare input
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

    # Mock DB Session & ChatSession project lookup
    mock_db = MagicMock()
    mock_session_factory = MagicMock()
    mock_db_session = MagicMock()
    mock_session_factory.return_value = mock_db_session
    
    mock_chat_session = MagicMock()
    mock_chat_session.project_id = uuid.uuid4()
    # ChatSessionRepository.get() resolves through db.execute(...).scalars().first()
    mock_db_session.execute.return_value.scalars.return_value.first.return_value = mock_chat_session
    mock_db_session.query().filter().first.return_value = mock_chat_session

    # Initialize service
    service = ChatStreamService(db=mock_db, session_factory=mock_session_factory)
    monkeypatch.setattr("app.services.chat.stream.tempfile.gettempdir", lambda: str(tmp_path))
    
    # Mock outcome tracker methods so it does not write to real database
    service.outcome = MagicMock()

    async def is_disconnected():
        return False

    # Collect SSE events
    events = []
    async for event in service.stream_events(prepared, is_disconnected):
        events.append(event)

    # Assert event names
    event_names = [e["event"] for e in events]
    assert "message.created" in event_names
    assert "agent.plan" in event_names
    assert "agent.code" in event_names
    assert "agent.code.delta" not in event_names
    assert all(
        "Internal reasoning before the script" not in event["data"]
        and "Invalid draft [2]" not in event["data"]
        for event in events
    )
    assert "agent.sandbox_output" in event_names
    assert "message.delta" in event_names
    assert "message.done" in event_names
    graph_initial_state = mock_astream_events.call_args.args[0]
    assert graph_initial_state["directive"] == "Query"
    assert graph_initial_state["conversation_history"] == prepared.conversation_history

    # Check contents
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
    assert answer_deltas == ["Final ", "response ", "[1]"]
    assert "".join(answer_deltas) == "Final response [1]"
    retrieval_events = [e for e in events if e["event"] == "agent.retrieval"]
    assert len(retrieval_events) == 1
    retrieval_event = json.loads(retrieval_events[0]["data"])
    assert retrieval_event["page_number"] == 1
    assert retrieval_event["evidence_index"] == 1
    assert retrieval_event["preview_url"].startswith("/api/v1/source-preview/")
    assert retrieval_event["document_id"] == str(document_id)
    assert retrieval_event["chunk_id"] == str(chunk_id)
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
    assert [int(event["id"]) for event in events] == sorted(int(event["id"]) for event in events)
