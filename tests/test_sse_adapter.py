"""Phase 3 contract tests: SACEventAdapter mirrors the golden SSE payloads."""
from __future__ import annotations

import json

from app.services.agent.runtime.sse_adapter import SACEventAdapter
from app.services.agent.runtime.stream_bus import AgentEvent


class FakeStreamer:
    def _create_event(self, event_id, name, payload):
        return {"id": str(event_id), "event": name, "data": json.dumps(payload)}


def _adapter() -> SACEventAdapter:
    return SACEventAdapter(FakeStreamer(), "msg-1", first_event_id=7)


def _event(seq: int, event_type: str, payload: dict) -> AgentEvent:
    return AgentEvent(seq=seq, run_id="run-1", type=event_type, payload=payload)


def test_agent_plan_payload_shape_matches_golden_keys():
    adapter = _adapter()
    started = adapter.adapt(_event(1, "agent.plan", {"status": "started"}))[0]
    completed = adapter.adapt(
        _event(2, "agent.plan", {"status": "completed", "content": "plan", "duration_ms": 3})
    )[0]
    assert started["event"] == "agent.plan"
    assert set(json.loads(started["data"])) == {"message_id", "status"}
    assert set(json.loads(completed["data"])) == {
        "message_id",
        "status",
        "content",
        "duration_ms",
    }
    assert (started["id"], completed["id"]) == ("7", "8")


def test_agent_code_and_sandbox_output_shapes():
    adapter = _adapter()
    code = adapter.adapt(
        _event(1, "agent.code", {"status": "completed", "code": "print(1)", "duration_ms": 5})
    )[0]
    output = adapter.adapt(
        _event(
            2,
            "agent.sandbox_output",
            {"stdout": "1\n", "stderr": "", "exit_code": 0, "duration_ms": 9},
        )
    )[0]
    assert set(json.loads(code["data"])) == {"message_id", "status", "code", "duration_ms"}
    assert set(json.loads(output["data"])) == {
        "message_id",
        "stdout",
        "stderr",
        "exit_code",
        "duration_ms",
    }


def test_sandbox_output_is_secret_scrubbed():
    adapter = _adapter()
    [event] = adapter.adapt(
        _event(
            1,
            "agent.sandbox_output",
            {"stdout": "key sk-supersecret123456", "stderr": "", "exit_code": 0},
        )
    )
    assert "sk-supersecret123456" not in event["data"]
    assert "[redacted]" in event["data"]


def test_retrieval_payload_is_passed_through_without_message_id():
    adapter = _adapter()
    citation = {
        "id": "cit-aaa",
        "evidence_id": "cit-aaa",
        "evidence_index": 5,
        "document_id": "doc-1",
        "chunk_id": "chunk-1",
        "page_number": 2,
        "crop": None,
        "preview_url": "/preview",
        "source_digest": "d" * 64,
        "title": "policy.pdf",
        "file_name": "policy.pdf",
        "snippet": "text",
        "asset_type": "text",
        "image_refs": [],
        "score": 0.9,
    }
    [event] = adapter.adapt(_event(1, "agent.retrieval", citation))
    payload = json.loads(event["data"])
    # Verbatim: no injected message_id, original evidence_index preserved.
    assert payload == citation
    assert payload["evidence_index"] == 5


def test_delta_and_done_shapes_and_internal_events():
    adapter = _adapter()
    assert adapter.adapt(_event(1, "run.completed", {"status": "completed"})) == []
    [delta] = adapter.adapt(_event(2, "message.delta", {"content": "Answer [1]"}))
    assert set(json.loads(delta["data"])) == {"message_id", "content"}
    [done] = adapter.adapt(
        _event(
            3,
            "message.done",
            {
                "content": "Answer [1]",
                "citations": [],
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
                "duration_ms": 10,
                "tps": 1.5,
                "produced_files": [],
                "is_fallback": False,
                "execution_mode": "sac",
                "stage_timings_ms": {},
            },
        )
    )
    assert set(json.loads(done["data"])) == {
        "message_id",
        "content",
        "citations",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "duration_ms",
        "tps",
        "produced_files",
        "is_fallback",
        "execution_mode",
        "stage_timings_ms",
    }


def test_validating_completed_marks_citation_validated():
    adapter = _adapter()
    adapter.adapt(_event(1, "agent.validating_citations", {"status": "started"}))
    assert adapter.citation_validated is False
    adapter.adapt(_event(2, "agent.validating_citations", {"status": "completed"}))
    assert adapter.citation_validated is True
