"""agent_tool_calls audit writer: start/settle lifecycle + fail-safe bounding."""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import delete, select

from app.core.database import SessionLocal
from app.models.agent_tool_call import AgentToolCall
from app.services.agent.tool_call_audit import ToolCallAuditService, _bound_summary


@pytest.fixture
def db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.mark.anyio
async def test_record_start_and_settle(db_session):
    batch_id = uuid.uuid4()
    try:
        call_id = await ToolCallAuditService.record_start(
            tool_name="retrieval.fanout",
            tool_mode="pipeline",
            batch_id=batch_id,
            call_index=2,
            args_summary={"query": "x" * 5000, "nested": {"k": "v" * 1000}},
            attempt=1,
        )
        assert call_id is not None

        row = db_session.get(AgentToolCall, call_id)
        assert row is not None
        assert row.status == "started"
        assert row.tool_name == "retrieval.fanout"
        assert row.batch_id == batch_id
        assert row.call_index == 2
        # Summaries are bounded by the writer.
        assert len(row.args_summary["query"]) == 300
        assert len(row.args_summary["nested"]["k"]) == 300

        ok = await ToolCallAuditService.settle(
            call_id,
            status="completed",
            duration_ms=1234,
            result_summary={"hits": 3},
            input_tokens=100,
            output_tokens=50,
            attempt=2,
        )
        assert ok is True
        db_session.refresh(row)
        assert row.status == "completed"
        assert row.duration_ms == 1234
        assert row.result_summary == {"hits": 3}
        assert row.input_tokens == 100
        assert row.output_tokens == 50
        assert row.attempt == 2
    finally:
        db_session.execute(delete(AgentToolCall).where(AgentToolCall.batch_id == batch_id))
        db_session.commit()


@pytest.mark.anyio
async def test_settle_missing_and_bad_user_are_fail_safe(db_session):
    assert await ToolCallAuditService.settle(uuid.uuid4(), status="failed") is False
    assert await ToolCallAuditService.settle(None, status="failed") is False
    # FK violation (bogus user) must be swallowed, never raise into the caller.
    call_id = await ToolCallAuditService.record_start(
        tool_name="document.outline",
        user_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
    )
    assert call_id is None


def test_bound_summary_truncates_deep_and_wide_payloads():
    payload = {"items": list(range(50)), "deep": {"a": {"b": {"c": {"d": "x"}}}}}
    bounded = _bound_summary(payload)
    assert len(bounded["items"]) == 10
    assert bounded["deep"]["a"]["b"]["c"] == "..."
