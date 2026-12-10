"""Phase 2b contract tests: TelemetryRecorder DB writes + sanitization."""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest

from app.services.agent.runtime.telemetry import SpanRecord, TelemetryRecorder


class FakeSession:
    def __init__(self):
        self.added = []
        self.committed = 0
        self.closed = 0

    def add(self, row):
        self.added.append(row)

    def commit(self):
        self.committed += 1

    def get(self, _model, _pk):
        return None

    def close(self):
        self.closed += 1


@pytest.mark.anyio
async def test_start_trace_and_span_persist_sanitized_rows():
    session = FakeSession()
    recorder = TelemetryRecorder(
        session_factory=lambda: session, enabled=True
    )
    user_id = uuid.uuid4()
    trace_id = await recorder.start_trace(
        user_id=user_id,
        name="sac_run",
        input={"prompt": "hello sk-supersecret99 world"},
    )
    await recorder.record_span(
        trace_id,
        SpanRecord(
            name="planner",
            span_type="agent",
            input={"api_key": "sk-supersecret99"},
            output={"ok": True},
            duration_ms=12,
        ),
    )

    assert session.committed == 2
    trace_row, span_row = session.added
    assert trace_row.user_id == user_id
    assert trace_row.name == "sac_run"
    assert "sk-supersecret99" not in str(trace_row.input)
    assert span_row.name == "planner"
    assert span_row.trace_id == trace_id
    assert span_row.duration_ms == 12
    assert session.closed == 2  # one session per run_db_task, always closed


@pytest.mark.anyio
async def test_disabled_recorder_is_a_noop():
    session = MagicMock()
    recorder = TelemetryRecorder(session_factory=lambda: session, enabled=False)
    trace_id = await recorder.start_trace(user_id=uuid.uuid4())
    await recorder.record_span(trace_id, SpanRecord(name="x"))
    await recorder.finish_trace(trace_id, output={"done": True})
    session.add.assert_not_called()


@pytest.mark.anyio
async def test_record_timing_spans_creates_one_span_per_stage():
    session = FakeSession()
    recorder = TelemetryRecorder(session_factory=lambda: session, enabled=True)
    trace_id = uuid.uuid4()
    await recorder.record_timing_spans(
        trace_id, {"planner": 10.5, "executor": 42.0}
    )
    assert [row.name for row in session.added] == ["planner", "executor"]
    assert session.added[1].duration_ms == 42


@pytest.mark.anyio
async def test_finish_trace_updates_existing_row():
    from types import SimpleNamespace

    row = SimpleNamespace(trace_metadata={"k": "v"}, output=None)
    session = FakeSession()
    session.get = lambda _model, _pk: row
    recorder = TelemetryRecorder(session_factory=lambda: session, enabled=True)
    await recorder.finish_trace(uuid.uuid4(), output={"answer": "done"}, status="success")
    assert session.committed == 1
    assert row.output == {"answer": "done"}
    assert row.trace_metadata["status"] == "success"


@pytest.mark.anyio
async def test_schedule_variants_never_raise_and_persist():
    session = FakeSession()
    recorder = TelemetryRecorder(session_factory=lambda: session, enabled=True)
    user_id = uuid.uuid4()
    import asyncio

    trace_id = recorder.schedule_start_trace(user_id=user_id, name="sac_run")
    recorder.schedule_span(trace_id, SpanRecord(name="reasoner"))
    from app.services.agent.runtime.telemetry import _PENDING_TELEMETRY_TASKS

    for _ in range(100):
        if not _PENDING_TELEMETRY_TASKS:
            break
        await asyncio.sleep(0.01)
    assert session.committed >= 2
