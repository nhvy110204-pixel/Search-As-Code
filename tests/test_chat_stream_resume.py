"""Resume-after-disconnect for chat streams (pump + cursor replay).

The public stream entry pumps the inner generator into a buffered
attachment in a background task; when the SSE client drops, the producer
keeps running and a reconnect with the same client_request_id reattaches
by event cursor, replaying buffered events the client missed.
"""

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.schemas.dto.chat import ChatStreamRequest
from app.services.chat.stream import ChatStreamService
from app.services.chat.stream_registry import StreamAttachment, get_stream_registry
from app.shared.enums import ChatStreamStatus


def _service() -> ChatStreamService:
    service = ChatStreamService(db=MagicMock(), session_factory=MagicMock())
    service.outcome = MagicMock()
    return service


@pytest.mark.anyio
async def test_resume_replays_missed_events_and_finishes():
    service = _service()
    run_id = uuid.uuid4()
    assistant_id = uuid.uuid4()
    create = service.streamer._create_event
    events_buffer = [
        create(2, "agent.plan", {"message_id": str(assistant_id), "status": "started"}),
        create(3, "agent.plan", {"message_id": str(assistant_id), "status": "completed"}),
        create(4, "message.delta", {"message_id": str(assistant_id), "content": "Hello "}),
        create(
            5,
            "message.done",
            {
                "message_id": str(assistant_id),
                "content": "Hello world",
                "citations": [],
                "prompt_tokens": 42,
                "completion_tokens": 0,
            },
        ),
    ]

    attachment = StreamAttachment(
        run_id=str(run_id),
        assistant_message_id=str(assistant_id),
        user_id=str(uuid.uuid4()),
        client_request_id="req-resume-1",
        events=list(events_buffer),
        base_id=2,
    )
    attachment.finished.set()

    events = [
        event async for event in service._consume_attachment(attachment, 2)
    ]

    ids = [int(event["id"]) for event in events]
    assert ids == [3, 4, 5]
    delta_text = "".join(
        json.loads(event["data"])["content"]
        for event in events
        if event["event"] == "message.delta"
    )
    assert delta_text == "Hello "
    assert events[-1]["event"] == "message.done"
    assert json.loads(events[-1]["data"])["content"] == "Hello world"


@pytest.mark.anyio
async def test_prepare_stream_resumes_streaming_run_in_registry():
    service = _service()
    user_id = uuid.uuid4()
    run_id = uuid.uuid4()
    attachment = StreamAttachment(
        run_id=str(run_id),
        assistant_message_id=str(uuid.uuid4()),
        user_id=str(user_id),
        client_request_id="req-resume-2",
    )
    running = SimpleNamespace(
        id=run_id,
        status=ChatStreamStatus.STREAMING,
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.UUID(attachment.assistant_message_id),
    )
    service.idempotency = SimpleNamespace(
        get_idempotent_run=lambda uid, cid: running,
        validate_idempotent_payload=lambda *args, **kwargs: None,
    )
    registry = get_stream_registry()
    registry.register(attachment)
    try:
        prepared = await service.prepare_stream(
            ChatStreamRequest(
                session_id=uuid.uuid4(),
                message="hi",
                client_request_id="req-resume-2",
                resume_after_event_id=3,
            ),
            SimpleNamespace(id=user_id),
        )
    finally:
        registry.remove(attachment.run_id, attachment)

    assert prepared.run_id == run_id
    assert prepared.resume_attachment is attachment
    assert prepared.resume_after_event_id == 3
    assert prepared.assistant_message_id == running.assistant_message_id


@pytest.mark.anyio
async def test_prepare_stream_validates_idempotency_against_effective_command_mode():
    service = _service()
    user_id = uuid.uuid4()
    run_id = uuid.uuid4()
    attachment = StreamAttachment(
        run_id=str(run_id),
        assistant_message_id=str(uuid.uuid4()),
        user_id=str(user_id),
        client_request_id="req-cmd-plan-1",
    )
    running = SimpleNamespace(
        id=run_id,
        status=ChatStreamStatus.STREAMING,
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.UUID(attachment.assistant_message_id),
    )
    captured: dict = {}

    def _validate(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    service.idempotency = SimpleNamespace(
        get_idempotent_run=lambda uid, cid: running,
        validate_idempotent_payload=_validate,
    )
    registry = get_stream_registry()
    registry.register(attachment)
    try:
        prepared = await service.prepare_stream(
            ChatStreamRequest(
                session_id=uuid.uuid4(),
                message="lập kế hoạch nghỉ phép",
                mode="chat",
                commands=["plan"],
                client_request_id="req-cmd-plan-1",
                resume_after_event_id=3,
            ),
            SimpleNamespace(id=user_id),
        )
    finally:
        registry.remove(attachment.run_id, attachment)

    assert captured["kwargs"]["mode"] == "plan"
    assert prepared.resume_attachment is attachment


def _run_row(run_id, status, updated_at, assistant_id=None):
    return SimpleNamespace(
        id=run_id,
        status=status,
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=assistant_id or uuid.uuid4(),
        sac_task_id=run_id,
        client_request_id="req-journal-1",
        session=None,
        created_at=updated_at,
        updated_at=updated_at,
    )


@pytest.mark.anyio
async def test_pump_persists_events_to_journal():
    service = _service()
    run_id = uuid.uuid4()
    assistant_id = uuid.uuid4()
    create = service.streamer._create_event
    source = [
        create(1, "message.created", {"message_id": str(assistant_id)}),
        create(2, "message.delta", {"message_id": str(assistant_id), "content": "hi"}),
        create(3, "message.done", {"message_id": str(assistant_id), "content": "hi"}),
    ]

    async def fake_inner(prepared, is_disconnected):
        for event in source:
            yield event

    service._stream_events_inner = fake_inner
    persisted: list = []
    service._persist_stream_events = lambda rid, evts: persisted.append(
        (rid, list(evts))
    )
    attachment = StreamAttachment(
        run_id=str(run_id),
        assistant_message_id=str(assistant_id),
        user_id=str(uuid.uuid4()),
        client_request_id="req-pump-1",
    )

    await service._pump_events(
        attachment,
        SimpleNamespace(
            run_id=run_id,
            session_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            project_id=None,
        ),
    )

    assert attachment.finished.is_set()
    flat = [event for _rid, batch in persisted for event in batch]
    assert [int(event["id"]) for event in flat] == [1, 2, 3]
    assert all(rid == str(run_id) for rid, _batch in persisted)


@pytest.mark.anyio
async def test_prepare_stream_replays_failed_run_from_journal():
    service = _service()
    user_id = uuid.uuid4()
    run_id = uuid.uuid4()
    assistant_id = uuid.uuid4()
    create = service.streamer._create_event
    journal = [
        create(1, "message.created", {"message_id": str(assistant_id)}),
        create(
            2,
            "error",
            {
                "message_id": str(assistant_id),
                "code": "agent_failure",
                "message": "boom",
            },
        ),
    ]
    failed = _run_row(
        run_id, ChatStreamStatus.FAILED, datetime.now(timezone.utc), assistant_id
    )
    service.idempotency = SimpleNamespace(
        get_idempotent_run=lambda uid, cid: failed,
        validate_idempotent_payload=lambda *args, **kwargs: None,
        prepare_idempotent_response=lambda run: (_ for _ in ()).throw(
            AssertionError("legacy 409 path must not run when journal exists")
        ),
    )
    service._load_journal_events = lambda rid, after=0: (
        [e for e in journal if int(e["id"]) > after],
        "failed",
        None,
    )

    prepared = await service.prepare_stream(
        ChatStreamRequest(
            session_id=uuid.uuid4(),
            message="hi",
            client_request_id="req-journal-1",
            resume_after_event_id=1,
        ),
        SimpleNamespace(id=user_id),
    )

    assert prepared.replay_events == journal[1:]

    async def never_disconnected():
        return False

    events = [event async for event in service.stream_events(prepared, never_disconnected)]
    assert events == journal[1:]


@pytest.mark.anyio
async def test_prepare_stream_db_resume_for_live_run_elsewhere():
    service = _service()
    user_id = uuid.uuid4()
    run_id = uuid.uuid4()
    running = _run_row(
        run_id, ChatStreamStatus.STREAMING, datetime.now(timezone.utc)
    )
    service.idempotency = SimpleNamespace(
        get_idempotent_run=lambda uid, cid: running,
        validate_idempotent_payload=lambda *args, **kwargs: None,
    )

    prepared = await service.prepare_stream(
        ChatStreamRequest(
            session_id=uuid.uuid4(),
            message="hi",
            client_request_id="req-journal-1",
            resume_after_event_id=2,
        ),
        SimpleNamespace(id=user_id),
    )

    assert prepared.db_resume_run_id == str(run_id)
    assert prepared.resume_attachment is None
    assert prepared.resume_after_event_id == 2


@pytest.mark.anyio
async def test_prepare_stream_reclaims_stale_run_then_replays_journal():
    service = _service()
    user_id = uuid.uuid4()
    run_id = uuid.uuid4()
    assistant_id = uuid.uuid4()
    stale_at = datetime.now(timezone.utc) - timedelta(hours=2)
    stale = _run_row(run_id, ChatStreamStatus.STREAMING, stale_at, assistant_id)
    create = service.streamer._create_event
    terminal = create(
        2,
        "error",
        {
            "message_id": str(assistant_id),
            "code": "worker_lost",
            "message": "The worker executing this stream was lost; please resend your message.",
        },
    )
    service.idempotency = SimpleNamespace(
        get_idempotent_run=lambda uid, cid: stale,
        validate_idempotent_payload=lambda *args, **kwargs: None,
    )
    reclaimed: list = []
    service._reclaim_stale_run = lambda run: reclaimed.append(run.id)
    service._load_journal_events = lambda rid, after=0: ([terminal], "failed", None)

    prepared = await service.prepare_stream(
        ChatStreamRequest(
            session_id=uuid.uuid4(),
            message="hi",
            client_request_id="req-journal-1",
            resume_after_event_id=1,
        ),
        SimpleNamespace(id=user_id),
    )

    assert reclaimed == [run_id]
    assert prepared.replay_events == [terminal]
    assert "worker_lost" in prepared.replay_events[0]["data"]


@pytest.mark.anyio
async def test_consume_db_events_polls_until_terminal():
    service = _service()
    run_id = uuid.uuid4()
    assistant_id = uuid.uuid4()
    create = service.streamer._create_event
    ev1 = create(1, "message.created", {"message_id": str(assistant_id)})
    ev2 = create(2, "message.delta", {"message_id": str(assistant_id), "content": "a"})
    ev3 = create(3, "message.done", {"message_id": str(assistant_id), "content": "a"})
    fresh = datetime.now(timezone.utc)
    script = [
        ([ev1, ev2], "streaming", fresh),
        ([ev3], "completed", fresh),
        ([], "completed", fresh),
    ]
    service._load_journal_events = lambda rid, after=0: script.pop(0)

    events = [
        event async for event in service._consume_db_events(str(run_id), 0)
    ]

    assert events == [ev1, ev2, ev3]


@pytest.mark.anyio
async def test_consume_db_events_reclaims_stale_producer():
    """Producer died without settling (restart): the polling consumer
    sees the heartbeat go stale, reclaims the run, and delivers the
    terminal journal event instead of polling to the total timeout."""
    service = _service()
    run_id = uuid.uuid4()
    assistant_id = uuid.uuid4()
    create = service.streamer._create_event
    ev1 = create(1, "message.created", {"message_id": str(assistant_id)})
    terminal = create(
        2,
        "error",
        {
            "message_id": str(assistant_id),
            "code": "worker_lost",
            "message": "The worker executing this stream was lost; please resend your message.",
        },
    )
    stale_ts = datetime.now(timezone.utc) - timedelta(seconds=120)
    fresh = datetime.now(timezone.utc)
    script = [([ev1], "streaming", stale_ts), ([terminal], "failed", fresh), ([], "failed", fresh)]
    service._load_journal_events = lambda rid, after=0: script.pop(0)
    reclaimed: list = []
    service._reclaim_stale_run_by_id = lambda rid: reclaimed.append(rid)

    events = [
        event async for event in service._consume_db_events(str(run_id), 0)
    ]

    assert reclaimed == [str(run_id)]
    assert events == [ev1, terminal]


def test_reap_stale_streaming_runs_skips_live_attachment(monkeypatch):
    service = _service()
    live_run = SimpleNamespace(id=uuid.uuid4())
    orphan_run = SimpleNamespace(id=uuid.uuid4())
    rows = [live_run, orphan_run]

    class FakeUnitOfWork:
        def __init__(self, db, read_only=False):
            pass

        def __enter__(self):
            return SimpleNamespace(
                chat_stream_runs=SimpleNamespace(
                    list_stale_streaming_runs=lambda cutoff: rows
                )
            )

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("app.services.chat.stream.UnitOfWork", FakeUnitOfWork)
    reclaimed: list = []
    service._reclaim_stale_run = lambda run: reclaimed.append(run.id)

    attachment = StreamAttachment(
        run_id=str(live_run.id),
        assistant_message_id=str(uuid.uuid4()),
        user_id=str(uuid.uuid4()),
        client_request_id="req-live-1",
    )
    registry = get_stream_registry()
    registry.register(attachment)
    try:
        reaped = service.reap_stale_streaming_runs()
    finally:
        registry.remove(attachment.run_id, attachment)

    assert reaped == 1
    assert reclaimed == [orphan_run.id]
