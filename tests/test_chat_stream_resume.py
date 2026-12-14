"""Resume-after-disconnect for chat streams (pump + cursor replay).

The public stream entry pumps the inner generator into a buffered
attachment in a background task; when the SSE client drops, the producer
keeps running and a reconnect with the same client_request_id reattaches
by event cursor, replaying buffered events the client missed.
"""

import asyncio
import json
import uuid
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
        validate_idempotent_payload=lambda *args: None,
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
