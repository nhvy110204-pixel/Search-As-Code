from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import MagicMock

import pytest
from app.config.settings import settings
from app.services.chat.constants import SYSTEM_PROMPT
from app.services.chat.preparer import ChatStreamPreparer
from app.schemas.dto.source import EvidenceRecord
from app.schemas.dto.chat import PreparedChatStream
from app.services.chat.outcome import ChatStreamOutcomeHandler
from app.shared.enums import MessageRole, MessageStatus


class _ScalarResult:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class _BranchHistorySession:
    def __init__(self, messages, session_id):
        self.messages = {message.id: message for message in messages}
        self.session_id = session_id
        self.query_count = 0

    def execute(self, statement):
        self.query_count += 1
        params = statement.compile().params
        assert self.session_id in params.values()
        message_id = next(
            (value for value in params.values() if value in self.messages),
            None,
        )
        message = self.messages.get(message_id)
        if (
            message is None
            or message.session_id != self.session_id
            or message.is_deleted
        ):
            return _ScalarResult(None)
        return _ScalarResult(message)


def _message(session_id, role, content, parent_id=None, citations=None):
    return SimpleNamespace(
        id=uuid4(),
        session_id=session_id,
        role=role,
        content=content,
        parent_id=parent_id,
        status=MessageStatus.COMPLETED,
        is_deleted=False,
        metadata_={"citation_evidence": citations or []},
    )


def test_history_follows_only_parent_branch_and_keeps_turn_order():
    session_id = uuid4()
    another_session_id = uuid4()
    user_one = _message(session_id, MessageRole.USER, "Question one")
    assistant_one = _message(
        session_id,
        MessageRole.ASSISTANT,
        "First answer [1]",
        user_one.id,
    )
    user_two = _message(
        session_id,
        MessageRole.USER,
        "Explain the first point",
        assistant_one.id,
    )
    prior_record = EvidenceRecord(
        evidence_id="cit-" + "a" * 24,
        evidence_index=1,
        document_id=uuid4(),
        chunk_id=uuid4(),
        source_digest="b" * 64,
        page_index=0,
        page_number=1,
        parser_signature="test-parser",
        preview_url="/api/v1/source-preview/documents/test/pages/0",
    ).model_dump(mode="json")
    assistant_two = _message(
        session_id,
        MessageRole.ASSISTANT,
        "Second answer [2]",
        user_two.id,
        citations=[prior_record],
    )
    other_branch_user = _message(
        session_id,
        MessageRole.USER,
        "Unrelated edited question",
        assistant_one.id,
    )
    other_branch_assistant = _message(
        session_id,
        MessageRole.ASSISTANT,
        "Other branch private text",
        other_branch_user.id,
    )
    other_session_message = _message(
        another_session_id,
        MessageRole.ASSISTANT,
        "Other session private text",
    )
    db = _BranchHistorySession(
        [
            user_one,
            assistant_one,
            user_two,
            assistant_two,
            other_branch_user,
            other_branch_assistant,
            other_session_message,
        ],
        session_id,
    )
    preparer = ChatStreamPreparer(db)

    messages, history = preparer.build_conversation_context(
        session_id,
        "Trả lời lại bằng tiếng Việt",
        assistant_two.id,
    )

    assert [item["content"] for item in messages[1:]] == [
        "Question one",
        "First answer [1]",
        "Explain the first point",
        "Second answer [2]",
        "Trả lời lại bằng tiếng Việt",
    ]
    assert [item["content"] for item in history] == [
        "Question one",
        "First answer [1]",
        "Explain the first point",
        "Second answer [2]",
    ]
    assert history[-1]["citations"] == [prior_record]
    assert sum(item["content"] == "Trả lời lại bằng tiếng Việt" for item in messages) == 1
    assert "Other branch private text" not in repr(messages)
    assert "Other session private text" not in repr(messages)
    assert db.query_count == 4


def test_history_is_empty_without_parent_and_respects_character_budget(monkeypatch):
    session_id = uuid4()
    db = _BranchHistorySession([], session_id)
    preparer = ChatStreamPreparer(db)
    current = "Translate this"

    messages, history = preparer.build_conversation_context(
        session_id,
        current,
        None,
    )
    assert [item["role"] for item in messages] == ["system", "user"]
    assert messages[-1]["content"] == current
    assert history == []
    assert db.query_count == 0

    user = _message(session_id, MessageRole.USER, "Earlier question")
    assistant = _message(
        session_id,
        MessageRole.ASSISTANT,
        "Previous answer [1]",
        user.id,
    )
    db = _BranchHistorySession([user, assistant], session_id)
    preparer = ChatStreamPreparer(db)
    monkeypatch.setattr(
        settings,
        "CHAT_HISTORY_MAX_CHARS",
        len(SYSTEM_PROMPT) + len(current) + len(assistant.content),
    )

    messages, history = preparer.build_conversation_context(
        session_id,
        current,
        assistant.id,
    )
    assert [item["content"] for item in messages[1:]] == [
        assistant.content,
        current,
    ]
    assert [item["content"] for item in history] == [assistant.content]


def test_completed_answer_persists_only_validated_citation_records(monkeypatch):
    session_id = uuid4()
    assistant_id = uuid4()
    run_id = uuid4()
    user_id = uuid4()
    project_id = uuid4()
    evidence = EvidenceRecord(
        evidence_id="cit-" + "c" * 24,
        evidence_index=2,
        document_id=uuid4(),
        chunk_id=uuid4(),
        source_digest="d" * 64,
        page_index=3,
        page_number=4,
        parser_signature="validated-parser",
        preview_url="/api/v1/source-preview/documents/test/pages/3",
    )
    assistant = SimpleNamespace(metadata_={"existing": "keep"})

    class ChatMessages:
        def get(self, _message_id):
            return assistant

        def update(self, message, values):
            for name, value in values.items():
                setattr(message, name, value)

    class EmptyRuns:
        def get(self, _run_id):
            return None

        def update(self, *_args):
            return None

    class Uow:
        chat_messages = ChatMessages()
        chat_stream_runs = EmptyRuns()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    session = MagicMock()
    monkeypatch.setattr(
        "app.services.chat.outcome.UnitOfWork",
        lambda _db: Uow(),
    )
    monkeypatch.setattr(
        "app.services.chat.outcome.redis_cache_service.invalidate_history",
        lambda _session_id: None,
    )
    handler = ChatStreamOutcomeHandler(
        session_factory=lambda: session,
        stream_run_repo=MagicMock(get=lambda _run_id: None),
    )
    prepared = PreparedChatStream(
        run_id=run_id,
        user_id=user_id,
        project_id=project_id,
        session_id=session_id,
        user_message_id=uuid4(),
        assistant_message_id=assistant_id,
        messages=[],
    )

    handler.mark_completed(
        prepared,
        "Answer [2]",
        10,
        5,
        started_at=1.0,
        first_delta_at=1.1,
        citation_evidence=[evidence],
    )

    assert assistant.metadata_["existing"] == "keep"
    assert assistant.metadata_["citation_evidence"] == [
        evidence.model_dump(mode="json")
    ]
    session.close.assert_called_once()
