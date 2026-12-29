"""Follow-up/meta classification, meta bypass, and history compaction.

Reproduces the live transcript where:
1. a standalone factual question is answered from documents;
2. "tóm tắt lại tôi đã hỏi nhưng gì ạ" must be answered from the
   conversation (meta), not from retrieved documents;
3. "1 vài câu cụ thể được ko" must give concrete examples from the prior
   answer (meta), not refuse for lack of retrieved evidence.
The gateway is mocked throughout — no live LLM.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest

from app.config.settings import settings
from app.services.chat.followup import (
    FollowupDecision,
    build_recent_transcript,
    classify_followup,
    parse_followup_response,
    should_classify,
)
from app.models.chat_history_checkpoint import ChatHistoryCheckpoint
from app.models.chat_session import ChatSession
from app.models.user_llm_key import UserLLMKey
from app.services.chat.preparer import ChatStreamPreparer, ContextCompactor
from app.shared.enums import MessageRole

TRANSCRIPT_U1 = (
    "Nhân viên đi công tác nước ngoài 4 ngày. Phụ cấp ăn tổng cộng là bao "
    "nhiêu USD? Mức tạm ứng tối đa bằng bao nhiêu phần trăm dự toán? Thời "
    "hạn hoàn ứng sau khi quyết toán được duyệt là bao lâu?"
)
TRANSCRIPT_A1 = "Phụ cấp ăn: 4 ngày × mức quy định. Tạm ứng tối đa 100% dự toán [1], hoàn ứng trong 10 ngày [2]."


def _history():
    return [
        {"role": "user", "content": TRANSCRIPT_U1},
        {"role": "assistant", "content": TRANSCRIPT_A1},
    ]


class _CountingComplete:
    def __init__(self, text=None, exc=None, delay=0.0):
        self.calls = 0
        self.text = text
        self.exc = exc
        self.delay = delay
        self.messages_seen = None

    async def __call__(self, messages):
        self.calls += 1
        self.messages_seen = messages
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.exc:
            raise self.exc
        return self.text


# ------------------------------------------------------- classification gate


def test_should_classify_depends_only_on_assistant_history():
    # No assistant turn yet: nothing to depend on, never classify.
    assert not should_classify("tóm tắt lại đi", [])
    assert not should_classify("tóm tắt lại đi", [{"role": "user", "content": "hi"}])
    # Wording is not gated (no keyword lists): once an assistant turn exists
    # the model itself decides direct vs rewrite vs meta for every turn.
    assert should_classify("tóm tắt lại tôi đã hỏi nhưng gì ạ", _history())
    assert should_classify("1 vài câu cụ thể được ko", _history())
    assert should_classify(TRANSCRIPT_U1, _history())
    assert should_classify("câu hỏi hoàn toàn mới về một chủ đề khác hẳn", _history())


def test_standalone_turn_classifies_to_direct():
    complete = _CountingComplete('{"mode": "direct", "rewritten_query": null}')
    decision = asyncio.run(
        classify_followup(content=TRANSCRIPT_U1, history=_history(), complete_fn=complete)
    )
    assert decision.mode == "direct"
    assert complete.calls == 1


# ---------------------------------------------------------------- classifier


def test_meta_classification_for_summarize_what_i_asked():
    complete = _CountingComplete('{"mode": "meta", "rewritten_query": null}')
    decision = asyncio.run(
        classify_followup(
            content="tóm tắt lại tôi đã hỏi nhưng gì ạ",
            history=_history(),
            complete_fn=complete,
        )
    )
    assert decision.mode == "meta"
    assert complete.calls == 1
    prompt_text = complete.messages_seen[-1]["content"]
    assert "đã hỏi" not in prompt_text or TRANSCRIPT_U1.split(".")[0] in prompt_text
    assert TRANSCRIPT_U1 in prompt_text  # recent verbatim history supplied


def test_meta_classification_for_concrete_examples():
    complete = _CountingComplete('{"mode": "meta", "rewritten_query": null}')
    decision = asyncio.run(
        classify_followup(
            content="1 vài câu cụ thể được ko",
            history=_history(),
            complete_fn=complete,
        )
    )
    assert decision.mode == "meta"


def test_rewrite_produces_standalone_query():
    rewritten = (
        "Nhân viên đi công tác nước ngoài: thời hạn hoàn ứng sau khi quyết "
        "toán được duyệt là bao lâu?"
    )
    complete = _CountingComplete(
        '{"mode": "rewrite", "rewritten_query": "' + rewritten + '"}'
    )
    decision = asyncio.run(
        classify_followup(
            content="vậy hạn hoàn ứng là bao lâu?",
            history=_history(),
            complete_fn=complete,
        )
    )
    assert decision.mode == "rewrite"
    assert decision.rewritten_query == rewritten
    assert "công tác nước ngoài" in decision.rewritten_query


def test_direct_classification_keeps_original():
    complete = _CountingComplete('{"mode": "direct", "rewritten_query": null}')
    decision = asyncio.run(
        classify_followup(
            content="cụ thể điều kiện được hưởng phụ cấp ăn là gì?",
            history=_history(),
            complete_fn=complete,
        )
    )
    assert decision == FollowupDecision(mode="direct", rewritten_query=None)


def test_parse_failures_fall_back_to_direct():
    assert parse_followup_response("not json at all", original="x").mode == "direct"
    assert parse_followup_response("", original="x").mode == "direct"
    assert parse_followup_response(None, original="x").mode == "direct"
    assert parse_followup_response('{"mode": "bogus"}', original="x").mode == "direct"
    # rewrite without a usable standalone query degrades to direct
    assert parse_followup_response(
        '{"mode": "rewrite", "rewritten_query": ""}', original="x"
    ).mode == "direct"
    assert parse_followup_response(
        '{"mode": "rewrite", "rewritten_query": "x"}', original="x"
    ).mode == "direct"
    # markdown-fenced JSON still parses
    fenced = parse_followup_response(
        '```json\n{"mode": "meta", "rewritten_query": null}\n```', original="x"
    )
    assert fenced.mode == "meta"


def test_provider_failure_and_timeout_fall_back_to_direct():
    boom = _CountingComplete(exc=RuntimeError("provider down"))
    decision = asyncio.run(
        classify_followup(content="tóm tắt lại đi", history=_history(), complete_fn=boom)
    )
    assert decision.mode == "direct"

    slow = _CountingComplete('{"mode": "meta"}', delay=5.0)
    decision = asyncio.run(
        classify_followup(
            content="tóm tắt lại đi",
            history=_history(),
            complete_fn=slow,
            timeout_seconds=0.05,
        )
    )
    assert decision.mode == "direct"


def test_recent_transcript_keeps_newest_when_bounded():
    history = [
        {"role": "user", "content": "OLDEST-" + "x" * 500},
        {"role": "assistant", "content": "NEWEST-ANSWER"},
    ]
    transcript = build_recent_transcript(history, max_chars=100)
    assert "NEWEST-ANSWER" in transcript
    assert len(transcript) <= 100


# ---------------------------------------------------------------- compaction


def _fake_message(role, content, metadata=None):
    return SimpleNamespace(
        id=uuid.uuid4(),
        role=MessageRole(role),
        content=content,
        metadata_=metadata or {},
    )


def test_compact_block_keeps_newest_lines(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_COMPACTION_MAX_CHARS", 400)
    older = [
        _fake_message("user", f"OLD-{i} " + "filler " * 40) for i in range(30)
    ]
    block = ContextCompactor.compact_block(older)
    assert len(block) <= 400
    assert "OLD-29" in block  # newest compacted line survives
    assert "OLD-0 " not in block  # oldest lines dropped first


def test_compacted_context_always_keeps_newest_pair(monkeypatch):
    monkeypatch.setattr(settings, "CHAT_HISTORY_MAX_CHARS", 600)
    newest_user = _fake_message("user", "NEWEST-USER-" + "n" * 800)
    newest_asst = _fake_message("assistant", "NEWEST-ASSISTANT-" + "n" * 800 + " [1]")
    usable = [
        _fake_message("user", "ancient question " + "a" * 800),
        _fake_message("assistant", "ancient answer " + "a" * 800),
        newest_user,
        newest_asst,
    ]
    preparer = ChatStreamPreparer.__new__(ChatStreamPreparer)
    messages, _history_ctx = preparer._build_compacted_context(
        usable, "current?", total_tokens=10_000
    )
    contents = [m["content"] for m in messages]
    assert any(c.startswith("NEWEST-USER-") for c in contents)
    assert any(c.startswith("NEWEST-ASSISTANT-") for c in contents)
    assert messages[-1]["content"] == "current?"


def test_compaction_trigger_scales_with_model_window(monkeypatch):
    preparer = ChatStreamPreparer.__new__(ChatStreamPreparer)
    sid = uuid.uuid4()
    # Default model gpt-4o-mini (128k): derived budget is plan-capped, then
    # the legacy fixed trigger still wins as the ceiling.
    assert preparer._compaction_trigger_tokens(sid) == 12000
    # Small known window (gpt-4, 8192): derived budget 35% of window wins.
    monkeypatch.setattr(settings, "CHAT_MODEL_NAME", "gpt-4")
    assert preparer._compaction_trigger_tokens(sid) == 2867
    # Legacy monkeypatched trigger still caps (existing compaction tests rely on it).
    monkeypatch.setattr(settings, "HISTORY_SUMMARY_TRIGGER_TOKENS", 50)
    assert preparer._compaction_trigger_tokens(sid) == 50


class _CheckpointStore:
    """Backing store shared by every fake checkpoint session."""

    def __init__(self):
        self.sessions: dict = {}
        self.checkpoints: dict = {}
        self.llm_keys: dict = {}
        self.opens = 0
        self.closes = 0
        self.commits = 0
        self.rollbacks = 0

    def session_row(self, session_id):
        if session_id not in self.sessions:
            self.sessions[session_id] = SimpleNamespace(metadata_={}, llm_key_id=None)
        return self.sessions[session_id]


class _FakeCheckpointSession:
    """Fake dedicated session: context manager, get by model class, add/commit."""

    def __init__(self, store: _CheckpointStore):
        self.store = store
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        if not self._closed:
            self._closed = True
            self.store.closes += 1

    def get(self, model, key):
        if model is ChatSession:
            return self.store.session_row(key)
        if model is ChatHistoryCheckpoint:
            return self.store.checkpoints.get(key)
        if model is UserLLMKey:
            return self.store.llm_keys.get(key)
        return None

    def execute(self, statement):
        params = statement.compile().params
        session_id = next(
            (
                value
                for value in params.values()
                if isinstance(value, uuid.UUID)
            ),
            None,
        )
        row = self.store.session_row(session_id) if session_id is not None else None
        return _CheckpointScalarResult(row)

    def add(self, obj):
        if isinstance(obj, ChatHistoryCheckpoint):
            self.store.checkpoints[obj.session_id] = obj
        elif isinstance(obj, ChatSession):
            self.store.sessions[obj.id] = obj

    def commit(self):
        self.store.commits += 1

    def rollback(self):
        self.store.rollbacks += 1


class _CheckpointScalarResult:
    def __init__(self, value):
        self.value = value

    def scalars(self):
        return self

    def first(self):
        return self.value


class _FakeCheckpointSessionFactory:
    def __init__(self, store: _CheckpointStore | None = None):
        self.store = store or _CheckpointStore()

    def __call__(self):
        self.store.opens += 1
        return _FakeCheckpointSession(self.store)


def _checkpoint_preparer(store: _CheckpointStore | None = None, request_db=None):
    preparer = ChatStreamPreparer.__new__(ChatStreamPreparer)
    factory = _FakeCheckpointSessionFactory(store)
    preparer.checkpoint_session_factory = factory
    if request_db is not None:
        preparer.db = request_db
    return preparer, factory


def test_compaction_checkpoint_roundtrip_on_session_metadata(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_CHECKPOINT_TABLE_ENABLED", False)
    store = _CheckpointStore()
    preparer, _factory = _checkpoint_preparer(store)
    sid = uuid.uuid4()
    store.session_row(sid).metadata_ = {"other": 1}
    preparer._write_compaction_checkpoint(
        sid, "v1", {"summary": "S", "covered_through_id": "m1", "covered_count": 3}
    )
    assert store.session_row(sid).metadata_["other"] == 1
    got = preparer._read_compaction_checkpoint(sid, "v1")
    assert got is not None
    assert got["summary"] == "S"
    assert got["covered_through_id"] == "m1"
    assert preparer._read_compaction_checkpoint(sid, "v999") is None


def test_llm_compaction_caches_and_folds_in(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_SUMMARY_TRIGGER_TOKENS", 50)
    monkeypatch.setattr(settings, "CHAT_HISTORY_MAX_CHARS", 4000)
    monkeypatch.setattr(settings, "HISTORY_COMPACTION_LLM_ENABLED", True)
    monkeypatch.setattr(settings, "HISTORY_CHECKPOINT_TABLE_ENABLED", False)

    older1 = _fake_message("user", "First question about travel allowance [1]. " + "filler " * 120)
    older2 = _fake_message("assistant", "First answer about allowance [1]. " + "filler " * 120)
    newer_older = _fake_message("user", "Second question about advance payment limits. " + "filler " * 120)
    recent_user = _fake_message("user", "recent question " + "r" * 2200)
    recent_asst = _fake_message("assistant", "recent answer " + "r" * 2200)

    history_box = {"messages": [older1, older2, recent_user, recent_asst]}
    preparer, _factory = _checkpoint_preparer()
    monkeypatch.setattr(
        preparer,
        "_load_branch_history",
        lambda sid, pid: list(history_box["messages"]),
    )

    summarize_calls = []

    async def fake_summarize(system, human):
        summarize_calls.append(human)
        return "## Primary Request and Intent\nTravel questions.\n## Key Facts and Citations\nAdvance 100% [1]."

    async def run_builds():
        sid = uuid.uuid4()
        messages1, _ = await preparer.build_conversation_context_async(
            sid, "follow up?", uuid.uuid4(), llm_summarize=fake_summarize
        )
        assert any("structured checkpoint" in m["content"] for m in messages1)
        assert summarize_calls and "First question" in summarize_calls[0]

        # identical older span -> served from DB checkpoint, no new LLM call
        await preparer.build_conversation_context_async(
            sid, "follow up again?", uuid.uuid4(), llm_summarize=fake_summarize
        )
        calls_after_cache_hit = len(summarize_calls)

        # one more older message -> fold-in on top of previous checkpoint
        history_box["messages"] = [older1, older2, newer_older, recent_user, recent_asst]
        await preparer.build_conversation_context_async(
            sid, "follow up?", uuid.uuid4(), llm_summarize=fake_summarize
        )
        return calls_after_cache_hit

    asyncio.run(run_builds())
    assert len(summarize_calls) == 2
    assert "Previous checkpoint" in summarize_calls[1]
    assert "Second question" in summarize_calls[1]


def test_llm_compaction_failure_falls_back_to_extractive(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_SUMMARY_TRIGGER_TOKENS", 50)
    monkeypatch.setattr(settings, "CHAT_HISTORY_MAX_CHARS", 4000)

    older = _fake_message("assistant", "Old answer [2].\n" + "filler text " * 300)
    older2 = _fake_message("user", "Older question. " + "filler text " * 300)
    recent_user = _fake_message("user", "recent question " + "r" * 2200)
    recent_asst = _fake_message("assistant", "recent answer " + "r" * 2200)
    preparer, _factory = _checkpoint_preparer()
    monkeypatch.setattr(
        preparer,
        "_load_branch_history",
        lambda sid, pid: [older2, older, recent_user, recent_asst],
    )

    async def failing_summarize(system, human):
        raise RuntimeError("provider down")

    async def run():
        return await preparer.build_conversation_context_async(
            uuid.uuid4(), "current?", uuid.uuid4(), llm_summarize=failing_summarize
        )

    messages, _ctx = asyncio.run(run())
    contents = [m["content"] for m in messages]
    assert any("Compacted earlier conversation" in c for c in contents)
    assert messages[-1]["content"] == "current?"


def test_checkpoint_io_never_touches_request_db(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_COMPACTION_LLM_ENABLED", True)
    monkeypatch.setattr(settings, "HISTORY_CHECKPOINT_TABLE_ENABLED", False)

    class _ExplodingRequestDb:
        def __init__(self):
            self.touched: list[str] = []

        def _touch(self, name):
            self.touched.append(name)
            raise RuntimeError(f"request db touched via {name}")

        def get(self, model, key):
            return self._touch("get")

        def commit(self):
            return self._touch("commit")

        def rollback(self):
            return self._touch("rollback")

    request_db = _ExplodingRequestDb()
    store = _CheckpointStore()
    preparer, _factory = _checkpoint_preparer(store, request_db=request_db)
    sid = uuid.uuid4()
    covered_id = uuid.uuid4()

    preparer._write_compaction_checkpoint(
        sid,
        "v1",
        {"summary": "S", "covered_through_id": str(covered_id), "covered_count": 1},
    )
    assert preparer._read_compaction_checkpoint(sid, "v1")["summary"] == "S"

    older = [
        _fake_message("user", "older question"),
        _fake_message("assistant", "older answer"),
    ]
    older[0].id = covered_id
    calls: list[str] = []

    async def fake_summarize(system, human):
        calls.append(human)
        return "## Primary Request and Intent\nSummary."

    async def run():
        block = await preparer._llm_compacted_block(sid, older, fake_summarize)
        # Second call over the identical span is served from the checkpoint.
        block2 = await preparer._llm_compacted_block(sid, older, fake_summarize)
        return block, block2

    block, block2 = asyncio.run(run())
    assert "structured checkpoint" in block
    assert "structured checkpoint" in block2
    assert request_db.touched == []
    # Every dedicated session opened by the factory was closed again.
    assert store.opens > 0
    assert store.closes == store.opens


def test_checkpoint_table_roundtrip_when_enabled(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_CHECKPOINT_TABLE_ENABLED", True)
    store = _CheckpointStore()
    preparer, _factory = _checkpoint_preparer(store)
    sid = uuid.uuid4()
    covered_id = uuid.uuid4()

    preparer._write_compaction_checkpoint(
        sid,
        "v1",
        {"summary": "Table summary", "covered_through_id": str(covered_id), "covered_count": 4},
    )
    # Second write updates the single row instead of adding another.
    preparer._write_compaction_checkpoint(
        sid,
        "v1",
        {"summary": "Table summary v2", "covered_through_id": str(covered_id), "covered_count": 5},
    )

    assert list(store.checkpoints) == [sid]
    assert store.checkpoints[sid].summary == "Table summary v2"
    assert "history_compaction" not in store.session_row(sid).metadata_

    got = preparer._read_compaction_checkpoint(sid, "v1")
    assert got == {
        "summary": "Table summary v2",
        "covered_through_id": str(covered_id),
        "covered_count": 5,
        "version": "v1",
    }


def test_checkpoint_table_migrate_on_read_from_legacy(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_CHECKPOINT_TABLE_ENABLED", True)
    store = _CheckpointStore()
    preparer, _factory = _checkpoint_preparer(store)
    sid = uuid.uuid4()
    covered_id = uuid.uuid4()
    store.session_row(sid).metadata_ = {
        "history_compaction": {
            "summary": "Legacy summary",
            "covered_through_id": str(covered_id),
            "covered_count": 2,
            "version": "v1",
        }
    }

    got = preparer._read_compaction_checkpoint(sid, "v1")
    assert got is not None
    assert got["summary"] == "Legacy summary"
    assert got["covered_through_id"] == str(covered_id)

    row = store.checkpoints[sid]
    assert row.summary == "Legacy summary"
    assert str(row.covered_through_id) == str(covered_id)
    assert row.covered_count == 2
    assert row.version == "v1"


def test_checkpoint_version_mismatch_in_both_stores_is_miss(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_CHECKPOINT_TABLE_ENABLED", True)
    store = _CheckpointStore()
    preparer, _factory = _checkpoint_preparer(store)
    sid = uuid.uuid4()
    covered_id = uuid.uuid4()
    store.session_row(sid).metadata_ = {
        "history_compaction": {
            "summary": "Legacy summary",
            "covered_through_id": str(covered_id),
            "covered_count": 2,
            "version": "vOld",
        }
    }
    store.checkpoints[sid] = ChatHistoryCheckpoint(
        session_id=sid,
        summary="Table summary",
        covered_through_id=covered_id,
        covered_count=3,
        version="vOld",
    )

    assert preparer._read_compaction_checkpoint(sid, "v1") is None


# ---------------------------------------------------------------- meta seam


def test_meta_prior_evidence_only_keeps_surviving_markers():
    from app.services.chat.stream import _meta_prior_evidence

    history = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "answer [1] and [2]",
            "citations": [
                {"evidence_index": 1, "document_id": "d1"},
                {"evidence_index": 2, "document_id": "d2"},
                {"evidence_index": 3, "document_id": "d3"},
            ],
        },
    ]
    kept = _meta_prior_evidence(history, "tóm tắt: tạm ứng 100% [1]")
    assert [r["evidence_index"] for r in kept] == [1]
    assert _meta_prior_evidence(history, "no markers here") == []


def test_meta_public_citations_preserve_original_indexes():
    from app.services.chat.stream import _meta_public_citations

    evidence = {
        "evidence_id": "cit-" + "a" * 24,
        "evidence_index": 3,
        "document_id": str(uuid.uuid4()),
        "chunk_id": str(uuid.uuid4()),
        "source_digest": "b" * 64,
        "page_index": 5,
        "page_number": 6,
        "parser_signature": "parser-v1",
        "preview_url": "/api/v1/source-preview/documents/example/pages/5",
    }
    citations = _meta_public_citations([evidence, {"evidence_index": 4}])
    assert len(citations) == 1
    assert citations[0]["evidence_index"] == 3
    assert citations[0]["document_id"] == evidence["document_id"]
    assert citations[0]["page_number"] == 6
    assert citations[0]["preview_url"] == evidence["preview_url"]


def test_meta_answer_generated_from_history_without_retrieval(monkeypatch):
    from app.services.chat.stream import ChatStreamService

    class _Chunk:
        def __init__(self, text, usage=None):
            self.delta_text = text
            self.usage = usage

    class _FakeGateway:
        def prepare_call(self, **kwargs):
            assert kwargs["caller"] == "chat.history_meta"
            return object()

        async def stream(self, prepared_call, messages):
            # meta generation sees ONLY the conversation transcript
            assert "TRANSCRIPT" not in messages[-1]["content"]
            assert TRANSCRIPT_U1.split(".")[0] in messages[-1]["content"]
            for chunk in (
                _Chunk("Bạn đã hỏi về phụ cấp ăn ", {"input_tokens": 40, "output_tokens": 3}),
                _Chunk("khi đi công tác nước ngoài [1].", {"input_tokens": 40, "output_tokens": 9}),
            ):
                yield chunk

    monkeypatch.setattr(
        "app.services.llm.gateway.get_llm_gateway", lambda: _FakeGateway()
    )

    class _Cancellation:
        async def poll_once(self):
            return False

    service = ChatStreamService.__new__(ChatStreamService)
    prepared = SimpleNamespace(
        run_id=uuid.uuid4(),
        conversation_history=_history(),
    )
    answer, usage_in, usage_out = asyncio.run(
        service._run_meta_answer(
            prepared, "tóm tắt lại tôi đã hỏi những gì", {}, None, _Cancellation()
        )
    )
    assert "phụ cấp ăn" in answer
    assert "[1]" in answer  # prior marker preserved verbatim
    assert (usage_in, usage_out) == (40, 9)


def test_meta_answer_failure_returns_none_for_fallback(monkeypatch):
    from app.services.chat.stream import ChatStreamService

    class _BrokenGateway:
        def prepare_call(self, **kwargs):
            return object()

        async def stream(self, prepared_call, messages):
            raise RuntimeError("provider down")
            yield  # pragma: no cover - async generator marker

    monkeypatch.setattr(
        "app.services.llm.gateway.get_llm_gateway", lambda: _BrokenGateway()
    )

    class _Cancellation:
        async def poll_once(self):
            return False

    service = ChatStreamService.__new__(ChatStreamService)
    prepared = SimpleNamespace(
        run_id=uuid.uuid4(), conversation_history=_history()
    )
    result = asyncio.run(
        service._run_meta_answer(prepared, "tóm tắt lại đi", {}, None, _Cancellation())
    )
    assert result is None
