"""M0 working-memory tests: spill store/read, locator safety, token budget,
and deterministic preparer compaction preserving citations."""
from __future__ import annotations

import uuid

import pytest

from app.config.settings import settings
from app.core.utils import count_tokens
from app.sdk.low_level.spill import read_spill_slice
from app.services.agent.runtime.spill import SpillStore
from app.services.agent.steps.executor import _build_observation
from app.services.agent.steps.reasoning import build_working_memory
from app.services.chat.preparer import ContextCompactor


def test_spill_store_round_trip(tmp_path):
    store = SpillStore(tmp_path)
    payload = "line of output\n" * 500
    ref = store.store(payload, turn=2)
    assert ref is not None
    assert ref.total_chars == len(payload)
    result = read_spill_slice(tmp_path / "spill", ref.locator, offset_chars=0, limit_chars=100)
    assert result["text"] == payload[:100]
    assert result["total_chars"] == len(payload)
    assert result["truncated"] is True
    tail = read_spill_slice(tmp_path / "spill", ref.locator, offset_chars=len(payload) - 5)
    assert tail["text"] == payload[-5:]


def test_spill_read_is_bounded(tmp_path):
    store = SpillStore(tmp_path)
    ref = store.store("x" * 50_000, turn=1)
    result = read_spill_slice(tmp_path / "spill", ref.locator, limit_chars=999_999)
    assert len(result["text"]) == 8000


@pytest.mark.parametrize(
    "locator",
    ["../secret.txt", "..\\secret.txt", "/etc/passwd", "spill/../../etc/passwd.txt", "other.txt", "spill_ok.txt.exe", ""],
)
def test_spill_locator_traversal_rejected(tmp_path, locator):
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    with pytest.raises(ValueError):
        read_spill_slice(spill_dir, locator)


def test_spill_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_spill_slice(tmp_path / "spill", "spill_turn1_deadbeef0000.txt")


def test_spill_budget_exhausted_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_SPILL_MAX_BYTES_PER_RUN", 10)
    store = SpillStore(tmp_path)
    assert store.store("x" * 100, turn=1) is None


def test_observation_spills_large_stdout(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_SPILL_ENABLED", True)
    monkeypatch.setattr(settings, "MEMORY_SPILL_THRESHOLD_TOKENS", 10)

    class Result:
        stdout = "word " * 2000
        stderr = ""
        returncode = 0

    obs = _build_observation(Result(), [], 1, state_dir=tmp_path)
    assert "[SPILLED]" in obs
    assert "sdk.read_spill(" in obs
    assert "word " * 2000 not in obs
    spill_files = list((tmp_path / "spill").glob("*.txt"))
    assert len(spill_files) == 1


def test_observation_falls_back_to_truncation_when_spill_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_SPILL_ENABLED", False)

    class Result:
        stdout = "y" * 5000
        stderr = ""
        returncode = 0

    obs = _build_observation(Result(), [], 1, state_dir=tmp_path)
    assert "[SPILLED]" not in obs
    assert "yyy" in obs
    assert not (tmp_path / "spill").exists()


def test_working_memory_token_cap_over_long_turns(monkeypatch):
    monkeypatch.setattr(settings, "WORKING_MEMORY_MAX_TOKENS", 1500)
    huge = "lorem ipsum dolor sit amet " * 400
    state = {
        "current_turn": 10,
        "max_turns": 10,
        "directive": "answer the question",
        "constraints": ["cite sources"] * 20,
        "conversation_history": [
            {"role": "user" if i % 2 == 0 else "assistant", "content": huge}
            for i in range(10)
        ],
        "turn_summaries": [
            {"turn": i + 1, "action": huge, "outcome": huge} for i in range(10)
        ],
        "state_files": ["a.json"] * 50,
        "selected_evidence": [{}],
        "selected_evidence_turn": 2,
        "last_failed_code": "sdk.retrieve('x')  # boom",
        "last_error": None,
    }
    text = build_working_memory(state)
    assert count_tokens(text) <= 1500


def test_working_memory_keeps_recent_turns_detailed_and_old_outcomes():
    summaries = [
        {"turn": i + 1, "action": f"action-{i + 1}", "outcome": f"outcome-{i + 1}"}
        for i in range(6)
    ]
    state = {
        "current_turn": 6,
        "max_turns": 10,
        "directive": "d",
        "constraints": [],
        "conversation_history": [],
        "turn_summaries": summaries,
        "state_files": [],
        "selected_evidence": [{}],
        "selected_evidence_turn": 1,
        "last_failed_code": "bad code",
        "last_error": None,
    }
    text = build_working_memory(state)
    # Last 3 turns detailed; older turns keep a single outcome line.
    assert "Action: action-6" in text
    assert "Turn 1: outcome-1 (evidence selected from this turn)" in text
    assert "Action: action-1" not in text
    assert "Last failed code" in text


def _fake_message(role, content, metadata=None):
    from app.shared.enums import MessageRole

    return type(
        "FakeMessage",
        (),
        {
            "id": uuid.uuid4(),
            "role": MessageRole(role),
            "content": content,
            "metadata_": metadata or {},
        },
    )()


def test_compactor_preserves_citation_markers():
    message = _fake_message(
        "assistant",
        "First finding about the policy [1].\nSecond line with detail [3].\n"
        + "Trailing detail " * 100,
    )
    line = ContextCompactor.compact_message(message)
    assert "[1]" in line and "[3]" in line
    assert "Trailing detail" not in line


def test_preparer_compaction_keeps_recent_and_citations(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_SUMMARY_TRIGGER_TOKENS", 50)
    monkeypatch.setattr(settings, "CHAT_HISTORY_MAX_CHARS", 4000)

    from app.services.chat.preparer import ChatStreamPreparer

    older = _fake_message(
        "assistant",
        "Old answer line [2].\n" + "filler text " * 300,
        metadata={
            "citation_evidence": [
                {
                    "evidence_id": "cit-" + "a" * 24,
                    "evidence_index": 2,
                    "document_id": str(uuid.uuid4()),
                    "chunk_id": str(uuid.uuid4()),
                    "source_digest": "b" * 64,
                    "page_index": 0,
                    "page_number": 1,
                    "parser_signature": "test",
                    "preview_url": "/preview/x",
                }
            ]
        },
    )
    recent = _fake_message("user", "recent question")
    preparer = ChatStreamPreparer.__new__(ChatStreamPreparer)
    monkeypatch.setattr(
        preparer, "_load_branch_history", lambda sid, pid: [older, recent]
    )
    messages, history_context = preparer.build_conversation_context(
        uuid.uuid4(), "current question", uuid.uuid4()
    )
    contents = [m["content"] for m in messages]
    assert any("Compacted earlier conversation" in c for c in contents)
    assert any("recent question" == c for c in contents)
    assert messages[-1]["content"] == "current question"
    compacted_entry = history_context[0]
    assert compacted_entry["citations"], "citation metadata must survive compaction"
    assert "[2]" in compacted_entry["content"]
    total_chars = sum(len(m["content"]) for m in messages)
    assert total_chars <= settings.CHAT_HISTORY_MAX_CHARS + len(contents[0])
