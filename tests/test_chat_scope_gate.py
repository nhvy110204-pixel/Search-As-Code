"""Scope gate for mode Thường (chat): policy resolution, classifier
parse/fail-open-closed, gate decisions, and the fixed refusal text.

The gateway is a counting fake throughout — no live LLM (mirrors
test_history_followup.py).
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest

from app.services.chat.scope_gate import (
    classify_scope,
    gate_for_turn,
    parse_scope_response,
    resolve_chat_mode_policy,
    scope_refusal_text,
)

HISTORY = [
    {"role": "user", "content": "Quy định nghỉ phép năm nay là gì?"},
    {"role": "assistant", "content": "Nghỉ phép năm: 12 ngày [1]."},
]
BYOK = uuid.uuid4()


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


# --------------------------------------------------------------- policy


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, "doc_creative"),
        ({}, "doc_creative"),
        ({"chat_mode_policy": "off"}, "off"),
        ({"chat_mode_policy": "doc_creative"}, "doc_creative"),
        ({"chat_mode_policy": "research"}, "research"),
        ({"chat_mode_policy": "open"}, "open"),
        ({"chat_mode_policy": " RESEARCH "}, "research"),
        ({"chat_mode_policy": "banana"}, "doc_creative"),
        ({"chat_mode_policy": 42}, "doc_creative"),
        ({"unrelated": "open"}, "doc_creative"),
    ],
)
def test_resolve_policy_from_settings_dict(raw, expected):
    assert resolve_chat_mode_policy(raw) == expected


def test_resolve_policy_from_project_entity():
    project = SimpleNamespace(settings={"chat_mode_policy": "research"})
    assert resolve_chat_mode_policy(project) == "research"
    assert resolve_chat_mode_policy(SimpleNamespace(settings=None)) == "doc_creative"
    assert resolve_chat_mode_policy(SimpleNamespace()) == "doc_creative"
    assert resolve_chat_mode_policy(None) == "doc_creative"


# --------------------------------------------------------------- parse


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"scope": "in"}', "in"),
        ('{"scope": "out"}', "out"),
        ('{"scope": "meta"}', "meta"),
        ('{"scope": "IN"}', "in"),
        ('```json\n{"scope": "out"}\n```', "out"),
        ("not json", None),
        ("", None),
        (None, None),
        ('{"scope": "banana"}', None),
        ('{"mode": "in"}', None),
        ('["in"]', None),
    ],
)
def test_parse_scope_response(raw, expected):
    assert parse_scope_response(raw) == expected


# --------------------------------------------------------------- classifier


def _classify(complete, **kwargs):
    return asyncio.run(
        classify_scope(
            content=kwargs.pop("content", "Viết truyện ngắn về mèo."),
            history=kwargs.pop("history", HISTORY),
            project_name=kwargs.pop("project_name", "Quy chế nghỉ phép"),
            policy=kwargs.pop("policy", "doc_creative"),
            complete_fn=complete,
            **kwargs,
        )
    )


@pytest.mark.parametrize(
    "raw,scope,blocked",
    [
        ('{"scope": "in"}', "in", False),
        ('{"scope": "out"}', "out", True),
        ('{"scope": "meta"}', "meta", False),
    ],
)
def test_classify_scope_in_out_meta(raw, scope, blocked):
    complete = _CountingComplete(raw)
    decision = _classify(complete)
    assert decision.scope == scope
    assert decision.blocked is blocked
    assert complete.calls == 1
    # Prompt carries project name, policy, transcript and the latest turn.
    user_msg = complete.messages_seen[-1]["content"]
    assert "Quy chế nghỉ phép" in user_msg
    assert "doc_creative" in user_msg
    assert "12 ngày" in user_msg
    assert "Viết truyện ngắn về mèo." in user_msg
    assert "scope_classify" not in user_msg  # system prompt lives in msg 0
    assert '"scope": "in|out|meta"' in complete.messages_seen[0]["content"]


def test_classify_scope_includes_document_titles_capped():
    complete = _CountingComplete('{"scope": "in"}')
    titles = [f"doc-{i}.md" for i in range(25)]
    decision = _classify(complete, document_titles=titles)
    assert decision.scope == "in"
    user_msg = complete.messages_seen[-1]["content"]
    assert "Project documents:" in user_msg
    assert "- doc-0.md" in user_msg
    assert "- doc-19.md" in user_msg
    assert "doc-20.md" not in user_msg


def test_classify_scope_provider_failure_fail_closed_on_platform_key():
    complete = _CountingComplete(exc=RuntimeError("provider down"))
    decision = _classify(complete, effective_key_id=None)
    assert decision.blocked is True
    assert decision.scope == "out"
    assert decision.reason == "classifier_failed_closed"


def test_classify_scope_provider_failure_fail_open_on_byok():
    complete = _CountingComplete(exc=RuntimeError("provider down"))
    decision = _classify(complete, effective_key_id=BYOK)
    assert decision.blocked is False
    assert decision.scope == "in"
    assert decision.reason == "classifier_failed_open"


def test_classify_scope_parse_failure_fail_closed_on_platform_key():
    complete = _CountingComplete("I think this is fine!")
    decision = _classify(complete, effective_key_id=None)
    assert decision.blocked is True
    assert decision.reason == "classifier_failed_closed"


def test_classify_scope_parse_failure_fail_open_on_byok():
    complete = _CountingComplete('{"scope": "banana"}')
    decision = _classify(complete, effective_key_id=BYOK)
    assert decision.blocked is False
    assert decision.reason == "classifier_failed_open"


def test_classify_scope_timeout_fail_closed_on_platform_key():
    complete = _CountingComplete('{"scope": "in"}', delay=0.2)
    decision = _classify(complete, effective_key_id=None, timeout_seconds=0.01)
    assert decision.blocked is True
    assert decision.reason == "classifier_failed_closed"


# --------------------------------------------------------------- gate decisions


def _gate(complete, **kwargs):
    defaults = dict(
        policy="doc_creative",
        gate_enabled=True,
        content="Viết truyện ngắn về mèo.",
        history=HISTORY,
        project_name="Quy chế nghỉ phép",
        complete_fn=complete,
        effective_key_id=None,
    )
    defaults.update(kwargs)
    return asyncio.run(gate_for_turn(**defaults))


def test_gate_policy_off_blocks_without_calling_classifier():
    complete = _CountingComplete('{"scope": "in"}')
    decision = _gate(complete, policy="off")
    assert decision.blocked is True
    assert decision.reason == "policy_off"
    assert complete.calls == 0


def test_gate_policy_open_skips_gate_without_calling_classifier():
    complete = _CountingComplete('{"scope": "out"}')
    decision = _gate(complete, policy="open")
    assert decision.blocked is False
    assert complete.calls == 0


def test_gate_disabled_skips_classifier_without_calling_llm():
    complete = _CountingComplete('{"scope": "out"}')
    decision = _gate(complete, gate_enabled=False)
    assert decision.blocked is False
    assert complete.calls == 0


def test_gate_out_of_scope_blocks():
    # prepare_stream maps blocked=True -> followup_mode="scope_blocked";
    # the stream then emits scope_refusal_text(policy) with no LLM call.
    complete = _CountingComplete('{"scope": "out"}')
    decision = _gate(complete)
    assert decision.blocked is True
    assert decision.scope == "out"
    assert decision.reason == "out_of_scope"
    assert complete.calls == 1


def test_gate_meta_passes():
    complete = _CountingComplete('{"scope": "meta"}')
    decision = _gate(
        complete,
        content="Tôi vừa hỏi gì?",
        policy="research",
        effective_key_id=BYOK,
    )
    assert decision.blocked is False
    assert decision.scope == "meta"
    assert complete.calls == 1


def test_gate_in_scope_passes():
    complete = _CountingComplete('{"scope": "in"}')
    decision = _gate(
        complete,
        content="Viết ví dụ minh họa dựa trên quy định nghỉ phép trong tài liệu.",
    )
    assert decision.blocked is False
    assert decision.scope == "in"


# --------------------------------------------------------------- refusal text


def test_refusal_text_doc_creative_is_fixed_and_mentions_document_mode():
    text = scope_refusal_text("doc_creative")
    assert text == scope_refusal_text("doc_creative")  # deterministic, no LLM
    assert "Mode Thường" in text
    assert "tài liệu của project" in text
    assert "mode Tài liệu" in text
    assert "nghiên cứu web" not in text


def test_refusal_text_research_mentions_web_research():
    text = scope_refusal_text("research")
    assert "nghiên cứu web" in text
    assert "mode Tài liệu" in text


def test_refusal_text_off_says_mode_disabled():
    text = scope_refusal_text("off")
    assert "đang tắt" in text
    assert "mode Tài liệu" in text
