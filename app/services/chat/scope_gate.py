"""Scope gate for mode Thường (``chat`` / FREE_LOOP).

Mode Thường is a free loop, so unlike the grounded Tài liệu pipeline it
has no facet planner to keep it on-topic. The per-project policy in
``projects.settings["chat_mode_policy"]`` bounds what a Thường turn may
do, and (except for ``open``) one small classifier call checks the latest
message against that scope before the free loop starts:

* ``meta`` — about the conversation itself; always allowed.
* ``in``   — related to the project's documents/topic, including creative
  work *on* the documents; with policy ``research`` also web-research
  questions on the project topic.
* ``out``  — unrelated to the project; the turn is scope-blocked and the
  stream answers with a fixed refusal (no LLM call).

Failure policy (the classifier must never silently widen the scope on
platform keys): any provider/parse/timeout failure is **fail-closed**
(blocked) when the turn uses the platform key, and **fail-open**
(allowed) when the user pays with their own BYOK key
(``effective_key_id`` is not None) — a BYOK user's broken classifier must
not brick their own key, while platform spend stays bounded to scope.

The tool/system-prompt tightening inside the free loop
(``app/services/agent/runtime/loop.py``) is a second line of defence; this
gate is the first and decides whether the loop runs at all.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from app.config.settings import settings
from app.services.agent.prompts import load_prompt
from app.services.chat.followup import build_recent_transcript

logger = logging.getLogger(__name__)

# A ``complete`` callable: messages (OpenAI-style dicts) -> raw model text.
CompleteFn = Callable[[list[dict[str, str]]], Awaitable[str]]

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

#: Valid ``projects.settings["chat_mode_policy"]`` values.
CHAT_MODE_POLICIES = frozenset({"off", "doc_creative", "research", "open"})
DEFAULT_CHAT_MODE_POLICY = "doc_creative"

#: Tool names removed from the FREE_LOOP model-visible schemas per policy
#: (the loop applies this after composing schemas; sandbox is always out
#: unless the policy is ``open`` — see loop.py). Canonical dotted names.
POLICY_EXCLUDED_TOOLS: dict[str, frozenset[str]] = {
    "doc_creative": frozenset({"sandbox.exec", "web.search", "web.fetch"}),
    "research": frozenset({"sandbox.exec", "web.fetch"}),
    "open": frozenset(),
    "off": frozenset({"sandbox.exec", "web.search", "web.fetch"}),
}


def resolve_chat_mode_policy(project_or_settings: Any) -> str:
    """Policy from a Project entity or a raw settings mapping.

    Missing/invalid values fall back to ``doc_creative`` so an untouched
    project gets the bounded-default behaviour, never the open one.
    """
    raw_settings: Any = None
    if isinstance(project_or_settings, dict):
        raw_settings = project_or_settings
    elif project_or_settings is not None:
        raw_settings = getattr(project_or_settings, "settings", None)
    value: Any = None
    if isinstance(raw_settings, dict):
        value = raw_settings.get("chat_mode_policy")
    normalized = str(value or "").strip().lower()
    return normalized if normalized in CHAT_MODE_POLICIES else DEFAULT_CHAT_MODE_POLICY


@dataclass(frozen=True)
class ScopeDecision:
    scope: str = "in"  # "in" | "out" | "meta"
    blocked: bool = False
    reason: str | None = None  # out_of_scope | policy_off | classifier_failed_closed/open


def parse_scope_response(raw: str | None) -> str | None:
    """Strict-JSON parse; anything malformed returns ``None``."""
    if not raw or not str(raw).strip():
        return None
    match = _JSON_OBJECT_RE.search(str(raw))
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    scope = str(payload.get("scope") or "").strip().lower()
    return scope if scope in {"in", "out", "meta"} else None


def scope_refusal_text(policy: str) -> str:
    """Fixed refusal for a scope-blocked Thường turn (never LLM-generated)."""
    if policy == "off":
        return (
            "Mode Thường hiện đang tắt cho project này nên mình chưa xử lý yêu cầu này được. "
            "Bạn có thể dùng mode Tài liệu để hỏi đáp dựa trên tài liệu của project, "
            "hoặc chọn một project phù hợp hơn."
        )
    research_note = (
        " và nghiên cứu web liên quan đến chủ đề của project"
        if policy == "research"
        else ""
    )
    return (
        "Yêu cầu này nằm ngoài phạm vi của project nên mình chưa xử lý trong mode Thường được. "
        f"Mode Thường chỉ hỗ trợ sáng tạo trên tài liệu của project{research_note}, và các câu hỏi về chính cuộc trò chuyện này. "
        "Bạn có thể thử lại với nội dung gắn với tài liệu của project, "
        "dùng mode Tài liệu để tra cứu và trích dẫn tài liệu, "
        "hoặc mở project phù hợp hơn với chủ đề của câu hỏi."
    )


async def classify_scope(
    *,
    content: str,
    history: list[dict[str, Any]] | None,
    project_name: str | None,
    policy: str,
    complete_fn: CompleteFn,
    effective_key_id: uuid.UUID | str | None = None,
    timeout_seconds: float | None = None,
    document_titles: list[str] | None = None,
) -> ScopeDecision:
    """One small LLM call classifying a Thường turn against project scope.

    Never raises: provider, timeout and parse failures degrade by the
    fail-closed (platform key) / fail-open (BYOK) rule in the module
    docstring. Every decision is logged like the follow-up classifier.
    """
    transcript = build_recent_transcript(history)
    titles = [str(t).strip() for t in (document_titles or []) if str(t).strip()][:20]
    documents_block = (
        "\n".join(f"- {title}" for title in titles) if titles else "(no document titles listed)"
    )
    timeout = timeout_seconds
    if timeout is None:
        timeout = float(getattr(settings, "HISTORY_SCOPE_TIMEOUT_SECONDS", 10.0) or 10.0)
    messages = [
        {"role": "system", "content": load_prompt("scope_classify_system.txt")},
        {
            "role": "user",
            "content": (
                f"Project name: {project_name or '(unnamed project)'}\n"
                f"Project scope policy: {policy}\n"
                f"Project documents:\n{documents_block}\n\n"
                f"Recent conversation:\n{transcript or '(no prior conversation)'}\n\n"
                f"Latest user message: {content}"
            ),
        },
    ]
    try:
        raw = await asyncio.wait_for(complete_fn(messages), timeout=timeout)
    except Exception:
        logger.warning(
            "Scope classification failed policy=%s byok=%s",
            policy,
            effective_key_id is not None,
            exc_info=True,
        )
        return _failure_decision(effective_key_id)
    scope = parse_scope_response(raw)
    if scope is None:
        logger.warning(
            "Scope classification unparsable policy=%s byok=%s raw=%r",
            policy,
            effective_key_id is not None,
            str(raw)[:200],
        )
        return _failure_decision(effective_key_id)
    decision = ScopeDecision(
        scope=scope,
        blocked=scope == "out",
        reason="out_of_scope" if scope == "out" else None,
    )
    logger.info(
        "Scope classification scope=%s blocked=%s reason=%s policy=%s",
        decision.scope,
        decision.blocked,
        decision.reason,
        policy,
    )
    return decision


def _failure_decision(effective_key_id: uuid.UUID | str | None) -> ScopeDecision:
    if effective_key_id is not None:
        # BYOK: the user pays for their own key; a broken classifier must
        # not brick the turn -> fail open.
        return ScopeDecision(scope="in", blocked=False, reason="classifier_failed_open")
    # Platform key: unbounded spend on an unclassifiable turn is exactly
    # what the gate exists to prevent -> fail closed.
    return ScopeDecision(scope="out", blocked=True, reason="classifier_failed_closed")


async def gate_for_turn(
    *,
    policy: str,
    gate_enabled: bool,
    content: str,
    history: list[dict[str, Any]] | None,
    project_name: str | None,
    complete_fn: CompleteFn,
    effective_key_id: uuid.UUID | str | None = None,
    timeout_seconds: float | None = None,
    document_titles: list[str] | None = None,
) -> ScopeDecision:
    """Decide whether a Thường turn is scope-blocked, without calling the
    classifier when the policy/setting already decides.

    * ``open`` — never blocked, classifier not called.
    * ``off`` — always blocked (mode Thường disabled for the project),
      classifier not called. This is enforced even when the classifier
      gate setting is off: ``HISTORY_SCOPE_GATE_ENABLED`` only switches
      the classifier call, not the project's own on/off policy.
    * gate disabled (other policies) — allowed, classifier not called.
    * otherwise — one classifier call via :func:`classify_scope`.
    """
    normalized = policy if policy in CHAT_MODE_POLICIES else DEFAULT_CHAT_MODE_POLICY
    if normalized == "open":
        logger.info("Scope gate skipped policy=open")
        return ScopeDecision(scope="in", blocked=False)
    if normalized == "off":
        logger.info("Scope gate blocked policy=off")
        return ScopeDecision(scope="out", blocked=True, reason="policy_off")
    if not gate_enabled:
        logger.info("Scope gate disabled by setting policy=%s", normalized)
        return ScopeDecision(scope="in", blocked=False)
    return await classify_scope(
        content=content,
        history=history,
        project_name=project_name,
        policy=normalized,
        complete_fn=complete_fn,
        effective_key_id=effective_key_id,
        timeout_seconds=timeout_seconds,
        document_titles=document_titles,
    )


__all__ = [
    "CHAT_MODE_POLICIES",
    "DEFAULT_CHAT_MODE_POLICY",
    "POLICY_EXCLUDED_TOOLS",
    "CompleteFn",
    "ScopeDecision",
    "classify_scope",
    "gate_for_turn",
    "parse_scope_response",
    "resolve_chat_mode_policy",
    "scope_refusal_text",
]
