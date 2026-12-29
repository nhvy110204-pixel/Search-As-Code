from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from app.config.settings import settings
from app.services.agent.prompts import load_prompt

logger = logging.getLogger(__name__)


CompleteFn = Callable[[list[dict[str, str]]], Awaitable[str]]

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def history_has_assistant(history: list[dict[str, Any]] | None) -> bool:
    return any(
        isinstance(item, dict)
        and item.get("role") == "assistant"
        and isinstance(item.get("content"), str)
        and bool(item["content"].strip())
        for item in (history or [])
    )


def should_classify(content: str, history: list[dict[str, Any]] | None) -> bool:
    return history_has_assistant(history)


def build_recent_transcript(
    history: list[dict[str, Any]] | None,
    *,
    max_chars: int | None = None,
    max_messages: int = 8,
) -> str:
    limit = max_chars if max_chars is not None else int(
        getattr(settings, "HISTORY_FOLLOWUP_MAX_HISTORY_CHARS", 12000) or 12000
    )
    items = [
        item for item in (history or [])
        if isinstance(item, dict)
        and item.get("role") in {"user", "assistant"}
        and isinstance(item.get("content"), str)
        and item["content"].strip()
    ]
    items = items[-max_messages:] if max_messages else items
    lines = [f"{item['role'].upper()}: {item['content'].strip()}" for item in items]
    transcript = "\n\n".join(lines)
    if len(transcript) > limit and limit > 0:
        transcript = transcript[-limit:]
    return transcript


@dataclass(frozen=True)
class FollowupDecision:
    mode: str = "direct"
    rewritten_query: str | None = None


def parse_followup_response(raw: str | None, *, original: str) -> FollowupDecision:
    if not raw or not str(raw).strip():
        return FollowupDecision()
    match = _JSON_OBJECT_RE.search(str(raw))
    if not match:
        return FollowupDecision()
    try:
        payload = json.loads(match.group(0))
    except (TypeError, ValueError):
        return FollowupDecision()
    if not isinstance(payload, dict):
        return FollowupDecision()
    mode = str(payload.get("mode") or "").strip().lower()
    if mode == "meta":
        return FollowupDecision(mode="meta")
    if mode == "rewrite":
        rewritten = str(payload.get("rewritten_query") or "").strip()
        if rewritten and rewritten.casefold() != (original or "").strip().casefold():
            return FollowupDecision(mode="rewrite", rewritten_query=rewritten)
        return FollowupDecision()
    return FollowupDecision()


async def classify_followup(
    *,
    content: str,
    history: list[dict[str, Any]] | None,
    complete_fn: CompleteFn,
    timeout_seconds: float | None = None,
) -> FollowupDecision:
    transcript = build_recent_transcript(history)
    if not transcript:
        return FollowupDecision()
    timeout = timeout_seconds
    if timeout is None:
        timeout = float(getattr(settings, "HISTORY_FOLLOWUP_TIMEOUT_SECONDS", 15.0) or 15.0)
    messages = [
        {"role": "system", "content": load_prompt("followup_classify_system.txt")},
        {
            "role": "user",
            "content": (
                f"Recent conversation:\n{transcript}\n\n"
                f"Latest user message: {content}"
            ),
        },
    ]
    try:
        raw = await asyncio.wait_for(complete_fn(messages), timeout=timeout)
    except Exception:
        logger.warning(
            "Follow-up classification failed; falling back to direct", exc_info=True
        )
        return FollowupDecision()
    decision = parse_followup_response(raw, original=content)
    logger.info(
        "Follow-up classification mode=%s rewritten_query=%s",
        decision.mode,
        decision.rewritten_query,
    )
    return decision
