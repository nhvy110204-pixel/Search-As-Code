"""Map native AgentEvents onto the public SSE contract (Phase 3).

The adapter is a pure translator: native ``AgentEvent`` types use the exact
SSE event names (`agent.plan`, `message.delta`, …) and payloads mirror the
legacy graph-event mapping key-for-key so the frontend sees no contract
change. Internal bookkeeping events (prefixed ``run.``) are
not SSE and map to nothing.
"""
from __future__ import annotations

import re
from typing import Any

from app.services.agent.runtime.sse_payloads import safe_debug_text
from app.services.agent.runtime.stream_bus import AgentEvent

# Event types whose payload is already a complete public payload.
_PASSTHROUGH_TYPES = {
    "message.created",
    "agent.plan",
    "agent.code",
    "agent.executing",
    "agent.sandbox_output",
    "agent.debugging",
    "agent.thinking",
    "agent.validating_citations",
    "agent.retrieval",
    # Lát J: the turn pauses for the user (plan review / ask_user); the
    # client renders a takeover from these events and answers them.
    "plan.review",
    # Sandbox approval gate (capability routing Đợt 3): dormant unless
    # SANDBOX_APPROVAL_ENABLED is on for a sandbox-gated mode.
    "sandbox.approval",
    "agent.question",
    "message.delta",
    "message.reset",
    "message.done",
    "error",
}

# Types that must never receive an injected message_id: agent.retrieval
# carries the citation payload verbatim (matching the legacy mapping exactly).
_NO_MESSAGE_ID_TYPES = {"agent.retrieval"}


def _sanitize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Apply the standard debug-text scrubbing to an SSE payload."""
    cleaned = dict(payload)
    for key in ("stdout", "stderr"):
        if key in cleaned:
            cleaned[key] = safe_debug_text(cleaned[key])
    if "code" in cleaned and isinstance(cleaned["code"], str):
        cleaned["code"] = safe_debug_text(cleaned["code"])
    return cleaned


class SACEventAdapter:
    """Translate ``AgentEvent`` -> public SSE event dicts.

    No ``@service_boundary`` here on purpose: this is a pure, per-event
    translator called inside the owning service boundary
    (``stream_events``); decorating every adapt() call would flood logs.
    """

    def __init__(self, streamer: Any, message_id: str, *, first_event_id: int = 1) -> None:
        self.streamer = streamer
        self.message_id = str(message_id)
        self.next_event_id = int(first_event_id)
        # Invariant tracking: message.delta is only emitted after the
        # citation validator completed (the runner guarantees this; the
        # adapter asserts it in tests by construction order).
        self.citation_validated = False

    def adapt(self, event: AgentEvent) -> list[dict[str, str]]:
        if event.type not in _PASSTHROUGH_TYPES:
            return []
        payload = _sanitize_payload(dict(event.payload or {}))
        if event.type not in _NO_MESSAGE_ID_TYPES and "message_id" not in payload:
            payload["message_id"] = self.message_id
        if (
            event.type == "agent.validating_citations"
            and payload.get("status") == "completed"
        ):
            self.citation_validated = True
        return [self._emit(event.type, payload)]

    def adapt_many(self, events: Any) -> list[dict[str, str]]:
        mapped: list[dict[str, str]] = []
        for event in events:
            mapped.extend(self.adapt(event))
        return mapped

    def _emit(self, name: str, payload: dict[str, Any]) -> dict[str, str]:
        result = self.streamer._create_event(self.next_event_id, name, payload)
        self.next_event_id += 1
        return result

    # -- convenience constructors used by the runner -------------------------
    @staticmethod
    def make_event(
        run_id: str, seq: int, event_type: str, payload: dict[str, Any]
    ) -> AgentEvent:
        return AgentEvent(
            seq=seq, run_id=str(run_id), type=event_type, payload=payload
        )


_CITATION_MARKER = re.compile(r"\[(?:\d+|cit-[0-9a-f]{24})\]")


def has_citation_marker(answer: str) -> bool:
    return bool(_CITATION_MARKER.search(answer or ""))


__all__ = ["SACEventAdapter", "has_citation_marker", "safe_debug_text"]
