from __future__ import annotations

import re
from typing import Any

from app.services.agent.runtime.sse_payloads import safe_debug_text
from app.services.agent.runtime.stream_bus import AgentEvent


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

    "plan.review",

    "sandbox.approval",
    "agent.question",
    "message.delta",
    "message.reset",
    "message.done",
    "error",
}


_NO_MESSAGE_ID_TYPES = {"agent.retrieval"}


def _sanitize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(payload)
    for key in ("stdout", "stderr"):
        if key in cleaned:
            cleaned[key] = safe_debug_text(cleaned[key])
    if "code" in cleaned and isinstance(cleaned["code"], str):
        cleaned["code"] = safe_debug_text(cleaned["code"])
    return cleaned


class SACEventAdapter:
    def __init__(self, streamer: Any, message_id: str, *, first_event_id: int = 1) -> None:
        self.streamer = streamer
        self.message_id = str(message_id)
        self.next_event_id = int(first_event_id)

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
