"""Translate LangGraph lifecycle events into the public chat SSE contract."""

import time
from typing import Any

from app.services.chat.streamer import extract_text_content

from app.services.agent.runtime.sse_payloads import (  # noqa: F401  (re-exported for compatibility)
    hit_matches_evidence,
    retrieval_event_payload,
    safe_debug_text,
)


class SACGraphStreamer:
    """Translate live LangGraph token events into the chat SSE contract."""

    def __init__(self, streamer: Any, message_id: str, event_id: int) -> None:
        self.streamer = streamer
        self.message_id = message_id
        self.next_event_id = event_id
        self.node_start_times: dict[str, float] = {}
        self.pending_finalizer_content: list[str] = []
        self.validated_finalizer_content: list[str] = []
        self.has_validated_answer = False
        self.first_content_at: float | None = None

    def _event(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        result = self.streamer._create_event(self.next_event_id, name, payload)
        self.next_event_id += 1
        return result

    def _buffer_finalizer_content(self, content: str) -> None:
        if content and self.first_content_at is None:
            self.first_content_at = time.perf_counter()
        self.pending_finalizer_content.append(content)

    def take_validated_answer_chunks(self, answer: str) -> list[str]:
        buffered = self.validated_finalizer_content
        if "".join(buffered) != answer:
            buffered = [answer] if answer else []
        self.validated_finalizer_content = []
        return buffered

    def map_event(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        mapped: list[dict[str, Any]] = []
        event_name = event.get("event")
        metadata = event.get("metadata", {})
        node_name = metadata.get("langgraph_node") if isinstance(metadata, dict) else None

        if event_name == "on_chain_start" and node_name:
            self.node_start_times[node_name] = time.perf_counter()
            if node_name == "finalizer":
                self.pending_finalizer_content = []
                self.validated_finalizer_content = []
                mapped.append(self._event("agent.thinking", {
                    "message_id": self.message_id,
                    "status": "started",
                    "content": "Đang soạn câu trả lời từ tài liệu truy xuất...",
                }))
            else:
                event_names = {
                    "planner": "agent.plan",
                    "reasoner": "agent.code",
                    "executor": "agent.executing",
                    "citation_validator": "agent.validating_citations",
                }
                if node_name in event_names:
                    mapped.append(self._event(event_names[node_name], {
                        "message_id": self.message_id, "status": "started"
                    }))

        elif event_name == "on_chain_end" and node_name:
            started_at = self.node_start_times.get(node_name, time.perf_counter())
            duration_ms = int((time.perf_counter() - started_at) * 1000)
            output = event.get("data", {}).get("output", {})
            if not isinstance(output, dict):
                return mapped
            if node_name == "planner":
                mapped.append(self._event("agent.plan", {
                    "message_id": self.message_id, "status": "completed",
                    "content": "Đang tìm và đối chiếu tài liệu...",
                    "duration_ms": duration_ms,
                }))
            elif node_name == "finalizer":
                final_answer = output.get("final_answer") or ""
                buffered_text = "".join(self.pending_finalizer_content)
                if final_answer != buffered_text:
                    if buffered_text and final_answer.startswith(buffered_text):
                        self._buffer_finalizer_content(
                            final_answer[len(buffered_text):]
                        )
                    else:
                        self.pending_finalizer_content = (
                            [final_answer] if final_answer else []
                        )
            elif node_name == "reasoner":
                mapped.append(self._event("agent.code", {
                    "message_id": self.message_id, "status": "completed",
                    "code": output.get("_pending_code") or "", "duration_ms": duration_ms,
                }))
            elif node_name == "executor":
                turns = output.get("turns", [])
                last_turn = turns[-1] if turns else {}
                mapped.append(self._event("agent.sandbox_output", {
                    "message_id": self.message_id,
                    "stdout": safe_debug_text(last_turn.get("stdout", "")),
                    "stderr": safe_debug_text(last_turn.get("stderr", "")),
                    "exit_code": last_turn.get("returncode", 0),
                    "duration_ms": duration_ms,
                }))
            elif node_name == "execution_validator":
                turns = output.get("turns", [])
                if turns and turns[-1].get("returncode", 0) != 0:
                    mapped.append(self._event("agent.debugging", {
                        "message_id": self.message_id, "retry_count": len(turns),
                        "status": "retrying",
                    }))
            elif node_name == "citation_validator":
                unverified = output.get("unverified_claims")
                if unverified:
                    self.pending_finalizer_content = []
                    mapped.append(self._event("agent.debugging", {
                        "message_id": self.message_id,
                        "retry_count": output.get("citation_retry_counter", 1),
                        "status": "retrying",
                    }))
                else:
                    verified_content = output.get("final_answer")
                    if not isinstance(verified_content, str):
                        verified_content = "".join(self.pending_finalizer_content)
                    mapped.append(self._event("agent.validating_citations", {
                        "message_id": self.message_id,
                        "status": "completed",
                    }))
                    buffered = self.pending_finalizer_content
                    if "".join(buffered) != verified_content:
                        buffered = [verified_content] if verified_content else []
                    self.validated_finalizer_content = buffered
                    self.pending_finalizer_content = []
                    self.has_validated_answer = True
        elif event_name in {"on_llm_stream", "on_chat_model_stream"}:
            chunk = event.get("data", {}).get("chunk", "")
            if hasattr(chunk, "content"):
                chunk = chunk.content
            elif isinstance(chunk, dict):
                chunk = chunk.get("content", "")
            chunk = extract_text_content(chunk)
            if not isinstance(chunk, str) or not chunk:
                return mapped

            if node_name == "finalizer":
                self._buffer_finalizer_content(chunk)
        return mapped
