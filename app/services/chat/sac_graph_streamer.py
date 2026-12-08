"""Translate LangGraph lifecycle events into the public chat SSE contract."""

import math
import re
import time
from typing import Any

from app.schemas.dto.source import EvidenceRecord
from app.services.chat.streamer import extract_text_content

_SECRET_TEXT_PATTERN = re.compile(
    r"(?i)\b(?:bearer\s+)[A-Za-z0-9._~+/-]+=*|"
    r"\bsk-[A-Za-z0-9_-]{12,}\b|"
    r"\bAKIA[A-Z0-9]{16}\b|"
    r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b|"
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b|"
    r"\b(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*\S+"
)
_PRIVATE_PATH_PATTERN = re.compile(
    r"(?i)(?<![\w])(?:[a-z]:\\(?:[^\s\\]+\\)*[^\s\\]*|"
    r"\\\\[^\s\\]+\\[^\s\\]+(?:\\[^\s\\]+)*|"
    r"/(?!/)(?:[a-z0-9._-]+/)+[a-z0-9._-]+)"
)


def safe_debug_text(value: Any, limit: int = 2000) -> str:
    text = str(value or "")
    text = _SECRET_TEXT_PATTERN.sub("[redacted]", text)
    text = _PRIVATE_PATH_PATTERN.sub("[path redacted]", text)
    return text[:limit]


def retrieval_event_payload(
    evidence: EvidenceRecord, *, title: str, score: Any, snippet: str
) -> dict[str, Any]:
    safe_title = str(title).replace("\\", "/").rsplit("/", 1)[-1].strip()
    safe_title = _SECRET_TEXT_PATTERN.sub("[redacted]", safe_title) or "Source document"
    safe_snippet = _SECRET_TEXT_PATTERN.sub("[redacted]", snippet[:250])
    safe_snippet = _PRIVATE_PATH_PATTERN.sub("[path redacted]", safe_snippet)
    safe_image_refs = [
        ref for ref in evidence.image_refs
        if isinstance(ref, str) and ref and "/" not in ref and "\\" not in ref
    ]
    payload: dict[str, Any] = {
        "id": evidence.evidence_id,
        "evidence_id": evidence.evidence_id,
        "evidence_index": evidence.evidence_index,
        "document_id": str(evidence.document_id),
        "chunk_id": str(evidence.chunk_id),
        "page_number": evidence.page_number,
        "crop": list(evidence.crop) if evidence.crop is not None else None,
        "preview_url": evidence.preview_url,
        "source_digest": evidence.source_digest,
        "title": safe_title,
        "file_name": safe_title,
        "snippet": safe_snippet,
        "asset_type": evidence.asset_type,
        "image_refs": safe_image_refs,
    }
    if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
        payload["score"] = score
    return payload


def hit_matches_evidence(hit: dict[str, Any], evidence: EvidenceRecord) -> bool:
    metadata = hit.get("metadata")
    if not isinstance(metadata, dict):
        return False
    page_index = metadata.get("page_index")
    crop = metadata.get("crop")
    expected_crop = list(evidence.crop) if evidence.crop is not None else None
    return (
        str(metadata.get("document_id") or "") == str(evidence.document_id)
        and str(metadata.get("chunk_id") or "") == str(evidence.chunk_id)
        and metadata.get("source_digest") == evidence.source_digest
        and type(page_index) is int
        and page_index == evidence.page_index
        and crop == expected_crop
        and metadata.get("parser_signature") == evidence.parser_signature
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
