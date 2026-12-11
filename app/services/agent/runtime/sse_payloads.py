"""Pure SSE evidence-payload helpers (moved from sac_graph_streamer).

These are transport-agnostic pure functions shared by the LangGraph
streamer, the native loop and the SSE adapter. ``app.services.chat.
sac_graph_streamer`` re-exports them for backward compatibility.
"""
from __future__ import annotations

import math
import re
from typing import Any

from app.schemas.dto.source import EvidenceRecord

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


__all__ = [
    "hit_matches_evidence",
    "retrieval_event_payload",
    "safe_debug_text",
]
