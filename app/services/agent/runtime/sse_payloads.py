"""Pure SSE evidence-payload helpers.

Transport-agnostic pure functions shared by the native loop, the SSE
adapter and the direct-RAG fallback.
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


def public_evidence_citations(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert stored evidence into the same citation shape used by SSE."""
    citations = []
    for raw in records:
        try:
            record = EvidenceRecord.model_validate(raw)
        except (TypeError, ValueError):
            continue
        citations.append(retrieval_event_payload(
            record, title=str(raw.get("title") or raw.get("file_name") or "Source document"),
            score=1.0, snippet="",
        ))
    return citations


def complete_public_citations(
    citations: list[dict[str, Any]], evidence: list[Any],
) -> list[dict[str, Any]]:
    """Keep public titles and restore validated locators missing from retrieval hits."""
    result = list(citations)
    indexes = {item.get("evidence_index") for item in result if isinstance(item, dict)}
    records = [
        item.model_dump(mode="json") if hasattr(item, "model_dump") else item
        for item in evidence
    ]
    for item in public_evidence_citations(records):
        if item["evidence_index"] not in indexes:
            result.append(item)
            indexes.add(item["evidence_index"])
    return sorted(result, key=lambda item: item.get("evidence_index", 0))


def retrieval_preview_payload(hit: dict[str, Any]) -> dict[str, Any] | None:
    """Progress preview for a freshly selected (not yet validated) hit.

    Emitted right after the execution validator selects evidence, long
    before the finalizer validates citations. Carries the same locator
    fields as ``retrieval_event_payload`` plus ``preview: True`` so the
    client renders a progress chip without registering it as a citation.
    Returns ``None`` for hits without a usable document/chunk identity.
    """
    metadata = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
    chunk_id = str(metadata.get("chunk_id") or "")
    document_id = str(metadata.get("document_id") or "")
    if not chunk_id or not document_id:
        return None
    raw_title = str(
        hit.get("title")
        or metadata.get("file_name")
        or metadata.get("title")
        or "Source document"
    )
    safe_title = str(raw_title).replace("\\", "/").rsplit("/", 1)[-1].strip()
    safe_title = _SECRET_TEXT_PATTERN.sub("[redacted]", safe_title) or "Source document"
    snippet_raw = " ".join(str(hit.get("content") or "").split())
    safe_snippet = _SECRET_TEXT_PATTERN.sub("[redacted]", snippet_raw[:200])
    safe_snippet = _PRIVATE_PATH_PATTERN.sub("[path redacted]", safe_snippet)
    page_index = metadata.get("page_index")
    page_number = metadata.get("page_number")
    if not isinstance(page_number, int) and isinstance(page_index, int):
        page_number = page_index + 1
    crop_value = metadata.get("crop")
    image_refs = metadata.get("image_refs") if isinstance(metadata.get("image_refs"), list) else []
    payload: dict[str, Any] = {
        "id": chunk_id,
        "evidence_id": chunk_id,
        "evidence_index": 0,
        "document_id": document_id,
        "chunk_id": chunk_id,
        "page_number": page_number,
        "page_index": page_index,
        "crop": list(crop_value) if isinstance(crop_value, (list, tuple)) else None,
        "preview_url": None,
        "source_digest": metadata.get("source_digest"),
        "title": safe_title,
        "file_name": safe_title,
        "snippet": safe_snippet,
        "asset_type": str(metadata.get("asset_type") or "text"),
        "image_refs": [
            ref for ref in image_refs
            if isinstance(ref, str) and ref and "/" not in ref and "\\" not in ref
        ],
        "preview": True,
    }
    score = hit.get("score")
    if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
        payload["score"] = score
    return payload


def _crops_match(left: Any, right: Any) -> bool:
    """Tolerant crop comparison (see ``citation_evidence._crops_match``):
    Postgres JSONB decimal round-trips drift the last ulp vs Qdrant floats,
    so exact equality would never match a real cropped hit."""
    if left is None or right is None:
        return left is None and right is None
    if len(left) != len(right):
        return False
    return all(
        math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)
        for a, b in zip(left, right)
    )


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
        # Legacy Qdrant points may lack crop; CitationEvidenceService fills it
        # from Postgres, so a missing hit crop must not break the match. All
        # identity fields above/below still have to match exactly.
        and (crop is None or _crops_match(crop, expected_crop))
        and metadata.get("parser_signature") == evidence.parser_signature
    )


__all__ = [
    "hit_matches_evidence",
    "retrieval_event_payload",
    "retrieval_preview_payload",
    "safe_debug_text",
]
