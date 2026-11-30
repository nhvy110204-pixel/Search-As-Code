from __future__ import annotations

from hashlib import sha256
import logging
from urllib.parse import urlencode

from app.core.logger import service_boundary
from app.schemas.dto.source import SourceRefResponse
from app.services.rag.reranker import SearchHit

logger = logging.getLogger(__name__)


class CitationManager:
    """Build deterministic, public-safe citations from validated search hits."""

    @service_boundary("Build Search Citations")
    def build(self, hits: list[SearchHit]) -> dict[str, SourceRefResponse]:
        citations: dict[str, SourceRefResponse] = {}
        for hit in hits:
            if not hit.chunk_id or not hit.source_digest:
                logger.warning(
                    "Skipping citation without source identity",
                    extra={"document_id": hit.document_id, "chunk_id": hit.chunk_id},
                )
                continue
            if hit.page_index is not None and hit.page_index < 0:
                logger.warning(
                    "Skipping citation with invalid page locator",
                    extra={"document_id": hit.document_id, "chunk_id": hit.chunk_id},
                )
                continue
            try:
                citation_id = self.identity(hit)
                citations[citation_id] = SourceRefResponse(
                    document_id=hit.document_id,
                    chunk_id=hit.chunk_id,
                    source_digest=hit.source_digest,
                    page_index=hit.page_index,
                    parser_signature=hit.parser_signature or "",
                    crop=hit.crop,
                    source_schema_version=hit.source_schema_version,
                )
            except ValueError as exc:
                logger.warning(
                    "Skipping invalid citation metadata",
                    extra={"document_id": hit.document_id, "chunk_id": hit.chunk_id, "error": str(exc)},
                )
        return citations

    @staticmethod
    def identity(hit: SearchHit) -> str:
        if not hit.chunk_id or not hit.source_digest:
            raise ValueError("citation requires chunk_id and source_digest")
        value = "|".join(
            (
                hit.document_id,
                hit.chunk_id,
                hit.source_digest,
                str(hit.page_index),
                repr(hit.crop),
                hit.parser_signature or "",
            )
        )
        return f"cit-{sha256(value.encode('utf-8')).hexdigest()[:24]}"

    @staticmethod
    def preview_url(source_ref: SourceRefResponse) -> str:
        if source_ref.page_index is None:
            return ""
        query = {"source_digest": source_ref.source_digest}
        if source_ref.crop is not None:
            query["crop"] = ",".join(str(value) for value in source_ref.crop)
        return (
            f"/api/v1/source-preview/documents/{source_ref.document_id}/pages/"
            f"{source_ref.page_index}?{urlencode(query)}"
        )
