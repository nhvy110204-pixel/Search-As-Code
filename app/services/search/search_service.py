from __future__ import annotations

import logging
import math
from typing import Any
from uuid import UUID

from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from app.config.settings import settings
from app.core.logger import service_boundary
from app.core.qdrant import qdrant_manager
from app.models.user import User
from app.rag.embeddings.service import EmbeddingService
from app.schemas.dto.search import (
    ChunkResultDTO,
    FacetBucketDTO,
    FacetGroupDTO,
    SearchAggregationsDTO,
    SearchRequest,
    SearchResponse,
)
from app.services.rag.citation_manager import CitationManager
from app.services.rag.reranker import SearchHit, rerank_hits
from app.services.rag.hybrid_retrieval import lexical_search, reciprocal_rank_fusion

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(
        self,
        uow_factory,
        *,
        embedding_service: EmbeddingService | None = None,
        qdrant=qdrant_manager,
        citation_manager: CitationManager | None = None,
    ):
        self.uow_factory = uow_factory
        self.embedding_service = embedding_service or EmbeddingService()
        self.qdrant = qdrant
        self.citation_manager = citation_manager or CitationManager()

    @service_boundary("Search Knowledge")
    def search_knowledge(
        self,
        payload: SearchRequest,
        current_user: User,
    ) -> SearchResponse:
        limit = max(1, min(int(payload.limit), 100))
        query = (payload.query or "").strip()
        if not query or query == "*":
            return self._legacy_document_results(limit, current_user)

        with self.uow_factory() as uow:
            owned_projects, project_ids = self._owned_projects(uow, current_user.id)
            if not project_ids:
                return self._empty_response()
            candidate_limit = min(
                max(limit * 3, limit),
                max(limit, settings.RERANKER_MAX_CANDIDATES),
            )
            query_vector = self.embedding_service.embed_text(query)
            project_filter = Filter(
                should=[
                    FieldCondition(
                        key="project_id",
                        match=MatchValue(value=str(project_id)),
                    )
                    for project_id in project_ids
                ]
            )
            raw_hits = self.qdrant.search_vectors(
                collection_name=settings.QDRANT_COLLECTION_CHUNKS,
                query_vector=query_vector,
                limit=candidate_limit,
                score_threshold=float(payload.scoreThreshold),
                query_filter=project_filter,
            )
            try:
                lexical_hits = lexical_search(
                    query,
                    project_ids=[str(project_id) for project_id in project_ids],
                    limit=candidate_limit,
                )
                raw_hits = reciprocal_rank_fusion(
                    raw_hits,
                    lexical_hits,
                    limit=candidate_limit,
                )
            except Exception:
                logger.warning("Search lexical retrieval failed; keeping dense candidates", exc_info=True)
            candidates = self._hits_from_qdrant(raw_hits, project_ids)
            reranked = (
                rerank_hits(query, candidates, top_k=limit)
                if settings.RERANKER_ENABLED
                else candidates[:limit]
            )
            citations = self.citation_manager.build(reranked)
            document_meta = self._document_meta(uow, reranked)
            results = [
                self._result_from_hit(hit, citations, document_meta)
                for hit in reranked
                if hit.project_id in {str(project_id) for project_id in project_ids}
            ]
            return SearchResponse(
                results=results,
                aggregations=self._aggregations(results, owned_projects),
            )

    @staticmethod
    def _document_meta(uow, hits: list[SearchHit]) -> dict[str, dict[str, Any]]:
        """Resolve tên file / mime / chủ sở hữu thật của document từ database."""
        document_ids = []
        for hit in hits:
            try:
                document_ids.append(UUID(hit.document_id))
            except ValueError:
                continue
        if not document_ids:
            return {}

        documents = uow.documents.get_by_ids(list(set(document_ids)))
        owner_ids = {document.user_id for document in documents}
        owners = uow.users.get_multi(filters={"id__in": list(owner_ids)}) if owner_ids else []
        owner_by_id = {owner.id: owner for owner in owners}

        meta: dict[str, dict[str, Any]] = {}
        for document in documents:
            owner = owner_by_id.get(document.user_id)
            meta[str(document.id)] = {
                "file_name": document.file_name,
                "mime_type": document.mime_type or "text/plain",
                "owner": str(document.user_id),
                "owner_name": (owner.email or "User").split("@")[0] if owner else None,
                "owner_email": owner.email if owner else None,
                "file_size": document.file_size_bytes or 0,
            }
        return meta

    @staticmethod
    def _owned_projects(uow, user_id: UUID):
        projects, _ = uow.projects.list_projects(
            page=1,
            page_size=1000,
            filters={"owner_user_id": user_id},
        )
        return projects, [project["id"] for project in projects]

    @staticmethod
    def _empty_response() -> SearchResponse:
        return SearchResponse(
            results=[],
            aggregations=SearchAggregationsDTO(),
        )

    @staticmethod
    def _hits_from_qdrant(raw_hits: list[dict], project_ids: list[UUID]) -> list[SearchHit]:
        allowed = {str(project_id) for project_id in project_ids}
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for raw in raw_hits:
            payload = raw.get("payload") or {}
            document_id = str(payload.get("document_id") or "")
            project_id = str(payload.get("project_id") or "")
            content = payload.get("content")
            if project_id not in allowed or not document_id or not isinstance(content, str) or not content.strip():
                continue
            try:
                UUID(document_id)
            except ValueError:
                logger.warning("Skipping Qdrant hit with invalid document identity")
                continue
            embedding_id = str(raw.get("embedding_id") or "")
            chunk_id = payload.get("chunk_id")
            identity = str(chunk_id or embedding_id)
            if not identity or identity in seen:
                continue
            if chunk_id:
                try:
                    UUID(str(chunk_id))
                except ValueError:
                    logger.warning("Skipping Qdrant hit with invalid chunk identity")
                    continue
            seen.add(identity)
            page_index = payload.get("page_index")
            if page_index is not None and (type(page_index) is not int or page_index < 0):
                page_index = None
            page_number = payload.get("page_number")
            if page_index is not None:
                page_number = page_index + 1
            elif type(page_number) is not int or page_number < 1:
                page_number = None
            crop_value = payload.get("crop")
            crop = None
            if isinstance(crop_value, (list, tuple)) and len(crop_value) == 4:
                try:
                    candidate_crop = tuple(float(value) for value in crop_value)
                except (TypeError, ValueError):
                    candidate_crop = None
                if (
                    candidate_crop is not None
                    and all(math.isfinite(value) and 0 <= value <= 1 for value in candidate_crop)
                    and candidate_crop[0] <= candidate_crop[2]
                    and candidate_crop[1] <= candidate_crop[3]
                ):
                    crop = candidate_crop
            image_refs = payload.get("image_refs")
            refs = tuple(str(value) for value in image_refs) if isinstance(image_refs, list) else ()
            try:
                score = float(raw.get("score") or 0.0)
            except (TypeError, ValueError):
                logger.warning("Skipping Qdrant hit with invalid retrieval score")
                continue
            if not math.isfinite(score):
                logger.warning("Skipping Qdrant hit with non-finite retrieval score")
                continue
            try:
                source_schema_version = int(payload.get("source_schema_version") or 1)
            except (TypeError, ValueError):
                source_schema_version = 1
            hits.append(
                SearchHit(
                    embedding_id=embedding_id,
                    document_id=document_id,
                    project_id=project_id,
                    chunk_id=str(chunk_id) if chunk_id else None,
                    content=content,
                    retrieval_score=score,
                    page_index=page_index,
                    page_number=page_number,
                    crop=crop,
                    asset_type=str(payload.get("asset_type") or "text"),
                    image_refs=refs,
                    source_digest=payload.get("source_digest"),
                    parser_signature=payload.get("parser_signature"),
                    source_schema_version=source_schema_version,
                )
            )
        return hits

    @staticmethod
    def _result_from_hit(
        hit: SearchHit,
        citations: dict[str, object],
        document_meta: dict[str, dict[str, Any]] | None = None,
    ) -> ChunkResultDTO:
        citation_id = None
        source_ref = None
        if hit.chunk_id and hit.source_digest:
            citation_id = CitationManager.identity(hit)
            source_ref = citations.get(citation_id)
        meta = (document_meta or {}).get(hit.document_id, {})
        return ChunkResultDTO(
            filename=meta.get("file_name") or hit.document_id,
            mimetype=meta.get("mime_type") or "text/plain",
            page=hit.page_number or 1,
            text=hit.content,
            score=hit.rerank_score if hit.rerank_score is not None else hit.retrieval_score,
            source_url=CitationManager.preview_url(source_ref) if source_ref else None,
            owner=meta.get("owner") or hit.project_id,
            owner_name=meta.get("owner_name"),
            owner_email=meta.get("owner_email"),
            file_size=meta.get("file_size") or 0,
            embedding_model=settings.EMBEDDING_MODEL_NAME,
            embedding_dimensions=settings.EMBEDDING_DIMENSION,
            index=0,
            document_id=UUID(hit.document_id),
            chunk_id=UUID(hit.chunk_id) if hit.chunk_id else None,
            source_digest=hit.source_digest,
            page_index=hit.page_index,
            page_number=hit.page_number,
            crop=hit.crop,
            asset_type=hit.asset_type,
            image_refs=list(hit.image_refs),
            retrieval_score=hit.retrieval_score,
            rerank_score=hit.rerank_score,
            citation_id=citation_id,
            source_ref=source_ref,
        )

    @staticmethod
    def _aggregations(results: list[ChunkResultDTO], projects: list[dict]) -> SearchAggregationsDTO:
        types: dict[str, int] = {}
        for result in results:
            extension = result.filename.rsplit(".", 1)[-1].lower()
            types[extension] = types.get(extension, 0) + 1
        return SearchAggregationsDTO(
            data_sources=FacetGroupDTO(
                buckets=[FacetBucketDTO(key="qdrant", count=len(results))]
            ),
            document_types=FacetGroupDTO(
                buckets=[FacetBucketDTO(key=key, count=value) for key, value in types.items()]
            ),
            connector_types=FacetGroupDTO(
                buckets=[FacetBucketDTO(key="qdrant", count=len(results))]
            ),
        )

    def _legacy_document_results(self, limit: int, current_user: User) -> SearchResponse:
        with self.uow_factory() as uow:
            _, project_ids = self._owned_projects(uow, current_user.id)
            if not project_ids:
                return self._empty_response()
            docs = uow.documents.get_active_documents(limit=limit, project_ids=project_ids)
            owner_ids = {doc.user_id for doc in docs}
            owners = uow.users.get_multi(filters={"id__in": list(owner_ids)}) if owner_ids else []
            owner_by_id = {owner.id: owner for owner in owners}
            results = [
                ChunkResultDTO(
                    filename=doc.file_name,
                    mimetype=doc.mime_type or "text/plain",
                    page=1,
                    text=doc.description or doc.file_name,
                    score=1.0,
                    source_url=doc.file_name,
                    owner=str(doc.user_id),
                    owner_name=(
                        (owner_by_id[doc.user_id].email or "User").split("@")[0]
                        if doc.user_id in owner_by_id
                        else None
                    ),
                    owner_email=owner_by_id[doc.user_id].email if doc.user_id in owner_by_id else None,
                    file_size=doc.file_size_bytes or 0,
                    connector_type="local",
                    embedding_model=settings.EMBEDDING_MODEL_NAME,
                    embedding_dimensions=settings.EMBEDDING_DIMENSION,
                )
                for doc in docs
                if not getattr(doc, "is_deleted", False)
            ]
            return SearchResponse(
                results=results[:limit],
                aggregations=self._aggregations(results[:limit], []),
            )
