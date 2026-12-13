import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy import and_, delete, func, or_, select, text, update
from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.sql.elements import ColumnElement

from app.models.document import DocumentChunk
from app.models.document import Document
from app.models.document_chunk_link import DocumentChunkLink
from app.schemas.dto.document_chunk import DocumentChunkCreate, DocumentChunkUpdate
from app.schemas.dto.source import AssetType, SourceRefResponse

from .base import BaseRepository

logger = logging.getLogger(__name__)


class DocumentChunkRepository(
    BaseRepository[
        DocumentChunk,
        DocumentChunkCreate,
        DocumentChunkUpdate,
    ]
):

    def __init__(self, db: Session):
        super().__init__(DocumentChunk, db)

    def get_owned(self, chunk_id: UUID, user_id: UUID) -> Optional[DocumentChunk]:
        query = (
            self._get_query()
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(DocumentChunk.id == chunk_id, Document.user_id == user_id, Document.is_deleted.is_(False))
        )
        return self.db.execute(query).scalar_one_or_none()

    def get_by_embedding_id(
        self,
        embedding_id: UUID,
    ) -> Optional[DocumentChunk]:
    
        return self.get_by(
            embedding_id=embedding_id
        )

    def get_by_document(
        self,
        document_id: UUID,
        skip: int = 0,
        limit: int = 100,
    ) -> List[DocumentChunk]:

        query = (
            self._get_query()
            .where(
                DocumentChunk.document_id == document_id
            )
            .order_by(
                DocumentChunk.chunk_index.asc()
            )
            .offset(skip)
            .limit(limit)
        )

        return self.db.execute(query).scalars().all()

    def get_chunks_by_page(
        self,
        document_id: UUID,
        *,
        page_index: int | None = None,
        page_number: int | None = None,
    ) -> List[DocumentChunk]:
        """Return chunks for one page, using zero-based ``page_index`` canonically."""
        if page_index is None and page_number is None:
            raise ValueError("Either page_index or page_number is required")
        if page_index is not None and page_number is not None:
            raise ValueError("Provide only one page locator")
        if page_number is not None:
            if page_number < 1:
                raise ValueError("page_number must be at least 1")
            page_index = page_number - 1
        if page_index is None or page_index < 0:
            raise ValueError("page_index must be non-negative")

        query = (
            self._get_query()
            .where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.page_index == page_index,
            )
            .order_by(DocumentChunk.chunk_index.asc())
        )
        return self.db.execute(query).scalars().all()

    def get_visual_chunks(
        self,
        document_id: UUID,
        asset_type: AssetType,
    ) -> List[DocumentChunk]:
        """Return visual/table chunks scoped to one document."""
        query = (
            self._get_query()
            .where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.asset_type == asset_type,
            )
            .order_by(DocumentChunk.chunk_index.asc())
        )
        return self.db.execute(query).scalars().all()

    def get_chunks_for_citation(
        self,
        document_id: UUID,
        *,
        chunk_ids: Sequence[UUID] | None = None,
        source_references: Sequence[SourceRefResponse] | None = None,
    ) -> List[DocumentChunk]:
        """Resolve citation references without crossing the document boundary."""
        requested_ids = set(chunk_ids or ())
        source_conditions: list[ColumnElement[bool]] = []
        for reference in source_references or ():
            if reference.document_id != document_id:
                raise ValueError("Citation source reference belongs to another document")
            if reference.chunk_id is not None:
                requested_ids.add(reference.chunk_id)
            else:
                condition: list[ColumnElement[bool]] = [
                    DocumentChunk.source_digest == reference.source_digest,
                ]
                if reference.page_index is not None:
                    condition.append(DocumentChunk.page_index == reference.page_index)
                source_conditions.append(and_(*condition))

        if not requested_ids and not source_conditions:
            return []

        citation_conditions: list[ColumnElement[bool]] = []
        if requested_ids:
            citation_conditions.append(DocumentChunk.id.in_(requested_ids))
        citation_conditions.extend(source_conditions)
        query = (
            self._get_query()
            .where(
                DocumentChunk.document_id == document_id,
                or_(*citation_conditions),
            )
            .order_by(DocumentChunk.chunk_index.asc())
        )
        return self.db.execute(query).scalars().all()

    def get_chunks_by_ids(
        self,
        chunk_ids: Sequence[UUID],
    ) -> List[DocumentChunk]:
        """Return chunks by id in one batch query (caller checks identity)."""
        unique_ids = list(dict.fromkeys(chunk_ids))
        if not unique_ids:
            return []
        query = self._get_query().where(DocumentChunk.id.in_(unique_ids))
        return list(self.db.execute(query).scalars().all())

    def get_chunk_count_by_document(
        self,
        document_id: UUID,
    ) -> int:
        
        return self.count(
            filters={
                "document_id": document_id
            }
        )

    def delete_by_document(
        self,
        document_id: UUID,
        hard: bool = False,
    ) -> int:

        if hard:
            stmt = delete(DocumentChunk).where(
                DocumentChunk.document_id == document_id
            )

        else:
            stmt = (
                update(DocumentChunk)
                .where(
                    DocumentChunk.document_id == document_id,
                    DocumentChunk.is_deleted.is_(False),
                )
                .values(
                    is_deleted=True,
                    deleted_at=func.now(),
                )
            )

        result = self.db.execute(stmt)

        self.db.flush()

        return result.rowcount or 0

    def get_unlinked_chunks_by_document_except(
        self,
        document_id: UUID,
        keep_chunk_ids: Sequence[UUID],
    ) -> List[DocumentChunk]:
        query = (
            select(DocumentChunk)
            .outerjoin(
                DocumentChunkLink,
                and_(
                    DocumentChunkLink.chunk_id == DocumentChunk.id,
                    DocumentChunkLink.is_deleted.is_(False),
                ),
            )
            .where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.is_deleted.is_(False),
                DocumentChunkLink.id.is_(None),
            )
        )
        if keep_chunk_ids:
            query = query.where(DocumentChunk.id.not_in(keep_chunk_ids))
        return list(self.db.execute(query).scalars().all())

    def delete_by_ids(self, chunk_ids: Sequence[UUID]) -> int:
        if not chunk_ids:
            return 0
        result = self.db.execute(
            delete(DocumentChunk).where(DocumentChunk.id.in_(chunk_ids))
        )
        self.db.flush()
        return result.rowcount or 0

    def list_document_chunks(
        self,
        page: int = 1,
        page_size: int = 100,
        filters: Optional[Dict[str, Any]] = None,
        user_id: UUID | None = None,
    ) -> tuple[list[DocumentChunk], int]:
        """Paginate document chunks. Returns (chunks, total)."""
        query = select(DocumentChunk)
        if user_id is not None:
            query = query.join(Document, Document.id == DocumentChunk.document_id).where(
                Document.user_id == user_id,
                Document.is_deleted.is_(False),
            )

        if filters:
            if "document_id" in filters and filters["document_id"] is not None:
                query = query.filter(DocumentChunk.document_id == filters["document_id"])

        count_query = select(func.count()).select_from(query.order_by(None).subquery())
        total = self.db.execute(count_query).scalar() or 0

        query = query.order_by(DocumentChunk.chunk_index.asc())
        query = query.offset((page - 1) * page_size).limit(page_size)
        results = self.db.execute(query).scalars().all()

        return list(results), total

    def find_by_chunk_hash(
        self,
        chunk_hash: str,
        document_id: Optional[UUID] = None,
    ) -> Optional[DocumentChunk]:
        """Tìm chunk theo hash; giới hạn theo document khi biết document_id."""
        query = select(DocumentChunk).where(
            DocumentChunk.chunk_hash == chunk_hash,
            DocumentChunk.is_deleted.is_(False)
        )
        if document_id is not None:
            query = query.where(DocumentChunk.document_id == document_id)
            return self.db.execute(query).scalar_one_or_none()
        return self.db.execute(query.limit(1)).scalar_one_or_none()

    def insert_chunk_if_not_exists(self, chunk_data: Dict[str, Any]) -> Tuple[DocumentChunk, bool]:
        chunk_hash = chunk_data["chunk_hash"]
        document_id = chunk_data["document_id"]
        valid_cols = set(DocumentChunk.__table__.columns.keys())
        sanitized_data = {k: v for k, v in chunk_data.items() if k in valid_cols}

        stmt = insert(DocumentChunk).values(sanitized_data)
        stmt = stmt.on_conflict_do_nothing(
            index_elements=["document_id", "chunk_hash"],
            index_where=text("is_deleted IS FALSE"),
        )

        result = self.db.execute(stmt)

        if result.rowcount == 0:
            existing = self.find_by_chunk_hash(chunk_hash, document_id)
            return existing, False
        else:
            new_chunk = self.find_by_chunk_hash(chunk_hash, document_id)
            return new_chunk, True

    def batch_insert_chunks_if_not_exists(self, chunks: List[Dict[str, Any]]) -> List[Tuple[DocumentChunk, bool]]:
        if not chunks:
            return []

        valid_cols = set(DocumentChunk.__table__.columns.keys())
        sanitized_chunks = [
            {k: v for k, v in chunk.items() if k in valid_cols}
            for chunk in chunks
        ]

        results: List[Tuple[DocumentChunk, bool]] = []

        for document_id, document_chunks in self._group_by_document(sanitized_chunks).items():
            stmt = insert(DocumentChunk).values(document_chunks)
            stmt = stmt.on_conflict_do_nothing(
                index_elements=["document_id", "chunk_hash"],
                index_where=text("is_deleted IS FALSE"),
            )
            self.db.execute(stmt)
            self.db.flush()

            unique_hashes = list(dict.fromkeys(chunk["chunk_hash"] for chunk in document_chunks))
            for chunk_hash in unique_hashes:
                chunk = self.find_by_chunk_hash(chunk_hash, document_id)
                if not chunk:
                    logger.warning(
                        "Chunk row missing after insert; document_id=%s chunk_hash=%s",
                        document_id,
                        chunk_hash,
                    )
                    continue
                original_chunk = next(
                    (c for c in document_chunks if c["chunk_hash"] == chunk_hash),
                    None,
                )
                if original_chunk:
                    for field in (
                        "chunk_index",
                        "token_count",
                        "page_number",
                        "page_index",
                        "crop",
                        "asset_type",
                        "image_refs",
                        "source_digest",
                        "parser_signature",
                        "source_schema_version",
                        "meta_data",
                    ):
                        if field in original_chunk:
                            setattr(chunk, field, original_chunk[field])
                results.append((chunk, True))
        self.db.flush()

        return results

    @staticmethod
    def _group_by_document(chunks: List[Dict[str, Any]]) -> Dict[UUID, List[Dict[str, Any]]]:
        grouped: Dict[UUID, List[Dict[str, Any]]] = {}
        for chunk in chunks:
            grouped.setdefault(chunk["document_id"], []).append(chunk)
        return grouped

    def update_embed_status(self, chunk_id: UUID, status: str) -> None:
        stmt = update(DocumentChunk).where(DocumentChunk.id == chunk_id).values(embed_status=status)
        self.db.execute(stmt)
        self.db.flush()

    def update_enriched_content(self, chunk_id: UUID, content: str) -> None:
        stmt = update(DocumentChunk).where(DocumentChunk.id == chunk_id).values(enriched_content=content)
        self.db.execute(stmt)
        self.db.flush()
