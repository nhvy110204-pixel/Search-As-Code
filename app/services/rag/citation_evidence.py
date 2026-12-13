from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import logging
import math
from typing import Any, Callable, Iterator
from uuid import UUID

from app.core.database import SessionLocal
from app.core.logger import service_boundary
from app.core.unit_of_work import UnitOfWork
from app.schemas.dto.source import EvidenceRecord
from app.services.rag.citation_manager import CitationManager
from app.services.rag.reranker import SearchHit
from app.services.rag.source_preview import (
    SourceAssetError,
    SourceDigestMismatchError,
    SourceForbiddenError,
    SourceLocatorError,
    SourceNotFoundError,
    SourcePreviewService,
)
from app.shared.enums import CitationValidationStatus

logger = logging.getLogger(__name__)


def _enum_value(status: CitationValidationStatus) -> str:
    return status.value


_CROP_ABS_TOL = 1e-9


def _crops_match(left: Any, right: Any) -> bool:
    """Compare normalized crops tolerantly.

    Postgres JSONB stores numbers as arbitrary-precision decimals, so a
    float written as ``0.1176470588235294`` round-trips through 17-digit
    decimal text (``0.11764705882352941``) and parses back to an adjacent
    double, while Qdrant keeps the shortest round-trip representation.
    Exact tuple equality therefore rejects every cropped evidence as
    SOURCE_CHANGED. Coordinates are page fractions, so an absolute
    tolerance of 1e-9 still detects any real region change.
    """
    if left is None or right is None:
        return left is None and right is None
    if len(left) != len(right):
        return False
    return all(
        math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=_CROP_ABS_TOL)
        for a, b in zip(left, right)
    )


class CitationEvidenceService:
    def __init__(self, uow_factory: Callable[[], Any]):
        self.uow_factory = uow_factory
        self.citation_manager = CitationManager()

    @staticmethod
    def _raw_search_hit(raw: dict[str, Any]) -> SearchHit:
        metadata = raw.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("retrieved source has no metadata")
        document_id = UUID(str(metadata.get("document_id") or ""))
        chunk_id = UUID(str(metadata.get("chunk_id") or ""))
        project_id = str(metadata.get("project_id") or "")
        digest = metadata.get("source_digest")
        page_index = metadata.get("page_index")
        parser_signature = metadata.get("parser_signature")
        if not isinstance(digest, str) or not isinstance(page_index, int) or isinstance(page_index, bool):
            raise ValueError("retrieved source is missing its digest or page locator")
        if page_index < 0 or not isinstance(parser_signature, str) or not parser_signature:
            raise ValueError("retrieved source has an invalid locator or parser signature")
        crop_value = metadata.get("crop")
        crop = None
        if crop_value is not None:
            if not isinstance(crop_value, (list, tuple)) or len(crop_value) != 4:
                raise ValueError("retrieved source has an invalid crop")
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in crop_value
            ):
                raise ValueError("retrieved source crop coordinates must be numbers")
            crop = tuple(float(value) for value in crop_value)
            if any(not math.isfinite(value) for value in crop):
                raise ValueError("retrieved source crop must be finite")
        image_refs = metadata.get("image_refs")
        if image_refs is not None and (
            not isinstance(image_refs, list) or not all(isinstance(item, str) for item in image_refs)
        ):
            raise ValueError("retrieved source has invalid image references")
        return SearchHit(
            embedding_id=str(raw.get("id") or ""),
            document_id=str(document_id),
            project_id=project_id,
            chunk_id=str(chunk_id),
            content=str(raw.get("content") or ""),
            retrieval_score=float(raw.get("score") or 0.0),
            page_index=page_index,
            page_number=page_index + 1,
            crop=crop,
            asset_type=str(metadata.get("asset_type") or "text"),
            image_refs=tuple(image_refs or ()),
            source_digest=digest,
            parser_signature=parser_signature,
            source_schema_version=int(metadata.get("source_schema_version") or 1),
        )

    @staticmethod
    def _normalize_db_crop(value: Any) -> tuple[float, float, float, float] | None:
        if value is None:
            return None
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            return None
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
            return None
        crop = tuple(float(item) for item in value)
        if any(not math.isfinite(item) for item in crop):
            return None
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            return None
        return crop

    def _fetch_chunks_by_id(
        self,
        missing: list[tuple[int, SearchHit]],
        chunk_ids: list[UUID],
    ) -> dict[str, dict[str, Any]]:
        """Fetch DB chunks for ``chunk_ids`` in one batch query when supported.

        Returns plain snapshots taken inside the UoW block: ORM instances
        expire (and detach) when the unit of work closes, so attributes must
        be read before leaving the ``with`` block.
        """
        try:
            with self.uow_factory() as uow:
                repo = uow.document_chunks
                get_by_ids = getattr(repo, "get_chunks_by_ids", None)
                if callable(get_by_ids):
                    rows = get_by_ids(chunk_ids) or []
                else:
                    rows = []
                    get_for_citation = getattr(repo, "get_chunks_for_citation", None)
                    get_one = getattr(repo, "get", None)
                    if callable(get_for_citation):
                        by_document: dict[str, list[UUID]] = {}
                        for _, hit in missing:
                            if hit.chunk_id:
                                by_document.setdefault(hit.document_id, []).append(UUID(hit.chunk_id))
                        for document_id, ids in by_document.items():
                            rows.extend(
                                get_for_citation(UUID(document_id), chunk_ids=ids) or []
                            )
                    elif callable(get_one):
                        rows = [row for row in (get_one(chunk_id) for chunk_id in chunk_ids) if row is not None]
                    else:
                        return {}
                return {
                    str(getattr(row, "id", "") or ""): {
                        "document_id": getattr(row, "document_id", None),
                        "source_digest": getattr(row, "source_digest", None),
                        "page_index": getattr(row, "page_index", None),
                        "parser_signature": getattr(row, "parser_signature", None),
                        "crop": getattr(row, "crop", None),
                    }
                    for row in rows
                }
        except Exception as exc:
            logger.warning(
                "Unable to fill missing citation crops from database; keeping full-page fallback",
                extra={"missing_count": len(missing), "reason": str(exc)},
            )
            return {}

    def _fill_missing_crops(
        self,
        candidates: list[tuple[int, SearchHit]],
    ) -> list[tuple[int, SearchHit]]:
        """Fill ``crop=None`` hits (stale Qdrant payloads) from Postgres.

        Only chunks whose identity matches the hit are used; otherwise the
        hit keeps ``crop=None`` and downstream rendering falls back to the
        full page, as before.
        """
        missing = [
            (index, hit)
            for index, hit in candidates
            if hit.crop is None and hit.chunk_id
        ]
        if not missing:
            return candidates
        try:
            chunk_ids = list(
                dict.fromkeys(UUID(hit.chunk_id) for _, hit in missing if hit.chunk_id)
            )
        except (TypeError, ValueError):
            return candidates
        if not chunk_ids:
            return candidates
        rows_by_id = self._fetch_chunks_by_id(missing, chunk_ids)
        if not rows_by_id:
            return candidates

        filled: dict[int, SearchHit] = {}
        for index, hit in missing:
            chunk = rows_by_id.get(str(hit.chunk_id))
            if chunk is None:
                continue
            if str(chunk.get("document_id") or "") != str(hit.document_id):
                continue
            db_digest = chunk.get("source_digest")
            if db_digest is not None and db_digest != hit.source_digest:
                continue
            db_page_index = chunk.get("page_index")
            if db_page_index is not None and db_page_index != hit.page_index:
                continue
            db_parser = chunk.get("parser_signature")
            if db_parser and hit.parser_signature and db_parser != hit.parser_signature:
                continue
            db_crop_raw = chunk.get("crop")
            crop = self._normalize_db_crop(db_crop_raw)
            if crop is None:
                if db_crop_raw is not None:
                    logger.debug(
                        "Ignoring invalid citation crop stored in database",
                        extra={"chunk_id": hit.chunk_id, "document_id": hit.document_id},
                    )
                continue
            filled[index] = replace(hit, crop=crop)
            logger.info(
                "Filled missing citation crop from database",
                extra={"chunk_id": hit.chunk_id, "document_id": hit.document_id},
            )
        if not filled:
            return candidates
        return [
            (index, filled.get(index, hit)) for index, hit in candidates
        ]

    @service_boundary("prepare_graph_evidence")
    def prepare_evidence(
        self,
        raw_hits: list[Any],
        *,
        project_id: str | None,
    ) -> tuple[list[EvidenceRecord], list[dict[str, Any]]]:
        candidates: list[tuple[int, SearchHit]] = []
        issues: list[dict[str, Any]] = []
        expected_project_id = str(project_id or "")
        for evidence_index, raw_hit in enumerate(raw_hits, 1):
            if not isinstance(raw_hit, dict):
                logger.warning(
                    "Rejecting graph evidence item with invalid container type",
                    extra={"evidence_index": evidence_index},
                )
                issues.append(
                    {
                        "evidence_index": evidence_index,
                        "status": _enum_value(CitationValidationStatus.INVALID_REFERENCE),
                        "reason": "Evidence item must be an object",
                    }
                )
                continue
            try:
                hit = self._raw_search_hit(raw_hit)
                if not expected_project_id or hit.project_id != expected_project_id:
                    raise ValueError("retrieved source is outside the active project")
                candidates.append((evidence_index, hit))
            except (TypeError, ValueError, OverflowError) as exc:
                logger.warning(
                    "Rejecting graph evidence with invalid source metadata",
                    extra={"evidence_index": evidence_index, "reason": str(exc)},
                )
                issues.append(
                    {
                        "evidence_index": evidence_index,
                        "status": _enum_value(CitationValidationStatus.INVALID_REFERENCE),
                        "reason": "Evidence source identity or locator is invalid",
                    }
                )

        # Stale Qdrant payloads may lack crop while Postgres has it; fill it
        # before building citations so identity/preview URL include the crop.
        candidates = self._fill_missing_crops(candidates)

        citation_refs = self.citation_manager.build([hit for _, hit in candidates])
        indices_by_citation: dict[str, list[int]] = {}
        hit_by_index = {index: hit for index, hit in candidates}
        for evidence_index, hit in candidates:
            citation_id = self.citation_manager.identity(hit)
            indices_by_citation.setdefault(citation_id, []).append(evidence_index)

        evidence: list[EvidenceRecord] = []
        for citation_id, indices in indices_by_citation.items():
            if len(indices) != 1:
                logger.warning(
                    "Ambiguous duplicate graph source identity",
                    extra={"evidence_indices": indices},
                )
                issues.extend(
                    {
                        "evidence_index": index,
                        "evidence_id": citation_id,
                        "status": _enum_value(CitationValidationStatus.AMBIGUOUS_REFERENCE),
                        "reason": "Duplicate evidence resolves to the same source identity",
                    }
                    for index in indices
                )
                continue
            evidence_index = indices[0]
            source_ref = citation_refs.get(citation_id)
            hit = hit_by_index[evidence_index]
            if source_ref is None or source_ref.page_index is None:
                issues.append(
                    {
                        "evidence_index": evidence_index,
                        "status": _enum_value(CitationValidationStatus.INVALID_REFERENCE),
                        "reason": "Evidence has no valid page preview locator",
                    }
                )
                continue
            try:
                evidence.append(
                    EvidenceRecord(
                        evidence_id=citation_id,
                        evidence_index=evidence_index,
                        document_id=hit.document_id,
                        chunk_id=hit.chunk_id,
                        source_digest=hit.source_digest,
                        page_index=hit.page_index,
                        page_number=hit.page_number,
                        crop=hit.crop,
                        parser_signature=hit.parser_signature,
                        preview_url=self.citation_manager.preview_url(source_ref),
                        asset_type=hit.asset_type,
                        image_refs=list(hit.image_refs),
                    )
                )
            except ValueError as exc:
                logger.warning(
                    "Rejecting graph evidence that fails the public source contract",
                    extra={"evidence_index": evidence_index, "reason": str(exc)},
                )
                issues.append(
                    {
                        "evidence_index": evidence_index,
                        "status": _enum_value(CitationValidationStatus.INVALID_REFERENCE),
                        "reason": "Evidence metadata failed source contract validation",
                    }
                )
        issues.sort(key=lambda issue: issue["evidence_index"])
        return evidence, issues

    def validate_evidence(
        self,
        evidence: list[EvidenceRecord],
        *,
        user_id: str | None,
        project_id: str | None,
    ) -> dict[str, CitationValidationStatus]:
        statuses, _ = self.validate_evidence_with_content(
            evidence,
            user_id=user_id,
            project_id=project_id,
        )
        return statuses

    @service_boundary("validate_graph_evidence_with_content")
    def validate_evidence_with_content(
        self,
        evidence: list[EvidenceRecord],
        *,
        user_id: str | None,
        project_id: str | None,
    ) -> tuple[
        dict[str, CitationValidationStatus],
        dict[str, str],
    ]:
        try:
            user_uuid = UUID(str(user_id or ""))
            project_uuid = UUID(str(project_id or ""))
        except ValueError:
            return (
                {
                    item.evidence_id: CitationValidationStatus.INVALID_REFERENCE
                    for item in evidence
                },
                {},
            )

        statuses: dict[str, CitationValidationStatus] = {}
        contents: dict[str, str] = {}
        with self.uow_factory() as uow:
            project = uow.projects.get_project(project_uuid)
            authorized = bool(project and project.owner_user_id == user_uuid)
            source_preview = SourcePreviewService(uow)
            for item in evidence:
                if not authorized:
                    statuses[item.evidence_id] = CitationValidationStatus.INVALID_REFERENCE
                    continue
                document = uow.documents.get(item.document_id)
                chunk = uow.document_chunks.get(item.chunk_id)
                if (
                    document is None
                    or chunk is None
                    or document.project_id != project_uuid
                    or chunk.document_id != item.document_id
                ):
                    statuses[item.evidence_id] = CitationValidationStatus.INVALID_REFERENCE
                    continue
                if (
                    chunk.source_digest != item.source_digest
                    or chunk.page_index != item.page_index
                    or not _crops_match(
                        tuple(chunk.crop) if chunk.crop is not None else None,
                        item.crop,
                    )
                ):
                    statuses[item.evidence_id] = CitationValidationStatus.SOURCE_CHANGED
                    continue
                if (chunk.parser_signature or "") != item.parser_signature:
                    statuses[item.evidence_id] = CitationValidationStatus.SOURCE_CHANGED
                    continue
                if (
                    chunk.asset_type != item.asset_type
                    or list(chunk.image_refs or []) != item.image_refs
                ):
                    statuses[item.evidence_id] = CitationValidationStatus.SOURCE_CHANGED
                    continue
                try:
                    source_preview.validate_reference(
                        item.document_id,
                        user_uuid,
                        item.source_digest,
                        item.page_index,
                        item.crop,
                    )
                except RuntimeError as exc:
                    cause = exc.__cause__
                    if isinstance(cause, SourceDigestMismatchError):
                        status = CitationValidationStatus.SOURCE_CHANGED
                    elif isinstance(
                        cause,
                        (
                            SourceAssetError,
                            SourceForbiddenError,
                            SourceNotFoundError,
                            SourceLocatorError,
                        ),
                    ):
                        status = CitationValidationStatus.INVALID_REFERENCE
                    else:
                        raise
                    statuses[item.evidence_id] = status
                else:
                    statuses[item.evidence_id] = CitationValidationStatus.SUPPORTED
                    if isinstance(chunk.content, str) and chunk.content.strip():
                        contents[item.evidence_id] = chunk.content
        return statuses, contents


@contextmanager
def _default_uow_factory() -> Iterator[UnitOfWork]:
    db = SessionLocal()
    try:
        with UnitOfWork(db, read_only=True) as uow:
            yield uow
    finally:
        db.close()


def create_citation_evidence_service() -> CitationEvidenceService:
    return CitationEvidenceService(_default_uow_factory)
