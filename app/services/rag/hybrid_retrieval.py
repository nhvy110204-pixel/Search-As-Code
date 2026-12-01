"""Project-scoped lexical retrieval and reciprocal-rank fusion helpers."""

from __future__ import annotations

import logging
from typing import Any, Iterable

from sqlalchemy import text

from app.core.database import SessionLocal

logger = logging.getLogger(__name__)
RRF_K = 60


def lexical_search(
    query: str,
    *,
    project_ids: Iterable[str],
    limit: int,
    document_id: str | None = None,
    page_numbers: int | list[int] | None = None,
    asset_type: str | None = None,
) -> list[dict[str, Any]]:
    """Search indexed PostgreSQL chunk text without crossing project scope."""
    scoped_project_ids = [str(value) for value in project_ids if value]
    if not query.strip() or not scoped_project_ids:
        return []

    predicates = [
        "d.project_id = ANY(CAST(:project_ids AS uuid[]))",
        "d.is_deleted IS FALSE",
        "c.is_deleted IS FALSE",
        "to_tsvector('simple', c.content) "
        "@@ websearch_to_tsquery('simple', :query)",
    ]
    params: dict[str, Any] = {
        "project_ids": scoped_project_ids,
        "query": query.strip(),
        "limit": max(1, min(int(limit), 100)),
    }
    if document_id:
        predicates.append("c.document_id = CAST(:document_id AS uuid)")
        params["document_id"] = document_id
    if asset_type:
        predicates.append("c.asset_type = :asset_type")
        params["asset_type"] = asset_type
    if isinstance(page_numbers, int):
        predicates.append("c.page_index = :page_index")
        params["page_index"] = page_numbers - 1
    elif isinstance(page_numbers, list) and page_numbers:
        predicates.append("c.page_index = ANY(:page_indices)")
        params["page_indices"] = [number - 1 for number in page_numbers]

    statement = text(
        "SELECT c.embedding_id::text AS embedding_id, c.document_id::text AS document_id, "
        "d.project_id::text AS project_id, c.id::text AS chunk_id, c.content, "
        "c.page_index, c.page_number, c.crop, c.asset_type, c.image_refs, "
        "c.source_digest, c.parser_signature, c.source_schema_version, d.file_name AS title, "
        "ts_rank_cd(to_tsvector('simple', c.content), "
        "websearch_to_tsquery('simple', :query)) AS lexical_rank "
        "FROM document_chunks c JOIN documents d ON d.id = c.document_id WHERE "
        + " AND ".join(predicates)
        + " ORDER BY lexical_rank DESC, c.chunk_index ASC LIMIT :limit"
    )
    db = SessionLocal()
    try:
        rows = db.execute(statement, params).mappings().all()
        hits: list[dict[str, Any]] = []
        for row in rows:
            payload = {
                key: row[key]
                for key in (
                    "content", "document_id", "project_id", "chunk_id", "page_index",
                    "page_number", "crop", "asset_type", "image_refs", "source_digest",
                    "parser_signature", "source_schema_version", "title",
                )
            }
            hits.append({
                "embedding_id": row["embedding_id"],
                # Lexical scores are used for ordering, not presented as cosine similarity.
                "score": 0.0,
                "payload": payload,
            })
        return hits
    finally:
        db.close()


def reciprocal_rank_fusion(
    *ranked_lists: list[dict[str, Any]],
    limit: int,
    rrf_k: int = RRF_K,
) -> list[dict[str, Any]]:
    """Merge ranked result lists by stable Qdrant point identity."""
    merged: dict[str, dict[str, Any]] = {}
    fused_scores: dict[str, float] = {}
    dense_scores: dict[str, float] = {}
    lexical_ranks: dict[str, int] = {}
    for list_index, hits in enumerate(ranked_lists):
        for rank, hit in enumerate(hits, start=1):
            payload = hit.get("payload") or {}
            identity = str(
                hit.get("embedding_id")
                or payload.get("chunk_id")
                or f"{payload.get('document_id')}:{payload.get('page_index')}:{payload.get('content', '')[:100]}"
            )
            if not identity:
                continue
            fused_scores[identity] = fused_scores.get(identity, 0.0) + 1.0 / (rrf_k + rank)
            if list_index == 0:
                try:
                    dense_scores[identity] = float(hit.get("score") or 0.0)
                except (TypeError, ValueError):
                    dense_scores[identity] = 0.0
            elif list_index == 1:
                lexical_ranks[identity] = rank
            if identity not in merged:
                merged[identity] = {**hit, "embedding_id": hit.get("embedding_id") or identity}
            else:
                # Prefer vector similarity as the display score and fill metadata from SQL.
                old = merged[identity]
                old_payload = dict(old.get("payload") or {})
                old_payload.update({key: value for key, value in payload.items() if value is not None})
                old["payload"] = old_payload
                if old.get("score") in (None, 0.0) and hit.get("score") not in (None, 0.0):
                    old["score"] = hit["score"]

    if not merged:
        return []
    ordered = sorted(merged, key=lambda key: fused_scores[key], reverse=True)
    results = []
    for identity in ordered[:max(1, limit)]:
        item = dict(merged[identity])
        # Keep score semantics useful to downstream confidence gates: native dense
        # similarity when available, and an explicit lexical floor otherwise.
        item["score"] = dense_scores.get(identity, 0.5 if identity in lexical_ranks else 0.0)
        item["retrieval_metadata"] = {
            "fusion": "rrf",
            "fused_score": fused_scores[identity],
            "dense_score": dense_scores.get(identity),
            "lexical_rank": lexical_ranks.get(identity),
        }
        results.append(item)
    return results


def hybrid_search_vectors(
    *,
    query: str,
    query_vector: list[float],
    project_id: str | None,
    limit: int,
    query_filter: Any = None,
    document_id: str | None = None,
    page_numbers: int | list[int] | None = None,
    asset_type: str | None = None,
    qdrant: Any,
    collection_name: str,
) -> list[dict[str, Any]]:
    """Run dense + scoped lexical retrieval and fuse the ranked candidates."""
    candidate_limit = min(max(limit * 3, 20), 100)
    dense_hits = qdrant.search_vectors(
        collection_name=collection_name,
        query_vector=query_vector,
        limit=candidate_limit,
        score_threshold=0.0,
        query_filter=query_filter,
    )
    if not project_id:
        # An absent project scope must never broaden lexical retrieval globally.
        return dense_hits[:limit]
    try:
        lexical_hits = lexical_search(
            query,
            project_ids=[project_id],
            limit=candidate_limit,
            document_id=document_id,
            page_numbers=page_numbers,
            asset_type=asset_type,
        )
    except Exception:
        logger.warning("Project-scoped lexical retrieval failed; keeping dense results", exc_info=True)
        return dense_hits[:limit]
    return reciprocal_rank_fusion(dense_hits, lexical_hits, limit=limit)
