"""Low-level retrieval SDK module for Qdrant and knowledge search."""

import asyncio
import json
import logging
import os
import sys
import time
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.qdrant import qdrant_manager
from app.core.unit_of_work import UnitOfWork
from app.models.sdk_operation import SDKOperation
from app.rag.embeddings.manager import EmbeddingManager
from app.sdk.types import SearchHit
from app.sdk.utils import flatten, unique

logger = logging.getLogger(__name__)


def log_sdk_operation(
    operation_type: str,
    input_params: Dict[str, Any],
    result_count: Optional[int],
    duration_ms: Optional[int],
    cost_usd: Optional[float] = None
):
    if "pytest" in sys.modules or settings.APP_ENV == "test" or os.environ.get("APP_ENV") == "test":
        return

    task_id_str = os.environ.get("TASK_ID")
    if not task_id_str:
        return
    try:
        task_id = uuid.UUID(task_id_str)
    except Exception:
        return

    turn_number_str = os.environ.get("TURN_NUMBER", "1")
    try:
        turn_number = int(turn_number_str)
    except Exception:
        turn_number = 1

    db = SessionLocal()
    try:
        op = SDKOperation(
            task_id=task_id,
            turn_number=turn_number,
            operation_type=operation_type,
            input_params=input_params,
            result_count=result_count,
            duration_ms=duration_ms,
            cost_usd=Decimal(str(cost_usd)) if cost_usd is not None else None
        )
        db.add(op)
        db.commit()
    except Exception as e:
        logger.error("Error logging SDK operation to database: %s", e)
        db.rollback()
    finally:
        db.close()


async def retrieve(
    query: str,
    source: str = "index",   # Default to index for MVP. "web" is disabled.
    limit: int = 10
) -> List[SearchHit]:
    """Atomic single-source retrieval. Queries Qdrant or simulated web search."""
    start_time = time.perf_counter()
    hits = []

    try:
        # Check source. Web search is temporarily disabled for MVP.
        # If source is "web", redirect it to "index" for document-only search.
        effective_source = source
        if source == "web":
            effective_source = "index"

        if effective_source in {"index", "embedding_store"}:
            # Generate query embedding
            provider = EmbeddingManager.get_provider(async_mode=False)
            query_vector = provider.embed_text(query)

            # Apply project_id filter if present in environment
            project_id_str = os.environ.get("PROJECT_ID")
            query_filter = None
            if project_id_str:
                query_filter = Filter(
                    must=[
                        FieldCondition(
                            key="project_id",
                            match=MatchValue(value=project_id_str)
                        )
                    ]
                )

            # Search vector store
            results = qdrant_manager.search_vectors(
                collection_name=settings.QDRANT_COLLECTION_CHUNKS,
                query_vector=query_vector,
                limit=limit,
                score_threshold=0.0,
                query_filter=query_filter
            )

            # Query document title / file_name map for rich citation metadata via UnitOfWork
            doc_id_to_name = {}
            if project_id_str:
                db = SessionLocal()
                try:
                    with UnitOfWork(db, read_only=True) as uow:
                        docs = uow.documents.get_multi(
                            filters={"project_id": uuid.UUID(project_id_str), "is_deleted": False},
                            limit=500
                        )
                        doc_id_to_name = {str(d.id): d.file_name for d in docs}
                except Exception as db_err:
                    logger.debug("Failed to query document names in retrieve via UOW: %s", db_err)
                finally:
                    db.close()

            for res in results:
                payload = res.get("payload", {})
                doc_id = str(payload.get("document_id") or "")
                file_name = doc_id_to_name.get(doc_id) or payload.get("title") or f"Tài liệu (Chunk {payload.get('chunk_index', 0)})"
                page_num = payload.get("page_number") or (payload.get("chunk_index", 0) + 1)

                hits.append(SearchHit(
                    id=str(res.get("embedding_id") or doc_id),
                    title=file_name,
                    content=payload.get("content", ""),
                    url=payload.get("url", None),
                    score=float(res.get("score", 1.0)),
                    metadata={
                        "document_id": doc_id,
                        "project_id": payload.get("project_id"),
                        "chunk_index": payload.get("chunk_index"),
                        "page_number": page_num,
                        "file_name": file_name,
                    }
                ))

        # Enforce limit
        hits = hits[:limit]

    finally:
        duration_ms = int((time.perf_counter() - start_time) * 1000)
        # Log this operation into database
        log_sdk_operation(
            operation_type="retrieve",
            input_params={"query": query, "source": source, "limit": limit},
            result_count=len(hits),
            duration_ms=duration_ms
        )

        # Write to STATE_DIR if available for graph validators
        state_dir_str = os.environ.get("STATE_DIR")
        turn_number_str = os.environ.get("TURN_NUMBER", "1")
        if state_dir_str:
            try:
                state_dir = Path(state_dir_str)
                hits_file = state_dir / f"retrieved_hits_turn_{turn_number_str}.json"
                hits_data = [
                    {
                        "id": h.id,
                        "title": h.title,
                        "content": h.content,
                        "url": h.url,
                        "score": h.score,
                        "metadata": h.metadata
                    } for h in hits
                ]
                hits_file.write_text(json.dumps(hits_data, ensure_ascii=False))

                # Also ensure final_results.json exists as a default evidence baseline
                results_file = state_dir / "final_results.json"
                if not results_file.exists() and hits_data:
                    results_file.write_text(json.dumps({"evidence": hits_data}, ensure_ascii=False))
            except Exception as e:
                logger.error("Error writing retrieved hits to state dir: %s", e)

    return hits


async def fanout(
    base_query: str,
    variants: List[str],
    concurrency: int = 12
) -> List[SearchHit]:
    """
    Fan-out: expand a query into variants, retrieve them in parallel, flatten and unique.
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def one_variant(variant: str) -> List[SearchHit]:
        async with semaphore:
            query = variant.format(q=base_query) if "{q}" in variant else f"{variant} {base_query}"
            return await retrieve(query=query, source="index")

    results = await asyncio.gather(*[one_variant(v) for v in variants], return_exceptions=True)

    clean_results = []
    for r in results:
        if isinstance(r, list):
            clean_results.append(r)

    flat = flatten(clean_results)

    seen_ids = set()
    deduped = []
    for hit in flat:
        if hit.id not in seen_ids:
            seen_ids.add(hit.id)
            deduped.append(hit)

    return deduped
