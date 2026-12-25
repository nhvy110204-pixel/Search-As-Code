from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

from blake3 import blake3
from qdrant_client.models import FieldCondition, Filter, MatchValue, PointIdsList

from app.config.settings import settings
from app.core.qdrant import qdrant_manager
from app.rag.embeddings.manager import EmbeddingManager
from app.services.core.redis_service import redis_cache_service
from app.shared.language import detect_response_language

logger = logging.getLogger(__name__)
CACHE_VERSION = "v3"


def _normalized_query(query: str) -> str:
    return " ".join((query or "").casefold().split())


def semantic_query_hash(
    query: str, language: str | None = None, mode: str | None = None
) -> str:
    """Hash of one cached answer.

    The mode is part of the hash: the same question answered under a
    different agent mode is a different answer (a Plan turn reviews a plan
    before answering), so the two must never share a cache entry.
    """
    language = language or detect_response_language(query)
    mode = (mode or "normal").strip().lower()
    value = f"{CACHE_VERSION}\0{language}\0{mode}\0{_normalized_query(query)}"
    return blake3(value.encode("utf-8")).hexdigest()


# Proactive-refusal / unverifiable-answer templates: never cacheable, even
# if a future code path labels them SUPPORTED by mistake.
_REFUSAL_MARKERS = (
    "mình chưa tìm thấy đủ thông tin trong tài liệu của dự án",
    "i could not find enough information in the uploaded sources",
    "mình chưa thể xác minh câu trả lời từ tài liệu của dự án",
    "i could not verify this answer from the project documents",
    "không tìm thấy thông tin phù hợp trong tài liệu của dự án để trả lời đã kiểm chứng",
)


def _is_refusal_template(content: str | None) -> bool:
    normalized = " ".join((content or "").casefold().split())
    return any(marker in normalized for marker in _REFUSAL_MARKERS)


def _status_name(value: Any) -> str:
    raw = getattr(value, "value", value)
    return str(raw or "").rsplit(".", 1)[-1].upper()


def should_cache_answer(citation_overall_status: Any, content: str | None = None) -> bool:
    """Pure gate: only fully supported, non-refusal answers may be cached.

    PARTIALLY_SUPPORTED / filtered / refusal answers must never be replayed
    for a similar query, so anything but SUPPORTED is rejected here.
    """
    if _status_name(citation_overall_status) != "SUPPORTED":
        return False
    return not _is_refusal_template(content)


class SemanticCacheManager:
    """Exact, project- and language-scoped cache for validated RAG answers."""

    def __init__(self) -> None:
        self.collection_name = settings.QDRANT_COLLECTION_SEMANTIC_CACHE
        self.ttl = settings.SEMANTIC_CACHE_TTL

    @staticmethod
    def _keys(
        query_hash: str, project_id: str | None, language: str, mode: str = "normal"
    ) -> tuple[str, str]:
        mode = (mode or "normal").strip().lower()
        scope = f"{project_id}:{language}:{mode}" if project_id else f"{language}:{mode}"
        suffix = f"{CACHE_VERSION}:{scope}:{query_hash}"
        return f"semantic_cache:{suffix}", f"semantic_lock:{suffix}"

    @staticmethod
    def _usable_payload(
        payload: Any, query: str, language: str, mode: str = "normal"
    ) -> bool:
        mode = (mode or "normal").strip().lower()
        if isinstance(payload, dict) and payload.get("citation_overall_status"):
            # Entries written before status tracking record no status and
            # stay usable; entries that recorded a weaker status never replay.
            if _status_name(payload.get("citation_overall_status")) != "SUPPORTED":
                return False
        return bool(
            isinstance(payload, dict)
            and payload.get("cache_version") == CACHE_VERSION
            and payload.get("language") == language
            and str(payload.get("mode") or "normal") == mode
            and _normalized_query(str(payload.get("query") or "")) == _normalized_query(query)
            and isinstance(payload.get("content"), str)
            and payload["content"].strip()
            and isinstance(payload.get("citations"), list)
            and payload["citations"]
            and isinstance(payload.get("citation_evidence"), list)
            and payload["citation_evidence"]
        )

    async def get_or_lock(
        self,
        query: str,
        project_id: str | None = None,
        language: str | None = None,
        mode: str = "normal",
    ) -> tuple[dict[str, Any] | None, bool]:
        if not settings.SEMANTIC_CACHE_ENABLED:
            return None, False
        language = language or detect_response_language(query)
        return await asyncio.to_thread(
            self._get_or_lock_sync, query, project_id, language, mode
        )

    def _get_or_lock_sync(
        self,
        query: str,
        project_id: str | None,
        language: str,
        mode: str = "normal",
    ) -> tuple[dict[str, Any] | None, bool]:
        redis = redis_cache_service.redis
        if redis is None:
            return None, False
        query_hash = semantic_query_hash(query, language, mode)
        redis_key, lock_key = self._keys(query_hash, project_id, language, mode)
        try:
            cached_data = redis.get(redis_key)
            if cached_data:
                payload = json.loads(cached_data)
                if self._usable_payload(payload, query, language, mode):
                    logger.info(
                        "Exact RAG cache hit: project=%s language=%s mode=%s",
                        project_id,
                        language,
                        mode,
                    )
                    return payload, False
                redis.delete(redis_key)

            if redis.set(lock_key, "1", ex=45, nx=True):
                return None, True

            # Wait briefly for another request for this exact query to finish.
            for _ in range(75):
                time.sleep(0.2)
                cached_data = redis.get(redis_key)
                if cached_data:
                    payload = json.loads(cached_data)
                    if self._usable_payload(payload, query, language, mode):
                        return payload, False
                if not redis.exists(lock_key):
                    break
        except Exception:
            logger.exception("Unable to read exact RAG cache")
        return None, False

    async def release_lock_async(
        self,
        query_hash: str,
        project_id: str | None = None,
        language: str = "en",
        mode: str = "normal",
    ) -> None:
        await asyncio.to_thread(
            self.release_lock, query_hash, project_id, language, mode
        )

    def save_sync(
        self,
        query: str,
        content: str,
        prompt_tokens: int,
        completion_tokens: int,
        query_hash: str | None = None,
        project_id: str | None = None,
        language: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        citation_evidence: list[dict[str, Any]] | None = None,
        user_id: str | None = None,
        citation_overall_status: Any = None,
        mode: str = "normal",
        index_vector: bool = True,
    ) -> bool:
        language = language or detect_response_language(query)
        mode = (mode or "normal").strip().lower()
        citations = citations or []
        citation_evidence = citation_evidence or []
        query_hash = query_hash or semantic_query_hash(query, language, mode)
        status_name = _status_name(citation_overall_status) or None
        redis_saved = False

        try:
            # Only fully supported answers may be cached. Callers that know
            # the validation status (the chat stream) always pass it; legacy
            # callers without one keep working but still cannot cache a
            # refusal template.
            if citation_overall_status is not None and not should_cache_answer(
                citation_overall_status, content
            ):
                logger.info(
                    "Skipping semantic cache write for non-supported answer status=%s",
                    status_name,
                )
                return False
            if _is_refusal_template(content):
                logger.info("Skipping semantic cache write for refusal answer")
                return False
            # Never cache unsupported, uncited, or wrong-language responses.
            if (
                not citations
                or not citation_evidence
                or detect_response_language(content) != language
            ):
                return False

            redis_key, _ = self._keys(query_hash, project_id, language, mode)
            cache_payload = {
                "cache_version": CACHE_VERSION,
                "language": language,
                "mode": mode,
                "content": content,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "query": query,
                "citations": citations,
                "citation_evidence": citation_evidence,
                "project_id": str(project_id) if project_id else "",
                "user_id": str(user_id) if user_id else "",
                "citation_overall_status": status_name,
            }
            redis = redis_cache_service.redis
            if redis is None:
                return False
            redis_saved = bool(
                redis.setex(
                    redis_key,
                    self.ttl,
                    json.dumps(cache_payload, ensure_ascii=False),
                )
            )
            if not redis_saved:
                return False

            if not index_vector:
                return True

            # Keep the vector record for cache observability/cleanup. Reads remain
            # exact-query only so a nearby embedding can never substitute an answer.
            provider = EmbeddingManager.get_provider(async_mode=False)
            query_vector = provider.embed_text(query)
            qdrant_payload = {
                "cache_version": CACHE_VERSION,
                "language": language,
                "mode": mode,
                "query": query,
                "redis_key": redis_key,
                "project_id": str(project_id) if project_id else "",
                "user_id": str(user_id) if user_id else "",
                "citation_overall_status": status_name,
            }
            qdrant_manager.upsert_vector(
                collection_name=self.collection_name,
                embedding_id=uuid.UUID(query_hash[:32]),
                vector=query_vector,
                payload=qdrant_payload,
            )
        except Exception:
            logger.exception("Unable to save exact RAG cache")
            return redis_saved
        finally:
            self.release_lock(query_hash, project_id, language, mode)
        return True

    def release_lock(
        self,
        query_hash: str,
        project_id: str | None = None,
        language: str = "en",
        mode: str = "normal",
    ) -> None:
        try:
            redis = redis_cache_service.redis
            if redis is not None:
                _, lock_key = self._keys(query_hash, project_id, language, mode)
                redis.delete(lock_key)
        except Exception:
            logger.exception("Unable to release exact RAG cache lock")

    def invalidate_project(self, project_id: str | None) -> None:
        """Drop every semantic-cache entry scoped to a project (fail-safe).

        Deletes the Qdrant vectors by ``project_id`` filter and the matching
        Redis keys. Failures are logged and swallowed so the caller's main
        operation (document delete / reindex) never fails because of cache
        invalidation. Blocking: call directly from sync/threadpool contexts
        or via :meth:`invalidate_project_async` from async code.
        """
        if not project_id:
            return
        project_value = str(project_id)
        try:
            qdrant_manager.delete_vectors_by_filter(
                collection_name=self.collection_name,
                filter_condition=Filter(
                    must=[
                        FieldCondition(
                            key="project_id",
                            match=MatchValue(value=project_value),
                        )
                    ]
                ),
            )
        except Exception:
            logger.warning(
                "Semantic cache vector invalidation failed project_id=%s",
                project_value,
                exc_info=True,
            )
        try:
            redis = redis_cache_service.redis
            if redis is not None and hasattr(redis, "scan_iter"):
                prefix = f"semantic_cache:{CACHE_VERSION}:{project_value}:"
                keys = list(redis.scan_iter(match=f"{prefix}*"))
                if keys:
                    redis.delete(*keys)
        except Exception:
            logger.warning(
                "Semantic cache Redis invalidation failed project_id=%s",
                project_value,
                exc_info=True,
            )

    async def invalidate_project_async(self, project_id: str | None) -> None:
        await asyncio.to_thread(self.invalidate_project, project_id)

    def cleanup_orphans(self) -> None:
        try:
            redis = redis_cache_service.redis
            if redis is None:
                logger.warning("Cannot clean semantic-cache vectors while Redis is unavailable")
                return

            client = qdrant_manager.client
            offset = None
            total_checked = 0
            total_deleted = 0
            while True:
                points, next_offset = client.scroll(
                    collection_name=self.collection_name,
                    limit=100,
                    with_payload=True,
                    with_vectors=False,
                    offset=offset,
                )
                if not points:
                    break
                orphan_ids = []
                for point in points:
                    redis_key = (point.payload or {}).get("redis_key")
                    total_checked += 1
                    if redis_key and not redis.exists(redis_key):
                        orphan_ids.append(point.id)
                if orphan_ids:
                    client.delete(
                        collection_name=self.collection_name,
                        points_selector=PointIdsList(points=[str(item) for item in orphan_ids]),
                    )
                    total_deleted += len(orphan_ids)
                offset = next_offset
                if not offset:
                    break
            logger.info(
                "Semantic cache cleanup completed: checked=%s deleted=%s",
                total_checked,
                total_deleted,
            )
        except Exception:
            logger.exception("Semantic-cache orphan cleanup failed")


semantic_cache = SemanticCacheManager()
