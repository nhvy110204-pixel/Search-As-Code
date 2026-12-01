from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

from blake3 import blake3
from qdrant_client.models import PointIdsList

from app.config.settings import settings
from app.core.qdrant import qdrant_manager
from app.rag.embeddings.manager import EmbeddingManager
from app.services.core.redis_service import redis_cache_service
from app.shared.language import detect_response_language

logger = logging.getLogger(__name__)
CACHE_VERSION = "v2"


def _normalized_query(query: str) -> str:
    return " ".join((query or "").casefold().split())


def semantic_query_hash(query: str, language: str | None = None) -> str:
    language = language or detect_response_language(query)
    value = f"{CACHE_VERSION}\0{language}\0{_normalized_query(query)}"
    return blake3(value.encode("utf-8")).hexdigest()


class SemanticCacheManager:
    """Exact, project- and language-scoped cache for validated RAG answers."""

    def __init__(self) -> None:
        self.collection_name = settings.QDRANT_COLLECTION_SEMANTIC_CACHE
        self.ttl = settings.SEMANTIC_CACHE_TTL

    @staticmethod
    def _keys(query_hash: str, project_id: str | None, language: str) -> tuple[str, str]:
        scope = f"{project_id}:{language}" if project_id else language
        suffix = f"{CACHE_VERSION}:{scope}:{query_hash}"
        return f"semantic_cache:{suffix}", f"semantic_lock:{suffix}"

    @staticmethod
    def _usable_payload(payload: Any, query: str, language: str) -> bool:
        return bool(
            isinstance(payload, dict)
            and payload.get("cache_version") == CACHE_VERSION
            and payload.get("language") == language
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
    ) -> tuple[dict[str, Any] | None, bool]:
        if not settings.SEMANTIC_CACHE_ENABLED:
            return None, False
        language = language or detect_response_language(query)
        return await asyncio.to_thread(self._get_or_lock_sync, query, project_id, language)

    def _get_or_lock_sync(
        self,
        query: str,
        project_id: str | None,
        language: str,
    ) -> tuple[dict[str, Any] | None, bool]:
        redis = redis_cache_service.redis
        if redis is None:
            return None, False
        query_hash = semantic_query_hash(query, language)
        redis_key, lock_key = self._keys(query_hash, project_id, language)
        try:
            cached_data = redis.get(redis_key)
            if cached_data:
                payload = json.loads(cached_data)
                if self._usable_payload(payload, query, language):
                    logger.info("Exact RAG cache hit: project=%s language=%s", project_id, language)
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
                    if self._usable_payload(payload, query, language):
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
    ) -> None:
        await asyncio.to_thread(self.release_lock, query_hash, project_id, language)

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
    ) -> None:
        language = language or detect_response_language(query)
        citations = citations or []
        citation_evidence = citation_evidence or []
        query_hash = query_hash or semantic_query_hash(query, language)

        try:
            # Never cache unsupported, uncited, or wrong-language responses.
            if (
                not citations
                or not citation_evidence
                or detect_response_language(content) != language
            ):
                return

            redis_key, _ = self._keys(query_hash, project_id, language)
            cache_payload = {
                "cache_version": CACHE_VERSION,
                "language": language,
                "content": content,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "query": query,
                "citations": citations,
                "citation_evidence": citation_evidence,
            }
            redis = redis_cache_service.redis
            if redis is None:
                return
            redis.setex(redis_key, self.ttl, json.dumps(cache_payload, ensure_ascii=False))

            # Keep the vector record for cache observability/cleanup. Reads remain
            # exact-query only so a nearby embedding can never substitute an answer.
            provider = EmbeddingManager.get_provider(async_mode=False)
            query_vector = provider.embed_text(query)
            qdrant_payload = {
                "cache_version": CACHE_VERSION,
                "language": language,
                "query": query,
                "redis_key": redis_key,
                "project_id": str(project_id) if project_id else "",
            }
            qdrant_manager.upsert_vector(
                collection_name=self.collection_name,
                embedding_id=uuid.UUID(query_hash[:32]),
                vector=query_vector,
                payload=qdrant_payload,
            )
        except Exception:
            logger.exception("Unable to save exact RAG cache")
        finally:
            self.release_lock(query_hash, project_id, language)

    def release_lock(
        self,
        query_hash: str,
        project_id: str | None = None,
        language: str = "en",
    ) -> None:
        try:
            redis = redis_cache_service.redis
            if redis is not None:
                _, lock_key = self._keys(query_hash, project_id, language)
                redis.delete(lock_key)
        except Exception:
            logger.exception("Unable to release exact RAG cache lock")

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
