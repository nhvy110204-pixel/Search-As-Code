from __future__ import annotations

from typing import List
import logging

from openai import OpenAI
from app.rag.embeddings.base import EmbeddingProvider
from app.config.settings import settings
from app.core.llm.key_pool import get_default_key_pool, primary_api_key
from app.core.llm.resolver import resolve_llm_route
from app.core.llm.types import key_fingerprint

logger = logging.getLogger(__name__)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Sync OpenAI embedding provider (Phase 1).

    Uses the shared gateway resolver for route/credential selection and the
    shared key pool for platform-key rotation, with SDK retries disabled
    (``max_retries=0``). The async path goes through ``LLMGateway.embed``.
    """

    def __init__(self):
        self._route = resolve_llm_route(
            model_override=settings.EMBEDDING_MODEL_NAME
        )
        self._clients: dict[str, OpenAI] = {}
        self._model_name = settings.EMBEDDING_MODEL_NAME
        self._dimension = settings.EMBEDDING_DIMENSION

    def _client(self) -> OpenAI:
        route = self._route
        keys = route.api_keys
        api_key = route.api_key
        if len(keys) > 1:
            try:
                rotated = get_default_key_pool().acquire(route.pool_id, keys)
                if rotated:
                    api_key = rotated
            except Exception:
                logger.debug("LLM key pool acquire failed; using primary key", exc_info=True)
        fingerprint = key_fingerprint(api_key)
        client = self._clients.get(fingerprint)
        if client is None:
            client = OpenAI(
                api_key=primary_api_key(api_key) or "mock-key",
                base_url=route.base_url or None,
                max_retries=0,
            )
            self._clients[fingerprint] = client
        return client

    def embed_text(self, text: str) -> List[float]:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        try:
            response = self._client().embeddings.create(
                model=self._model_name,
                input=text.strip(),
            )
            return list(response.data[0].embedding)
        except Exception as e:
            logger.error(f"OpenAI embedding generation failed: {str(e)}")
            raise RuntimeError(f"OpenAI embedding generation failed: {str(e)}") from e

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            raise ValueError("Texts list cannot be empty")

        try:
            sanitized_texts = [t if (t and t.strip()) else " " for t in texts]
            response = self._client().embeddings.create(
                model=self._model_name,
                input=sanitized_texts,
            )
            return [list(item.embedding) for item in response.data]

        except Exception as e:
            logger.error(f"OpenAI batch embedding generation failed: {str(e)}")
            raise RuntimeError(f"OpenAI batch embedding generation failed: {str(e)}") from e

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension
