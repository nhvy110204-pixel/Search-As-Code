from __future__ import annotations

from typing import List
import logging

from app.rag.embeddings.base import AsyncEmbeddingProvider
from app.config.settings import settings
from app.services.llm.gateway import LLMGateway, get_llm_gateway

logger = logging.getLogger(__name__)


class AsyncOpenAIEmbeddingProvider(AsyncEmbeddingProvider):
    """Async embedding provider delegating to ``LLMGateway.embed`` (Phase 1).

    Route resolution, platform-key rotation and retry policy are owned by
    the gateway; this class only keeps the embedding-provider interface.
    """

    def __init__(self, gateway: LLMGateway | None = None):
        self._gateway = gateway
        self._model_name = settings.EMBEDDING_MODEL_NAME
        self._dimension = settings.EMBEDDING_DIMENSION

    def _gw(self) -> LLMGateway:
        if self._gateway is None:
            self._gateway = get_llm_gateway()
        return self._gateway

    async def embed_text(self, text: str) -> List[float]:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        try:
            vectors = await self._gw().embed(
                [text.strip()],
                model=self._model_name,
                caller="embeddings.async_openai",
            )
            return list(vectors[0])
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Async OpenAI embedding failed: {str(e)}")
            raise RuntimeError(f"Async OpenAI embedding error: {str(e)}") from e

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            raise ValueError("Texts list cannot be empty")
        try:
            # Keep the historical guard against empty strings causing 400s.
            sanitized_texts = [t if (t and t.strip()) else " " for t in texts]
            return await self._gw().embed(
                sanitized_texts,
                model=self._model_name,
                caller="embeddings.async_openai",
            )
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Async OpenAI batch embedding failed: {str(e)}")
            raise RuntimeError(f"Async OpenAI batch embedding error: {str(e)}") from e

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension
