from __future__ import annotations

from typing import List
import logging

from openai import OpenAI
from app.rag.embeddings.base import EmbeddingProvider
from app.config.settings import settings

logger = logging.getLogger(__name__)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI-based embedding provider."""

    def __init__(self):
        proxy_configured = bool(settings.LITELLM_PROXY_URL and settings.LITELLM_PROXY_KEY)
        self._client = OpenAI(
            api_key=settings.LITELLM_PROXY_KEY if proxy_configured else settings.OPENAI_API_KEY,
            base_url=settings.LITELLM_PROXY_URL if proxy_configured else None,
        )
        self._model_name = settings.EMBEDDING_MODEL_NAME
        self._dimension = settings.EMBEDDING_DIMENSION

    def embed_text(self, text: str) -> List[float]:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        try:
            response = self._client.embeddings.create(
                model=self._model_name,
                input=text.strip(), 
            )
            return list(response.data[0].embedding)
        except Exception as e:
            logger.error(f"OpenAI embedding generation failed: {str(e)}")
            raise RuntimeError(f"OpenAI embedding error: {str(e)}")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            raise ValueError("Texts list cannot be empty")

        try:
            sanitized_texts = [t if (t and t.strip()) else " " for t in texts]
            response = self._client.embeddings.create(
                model=self._model_name,
                input=sanitized_texts,
            )
            return [list(item.embedding) for item in response.data]
            
        except Exception as e:
            logger.error(f"OpenAI batch embedding generation failed: {str(e)}")
            raise RuntimeError(f"OpenAI batch embedding error: {str(e)}")

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension
