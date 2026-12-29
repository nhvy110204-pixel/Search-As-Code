from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from uuid import UUID


class IParseProvider(ABC):
    @abstractmethod
    async def parse_to_markdown(
        self,
        file_path: str,
        file_name: str,
        profile: str = "DIGITAL_BOOK"
    ) -> str:
        pass


class ISummarizerProvider(ABC):
    @abstractmethod
    async def generate_summary(
        self,
        text_content: str,
        max_tokens: int = 300
    ) -> str:
        pass


class IEmbeddingProvider(ABC):
    @abstractmethod
    async def embed_texts(
        self,
        texts: List[str]
    ) -> List[List[float]]:
        pass


class IVectorStoreAdapter(ABC):
    @abstractmethod
    async def upsert_chunks(
        self,
        collection_name: str,
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
        embedding_ids: List[UUID]
    ) -> None:
        pass

    @abstractmethod
    async def delete_by_document_id(
        self,
        collection_name: str,
        document_id: UUID
    ) -> None:
        pass
