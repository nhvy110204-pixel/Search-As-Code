import asyncio
import uuid
import logging
from typing import List
from sqlalchemy import select
from sqlalchemy.orm import Session
from qdrant_client.http.models import Filter, FieldCondition, MatchValue

from app.core.qdrant import qdrant_manager
from app.config.settings import settings
from app.sdk.low_level.processing import embed
from app.models.user_memory import UserMemory
from app.services.agent.runtime.db import run_db_task
from app.shared.enums import MemoryType

logger = logging.getLogger(__name__)


def _recall_from_db(session: Session, user_id: uuid.UUID, limit: int) -> List[str]:
    """Blocking fallback query; runs in a worker thread with its own session."""
    stmt = select(UserMemory.content).where(UserMemory.user_id == user_id).limit(limit)
    return list(session.scalars(stmt).all())


def _insert_memory(
    session: Session,
    user_id: uuid.UUID,
    content: str,
    memory_type: MemoryType,
    embedding_id: uuid.UUID,
) -> None:
    """Insert one memory row (worker thread, plain data in)."""
    session.add(
        UserMemory(
            user_id=user_id,
            memory_type=memory_type,
            content=content,
            embedding_id=embedding_id,
        )
    )
    session.commit()


class MemoryService:
    """
    Lớp dịch vụ để quản lý Bộ nhớ dài hạn ngữ nghĩa (LTM).
    Sử dụng Qdrant để tìm kiếm tương đồng vector và PostgreSQL để lưu trữ audit trail bền vững.

    Phase 0.5: the synchronous Qdrant HTTP client and the synchronous SQLAlchemy
    session are never used on the event loop - the vector search runs in a
    worker thread and the database fallback runs through ``run_db_task`` with a
    dedicated session.
    """

    @staticmethod
    async def save_memory(
        db: Session | None,
        user_id: uuid.UUID,
        content: str,
        memory_type: MemoryType = MemoryType.FACT
    ) -> uuid.UUID:
        """
        Lưu một bộ nhớ dài hạn ngữ nghĩa.
        1. Tạo text embedding bằng nhà cung cấp SDK.
        2. Lưu vector và metadata payload vào Qdrant.
        3. Lưu bản ghi cơ sở dữ liệu trong PostgreSQL.

        Phase 0.5: ``db`` is optional. When it is omitted the row is written
        through ``run_db_task`` with a dedicated session in a worker thread, so
        an async caller never blocks the event loop on the database round trip.
        """
        if not content or not content.strip():
            raise ValueError("Nội dung bộ nhớ không được để trống")

        # Tạo vector embedding
        embeddings = await embed([content])
        if not embeddings:
            raise ValueError("Không thể tạo embedding cho nội dung bộ nhớ")
        vector = embeddings[0]

        embedding_id = uuid.uuid4()

        # 1. Upsert vector vào collection bộ nhớ Qdrant (blocking HTTP -> thread)
        payload = {
            "user_id": str(user_id),
            "memory_type": str(memory_type.value),
            "content": content
        }
        try:
            await asyncio.to_thread(
                qdrant_manager.upsert_vector,
                collection_name=settings.QDRANT_COLLECTION_MEMORIES,
                embedding_id=embedding_id,
                vector=vector,
                payload=payload
            )
        except Exception as e:
            logger.error("Không thể upsert vector bộ nhớ vào Qdrant: %s", str(e))
            # Trong ứng dụng production, chúng ta ghi vào DB bất kể, nên ít nhất nó được lưu trong PostgreSQL

        # 2. Lưu vào Postgres
        if db is not None:
            user_memory = UserMemory(
                user_id=user_id,
                memory_type=memory_type,
                content=content,
                embedding_id=embedding_id
            )
            db.add(user_memory)
            return embedding_id

        # Phase 0.5: no caller session - the insert runs in a worker thread
        # with its own session so the event loop is not blocked.
        await run_db_task(
            _insert_memory,
            user_id,
            content,
            memory_type,
            embedding_id,
            operation="memory.save",
        )
        return embedding_id

    @staticmethod
    async def recall_memories(
        user_id: uuid.UUID,
        query: str,
        limit: int = 3,
        score_threshold: float = 0.4
    ) -> List[str]:
        """
        Gợi nhớ các bộ nhớ dài hạn phù hợp cho người dùng dựa trên tương đồng ngữ nghĩa.
        Dự phòng vào truy vấn DB nếu Qdrant ngoại tuyến/thất bại để hỗ trợ kiểm thử đơn vị ngoại tuyến.
        """
        if not query or not query.strip():
            return []

        embeddings = await embed([query])
        if not embeddings:
            return []
        vector = embeddings[0]

        # Truy vấn Qdrant với metadata filter
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="user_id",
                    match=MatchValue(value=str(user_id))
                )
            ]
        )

        results = None
        try:
            # Blocking Qdrant HTTP call - keep it off the event loop.
            results = await asyncio.to_thread(
                qdrant_manager.search_vectors,
                collection_name=settings.QDRANT_COLLECTION_MEMORIES,
                query_vector=vector,
                query_filter=query_filter,
                limit=limit,
                score_threshold=score_threshold
            )
        except Exception as e:
            logger.warning("Tìm kiếm bộ nhớ Qdrant thất bại, dự phòng vào truy vấn db: %s", str(e))

        if results:
            # Trả về nội dung được lưu trực tiếp trong vector payloads
            memories = []
            for hit in results:
                payload = hit.get("payload", {})
                if payload and "content" in payload:
                    memories.append(payload["content"])
            return memories

        # Dự phòng: truy vấn metadata trực tiếp PostgreSQL nếu Qdrant thất bại hoặc ngoại tuyến
        return await run_db_task(
            _recall_from_db,
            user_id,
            limit,
            operation="memory.recall_fallback",
        )
