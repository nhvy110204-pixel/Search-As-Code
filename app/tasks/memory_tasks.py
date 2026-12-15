"""Celery tasks for memory maintenance (M1).

``consolidate_user_memory_task`` executes one consolidator batch in the
worker (idempotent via content_hash/source_task_id). ``resync_memory_vector_task``
reconciles one memory's Postgres row with Qdrant after a post-commit vector
failure. ``purge_memory_events_task`` (beat) drops L1 stamps past retention.
"""
import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone

from app.tasks.celery_app import celery_app

logger = logging.getLogger(__name__)


def _run(coro):
    return asyncio.run(coro)


@celery_app.task(
    name="app.tasks.memory_tasks.consolidate_user_memory_task",
    bind=True,
    max_retries=2,
)
def consolidate_user_memory_task(
    self,
    user_id: str,
    project_id: str | None = None,
    directive: str = "",
    turn_summaries: list[dict] | None = None,
    source_task_id: str | None = None,
) -> dict:
    """Apply one ADD/UPDATE/DELETE consolidation batch for a user."""
    try:
        from app.services.agent.memory_consolidator import MemoryConsolidatorService

        result = _run(
            MemoryConsolidatorService().consolidate(
                user_id=user_id,
                project_id=project_id,
                directive=directive or "",
                turn_summaries=turn_summaries or [],
                source_task_id=source_task_id,
            )
        )
        logger.info("Memory consolidation task done result=%s", result.get("status"))
        return result
    except Exception as exc:
        logger.warning("Memory consolidation task failed, retrying: %s", exc, exc_info=True)
        raise self.retry(exc=exc)


def _load_memory_row_sync(user_id: str, memory_id: str) -> dict | None:
    from app.core.database import SessionLocal
    from app.services.agent.memory_service import _get_owned

    session = SessionLocal()
    try:
        return _get_owned(session, uuid.UUID(user_id), uuid.UUID(memory_id))
    finally:
        session.close()


@celery_app.task(
    name="app.tasks.memory_tasks.resync_memory_vector_task",
    bind=True,
    max_retries=3,
)
def resync_memory_vector_task(self, user_id: str, memory_id: str) -> dict:
    """Reconcile one memory: row gone/inactive -> delete vector; row active
    -> re-embed + upsert under the row's current embedding_id."""
    try:
        row = _load_memory_row_sync(user_id, memory_id)
        if row is None or not row.get("is_active", True):
            embedding_id = row["embedding_id"] if row else None
            from app.config.settings import settings
            from app.core.qdrant import qdrant_manager

            if embedding_id:
                qdrant_manager.delete_vector(
                    settings.QDRANT_COLLECTION_MEMORIES, uuid.UUID(embedding_id)
                )
            return {"status": "deleted" if row is None else "inactive"}

        from app.config.settings import settings
        from app.core.qdrant import qdrant_manager
        from app.services.agent.memory_service import _payload
        from app.services.llm.gateway import get_llm_gateway
        from app.shared.enums import MemoryLayer, MemoryType

        async def _embed_and_upsert() -> None:
            vectors = await get_llm_gateway().embed(
                [row["content"]], caller="memory.resync"
            )
            payload = _payload(
                user_id,
                row.get("project_id"),
                MemoryLayer(row["memory_layer"]),
                MemoryType(row["memory_type"]),
                row["content"],
                memory_id,
            )
            await asyncio.to_thread(
                qdrant_manager.upsert_vector,
                collection_name=settings.QDRANT_COLLECTION_MEMORIES,
                embedding_id=uuid.UUID(row["embedding_id"]),
                vector=vectors[0],
                payload=payload,
            )

        _run(_embed_and_upsert())
        return {"status": "resynced"}
    except Exception as exc:
        logger.warning("Memory vector resync failed, retrying: %s", exc, exc_info=True)
        raise self.retry(exc=exc, countdown=min(60 * (2 ** (self.request.retries or 0)), 600))


@celery_app.task(name="app.tasks.memory_tasks.purge_memory_events_task")
def purge_memory_events_task() -> dict:
    """Delete L1 stamps older than MEMORY_EVENT_RETENTION_DAYS (beat)."""
    from app.config.settings import settings
    from app.core.database import SessionLocal
    from app.repositories.memory_event import MemoryEventRepository

    cutoff = datetime.now(timezone.utc) - timedelta(days=settings.MEMORY_EVENT_RETENTION_DAYS)
    session = SessionLocal()
    try:
        repo = MemoryEventRepository(session)
        deleted = repo.purge_older_than(cutoff)
        session.commit()
        logger.info("Purged %s memory events older than %s", deleted, cutoff.isoformat())
        return {"purged": deleted}
    except Exception:
        session.rollback()
        logger.exception("Memory event purge failed")
        raise
    finally:
        session.close()
