import asyncio
import hashlib
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from qdrant_client.http.models import FieldCondition, Filter, MatchValue
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.core.logger import service_boundary
from app.core.qdrant import qdrant_manager
from app.core.utils import count_tokens
from app.models.user_memory import UserMemory
from app.observability.metrics import (
    MEMORY_DEDUP_HITS_TOTAL,
    MEMORY_QDRANT_SYNC_FAILURES_TOTAL,
    MEMORY_RECALL_FALLBACK_TOTAL,
)
from app.repositories.memory_event import MemoryEventRepository
from app.repositories.user_memory import UserMemoryRepository
from app.schemas.dto.memory import MemoryEventResponseDTO, MemoryRecallContextDTO
from app.services.agent.runtime.db import run_db_task
from app.services.llm.gateway import get_llm_gateway
from app.shared.enums import MemoryLayer, MemoryType

logger = logging.getLogger(__name__)

COSINE_DEDUP_THRESHOLD = 0.92


def memory_content_hash(content: str) -> str:
    """Blake3 hex digest of normalized content (strip/casefold/whitespace).

    Mirrored by the M1 Alembic migration backfill. ``hashlib.blake2b`` is the
    fallback only if the ``blake3`` package is unavailable.
    """
    normalized = " ".join((content or "").strip().casefold().split())
    try:
        from blake3 import blake3

        return blake3(normalized.encode("utf-8")).hexdigest()
    except Exception:
        return hashlib.blake2b(normalized.encode("utf-8"), digest_size=32).hexdigest()


def _coerce_layer(layer: Optional[MemoryLayer], project_id) -> MemoryLayer:
    if layer == MemoryLayer.L2_PROJECT and project_id is not None:
        return MemoryLayer.L2_PROJECT
    if project_id is not None:
        return MemoryLayer.L2_PROJECT
    return MemoryLayer.L3_GLOBAL


def _row_to_dict(row: UserMemory) -> dict:
    return {
        "id": str(row.id),
        "user_id": str(row.user_id),
        "project_id": str(row.project_id) if row.project_id else None,
        "memory_layer": row.memory_layer.value if hasattr(row.memory_layer, "value") else str(row.memory_layer),
        "memory_type": row.memory_type.value if hasattr(row.memory_type, "value") else str(row.memory_type),
        "content": row.content,
        "content_hash": row.content_hash or "",
        "is_active": bool(row.is_active),
        "embedding_id": str(row.embedding_id),
        "source_task_id": str(row.source_task_id) if row.source_task_id else None,
        "last_accessed_at": row.last_accessed_at.isoformat() if row.last_accessed_at else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _payload(user_id, project_id, layer: MemoryLayer, memory_type: MemoryType, content: str, memory_id) -> dict:
    return {
        "user_id": str(user_id),
        "project_id": str(project_id) if project_id else "",
        "memory_layer": layer.value,
        "memory_type": memory_type.value if hasattr(memory_type, "value") else str(memory_type),
        "content": content,
        "memory_id": str(memory_id),
    }


def _enqueue_resync(user_id, memory_id) -> None:
    """Best-effort: ask the worker to reconcile one memory's vector later."""
    try:
        # Lazy import: memory_tasks imports this service (circular otherwise).
        from app.tasks.memory_tasks import resync_memory_vector_task

        resync_memory_vector_task.delay(str(user_id), str(memory_id))
    except Exception:
        logger.warning(
            "Failed to enqueue memory vector resync memory_id=%s", memory_id, exc_info=True
        )


def _delete_vector_best_effort(embedding_id) -> None:
    try:
        qdrant_manager.delete_vector(settings.QDRANT_COLLECTION_MEMORIES, embedding_id)
    except Exception:
        logger.warning("Failed to delete memory vector %s", embedding_id, exc_info=True)


# ---------------------------------------------------------------------------
# Sync DB helpers (run in worker threads via run_db_task, or on a caller
# session). They only flush; commit policy belongs to the wrapper below.
# ---------------------------------------------------------------------------

def _find_by_hash(session: Session, user_id, project_id, content_hash: str) -> dict | None:
    repo = UserMemoryRepository(session)
    row = repo.find_active_by_hash(uuid.UUID(str(user_id)), _uuid_or_none(project_id), content_hash)
    return _row_to_dict(row) if row else None


def _uuid_or_none(value) -> uuid.UUID | None:
    if value is None:
        return None
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


def _insert_row(session: Session, data: dict) -> dict:
    row = UserMemory(
        id=uuid.UUID(data["id"]),
        user_id=uuid.UUID(data["user_id"]),
        project_id=_uuid_or_none(data.get("project_id")),
        memory_layer=MemoryLayer(data["memory_layer"]),
        memory_type=MemoryType(data["memory_type"]),
        content=data["content"],
        content_hash=data["content_hash"],
        is_active=True,
        embedding_id=uuid.UUID(data["embedding_id"]),
        source_task_id=_uuid_or_none(data.get("source_task_id")),
    )
    session.add(row)
    session.flush()
    return _row_to_dict(row)


def _commit_insert(session: Session, data: dict) -> dict:
    result = _insert_row(session, data)
    session.commit()
    return result


def _get_owned(session: Session, user_id, memory_id) -> dict | None:
    repo = UserMemoryRepository(session)
    row = repo.get_owned(_uuid_or_none(memory_id), _uuid_or_none(user_id))
    return _row_to_dict(row) if row else None


def _hydrate(session: Session, user_id, project_id, embedding_ids, memory_ids) -> dict[str, dict]:
    repo = UserMemoryRepository(session)
    by_key: dict[str, dict] = {}
    wanted_embeddings = [_uuid_or_none(v) for v in embedding_ids if v]
    wanted_ids = [_uuid_or_none(v) for v in memory_ids if v]
    rows: list[UserMemory] = []
    if wanted_embeddings:
        rows.extend(
            r for r in (
                repo.get_by_embedding_id(eid) for eid in wanted_embeddings
            ) if r is not None
        )
    for mid in wanted_ids:
        row = repo.get_owned(mid, _uuid_or_none(user_id))
        if row is not None and row not in rows:
            rows.append(row)
    for row in rows:
        if row.user_id != _uuid_or_none(user_id) or not row.is_active:
            continue
        # Rows decide scope (transition tolerance for payloads missing fields):
        # project row matches only its project; global row matches anywhere.
        if row.project_id is not None and _uuid_or_none(project_id) != row.project_id:
            continue
        data = _row_to_dict(row)
        by_key[str(row.embedding_id)] = data
        by_key[str(row.id)] = data
    if by_key:
        repo.touch_accessed(
            [uuid.UUID(v["id"]) for v in {d["id"]: d for d in by_key.values()}.values()]
        )
        session.commit()
    return by_key


def _recent_from_db(session: Session, user_id, project_id, limit: int) -> list[dict]:
    # Scope in SQL: this project's rows plus global rows (project_id NULL),
    # newest first — never another project's rows.
    pid = _uuid_or_none(project_id)
    stmt = (
        select(UserMemory)
        .where(
            UserMemory.user_id == _uuid_or_none(user_id),
            UserMemory.is_active.is_(True),
            (UserMemory.project_id == pid) | (UserMemory.project_id.is_(None)),
        )
        .order_by(UserMemory.created_at.desc())
        .limit(limit)
    )
    rows = session.execute(stmt).scalars().all()
    return [_row_to_dict(r) for r in rows]


def _apply_update(session: Session, user_id, memory_id, fields: dict) -> dict | None:
    repo = UserMemoryRepository(session)
    row = repo.get_owned(_uuid_or_none(memory_id), _uuid_or_none(user_id))
    if row is None:
        return None
    repo.update(row, fields)
    session.commit()
    return _row_to_dict(row)


def _apply_hard_delete(session: Session, user_id, memory_id) -> bool:
    repo = UserMemoryRepository(session)
    row = repo.get_owned(_uuid_or_none(memory_id), _uuid_or_none(user_id))
    if row is None:
        return False
    deleted = repo.hard_delete_owned(row.id, row.user_id)
    session.commit()
    return deleted


def _list_rows(session: Session, user_id, project_id, layer, is_active, skip, limit) -> tuple[list[dict], int]:
    repo = UserMemoryRepository(session)
    uid = _uuid_or_none(user_id)
    pid = _uuid_or_none(project_id)
    rows = repo.list_for_user(uid, project_id=pid, layer=layer, is_active=is_active, skip=skip, limit=limit)
    total = repo.count_for_user(uid, project_id=pid, layer=layer, is_active=is_active)
    return [_row_to_dict(r) for r in rows], total


def _recent_stamps(session: Session, user_id, project_id, days: int, limit: int) -> list[dict]:
    repo = MemoryEventRepository(session)
    rows = repo.recent_stamps(_uuid_or_none(user_id), _uuid_or_none(project_id), days=days, limit=limit)
    now_utc = datetime.now(timezone.utc)
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        surface_value = row.surface.value if hasattr(row.surface, "value") else str(row.surface)
        key = (surface_value, " ".join(row.label.casefold().split()))
        if key in seen:
            continue
        seen.add(key)
        created = row.created_at
        if created is None:
            days_ago = 0
        else:
            # DB returns timestamptz in session-local time; normalize to UTC
            # before subtracting (date-only math was off by one after local
            # midnight). Floor of the real elapsed time, like DeepTutor.
            created_utc = (
                created.astimezone(timezone.utc)
                if created.tzinfo is not None
                else created.replace(tzinfo=timezone.utc)
            )
            days_ago = max(0, (now_utc - created_utc).days)
        out.append(
            {
                "id": str(row.id),
                "user_id": str(row.user_id),
                "project_id": str(row.project_id) if row.project_id else None,
                "surface": row.surface.value if hasattr(row.surface, "value") else str(row.surface),
                "label": row.label,
                "created_at": created.isoformat() if created else None,
                "days_ago": days_ago,
            }
        )
    return out


class MemoryService:
    """
    Tier 5 memory service (L2/L3 rows in Postgres + Qdrant vectors).

    Consistency rules (PROJECT_ARCHITECTURE mục 4):
    * ``save_memory`` embeds via LLMGateway and upserts Qdrant *before* the
      Postgres insert; an upsert failure aborts the save (no orphan rows) —
      the inverse of the pre-M1 behavior.
    * ``update_memory``/``delete_memory`` commit Postgres first, then delete
      the stale vector; a delete failure never rolls back and enqueues a
      ``resync_memory_vector_task`` instead.
    * Qdrant payloads always carry user_id, project_id ("" for global),
      memory_layer, memory_type, content and memory_id. Recall hydrates
      Postgres rows by embedding/memory id and takes scope/layer from the
      row, so pre-backfill points missing payload fields still recall.
    """

    # -- embedding -----------------------------------------------------------
    @staticmethod
    async def _embed(texts: list[str], caller: str) -> list[list[float]]:
        return await get_llm_gateway().embed(texts, caller=caller)

    # -- save ----------------------------------------------------------------
    @staticmethod
    @service_boundary("memory.save")
    async def save_memory(
        db: Session | None,
        user_id: uuid.UUID,
        content: str,
        memory_type: MemoryType = MemoryType.FACT,
        project_id: uuid.UUID | str | None = None,
        layer: MemoryLayer | None = None,
        source_task_id: uuid.UUID | str | None = None,
    ) -> uuid.UUID:
        """Save one L2/L3 memory; returns its Qdrant embedding_id.

        With ``db`` the row is flushed into the caller's transaction (caller
        commits); without it the insert runs via ``run_db_task``.
        """
        if not content or not content.strip():
            raise ValueError("Nội dung bộ nhớ không được để trống")
        content = content.strip()
        layer = _coerce_layer(layer, project_id)
        content_hash = memory_content_hash(content)

        # 1. Cheap hash dedup (also makes Celery retries idempotent).
        if db is not None:
            existing = _find_by_hash(db, user_id, project_id, content_hash)
        else:
            existing = await run_db_task(
                _find_by_hash, user_id, project_id, content_hash,
                operation="memory.find_by_hash",
            )
        if existing:
            MEMORY_DEDUP_HITS_TOTAL.labels(kind="hash").inc()
            return uuid.UUID(existing["embedding_id"])

        # 2. Embed via the gateway (BYOK/platform route resolution inside).
        vectors = await MemoryService._embed([content], caller="memory.save")
        if not vectors:
            raise ValueError("Không thể tạo embedding cho nội dung bộ nhớ")
        vector = vectors[0]

        # 3. Cosine dedup before a redundant upsert.
        duplicate = await MemoryService._cosine_duplicate(user_id, project_id, vector)
        if duplicate:
            MEMORY_DEDUP_HITS_TOTAL.labels(kind="cosine").inc()
            logger.info("Memory cosine dedup hit user_id=%s", user_id)
            return uuid.UUID(duplicate["embedding_id"])

        embedding_id = uuid.uuid4()
        memory_id = uuid.uuid4()
        payload = _payload(user_id, project_id, layer, memory_type, content, memory_id)
        try:
            await asyncio.to_thread(
                qdrant_manager.upsert_vector,
                collection_name=settings.QDRANT_COLLECTION_MEMORIES,
                embedding_id=embedding_id,
                vector=vector,
                payload=payload,
            )
        except Exception as exc:
            MEMORY_QDRANT_SYNC_FAILURES_TOTAL.labels(op="save").inc()
            logger.error("Qdrant upsert failed for memory; not persisting row: %s", exc)
            raise RuntimeError("Không thể lưu vector bộ nhớ vào Qdrant") from exc

        data = {
            "id": str(memory_id),
            "user_id": str(user_id),
            "project_id": str(project_id) if project_id else None,
            "memory_layer": layer.value,
            "memory_type": memory_type.value,
            "content": content,
            "content_hash": content_hash,
            "embedding_id": str(embedding_id),
            "source_task_id": str(source_task_id) if source_task_id else None,
        }
        try:
            if db is not None:
                _insert_row(db, data)
            else:
                await run_db_task(
                    _commit_insert, data, operation="memory.save"
                )
        except Exception:
            # Never leave an orphan vector without its Postgres row.
            await asyncio.to_thread(_delete_vector_best_effort, embedding_id)
            raise
        return embedding_id

    @staticmethod
    async def _cosine_duplicate(user_id, project_id, vector) -> dict | None:
        query_filter = Filter(
            must=[FieldCondition(key="user_id", match=MatchValue(value=str(user_id)))]
        )
        try:
            hits = await asyncio.to_thread(
                qdrant_manager.search_vectors,
                collection_name=settings.QDRANT_COLLECTION_MEMORIES,
                query_vector=vector,
                query_filter=query_filter,
                limit=5,
                score_threshold=COSINE_DEDUP_THRESHOLD,
            )
        except Exception as exc:
            logger.warning("Cosine dedup search failed (continuing): %s", exc)
            return None
        if not hits:
            return None
        embedding_ids = [h.get("embedding_id") for h in hits]
        memory_ids = [(h.get("payload") or {}).get("memory_id") for h in hits]
        hydrated = await run_db_task(
            _hydrate, user_id, project_id, embedding_ids, memory_ids,
            operation="memory.cosine_dedup_hydrate",
        )
        for hit in hits:
            data = hydrated.get(str(hit.get("embedding_id")))
            if data:
                return data
        return None

    # -- recall ----------------------------------------------------------------
    @staticmethod
    @service_boundary("memory.recall_candidates")
    async def recall_candidates(
        user_id: uuid.UUID,
        project_id: uuid.UUID | str | None = None,
        query: str = "",
        k: int = 10,
        score_threshold: float = 0.4,
    ) -> list[dict]:
        """Top-k active memories for (project ∪ global), ownership-scoped.

        Vector hits are hydrated against Postgres; the row decides scope and
        layer, so points predating the payload backfill still recall.
        """
        if not settings.MEMORY_RECALL_ENABLED:
            return []
        if not query or not query.strip():
            return await run_db_task(
                _recent_from_db, user_id, project_id, k,
                operation="memory.recall_recent",
            )
        try:
            vectors = await MemoryService._embed([query], caller="memory.recall")
        except Exception as exc:
            logger.warning("Memory embed failed; DB fallback: %s", exc)
            vectors = []
        if not vectors:
            MEMORY_RECALL_FALLBACK_TOTAL.inc()
            return await run_db_task(
                _recent_from_db, user_id, project_id, k,
                operation="memory.recall_fallback",
            )
        vector = vectors[0]
        # Two scoped searches merged (project rows + global rows): the
        # installed qdrant-client Filter has no minimum_should_match, and
        # hydration against Postgres re-checks scope either way.
        project_values = [str(project_id)] if project_id else []
        project_values.append("")
        results = None
        try:
            merged: dict[str, dict] = {}
            for value in project_values:
                query_filter = Filter(
                    must=[
                        FieldCondition(key="user_id", match=MatchValue(value=str(user_id))),
                        FieldCondition(key="project_id", match=MatchValue(value=value)),
                    ]
                )
                hits = await asyncio.to_thread(
                    qdrant_manager.search_vectors,
                    collection_name=settings.QDRANT_COLLECTION_MEMORIES,
                    query_vector=vector,
                    query_filter=query_filter,
                    limit=max(k * 2, k),
                    score_threshold=score_threshold,
                )
                for hit in hits or []:
                    key = str(hit.get("embedding_id"))
                    if key not in merged or (hit.get("score") or 0) > (merged[key].get("score") or 0):
                        merged[key] = hit
            results = sorted(
                merged.values(), key=lambda h: h.get("score") or 0, reverse=True
            )
        except Exception as exc:
            logger.warning("Qdrant memory search failed; DB fallback: %s", exc)
        if results:
            embedding_ids = [h.get("embedding_id") for h in results]
            memory_ids = [(h.get("payload") or {}).get("memory_id") for h in results]
            hydrated = await run_db_task(
                _hydrate, user_id, project_id, embedding_ids, memory_ids,
                operation="memory.recall_hydrate",
            )
            ordered: list[dict] = []
            seen: set[str] = set()
            for hit in results:
                payload = hit.get("payload") or {}
                data = hydrated.get(str(payload.get("memory_id"))) or hydrated.get(
                    str(hit.get("embedding_id"))
                )
                if data and data["id"] not in seen:
                    seen.add(data["id"])
                    ordered.append({**data, "score": hit.get("score")})
            if ordered:
                return ordered[:k]
        MEMORY_RECALL_FALLBACK_TOTAL.inc()
        return await run_db_task(
            _recent_from_db, user_id, project_id, k,
            operation="memory.recall_fallback",
        )

    @staticmethod
    @service_boundary("memory.recall")
    async def recall_memories(
        user_id: uuid.UUID,
        query: str,
        limit: int = 3,
        score_threshold: float = 0.4,
        project_id: uuid.UUID | str | None = None,
    ) -> list[str]:
        """Backward-compatible content-only recall (planner/tests)."""
        if not query or not query.strip():
            return []
        candidates = await MemoryService.recall_candidates(
            user_id=user_id, project_id=project_id, query=query,
            k=limit, score_threshold=score_threshold,
        )
        return [c["content"] for c in candidates]

    @staticmethod
    @service_boundary("memory.recall_context")
    async def recall_context(
        user_id: uuid.UUID,
        project_id: uuid.UUID | str | None = None,
        query: str = "",
    ) -> MemoryRecallContextDTO:
        """3-layer bundle: L1 stamps (days_ago, 7d window) + L2 + L3 rows,
        each capped by its settings token budget."""
        if not settings.MEMORY_RECALL_ENABLED:
            return MemoryRecallContextDTO()
        stamp_dicts = await run_db_task(
            _recent_stamps, user_id, project_id,
            settings.MEMORY_L1_WINDOW_DAYS, 20,
            operation="memory.recall_l1",
        )
        l1 = [MemoryEventResponseDTO(**d) for d in stamp_dicts]

        candidates = await MemoryService.recall_candidates(
            user_id=user_id, project_id=project_id, query=query, k=10,
        )
        l2: list[str] = []
        l3: list[str] = []
        l2_used = l3_used = 0
        for cand in candidates:
            content = cand.get("content", "")
            is_project = cand.get("memory_layer") == MemoryLayer.L2_PROJECT.value or (
                cand.get("project_id") is not None
                and cand.get("memory_layer") != MemoryLayer.L3_GLOBAL.value
            )
            cost = count_tokens(content)
            if is_project:
                if l2_used + cost <= settings.MEMORY_L2_MAX_TOKENS:
                    l2.append(content)
                    l2_used += cost
            elif l3_used + cost <= settings.MEMORY_L3_MAX_TOKENS:
                l3.append(content)
                l3_used += cost
        return MemoryRecallContextDTO(l1_recent=l1, l2_project=l2, l3_global=l3)

    # -- update / delete / list (Tier 6 backing) --------------------------------
    @staticmethod
    @service_boundary("memory.update")
    async def update_memory(
        user_id: uuid.UUID,
        memory_id: uuid.UUID,
        content: str,
        db: Session | None = None,
    ) -> dict | None:
        """Edit content: re-embed + upsert new vector, commit DB, then delete
        the old vector. Returns the updated row dict or None (not owned)."""
        if not content or not content.strip():
            raise ValueError("Nội dung bộ nhớ không được để trống")
        content = content.strip()
        if db is not None:
            existing = _get_owned(db, user_id, memory_id)
        else:
            existing = await run_db_task(
                _get_owned, user_id, memory_id, operation="memory.get_owned"
            )
        if existing is None:
            return None
        vectors = await MemoryService._embed([content], caller="memory.update")
        if not vectors:
            raise ValueError("Không thể tạo embedding cho nội dung bộ nhớ")
        new_embedding_id = uuid.uuid4()
        layer = MemoryLayer(existing["memory_layer"])
        mtype = MemoryType(existing["memory_type"])
        payload = _payload(
            user_id, existing.get("project_id"), layer, mtype, content, memory_id
        )
        try:
            await asyncio.to_thread(
                qdrant_manager.upsert_vector,
                collection_name=settings.QDRANT_COLLECTION_MEMORIES,
                embedding_id=new_embedding_id,
                vector=vectors[0],
                payload=payload,
            )
        except Exception as exc:
            MEMORY_QDRANT_SYNC_FAILURES_TOTAL.labels(op="update").inc()
            logger.error("Qdrant upsert failed for memory update; DB unchanged: %s", exc)
            raise RuntimeError("Không thể cập nhật vector bộ nhớ trong Qdrant") from exc
        fields = {
            "content": content,
            "content_hash": memory_content_hash(content),
            "embedding_id": new_embedding_id,
        }
        try:
            if db is not None:
                repo = UserMemoryRepository(db)
                row = repo.get_owned(_uuid_or_none(memory_id), _uuid_or_none(user_id))
                if row is None:
                    await asyncio.to_thread(_delete_vector_best_effort, new_embedding_id)
                    return None
                repo.update(row, fields)
                updated = _row_to_dict(row)
            else:
                updated = await run_db_task(
                    _apply_update, user_id, memory_id, fields,
                    operation="memory.update",
                )
        except Exception:
            await asyncio.to_thread(_delete_vector_best_effort, new_embedding_id)
            raise
        if updated is None:
            await asyncio.to_thread(_delete_vector_best_effort, new_embedding_id)
            return None
        # DB committed: stale vector removal is best-effort + resync.
        try:
            await asyncio.to_thread(
                qdrant_manager.delete_vector,
                settings.QDRANT_COLLECTION_MEMORIES,
                uuid.UUID(existing["embedding_id"]),
            )
        except Exception as exc:
            MEMORY_QDRANT_SYNC_FAILURES_TOTAL.labels(op="update").inc()
            logger.warning(
                "Failed to delete stale memory vector after update: %s", exc
            )
            _enqueue_resync(user_id, memory_id)
        return updated

    @staticmethod
    @service_boundary("memory.delete")
    async def delete_memory(
        user_id: uuid.UUID,
        memory_id: uuid.UUID,
        db: Session | None = None,
    ) -> bool:
        """Hard-delete the row (commit first), then delete its vector."""
        if db is not None:
            existing = _get_owned(db, user_id, memory_id)
            if existing is None:
                return False
            repo = UserMemoryRepository(db)
            deleted = repo.hard_delete_owned(
                _uuid_or_none(memory_id), _uuid_or_none(user_id)
            )
        else:
            existing = await run_db_task(
                _get_owned, user_id, memory_id, operation="memory.get_owned"
            )
            if existing is None:
                return False
            deleted = await run_db_task(
                _apply_hard_delete, user_id, memory_id, operation="memory.delete"
            )
        if not deleted:
            return False
        try:
            await asyncio.to_thread(
                qdrant_manager.delete_vector,
                settings.QDRANT_COLLECTION_MEMORIES,
                uuid.UUID(existing["embedding_id"]),
            )
        except Exception as exc:
            MEMORY_QDRANT_SYNC_FAILURES_TOTAL.labels(op="delete").inc()
            logger.warning("Failed to delete memory vector after DB delete: %s", exc)
            _enqueue_resync(user_id, memory_id)
        return True

    @staticmethod
    @service_boundary("memory.list")
    async def list_memories(
        user_id: uuid.UUID,
        *,
        project_id: uuid.UUID | str | None = None,
        layer: MemoryLayer | None = None,
        is_active: bool | None = True,
        skip: int = 0,
        limit: int = 20,
        db: Session | None = None,
    ) -> tuple[list[dict], int]:
        if db is not None:
            return _list_rows(db, user_id, project_id, layer, is_active, skip, limit)
        return await run_db_task(
            _list_rows, user_id, project_id, layer, is_active, skip, limit,
            operation="memory.list",
        )
