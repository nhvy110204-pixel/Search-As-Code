"""MemoryConsolidatorService (M1): turn a finished run into ADD/UPDATE/DELETE
operations over L2/L3 ``UserMemory`` rows instead of append-only inserts.

Flow: recall top-K candidates (ownership+project scoped) -> LLM proposes a
JSON ops batch -> the whole batch is validated *before* anything is applied
(content bounds, target ownership via repository query, update+delete
conflicts) -> vectors for adds/updates are upserted first (failure aborts
with no DB writes and cleans up partial ups) -> ops are applied in one
UnitOfWork transaction (updates/deletes deactivate the old row, keeping the
audit trail) -> stale vectors are deleted after the commit, with a resync
fallback. Explicit ``UserPreference`` rows are never touched here.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.core.logger import service_boundary
from app.core.qdrant import qdrant_manager
from app.core.unit_of_work import UnitOfWork
from app.models.user_memory import UserMemory
from app.observability.metrics import MEMORY_OPS_TOTAL, MEMORY_QDRANT_SYNC_FAILURES_TOTAL
from app.repositories.user_memory import UserMemoryRepository
from app.schemas.dto.memory import MemoryConsolidationOpDTO
from app.services.agent.memory_service import MemoryService, _payload, memory_content_hash
from app.services.agent.runtime.db import run_db_task
from app.services.llm.gateway import prepare_gateway_call
from app.shared.enums import MemoryLayer, MemoryOperation, MemoryType
from app.shared.text_content import extract_text_content

logger = logging.getLogger(__name__)

_DELETE_REASONS = {"contradicted", "superseded", "stale", "low-signal"}
_MAX_CONTENT_CHARS = 500


class BatchRejected(ValueError):
    """The LLM-proposed ops batch failed validation; nothing was applied."""


def parse_ops(raw_text: str) -> list[dict]:
    """Tolerant JSON extraction: fenced blocks, prose around the payload,
    a bare list of strings (legacy extractor format) or single-op objects."""
    text = (raw_text or "").strip()
    cleaned = (
        text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    )
    candidates = [cleaned]
    start = min(
        (i for i in (cleaned.find("["), cleaned.find("{")) if i >= 0),
        default=-1,
    )
    if start > 0:
        candidates.append(cleaned[start:])
    parsed: Any = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            break
        except Exception:
            continue
    if parsed is None:
        raise BatchRejected("LLM response did not contain parseable JSON ops")
    if isinstance(parsed, dict):
        ops = parsed.get("ops") or parsed.get("operations") or parsed.get("data")
        if ops is None and ("op" in parsed or "operation" in parsed or "action" in parsed):
            ops = [parsed]
        parsed = ops
    if not isinstance(parsed, list):
        raise BatchRejected("LLM ops payload is not a list")
    normalized: list[dict] = []
    for item in parsed:
        if isinstance(item, str):
            normalized.append({"op": "add", "content": item})
        elif isinstance(item, dict):
            normalized.append(
                {
                    "op": item.get("op") or item.get("operation") or item.get("action"),
                    "target_id": item.get("target_id") or item.get("id") or item.get("targetId"),
                    "layer": item.get("layer"),
                    "memory_type": item.get("memory_type") or item.get("type"),
                    "content": item.get("content"),
                    "reason": item.get("reason"),
                }
            )
    return normalized


def _parse_layer(value, project_id) -> MemoryLayer:
    if isinstance(value, MemoryLayer):
        layer = value
    elif value:
        try:
            layer = MemoryLayer(str(value).strip().lower())
        except Exception as exc:
            raise BatchRejected(f"Invalid memory layer: {value!r}") from exc
    else:
        layer = MemoryLayer.L2_PROJECT if project_id else MemoryLayer.L3_GLOBAL
    if layer == MemoryLayer.L1_TRACE:
        raise BatchRejected("Consolidator cannot write L1_TRACE rows into user_memories")
    if layer == MemoryLayer.L2_PROJECT and not project_id:
        return MemoryLayer.L3_GLOBAL
    if layer == MemoryLayer.L3_GLOBAL and project_id:
        return MemoryLayer.L2_PROJECT
    return layer


def _parse_type(value) -> MemoryType:
    if isinstance(value, MemoryType):
        return value
    try:
        return MemoryType(str(value).strip().lower()) if value else MemoryType.FACT
    except Exception as exc:
        raise BatchRejected(f"Invalid memory_type: {value!r}") from exc


def validate_ops(
    raw_ops: list[dict],
    owned_ids: set[str],
    *,
    project_id=None,
) -> list[MemoryConsolidationOpDTO]:
    """Validate the whole batch up front; any hard violation rejects it all."""
    ops: list[MemoryConsolidationOpDTO] = []
    seen_targets: dict[str, str] = {}
    seen_add_hashes: set[str] = set()
    for raw in raw_ops:
        op_value = str(raw.get("op") or "").strip().lower()
        try:
            op = MemoryOperation(op_value)
        except Exception as exc:
            raise BatchRejected(f"Invalid op: {op_value!r}") from exc

        if op == MemoryOperation.DELETE:
            target = _require_target(raw, owned_ids)
            if seen_targets.get(target) == MemoryOperation.UPDATE.value:
                raise BatchRejected(f"Conflicting update+delete for target {target}")
            seen_targets[target] = op.value
            reason = str(raw.get("reason") or "low-signal").strip().lower()
            if reason not in _DELETE_REASONS:
                reason = "low-signal"
            ops.append(
                MemoryConsolidationOpDTO(op=op, target_id=uuid.UUID(target), reason=reason)
            )
            continue

        content = str(raw.get("content") or "").strip()
        if not (1 <= len(content) <= _MAX_CONTENT_CHARS):
            raise BatchRejected(
                f"Content length {len(content)} outside 1..{_MAX_CONTENT_CHARS}"
            )

        if op == MemoryOperation.UPDATE:
            target = _require_target(raw, owned_ids)
            if seen_targets.get(target) == MemoryOperation.DELETE.value:
                raise BatchRejected(f"Conflicting delete+update for target {target}")
            if seen_targets.get(target) == MemoryOperation.UPDATE.value:
                raise BatchRejected(f"Duplicate update for target {target}")
            seen_targets[target] = op.value
            ops.append(
                MemoryConsolidationOpDTO(
                    op=op,
                    target_id=uuid.UUID(target),
                    content=content,
                    memory_type=_parse_type(raw.get("memory_type")) if raw.get("memory_type") else None,
                )
            )
        else:  # ADD
            content_hash = memory_content_hash(content)
            if content_hash in seen_add_hashes:
                continue  # in-batch duplicate: keep the first only
            seen_add_hashes.add(content_hash)
            ops.append(
                MemoryConsolidationOpDTO(
                    op=op,
                    layer=_parse_layer(raw.get("layer"), project_id),
                    memory_type=_parse_type(raw.get("memory_type")),
                    content=content,
                )
            )
    return ops


def _require_target(raw: dict, owned_ids: set[str]) -> str:
    target = raw.get("target_id")
    if not target:
        raise BatchRejected("update/delete op without target_id")
    target_str = str(target)
    try:
        uuid.UUID(target_str)
    except Exception as exc:
        raise BatchRejected(f"Invalid target_id: {target_str!r}") from exc
    if target_str not in owned_ids:
        raise BatchRejected(f"target_id {target_str} is not owned by this user/project")
    return target_str


# ---------------------------------------------------------------------------
# Sync DB helpers
# ---------------------------------------------------------------------------

def _owned_target_ids(session: Session, user_id, project_id, target_ids: list[str]) -> set[str]:
    if not target_ids:
        return set()
    repo = UserMemoryRepository(session)
    owned: set[str] = set()
    pid = uuid.UUID(str(project_id)) if project_id else None
    for target in target_ids:
        row = repo.get_owned(uuid.UUID(str(target)), uuid.UUID(str(user_id)))
        if row is None or not row.is_active:
            continue
        if row.project_id is not None and row.project_id != pid:
            continue
        owned.add(str(row.id))
    return owned


def _apply_ops_sync(session: Session, job: dict) -> dict:
    """Apply validated ops in one UnitOfWork. ``job`` carries plain data and
    pre-generated ids/vectors' embedding ids (no LLM/Qdrant calls here)."""
    user_id = uuid.UUID(job["user_id"])
    project_id = uuid.UUID(job["project_id"]) if job.get("project_id") else None
    stale: list[dict] = []  # {memory_id, embedding_id} vectors to delete post-commit
    cleanup_embedding_ids: list[str] = []  # upserted vectors for skipped adds
    counts = {"added": 0, "updated": 0, "deleted": 0, "skipped_duplicates": 0}

    with UnitOfWork(session) as uow:
        repo: UserMemoryRepository = uow.user_memories
        for prepared in job["ops"]:
            op = MemoryOperation(prepared["op"])
            if op == MemoryOperation.ADD:
                existing = repo.find_active_by_hash(
                    user_id, project_id, prepared["content_hash"]
                )
                if existing is not None:
                    counts["skipped_duplicates"] += 1
                    cleanup_embedding_ids.append(prepared["embedding_id"])
                    continue
                session.add(
                    UserMemory(
                        id=uuid.UUID(prepared["memory_id"]),
                        user_id=user_id,
                        project_id=project_id if prepared["layer"] == MemoryLayer.L2_PROJECT.value else None,
                        memory_layer=MemoryLayer(prepared["layer"]),
                        memory_type=MemoryType(prepared["memory_type"]),
                        content=prepared["content"],
                        content_hash=prepared["content_hash"],
                        is_active=True,
                        embedding_id=uuid.UUID(prepared["embedding_id"]),
                        source_task_id=uuid.UUID(job["source_task_id"]) if job.get("source_task_id") else None,
                    )
                )
                counts["added"] += 1
            elif op == MemoryOperation.UPDATE:
                target_id = uuid.UUID(prepared["target_id"])
                row = repo.get_owned(target_id, user_id)
                if row is None or not row.is_active:
                    raise BatchRejected(f"update target {target_id} vanished before apply")
                existing = repo.find_active_by_hash(user_id, row.project_id, prepared["content_hash"])
                if existing is not None and existing.id != row.id:
                    counts["skipped_duplicates"] += 1
                    cleanup_embedding_ids.append(prepared["embedding_id"])
                    if not repo.deactivate_owned(target_id, user_id):
                        raise BatchRejected(f"failed to deactivate update target {target_id}")
                    stale.append({"memory_id": str(target_id), "embedding_id": str(row.embedding_id)})
                    counts["updated"] += 1
                    continue
                stale.append({"memory_id": str(target_id), "embedding_id": str(row.embedding_id)})
                if not repo.deactivate_owned(target_id, user_id):
                    raise BatchRejected(f"failed to deactivate update target {target_id}")
                session.add(
                    UserMemory(
                        id=uuid.UUID(prepared["memory_id"]),
                        user_id=user_id,
                        project_id=row.project_id,
                        memory_layer=MemoryLayer(row.memory_layer),
                        memory_type=(
                            MemoryType(prepared["memory_type"])
                            if prepared.get("memory_type")
                            else MemoryType(row.memory_type)
                        ),
                        content=prepared["content"],
                        content_hash=prepared["content_hash"],
                        is_active=True,
                        embedding_id=uuid.UUID(prepared["embedding_id"]),
                        source_task_id=uuid.UUID(job["source_task_id"]) if job.get("source_task_id") else None,
                    )
                )
                counts["updated"] += 1
            else:  # DELETE
                target_id = uuid.UUID(prepared["target_id"])
                row = repo.get_owned(target_id, user_id)
                if row is None:
                    raise BatchRejected(f"delete target {target_id} not owned")
                if row.is_active and not repo.deactivate_owned(target_id, user_id):
                    raise BatchRejected(f"failed to deactivate delete target {target_id}")
                stale.append({"memory_id": str(target_id), "embedding_id": str(row.embedding_id)})
                counts["deleted"] += 1
        session.flush()
    return {"counts": counts, "stale_vectors": stale, "cleanup_embedding_ids": cleanup_embedding_ids}


_SYSTEM_PROMPT = (
    "You maintain a user's long-term memory. Given the user's directive, a "
    "summary of what happened, and the memories that already exist, propose a "
    "JSON list of operations to keep memory accurate without duplicates.\n"
    "Return ONLY a JSON array of operation objects, no prose, no fences:\n"
    '[{"op":"add","layer":"l2_project|l3_global","memory_type":"fact|preference|summary","content":"..."},'
    '{"op":"update","target_id":"<uuid>","content":"..."},'
    '{"op":"delete","target_id":"<uuid>","reason":"contradicted|superseded|stale|low-signal"}]\n'
    "Rules:\n"
    "- layer l2_project: facts tied to this specific project (repo, framework, port, paths, conventions). "
    "layer l3_global: durable user habits/facts valid across projects.\n"
    "- memory_type: classify honestly (preference for habits, fact for facts, summary for session summaries).\n"
    "- content: 1..500 chars, a single concise statement. Never store full secrets, tokens, passwords or API keys (a masked prefix at most).\n"
    "- Prefer update/delete over add when existing memory is contradicted or superseded; do not re-add what already exists.\n"
    "- NEVER extract facts from hypothetical, example, or counterfactual scenarios posed in the directive "
    "(e.g. 'an employee has taken 13 sick days', 'suppose the limit changes to 45 days'). Only statements the "
    "user makes about themselves, their preferences, or durable project facts count; scenario numbers are not the user's facts.\n"
    "- User identity facts (employer start date, department, role) and durable preferences are l3_global "
    "even when learned inside a project; reserve l2_project for facts about the project itself.\n"
    "- If nothing durable should change, return []."
)


class MemoryConsolidatorService:
    """Tier 5 service: LLM-proposed, batch-validated memory maintenance."""

    @service_boundary("memory.consolidate")
    async def consolidate(
        self,
        *,
        user_id,
        project_id=None,
        directive: str = "",
        turn_summaries: list[dict] | None = None,
        source_task_id=None,
        config=None,
    ) -> dict:
        if not settings.MEMORY_CONSOLIDATION_ENABLED:
            return {"status": "disabled", "added": 0, "updated": 0, "deleted": 0}
        user_uuid = uuid.UUID(str(user_id))
        summaries = turn_summaries or []
        summary_text = "\n".join(
            f"Turn {s.get('turn')}: {s.get('action')} -> {s.get('outcome')}"
            for s in summaries
            if isinstance(s, dict)
        )
        query = (directive or summary_text or "").strip()

        candidates = await MemoryService.recall_candidates(
            user_id=user_uuid, project_id=project_id, query=query, k=10
        )
        candidate_view = [
            {
                "id": c["id"],
                "layer": c.get("memory_layer"),
                "memory_type": c.get("memory_type"),
                "content": (c.get("content") or "")[:500],
            }
            for c in candidates
        ]
        gateway, prepared = prepare_gateway_call(config, caller="memory.consolidator")
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Original user directive:\n{directive}\n\n"
                    f"Execution summaries:\n{summary_text}\n\n"
                    f"Existing memories (you may only target these ids):\n"
                    f"{json.dumps(candidate_view, ensure_ascii=False)}"
                )
            ),
        ]
        try:
            result = await gateway.complete(prepared, messages)
            raw_text = extract_text_content(result.content)
            raw_ops = parse_ops(raw_text)
        except BatchRejected as exc:
            MEMORY_OPS_TOTAL.labels(op="batch", status="rejected").inc()
            logger.warning("Memory consolidation batch rejected at parse: %s", exc)
            return {"status": "rejected", "reason": str(exc), "added": 0, "updated": 0, "deleted": 0}
        except Exception as exc:
            MEMORY_OPS_TOTAL.labels(op="batch", status="failed").inc()
            logger.warning("Memory consolidation LLM call failed: %s", exc, exc_info=True)
            return {"status": "failed", "reason": str(exc), "added": 0, "updated": 0, "deleted": 0}

        target_ids = [
            str(o.get("target_id")) for o in raw_ops if o.get("target_id")
        ]
        try:
            owned = await run_db_task(
                _owned_target_ids, user_uuid, project_id, target_ids,
                operation="memory.consolidator.owned_targets",
            )
            ops = validate_ops(raw_ops, owned, project_id=project_id)
        except BatchRejected as exc:
            MEMORY_OPS_TOTAL.labels(op="batch", status="rejected").inc()
            logger.warning("Memory consolidation batch rejected at validation: %s", exc)
            return {"status": "rejected", "reason": str(exc), "added": 0, "updated": 0, "deleted": 0}

        if not ops:
            return {"status": "no_ops", "added": 0, "updated": 0, "deleted": 0}

        # Embed first, upsert vectors, and only then touch Postgres: a vector
        # failure aborts the batch with zero DB writes.
        write_ops = [o for o in ops if o.op != MemoryOperation.DELETE]
        vectors: list[list[float]] = []
        if write_ops:
            try:
                vectors = await gateway.embed(
                    [o.content for o in write_ops], caller="memory.consolidator"
                )
            except Exception as exc:
                MEMORY_OPS_TOTAL.labels(op="batch", status="failed").inc()
                logger.warning("Consolidator embedding failed; batch aborted: %s", exc)
                return {"status": "failed", "reason": str(exc), "added": 0, "updated": 0, "deleted": 0}
            if len(vectors) != len(write_ops):
                logger.warning("Consolidator embedding count mismatch; batch aborted")
                return {"status": "failed", "reason": "embedding count mismatch", "added": 0, "updated": 0, "deleted": 0}

        prepared_ops: list[dict] = []
        upserted_embedding_ids: list[uuid.UUID] = []
        vector_by_op = iter(vectors)
        try:
            for op in ops:
                if op.op == MemoryOperation.DELETE:
                    prepared_ops.append({
                        "op": op.op.value,
                        "target_id": str(op.target_id),
                    })
                    continue
                embedding_id = uuid.uuid4()
                memory_id = uuid.uuid4()
                layer = op.layer or (
                    MemoryLayer.L2_PROJECT if project_id else MemoryLayer.L3_GLOBAL
                )
                mtype = op.memory_type or MemoryType.FACT
                payload = _payload(
                    user_uuid,
                    project_id if layer == MemoryLayer.L2_PROJECT else None,
                    layer, mtype, op.content, memory_id,
                )
                await _to_thread_upsert(embedding_id, next(vector_by_op), payload)
                upserted_embedding_ids.append(embedding_id)
                prepared_ops.append({
                    "op": op.op.value,
                    "target_id": str(op.target_id) if op.target_id else None,
                    "layer": layer.value,
                    "memory_type": mtype.value,
                    "content": op.content,
                    "content_hash": memory_content_hash(op.content),
                    "memory_id": str(memory_id),
                    "embedding_id": str(embedding_id),
                })
        except Exception as exc:
            MEMORY_QDRANT_SYNC_FAILURES_TOTAL.labels(op="consolidate").inc()
            logger.warning("Consolidator Qdrant upsert failed; batch aborted, cleaning up: %s", exc)
            await _delete_vectors_async(upserted_embedding_ids)
            return {"status": "failed", "reason": str(exc), "added": 0, "updated": 0, "deleted": 0}

        try:
            source_task_uuid = str(uuid.UUID(str(source_task_id))) if source_task_id else None
        except (TypeError, ValueError):
            source_task_uuid = None
        job = {
            "user_id": str(user_uuid),
            "project_id": str(project_id) if project_id else None,
            "source_task_id": source_task_uuid,
            "ops": prepared_ops,
        }
        try:
            applied = await run_db_task(
                _apply_ops_sync, job, operation="memory.consolidator.apply"
            )
        except BatchRejected as exc:
            logger.warning("Consolidator apply rejected (race): %s", exc)
            await _delete_vectors_async(upserted_embedding_ids)
            MEMORY_OPS_TOTAL.labels(op="batch", status="rejected").inc()
            return {"status": "rejected", "reason": str(exc), "added": 0, "updated": 0, "deleted": 0}
        except Exception as exc:
            logger.warning("Consolidator apply failed; cleaning up vectors: %s", exc, exc_info=True)
            await _delete_vectors_async(upserted_embedding_ids)
            return {"status": "failed", "reason": str(exc), "added": 0, "updated": 0, "deleted": 0}

        counts = applied["counts"]
        for stale in applied.get("stale_vectors", []):
            try:
                await _delete_vectors_async([uuid.UUID(stale["embedding_id"])])
            except Exception as exc:
                MEMORY_QDRANT_SYNC_FAILURES_TOTAL.labels(op="consolidate").inc()
                logger.warning("Stale vector delete failed after consolidate commit: %s", exc)
                _enqueue_resync(user_uuid, stale["memory_id"])
        dup_cleanup = applied.get("cleanup_embedding_ids", [])
        if dup_cleanup:
            await _delete_vectors_async([uuid.UUID(v) for v in dup_cleanup])

        for op_name, key in (("add", "added"), ("update", "updated"), ("delete", "deleted")):
            if counts.get(key):
                MEMORY_OPS_TOTAL.labels(op=op_name, status="applied").inc(counts[key])
        logger.info(
            "Memory consolidation applied user_id=%s added=%s updated=%s deleted=%s skipped=%s",
            user_uuid, counts["added"], counts["updated"], counts["deleted"],
            counts["skipped_duplicates"],
        )
        return {
            "status": "applied",
            "added": counts["added"],
            "updated": counts["updated"],
            "deleted": counts["deleted"],
            "skipped_duplicates": counts["skipped_duplicates"],
        }


async def _to_thread_upsert(embedding_id, vector, payload) -> None:
    await asyncio.to_thread(
        qdrant_manager.upsert_vector,
        collection_name=settings.QDRANT_COLLECTION_MEMORIES,
        embedding_id=embedding_id,
        vector=vector,
        payload=payload,
    )


async def _delete_vectors_async(embedding_ids: list[uuid.UUID]) -> None:
    if not embedding_ids:
        return
    await asyncio.to_thread(
        qdrant_manager.delete_vectors,
        settings.QDRANT_COLLECTION_MEMORIES,
        list(embedding_ids),
    )


def _enqueue_resync(user_id, memory_id) -> None:
    try:
        from app.tasks.memory_tasks import resync_memory_vector_task

        resync_memory_vector_task.delay(str(user_id), str(memory_id))
    except Exception:
        logger.warning(
            "Failed to enqueue memory resync memory_id=%s", memory_id, exc_info=True
        )
