"""Main chat streaming service - orchestrates all components."""

import json
import asyncio
import logging
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from sqlalchemy.orm import Session, sessionmaker

from app.config.plans import get_plan
from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.langfuse_tracing import get_langfuse_callback
from app.core.llm_factory import get_llm_client
from app.core.logger import service_boundary
from app.core.unit_of_work import UnitOfWork
from app.graph.graphs.agent_graph import agent_graph
from app.models.chat_session import ChatSession
from app.models.chat_stream_run import ChatStreamRun
from app.models.sac_task import SACTask
from app.models.user import User
from app.observability.metrics import record_chat_stream_started
from app.repositories.chat_message import ChatMessageRepository
from app.repositories.chat_session import ChatSessionRepository
from app.repositories.chat_stream_run import ChatStreamRunRepository
from app.repositories.project import ProjectRepository
from app.repositories.user_llm_key import UserLLMKeyRepository
from app.schemas.dto.chat import ChatStreamRequest, PreparedChatStream
from app.schemas.dto.source import EvidenceRecord
from app.services.chat.idempotency import ChatStreamIdempotencyHandler
from app.services.chat.outcome import ChatStreamOutcomeHandler
from app.services.chat.preparer import ChatStreamPreparer
from app.services.chat.providers import ChatCompletionProvider, OpenAIChatCompletionProvider
from app.services.chat.semantic_cache import semantic_cache, semantic_query_hash
from app.services.chat.stage_timing import (
    ChatStageTimings,
    observe_async_stage,
    observe_chat_stage,
)
from app.services.chat.stream_state import stream_state_manager
from app.services.chat.streamer import ChatStreamer
from app.services.chat.sac_graph_streamer import (
    SACGraphStreamer,
    hit_matches_evidence as _hit_matches_evidence,
    retrieval_event_payload as _retrieval_event_payload,
    safe_debug_text as _safe_debug_text,
)
from app.services.chat.direct_rag_fallback import DirectRAGFallbackService
from app.services.chat.simple_rag import should_use_simple_rag
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.services.chat.validators import ChatStreamValidator
from app.services.user.llm_key_resolver import resolve_user_llm_config
from app.services.core.redis_service import redis_cache_service
from app.shared.enums import ChatStreamStatus, CitationValidationStatus, TaskStatus
from app.tasks.chat_tasks import save_semantic_cache
from app.services.agent.budget_service import (
    mark_task_budget_exceeded_async,
    record_platform_daily_usage_async,
    record_task_usage_async,
)
from app.services.agent.runtime.cancellation import (
    CancellationController,
    CancellationReason,
)
from app.services.agent.runtime.loop import (
    AgentLoopRunner,
    LangGraphNodeHost,
    RecoverableAgentError,
    TerminalAgentError,
)
from app.services.agent.runtime.sse_adapter import SACEventAdapter
from app.services.agent.runtime.state import AgentRunState, RunIdentity
from app.services.agent.runtime.stream_bus import AgentEvent, StreamBus
from app.services.agent.runtime.telemetry import get_telemetry_recorder
from app.shared.language import detect_response_language

logger = logging.getLogger(__name__)

_SAC_GRAPH_NODES = frozenset(
    {
        "planner",
        "reasoner",
        "executor",
        "execution_validator",
        "observer",
        "finalizer",
        "citation_validator",
        "memory_extractor",
    }
)


def _history_evidence_hits(history: list[dict[str, Any]]) -> list[Any]:
    latest_assistant = next(
        (
            item
            for item in reversed(history)
            if isinstance(item, dict) and item.get("role") == "assistant"
        ),
        None,
    )
    if latest_assistant is None:
        return []
    citations = latest_assistant.get("citations")
    if not isinstance(citations, list):
        return []

    evidence_by_index: dict[int, dict[str, Any]] = {}
    for raw_record in citations:
        try:
            evidence = EvidenceRecord.model_validate(raw_record)
        except (TypeError, ValueError):
            continue
        evidence_by_index[evidence.evidence_index] = {
            "id": evidence.evidence_id,
            "title": "Source document",
            "score": 1.0,
            "content": "",
            "metadata": {
                "document_id": str(evidence.document_id),
                "chunk_id": str(evidence.chunk_id),
                "source_digest": evidence.source_digest,
                "page_index": evidence.page_index,
                "page_number": evidence.page_number,
                "crop": list(evidence.crop) if evidence.crop is not None else None,
                "parser_signature": evidence.parser_signature,
                "asset_type": evidence.asset_type,
                "image_refs": evidence.image_refs,
                "source_schema_version": 1,
            },
        }
    if not evidence_by_index:
        return []
    indexed_hits: list[Any] = [None] * max(evidence_by_index)
    for evidence_index, hit in evidence_by_index.items():
        indexed_hits[evidence_index - 1] = hit
    return indexed_hits


def _is_recoverable_fallback_error(exc: Exception) -> bool:
    if isinstance(exc, HTTPException):
        return False
    if isinstance(exc, (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError, TimeoutError)):
        return True
    if isinstance(exc, RuntimeError) and str(exc).strip().lower() == "graph unavailable":
        return True
    return type(exc).__name__ in {"ConnectTimeout", "ReadTimeout", "ConnectError", "RemoteProtocolError"}


def _safe_debug_text(value: Any, limit: int = 2000) -> str:
    text = str(value or "")
    text = _SECRET_TEXT_PATTERN.sub("[redacted]", text)
    text = _PRIVATE_PATH_PATTERN.sub("[path redacted]", text)
    return text[:limit]


class TaskBudgetExceeded(RuntimeError):
    def __init__(self, message: str, reason: str = "task_budget"):
        super().__init__(message)
        self.reason = reason


def _llm_event_usage(event: dict[str, Any]) -> tuple[int, int]:
    output = event.get("data", {}).get("output")
    usage = output.get("usage_metadata") if isinstance(output, dict) else getattr(output, "usage_metadata", None)
    if isinstance(usage, dict):
        return int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0)
    llm_output = output.get("llm_output") if isinstance(output, dict) else getattr(output, "llm_output", None)
    token_usage = llm_output.get("token_usage", {}) if isinstance(llm_output, dict) else {}
    return int(token_usage.get("prompt_tokens", 0) or 0), int(token_usage.get("completion_tokens", 0) or 0)


#: Prefix for the synthetic run key of a LangChain event that does not carry
#: a run id. Every such event gets its **own** key: collapsing them into a
#: single bucket would silently drop the usage of every call but the first
#: one (under-billing weakens the quota control).
_ANONYMOUS_RUN_KEY_PREFIX = "__anonymous_llm_run_"

#: Background budget flushes that are still running. The references are kept
#: so a flush that outlives the request (e.g. a cancelled stream) is not
#: garbage collected before it wrote the usage.
_PENDING_BUDGET_FLUSH_TASKS: set[asyncio.Task] = set()


def _schedule_budget_flush(coro) -> asyncio.Task:
    """Run a budget flush as a background task and keep a strong reference."""
    task = asyncio.ensure_future(coro)
    _PENDING_BUDGET_FLUSH_TASKS.add(task)
    task.add_done_callback(_PENDING_BUDGET_FLUSH_TASKS.discard)
    return task


def _create_native_runner(bus: StreamBus, cancellation: CancellationController) -> AgentLoopRunner:
    """Build the native runner (Phase 3). Patchable seam for tests."""
    return AgentLoopRunner(
        host=LangGraphNodeHost(), bus=bus, cancellation=cancellation
    )


class _StepUsageAccumulator:
    """Collects the token usage of the LLM steps of a single stream.

    Phase 0.5: the budget is accounted **per step**, not per event. LangChain
    can emit ``on_llm_end`` *and* ``on_chat_model_end`` for the very same LLM
    call, so the usage is tracked per LangChain run id and only the *new*
    tokens of a run are counted - the same call is never billed twice.

    ``take()`` returns the usage that still has to be written to the budget
    service and resets the pending counters, so a step is written exactly once.
    """

    def __init__(self) -> None:
        self._usage_by_run: dict[str, tuple[int, int]] = {}
        # Keys of the LLM steps whose usage has not been written yet.
        self._pending_steps: set[str] = set()
        self.input_tokens = 0
        self.output_tokens = 0
        # True while a budget write for the pending usage is in flight. A
        # cancelled write still completes in its worker thread, so the
        # residual flush must not write the same usage a second time.
        self.write_in_flight = False
        # Counter for the synthetic keys of events without a run id.
        self._anonymous_runs = 0

    @property
    def has_pending_step(self) -> bool:
        """True when the pending usage belongs to at least one LLM step."""
        return bool(self._pending_steps)

    def record(
        self, run_key: str, input_tokens: int, output_tokens: int
    ) -> tuple[int, int]:
        """Register the usage of an LLM run and return the newly seen tokens."""
        if run_key:
            key = run_key
        else:
            # No run id: the event cannot be matched to a previous one, so it
            # gets its own key and is billed on its own.
            self._anonymous_runs += 1
            key = f"{_ANONYMOUS_RUN_KEY_PREFIX}{self._anonymous_runs}__"
        previous_input, previous_output = self._usage_by_run.get(key, (0, 0))
        delta_input = max(0, input_tokens - previous_input)
        delta_output = max(0, output_tokens - previous_output)
        self._usage_by_run[key] = (
            max(previous_input, input_tokens),
            max(previous_output, output_tokens),
        )
        self.input_tokens += delta_input
        self.output_tokens += delta_output
        if delta_input or delta_output:
            self._pending_steps.add(key)
        return delta_input, delta_output

    def take(self) -> tuple[int, int]:
        """Return the pending usage and reset the accumulator."""
        pending = (self.input_tokens, self.output_tokens)
        self.input_tokens = 0
        self.output_tokens = 0
        return pending

    def clear_pending_steps(self) -> None:
        """Forget the steps that have just been written to the budget."""
        self._pending_steps.clear()


def _register_run_in_rate_limits(
    user_id: uuid.UUID,
    run_id: uuid.UUID,
    *,
    include_active: bool,
) -> None:
    """Register a chat run in the Redis rate limiter windows (blocking).

    Phase 0.5: this runs in a worker thread - the Redis round trips must not
    block the event loop while the stream is being prepared.
    """
    r = redis_cache_service.redis
    if r is None:
        return
    now_ts = datetime.now(timezone.utc).timestamp()
    run_id_str = str(run_id)

    if include_active:
        # Register in active concurrent streams ZSET
        active_key = f"chat:active:{user_id}"
        r.zadd(active_key, {run_id_str: now_ts + settings.CHAT_STREAM_TOTAL_TIMEOUT_SECONDS})
        r.expire(active_key, settings.CHAT_STREAM_TOTAL_TIMEOUT_SECONDS)

    # Increment per-minute request limit
    minute_key = f"chat:minute:{user_id}"
    r.zadd(minute_key, {run_id_str: now_ts})
    r.expire(minute_key, 60)

    # Increment daily limit
    daily_key = f"chat:daily:{user_id}"
    r.zadd(daily_key, {run_id_str: now_ts})
    r.expire(daily_key, 86400)


class ChatStreamService:

    def __init__(
        self,
        db: Session,
        provider: ChatCompletionProvider | None = None,
        session_factory: sessionmaker[Session] = SessionLocal,
    ):
        self.db = db
        self.session_factory = session_factory

        if provider is None:
            try:
                self.provider = OpenAIChatCompletionProvider()
            except Exception as exc:
                logger.error("Failed to initialize OpenAI provider: %s", exc)
                raise RuntimeError("Failed to initialize chat provider. Check API key configuration.") from exc
        else:
            self.provider = provider

        self.stream_run_repo = ChatStreamRunRepository(db)
        self.message_repo = ChatMessageRepository(db)
        self.session_repo = ChatSessionRepository(db)
        self.project_repo = ProjectRepository(db)
        self.llm_key_repo = UserLLMKeyRepository(db)

        self.validator = ChatStreamValidator(self.stream_run_repo)
        self.idempotency = ChatStreamIdempotencyHandler(self.stream_run_repo, self.message_repo)
        self.preparer = ChatStreamPreparer(db)
        self.streamer = ChatStreamer(self.provider)
        self.direct_rag_fallback = DirectRAGFallbackService(self)
        self.outcome = ChatStreamOutcomeHandler(session_factory, self.stream_run_repo)

    @service_boundary("Prepare Chat Stream")
    @observe_async_stage("chat_prepare")
    async def prepare_stream(self, payload: ChatStreamRequest, user: User) -> PreparedChatStream:
        prepare_started_at = time.perf_counter()
        prepare_stage_timings_ms: dict[str, float] = {}
        content = payload.message.strip()
        self.validator.validate_message(content)

        idempotent_run = self.idempotency.get_idempotent_run(user.id, payload.client_request_id)
        if idempotent_run:
            self.idempotency.validate_idempotent_payload(
                idempotent_run,
                payload.session_id,
                payload.parent_id,
                content,
            )
            replay_data = self.idempotency.prepare_idempotent_response(idempotent_run)
            return self._attach_prepare_timings(
                self._create_prepared_stream_for_replay(idempotent_run, replay_data),
                prepare_started_at,
                prepare_stage_timings_ms,
            )

        user_keys = self.llm_key_repo.list_for_user(user.id)
        uses_user_key = any(item.is_active for item in user_keys)
        # Phase 0.5: the rate limiter talks to Redis - run it in a worker
        # thread so the event loop is not stalled before the stream starts.
        await asyncio.to_thread(
            self.validator.enforce_rate_limits,
            user.id,
            get_plan(user.plan),
            uses_user_key,
        )

        # Tải ChatSession qua repository để xác định project_id và kiểm tra quyền sở hữu
        chat_session = self.session_repo.get(payload.session_id)
        if not chat_session:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Chat session not found"
            )
        if chat_session.user_id != user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Chat session does not belong to user"
            )
        project_id = chat_session.project_id
        project = self.project_repo.get(project_id)
        if not project or project.owner_user_id != user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Chat session project is not accessible"
            )

        effective_key_id = self._resolve_session_llm_key(user.id, chat_session, payload.llm_key_id)

        # Kiểm tra Semantic Cache (Lock và đọc cache)

        response_language = detect_response_language(content)
        query_hash = semantic_query_hash(content, response_language)
        cache_lookup_started = time.perf_counter()
        try:
            cached_answer, lock_acquired = await semantic_cache.get_or_lock(
                content,
                project_id=str(project_id),
                language=response_language,
            )
        finally:
            cache_lookup_duration = time.perf_counter() - cache_lookup_started
            prepare_stage_timings_ms["semantic_cache_lookup"] = round(
                cache_lookup_duration * 1000, 2
            )
            observe_chat_stage(
                "semantic_cache_lookup",
                cache_lookup_duration,
            )

        if cached_answer:
            cache_validation_started = time.perf_counter()
            try:
                cached_evidence = [
                    EvidenceRecord.model_validate(item)
                    for item in cached_answer.get("citation_evidence", [])
                ]
                statuses = create_citation_evidence_service().validate_evidence(
                    cached_evidence,
                    user_id=str(user.id),
                    project_id=str(project_id),
                )
                cache_is_current = bool(cached_evidence) and all(
                    statuses.get(item.evidence_id) == CitationValidationStatus.SUPPORTED
                    for item in cached_evidence
                )
                if not cache_is_current:
                    logger.info("Skipping cache entry with stale or unauthorized evidence")
                    cached_answer = None
            except Exception:
                logger.exception("Unable to validate cached citations; bypassing cache")
                cached_answer = None
            finally:
                cache_validation_duration = time.perf_counter() - cache_validation_started
                prepare_stage_timings_ms["semantic_cache_evidence_validation"] = round(
                    cache_validation_duration * 1000, 2
                )
                observe_chat_stage(
                    "semantic_cache_evidence_validation",
                    cache_validation_duration,
                )

        if cached_answer:
            # Cache Hit: Tạo nhanh tin nhắn ở trạng thái COMPLETED trong DB
            user_message, assistant_message = self.preparer.prepare_messages_for_cache_hit(
                payload.session_id,
                payload.parent_id,
                content,
                user.id,
                cached_answer["content"],
                citation_evidence=cached_answer.get("citation_evidence", []),
            )

            run = self._create_stream_run_for_cache_hit(
                user.id,
                payload.session_id,
                payload.client_request_id,
                user_message.id,
                assistant_message.id,
                content,
                payload.parent_id,
            )

            # Phase 0.5: the Redis rate limiter round trips are blocking -
            # run them in a worker thread so the event loop is not stalled.
            try:
                await asyncio.to_thread(
                    _register_run_in_rate_limits,
                    user.id,
                    run.id,
                    include_active=False,
                )
            except Exception as e:
                logger.warning("Failed to register cache-hit chat run in Redis: %s", e)

            # Phase 0.5: the conversation history cache lives in Redis - the
            # invalidation runs in a worker thread.
            try:
                await asyncio.to_thread(
                    redis_cache_service.invalidate_history, payload.session_id
                )
            except Exception as e:
                logger.warning("Failed to invalidate the chat history cache: %s", e)

            logger.info(
                f"Semantic Cache Hit hoàn tất: session_id={payload.session_id}, user_id={user.id}"
            )

            return self._attach_prepare_timings(
                PreparedChatStream(
                    run_id=run.id,
                    user_id=user.id,
                    project_id=project_id,
                    session_id=payload.session_id,
                    user_message_id=user_message.id,
                    assistant_message_id=assistant_message.id,
                    messages=[],
                    client_request_id=payload.client_request_id,
                    replay_content=cached_answer["content"],
                    replay_citations=cached_answer.get("citations", []),
                    replay_prompt_tokens=cached_answer.get("prompt_tokens", 0),
                    replay_completion_tokens=cached_answer.get("completion_tokens", 0),
                    query_hash=query_hash,
                    response_language=response_language,
                ),
                prepare_started_at,
                prepare_stage_timings_ms,
            )

        user_message, assistant_message = self.preparer.prepare_messages(
            payload.session_id,
            payload.parent_id,
            content,
            user.id,
        )

        # Phase 0.5: the conversation history cache lives in Redis - the
        # invalidation runs in a worker thread.
        try:
            await asyncio.to_thread(
                redis_cache_service.invalidate_history, payload.session_id
            )
        except Exception as e:
            logger.warning("Failed to invalidate the chat history cache: %s", e)

        messages, conversation_history = self.preparer.build_conversation_context(
            payload.session_id,
            content,
            payload.parent_id,
        )

        run = self._create_stream_run(
            user.id,
            payload.session_id,
            project_id,
            payload.client_request_id,
            user_message.id,
            assistant_message.id,
            content,
            payload.parent_id,
        )

        # Phase 0.5: the Redis rate limiter round trips are blocking - run them
        # in a worker thread so the event loop is not stalled while the stream
        # is prepared.
        try:
            await asyncio.to_thread(
                _register_run_in_rate_limits,
                user.id,
                run.id,
                include_active=True,
            )
        except Exception as e:
            logger.warning("Failed to register active chat run in Redis: %s", e)

        # The graph's sandbox/runner uses its own database sessions for SDK
        # telemetry and task-budget accounting. Persist the parent task before
        # returning the stream so those sessions can satisfy task foreign keys.
        self.db.commit()

        record_chat_stream_started()
        logger.info(
            "chat stream started run_id=%s session_id=%s user_id=%s client_request_id=%s",
            run.id,
            payload.session_id,
            user.id,
            payload.client_request_id,
        )

        return self._attach_prepare_timings(
            PreparedChatStream(
                run_id=run.id,
                sac_task_id=run.id,
                user_id=user.id,
                project_id=project_id,
                session_id=payload.session_id,
                user_message_id=user_message.id,
                assistant_message_id=assistant_message.id,
                messages=messages,
                conversation_history=conversation_history,
                client_request_id=payload.client_request_id,
                query_hash=query_hash if lock_acquired else None,
                response_language=response_language,
                llm_key_id=effective_key_id,
            ),
            prepare_started_at,
            prepare_stage_timings_ms,
        )

    def _resolve_session_llm_key(
        self,
        user_id: uuid.UUID,
        chat_session: ChatSession,
        requested_key_id: uuid.UUID | None,
    ) -> uuid.UUID | None:
        """Chốt khóa BYOK của phiên và lưu lại để các lượt sau dùng nhất quán."""
        effective_key_id = requested_key_id or chat_session.llm_key_id
        if effective_key_id is None:
            return None
        key = self.llm_key_repo.get(effective_key_id)
        if key is None or key.user_id != user_id:
            if requested_key_id is not None:
                raise HTTPException(status_code=400, detail="LLM key not found")
            effective_key_id = None
        elif not key.is_active:
            if requested_key_id is not None:
                raise HTTPException(status_code=400, detail="LLM key is inactive")
            effective_key_id = None
        if effective_key_id != chat_session.llm_key_id:
            chat_session.llm_key_id = effective_key_id
            self.db.commit()
        return effective_key_id

    @staticmethod
    def _attach_prepare_timings(
        prepared: PreparedChatStream,
        started_at: float,
        stage_timings_ms: dict[str, float],
    ) -> PreparedChatStream:
        timings = dict(stage_timings_ms)
        timings["chat_prepare"] = round((time.perf_counter() - started_at) * 1000, 2)
        return replace(prepared, stage_timings_ms=timings)

    @service_boundary("Cancel Owned Chat Stream")
    def cancel_owned_run(self, run_id: uuid.UUID, user_id: uuid.UUID) -> None:
        run = self.stream_run_repo.get_for_owner(run_id, user_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Chat run not found")
        if run.status not in {ChatStreamStatus.STARTED, ChatStreamStatus.STREAMING}:
            raise HTTPException(status_code=409, detail="Chat run is no longer active")
        stream_state_manager.flag_cancellation(run_id)

    def _persist_task_outputs(self, prepared, output_dir: Path, graph_state: dict) -> list[dict[str, Any]]:
        from app.services.agent.task_artifact_service import TaskArtifactService

        db = self.session_factory()
        try:
            items = TaskArtifactService.persist_outputs(
                db, task_id=prepared.run_id, output_dir=output_dir,
                coverage_score=graph_state.get("coverage_score"),
                confidence_score=graph_state.get("confidence_score"),
            )
            return [
                {
                    "artifact_id": str(item.id),
                    "download_url": f"/api/v1/artifacts/{item.id}/download",
                    "name": item.file_name,
                    "size": f"{round(item.file_size_bytes / 1024, 1)} KB",
                }
                for item in items
            ]
        except Exception:
            logger.exception("Unable to persist task output artifacts task_id=%s", prepared.run_id)
            db.rollback()
            return []
        finally:
            db.close()

    def _mark_execution_mode(self, prepared: PreparedChatStream, mode: str, reason: str | None = None) -> None:
        db = self.session_factory()
        try:
            with UnitOfWork(db) as uow:
                run = uow.chat_stream_runs.get(prepared.run_id)
                if run:
                    metadata = dict(run.metadata_) if isinstance(run.metadata_, dict) else {}
                    metadata.update({"execution_mode": mode})
                    if reason:
                        metadata["fallback_reason"] = reason
                    uow.chat_stream_runs.update(run, {"metadata_": metadata})
                task = uow.sac_tasks.get(prepared.sac_task_id or prepared.run_id)
                if task:
                    context = dict(task.context) if isinstance(task.context, dict) else {}
                    context.update({"execution_mode": mode})
                    if reason:
                        context["fallback_reason"] = reason
                    uow.sac_tasks.update(task, {"context": context})
        finally:
            db.close()

    @service_boundary("Stream Chat Events")
    async def stream_events(
        self,
        prepared: PreparedChatStream,
        is_disconnected: Callable[[], Awaitable[bool]],
    ) -> AsyncIterator[dict[str, str]]:
        if prepared.replay_content is not None:
            yield self.streamer._create_event(
                1,
                "message.done",
                {
                    "message_id": str(prepared.assistant_message_id),
                    "content": prepared.replay_content,
                    "citations": prepared.replay_citations or [],
                    "prompt_tokens": prepared.replay_prompt_tokens,
                    "completion_tokens": prepared.replay_completion_tokens,
                    "stage_timings_ms": prepared.stage_timings_ms,
                },
            )
            return

        stream_started_at = time.perf_counter()
        timings = ChatStageTimings(str(prepared.run_id), "routing")
        timings.stage_timings_ms.update(prepared.stage_timings_ms)
        # Resolve BYOK credentials (personal key or platform key) via UnitOfWork
        project_id = None
        personal_keys: dict[str, str] = {}
        personal_llm_config = None
        context_load_started = time.perf_counter()
        db_session = self.session_factory()
        try:
            with UnitOfWork(db_session, read_only=True) as uow:
                session_obj = uow.chat_sessions.get(prepared.session_id)
                if session_obj:
                    project_id = str(session_obj.project_id)
                resolved = resolve_user_llm_config(
                    uow, prepared.user_id, prepared.llm_key_id
                )
                personal_keys = resolved.api_keys
                personal_llm_config = resolved.personal_config
        except Exception as e:
            logger.error("Failed to fetch chat session/user via UnitOfWork in stream_sac_events: %s", e)
        finally:
            db_session.close()
            timings.record("request_context_load", context_load_started)

        with timings.measure("credential_decryption"):
            decrypted_keys = dict(personal_keys)

        if not project_id:
            timings.log_summary()
            yield self.streamer._create_event(
                1,
                "error",
                {
                    "message_id": str(prepared.assistant_message_id),
                    "code": "invalid_session",
                    "message": "Chat session does not have an associated project."
                }
            )
            return
        try:
            project_uuid = uuid.UUID(str(project_id))
        except (TypeError, ValueError, AttributeError):
            timings.log_summary()
            yield self.streamer._create_event(
                1,
                "error",
                {
                    "message_id": str(prepared.assistant_message_id),
                    "code": "invalid_session",
                    "message": "Chat session project id is invalid."
                }
            )
            return
        project_id = str(project_uuid)

        started_at = time.perf_counter()
        event_id = 1
        content_parts: list[str] = []
        cache_saved_or_enqueued = False
        # Phase 0.5: the LLM usage of the run is accumulated here and written
        # to the budget service once per completed LLM step.
        usage_accumulator = _StepUsageAccumulator()

        # Phase 2: one CancellationController owns every cancellation source
        # (ASGI disconnect, Redis user-cancel flag, total deadline, budget).
        # The watcher tasks are stopped in the finally block below.
        cancellation = CancellationController(
            run_id=prepared.run_id,
            is_disconnected=is_disconnected,
        )
        await cancellation.start()

        # Phase 2b: telemetry trace (fire-and-forget; never blocks the stream
        # and is a no-op in the test environment by default).
        telemetry = get_telemetry_recorder()
        telemetry_trace_id = telemetry.schedule_start_trace(
            user_id=prepared.user_id,
            name="sac_run",
            session_id=prepared.session_id,
            task_id=prepared.sac_task_id or prepared.run_id,
            metadata={"run_id": str(prepared.run_id)},
        )
        settled = False
        runner_task: asyncio.Task | None = None

        async def settle_for_cancellation(
            reason: CancellationReason | None,
            *,
            event_id_override: int | None = None,
        ) -> dict[str, str] | None:
            """Persist the single terminal settlement for a cancellation.

            Shared by the SaC loop, the simple-RAG branch and the direct-RAG
            fallback so every path settles exactly once with the same SSE
            error payload. Returns the error event to yield (or None when
            the run was already settled).

            ``event_id_override`` is required on paths whose events are
            numbered by someone else (native adapter counter, fallback
            service counter): the local ``event_id`` variable only tracks
            the LangGraph mapper, and reusing it would duplicate SSE ids.
            """
            nonlocal settled
            if settled:
                return None
            settled = True
            logger.info(
                "Ngắt luồng stream sớm: run_id=%s reason=%s",
                prepared.run_id,
                reason.value if reason else "unknown",
            )
            content = "".join(content_parts)
            if reason == CancellationReason.USER_CANCELLED:
                await asyncio.to_thread(
                    self.outcome.mark_cancelled, prepared, content, started_at
                )
                payload: dict[str, Any] = {
                    "message_id": str(prepared.assistant_message_id),
                    "code": "cancelled",
                    "stop_reason": "user_cancelled",
                    "message": "Stream cancelled by user",
                }
            elif reason == CancellationReason.TOTAL_TIMEOUT:
                await asyncio.to_thread(
                    self.outcome.mark_failed,
                    prepared, content, "stream_timeout",
                    "Chat stream timed out", started_at, None,
                )
                payload = {
                    "message_id": str(prepared.assistant_message_id),
                    "code": "stream_timeout",
                    "stop_reason": "stream_timeout",
                    "message": "Chat stream timed out",
                }
            elif reason == CancellationReason.BUDGET_EXCEEDED:
                await asyncio.to_thread(
                    self.outcome.mark_failed,
                    prepared, content, "budget_exceeded",
                    "Task usage budget exceeded", started_at, None,
                )
                payload = {
                    "message_id": str(prepared.assistant_message_id),
                    "code": "budget_exceeded",
                    "reason": "task_budget",
                    "stop_reason": "budget_exceeded",
                    "message": "Đã đạt giới hạn sử dụng cho tác vụ này.",
                }
            else:
                await asyncio.to_thread(
                    self.outcome.mark_disconnected,
                    prepared,
                    content,
                    started_at,
                    graph_event_mapper.first_content_at,
                )
                payload = {
                    "message_id": str(prepared.assistant_message_id),
                    "code": "disconnected",
                    "stop_reason": "client_disconnected",
                    "message": "Client disconnected before the stream completed",
                }
            if event_id_override is not None:
                resolved_event_id = event_id_override
            else:
                # The local event_id only advances when this loop assigns it
                # from the mapper; the mapper counter is always authoritative.
                try:
                    resolved_event_id = graph_event_mapper.next_event_id
                except NameError:
                    resolved_event_id = event_id
            return self.streamer._create_event(resolved_event_id, "error", payload)

        async def flush_budget_usage() -> tuple[bool, bool]:
            """Write the pending usage of the current step to the budget service.

            Returns the task/daily budget flags. The database writes run off
            the event loop (see app/services/agent/runtime/db.py). The pending
            usage is only cleared after the write succeeded, so a failed or
            cancelled write can be retried by the final flush.

            ``count_step`` is derived from the accumulator: the write counts
            one LLM step exactly once, no matter whether it is the write of
            the step itself or the residual flush of a cancelled stream.
            """
            if usage_accumulator.write_in_flight:
                # A previous write is still running in its worker thread; it
                # will persist the pending usage itself.
                return False, False
            pending_input = usage_accumulator.input_tokens
            pending_output = usage_accumulator.output_tokens
            used_tokens = pending_input + pending_output
            if not used_tokens:
                usage_accumulator.clear_pending_steps()
                return False, False
            estimated_cost = (
                pending_input * settings.ESTIMATED_INPUT_COST_PER_1K_TOKENS_USD
                + pending_output * settings.ESTIMATED_OUTPUT_COST_PER_1K_TOKENS_USD
            ) / 1000
            count_step = usage_accumulator.has_pending_step
            usage_accumulator.write_in_flight = True
            try:
                task_exceeded = await record_task_usage_async(
                    prepared.sac_task_id or prepared.run_id,
                    used_tokens,
                    estimated_cost,
                    count_step=count_step,
                )
                daily_exceeded = False
                if not personal_llm_config:
                    daily_exceeded = await record_platform_daily_usage_async(
                        prepared.user_id, used_tokens, estimated_cost
                    )
            except asyncio.CancelledError:
                # The worker thread still completes the write.
                raise
            except Exception:
                usage_accumulator.write_in_flight = False
                raise
            usage_accumulator.write_in_flight = False
            usage_accumulator.take()
            usage_accumulator.clear_pending_steps()
            return task_exceeded, daily_exceeded

        # Yield message.created
        yield self.streamer._create_event(
            event_id,
            "message.created",
            {"message_id": str(prepared.assistant_message_id)}
        )
        event_id += 1

        # Establish state dir
        graph_setup_started = time.perf_counter()
        state_dir = Path(settings.SANDBOX_WORKSPACE_ROOT) / str(prepared.run_id)
        state_dir.mkdir(parents=True, exist_ok=True)
        evidence_dir = Path(settings.EVIDENCE_STORAGE_ROOT) / str(prepared.run_id)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        # Keep trusted retrieval artifacts outside the model-readable workspace
        # for every runtime. Local and Docker SDK calls write there directly;
        # the graph validates and consumes them after sandbox execution.
        trusted_evidence_dir = evidence_dir

        # Build initial AgentState
        directive_text = ""
        if prepared.messages:
            directive_text = prepared.messages[-1].get("content", "")
        else:
            directive_text = "Analyze project sources"

        initial_state = {
            "task_id": str(prepared.sac_task_id or prepared.run_id),
            "directive": directive_text,
            "conversation_history": prepared.conversation_history or [],
            "history_evidence": _history_evidence_hits(
                prepared.conversation_history or []
            ),
            "history_reuse_approved": False,
            "state_dir": str(state_dir),
            "evidence_dir": str(trusted_evidence_dir),
            "project_id": project_id,
            "user_id": str(prepared.user_id),
            "turns": [],
            "current_turn": 0,
            "max_turns": 10,
            "selected_evidence": [],
            "selected_evidence_run_id": None,
            "selected_evidence_turn": None,
            "retrieval_artifact_status": "not_run",
            "retrieval_artifact_error": None,
            "artifact_recovery_count": 0,
            "artifact_recovery_required": False,
            "artifact_recovery_attempted": False,
            "last_failed_code": None,
            "evidence_reuse_approved": False,
            "execution_status": None,
            "messages": [],
            "total_sdk_calls": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "is_complete": False
        }

        # Initialize Langfuse callback handler
        langfuse_callback = get_langfuse_callback(
            user_id=prepared.user_id,
            session_id=prepared.session_id,
            trace_id=prepared.run_id,
            project_id=project_id,
            assistant_message_id=prepared.assistant_message_id
        )

        graph_event_mapper = SACGraphStreamer(
            self.streamer, str(prepared.assistant_message_id), event_id
        )
        timings.record("graph_setup", graph_setup_started)

        try:
            history_for_route = prepared.conversation_history or []
            route_started = time.perf_counter()
            use_simple_rag = should_use_simple_rag(directive_text, history_for_route)
            timings.record("intent_route", route_started)
            if use_simple_rag:
                timings.set_execution_mode("simple_rag")
                simple_events = await self.direct_rag_fallback.stream_events(
                    prepared=prepared,
                    project_id=project_uuid,
                    directive_text=directive_text,
                    decrypted_keys=decrypted_keys,
                    personal_llm_config=personal_llm_config,
                    started_at=started_at,
                    content_parts=content_parts,
                    event_id=event_id,
                    fallback_reason="single_document_fact_question",
                    execution_mode="simple_rag",
                    is_fallback=False,
                    timings=timings,
                )
                next_settle_id = event_id
                async for simple_event in simple_events:
                    if await cancellation.poll_once():
                        settle_event = await settle_for_cancellation(
                            cancellation.reason,
                            event_id_override=next_settle_id,
                        )
                        if settle_event is not None:
                            yield settle_event
                        return
                    yield simple_event
                    try:
                        next_settle_id = int(simple_event.get("id", next_settle_id)) + 1
                    except (TypeError, ValueError, AttributeError):
                        pass
                return

            if settings.AGENT_RUNTIME_ENGINE == "native":
                # Phase 3: native AgentLoopRunner + StreamBus + SACEventAdapter
                # run beside LangGraph behind the feature flag (default off).
                timings.set_execution_mode("sac")
                bus = StreamBus(run_id=str(prepared.run_id))
                runner = _create_native_runner(bus, cancellation)
                adapter = SACEventAdapter(
                    self.streamer,
                    str(prepared.assistant_message_id),
                    first_event_id=event_id,
                )
                run_state = AgentRunState.from_initial_values(
                    RunIdentity(
                        run_id=prepared.run_id,
                        task_id=prepared.sac_task_id or prepared.run_id,
                        session_id=prepared.session_id,
                        user_id=prepared.user_id,
                        project_id=project_uuid,
                        assistant_message_id=prepared.assistant_message_id,
                        response_language=prepared.response_language or "en",
                        directive=directive_text,
                    ),
                    initial_state,
                )
                runner_config = {
                    "configurable": {
                        "thread_id": str(prepared.sac_task_id or prepared.run_id),
                        "user_api_keys": decrypted_keys,
                        "user_llm_config": personal_llm_config,
                    },
                    "callbacks": [langfuse_callback] if langfuse_callback else [],
                }
                runner_task = asyncio.create_task(
                    runner.run(run_state, runner_config)
                )
                buffered_delta: list[AgentEvent] = []
                subscription = bus.subscribe(from_seq=0).__aiter__()
                while True:
                    next_task = asyncio.ensure_future(anext(subscription))
                    cancel_task = asyncio.ensure_future(cancellation.wait())
                    try:
                        done, _pending = await asyncio.wait(
                            {next_task, cancel_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        if not cancel_task.done():
                            cancel_task.cancel()
                        if not next_task.done():
                            next_task.cancel()
                        await asyncio.gather(
                            cancel_task, next_task, return_exceptions=True
                        )
                    if cancel_task in done and next_task not in done:
                        runner_task.cancel()
                        await asyncio.gather(
                            next_task, runner_task, return_exceptions=True
                        )
                        settle_event = await settle_for_cancellation(
                            cancellation.reason,
                            event_id_override=adapter.next_event_id,
                        )
                        if settle_event is not None:
                            yield settle_event
                        return
                    try:
                        bus_event = next_task.result()
                    except StopAsyncIteration:
                        break
                    if bus_event.type == "message.delta":
                        buffered_delta.append(bus_event)
                        continue
                    for sse_event in adapter.adapt(bus_event):
                        yield sse_event
                    if bus_event.type == "run.completed":
                        break
                try:
                    await runner_task
                except RecoverableAgentError as exc:
                    # Map to the recoverable shape the generic handler and
                    # the direct-RAG fallback already understand.
                    raise RuntimeError("graph unavailable") from exc
                final_answer = (
                    run_state.synthesis.validated_final_answer
                    or run_state.values.get("final_answer")
                    or ""
                )
                if not final_answer:
                    raise RuntimeError("Agent graph ended without a validated answer")
                total_tokens_native = int(
                    run_state.values.get("total_tokens", 0) or 0
                )
                if total_tokens_native:
                    usage_accumulator.record(
                        "native-run", total_tokens_native, 0
                    )
                settled = True
                elapsed_sec = time.perf_counter() - started_at
                with timings.measure("sac_response_persistence"):
                    await asyncio.to_thread(
                        self.outcome.mark_completed,
                        prepared,
                        final_answer,
                        total_tokens_native,
                        0,
                        started_at,
                        time.perf_counter(),
                        citation_evidence=run_state.synthesis.validated_evidence,
                    )
                for buffered in buffered_delta:
                    for sse_event in adapter.adapt(buffered):
                        yield sse_event
                for sse_event in adapter.adapt_many(
                    [
                        AgentEvent(
                            seq=0,
                            run_id=str(prepared.run_id),
                            type="message.done",
                            payload={
                                "message_id": str(prepared.assistant_message_id),
                                "content": final_answer,
                                "citations": run_state.synthesis.citations,
                                "prompt_tokens": total_tokens_native,
                                "completion_tokens": 0,
                                "total_tokens": total_tokens_native,
                                "duration_ms": int(elapsed_sec * 1000),
                                "tps": 0,
                                "produced_files": [],
                                "is_fallback": False,
                                "execution_mode": "sac",
                                "stage_timings_ms": dict(timings.stage_timings_ms),
                            },
                        )
                    ]
                ):
                    yield sse_event
                return

            # Run LangGraph using astream_events
            timings.set_execution_mode("sac")
            chain_starts: dict[str, tuple[str, float]] = {}
            llm_starts: dict[str, tuple[str, float]] = {}
            llm_first_tokens: set[str] = set()
            input_tokens_total = 0
            output_tokens_total = 0
            graph_stream = agent_graph.astream_events(
                initial_state,
                version="v1",
                config={
                    "configurable": {
                        "thread_id": str(prepared.sac_task_id or prepared.run_id),
                        "user_api_keys": decrypted_keys,
                        "user_llm_config": personal_llm_config,
                    },
                    "callbacks": [langfuse_callback] if langfuse_callback else []
                }
            )
            graph_iter = graph_stream.__aiter__()
            while True:
                # Phase 2: race the next graph event against cancellation so
                # a total timeout / user stop also interrupts a node that is
                # hung without emitting events (not just event boundaries).
                next_task = asyncio.ensure_future(anext(graph_iter))
                cancel_task = asyncio.ensure_future(cancellation.wait())
                try:
                    done, _pending = await asyncio.wait(
                        {next_task, cancel_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if not cancel_task.done():
                        cancel_task.cancel()
                    if not next_task.done():
                        next_task.cancel()
                    await asyncio.gather(
                        cancel_task, next_task, return_exceptions=True
                    )
                if cancel_task in done and next_task not in done:
                    await asyncio.gather(next_task, return_exceptions=True)
                    settle_event = await settle_for_cancellation(
                        cancellation.reason
                    )
                    if settle_event is not None:
                        yield settle_event
                    return
                try:
                    event = next_task.result()
                except StopAsyncIteration:
                    break
                # Phase 2: one CancellationController owns every source
                # (user flag in Redis, ASGI disconnect, total deadline). The
                # poll runs in a worker thread via is_cancelled_async.
                if await cancellation.poll_once():
                    settle_event = await settle_for_cancellation(
                        cancellation.reason
                    )
                    if settle_event is not None:
                        yield settle_event
                    return

                event_name = event.get("event")
                meta = event.get("metadata", {})
                node_name = meta.get("langgraph_node")
                run_key = str(event.get("run_id") or "")
                if event_name == "on_chain_start" and node_name in _SAC_GRAPH_NODES and run_key:
                    chain_starts[run_key] = (node_name, time.perf_counter())
                elif event_name in {"on_chain_end", "on_chain_error"} and run_key in chain_starts:
                    started_node, node_started_at = chain_starts.pop(run_key)
                    timings.record(f"sac_node_{started_node}", node_started_at)

                if event_name in {"on_llm_start", "on_chat_model_start"} and run_key:
                    llm_node = node_name if node_name in _SAC_GRAPH_NODES else "other"
                    llm_starts.setdefault(run_key, (llm_node, time.perf_counter()))
                elif event_name in {"on_llm_stream", "on_chat_model_stream"} and run_key:
                    llm_started = llm_starts.get(run_key)
                    if llm_started and run_key not in llm_first_tokens:
                        llm_first_tokens.add(run_key)
                        timings.record(
                            f"sac_llm_ttft_{llm_started[0]}",
                            llm_started[1],
                        )
                elif event_name in {
                    "on_llm_end",
                    "on_chat_model_end",
                    "on_llm_error",
                    "on_chat_model_error",
                } and run_key in llm_starts:
                    llm_node, llm_started_at = llm_starts.pop(run_key)
                    timings.record(f"sac_llm_total_{llm_node}", llm_started_at)

                if event_name in {"on_llm_end", "on_chat_model_end"}:
                    input_tokens, output_tokens = _llm_event_usage(event)
                    # Phase 0.5: only the tokens that were not seen for this
                    # LangChain run are counted, so a call that fires both
                    # on_llm_end and on_chat_model_end is billed once.
                    new_input_tokens, new_output_tokens = usage_accumulator.record(
                        run_key, input_tokens, output_tokens
                    )
                    input_tokens_total += new_input_tokens
                    output_tokens_total += new_output_tokens
                    if new_input_tokens or new_output_tokens:
                        # One budget write per completed LLM step.
                        task_exceeded, daily_exceeded = await flush_budget_usage()
                        if task_exceeded or daily_exceeded:
                            # Phase 2: budget exhaustion is a cancellation
                            # source for the controller (settlement below).
                            cancellation.cancel(CancellationReason.BUDGET_EXCEEDED)
                            if daily_exceeded and not task_exceeded:
                                await mark_task_budget_exceeded_async(
                                    prepared.sac_task_id or prepared.run_id
                                )
                            raise TaskBudgetExceeded(
                                "Task usage budget exceeded",
                                "daily_platform_budget" if daily_exceeded else "task_budget",
                            )

                event_id = graph_event_mapper.next_event_id
                for mapped_event in graph_event_mapper.map_event(event):
                    yield mapped_event

            if not graph_event_mapper.has_validated_answer:
                raise RuntimeError("Agent graph ended without a validated answer")

            event_id = graph_event_mapper.next_event_id
            # Fetch the final state of the graph to log outcome and return final answer
            with timings.measure("sac_final_state_load"):
                final_state = await agent_graph.aget_state(
                    config={
                        "configurable": {
                            "thread_id": str(prepared.sac_task_id or prepared.run_id),
                            "user_api_keys": decrypted_keys,
                            "user_llm_config": personal_llm_config,
                        }
                    }
                )
            final_answer = final_state.values.get("final_answer") or "".join(content_parts)

            # Only expose evidence references that passed the graph validator.
            citation_validation_started = time.perf_counter()
            validated_evidence = final_state.values.get("validated_evidence", [])
            repair_evidence: list[EvidenceRecord] = []
            repair_contents: dict[str, str] = {}
            repair_directive = str(
                final_state.values.get("directive") or directive_text or ""
            )
            try:
                answer_repair_started = time.perf_counter()
                from app.graph.nodes.citation_validator import _missing_answer_facets
                from app.graph.nodes.finalizer import _append_grounded_scope_repairs

                normalized_repair_query = repair_directive.casefold()
                comparison_requested = bool(
                    re.search(r"\bdieu\s+17\b", normalized_repair_query)
                    and re.search(r"\bdieu\s+(?:20|21)\b", normalized_repair_query)
                    and re.search(
                        r"(?:khác|so sánh|phân biệt|đối chiếu|compare)",
                        normalized_repair_query,
                    )
                )
                if _missing_answer_facets(repair_directive, final_answer) or comparison_requested:
                    raw_repair_evidence = final_state.values.get("evidence", []) or []
                    for raw_record in raw_repair_evidence:
                        try:
                            repair_evidence.append(EvidenceRecord.model_validate(raw_record))
                        except (TypeError, ValueError):
                            continue
                    if repair_evidence:
                        # Phase 0.5: the validation touches the database, Qdrant
                        # and the file system - run it in a worker thread so the
                        # event loop keeps serving other streams.
                        repair_statuses, repair_contents = await asyncio.to_thread(
                            create_citation_evidence_service().validate_evidence_with_content,
                            repair_evidence,
                            user_id=str(final_state.values.get("user_id") or prepared.user_id),
                            project_id=str(final_state.values.get("project_id") or project_id),
                        )
                        repair_evidence = [
                            record
                            for record in repair_evidence
                            if repair_statuses.get(record.evidence_id)
                            == CitationValidationStatus.SUPPORTED
                            and isinstance(repair_contents.get(record.evidence_id), str)
                        ]
                        repaired_answer = _append_grounded_scope_repairs(
                            final_answer,
                            repair_directive,
                            repair_evidence,
                            repair_contents,
                        )
                        if repaired_answer != final_answer:
                            final_answer = repaired_answer
                            cited_indices = {
                                int(marker)
                                for marker in re.findall(r"\[(\d+)\]", final_answer)
                            }
                            repaired_citations = [
                                record
                                for record in repair_evidence
                                if record.evidence_index in cited_indices
                            ]
                            if repaired_citations:
                                validated_evidence = repaired_citations
                            logger.info(
                                "Applied grounded answer repair before persistence",
                                extra={
                                    "run_id": str(prepared.run_id),
                                    "repair_evidence_count": len(repair_evidence),
                                    "citation_count": len(validated_evidence),
                                },
                            )
            except Exception as repair_error:
                logger.warning(
                    "Unable to apply final grounded answer repair",
                    extra={
                        "run_id": str(prepared.run_id),
                        "error_type": type(repair_error).__name__,
                    },
                )
            finally:
                timings.record("sac_answer_repair", answer_repair_started)

            citations = []
            if validated_evidence:
                try:
                    selected_run_id = final_state.values.get(
                        "selected_evidence_run_id"
                    )
                    selected_turn = final_state.values.get(
                        "selected_evidence_turn"
                    )
                    current_turn = final_state.values.get("current_turn", 0)
                    evidence_reuse_approved = (
                        final_state.values.get("evidence_reuse_approved") is True
                    )
                    history_reuse_approved = (
                        final_state.values.get("history_reuse_approved") is True
                    )
                    retrieved_hits = (
                        final_state.values.get("selected_evidence", [])
                        if selected_run_id == str(prepared.run_id)
                        and (
                            selected_turn == current_turn
                            or evidence_reuse_approved
                        )
                        else (
                            final_state.values.get("history_evidence", [])
                            if history_reuse_approved
                            else []
                        )
                    )
                    for evidence in validated_evidence:
                        evidence_data = (
                            evidence.model_dump(mode="json")
                            if hasattr(evidence, "model_dump")
                            else evidence
                        )
                        if not isinstance(evidence_data, dict):
                            logger.warning("Skipping malformed validated evidence response record")
                            continue
                        try:
                            evidence_record = EvidenceRecord.model_validate(evidence_data)
                        except (TypeError, ValueError):
                            logger.warning("Skipping invalid validated evidence event record")
                            continue
                        # Finalizer can rank and bound hits before assigning evidence
                        # indexes. Those indexes are local to its selected subset, while
                        # `selected_evidence` remains the original retrieval order. Match
                        # the immutable source identity instead of assuming both indexes
                        # refer to the same list position.
                        hit = next(
                            (
                                candidate
                                for candidate in retrieved_hits
                                if isinstance(candidate, dict)
                                and _hit_matches_evidence(candidate, evidence_record)
                            ),
                            None,
                        )
                        if hit is None:
                            logger.warning(
                                "Skipping retrieval event whose source metadata does not match validated evidence",
                                extra={"evidence_id": evidence_record.evidence_id},
                            )
                            continue
                        hit_title_value = hit.get("title") or hit.get("file_name") or "Source document"
                        hit_title = str(hit_title_value).replace("\\", "/").rsplit("/", 1)[-1]
                        if not hit_title:
                            hit_title = "Source document"
                        hit_score = hit.get("score", 1.0)
                        hit_content = hit.get("content")
                        hit_snippet = hit_content[:250] if isinstance(hit_content, str) else ""
                        public_citation = _retrieval_event_payload(
                            evidence_record,
                            title=hit_title,
                            score=hit_score,
                            snippet=hit_snippet,
                        )
                        citations.append(public_citation)
                        yield self.streamer._create_event(
                            event_id,
                            "agent.retrieval",
                            public_citation,
                        )
                        event_id += 1
                except (ValueError, TypeError) as cit_err:
                    logger.warning(
                        "Unable to prepare validated citation retrieval events",
                        extra={"error_type": type(cit_err).__name__},
                    )
            timings.record("sac_citation_validation", citation_validation_started)

            has_citation_marker = bool(re.search(r"\[(?:\d+|cit-[0-9a-f]{24})\]", final_answer))
            if has_citation_marker and not citations:
                logger.warning("Suppressing answer with citation markers but no validated source records")
                final_answer = (
                    "Mình chưa thể xác minh câu trả lời từ tài liệu của dự án."
                    if prepared.response_language == "vi"
                    else "I could not verify this answer from the project documents."
                )

            # TODO: Re-enable user-facing file creation only when the user explicitly requests it.
            # produced_files = self._persist_task_outputs(prepared, state_dir, final_state.values)
            produced_files: list[dict[str, Any]] = []

            # Mark complete in database
            elapsed_sec = time.perf_counter() - started_at
            duration_ms = int(elapsed_sec * 1000)
            prompt_tokens = input_tokens_total
            completion_tokens = output_tokens_total
            total_tokens = prompt_tokens + completion_tokens
            tps = round(completion_tokens / (elapsed_sec or 1))
            first_delta_at = graph_event_mapper.first_content_at

            settled = True
            with timings.measure("sac_response_persistence"):
                # Phase 0.5: the outcome write is blocking - run it in a worker
                # thread so the event loop keeps serving other streams.
                await asyncio.to_thread(
                    self.outcome.mark_completed,
                    prepared,
                    final_answer,
                    prompt_tokens,
                    completion_tokens,
                    started_at,
                    first_delta_at,
                    citation_evidence=validated_evidence,
                )

            if prepared.query_hash and citations and final_answer.strip():
                try:
                    save_semantic_cache.delay(
                        directive_text,
                        final_answer,
                        prompt_tokens,
                        completion_tokens,
                        prepared.query_hash,
                        project_id,
                        prepared.response_language,
                        citations,
                        [
                            item.model_dump(mode="json") if hasattr(item, "model_dump") else item
                            for item in validated_evidence
                        ],
                    )
                    cache_saved_or_enqueued = True
                except Exception:
                    logger.exception("Unable to enqueue semantic cache write task_id=%s", prepared.run_id)

            for content_chunk in graph_event_mapper.take_validated_answer_chunks(final_answer):
                if content_chunk:
                    yield self.streamer._create_event(
                        event_id,
                        "message.delta",
                        {
                            "message_id": str(prepared.assistant_message_id),
                            "content": content_chunk,
                        },
                    )
                    content_parts.append(content_chunk)
                    event_id += 1

            # Yield final message.done event with rich stats
            yield self.streamer._create_event(
                event_id,
                "message.done",
                {
                    "message_id": str(prepared.assistant_message_id),
                    "content": final_answer,
                    "citations": citations,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "duration_ms": duration_ms,
                    "tps": tps,
                    "produced_files": produced_files,
                    "is_fallback": False,
                    "execution_mode": "sac",
                    "stage_timings_ms": dict(timings.stage_timings_ms),
                }
            )

        except asyncio.CancelledError:
            # ASGI cancels the generator when the SSE client disconnects. Settle
            # the run/task before re-raising so quota and active-run counters are
            # released instead of leaving the run stuck in STREAMING.
            # Phase 0.5: the settle runs in a worker thread so the event loop
            # is not blocked; a second cancellation must not skip the write.
            # Phase 2: exactly one terminal settlement — skip when the
            # completed/budget paths already settled this run.
            if not settled:
                settled = True
                try:
                    try:
                        await asyncio.shield(cancellation.poll_once())
                    except asyncio.CancelledError:
                        pass
                    await asyncio.to_thread(
                        self._settle_cancelled_stream,
                        prepared,
                        "".join(content_parts),
                        started_at,
                        graph_event_mapper.first_content_at,
                        cancellation.reason,
                    )
                except asyncio.CancelledError:
                    logger.warning(
                        "Cancelled while settling chat stream outcome run_id=%s",
                        prepared.run_id,
                    )
            raise
        except TaskBudgetExceeded as exc:
            settled = True
            cancellation.cancel(CancellationReason.BUDGET_EXCEEDED)
            await asyncio.to_thread(
                self.outcome.mark_failed,
                prepared, "".join(content_parts), "budget_exceeded",
                "Task usage budget exceeded", started_at, None,
            )
            yield self.streamer._create_event(
                graph_event_mapper.next_event_id,
                "error",
                {
                    "message_id": str(prepared.assistant_message_id),
                    "code": "budget_exceeded",
                    "reason": exc.reason,
                    "stop_reason": "budget_exceeded",
                    "message": "Đã đạt giới hạn sử dụng cho tác vụ này.",
                },
            )
            return
        except Exception as exc:
            logger.exception("Error in stream_sac_events task_id=%s", prepared.run_id)
            if not settings.ENABLE_DIRECT_RAG_FALLBACK or not _is_recoverable_fallback_error(exc):
                settled = True
                await asyncio.to_thread(
                    self.outcome.mark_failed,
                    prepared, "".join(content_parts), "agent_failure",
                    type(exc).__name__, started_at, None,
                )
                yield self.streamer._create_event(
                    graph_event_mapper.next_event_id,
                    "error",
                    {
                        "message_id": str(prepared.assistant_message_id),
                        "code": "agent_failure",
                        "message": "Không thể xử lý câu trả lời lúc này. Vui lòng thử lại.",
                    },
                )
                return

            timings.set_execution_mode("direct_rag_fallback")
            # The mapper counter is authoritative for the next id (the local
            # event_id lags it after mapped yields).
            fallback_start_id = graph_event_mapper.next_event_id
            fallback_events = await self.direct_rag_fallback.stream_events(
                prepared=prepared,
                project_id=project_uuid,
                directive_text=directive_text,
                decrypted_keys=decrypted_keys,
                personal_llm_config=personal_llm_config,
                started_at=started_at,
                content_parts=content_parts,
                event_id=fallback_start_id,
                fallback_reason=type(exc).__name__,
                execution_mode="direct_rag_fallback",
                is_fallback=True,
                timings=timings,
            )
            next_settle_id = fallback_start_id
            async for fallback_event in fallback_events:
                if await cancellation.poll_once():
                    settle_event = await settle_for_cancellation(
                        cancellation.reason,
                        event_id_override=next_settle_id,
                    )
                    if settle_event is not None:
                        yield settle_event
                    return
                yield fallback_event
                try:
                    next_settle_id = int(fallback_event.get("id", next_settle_id)) + 1
                except (TypeError, ValueError, AttributeError):
                    pass
            return

        finally:
            # Phase 3: never leak a running native-loop task.
            if runner_task is not None and not runner_task.done():
                runner_task.cancel()
                try:
                    await asyncio.shield(
                        asyncio.gather(runner_task, return_exceptions=True)
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
            # Phase 2: stop the cancellation watchers first (shielded so a
            # cancellation in flight cannot strand them).
            try:
                await asyncio.shield(cancellation.aclose())
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Unable to close cancellation controller run_id=%s",
                    prepared.run_id,
                )
            # Phase 0.5: flush the usage that is still pending so the tokens of
            # a cancelled / failed stream are never lost. The write runs off
            # the event loop and is shielded from a second cancellation so the
            # accounting always reaches the budget service. It must not mask
            # the original error.
            try:
                flush_task = _schedule_budget_flush(flush_budget_usage())
                try:
                    task_exceeded, daily_exceeded = await asyncio.shield(flush_task)
                except asyncio.CancelledError:
                    # The shielded flush keeps running in the background; the
                    # cancellation itself is re-raised by the enclosing block.
                    logger.warning(
                        "Budget flush cancelled while finalizing run_id=%s; "
                        "it continues in the background",
                        prepared.run_id,
                    )
                    raise
                if task_exceeded or daily_exceeded:
                    await mark_task_budget_exceeded_async(
                        prepared.sac_task_id or prepared.run_id
                    )
                    logger.warning(
                        "Budget exceeded while flushing the pending usage run_id=%s",
                        prepared.run_id,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Unable to flush the pending LLM usage run_id=%s", prepared.run_id
                )
            if prepared.query_hash and not cache_saved_or_enqueued:
                try:
                    await semantic_cache.release_lock_async(
                        prepared.query_hash,
                        str(prepared.project_id) if prepared.project_id else None,
                        prepared.response_language,
                    )
                except Exception:
                    logger.exception("Unable to release semantic cache lock task_id=%s", prepared.run_id)
            # Clean up active run from Redis
            # Phase 0.5: the Redis round trip is blocking - run it in a worker
            # thread so the event loop keeps serving other streams.
            try:
                r = redis_cache_service.redis
                if r is not None:
                    active_key = f"chat:active:{prepared.user_id}"
                    await asyncio.to_thread(r.zrem, active_key, str(prepared.run_id))
            except Exception as e:
                logger.warning("Failed to remove active run from Redis: %s", e)

            # Clean up temp state directory
            if state_dir.exists():
                try:
                    shutil.rmtree(state_dir, ignore_errors=True)
                except Exception:
                    pass
            evidence_dir = Path(settings.EVIDENCE_STORAGE_ROOT) / str(prepared.sac_task_id or prepared.run_id)
            if evidence_dir.exists():
                try:
                    shutil.rmtree(evidence_dir, ignore_errors=True)
                except Exception:
                    logger.exception("Unable to clean trusted task evidence task_id=%s", prepared.run_id)
            timings.record("stream_total", stream_started_at)
            timings.log_summary()
            # Phase 2b: mirror stage timings + outcome into the telemetry
            # recorder (fire-and-forget, never blocks or fails the stream).
            try:
                telemetry.schedule_timing_spans(
                    telemetry_trace_id, dict(timings.stage_timings_ms)
                )
                telemetry.schedule_finish_trace(
                    telemetry_trace_id,
                    output={
                        "cancel_reason": cancellation.reason.value
                        if cancellation.reason
                        else None,
                        "settled": settled,
                    },
                    status="cancelled" if cancellation.is_cancelled else "success",
                )
            except Exception:
                logger.debug(
                    "Unable to schedule telemetry for run_id=%s",
                    prepared.run_id,
                    exc_info=True,
                )

    def _settle_cancelled_stream(
        self,
        prepared: PreparedChatStream,
        content: str,
        started_at: float,
        first_delta_at: float | None,
        reason: CancellationReason | None = None,
    ) -> None:
        """Persist a terminal state for a cancelled SSE stream exactly once.

        Phase 2: ``reason`` from the CancellationController decides the
        settlement; without it, fall back to the Redis user-cancel flag.
        """
        try:
            if reason == CancellationReason.USER_CANCELLED:
                self.outcome.mark_cancelled(prepared, content, started_at)
            elif reason == CancellationReason.TOTAL_TIMEOUT:
                self.outcome.mark_failed(
                    prepared, content, "stream_timeout",
                    "Chat stream timed out", started_at, None,
                )
            elif reason == CancellationReason.BUDGET_EXCEEDED:
                self.outcome.mark_failed(
                    prepared, content, "budget_exceeded",
                    "Task usage budget exceeded", started_at, None,
                )
            elif reason == CancellationReason.CLIENT_DISCONNECTED:
                self.outcome.mark_disconnected(
                    prepared, content, started_at, first_delta_at,
                )
            elif stream_state_manager.is_cancelled(prepared.run_id):
                self.outcome.mark_cancelled(prepared, content, started_at)
            else:
                self.outcome.mark_disconnected(
                    prepared,
                    content,
                    started_at,
                    first_delta_at,
                )
        except Exception:
            logger.exception(
                "Unable to settle cancelled chat stream run_id=%s",
                prepared.run_id,
            )

    def _create_stream_run(
        self,
        user_id: uuid.UUID,
        session_id: uuid.UUID,
        project_id: uuid.UUID,
        client_request_id: str | None,
        user_message_id: uuid.UUID,
        assistant_message_id: uuid.UUID,
        content: str,
        parent_id: uuid.UUID | None,
    ) -> ChatStreamRun:
        run = ChatStreamRun(
            user_id=user_id,
            session_id=session_id,
            client_request_id=client_request_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            status=ChatStreamStatus.STREAMING,
            model_name=settings.CHAT_MODEL_NAME,
            metadata_=self.idempotency.create_run_metadata(content, parent_id),
        )
        self.db.add(run)
        self.db.flush()
        self.db.refresh(run)

        # Use the run UUID as the SaC task/thread UUID so telemetry foreign keys
        # are valid before the first sandbox SDK call.
        task = SACTask(
            id=run.id,
            user_id=user_id,
            project_id=project_id,
            directive=content,
            status=TaskStatus.RUNNING,
            started_at=datetime.now(timezone.utc),
        )
        self.db.add(task)
        run.sac_task_id = task.id
        self.db.flush()

        # The Redis rate limiter windows are registered by ``prepare_stream``
        # through ``_register_run_in_rate_limits`` so the blocking Redis round
        # trips can run in a worker thread.
        return run

    def _create_stream_run_for_cache_hit(
        self,
        user_id: uuid.UUID,
        session_id: uuid.UUID,
        client_request_id: str | None,
        user_message_id: uuid.UUID,
        assistant_message_id: uuid.UUID,
        content: str,
        parent_id: uuid.UUID | None,
    ) -> ChatStreamRun:
        """Tạo đối tượng ChatStreamRun ở trạng thái COMPLETED khi trúng Semantic Cache."""
        run = ChatStreamRun(
            user_id=user_id,
            session_id=session_id,
            client_request_id=client_request_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            status=ChatStreamStatus.COMPLETED,
            model_name=settings.CHAT_MODEL_NAME,
            metadata_=self.idempotency.create_run_metadata(content, parent_id),
            completed_at=datetime.now(timezone.utc),
            duration_ms=0,
        )
        self.db.add(run)
        self.db.flush()
        self.db.refresh(run)

        # The Redis rate limiter windows are registered by ``prepare_stream``
        # through ``_register_run_in_rate_limits`` so the blocking Redis round
        # trips can run in a worker thread.
        return run

    def _create_prepared_stream_for_replay(
        self,
        run: ChatStreamRun,
        replay_data: dict,
    ) -> PreparedChatStream:
        return PreparedChatStream(
            run_id=run.id,
            user_id=run.user_id,
            project_id=run.session.project_id if run.session else None,
            session_id=run.session_id,
            user_message_id=run.user_message_id,
            assistant_message_id=run.assistant_message_id,
            messages=[],
            client_request_id=run.client_request_id,
            replay_content=replay_data.get("replay_content"),
            replay_prompt_tokens=replay_data.get("replay_prompt_tokens", 0),
            replay_completion_tokens=replay_data.get("replay_completion_tokens", 0),
        )
