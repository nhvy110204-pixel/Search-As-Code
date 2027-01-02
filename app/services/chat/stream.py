import json
import asyncio
import logging
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from sqlalchemy.orm import Session, sessionmaker

from app.config.plans import get_plan
from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.langfuse_tracing import get_langfuse_callback
from app.core.llm.pricing import estimate_cost_usd
from app.core.llm.usage_tracking import TokenUsageCollector, token_usage_scope
from app.services.llm.usage_ledger import persist_usage_records
from app.core.logger import service_boundary
from app.core.unit_of_work import UnitOfWork
from app.models.chat_session import ChatSession
from app.models.chat_stream_run import ChatStreamRun
from app.models.sac_task import SACTask
from app.models.user import User
from app.observability.metrics import record_chat_stream_started
from app.repositories.chat_message import ChatMessageRepository
from app.repositories.chat_session import ChatSessionRepository
from app.repositories.chat_stream_run import ChatStreamRunRepository
from app.repositories.chat_stream_event import ChatStreamEventRepository
from app.repositories.project import ProjectRepository
from app.repositories.user_llm_key import UserLLMKeyRepository
from app.schemas.dto.chat import ChatStreamRequest, PreparedChatStream
from app.schemas.dto.source import EvidenceRecord
from app.services.chat.idempotency import ChatStreamIdempotencyHandler
from app.services.chat.outcome import ChatStreamOutcomeHandler
from app.services.chat.preparer import ChatStreamPreparer
from app.services.chat.providers import ChatCompletionProvider, OpenAIChatCompletionProvider
from app.services.chat.semantic_cache import (
    semantic_cache,
    semantic_query_hash,
    should_cache_answer,
)
from app.observability.stage_timing import (
    ChatStageTimings,
    observe_async_stage,
    observe_chat_stage,
)
from app.services.chat.stream_registry import (
    StreamAttachment,
    get_stream_registry,
    never_disconnected,
)
from app.services.chat.stream_state import stream_state_manager
from app.services.chat.streamer import ChatStreamer
from app.services.chat.direct_rag_fallback import DirectRAGFallbackService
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
from app.services.agent.commands import (
    merge_command_exhaustive,
    merge_command_instructions,
    merge_command_mode,
    resolve_command,
    resolve_commands,
)
from app.services.agent.modes.plan import (
    PLAN_EVENT_TYPES,
    build_session_plan_context,
    reconcile_plan_state,
)
from app.services.agent.modes.router import ModeRouter
from app.services.agent.runtime.cancellation import (
    CancellationController,
    CancellationReason,
    StreamCancelled,
)
from app.services.agent.runtime.loop import (
    AgentLoopRunner,
    NodeHost,
    RecoverableAgentError,
    TerminalAgentError,
)
from app.services.agent.tools.host import ToolHost
from app.services.agent.runtime.sse_adapter import SACEventAdapter
from app.services.agent.runtime.state import AgentRunState, RunIdentity
from app.services.agent.runtime.stream_bus import AgentEvent, StreamBus
from app.services.agent.runtime.telemetry import get_telemetry_recorder
from app.services.chat.stream_preflight import (
    _history_evidence_hits,
    _meta_prior_evidence,
    _meta_public_citations,
    _resolve_citation_mode,
    _resolve_turn_commands,
    _user_turn_preferences,
    run_meta_answer,
)
from app.services.chat.stream_resume import (
    consume_attachment,
    consume_db_events,
    heartbeat_run,
    is_stale_run,
    is_stale_timestamp,
    load_journal_events,
    persist_stream_events,
    pump_events,
    reap_stale_streaming_runs,
    reclaim_stale_run,
    reclaim_stale_run_by_id,
    touch_run,
    watch_attachment_grace,
)
from app.services.chat.stream_runner import (
    _ANONYMOUS_RUN_KEY_PREFIX,
    _PENDING_BUDGET_FLUSH_TASKS,
    TaskBudgetExceeded,
    _StepUsageAccumulator,
    _create_native_runner,
    _delta_text_from_event,
    _is_recoverable_fallback_error,
    _register_run_in_rate_limits,
    _schedule_budget_flush,
)
from app.shared.language import detect_response_language

logger = logging.getLogger(__name__)


def _safe_debug_text(value: Any, limit: int = 2000) -> str:
    text = str(value or "")
    text = _SECRET_TEXT_PATTERN.sub("[redacted]", text)
    text = _PRIVATE_PATH_PATTERN.sub("[path redacted]", text)
    return text[:limit]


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
        self.stream_event_repo = ChatStreamEventRepository(db)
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

        requested_mode = ModeRouter().resolve_requested(payload.mode)

        _plan_session = self.session_repo.get(payload.session_id)
        if _plan_session is not None:
            self.db.expire(_plan_session)
        _plan_state = ((_plan_session.metadata_ or {}).get("plan") or {}) if _plan_session else {}
        logger.info(
            "plan state session_id=%s active=%s pending=%s has_doc=%s",
            payload.session_id,
            bool(_plan_state.get("active")) if isinstance(_plan_state, dict) else False,
            bool(_plan_state.get("pending_execution")) if isinstance(_plan_state, dict) else False,
            bool(_plan_state.get("doc")) if isinstance(_plan_state, dict) else False,
        )
        if not isinstance(_plan_state, dict):
            _plan_state = {}
        if _plan_session is not None:
            try:
                from app.repositories.session_event import SessionEventRepository

                _plan_rows = SessionEventRepository(self.db).list_recent_projector_events(
                    payload.session_id, event_types=PLAN_EVENT_TYPES, limit=50
                )
                _reconciled_plan = reconcile_plan_state(_plan_state, _plan_rows)
                _normalized_before = {
                    "doc": _plan_state.get("doc"),
                    "active": bool(_plan_state.get("active")),
                    "pending_execution": bool(_plan_state.get("pending_execution")),
                }
                if _reconciled_plan != _normalized_before:
                    _plan_state = _reconciled_plan
                    try:
                        _meta_now = dict(_plan_session.metadata_ or {})
                        _meta_now["plan"] = _reconciled_plan
                        _plan_session.metadata_ = _meta_now
                        self.db.commit()
                    except Exception:
                        logger.warning(
                            "Failed to persist reconciled plan state session_id=%s",
                            payload.session_id,
                            exc_info=True,
                        )
                        try:
                            self.db.rollback()
                        except Exception:
                            pass
            except Exception:
                logger.warning(
                    "Plan journal reconcile failed session_id=%s",
                    payload.session_id,
                    exc_info=True,
                )
                try:
                    self.db.rollback()
                except Exception:
                    pass
        _plan_doc_existing = _plan_state.get("doc") if _plan_state.get("active") else None
        _plan_execution_content: str | None = None
        _plan_active = bool(_plan_state.get("active"))
        if _plan_state.get("pending_execution") and _plan_state.get("doc") and _plan_session is not None:
            _plan_execution_content = str(_plan_state["doc"].get("content") or "")
            requested_mode = "normal"
            _plan_active = False
            _plan_doc_existing = None
        elif _plan_active:
            requested_mode = "plan"

        _session_plan_context: str | None = None
        if not _plan_execution_content and not _plan_active:
            _session_plan_context = build_session_plan_context(_plan_state.get("doc")) or None

        idempotent_run = self.idempotency.get_idempotent_run(user.id, payload.client_request_id)
        if idempotent_run:
            self.idempotency.validate_idempotent_payload(
                idempotent_run,
                payload.session_id,
                payload.parent_id,
                content,
                mode=requested_mode,
            )

            cursor = payload.resume_after_event_id or 0
            if idempotent_run.status in {ChatStreamStatus.STARTED, ChatStreamStatus.STREAMING}:
                attachment = get_stream_registry().get(str(idempotent_run.id))
                if attachment is not None and cursor >= (attachment.base_id or 1) - 1:
                    return self._attach_prepare_timings(
                        PreparedChatStream(
                            run_id=idempotent_run.id,
                            user_id=user.id,
                            session_id=payload.session_id,
                            user_message_id=idempotent_run.user_message_id,
                            assistant_message_id=idempotent_run.assistant_message_id,
                            messages=[],
                            sac_task_id=idempotent_run.id,
                            client_request_id=payload.client_request_id,
                            response_language=detect_response_language(content),
                            resume_attachment=attachment,
                            resume_after_event_id=cursor,
                        ),
                        prepare_started_at,
                        prepare_stage_timings_ms,
                    )
                if attachment is not None or not self._is_stale_run(idempotent_run):
                    logger.info(
                        "Resuming chat stream from durable journal run_id=%s cursor=%s",
                        idempotent_run.id,
                        cursor,
                    )
                    return self._attach_prepare_timings(
                        PreparedChatStream(
                            run_id=idempotent_run.id,
                            user_id=user.id,
                            session_id=payload.session_id,
                            user_message_id=idempotent_run.user_message_id,
                            assistant_message_id=idempotent_run.assistant_message_id,
                            messages=[],
                            sac_task_id=idempotent_run.id,
                            client_request_id=payload.client_request_id,
                            response_language=detect_response_language(content),
                            db_resume_run_id=str(idempotent_run.id),
                            resume_after_event_id=cursor,
                        ),
                        prepare_started_at,
                        prepare_stage_timings_ms,
                    )

                await asyncio.to_thread(self._reclaim_stale_run, idempotent_run)

            journal_events, _journal_status, _journal_updated = await asyncio.to_thread(
                self._load_journal_events, idempotent_run.id, cursor
            )
            if journal_events:
                logger.info(
                    "Replaying chat stream from durable journal run_id=%s cursor=%s journaled=%s",
                    idempotent_run.id,
                    cursor,
                    len(journal_events),
                )
                return self._attach_prepare_timings(
                    PreparedChatStream(
                        run_id=idempotent_run.id,
                        user_id=user.id,
                        session_id=payload.session_id,
                        user_message_id=idempotent_run.user_message_id,
                        assistant_message_id=idempotent_run.assistant_message_id,
                        messages=[],
                        sac_task_id=idempotent_run.id,
                        client_request_id=payload.client_request_id,
                        response_language=detect_response_language(content),
                        replay_events=journal_events,
                        resume_after_event_id=cursor,
                    ),
                    prepare_started_at,
                    prepare_stage_timings_ms,
                )
            replay_data = self.idempotency.prepare_idempotent_response(idempotent_run)
            return self._attach_prepare_timings(
                self._create_prepared_stream_for_replay(idempotent_run, replay_data),
                prepare_started_at,
                prepare_stage_timings_ms,
            )

        user_keys = self.llm_key_repo.list_for_user(user.id)
        uses_user_key = any(item.is_active for item in user_keys)

        await asyncio.to_thread(
            self.validator.enforce_rate_limits,
            user.id,
            get_plan(user.plan),
            uses_user_key,
        )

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

        from app.services.admin.runtime_config_service import get_runtime_bool
        from app.services.chat.followup import classify_followup, should_classify
        from app.services.llm.gateway import get_llm_gateway

        _llm_resolved: dict[str, Any] = {}

        async def _resolve_llm_for_followup() -> tuple[dict[str, Any], dict[str, Any] | None]:
            if "resolved" not in _llm_resolved:
                def _resolve():
                    _db = self.session_factory()
                    try:
                        with UnitOfWork(_db, read_only=True) as _uow:
                            return resolve_user_llm_config(_uow, user.id, effective_key_id)
                    finally:
                        _db.close()

                _llm_resolved["resolved"] = await asyncio.to_thread(_resolve)
            _resolved = _llm_resolved["resolved"]
            return dict(_resolved.api_keys or {}), _resolved.personal_config

        async def _followup_complete(
            _messages: list[dict[str, str]],
            *,
            caller: str,
            max_tokens: int,
            timeout_value: float,
        ) -> str:
            _keys, _personal = await _resolve_llm_for_followup()

            async def _call() -> str:
                _result = await get_llm_gateway().complete_once(
                    _messages,
                    user_llm_config=_personal,
                    legacy_api_keys=_keys,
                    reasoning_effort=(_personal or {}).get("reasoning_effort"),
                    caller=caller,
                    max_tokens=max_tokens,
                    temperature=0,
                )
                return str(_result.content or "")

            return await asyncio.wait_for(_call(), timeout=timeout_value)

        async def _compaction_summarize(system: str, human: str) -> str:
            return await _followup_complete(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": human},
                ],
                caller="chat.history_compaction",
                max_tokens=int(getattr(settings, "HISTORY_COMPACTION_MAX_OUTPUT_TOKENS", 1800) or 1800),
                timeout_value=float(getattr(settings, "HISTORY_COMPACTION_TIMEOUT_SECONDS", 30.0) or 30.0),
            )

        _early_preferences = _user_turn_preferences(user)
        _early_command_ids = payload.commands or (
            [payload.command] if payload.command else []
        )
        _manual_compact = any(
            d.id == "compact"
            for d in _resolve_turn_commands(
                _early_command_ids,
                _early_preferences["disabled_commands"],
                requested_mode
                or str(getattr(settings, "AGENT_DEFAULT_MODE", "normal") or "normal"),
            )
        )

        messages, conversation_history = await self.preparer.build_conversation_context_async(
            payload.session_id,
            content,
            payload.parent_id,
            llm_summarize=(
                _compaction_summarize
                if get_runtime_bool("HISTORY_COMPACTION_LLM_ENABLED", True)
                else None
            ),

            include_interrupted_assistant_anchor=(requested_mode == "chat"),

            record_history_checkpoint=True,
            force_compact=_manual_compact,
            compaction_reason="manual_compact" if _manual_compact else "trigger",
        )

        _branch_message_ids: list[str] = [
            str(entry.get("message_id"))
            for entry in (conversation_history or [])
            if isinstance(entry, dict) and entry.get("message_id")
        ]
        _history_checkpoint: dict[str, Any] | None = None
        _candidate_checkpoint = getattr(
            self.preparer, "last_history_checkpoint", None
        )
        if isinstance(_candidate_checkpoint, dict) and _candidate_checkpoint:
            _history_checkpoint = dict(_candidate_checkpoint)
        if requested_mode == "chat":
            if payload.parent_id is not None and conversation_history and not _branch_message_ids:
                logger.info(
                    "History branch ids undeterminable for projector session_id=%s; "
                    "projector will derive the chain from event parent links",
                    payload.session_id,
                )

        _history_events: list[dict[str, Any]] = []
        if requested_mode == "chat":
            try:
                from app.services.chat.event_projector import load_recent_session_events

                _event_limit = max(
                    200,
                    int(getattr(settings, "CHAT_HISTORY_LIMIT", 30) or 30) * 20,
                )

                _history_events = load_recent_session_events(
                    self.db, payload.session_id, limit=_event_limit,
                    branch_message_ids=list(_branch_message_ids) or None,
                )
            except Exception:
                logger.warning(
                    "History event load for projector failed session_id=%s",
                    payload.session_id,
                    exc_info=True,
                )
                _history_events = []

        _followup_mode: str | None = None
        _followup_rewritten: str | None = None
        effective_query = content

        if (
            requested_mode != "chat"
            and not _plan_active
            and not _plan_execution_content
            and get_runtime_bool("HISTORY_FOLLOWUP_ENABLED", True)
            and should_classify(content, conversation_history)
        ):
            async def _classify_complete(_msgs: list[dict[str, str]]) -> str:
                return await _followup_complete(
                    _msgs,
                    caller="chat.followup_classify",
                    max_tokens=300,
                    timeout_value=float(
                        getattr(settings, "HISTORY_FOLLOWUP_TIMEOUT_SECONDS", 15.0) or 15.0
                    ),
                )

            _decision = await classify_followup(
                content=content,
                history=conversation_history,
                complete_fn=_classify_complete,
            )
            if _decision.mode == "meta" and get_runtime_bool(
                "HISTORY_FOLLOWUP_META_ENABLED", True
            ):
                _followup_mode = "meta"
            elif (
                _decision.mode == "rewrite"
                and _decision.rewritten_query
                and get_runtime_bool("HISTORY_FOLLOWUP_REWRITE_ENABLED", True)
            ):
                _followup_mode = "rewrite"
                _followup_rewritten = _decision.rewritten_query
                effective_query = _decision.rewritten_query
                if messages:
                    messages[-1] = {**messages[-1], "content": _followup_rewritten}
            logger.info(
                "followup classification session_id=%s mode=%s rewritten_query=%s",
                payload.session_id,
                _followup_mode or "direct",
                _followup_rewritten,
            )

        _scope_block_reason: str | None = None
        _scope_event: dict[str, Any] | None = None
        _chat_mode_policy: str | None = None
        if requested_mode == "chat" or (
            requested_mode == "plan"
            and not _plan_doc_existing
            and not _plan_execution_content
        ):
            from app.services.chat.scope_gate import gate_for_turn, resolve_chat_mode_policy

            _chat_mode_policy = resolve_chat_mode_policy(project)

            async def _scope_complete(_msgs: list[dict[str, str]]) -> str:
                return await _followup_complete(
                    _msgs,
                    caller="chat.scope_classify",
                    max_tokens=200,
                    timeout_value=float(
                        getattr(settings, "HISTORY_SCOPE_TIMEOUT_SECONDS", 10.0) or 10.0
                    ),
                )

            _document_titles: list[str] = []
            try:
                from sqlalchemy import select as _select

                from app.models.document import Document as _Document

                _document_titles = list(
                    self.db.execute(
                        _select(_Document.file_name)
                        .where(
                            _Document.project_id == project_id,
                            _Document.is_deleted.is_(False),
                        )
                        .order_by(_Document.created_at.desc())
                        .limit(20)
                    ).scalars().all()
                )
            except Exception:
                logger.debug("Scope gate document titles lookup failed", exc_info=True)

            _scope_decision = await gate_for_turn(
                policy=_chat_mode_policy,
                gate_enabled=get_runtime_bool("HISTORY_SCOPE_GATE_ENABLED", True),
                content=content,
                history=conversation_history,
                project_name=getattr(project, "name", None),
                complete_fn=_scope_complete,
                effective_key_id=effective_key_id,
                document_titles=_document_titles,
            )
            _scope_event = {
                "policy": _chat_mode_policy, "scope": _scope_decision.scope,
                "blocked": _scope_decision.blocked, "reason": _scope_decision.reason,
            }
            if _scope_decision.blocked:
                _followup_mode = "scope_blocked"
                _scope_block_reason = _scope_decision.reason or "out_of_scope"
            logger.info(
                "scope gate session_id=%s policy=%s scope=%s blocked=%s reason=%s doc_titles=%s",
                payload.session_id,
                _chat_mode_policy,
                _scope_decision.scope,
                _scope_decision.blocked,
                _scope_block_reason,
                len(_document_titles),
            )

        response_language = detect_response_language(effective_query)
        cache_mode = requested_mode or "normal"
        query_hash = (
            None
            if _followup_mode == "meta" or requested_mode == "chat" or _plan_active or _plan_execution_content
            else semantic_query_hash(effective_query, response_language, cache_mode)
        )
        cache_lookup_started = time.perf_counter()
        cached_answer, lock_acquired = None, False
        if _followup_mode != "meta" and requested_mode != "chat" and not _plan_active and not _plan_execution_content:
            try:
                cached_answer, lock_acquired = await semantic_cache.get_or_lock(
                    effective_query,
                    project_id=str(project_id),
                    language=response_language,
                    mode=cache_mode,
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
            from app.services.agent.runtime.sse_payloads import complete_public_citations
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
            from app.services.chat.session_events import append_session_events
            try:
                with self.db.begin_nested():
                    append_session_events(
                        self.db, session_id=payload.session_id, run_id=run.id,
                        events=[
                            {"schema_version": 2, "event_type": "turn.started", "payload": {
                                "user_message_id": str(user_message.id),
                                "assistant_message_id": str(assistant_message.id),
                            }},
                            {"schema_version": 2, "event_type": "message.user", "payload": {
                                "message_id": str(user_message.id),
                                "parent_message_id": (
                                    str(user_message.parent_id)
                                    if getattr(user_message, "parent_id", None) else None
                                ),
                                "content": content,
                            }},
                            *(
                                [{
                                    "schema_version": 2,
                                    "event_type": "history.checkpoint",
                                    "payload": dict(_history_checkpoint),
                                }]
                                if _history_checkpoint
                                else []
                            ),
                            {"schema_version": 2, "event_type": "cache.hit", "payload": {}},
                            {"schema_version": 2, "event_type": "message.assistant", "payload": {
                                "message_id": str(assistant_message.id),
                                "parent_message_id": str(
                                    getattr(assistant_message, "parent_id", None)
                                    or user_message.id
                                ),
                                "content": cached_answer["content"],
                                "execution_mode": "semantic_cache",
                            }},
                            {"schema_version": 2, "event_type": "turn.finished",
                             "payload": {"status": "completed"}},
                        ],
                    )
            except Exception:
                logger.warning("Cache hit session event write failed run_id=%s", run.id, exc_info=True)
            self.db.commit()

            try:
                await asyncio.to_thread(
                    _register_run_in_rate_limits,
                    user.id,
                    run.id,
                    include_active=False,
                )
            except Exception as e:
                logger.warning("Failed to register cache-hit chat run in Redis: %s", e)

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
                    replay_citations=complete_public_citations(
                        cached_answer.get("citations") or [],
                        cached_answer.get("citation_evidence") or [],
                    ),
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

        try:
            await asyncio.to_thread(
                redis_cache_service.invalidate_history, payload.session_id
            )
        except Exception as e:
            logger.warning("Failed to invalidate the chat history cache: %s", e)

        if _plan_execution_content:
            self.db.expire(chat_session)
            _meta = dict(chat_session.metadata_ or {})
            _plan_now = dict(_meta.get("plan") or {})
            _plan_now["pending_execution"] = False
            _meta["plan"] = _plan_now
            chat_session.metadata_ = _meta
            _exec_doc = _plan_now.get("doc") if isinstance(_plan_now.get("doc"), dict) else {}
            from app.services.chat.session_events import append_session_events

            append_session_events(
                self.db,
                session_id=payload.session_id,
                run_id=None,
                events=[{
                    "event_type": "plan.execution_started",
                    "schema_version": 2,
                    "payload": {
                        "revision": _exec_doc.get("revision"),
                        "title": _exec_doc.get("title"),
                        "filename": _exec_doc.get("filename"),
                    },
                }],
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
            mode=requested_mode,
        )

        try:
            await asyncio.to_thread(
                _register_run_in_rate_limits,
                user.id,
                run.id,
                include_active=True,
            )
        except Exception as e:
            logger.warning("Failed to register active chat run in Redis: %s", e)

        self.db.commit()

        record_chat_stream_started()
        logger.info(
            "chat stream started run_id=%s session_id=%s user_id=%s client_request_id=%s",
            run.id,
            payload.session_id,
            user.id,
            payload.client_request_id,
        )

        _turn_preferences = _user_turn_preferences(user)
        _requested_command_ids = payload.commands or (
            [payload.command] if payload.command else []
        )
        _command_definitions = _resolve_turn_commands(
            _requested_command_ids,
            _turn_preferences["disabled_commands"],
            requested_mode or str(getattr(settings, "AGENT_DEFAULT_MODE", "normal") or "normal"),
        )
        _command_definition = _command_definitions[0] if _command_definitions else None

        _command_mode = merge_command_mode(_command_definitions)
        if _command_mode:
            requested_mode = ModeRouter().resolve_requested(_command_mode) or requested_mode
            if requested_mode not in ("chat", "plan") and _followup_mode == "scope_blocked":
                _followup_mode = None
                _scope_block_reason = None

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
                reasoning_effort=payload.reasoning_effort,
                citation_mode=_resolve_citation_mode(
                    payload.citation_mode,
                    _command_definitions,
                    user_default=_turn_preferences["citation_mode_default"],
                ),
                command=_command_definition.id if _command_definition else None,
                commands=[d.id for d in _command_definitions],
                disabled_tools=list(_turn_preferences["disabled_tools"]),
                disabled_commands=list(_turn_preferences["disabled_commands"]),
                citation_mode_default=_turn_preferences["citation_mode_default"],
                mode=requested_mode,
                plan_active=_plan_active,
                plan_doc_existing=_plan_doc_existing,
                plan_execution_content=_plan_execution_content,
                session_plan_context=_session_plan_context,
                followup_mode=_followup_mode,
                followup_rewritten_query=_followup_rewritten,
                scope_block_reason=_scope_block_reason,
                chat_mode_policy=_chat_mode_policy,
                scope_decision=_scope_event if requested_mode in ("chat", "plan") else None,
                history_events=_history_events if requested_mode == "chat" else [],
                branch_message_ids=(
                    list(_branch_message_ids) if requested_mode == "chat" else []
                ),
                parent_message_id=payload.parent_id,
                history_checkpoint=(
                    dict(_history_checkpoint) if _history_checkpoint else None
                ),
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

    async def _run_meta_answer(
        self,
        prepared: PreparedChatStream,
        directive_text: str,
        decrypted_keys: dict[str, Any],
        personal_llm_config: dict[str, Any] | None,
        cancellation: CancellationController,
    ) -> tuple[str, int, int] | None:
        return await run_meta_answer(
            prepared,
            directive_text,
            decrypted_keys,
            personal_llm_config,
            cancellation,
        )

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

    async def _recall_memory_context_text(
        self, prepared: PreparedChatStream, directive_text: str
    ) -> str:
        if not settings.MEMORY_RECALL_ENABLED or not prepared.user_id:
            return ""
        try:
            from app.services.agent.memory_service import MemoryService

            context = await MemoryService.recall_context(
                user_id=prepared.user_id,
                project_id=str(prepared.project_id) if prepared.project_id else None,
                query=directive_text,
            )
        except Exception:
            logger.warning(
                "Failed to recall long-term memories for simple RAG", exc_info=True
            )
            return ""
        lines: list[str] = []
        for item in (context.l2_project or []) + (context.l3_global or []):
            text = item if isinstance(item, str) else getattr(item, "content", "")
            if text:
                lines.append(f"- {text}")
        if not lines:
            return ""
        return (
            "Thông tin ghi nhớ dài hạn về người dùng (chỉ dùng để trả lời các "
            "câu hỏi về chính người dùng; đây không phải bằng chứng tài liệu "
            "và không được gắn trích dẫn [n] cho phần này):\n"
            + "\n".join(lines)
            + "\n\n"
        )

    def _schedule_post_answer_memory_extraction(
        self,
        prepared: PreparedChatStream,
        directive_text: str,
        answer_text: str,
        runner_config: dict,
    ) -> None:
        if not settings.MEMORY_CONSOLIDATION_ENABLED or not prepared.user_id:
            return
        answer = (answer_text or "").strip()
        if not answer:
            logger.info(
                "Skipping post-answer memory extraction: empty answer run_id=%s",
                prepared.run_id,
            )
            return
        from app.services.agent.steps.memory_extractor import memory_extractor_node

        state = {
            "user_id": str(prepared.user_id),
            "project_id": str(prepared.project_id) if prepared.project_id else None,
            "task_id": str(prepared.sac_task_id or prepared.run_id),
            "directive": directive_text,
            "turn_summaries": [
                {
                    "turn": 1,
                    "action": "chat_answer",
                    "outcome": (
                        f"User asked: {directive_text[:400]} "
                        f"Assistant answered: {answer[:1200]}"
                    ),
                }
            ],
        }

        async def _run() -> None:
            try:
                await asyncio.wait_for(
                    memory_extractor_node(state, runner_config), timeout=60.0
                )
            except Exception:
                logger.warning(
                    "Post-answer memory extraction failed (non-fatal)", exc_info=True
                )

        try:
            asyncio.create_task(_run())
        except RuntimeError:
            logger.warning(
                "No running event loop for memory extraction; skipping", exc_info=True
            )

    @service_boundary("Stream Chat Events")
    async def stream_events(
        self,
        prepared: PreparedChatStream,
        is_disconnected: Callable[[], Awaitable[bool]],
    ) -> AsyncIterator[dict[str, str]]:
        if prepared.resume_attachment is not None:
            async for resume_event in self._consume_attachment(
                prepared.resume_attachment, prepared.resume_after_event_id
            ):
                yield resume_event
            return

        if prepared.db_resume_run_id is not None:
            async for db_event in self._consume_db_events(
                prepared.db_resume_run_id, prepared.resume_after_event_id
            ):
                yield db_event
            return

        if prepared.replay_events is not None:
            for replay_event in prepared.replay_events:
                yield replay_event
            return

        attachment = StreamAttachment(
            run_id=str(prepared.run_id),
            assistant_message_id=str(prepared.assistant_message_id),
            user_id=str(prepared.user_id),
            client_request_id=prepared.client_request_id,
        )
        get_stream_registry().register(attachment)
        attachment.producer_task = asyncio.create_task(
            self._pump_events(attachment, prepared)
        )
        attachment.watchdog_task = asyncio.create_task(
            self._watch_attachment_grace(attachment)
        )
        async for event in self._consume_attachment(attachment, 0):
            yield event

    async def _pump_events(
        self, attachment: StreamAttachment, prepared: PreparedChatStream
    ) -> None:
        await pump_events(self, attachment, prepared, self._stream_events_inner)

    async def _watch_attachment_grace(self, attachment: StreamAttachment) -> None:
        await watch_attachment_grace(attachment)

    async def _consume_attachment(
        self, attachment: StreamAttachment, after_event_id: int
    ) -> AsyncIterator[dict[str, str]]:
        async for event in consume_attachment(attachment, after_event_id):
            yield event

    def _persist_stream_events(
        self, run_id: str, events: list[dict[str, str]]
    ) -> None:
        persist_stream_events(self.session_factory, run_id, events)

    def _load_journal_events(
        self, run_id: uuid.UUID, after_seq: int = 0
    ) -> tuple[list[dict[str, str]], str | None, Any]:
        return load_journal_events(self.session_factory, run_id, after_seq)

    async def _consume_db_events(
        self, run_id: str, after_seq: int
    ) -> AsyncIterator[dict[str, str]]:
        async for event in consume_db_events(self, run_id, after_seq):
            yield event

    def _is_stale_timestamp(self, updated: Any) -> bool:
        return is_stale_timestamp(updated)

    def _is_stale_run(self, run: Any) -> bool:
        return is_stale_run(run)

    def _touch_run(self, run_id: str) -> None:
        touch_run(self.session_factory, run_id)

    async def _heartbeat_run(self, run_id: str) -> None:
        await heartbeat_run(self, run_id)

    def _reclaim_stale_run_by_id(self, run_id: str) -> None:
        reclaim_stale_run_by_id(self, run_id)

    def _reclaim_stale_run(self, run: Any) -> None:
        reclaim_stale_run(self, run)

    @service_boundary("Reap Stale Chat Streams")
    def reap_stale_streaming_runs(self) -> int:
        return reap_stale_streaming_runs(self)

    async def _stream_events_inner(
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
                    "is_replay": True,
                    **(
                        {"execution_mode": prepared.replay_execution_mode}
                        if getattr(prepared, "replay_execution_mode", None)
                        else {}
                    ),
                },
            )
            return

        if prepared.replay_events is not None:
            for replay_event in prepared.replay_events:
                yield replay_event
            return

        stream_started_at = time.perf_counter()
        timings = ChatStageTimings(str(prepared.run_id), "routing")
        timings.stage_timings_ms.update(prepared.stage_timings_ms)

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
                if prepared.reasoning_effort and personal_llm_config:
                    personal_llm_config = {
                        **personal_llm_config,
                        "reasoning_effort": prepared.reasoning_effort,
                    }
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

        _anchor_holder: dict[str, Any] = {}

        def _anchor_extra_metadata() -> dict[str, Any] | None:
            holder_state = _anchor_holder.get("run_state")
            if holder_state is None:
                return None
            holder_values = getattr(holder_state, "values", None) or {}
            extra: dict[str, Any] = {}
            if holder_values.get("tool_records"):
                extra["tool_records"] = holder_values["tool_records"]
            if holder_values.get("tool_order"):
                extra["tool_order"] = list(holder_values["tool_order"])
            return extra or None

        def _anchor_session_events() -> list[dict[str, Any]]:
            holder_state = _anchor_holder.get("run_state")
            if holder_state is None:
                return []
            holder_values = getattr(holder_state, "values", None) or {}
            return list(holder_values.get("session_events") or [])

        def _anchor_content() -> str:
            content = "".join(content_parts)
            if content:
                return content
            holder_state = _anchor_holder.get("run_state")
            if holder_state is None:
                return content
            return str(
                (getattr(holder_state, "values", None) or {}).get("final_answer")
                or ""
            )

        cache_saved_or_enqueued = False

        usage_accumulator = _StepUsageAccumulator()

        cancellation = CancellationController(
            run_id=prepared.run_id,
            is_disconnected=is_disconnected,
        )
        await cancellation.start()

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
            nonlocal settled
            if settled:
                return None
            settled = True
            logger.info(
                "Ngắt luồng stream sớm: run_id=%s reason=%s",
                prepared.run_id,
                reason.value if reason else "unknown",
            )
            content = _anchor_content()
            if reason == CancellationReason.USER_CANCELLED:
                await asyncio.to_thread(
                    self.outcome.mark_cancelled, prepared, content, started_at,
                    extra_metadata=_anchor_extra_metadata(),
                    session_events=_anchor_session_events(),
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
                    extra_metadata=_anchor_extra_metadata(),
                    session_events=_anchor_session_events(),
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
                    extra_metadata=_anchor_extra_metadata(),
                    session_events=_anchor_session_events(),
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
                    first_content_at,
                    extra_metadata=_anchor_extra_metadata(),
                    session_events=_anchor_session_events(),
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
                resolved_event_id = _next_sse_id()
            return self.streamer._create_event(resolved_event_id, "error", payload)

        async def flush_budget_usage() -> tuple[bool, bool]:
            if usage_accumulator.write_in_flight:
                return False, False
            pending_input = usage_accumulator.input_tokens
            pending_output = usage_accumulator.output_tokens
            used_tokens = pending_input + pending_output
            if not used_tokens:
                usage_accumulator.clear_pending_steps()
                return False, False
            estimated_cost = estimate_cost_usd(
                (personal_llm_config or {}).get("model") or settings.CHAT_MODEL_NAME,
                pending_input,
                pending_output,
                fallback_input_per_1k=settings.ESTIMATED_INPUT_COST_PER_1K_TOKENS_USD,
                fallback_output_per_1k=settings.ESTIMATED_OUTPUT_COST_PER_1K_TOKENS_USD,
            )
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
                raise
            except Exception:
                usage_accumulator.write_in_flight = False
                raise
            usage_accumulator.write_in_flight = False
            usage_accumulator.take()
            usage_accumulator.clear_pending_steps()
            return task_exceeded, daily_exceeded

        yield self.streamer._create_event(
            event_id,
            "message.created",
            {"message_id": str(prepared.assistant_message_id)}
        )
        event_id += 1

        graph_setup_started = time.perf_counter()
        state_dir = Path(settings.SANDBOX_WORKSPACE_ROOT) / str(prepared.run_id)
        state_dir.mkdir(parents=True, exist_ok=True)
        evidence_dir = Path(settings.EVIDENCE_STORAGE_ROOT) / str(prepared.run_id)
        evidence_dir.mkdir(parents=True, exist_ok=True)

        trusted_evidence_dir = evidence_dir

        directive_text = ""
        if prepared.messages:
            directive_text = prepared.messages[-1].get("content", "")
        else:
            directive_text = "Analyze project sources"

        if getattr(prepared, "plan_execution_content", None):
            directive_text = (
                "Thực thi kế hoạch đã duyệt sau đây, trả lời kèm trích dẫn:\n\n"
                f"{prepared.plan_execution_content}\n\n"
                f"[Yêu cầu hiện tại của người dùng: {directive_text}]"
            )

        _disabled_commands = getattr(prepared, "disabled_commands", None) or []
        _command_definitions = _resolve_turn_commands(
            prepared.commands or ([prepared.command] if prepared.command else []),
            _disabled_commands,
            getattr(prepared, "mode", None),
        )
        _command_definition = _command_definitions[0] if _command_definitions else None
        command_instruction = merge_command_instructions(_command_definitions)
        command_exhaustive = merge_command_exhaustive(_command_definitions)
        _user_citation_default = getattr(prepared, "citation_mode_default", None)
        citation_mode = (
            _resolve_citation_mode(
                prepared.citation_mode,
                _command_definitions,
                user_default=_user_citation_default,
            )
            if prepared.citation_mode is not None
            or _command_definitions
            or _user_citation_default is not None
            else None
        )
        initial_state = {
            "task_id": str(prepared.sac_task_id or prepared.run_id),
            "directive": directive_text,
            "plan_active": bool(getattr(prepared, "plan_active", False)),
            "plan_doc_existing": getattr(prepared, "plan_doc_existing", None),
            "citation_mode": citation_mode,
            "command": _command_definition.id if _command_definition else None,
            "commands": [d.id for d in _command_definitions],
            "command_instruction": command_instruction,
            "command_exhaustive": command_exhaustive,

            "disabled_tools": list(getattr(prepared, "disabled_tools", None) or []),
            "disabled_commands": list(_disabled_commands),

            "chat_mode_policy": getattr(prepared, "chat_mode_policy", None),
            "conversation_history": prepared.conversation_history or [],
            "session_plan_context": getattr(prepared, "session_plan_context", None) or "",

            "history_events": list(getattr(prepared, "history_events", None) or []),

            "branch_message_ids": list(
                getattr(prepared, "branch_message_ids", None) or []
            ),
            "parent_message_id": (
                str(prepared.parent_message_id)
                if getattr(prepared, "parent_message_id", None) else None
            ),
            "history_checkpoint": getattr(prepared, "history_checkpoint", None),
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

        if getattr(prepared, "mode", None):
            initial_state["agent_mode"] = prepared.mode

        langfuse_callback = get_langfuse_callback(
            user_id=prepared.user_id,
            session_id=prepared.session_id,
            trace_id=prepared.run_id,
            project_id=project_id,
            assistant_message_id=prepared.assistant_message_id
        )

        adapter = None
        first_content_at: float | None = None

        def _next_sse_id() -> int:
            return adapter.next_event_id if adapter is not None else event_id

        timings.record("graph_setup", graph_setup_started)

        try:
            if (
                getattr(prepared, "followup_mode", None) == "meta"
                and getattr(prepared, "mode", None) != "chat"
                and not getattr(prepared, "plan_active", False)
                and not getattr(prepared, "plan_execution_content", None)
            ):
                _meta = await self._run_meta_answer(
                    prepared,
                    directive_text,
                    decrypted_keys,
                    personal_llm_config,
                    cancellation,
                )
                if _meta is not None:
                    _meta_text, _meta_in, _meta_out = _meta
                    if _meta_in or _meta_out:
                        usage_accumulator.record("history-meta", _meta_in, _meta_out)
                    settled = True
                    _meta_evidence = _meta_prior_evidence(
                        prepared.conversation_history or [], _meta_text
                    )
                    _meta_citations = _meta_public_citations(_meta_evidence)
                    with timings.measure("meta_response_persistence"):
                        await asyncio.to_thread(
                            self.outcome.mark_completed,
                            prepared,
                            _meta_text,
                            _meta_in,
                            _meta_out,
                            started_at,
                            time.perf_counter(),
                            citation_evidence=_meta_evidence,
                            session_events=[],
                        )
                    yield self.streamer._create_event(
                        event_id,
                        "message.delta",
                        {
                            "message_id": str(prepared.assistant_message_id),
                            "content": _meta_text,
                        },
                    )
                    event_id += 1
                    yield self.streamer._create_event(
                        event_id,
                        "message.done",
                        {
                            "message_id": str(prepared.assistant_message_id),
                            "content": _meta_text,
                            "citations": _meta_citations,
                            "prompt_tokens": _meta_in,
                            "completion_tokens": _meta_out,
                            "total_tokens": _meta_in + _meta_out,
                            "duration_ms": int((time.perf_counter() - started_at) * 1000),
                            "tps": 0,
                            "produced_files": [],
                            "is_fallback": False,
                            "execution_mode": "history_meta",
                            "stage_timings_ms": dict(timings.stage_timings_ms),
                        },
                    )
                    return
                logger.warning(
                    "History meta answer unavailable; falling back to agent pipeline run_id=%s",
                    prepared.run_id,
                )

            if (
                getattr(prepared, "followup_mode", None) == "scope_blocked"
                and getattr(prepared, "mode", None) in ("chat", "plan")
            ):
                from app.services.chat.scope_gate import scope_refusal_text

                _refusal_text = scope_refusal_text(
                    getattr(prepared, "chat_mode_policy", None) or "doc_creative",
                    mode_id=str(getattr(prepared, "mode", None) or "chat"),
                )
                settled = True
                with timings.measure("scope_refusal_persistence"):
                    await asyncio.to_thread(
                        self.outcome.mark_completed,
                        prepared,
                        _refusal_text,
                        0,
                        0,
                        started_at,
                        time.perf_counter(),
                        citation_evidence=[],
                        session_events=[],
                    )
                yield self.streamer._create_event(
                    event_id,
                    "message.delta",
                    {
                        "message_id": str(prepared.assistant_message_id),
                        "content": _refusal_text,
                    },
                )
                event_id += 1
                yield self.streamer._create_event(
                    event_id,
                    "message.done",
                    {
                        "message_id": str(prepared.assistant_message_id),
                        "content": _refusal_text,
                        "citations": [],
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "duration_ms": int((time.perf_counter() - started_at) * 1000),
                        "tps": 0,
                        "produced_files": [],
                        "is_fallback": False,
                        "execution_mode": "scope_refusal",
                        "stage_timings_ms": dict(timings.stage_timings_ms),
                    },
                )
                return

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
            from app.services.admin.runtime_config_service import get_runtime_bool

            if getattr(prepared, "mode", None) == "chat" and get_runtime_bool(
                "SESSION_EVENT_REALTIME_ENABLED", True
            ):
                from app.services.chat.session_events import RealtimeSessionEvents

                head = []
                if prepared.user_message_id:
                    head = [
                        {"event_type": "turn.started", "payload": {
                            "user_message_id": str(prepared.user_message_id),
                            "assistant_message_id": str(prepared.assistant_message_id),
                        }},
                        {"event_type": "message.user", "payload": {
                            "message_id": str(prepared.user_message_id),
                            "parent_message_id": (
                                str(prepared.parent_message_id)
                                if getattr(prepared, "parent_message_id", None) else None
                            ),
                            "content": directive_text,
                        }},
                    ]

                    _prepared_checkpoint = getattr(prepared, "history_checkpoint", None)
                    if isinstance(_prepared_checkpoint, dict) and _prepared_checkpoint:
                        head.append({
                            "event_type": "history.checkpoint",
                            "payload": dict(_prepared_checkpoint),
                        })
                    if getattr(prepared, "scope_decision", None):
                        head.append({"event_type": "scope.decision", "payload": prepared.scope_decision})
                run_state.values["_session_event_sink"] = (
                    RealtimeSessionEvents(self.session_factory, prepared.session_id, prepared.run_id),
                    head,
                )
            _anchor_holder["run_state"] = run_state

            async def _overflow_compaction_summarize(system: str, human: str) -> str:
                from app.services.llm.gateway import get_llm_gateway

                async def _call() -> str:
                    _result = await get_llm_gateway().complete_once(
                        [
                            {"role": "system", "content": system},
                            {"role": "user", "content": human},
                        ],
                        user_llm_config=personal_llm_config,
                        legacy_api_keys=decrypted_keys,
                        reasoning_effort=(personal_llm_config or {}).get("reasoning_effort"),
                        caller="chat.history_compaction",
                        max_tokens=int(
                            getattr(settings, "HISTORY_COMPACTION_MAX_OUTPUT_TOKENS", 1800) or 1800
                        ),
                        temperature=0,
                    )
                    return str(_result.content or "")

                return await asyncio.wait_for(
                    _call(),
                    timeout=float(
                        getattr(settings, "HISTORY_COMPACTION_TIMEOUT_SECONDS", 30.0) or 30.0
                    ),
                )

            runner_config = {
                "configurable": {
                    "thread_id": str(prepared.sac_task_id or prepared.run_id),
                    "user_api_keys": decrypted_keys,
                    "user_llm_config": personal_llm_config,
                    "history_compaction_summarize": _overflow_compaction_summarize,
                },
                "callbacks": [langfuse_callback] if langfuse_callback else [],
            }
            runner_task = asyncio.create_task(
                runner.run(run_state, runner_config)
            )

            async def _sample_and_flush_usage() -> None:
                current_total_tokens = int(
                    run_state.values.get("total_tokens", 0) or 0
                )
                if current_total_tokens <= 0:
                    return
                usage_accumulator.record(
                    "native-run", current_total_tokens, 0
                )
                task_exceeded, daily_exceeded = await flush_budget_usage()
                if task_exceeded or daily_exceeded:
                    cancellation.cancel(CancellationReason.BUDGET_EXCEEDED)
                    if daily_exceeded and not task_exceeded:
                        await mark_task_budget_exceeded_async(
                            prepared.sac_task_id or prepared.run_id
                        )
                    raise TaskBudgetExceeded(
                        "Task usage budget exceeded",
                        "daily_platform_budget"
                        if daily_exceeded
                        else "task_budget",
                    )

            buffered_delta: list[AgentEvent] = []
            validating_completed_at: float | None = None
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
                if cancel_task in done:
                    runner_task.cancel()
                    await asyncio.gather(
                        next_task, runner_task, return_exceptions=True
                    )

                    try:
                        await _sample_and_flush_usage()
                    except TaskBudgetExceeded:
                        pass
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
                if (
                    bus_event.type == "agent.validating_citations"
                    and bus_event.payload.get("status") == "completed"
                ):
                    validating_completed_at = time.perf_counter()
                if bus_event.type == "message.reset":
                    buffered_delta.clear()
                    first_content_at = None
                    for sse_event in adapter.adapt(bus_event):
                        yield sse_event
                    continue
                if bus_event.type == "message.delta":
                    if first_content_at is None:
                        first_content_at = time.perf_counter()

                        if validating_completed_at is not None:
                            timings.record(
                                "sac_citation_validation", validating_completed_at
                            )
                            timings.record(
                                "sac_answer_repair", validating_completed_at
                            )
                    buffered_delta.append(bus_event)
                    continue
                for sse_event in adapter.adapt(bus_event):
                    yield sse_event

                is_step_boundary = bus_event.type in {
                    "agent.sandbox_output",
                    "run.completed",
                } or (
                    bus_event.payload.get("status") == "completed"
                    and bus_event.type
                    in {"agent.plan", "agent.code", "agent.validating_citations"}
                )
                if is_step_boundary:
                    await _sample_and_flush_usage()
                if bus_event.type == "run.completed":
                    break
            try:
                await runner_task
            except StreamCancelled as exc:
                try:
                    await _sample_and_flush_usage()
                except TaskBudgetExceeded:
                    pass
                settle_event = await settle_for_cancellation(
                    cancellation.reason or exc.reason,
                    event_id_override=adapter.next_event_id,
                )
                if settle_event is not None:
                    yield settle_event
                return
            except RecoverableAgentError as exc:
                raise RuntimeError("graph unavailable") from exc

            with timings.measure("sac_final_state_load"):
                final_answer = (
                    run_state.synthesis.validated_final_answer
                    or run_state.values.get("final_answer")
                    or ""
                )
            if not final_answer:
                raise RuntimeError("Agent ended without a validated answer")
            total_tokens_native = int(
                run_state.values.get("total_tokens", 0) or 0
            )
            _token_usage = run_state.values.get("token_usage") or {}
            _usage_input = int(_token_usage.get("input_tokens") or 0)
            _usage_output = int(_token_usage.get("output_tokens") or 0)
            _usage_cached = int(_token_usage.get("cached_tokens") or 0)
            prompt_tokens_done = _usage_input or total_tokens_native
            completion_tokens_done = _usage_output
            total_tokens_done = (_usage_input + _usage_output) or total_tokens_native
            if total_tokens_done:
                usage_accumulator.record(
                    "native-run", total_tokens_done, 0
                )

            try:
                await asyncio.shield(_schedule_budget_flush(flush_budget_usage()))
            except asyncio.CancelledError:
                raise
            except Exception as flush_error:
                logger.warning(
                    "Pre-settle budget flush failed run_id=%s error_type=%s",
                    prepared.run_id,
                    type(flush_error).__name__,
                )
            settled = True
            elapsed_sec = time.perf_counter() - started_at

            _extra_metadata: dict[str, Any] = {}
            _tool_records = run_state.values.get("tool_records")
            if _tool_records:
                _extra_metadata["tool_records"] = _tool_records
            _tool_order = run_state.values.get("tool_order")
            if _tool_order:
                _extra_metadata["tool_order"] = list(_tool_order)
            with timings.measure("sac_response_persistence"):
                await asyncio.to_thread(
                    self.outcome.mark_completed,
                    prepared,
                    final_answer,
                    prompt_tokens_done,
                    completion_tokens_done,
                    started_at,
                    time.perf_counter(),
                    citation_evidence=run_state.synthesis.validated_evidence,
                    extra_metadata=_extra_metadata or None,
                    session_events=list(
                        run_state.values.get("session_events") or []
                    ),
                )
            from app.services.agent.runtime.sse_payloads import complete_public_citations
            public_citations = complete_public_citations(
                run_state.synthesis.citations, run_state.synthesis.validated_evidence
            )
            overall_status = (
                run_state.values.get("citation_overall_status")
                or run_state.synthesis.citation_overall_status
            )

            if (
                citation_mode == "verified"
                and prepared.query_hash
                and run_state.synthesis.citations
                and final_answer.strip()
                and should_cache_answer(overall_status, final_answer)
            ):
                cache_evidence = [
                    item.model_dump(mode="json")
                    if hasattr(item, "model_dump")
                    else item
                    for item in run_state.synthesis.validated_evidence
                ]
                cache_args = {
                    "query": directive_text,
                    "content": final_answer,
                    "prompt_tokens": prompt_tokens_done,
                    "completion_tokens": completion_tokens_done,
                    "query_hash": prepared.query_hash,
                    "project_id": project_id,
                    "language": prepared.response_language,
                    "citations": public_citations,
                    "citation_evidence": cache_evidence,
                    "user_id": str(prepared.user_id),
                    "citation_overall_status": str(
                        getattr(overall_status, "value", overall_status)
                    ),
                    "mode": prepared.mode or "normal",
                    "index_vector": False,
                }
                try:
                    cache_saved_or_enqueued = await asyncio.to_thread(
                        semantic_cache.save_sync, **cache_args
                    )
                    if cache_saved_or_enqueued:
                        try:
                            await asyncio.to_thread(
                                save_semantic_cache.delay,
                                directive_text,
                                final_answer,
                                prompt_tokens_done,
                                completion_tokens_done,
                                prepared.query_hash,
                                project_id,
                                prepared.response_language,
                                public_citations,
                                cache_evidence,
                                str(prepared.user_id),
                                str(getattr(overall_status, "value", overall_status)),
                                prepared.mode or "normal",
                            )
                        except Exception as cache_error:
                            logger.warning(
                                "Unable to enqueue semantic cache vector task_id=%s error_type=%s",
                                prepared.run_id,
                                type(cache_error).__name__,
                            )
                except Exception as cache_error:
                    logger.warning(
                        "Unable to save semantic cache task_id=%s error_type=%s",
                        prepared.run_id,
                        type(cache_error).__name__,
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
                            "citations": public_citations,
                            "prompt_tokens": prompt_tokens_done,
                            "completion_tokens": completion_tokens_done,
                            "total_tokens": total_tokens_done,
                            "cached_tokens": _usage_cached,
                            "cache_hit_rate": float(_token_usage.get("cache_hit_rate") or 0.0),
                            "token_usage_by_node": _token_usage.get("by_node") or {},
                            "duration_ms": int(elapsed_sec * 1000),
                            "tps": 0,
                            "produced_files": [],
                            "is_fallback": False,
                            "execution_mode": "plan_presented" if run_state.values.get("plan_presented") else "sac",
                            "stage_timings_ms": dict(timings.stage_timings_ms),
                        },
                    )
                ]
            ):
                yield sse_event
            return

        except asyncio.CancelledError:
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
                        _anchor_content(),
                        started_at,
                        first_content_at,
                        cancellation.reason,
                        extra_metadata=_anchor_extra_metadata(),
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
                prepared, _anchor_content(), "budget_exceeded",
                "Task usage budget exceeded", started_at, None,
                extra_metadata=_anchor_extra_metadata(),
                session_events=_anchor_session_events(),
            )
            yield self.streamer._create_event(
                _next_sse_id(),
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
                    prepared, _anchor_content(), "agent_failure",
                    type(exc).__name__, started_at, None,
                    extra_metadata=_anchor_extra_metadata(),
                    session_events=_anchor_session_events(),
                )
                yield self.streamer._create_event(
                    _next_sse_id(),
                    "error",
                    {
                        "message_id": str(prepared.assistant_message_id),
                        "code": "agent_failure",
                        "message": "Không thể xử lý câu trả lời lúc này. Vui lòng thử lại.",
                    },
                )
                return

            timings.set_execution_mode("direct_rag_fallback")

            fallback_start_id = _next_sse_id()
            try:
                fallback_memory_text = await self._recall_memory_context_text(
                    prepared, directive_text
                )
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
                    memory_context_text=fallback_memory_text,
                    session_events=_anchor_session_events(),
                )
                next_settle_id = fallback_start_id
                fallback_answer_parts: list[str] = []
                async for fallback_event in fallback_events:
                    fallback_answer_parts.append(_delta_text_from_event(fallback_event))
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
                self._schedule_post_answer_memory_extraction(
                    prepared=prepared,
                    directive_text=directive_text,
                    answer_text="".join(fallback_answer_parts) or "".join(content_parts),
                    runner_config={
                        "configurable": {
                            "thread_id": str(prepared.sac_task_id or prepared.run_id),
                            "user_api_keys": decrypted_keys,
                            "user_llm_config": personal_llm_config,
                        }
                    },
                )
            except asyncio.CancelledError:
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
                            _anchor_content(),
                            started_at,
                            first_content_at,
                            cancellation.reason,
                            extra_metadata=_anchor_extra_metadata(),
                            session_events=_anchor_session_events(),
                        )
                    except asyncio.CancelledError:
                        logger.warning(
                            "Cancelled while settling fallback chat stream run_id=%s",
                            prepared.run_id,
                        )
                raise
            return

        finally:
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

            try:
                await asyncio.shield(cancellation.aclose())
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Unable to close cancellation controller run_id=%s",
                    prepared.run_id,
                )

            try:
                flush_task = _schedule_budget_flush(flush_budget_usage())
                try:
                    task_exceeded, daily_exceeded = await asyncio.shield(flush_task)
                except asyncio.CancelledError:
                    logger.warning(
                        "Budget flush cancelled while finalizing run_id=%s; "
                        "it continues in the background",
                        prepared.run_id,
                    )
                    raise
                except Exception:
                    task_exceeded, daily_exceeded = await asyncio.shield(
                        _schedule_budget_flush(flush_budget_usage())
                    )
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
            except Exception as flush_error:
                logger.warning(
                    "Unable to flush the pending LLM usage run_id=%s error_type=%s",
                    prepared.run_id,
                    type(flush_error).__name__,
                )
            if prepared.query_hash and not cache_saved_or_enqueued:
                try:
                    await semantic_cache.release_lock_async(
                        prepared.query_hash,
                        str(prepared.project_id) if prepared.project_id else None,
                        prepared.response_language,
                        prepared.mode or "normal",
                    )
                except Exception:
                    logger.exception("Unable to release semantic cache lock task_id=%s", prepared.run_id)

            try:
                r = redis_cache_service.redis
                if r is not None:
                    active_key = f"chat:active:{prepared.user_id}"
                    await asyncio.to_thread(r.zrem, active_key, str(prepared.run_id))
            except Exception as e:
                logger.warning("Failed to remove active run from Redis: %s", e)

            if state_dir.exists():
                try:
                    await asyncio.to_thread(
                        shutil.rmtree, state_dir, ignore_errors=True
                    )
                except Exception:
                    pass
            evidence_dir = Path(settings.EVIDENCE_STORAGE_ROOT) / str(prepared.sac_task_id or prepared.run_id)
            if evidence_dir.exists():
                try:
                    await asyncio.to_thread(
                        shutil.rmtree, evidence_dir, ignore_errors=True
                    )
                except Exception:
                    logger.exception("Unable to clean trusted task evidence task_id=%s", prepared.run_id)
            timings.record("stream_total", stream_started_at)
            timings.log_summary()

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
        extra_metadata: dict[str, Any] | None = None,
        session_events: list[dict[str, Any]] | None = None,
    ) -> None:
        try:
            if reason == CancellationReason.USER_CANCELLED:
                self.outcome.mark_cancelled(
                    prepared, content, started_at, extra_metadata=extra_metadata,
                    session_events=session_events,
                )
            elif reason == CancellationReason.TOTAL_TIMEOUT:
                self.outcome.mark_failed(
                    prepared, content, "stream_timeout",
                    "Chat stream timed out", started_at, None,
                    extra_metadata=extra_metadata,
                    session_events=session_events,
                )
            elif reason == CancellationReason.BUDGET_EXCEEDED:
                self.outcome.mark_failed(
                    prepared, content, "budget_exceeded",
                    "Task usage budget exceeded", started_at, None,
                    extra_metadata=extra_metadata,
                    session_events=session_events,
                )
            elif reason == CancellationReason.CLIENT_DISCONNECTED:
                self.outcome.mark_disconnected(
                    prepared, content, started_at, first_delta_at,
                    extra_metadata=extra_metadata,
                    session_events=session_events,
                )
            elif stream_state_manager.is_cancelled(prepared.run_id):
                self.outcome.mark_cancelled(
                    prepared, content, started_at, extra_metadata=extra_metadata,
                    session_events=session_events,
                )
            else:
                self.outcome.mark_disconnected(
                    prepared,
                    content,
                    started_at,
                    first_delta_at,
                    extra_metadata=extra_metadata,
                    session_events=session_events,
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
        mode: str | None = None,
    ) -> ChatStreamRun:
        run = ChatStreamRun(
            user_id=user_id,
            session_id=session_id,
            client_request_id=client_request_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            status=ChatStreamStatus.STREAMING,
            model_name=settings.CHAT_MODEL_NAME,
            metadata_=self.idempotency.create_run_metadata(content, parent_id, mode),
        )
        self.db.add(run)
        self.db.flush()
        self.db.refresh(run)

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
            replay_execution_mode=(
                "plan_presented"
                if (
                    run.session is not None
                    and isinstance((run.session.metadata_ or {}).get("plan"), dict)
                    and isinstance(((run.session.metadata_ or {}).get("plan") or {}).get("doc"), dict)
                    and str((((run.session.metadata_ or {}).get("plan") or {}).get("doc") or {}).get("run_id") or "") == str(run.id)
                )
                else None
            ),
            replay_citations=replay_data.get("replay_citations") or [],
            replay_prompt_tokens=replay_data.get("replay_prompt_tokens", 0),
            replay_completion_tokens=replay_data.get("replay_completion_tokens", 0),
        )
