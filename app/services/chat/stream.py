"""Main chat streaming service - orchestrates all components."""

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
from app.shared.language import detect_response_language

logger = logging.getLogger(__name__)


def _user_turn_preferences(user: Any) -> dict[str, Any]:
    """Slice-H preferences of an already-loaded user object (no DB read).

    Falls back to empty preferences for legacy/fake user objects without
    a ``metadata_`` mapping, so every existing caller keeps its behaviour.
    """
    from app.services.user.preferences_service import preferences_from_user

    return preferences_from_user(user)


def _resolve_turn_commands(command_ids, disabled_commands=(), mode_id=None) -> list:
    """Resolve command ids, dropping any the user disabled in settings.

    A disabled command behaves exactly like an unknown/unavailable id:
    it contributes no instruction, no citation hint and no exhaustive
    flag to the turn. Commands not applicable to the turn's mode are
    dropped the same way (defence in depth behind popup filtering).
    """
    disabled = {
        str(cid).strip().lower()
        for cid in (disabled_commands or ())
        if isinstance(cid, str) and cid.strip()
    }
    return [
        d
        for d in resolve_commands(command_ids, mode_id)
        if d.id not in disabled
    ]


def _resolve_citation_mode(requested: str | None, command=None, user_default=None) -> str:
    """Resolve one turn's citation mode (slices F + G + H).

    Priority, highest first: (1) the explicit per-turn request field,
    (2) the resolved command's ``citation_mode`` suggestion (slice G;
    ``command`` may be a ``CommandDefinition`` or a command id string),
    (3) the user's stored ``citation_mode_default`` preference (slice H;
    only ``"off"``/``"verified"`` count, ``None`` falls through),
    (4) the ``CITATION_MODE_DEFAULT`` setting (soft-validated: only
    ``"verified"`` opts in, strange values count as ``"off"``).
    Anything else falls back to that setting.

    The backend never parses a ``/cite`` (or any) textual command prefix
    out of the user message — the frontend strips commands/toggles and
    sends the structured fields on every turn. Session stickiness is
    therefore a frontend concern by design: there is no backend
    session mode and no DB column for it.
    """
    if isinstance(requested, str):
        normalized = requested.strip().lower()
        if normalized in {"off", "verified"}:
            return normalized
    if isinstance(command, (list, tuple)):
        from app.services.agent.commands import merge_command_citation_mode, resolve_commands

        _defs = [c for c in command if not isinstance(c, str)] + resolve_commands(
            [c for c in command if isinstance(c, str)]
        )
        suggestion = merge_command_citation_mode(_defs)
    else:
        definition = resolve_command(command) if isinstance(command, str) else command
        suggestion = getattr(definition, "citation_mode", None)
    if isinstance(suggestion, str):
        normalized = suggestion.strip().lower()
        if normalized in {"off", "verified"}:
            return normalized
    if isinstance(user_default, str):
        normalized = user_default.strip().lower()
        if normalized in {"off", "verified"}:
            return normalized
    from app.services.admin.runtime_config_service import get_runtime_str
    default = get_runtime_str("CITATION_MODE_DEFAULT", "verified")
    return "verified" if default.strip().lower() == "verified" else "off"


def _history_evidence_hits(history: list[dict[str, Any]]) -> list[Any]:
    latest_assistant = next(
        (
            item
            for item in reversed(history)
            if isinstance(item, dict)
            and item.get("role") == "assistant"
            and not item.get("_interrupted")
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


def _meta_prior_evidence(
    history: list[dict[str, Any]], answer: str
) -> list[dict[str, Any]]:
    """Prior citation records whose markers survive verbatim in a meta answer.

    Restating prior factual content keeps its original markers; attaching
    the matching prior records (same evidence indexes) preserves the
    marker->source mapping for later follow-ups. No new markers are made.
    """
    markers = {int(m) for m in re.findall(r"\[(\d+)\]", answer or "")}
    if not markers:
        return []
    latest_assistant = next(
        (
            item
            for item in reversed(history)
            if isinstance(item, dict)
            and item.get("role") == "assistant"
            and not item.get("_interrupted")
        ),
        None,
    )
    if latest_assistant is None:
        return []
    citations = latest_assistant.get("citations")
    if not isinstance(citations, list):
        return []
    return [
        record
        for record in citations
        if isinstance(record, dict) and record.get("evidence_index") in markers
    ]


def _meta_public_citations(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expose only validated prior evidence, retaining its original marker index."""
    from app.services.agent.runtime.sse_payloads import public_evidence_citations
    return public_evidence_citations(records)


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
    """Build the native runner (Phase 3). Patchable seam for tests.

    ``AGENT_TOOLS_ENABLED=False`` restores the plain NodeHost unchanged
    (the documented rollback path); otherwise ToolHost delegates to the
    same nodes and only the flag-gated paths differ.
    """
    from app.services.admin.runtime_config_service import get_runtime_bool
    host = (
        ToolHost(cancellation=cancellation, bus=bus)
        if get_runtime_bool("AGENT_TOOLS_ENABLED", True)
        else NodeHost()
    )
    return AgentLoopRunner(
        host=host, bus=bus, cancellation=cancellation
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


def _delta_text_from_event(event: Any) -> str:
    """Extract streamed text from an SSE event dict (for memory extraction).

    DirectRAGFallbackService never appends to the shared ``content_parts``
    list, so callers must accumulate deltas themselves. Event ``data`` may
    be a dict or a JSON string depending on the producer.
    """
    if not isinstance(event, Mapping):
        return ""
    if event.get("event") not in (None, "message.delta"):
        return ""
    data = event.get("data")
    if isinstance(data, Mapping):
        content = data.get("content")
        return content if isinstance(content, str) else ""
    if isinstance(data, str):
        try:
            parsed = json.loads(data)
        except (TypeError, ValueError):
            return ""
        if isinstance(parsed, Mapping):
            content = parsed.get("content")
            return content if isinstance(content, str) else ""
    return ""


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

        # Mode resolution happens first: the mode is part of the request
        # fingerprint (idempotency) and of the answer cache scope, so both
        # need the canonical id before anything else runs. An unknown or
        # disabled mode is ignored (fail-closed to the configured default).
        requested_mode = ModeRouter().resolve_requested(payload.mode)

        idempotent_run = self.idempotency.get_idempotent_run(user.id, payload.client_request_id)
        if idempotent_run:
            self.idempotency.validate_idempotent_payload(
                idempotent_run,
                payload.session_id,
                payload.parent_id,
                content,
                mode=requested_mode,
            )
            # Still-running run in this process: reattach to its attachment
            # and replay whatever the reconnecting client missed (fast
            # path; the attachment buffer is bounded, so a cursor behind
            # the trim point falls through to the durable journal).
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
                    # Live on another worker (or ahead of this process's
                    # trimmed buffer): poll the durable journal for the
                    # live tail instead of failing with 409.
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
                # No live attachment and the row is stale: the owning
                # worker is gone. Reclaim it (terminal journal event +
                # FAILED outcome) so the replay below can serve it.
                await asyncio.to_thread(self._reclaim_stale_run, idempotent_run)
            # Terminal run (or just reclaimed): replay the durable journal
            # verbatim when present — this preserves steps and the exact
            # terminal error across restarts and workers. Pre-journal
            # runs fall back to the legacy completed-content replay / 409.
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

        # --- Conversation assembly + follow-up/meta classification ---
        # History is assembled once, BEFORE the semantic-cache lookup, so a
        # rewritten follow-up caches under its standalone query and a meta
        # turn never touches the cache. Every turn that already has an
        # assistant reply is model-classified (no keyword gate, mirroring
        # the reference loops where the model sees history and decides);
        # a first turn has nothing to depend on and skips the call.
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

        # Manual /compact: force history compaction on this turn regardless
        # of the trigger (the turn still answers its question from the
        # compacted history). Resolved here, before assembly, from the same
        # structured command fields the later registry resolution uses;
        # a user-disabled /compact behaves as if never sent.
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
            # Mode Thường only: splice the nearest interrupted assistant
            # into history_context for the free-loop projector. Every
            # other mode keeps the COMPLETED-only history (and the
            # provider messages are never touched by the anchor).
            include_interrupted_assistant_anchor=(requested_mode == "chat"),
            # Every mode records a compaction checkpoint for the
            # settle-time history.checkpoint event (trigger, manual
            # /compact and overflow recovery alike).
            record_history_checkpoint=True,
            force_compact=_manual_compact,
            compaction_reason="manual_compact" if _manual_compact else "trigger",
        )
        # Phase B branch anchoring: branch ids come from the entries
        # the preparer just selected (its parent-chain walk), so no
        # second walk/query is needed. Empty with a parent/history is
        # "branch undeterminable" downstream (legacy fallback).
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
                logger.warning(
                    "History branch ids undeterminable for projector session_id=%s; "
                    "legacy projection will be used",
                    payload.session_id,
                )
        # Phase A event projector (mode Thường only): load a bounded
        # recent window of projector-relevant session events and carry
        # them on the prepared stream. The free loop builds its opening
        # messages from the legacy projection as today, shadow-compares
        # the log projection against it (metrics + warning log only),
        # and uses the log projection only when
        # HISTORY_EVENT_PROJECTOR_ENABLED is on (with legacy fallback).
        # The read is bounded by the same per-session message budget the
        # legacy history uses (CHAT_HISTORY_LIMIT messages, ~20 relevant
        # events per message) so long sessions stay cheap; the free loop
        # further compares only the newest CHAT_HISTORY_LIMIT messages.
        _history_events: list[dict[str, Any]] = []
        if requested_mode == "chat" and (
            get_runtime_bool("HISTORY_EVENT_PROJECTOR_ENABLED", True)
            or get_runtime_bool("HISTORY_EVENT_PROJECTOR_SHADOW_ENABLED", True)
        ):
            try:
                from app.services.chat.event_projector import load_recent_session_events

                _event_limit = max(
                    200,
                    int(getattr(settings, "CHAT_HISTORY_LIMIT", 30) or 30) * 20,
                )
                # Phase B: branch-filtered load (messages in the current
                # branch + tool/checkpoint events of their runs). An
                # empty branch list loads nothing — the free loop then
                # falls back to the legacy projection instead of
                # guessing across branches.
                _history_events = load_recent_session_events(
                    self.db, payload.session_id, limit=_event_limit,
                    branch_message_ids=list(_branch_message_ids),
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
        # Mode Thường (chat/free loop) sees history as real messages and
        # decides itself — no classifier call and no semantic cache for
        # that mode (docs/normal-free-loop-pattern.md §3.1).
        if (
            requested_mode != "chat"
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

        # --- Scope gate (mode Thường / chat only) ---
        # The free loop has no facet planner to keep it on-topic, so the
        # per-project policy (projects.settings["chat_mode_policy"]) bounds
        # it here, before the semantic-cache lookup: one small classifier
        # call (scope_gate) unless the policy/setting already decides
        # (open/off/gate-disabled never call the classifier). A blocked
        # turn is marked like a meta turn (followup_mode="scope_blocked")
        # and answered with a fixed refusal in _stream_events_inner.
        # ``project`` was loaded above on this same (main) thread/session.
        _scope_block_reason: str | None = None
        _scope_event: dict[str, Any] | None = None
        _chat_mode_policy: str | None = None
        if requested_mode == "chat":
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

            # Document titles give the classifier corpus evidence beyond the
            # project name (a bare factual question about a covered topic
            # used to false-positive as out-of-scope).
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

        # Kiểm tra Semantic Cache (Lock và đọc cache)

        response_language = detect_response_language(effective_query)
        cache_mode = requested_mode or "normal"
        query_hash = (
            None
            if _followup_mode == "meta" or requested_mode == "chat"
            else semantic_query_hash(effective_query, response_language, cache_mode)
        )
        cache_lookup_started = time.perf_counter()
        cached_answer, lock_acquired = None, False
        if _followup_mode != "meta" and requested_mode != "chat":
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
            # Cache Hit: Tạo nhanh tin nhắn ở trạng thái COMPLETED trong DB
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

        # Phase 0.5: the conversation history cache lives in Redis - the
        # invalidation runs in a worker thread.
        try:
            await asyncio.to_thread(
                redis_cache_service.invalidate_history, payload.session_id
            )
        except Exception as e:
            logger.warning("Failed to invalidate the chat history cache: %s", e)

        # messages/conversation_history were assembled before the cache
        # lookup (follow-up classification seam); prepare_messages above
        # does not change the parent-chain history they were built from.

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

        # Slice G: backend registry is the source of truth for commands.
        # Unknown/unavailable ids (DTO already restricts to the available
        # set) resolve to no command rather than failing the turn.
        # Multi-command merge: `commands` list wins over the legacy single
        # `command`; resolve_commands dedupes in registry order.
        # Slice H: commands the user disabled in settings are treated as
        # if they were never sent, and the user's disabled tools +
        # citation default ride along to the agent initial state.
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
        # Capability routing: a mode-carrying command (e.g. /sac, /plan)
        # selects the turn mode when the payload did not already pick one.
        _command_mode = merge_command_mode(_command_definitions)
        if _command_mode:
            # A mode-carrying slash command is an explicit per-turn choice
            # and wins over the payload's (often merely default) mode.
            requested_mode = ModeRouter().resolve_requested(_command_mode) or requested_mode
            if requested_mode != "chat" and _followup_mode == "scope_blocked":
                # The command moved the turn out of mode Thường; the scope
                # gate (chat-only) must not block the new mode's turn.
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
                followup_mode=_followup_mode,
                followup_rewritten_query=_followup_rewritten,
                scope_block_reason=_scope_block_reason,
                chat_mode_policy=_chat_mode_policy,
                scope_decision=_scope_event if requested_mode == "chat" else None,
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

    async def _run_meta_answer(
        self,
        prepared: PreparedChatStream,
        directive_text: str,
        decrypted_keys: dict[str, Any],
        personal_llm_config: dict[str, Any] | None,
        cancellation: CancellationController,
    ) -> tuple[str, int, int] | None:
        """Answer a meta turn from conversation history via a direct gateway stream.

        The full answer is buffered before anything is yielded by the
        caller, so any failure here returns ``None`` and the caller falls
        through to the normal agent pipeline with the original directive.
        """
        try:
            from app.core.utils import count_tokens
            from app.services.agent.prompts import load_prompt
            from app.services.chat.followup import build_recent_transcript
            from app.services.llm.gateway import get_llm_gateway
            from app.shared.language import response_language_instruction
            from app.shared.text_content import sanitize_user_facing_content

            transcript = build_recent_transcript(prepared.conversation_history or [])
            if not transcript:
                return None
            system_prompt = (
                load_prompt("history_meta_system.txt")
                + response_language_instruction(detect_response_language(directive_text))
            )
            human_prompt = (
                f"Prior conversation:\n{transcript}\n\n"
                f"Current user request: {directive_text}"
            )
            gateway = get_llm_gateway()
            prepared_call = gateway.prepare_call(
                user_llm_config=personal_llm_config,
                legacy_api_keys=decrypted_keys,
                stream=True,
                reasoning_effort=(personal_llm_config or {}).get("reasoning_effort"),
                caller="chat.history_meta",
            )
            parts: list[str] = []
            usage_in = 0
            usage_out = 0
            async for chunk in gateway.stream(
                prepared_call,
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": human_prompt},
                ],
            ):
                if await cancellation.poll_once():
                    return None
                usage = getattr(chunk, "usage", None)
                if isinstance(usage, dict):
                    usage_in = max(usage_in, int(usage.get("input_tokens", 0) or 0))
                    usage_out = max(usage_out, int(usage.get("output_tokens", 0) or 0))
                text = getattr(chunk, "delta_text", "") or ""
                if text:
                    parts.append(str(text))
            answer = sanitize_user_facing_content("".join(parts)).strip()
            if not answer:
                return None
            if not usage_in:
                usage_in = count_tokens(system_prompt + human_prompt)
            if not usage_out:
                usage_out = count_tokens(answer)
            return answer, usage_in, usage_out
        except Exception:
            logger.warning(
                "History meta answer generation failed run_id=%s",
                prepared.run_id,
                exc_info=True,
            )
            return None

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
        """L2/L3 long-term memory block for non-SaC answer synthesis.

        The SaC planner recalls LTM into the reasoner prompt; the
        simple-RAG/direct-fallback synthesizer previously received no
        memory at all, so personal questions ("which department am I
        in?") were unanswerable even after extraction had learned the
        facts. Fail-open: any recall error means an empty block.
        """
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
        """Fire-and-forget LTM extraction for non-SaC routes.

        The native SaC loop runs memory extraction as its final step; the
        simple-RAG / direct-fallback routes bypass the loop entirely, so
        durable user facts stated on those turns were never learned
        (observed live). The extractor itself enqueues consolidation and
        never raises; scheduling is detached and bounded so it can never
        delay or fail the answer stream.
        """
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
        # Public entry: pump the inner generator into a resumable buffer.
        # The HTTP consumer reads from the buffer; if it drops, the producer
        # keeps running detached until it settles or the grace watchdog
        # cancels it, and a reconnect (same client_request_id, see
        # prepare_stream) reattaches by event cursor. ``is_disconnected``
        # is intentionally unused here: detachment replaces cancellation.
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
        # Every pumped event is also journaled durably (batched: 20 events
        # or 250ms) so a reconnect can replay from the DB after a restart
        # or from another worker — the in-memory buffer above is only the
        # same-process fast path and may trim old events.
        pending: list[dict[str, str]] = []
        last_flush = time.monotonic()

        async def flush_pending() -> None:
            nonlocal pending, last_flush
            if not pending:
                return
            batch, pending = pending, []
            last_flush = time.monotonic()
            await asyncio.shield(
                asyncio.to_thread(
                    self._persist_stream_events, attachment.run_id, batch
                )
            )

        heartbeat_task = asyncio.create_task(
            self._heartbeat_run(attachment.run_id)
        )
        _collector = TokenUsageCollector()
        _scope_cm = token_usage_scope(_collector)
        _scope_cm.__enter__()
        try:
            async for event in self._stream_events_inner(prepared, never_disconnected):
                if attachment.base_id is None:
                    try:
                        attachment.base_id = int(event.get("id") or 1)
                    except (TypeError, ValueError):
                        attachment.base_id = 1
                attachment.events.append(event)
                if len(attachment.events) > 5000:
                    trim = len(attachment.events) - 4000
                    del attachment.events[:trim]
                    if attachment.base_id is not None:
                        attachment.base_id += trim
                attachment.updated.set()
                pending.append(event)
                if len(pending) >= 20 or time.monotonic() - last_flush >= 0.25:
                    await flush_pending()
        except BaseException as pump_error:
            if not isinstance(pump_error, asyncio.CancelledError):
                logger.exception(
                    "Chat stream producer failed run_id=%s", attachment.run_id
                )
        finally:
            try:
                # Shielded: when the producer itself is cancelled (client
                # drop), an unshielded await here would re-raise
                # CancelledError and skip finished.set() below, wedging the
                # grace watchdog. The ledger insert still lands in its
                # worker thread; the outer cancellation proceeds.
                await asyncio.shield(
                    persist_usage_records(
                        [dict(vars(record)) for record in _collector.records],
                        run_id=prepared.run_id,
                        session_id=prepared.session_id,
                        user_id=prepared.user_id,
                        project_id=prepared.project_id,
                    )
                )
            finally:
                _scope_cm.__exit__(None, None, None)
            heartbeat_task.cancel()
            try:
                await flush_pending()
            except asyncio.CancelledError:
                # Shielded thread may still land the batch; cleanup below
                # must not be skipped because this producer was cancelled.
                pass
            attachment.finished.set()
            attachment.updated.set()
            if attachment.watchdog_task is not None and not attachment.watchdog_task.done():
                attachment.watchdog_task.cancel()
            get_stream_registry().remove(attachment.run_id, attachment)

    async def _watch_attachment_grace(self, attachment: StreamAttachment) -> None:
        """Cancel a detached producer nobody resumed within the grace window."""
        grace = float(settings.CHAT_STREAM_DISCONNECT_GRACE_SECONDS)
        if grace <= 0:
            grace = 120.0
        try:
            while not attachment.finished.is_set():
                await asyncio.sleep(1.0)
                if attachment.consumers > 0:
                    continue
                if time.monotonic() - attachment.last_active_at > grace:
                    logger.info(
                        "Detached chat stream grace expired; cancelling producer run_id=%s",
                        attachment.run_id,
                    )
                    if attachment.producer_task is not None and not attachment.producer_task.done():
                        attachment.producer_task.cancel()
                    return
        except asyncio.CancelledError:
            return

    async def _consume_attachment(
        self, attachment: StreamAttachment, after_event_id: int
    ) -> AsyncIterator[dict[str, str]]:
        """Yield buffered events with id > cursor, then live events by cursor."""
        attachment.consumers += 1
        attachment.last_active_at = time.monotonic()
        cursor = after_event_id or 0
        try:
            while True:
                yielded_any = False
                for event in list(attachment.events):
                    try:
                        event_id = int(event.get("id") or 0)
                    except (TypeError, ValueError):
                        event_id = 0
                    if event_id <= cursor:
                        continue
                    cursor = event_id
                    yielded_any = True
                    attachment.last_active_at = time.monotonic()
                    yield event
                if attachment.finished.is_set() and not yielded_any:
                    return
                if attachment.finished.is_set():
                    continue
                attachment.updated.clear()
                if attachment.events:
                    try:
                        last_id = int(attachment.events[-1].get("id") or 0)
                    except (TypeError, ValueError):
                        last_id = cursor
                    if last_id > cursor:
                        continue
                if attachment.finished.is_set():
                    continue
                try:
                    await asyncio.wait_for(attachment.updated.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
        finally:
            attachment.consumers -= 1
            attachment.last_active_at = time.monotonic()

    # -- Durable journal (restart / cross-worker resume) --------------------

    def _persist_stream_events(
        self, run_id: str, events: list[dict[str, str]]
    ) -> None:
        """Journal pumped events durably. Best-effort by design: a journal
        write failure must never kill the live stream (the in-memory
        buffer still serves same-process reconnects), but it is logged
        loudly so the degraded resume path is visible in operations."""
        if not events:
            return
        session = self.session_factory()
        try:
            with UnitOfWork(session) as uow:
                uow.chat_stream_events.append_events(uuid.UUID(run_id), events)
        except Exception:
            logger.exception(
                "Failed to persist chat stream journal run_id=%s count=%s",
                run_id,
                len(events),
            )
        finally:
            session.close()

    def _load_journal_events(
        self, run_id: uuid.UUID, after_seq: int = 0
    ) -> tuple[list[dict[str, str]], str | None, Any]:
        """Return (journaled events after ``after_seq``, run status,
        run ``updated_at`` heartbeat timestamp)."""
        session = self.session_factory()
        try:
            with UnitOfWork(session, read_only=True) as uow:
                rows = uow.chat_stream_events.list_events_after(
                    run_id, after_seq, limit=1000
                )
                run = uow.chat_stream_runs.get(run_id)
                status = None
                updated_at = None
                if run is not None:
                    status = (
                        run.status.value
                        if hasattr(run.status, "value")
                        else str(run.status)
                    )
                    updated_at = getattr(run, "updated_at", None)
                events = [
                    {"id": str(row.seq), "event": row.event, "data": row.data}
                    for row in rows
                ]
                return events, status, updated_at
        except Exception:
            logger.exception(
                "Failed to load chat stream journal run_id=%s", run_id
            )
            return [], None, None
        finally:
            session.close()

    async def _consume_db_events(
        self, run_id: str, after_seq: int
    ) -> AsyncIterator[dict[str, str]]:
        """Poll the durable journal until the run reaches a terminal
        status (live tail owned by another worker / previous process)."""
        cursor = after_seq or 0
        total_timeout = float(settings.CHAT_STREAM_TOTAL_TIMEOUT_SECONDS or 600)
        started = time.monotonic()
        yielded_total = 0
        while True:
            events, status, updated_at = await asyncio.to_thread(
                self._load_journal_events, uuid.UUID(run_id), cursor
            )
            for event in events:
                try:
                    cursor = max(cursor, int(event.get("id") or 0))
                except (TypeError, ValueError):
                    pass
                yielded_total += 1
                yield event
            if status in {"started", "streaming"} and self._is_stale_timestamp(updated_at):
                # Producer is gone (restart / lost worker) but nobody
                # reclaimed the row yet: settle it here so this consumer
                # receives the terminal journal event instead of polling
                # until the total timeout.
                await asyncio.to_thread(self._reclaim_stale_run_by_id, run_id)
                continue
            if status is not None and status not in {"started", "streaming"}:
                if events:
                    continue  # drain anything committed around the settle
                return
            if status is None and yielded_total == 0 and time.monotonic() - started > 5:
                return  # run does not exist (or journal unreadable)
            if time.monotonic() - started > total_timeout:
                logger.warning(
                    "Durable journal resume timed out run_id=%s cursor=%s",
                    run_id,
                    cursor,
                )
                return
            await asyncio.sleep(0.25)

    def _is_stale_timestamp(self, updated: Any) -> bool:
        if updated is None:
            return False
        if getattr(updated, "tzinfo", None) is None:
            updated = updated.replace(tzinfo=timezone.utc)
        stale_after = int(settings.CHAT_STREAM_STALE_RUN_SECONDS or 30)
        return (datetime.now(timezone.utc) - updated).total_seconds() > stale_after

    def _is_stale_run(self, run: Any) -> bool:
        updated = getattr(run, "updated_at", None) or getattr(
            run, "created_at", None
        )
        return self._is_stale_timestamp(updated)

    def _touch_run(self, run_id: str) -> None:
        """Advance the run heartbeat (producer lease) timestamp."""
        session = self.session_factory()
        try:
            with UnitOfWork(session) as uow:
                uow.chat_stream_runs.touch(uuid.UUID(run_id))
        except Exception as touch_error:
            logger.warning(
                "Chat stream heartbeat touch failed run_id=%s error_type=%s",
                run_id,
                type(touch_error).__name__,
            )
        finally:
            session.close()

    async def _heartbeat_run(self, run_id: str) -> None:
        interval = float(settings.CHAT_STREAM_RUN_HEARTBEAT_SECONDS or 5.0)
        if interval <= 0:
            interval = 5.0
        try:
            while True:
                await asyncio.sleep(interval)
                await asyncio.to_thread(self._touch_run, run_id)
        except asyncio.CancelledError:
            return

    def _reclaim_stale_run_by_id(self, run_id: str) -> None:
        if get_stream_registry().get(run_id) is not None:
            return  # live in this process
        session = self.session_factory()
        try:
            with UnitOfWork(session, read_only=True) as uow:
                run = uow.chat_stream_runs.get(uuid.UUID(run_id))
                if run is not None and run.session is not None:
                    _ = run.session.project_id  # eager-load before detach
                session.expunge_all()
        finally:
            session.close()
        if run is None or not self._is_stale_run(run):
            return
        self._reclaim_stale_run(run)

    def _reclaim_stale_run(self, run: Any) -> None:
        """Settle a STARTED/STREAMING run whose owner is gone as FAILED
        (``worker_lost``), journaling a terminal error event first so a
        reconnecting client receives it deterministically (DeepTutor
        recovery pattern)."""
        if get_stream_registry().get(str(run.id)) is not None:
            return  # live in this process; never reap a running producer
        try:
            created = getattr(run, "created_at", None)
            if created is not None and getattr(created, "tzinfo", None) is None:
                created = created.replace(tzinfo=timezone.utc)
            age_seconds = (
                max(0.0, (datetime.now(timezone.utc) - created).total_seconds())
                if created is not None
                else 0.0
            )
            prepared = PreparedChatStream(
                run_id=run.id,
                user_id=run.user_id,
                session_id=run.session_id,
                user_message_id=run.user_message_id,
                assistant_message_id=run.assistant_message_id,
                messages=[],
                sac_task_id=getattr(run, "sac_task_id", None) or run.id,
                client_request_id=getattr(run, "client_request_id", None),
                project_id=(
                    run.session.project_id
                    if getattr(run, "session", None) is not None
                    else None
                ),
            )
            content = ""
            if run.assistant_message_id is not None:
                message = self.message_repo.get(run.assistant_message_id)
                content = (message.content or "") if message is not None else ""
            session = self.session_factory()
            try:
                with UnitOfWork(session, read_only=True) as uow:
                    next_seq = uow.chat_stream_events.max_seq(run.id) + 1
            finally:
                session.close()
            terminal_event = self.streamer._create_event(
                next_seq,
                "error",
                {
                    "message_id": str(run.assistant_message_id),
                    "code": "worker_lost",
                    "message": (
                        "The worker executing this stream was lost; "
                        "please resend your message."
                    ),
                },
            )
            self._persist_stream_events(str(run.id), [terminal_event])
            self.outcome.mark_failed(
                prepared,
                content,
                "worker_lost",
                "Worker lost before stream completed",
                time.perf_counter() - age_seconds,
                None,
                session_events=[],
            )
            logger.info("Reclaimed stale chat stream run_id=%s", run.id)
        except Exception:
            logger.exception(
                "Failed to reclaim stale chat stream run_id=%s",
                getattr(run, "id", None),
            )

    @service_boundary("Reap Stale Chat Streams")
    def reap_stale_streaming_runs(self) -> int:
        """Startup/lazy sweep: settle STARTED/STREAMING runs whose owner
        is gone (updated_at older than the stale threshold and no live
        attachment in this process)."""
        stale_after = int(settings.CHAT_STREAM_STALE_RUN_SECONDS or 30)
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=stale_after)
        session = self.session_factory()
        try:
            with UnitOfWork(session, read_only=True) as uow:
                runs = uow.chat_stream_runs.list_stale_streaming_runs(cutoff)
                for run in runs:
                    session_obj = getattr(run, "session", None)
                    if session_obj is not None:
                        _ = session_obj.project_id  # eager-load before detach
                session.expunge_all()
        finally:
            session.close()
        reaped = 0
        for run in runs:
            if get_stream_registry().get(str(run.id)) is not None:
                continue  # legitimately live in this process
            self._reclaim_stale_run(run)
            reaped += 1
        if reaped:
            logger.info("Reaped %s stale chat stream run(s)", reaped)
        return reaped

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
                if prepared.reasoning_effort and personal_llm_config:
                    # Ride along inside the BYOK config: the agent SDK, the
                    # gateway bridge and the direct-RAG factory all read the
                    # validated level from this one dict.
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
        # FREE_LOOP interrupted anchor: holder for the native run_state so
        # cancellation settlements can persist its tool_records/tool_order
        # (and partial final_answer) on the FAILED assistant row, which
        # the next chat turn's preparer anchor then projects. Empty on
        # every non-native path, so those settlements are unchanged.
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
            # Session event log v1 (shadow): the runner's chronological
            # middle events for this turn (empty on non-native paths, where
            # the outcome only writes the head/tail events).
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
        # Phase 0.5: the LLM usage of the run is accumulated here and written
        # to the budget service once per completed LLM step.
        usage_accumulator = _StepUsageAccumulator()

        # Phase 2: one CancellationController owns every cancellation source
        # (ASGI disconnect, Redis user-cancel flag, total deadline, budget).
        # The pump passes a never-disconnected probe, so a dropped SSE client
        # detaches the consumer instead of cancelling the run here.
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
            service counter): the local ``event_id`` variable does not
            track those counters, and reusing it would duplicate SSE ids.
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
                # The local event_id only advances when this loop assigns it
                # from the mapper; the mapper counter is always authoritative.
                resolved_event_id = _next_sse_id()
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

        # Slice F: prepare_stream attaches the resolved mode to Prepared.
        # It is recorded in the run values below for observability/debug
        # (no new SSE event schema). Direct Prepared constructions leave
        # it None; pipeline/loop treat that like a missing key (legacy
        # verified behaviour) for compat.
        # Slice G: the command template travels as structured state
        # (instruction text + exhaustive flag), never parsed from the
        # message text. Unknown/unavailable ids resolve to no command.
        # Slice H: re-filter against the turn's disabled commands so a
        # Prepared built outside prepare_stream cannot smuggle a disabled
        # command (or its instruction) into the agent state.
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
            "citation_mode": citation_mode,
            "command": _command_definition.id if _command_definition else None,
            "commands": [d.id for d in _command_definitions],
            "command_instruction": command_instruction,
            "command_exhaustive": command_exhaustive,
            # Slice H: consumed by tool_calling (model-visible mount only).
            "disabled_tools": list(getattr(prepared, "disabled_tools", None) or []),
            "disabled_commands": list(_disabled_commands),
            # Scope gate policy (mode Thường): consumed by the FREE_LOOP
            # tool filter + scope system message in loop.py. None for
            # non-chat/direct constructors -> loop treats as doc_creative
            # only inside the free loop (see _run_free_loop).
            "chat_mode_policy": getattr(prepared, "chat_mode_policy", None),
            "conversation_history": prepared.conversation_history or [],
            # Phase A: recent session events for the free loop's
            # shadow-compare / event-projector cutover (empty elsewhere).
            "history_events": list(getattr(prepared, "history_events", None) or []),
            # Phase B: branch chain + checkpoint for the free-loop
            # projector / settle-time history.checkpoint emission.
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
        # Per-turn mode selection: the mode router reads this key first
        # (state -> session -> settings). Absent key = no explicit choice.
        if getattr(prepared, "mode", None):
            initial_state["agent_mode"] = prepared.mode

        # Initialize Langfuse callback handler
        langfuse_callback = get_langfuse_callback(
            user_id=prepared.user_id,
            session_id=prepared.session_id,
            trace_id=prepared.run_id,
            project_id=project_id,
            assistant_message_id=prepared.assistant_message_id
        )

        # The native adapter numbers progress events itself; settlement and
        # error events outside that branch read the authoritative next id
        # through this slot (None until the native branch binds an adapter).
        adapter = None
        first_content_at: float | None = None

        def _next_sse_id() -> int:
            return adapter.next_event_id if adapter is not None else event_id

        timings.record("graph_setup", graph_setup_started)

        try:
            # Meta short-circuit: questions about the conversation itself
            # are answered from history alone — no retrieval, facet
            # planning, or citation verification, and no semantic-cache
            # write (query_hash is None for meta turns). Persistence and
            # the SSE shape mirror the direct-RAG fallback path; on any
            # generation failure we fall through to the agent pipeline.
            if (
                getattr(prepared, "followup_mode", None) == "meta"
                and getattr(prepared, "mode", None) != "chat"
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

            # Scope-blocked short-circuit (mode Thường only): the turn was
            # classified outside the project's scope in prepare_stream, so
            # it is answered with a fixed refusal — no LLM call, no
            # retrieval, no semantic cache (query_hash is already None for
            # chat turns). Persistence mirrors the meta branch above;
            # execution_mode="scope_refusal" distinguishes it downstream.
            if (
                getattr(prepared, "followup_mode", None) == "scope_blocked"
                and getattr(prepared, "mode", None) == "chat"
            ):
                from app.services.chat.scope_gate import scope_refusal_text

                _refusal_text = scope_refusal_text(
                    getattr(prepared, "chat_mode_policy", None) or "doc_creative"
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

            # Native AgentLoopRunner + StreamBus + SACEventAdapter: the
            # only SaC runtime engine (Phase 4).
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
                    # Phase B checkpoint: emitted realtime with the head;
                    # the settle builder emits the same payload and the
                    # outcome reconciliation drops the duplicate, so it
                    # lands exactly once per compacting chat turn.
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
                # Overflow-recovery summarizer (loop.py reads it from the
                # runner config): same gateway route + caller + caps as the
                # prepare-time compaction summarizer. Only invoked after a
                # genuine provider context-overflow, never on normal turns.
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
                """Bill the cumulative total_tokens delta once (per step).

                Mirrors the legacy per-LLM-end accounting: record() bills
                only the part of the cumulative total not seen before, and
                flush_budget_usage writes it immediately. Raises
                TaskBudgetExceeded when a budget trips; the caller decides
                how to settle (mid-stream raise, or cancellation settle
                where the budget reason has already been recorded).
                """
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
                    # Cancellation wins ties: if the bus also finished in
                    # the same wakeup (runner died from its own
                    # throw_if_cancelled and closed the bus), settling must
                    # still use the cancellation reason — not fall through
                    # to the generic agent_failure handler.
                    runner_task.cancel()
                    await asyncio.gather(
                        next_task, runner_task, return_exceptions=True
                    )
                    # Bill any step that completed before the cancellation
                    # landed but whose boundary event was never consumed.
                    try:
                        await _sample_and_flush_usage()
                    except TaskBudgetExceeded:
                        pass  # reason already recorded; settle below uses it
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
                        # The loop performs the grounded answer repair and
                        # citation-payload building between validation and
                        # the first delta; record that real elapsed window
                        # under the same stage names the legacy path used.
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
                # Phase 4: bill usage per step as the cumulative
                # total_tokens grows (mirrors the legacy per-LLM-end
                # accounting). Sampling only at step-boundary events keeps
                # the consumer from awaiting a DB write on every progress
                # event. Usage already written stays written if the stream
                # is cancelled; anything still pending is flushed residually
                # in the finally block.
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
                # The loop hit its own cancellation check (deadline /
                # disconnect / budget) before the consume loop could race
                # it. Settle with the cancellation reason instead of
                # falling into the generic agent_failure handler.
                try:
                    await _sample_and_flush_usage()
                except TaskBudgetExceeded:
                    pass  # reason already recorded; settle below uses it
                settle_event = await settle_for_cancellation(
                    cancellation.reason or exc.reason,
                    event_id_override=adapter.next_event_id,
                )
                if settle_event is not None:
                    yield settle_event
                return
            except RecoverableAgentError as exc:
                # Map to the recoverable shape the generic handler and
                # the direct-RAG fallback already understand.
                raise RuntimeError("graph unavailable") from exc
            # Stage name kept for dashboard continuity; on the native path
            # the "load" is an in-memory read (~0ms), unlike the legacy
            # graph-state fetch — do not compare values across engines.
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
            # Flush pending usage while sac_tasks is still RUNNING; mark_completed
            # settles sac_tasks to COMPLETED, which would cause the finalizer
            # flush to fail with 429 "Task is no longer active".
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
            # FREE_LOOP: persist the turn's sanitized tool records so the
            # next turn's projector can rebuild the tool pairs, plus the
            # frozen schema wire order so the next turn's ToolStep keeps
            # the same prefix order.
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
            # Only fully supported answers enter the cache: partially
            # supported / filtered / refusal answers must never replay.
            # Unverified ("off") answers are never cached.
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
                    # The exact-query cache is read from Redis. Persist there
                    # before sending message.done so an immediate repeat can hit.
                    cache_saved_or_enqueued = await asyncio.to_thread(
                        semantic_cache.save_sync, **cache_args
                    )
                    if cache_saved_or_enqueued:
                        try:
                            # Keep Qdrant's observability vector off the request path.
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
                            "execution_mode": "sac",
                            "stage_timings_ms": dict(timings.stage_timings_ms),
                        },
                    )
                ]
            ):
                yield sse_event
            return

        except asyncio.CancelledError:
            # ASGI cancels the generator when the SSE client disconnects. Settle
            # the run/task before re-raising so quota and
            # active-run counters are released instead of leaving the run
            # stuck in STREAMING.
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
            # The adapter counter is authoritative for the next id (the
            # local event_id lags it after adapted yields).
            fallback_start_id = _next_sse_id()
            try:
                # Inside the try on purpose: a cancellation landing during
                # this recall must settle disconnected via the handler
                # below instead of stranding the run in STREAMING.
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
                # This fallback runs inside the generic ``except`` handler,
                # so the main try's CancelledError settlement above never
                # sees a cancellation landing here. Settle exactly once
                # (same shielded pattern) instead of stranding the run in
                # STREAMING when the detached producer is cancelled.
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
                except Exception:
                    # The pending usage is only cleared after a successful
                    # write, so one residual retry can still persist it
                    # (Phase 0.5: a failed step write must not lose usage).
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
                # Error type only: DB/driver exception text can embed
                # connection details that must not reach the logs.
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

            # Clean up temp state directory. rmtree walks the filesystem and
            # can be slow on large evidence dirs — keep it off the loop.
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
        extra_metadata: dict[str, Any] | None = None,
        session_events: list[dict[str, Any]] | None = None,
    ) -> None:
        """Persist a terminal state for a cancelled SSE stream exactly once.

        Phase 2: ``reason`` from the CancellationController decides the
        settlement; without it, fall back to the Redis user-cancel flag.
        ``extra_metadata`` carries a FREE_LOOP turn's tool_records/
        tool_order onto the FAILED row for the next turn's anchor
        (None on every non-native path, unchanged behaviour).
        ``session_events`` likewise forwards the runner's log events
        (None = legacy no-log behaviour for direct callers).
        """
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
