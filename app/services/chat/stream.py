"""Main chat streaming service - orchestrates all components."""

import json
import logging
import math
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from blake3 import blake3
from fastapi import HTTPException, status
from langchain_core.messages import HumanMessage, SystemMessage
from qdrant_client.http.models import FieldCondition, Filter, MatchValue
from sqlalchemy.orm import Session, sessionmaker

from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.encryption import decrypt_api_keys
from app.core.langfuse_tracing import get_langfuse_callback
from app.core.llm_factory import get_llm_client
from app.core.logger import service_boundary
from app.core.qdrant import qdrant_manager
from app.core.unit_of_work import UnitOfWork
from app.graph.graphs.agent_graph import agent_graph
from app.models.chat_session import ChatSession
from app.models.chat_stream_run import ChatStreamRun
from app.models.user import User
from app.observability.metrics import record_chat_stream_started
from app.rag.embeddings.manager import EmbeddingManager
from app.repositories.chat_message import ChatMessageRepository
from app.repositories.chat_session import ChatSessionRepository
from app.repositories.chat_stream_run import ChatStreamRunRepository
from app.schemas.dto.chat import ChatStreamRequest, PreparedChatStream
from app.schemas.dto.source import EvidenceRecord
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.services.chat.idempotency import ChatStreamIdempotencyHandler
from app.services.chat.outcome import ChatStreamOutcomeHandler
from app.services.chat.preparer import ChatStreamPreparer
from app.services.chat.providers import ChatCompletionProvider, OpenAIChatCompletionProvider
from app.services.chat.semantic_cache import semantic_cache
from app.services.chat.stream_state import stream_state_manager
from app.services.chat.streamer import ChatStreamer
from app.services.chat.validators import ChatStreamValidator
from app.services.core.redis_service import redis_cache_service
from app.shared.enums import ChatStreamStatus, CitationValidationStatus
from app.tasks.chat_tasks import save_semantic_cache

logger = logging.getLogger(__name__)

_SECRET_TEXT_PATTERN = re.compile(
    r"(?i)\b(?:bearer\s+)[A-Za-z0-9._~+/-]+=*|"
    r"\bsk-[A-Za-z0-9_-]{12,}\b|"
    r"\bAKIA[A-Z0-9]{16}\b|"
    r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b|"
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b|"
    r"\b(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*\S+"
)
_PRIVATE_PATH_PATTERN = re.compile(
    r"(?i)(?<![\w])(?:[a-z]:\\(?:[^\s\\]+\\)*[^\s\\]*|"
    r"\\\\[^\s\\]+\\[^\s\\]+(?:\\[^\s\\]+)*|"
    r"/(?!/)(?:[a-z0-9._-]+/)+[a-z0-9._-]+)"
)


def _retrieval_event_payload(
    evidence: EvidenceRecord,
    *,
    title: str,
    score: Any,
    snippet: str,
) -> dict[str, Any]:
    safe_title = str(title).replace("\\", "/").rsplit("/", 1)[-1].strip()
    safe_title = _SECRET_TEXT_PATTERN.sub("[redacted]", safe_title)
    if not safe_title:
        safe_title = "Source document"
    safe_snippet = _SECRET_TEXT_PATTERN.sub("[redacted]", snippet[:250])
    safe_snippet = _PRIVATE_PATH_PATTERN.sub("[path redacted]", safe_snippet)
    safe_image_refs = [
        ref
        for ref in evidence.image_refs
        if isinstance(ref, str) and ref and "/" not in ref and "\\" not in ref
    ]
    payload: dict[str, Any] = {
        "id": evidence.evidence_id,
        "evidence_id": evidence.evidence_id,
        "evidence_index": evidence.evidence_index,
        "document_id": str(evidence.document_id),
        "chunk_id": str(evidence.chunk_id),
        "page_number": evidence.page_number,
        "crop": list(evidence.crop) if evidence.crop is not None else None,
        "preview_url": evidence.preview_url,
        "source_digest": evidence.source_digest,
        "title": safe_title,
        "file_name": safe_title,
        "snippet": safe_snippet,
        "asset_type": evidence.asset_type,
        "image_refs": safe_image_refs,
    }
    if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
        payload["score"] = score
    return payload


def _hit_matches_evidence(hit: dict[str, Any], evidence: EvidenceRecord) -> bool:
    metadata = hit.get("metadata")
    if not isinstance(metadata, dict):
        return False
    page_index = metadata.get("page_index")
    crop = metadata.get("crop")
    expected_crop = list(evidence.crop) if evidence.crop is not None else None
    return (
        str(metadata.get("document_id") or "") == str(evidence.document_id)
        and str(metadata.get("chunk_id") or "") == str(evidence.chunk_id)
        and metadata.get("source_digest") == evidence.source_digest
        and type(page_index) is int
        and page_index == evidence.page_index
        and crop == expected_crop
        and metadata.get("parser_signature") == evidence.parser_signature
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

        self.validator = ChatStreamValidator(self.stream_run_repo)
        self.idempotency = ChatStreamIdempotencyHandler(self.stream_run_repo, self.message_repo)
        self.preparer = ChatStreamPreparer(db)
        self.streamer = ChatStreamer(self.provider)
        self.outcome = ChatStreamOutcomeHandler(session_factory, self.stream_run_repo)

    @service_boundary("Prepare Chat Stream")
    async def prepare_stream(self, payload: ChatStreamRequest, user: User) -> PreparedChatStream:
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
            return self._create_prepared_stream_for_replay(
                idempotent_run,
                replay_data,
            )

        self.validator.enforce_rate_limits(user.id)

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

        # Kiểm tra Semantic Cache (Lock và đọc cache)
        
        query_hash = blake3(content.encode("utf-8")).hexdigest()
        cached_answer, lock_acquired = await semantic_cache.get_or_lock(content, project_id=str(project_id))
        
        if cached_answer:
            # Cache Hit: Tạo nhanh tin nhắn ở trạng thái COMPLETED trong DB
            user_message, assistant_message = self.preparer.prepare_messages_for_cache_hit(
                payload.session_id,
                payload.parent_id,
                content,
                user.id,
                cached_answer["content"]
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
            
            logger.info(
                f"Semantic Cache Hit hoàn tất: session_id={payload.session_id}, user_id={user.id}"
            )
            
            return PreparedChatStream(
                run_id=run.id,
                user_id=user.id,
                project_id=project_id,
                session_id=payload.session_id,
                user_message_id=user_message.id,
                assistant_message_id=assistant_message.id,
                messages=[],
                client_request_id=payload.client_request_id,
                replay_content=cached_answer["content"],
                replay_prompt_tokens=cached_answer.get("prompt_tokens", 0),
                replay_completion_tokens=cached_answer.get("completion_tokens", 0),
                query_hash=query_hash
            )

        user_message, assistant_message = self.preparer.prepare_messages(
            payload.session_id,
            payload.parent_id,
            content,
            user.id,
        )

        messages, conversation_history = self.preparer.build_conversation_context(
            payload.session_id,
            content,
            payload.parent_id,
        )

        run = self._create_stream_run(
            user.id,
            payload.session_id,
            payload.client_request_id,
            user_message.id,
            assistant_message.id,
            content,
            payload.parent_id,
        )

        record_chat_stream_started()
        logger.info(
            "chat stream started run_id=%s session_id=%s user_id=%s client_request_id=%s",
            run.id,
            payload.session_id,
            user.id,
            payload.client_request_id,
        )

        return PreparedChatStream(
            run_id=run.id,
            user_id=user.id,
            project_id=project_id,
            session_id=payload.session_id,
            user_message_id=user_message.id,
            assistant_message_id=assistant_message.id,
            messages=messages,
            conversation_history=conversation_history,
            client_request_id=payload.client_request_id,
            query_hash=query_hash if lock_acquired else None
        )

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
                    "prompt_tokens": prepared.replay_prompt_tokens,
                    "completion_tokens": prepared.replay_completion_tokens,
                },
            )
            return

        # Look up project_id and encrypted_custom_api_keys via UnitOfWork
        project_id = None
        encrypted_keys = None
        db_session = self.session_factory()
        try:
            with UnitOfWork(db_session, read_only=True) as uow:
                session_obj = uow.chat_sessions.get(prepared.session_id)
                if session_obj:
                    project_id = str(session_obj.project_id)
                user_obj = uow.users.get(prepared.user_id)
                if user_obj:
                    encrypted_keys = user_obj.encrypted_custom_api_keys
        except Exception as e:
            logger.error("Failed to fetch chat session/user via UnitOfWork in stream_sac_events: %s", e)
        finally:
            db_session.close()

        decrypted_keys = decrypt_api_keys(encrypted_keys)

        if not project_id:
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

        started_at = time.perf_counter()
        event_id = 1
        content_parts: list[str] = []
        pending_finalizer_parts: list[str] = []

        # Yield message.created
        yield self.streamer._create_event(
            event_id,
            "message.created",
            {"message_id": str(prepared.assistant_message_id)}
        )
        event_id += 1

        # Establish state dir
        state_dir = Path(tempfile.gettempdir()) / "sac_states" / str(prepared.run_id)
        state_dir.mkdir(parents=True, exist_ok=True)

        # Build initial AgentState
        directive_text = ""
        if prepared.messages:
            directive_text = prepared.messages[-1].get("content", "")
        else:
            directive_text = "Analyze project sources"

        initial_state = {
            "task_id": str(prepared.run_id),
            "directive": directive_text,
            "conversation_history": prepared.conversation_history or [],
            "history_evidence": _history_evidence_hits(
                prepared.conversation_history or []
            ),
            "history_reuse_approved": False,
            "state_dir": str(state_dir),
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

        # Keep track of when nodes start to calculate duration_ms
        node_start_times = {}

        # Initialize Langfuse callback handler
        langfuse_callback = get_langfuse_callback(
            user_id=prepared.user_id,
            session_id=prepared.session_id,
            trace_id=prepared.run_id,
            project_id=project_id,
            assistant_message_id=prepared.assistant_message_id
        )

        try:
            # Run LangGraph using astream_events
            async for event in agent_graph.astream_events(
                initial_state,
                version="v1",
                config={
                    "configurable": {
                        "thread_id": str(prepared.session_id),
                        "user_api_keys": decrypted_keys
                    },
                    "callbacks": [langfuse_callback] if langfuse_callback else []
                }
            ):
                # Check for remote cancellation flag and connection disconnects
                if await is_disconnected() or stream_state_manager.is_cancelled(prepared.run_id):
                    logger.info(f"Ngắt luồng stream SaC Agent sớm do nhận được tín hiệu hủy: run_id={prepared.run_id}")
                    # Mark failed in DB
                    self.outcome.mark_failed(
                        prepared,
                        "".join(content_parts),
                        "cancelled",
                        "Stream cancelled by user",
                        started_at,
                        None
                    )
                    yield self.streamer._create_event(
                        event_id,
                        "error",
                        {
                            "message_id": str(prepared.assistant_message_id),
                            "code": "cancelled",
                            "message": "Stream cancelled by user",
                        }
                    )
                    return

                event_name = event.get("event")
                meta = event.get("metadata", {})
                node_name = meta.get("langgraph_node")

                # Track node starts
                if event_name == "on_chain_start" and node_name:
                    node_start_times[node_name] = time.perf_counter()
                    if node_name == "finalizer":
                        pending_finalizer_parts.clear()
                    elif node_name == "planner":
                        yield self.streamer._create_event(
                            event_id,
                            "agent.plan",
                            {"message_id": str(prepared.assistant_message_id), "status": "started"}
                        )
                        event_id += 1
                    elif node_name == "reasoner":
                        yield self.streamer._create_event(
                            event_id,
                            "agent.code",
                            {"message_id": str(prepared.assistant_message_id), "status": "started"}
                        )
                        event_id += 1
                    elif node_name == "executor":
                        yield self.streamer._create_event(
                            event_id,
                            "agent.executing",
                            {"message_id": str(prepared.assistant_message_id), "status": "started"}
                        )
                        event_id += 1
                    elif node_name == "citation_validator":
                        yield self.streamer._create_event(
                            event_id,
                            "agent.validating_citations",
                            {"message_id": str(prepared.assistant_message_id), "status": "started"}
                        )
                        event_id += 1

                # Track node ends to retrieve final node outputs and calculate durations
                elif event_name == "on_chain_end" and node_name:
                    start_time = node_start_times.get(node_name, time.perf_counter())
                    duration_ms = int((time.perf_counter() - start_time) * 1000)

                    output_data = event.get("data", {}).get("output", {})
                    if isinstance(output_data, dict):
                        if node_name == "planner":
                            messages = output_data.get("messages", [])
                            plan_text = ""
                            if messages:
                                plan_text = getattr(messages[-1], "content", str(messages[-1]))
                            yield self.streamer._create_event(
                                event_id,
                                "agent.plan",
                                {
                                    "message_id": str(prepared.assistant_message_id),
                                    "status": "completed",
                                    "plan": plan_text,
                                    "duration_ms": duration_ms
                                }
                            )
                            event_id += 1

                        elif node_name == "reasoner":
                            code_val = output_data.get("_pending_code") or ""
                            yield self.streamer._create_event(
                                event_id,
                                "agent.code",
                                {
                                    "message_id": str(prepared.assistant_message_id),
                                    "status": "completed",
                                    "code": code_val,
                                    "duration_ms": duration_ms
                                }
                            )
                            event_id += 1

                        elif node_name == "executor":
                            turns = output_data.get("turns", [])
                            stdout_val = ""
                            stderr_val = ""
                            exit_code = 0
                            if turns:
                                last_turn = turns[-1]
                                stdout_val = last_turn.get("stdout", "")
                                stderr_val = last_turn.get("stderr", "")
                                exit_code = last_turn.get("returncode", 0)

                            yield self.streamer._create_event(
                                event_id,
                                "agent.sandbox_output",
                                {
                                    "message_id": str(prepared.assistant_message_id),
                                    "stdout": stdout_val,
                                    "stderr": stderr_val,
                                    "exit_code": exit_code,
                                    "duration_ms": duration_ms
                                }
                            )
                            event_id += 1

                        elif node_name == "execution_validator":
                            turns = output_data.get("turns", [])
                            if turns and turns[-1].get("returncode", 0) != 0:
                                last_turn = turns[-1]
                                retry_cnt = len(turns)
                                err_val = last_turn.get("stderr", "Unknown sandbox error")
                                yield self.streamer._create_event(
                                    event_id,
                                    "agent.debugging",
                                    {
                                        "message_id": str(prepared.assistant_message_id),
                                        "retry_count": retry_cnt,
                                        "error": err_val
                                    }
                                )
                                event_id += 1

                        elif node_name == "citation_validator":
                            unverified = output_data.get("unverified_claims")
                            if unverified:
                                pending_finalizer_parts.clear()
                                yield self.streamer._create_event(
                                    event_id,
                                    "agent.debugging",
                                    {
                                        "message_id": str(prepared.assistant_message_id),
                                        "retry_count": output_data.get("citation_retry_counter", 1),
                                        "error": f"Invalid citations detected: {unverified}. Retrying finalizer node..."
                                    }
                                )
                                event_id += 1
                            else:
                                for accepted_chunk in pending_finalizer_parts:
                                    content_parts.append(accepted_chunk)
                                    yield self.streamer._create_event(
                                        event_id,
                                        "message.delta",
                                        {
                                            "message_id": str(prepared.assistant_message_id),
                                            "content": accepted_chunk,
                                        },
                                    )
                                    event_id += 1
                                pending_finalizer_parts.clear()

                # Token-level LLM streaming events from the finalizer node
                elif event_name == "on_llm_stream" and node_name == "finalizer":
                    chunk_text = event.get("data", {}).get("chunk", "")
                    if hasattr(chunk_text, "content"):
                        chunk_text = chunk_text.content
                    elif isinstance(chunk_text, dict):
                        chunk_text = chunk_text.get("content", "")

                    if chunk_text:
                        pending_finalizer_parts.append(chunk_text)

            # Fetch the final state of the graph to log outcome and return final answer
            final_state = await agent_graph.aget_state(
                config={
                    "configurable": {
                        "thread_id": str(prepared.session_id),
                        "user_api_keys": decrypted_keys
                    }
                }
            )
            final_answer = final_state.values.get("final_answer") or "".join(content_parts)
            if not content_parts and final_answer:
                yield self.streamer._create_event(
                    event_id,
                    "message.delta",
                    {
                        "message_id": str(prepared.assistant_message_id),
                        "content": final_answer,
                    },
                )
                content_parts.append(final_answer)
                event_id += 1

            # Only expose evidence references that passed the graph validator.
            validated_evidence = final_state.values.get("validated_evidence", [])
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
                        evidence_index = evidence_data.get("evidence_index")
                        if not isinstance(evidence_index, int) or not 1 <= evidence_index <= len(retrieved_hits):
                            logger.warning(
                                "Skipping validated evidence with invalid response index",
                                extra={"evidence_id": evidence_data.get("evidence_id")},
                            )
                            continue
                        hit = retrieved_hits[evidence_index - 1]
                        if not isinstance(hit, dict):
                            logger.warning(
                                "Skipping malformed retrieved citation evidence",
                                extra={"evidence_id": evidence_data.get("evidence_id")},
                            )
                            continue
                        try:
                            evidence_record = EvidenceRecord.model_validate(evidence_data)
                        except (TypeError, ValueError):
                            logger.warning("Skipping invalid validated evidence event record")
                            continue
                        if not _hit_matches_evidence(hit, evidence_record):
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

            # Check for produced deliverable files in state_dir
            produced_files = []
            if state_dir.exists():
                for p_file in state_dir.iterdir():
                    # Exclude internal graph state files, scripts, and temporary search hits
                    is_internal = (
                        p_file.name in {"final_results.json", "completion_signal.json", "findings.json"}
                        or p_file.name.startswith(("retrieved_hits", "retrieval_turn_", "script_", "temp_", "state_"))
                        or p_file.name.endswith((".py", ".tmp"))
                    )
                    if p_file.is_file() and not is_internal:
                        produced_files.append({
                            "id": f"file-{p_file.name}",
                            "name": p_file.name,
                            "path": str(p_file),
                            "size": f"{round(p_file.stat().st_size / 1024, 1)} KB"
                        })
            if produced_files:
                yield self.streamer._create_event(
                    event_id,
                    "agent.produced_files",
                    {"files": produced_files}
                )
                event_id += 1

            # Mark complete in database
            elapsed_sec = time.perf_counter() - started_at
            duration_ms = int(elapsed_sec * 1000)
            prompt_tokens = final_state.values.get("total_tokens", 0)
            completion_tokens = max(1, len(final_answer.split()))
            total_tokens = prompt_tokens + completion_tokens if prompt_tokens else completion_tokens * 2
            tps = round(completion_tokens / (elapsed_sec or 1))
            first_delta_at = node_start_times.get("finalizer")

            self.outcome.mark_completed(
                prepared,
                final_answer,
                prompt_tokens,
                completion_tokens,
                started_at,
                first_delta_at,
                citation_evidence=final_state.values.get(
                    "validated_evidence", []
                ),
            )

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
                    "tps": tps
                }
            )

        except Exception as exc:
            logger.exception("Error in stream_sac_events: %s. Attempting Direct RAG Fallback...", exc)
            
            # --- Direct RAG Fallback Mechanism ---
            try:
                yield self.streamer._create_event(
                    event_id,
                    "agent.plan",
                    {"message_id": str(prepared.assistant_message_id), "status": "started", "plan": "Đang tra cứu trực tiếp tài liệu từ kho tri thức..."}
                )
                event_id += 1

                # 1. Direct Qdrant Search
                provider = EmbeddingManager.get_provider(async_mode=False)
                query_vector = provider.embed_text(directive_text)
                q_filter = Filter(must=[FieldCondition(key="project_id", match=MatchValue(value=str(project_id)))]) if project_id else None
                
                search_results = qdrant_manager.search_vectors(
                    collection_name=settings.QDRANT_COLLECTION_CHUNKS,
                    query_vector=query_vector,
                    limit=6,
                    score_threshold=0.0,
                    query_filter=q_filter
                )

                # Query document file_name map via UnitOfWork
                doc_name_map = {}
                db_lookup = self.session_factory()
                try:
                    with UnitOfWork(db_lookup, read_only=True) as uow:
                        docs_found = uow.documents.get_multi(
                            filters={"project_id": uuid.UUID(str(project_id)), "is_deleted": False},
                            limit=500
                        ) if project_id else []
                        doc_name_map = {str(d.id): d.file_name for d in docs_found}
                except Exception as doc_lookup_err:
                    logger.debug("Failed to query documents via UOW in fallback: %s", doc_lookup_err)
                finally:
                    db_lookup.close()

                fallback_citations = []
                fallback_evidence_records = []
                evidence_lines = []
                raw_evidence = []
                result_by_index = {}
                for evidence_index, res in enumerate(search_results, 1):
                    payload = res.get("payload", {})
                    if not isinstance(payload, dict):
                        raw_evidence.append(payload)
                        continue
                    raw_evidence.append(
                        {
                            "id": str(res.get("embedding_id") or ""),
                            "content": payload.get("content"),
                            "score": res.get("score"),
                            "metadata": {
                                key: payload.get(key)
                                for key in (
                                    "document_id",
                                    "project_id",
                                    "chunk_id",
                                    "source_digest",
                                    "page_index",
                                    "page_number",
                                    "crop",
                                    "parser_signature",
                                    "asset_type",
                                    "image_refs",
                                    "source_schema_version",
                                )
                            },
                        }
                    )
                    result_by_index[evidence_index] = (res, payload)

                evidence_service = create_citation_evidence_service()
                evidence_records, _evidence_issues = evidence_service.prepare_evidence(
                    raw_evidence,
                    project_id=str(project_id) if project_id else None,
                )
                if evidence_records:
                    validation_statuses, source_contents = evidence_service.validate_evidence_with_content(
                        evidence_records,
                        user_id=str(prepared.user_id),
                        project_id=str(project_id) if project_id else None,
                    )
                else:
                    validation_statuses, source_contents = {}, {}
                for evidence in evidence_records:
                    if validation_statuses.get(evidence.evidence_id) != CitationValidationStatus.SUPPORTED:
                        continue
                    source_result = result_by_index.get(evidence.evidence_index)
                    if source_result is None:
                        logger.warning(
                            "Skipping fallback source without its original retrieval result",
                            extra={"evidence_id": evidence.evidence_id},
                        )
                        continue
                    res, payload = source_result
                    d_id = str(evidence.document_id)
                    doc_title = doc_name_map.get(d_id) or payload.get("title") or "Source document"
                    content_value = source_contents.get(evidence.evidence_id)
                    if not isinstance(content_value, str) or not content_value.strip():
                        continue
                    hit_score = res.get("score")
                    public_citation = _retrieval_event_payload(
                        evidence,
                        title=str(doc_title),
                        score=hit_score,
                        snippet=content_value,
                    )
                    fallback_citations.append(public_citation)
                    fallback_evidence_records.append(evidence)
                    evidence_lines.append(
                        f"[{evidence.evidence_index}] {public_citation['title']} "
                        f"(Trang {evidence.page_number}):\n{content_value}"
                    )
                    yield self.streamer._create_event(
                        event_id,
                        "agent.retrieval",
                        public_citation,
                    )
                    event_id += 1

                # 2. Synthesize answer with LLM
                fb_parts = []
                if evidence_lines:
                    llm = get_llm_client({"configurable": {"user_api_keys": decrypted_keys}}, streaming=True)
                    sys_prompt = (
                        "Bạn là trợ lý AI RAGFlash chuyên nghiệp. Hãy trả lời câu hỏi của người dùng một cách chính xác, "
                        "dễ hiểu và có cấu trúc rõ ràng dựa trên các tài liệu được cung cấp dưới đây. "
                        "Hãy dùng đúng nhãn trích dẫn dạng [n] được ghi trước từng nguồn."
                    )
                    evidence_block = "\n\n".join(evidence_lines)
                    history_lines = [
                        f"{item['role'].upper()}: {item['content']}"
                        for item in (prepared.conversation_history or [])
                        if isinstance(item, dict)
                        and item.get("role") in {"user", "assistant"}
                        and isinstance(item.get("content"), str)
                    ]
                    history_context = (
                        "Lịch sử hội thoại (chỉ để hiểu ngữ cảnh, không phải bằng chứng):\n"
                        + "\n\n".join(history_lines)
                        + "\n\n"
                        if history_lines
                        else ""
                    )
                    human_text = (
                        f"{history_context}Câu hỏi hiện tại: {directive_text}\n\n"
                        f"Các đoạn trích từ tài liệu dự án:\n{evidence_block}"
                    )

                    async for chunk in llm.astream([SystemMessage(content=sys_prompt), HumanMessage(content=human_text)]):
                        c_text = chunk.content if hasattr(chunk, "content") else str(chunk)
                        if c_text:
                            fb_parts.append(c_text)
                            yield self.streamer._create_event(
                                event_id,
                                "message.delta",
                                {"message_id": str(prepared.assistant_message_id), "content": c_text}
                            )
                            event_id += 1
                else:
                    fb_parts.append("Không tìm thấy nguồn tài liệu hợp lệ để trả lời câu hỏi.")
                    yield self.streamer._create_event(
                        event_id,
                        "message.delta",
                        {
                            "message_id": str(prepared.assistant_message_id),
                            "content": fb_parts[0],
                        },
                    )
                    event_id += 1

                final_fb_text = "".join(fb_parts)
                elapsed_fb = time.perf_counter() - started_at
                fb_duration_ms = int(elapsed_fb * 1000)
                fb_tokens = max(1, len(final_fb_text.split())) * 2
                fb_tps = round(fb_tokens / (elapsed_fb or 1))

                self.outcome.mark_completed(
                    prepared,
                    final_fb_text,
                    fb_tokens,
                    fb_tokens,
                    started_at,
                    started_at,
                    citation_evidence=fallback_evidence_records,
                )

                yield self.streamer._create_event(
                    event_id,
                    "message.done",
                    {
                        "message_id": str(prepared.assistant_message_id),
                        "content": final_fb_text,
                        "citations": fallback_citations,
                        "prompt_tokens": fb_tokens,
                        "completion_tokens": fb_tokens,
                        "total_tokens": fb_tokens,
                        "duration_ms": fb_duration_ms,
                        "tps": fb_tps
                    }
                )
                return

            except Exception as fb_err:
                logger.exception("Direct RAG Fallback also failed: %s", fb_err)
                self.outcome.mark_failed(
                    prepared,
                    "".join(content_parts),
                    "agent_failure",
                    str(exc),
                    started_at,
                    None
                )
                yield self.streamer._create_event(
                    event_id,
                    "error",
                    {
                        "message_id": str(prepared.assistant_message_id),
                        "code": "agent_failure",
                        "message": f"Không thể xử lý câu trả lời: {str(exc) or repr(exc) or str(fb_err)}",
                    }
                )

        finally:
            # Clean up active run from Redis
            try:
                r = redis_cache_service.redis
                if r is not None:
                    active_key = f"chat:active:{prepared.user_id}"
                    r.zrem(active_key, str(prepared.run_id))
            except Exception as e:
                logger.warning("Failed to remove active run from Redis: %s", e)

            # Clean up temp state directory
            if state_dir.exists():
                try:
                    shutil.rmtree(state_dir, ignore_errors=True)
                except Exception:
                    pass

    def _create_stream_run(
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
            status=ChatStreamStatus.STREAMING,
            model_name=settings.CHAT_MODEL_NAME,
            metadata_=self.idempotency.create_run_metadata(content, parent_id),
        )
        self.db.add(run)
        self.db.flush()
        self.db.refresh(run)

        # Register in Redis rate limiter sliding windows
        try:
            r = redis_cache_service.redis
            if r is not None:
                now_ts = datetime.now(timezone.utc).timestamp()
                run_id_str = str(run.id)

                # Register in active concurrent streams ZSET
                expire_ts = now_ts + settings.CHAT_STREAM_TOTAL_TIMEOUT_SECONDS
                active_key = f"chat:active:{user_id}"
                r.zadd(active_key, {run_id_str: expire_ts})
                r.expire(active_key, settings.CHAT_STREAM_TOTAL_TIMEOUT_SECONDS)

                # Increment per-minute request limit
                minute_key = f"chat:minute:{user_id}"
                r.zadd(minute_key, {run_id_str: now_ts})
                r.expire(minute_key, 60)

                # Increment daily limit
                daily_key = f"chat:daily:{user_id}"
                r.zadd(daily_key, {run_id_str: now_ts})
                r.expire(daily_key, 86400)
        except Exception as e:
            logger.warning("Failed to register active chat run in Redis: %s", e)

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

        # Register in Redis rate limiter sliding windows (excluding active concurrent limits)
        try:
            r = redis_cache_service.redis
            if r is not None:
                now_ts = datetime.now(timezone.utc).timestamp()
                run_id_str = str(run.id)

                # Increment per-minute request limit
                minute_key = f"chat:minute:{user_id}"
                r.zadd(minute_key, {run_id_str: now_ts})
                r.expire(minute_key, 60)

                # Increment daily limit
                daily_key = f"chat:daily:{user_id}"
                r.zadd(daily_key, {run_id_str: now_ts})
                r.expire(daily_key, 86400)
        except Exception as e:
            logger.warning("Failed to register cache-hit chat run in Redis: %s", e)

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
