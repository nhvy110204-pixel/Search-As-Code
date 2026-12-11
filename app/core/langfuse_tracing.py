import asyncio
import logging
import uuid
from typing import Optional, Dict, Any
from datetime import datetime, timedelta, timezone

from langfuse.langchain import CallbackHandler
from langfuse import Langfuse

from app.config.settings import settings
from app.core.database import SessionLocal
from app.models.sdk_operation import SDKOperation
from app.guardrails.redactor import redact_sensitive_data, truncate_source_snippets
from app.observability.metrics import SAC_TELEMETRY_ERRORS_TOTAL
from app.services.agent.runtime.db import run_db_task

logger = logging.getLogger(__name__)

# Phase 0.5: the Langfuse flush is fire-and-forget. The pending tasks are kept
# in a module level set so they are not garbage collected before they finish -
# a fire-and-forget task without a reference can be dropped silently, which
# would lose the SDK operation spans.
_PENDING_FLUSH_TASKS: set[asyncio.Task] = set()


def get_langfuse_callback(
    user_id: Optional[uuid.UUID] = None,
    session_id: Optional[uuid.UUID] = None,
    trace_id: Optional[uuid.UUID] = None,
    project_id: Optional[uuid.UUID] = None,
    assistant_message_id: Optional[uuid.UUID] = None
) -> Optional[CallbackHandler]:
    """
    Get a configured Langfuse CallbackHandler for LangChain / LangGraph.
    """
    if not settings.LANGFUSE_ENABLED:
        return None

    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        logger.warning("Langfuse is enabled but public_key or secret_key is missing.")
        return None

    try:
        # Phase 2b: explicit client only — never mutate os.environ (the
        # process environment is shared with sandbox subprocess plumbing).
        # Current Langfuse SDKs register an explicit Langfuse client per
        # public key; CallbackHandler then resolves it via get_client.
        Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_HOST,
        )
        # Langfuse trace ids must be 32 lowercase hex chars (UUID without
        # dashes); dashed UUIDs are rejected by the SDK.
        langfuse_trace_id = (
            trace_id.hex
            if hasattr(trace_id, "hex")
            else str(trace_id).replace("-", "")
        ) if trace_id else None
        try:
            handler = CallbackHandler(
                public_key=settings.LANGFUSE_PUBLIC_KEY,
                trace_context=(
                    {"trace_id": langfuse_trace_id} if langfuse_trace_id else None
                ),
            )
        except TypeError:
            # Older LangchainCallbackHandler builds accept the legacy
            # explicit kwargs instead of trace_context.
            handler = CallbackHandler(
                public_key=settings.LANGFUSE_PUBLIC_KEY,
                secret_key=settings.LANGFUSE_SECRET_KEY,
                host=settings.LANGFUSE_HOST,
                user_id=str(user_id) if user_id else None,
                session_id=str(session_id) if session_id else None,
                trace_id=langfuse_trace_id,
            )

        # Add metadata attributes (older handlers expose .trace; newer
        # builds may not — metadata is best-effort there).
        if getattr(handler, "trace", None):
            handler.trace.update(
                metadata={
                    "run_id": str(trace_id) if trace_id else None,
                    "thread_id": str(session_id) if session_id else None,
                    "project_id": str(project_id) if project_id else None,
                    "assistant_message_id": str(assistant_message_id) if assistant_message_id else None,
                }
            )
        else:
            logger.warning("Langfuse handler.trace is None, metadata not set")
        
        return handler
    except Exception as e:
        logger.error(f"Failed to initialize Langfuse CallbackHandler: {e}", exc_info=True)
        return None


def _read_sdk_operations(session, task_id: uuid.UUID, turn_number: int) -> list[Dict[str, Any]]:
    """Read the SDK operations of a turn (worker thread, plain data out)."""
    from sqlalchemy import select

    stmt = select(SDKOperation).where(
        SDKOperation.task_id == task_id,
        SDKOperation.turn_number == turn_number
    ).order_by(SDKOperation.created_at)

    operations = session.execute(stmt).scalars().all()
    # Only plain data may leave the worker thread - no ORM instances.
    return [
        {
            "operation_type": op.operation_type,
            "input_params": op.input_params,
            "result_count": op.result_count,
            "duration_ms": op.duration_ms,
            "cost_usd": op.cost_usd,
            "created_at": op.created_at,
        }
        for op in operations
    ]


def _emit_langfuse_span(
    client,
    *,
    trace_id: object,
    name: str,
    start_time: Any,
    end_time: Any,
    input: Any,
    output: Any,
    metadata: dict[str, Any],
):
    """Create one Langfuse span across SDK versions.

    Langfuse v4 removed ``client.span()`` in favour of
    ``start_observation(as_type="span", trace_context={...})`` (trace ids
    must be 32 hex chars, no dashes). Older builds keep ``client.span``.
    """
    trace_id_hex = str(trace_id).replace("-", "")
    start_observation = getattr(client, "start_observation", None)
    if callable(start_observation):
        observation = start_observation(
            name=name,
            trace_context={"trace_id": trace_id_hex},
            as_type="span",
            input=input,
            output=output,
            metadata=metadata,
        )
        end = getattr(observation, "end", None)
        if callable(end):
            try:
                end_time_value = (
                    int(end_time.timestamp() * 1000)
                    if hasattr(end_time, "timestamp")
                    else end_time
                )
                end(end_time=end_time_value)
            except TypeError:
                end()
        return observation
    return client.span(
        trace_id=str(trace_id),
        name=name,
        start_time=start_time,
        end_time=end_time,
        input=input,
        output=output,
        metadata=metadata,
    )


def _push_operations_to_langfuse(
    task_id: uuid.UUID,
    turn_number: int,
    operations: list[Dict[str, Any]],
) -> None:
    """Create the Langfuse spans for the operations and flush them."""
    langfuse_client = Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=settings.LANGFUSE_SECRET_KEY,
        host=settings.LANGFUSE_HOST
    )

    for op in operations:
        # Redact input parameters
        redacted_input = redact_sensitive_data(op["input_params"])

        # Apply source snippet truncation if necessary
        if isinstance(redacted_input, dict):
            for k, v in redacted_input.items():
                if isinstance(v, str):
                    redacted_input[k] = truncate_source_snippets(
                        v, settings.TRACE_SOURCE_SNIPPET_MAX_CHARS
                    )

        # Create span directly linked to the trace_id (task_id)
        op_created_at = op["created_at"] or datetime.now(timezone.utc)
        _emit_langfuse_span(
            langfuse_client,
            trace_id=str(task_id),
            name=f"sdk.{op['operation_type']}",
            start_time=op_created_at,
            end_time=op_created_at + timedelta(milliseconds=op["duration_ms"] or 0),
            input=redacted_input,
            output={"result_count": op["result_count"]},
            metadata={
                "turn_number": turn_number,
                "cost_usd": op["cost_usd"] or 0.0,
                "duration_ms": op["duration_ms"]
            },
        )

    # Flush to send events immediately
    langfuse_client.flush()


def _flush_sdk_operations_sync(task_id: uuid.UUID, turn_number: int) -> None:
    """Blocking flush used when there is no running event loop."""
    db = SessionLocal()
    try:
        operations = _read_sdk_operations(db, task_id, turn_number)
        if not operations:
            return
        _push_operations_to_langfuse(task_id, turn_number, operations)
    except Exception as e:
        logger.error(f"Failed to flush SDK operations to Langfuse: {e}", exc_info=True)
        SAC_TELEMETRY_ERRORS_TOTAL.labels(operation="langfuse_flush").inc()
    finally:
        db.close()


async def _flush_sdk_operations_async(task_id: uuid.UUID, turn_number: int) -> None:
    """Run the flush completely off the event loop."""
    try:
        operations = await run_db_task(
            _read_sdk_operations,
            task_id,
            turn_number,
            operation="langfuse.sdk_operations",
            session_factory=SessionLocal,
        )
        if not operations:
            return
        await asyncio.to_thread(
            _push_operations_to_langfuse, task_id, turn_number, operations
        )
    except Exception as e:
        logger.error(f"Failed to flush SDK operations to Langfuse: {e}", exc_info=True)
        SAC_TELEMETRY_ERRORS_TOTAL.labels(operation="langfuse_flush").inc()


def _on_flush_done(task: asyncio.Task) -> None:
    """Release the task reference and report a failed flush."""
    _PENDING_FLUSH_TASKS.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error(f"Failed to flush SDK operations to Langfuse: {exc}", exc_info=True)
        SAC_TELEMETRY_ERRORS_TOTAL.labels(operation="langfuse_flush").inc()


def flush_sdk_operations_to_langfuse(task_id: uuid.UUID, turn_number: int):
    """
    Query SDKOperation logs for a specific task and turn from the database,
    redact sensitive data, and push them to Langfuse as spans.

    Phase 0.5: the flush never blocks the caller. Inside a running event loop
    the work is scheduled as a background task (with a short timeout and a
    retained reference so no span is lost); outside an event loop the original
    blocking behaviour is kept for scripts and workers.
    """
    if not settings.LANGFUSE_ENABLED:
        return

    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        return

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        _flush_sdk_operations_sync(task_id, turn_number)
        return

    task = loop.create_task(
        asyncio.wait_for(
            _flush_sdk_operations_async(task_id, turn_number),
            timeout=settings.LANGFUSE_FLUSH_TIMEOUT_SECONDS,
        )
    )
    _PENDING_FLUSH_TASKS.add(task)
    task.add_done_callback(_on_flush_done)
