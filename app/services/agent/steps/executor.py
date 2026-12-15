from typing import Any
from langchain_core.messages import HumanMessage
from app.services.agent.steps.agent_state import AgentState, TurnRecord, TurnSummary
from app.guardrails.sandbox import SandboxExecutor, validate_code
from app.core.langfuse_tracing import flush_sdk_operations_to_langfuse
from app.models.sdk_operation import SDKOperation
from app.services.agent.runtime.db import run_db_task
from app.shared.enums import StopReason
from sqlalchemy import select, func
from pathlib import Path
import os
import time
import uuid
import logging
from app.config.settings import settings as _settings
from app.core.utils import count_tokens
from app.observability.metrics import MEMORY_SPILL_TOKENS_SAVED, SAC_TELEMETRY_ERRORS_TOTAL
from app.observability.stage_timing import observe_chat_stage
from app.services.agent.runtime.spill import SpillStore

logger = logging.getLogger(__name__)


def _count_sdk_operations(session, task_id: Any, turn_number: int) -> int:
    """Count the SDK operations logged for a turn (runs in a worker thread)."""
    query = select(func.count(SDKOperation.id)).where(
        SDKOperation.task_id == task_id,
        SDKOperation.turn_number == turn_number
    )
    return session.scalar(query) or 0

async def executor_node(state: AgentState) -> dict:
    """
    Node ACT: AST-validate rồi execute model-generated code trong sandbox.
    Build compact TurnSummary để REASONER dùng làm working memory.
    """
    code = state.get("_pending_code", "") or ""
    if not code:
        # Reasoner did not generate code, meaning it wants to finish.
        # Pass through without incrementing current_turn.
        return {
            "is_complete": True,
            "execution_status": "not_executed",
            "_pending_code": None
        }
        
    turn_num = state.get("current_turn", 0) + 1
    state_dir = Path(state["state_dir"])

    # AST validation trước khi chạm tới subprocess
    validation_started = time.perf_counter()
    try:
        validation_errors = validate_code(code)
    finally:
        observe_chat_stage(
            "sandbox_code_validation",
            time.perf_counter() - validation_started,
        )
    if validation_errors:
        error_msg = "AST validation failed:\n" + "\n".join(validation_errors)
        can_finalize_previous_evidence = (
            bool(state.get("selected_evidence"))
            and state.get("selected_evidence_run_id") == state.get("task_id")
            and isinstance(state.get("selected_evidence_turn"), int)
            and state["selected_evidence_turn"] < turn_num
        )
        turn_summary = TurnSummary(
            turn=turn_num,
            action="(code rejected before execution)",
            outcome=f"Validation error: {validation_errors[0]}",
        )
        turn_record = TurnRecord(
            turn_number=turn_num,
            generated_code=code,
            stdout="",
            stderr=error_msg,
            returncode=2,
            sdk_calls=0,
            state_files=state.get("state_files", []),
            action_summary="(rejected)",
            outcome_summary=validation_errors[0],
        )
        return {
            **state,
            "turns": state.get("turns", []) + [turn_record],
            "current_turn": turn_num,
            "turn_summaries": state.get("turn_summaries", []) + [turn_summary],
            "last_error": error_msg,
            "execution_status": "sandbox_validation_error",
            "evidence_reuse_approved": can_finalize_previous_evidence,
            "is_complete": can_finalize_previous_evidence,
            "stop_reason": (
                StopReason.COMPLETED
                if can_finalize_previous_evidence
                else state.get("stop_reason")
            ),
            "messages": [HumanMessage(content=f"=== TURN {turn_num}: VALIDATION ERROR ===\n{error_msg}\n\nFix the code and try again.")],
            "_pending_code": None,
        }

    # Execute trong sandbox
    executor_kwargs = {
        "task_id": state["task_id"],
        "state_dir": state_dir,
        "evidence_dir": Path(state.get("evidence_dir") or state["state_dir"]),
        "project_id": state.get("project_id"),
    }
    if state.get("user_id"):
        executor_kwargs["user_id"] = state["user_id"]
    executor = SandboxExecutor(**executor_kwargs)
    # Run execution with turn_number propagated
    execution_started = time.perf_counter()
    try:
        result = await executor.execute(code, timeout=120, turn_number=turn_num)
    finally:
        observe_chat_stage(
            "sandbox_execution",
            time.perf_counter() - execution_started,
        )
    try:
        if result.returncode == 429:
            execution_status = "sandbox_capacity_limited"
            safe_stderr = "Sandbox execution capacity reached; retry shortly."
        elif "RetrievalArtifactWriteError" in result.stderr:
            execution_status = "artifact_write_error"
            safe_stderr = "Retrieval artifact persistence failed."
        elif "RetrievalProviderError" in result.stderr:
            execution_status = "retrieval_provider_error"
            safe_stderr = "The retrieval provider failed."
        elif result.returncode == -1:
            execution_status = "timeout"
            safe_stderr = "Sandbox execution timed out."
        elif result.returncode != 0:
            execution_status = "sandbox_error"
            safe_stderr = result.stderr
            stderr_lines = [
                line for line in (result.stderr or "").splitlines() if line.strip()
            ]
            logger.warning(
                "Sandbox execution failed turn=%s returncode=%s error=%s",
                turn_num,
                result.returncode,
                stderr_lines[-1][:300] if stderr_lines else "",
            )
        else:
            execution_status = "completed"
            safe_stderr = result.stderr

        # Query the database to get actual SDK call count logged during execution
        # Phase 0.5: the count query runs in a worker thread with its own session
        # so the event loop is not blocked by the telemetry read.
        import sys
        from app.config.settings import settings
        if "pytest" in sys.modules or settings.APP_ENV == "test" or os.environ.get("APP_ENV") == "test":
            sdk_calls_count = 0
        else:
            try:
                sdk_calls_count = await run_db_task(
                    _count_sdk_operations,
                    uuid_from_str(state["task_id"]),
                    turn_num,
                    operation="executor.sdk_call_count",
                )
            except Exception:
                logger.exception("Unable to query SDK operation telemetry task_id=%s turn=%s", state.get("task_id"), turn_num)
                SAC_TELEMETRY_ERRORS_TOTAL.labels(operation="read").inc()
                if settings.STRICT_TELEMETRY or settings.APP_ENV == "test":
                    raise
                sdk_calls_count = 0

        # List state files after execution
        state_files = []
        if state_dir.exists():
            state_files = [
                f.name for f in state_dir.iterdir()
                if f.is_file() and f.suffix == ".json"
            ]

        # Build compact TurnSummary for working memory
        action_summary = _summarize_action(code)
        outcome_summary = _summarize_outcome(result)
        turn_summary = TurnSummary(
            turn=turn_num,
            action=action_summary,
            outcome=outcome_summary,
        )

        # Create TurnRecord (full record for checkpointing)
        turn_record = TurnRecord(
            turn_number=turn_num,
            generated_code=code,
            stdout=result.stdout,
            stderr=safe_stderr,
            returncode=result.returncode,
            sdk_calls=sdk_calls_count,
            state_files=state_files,
            action_summary=action_summary,
            outcome_summary=outcome_summary,
        )

        # Build observation message to feed back to REASONER
        observation_result = result
        if safe_stderr != result.stderr:
            observation_result = type(result)(
                stdout=result.stdout,
                stderr=safe_stderr,
                returncode=result.returncode,
            )
        obs_content = _build_observation(
            observation_result, state_files, turn_num, state_dir=state_dir
        )
        observation_msg = HumanMessage(content=obs_content)

        last_error = safe_stderr[:500] if result.returncode != 0 else None

        return {
            **state,
            "execution_status": execution_status,
            "artifact_recovery_required": False,
            "artifact_recovery_attempted": bool(
                state.get("artifact_recovery_required")
            ),
            "turns": state.get("turns", []) + [turn_record],
            "current_turn": turn_num,
            "state_files": state_files,
            "total_sdk_calls": state.get("total_sdk_calls", 0) + sdk_calls_count,
            "turn_summaries": state.get("turn_summaries", []) + [turn_summary],
            "last_error": last_error,
            "messages": [observation_msg],
            "_pending_code": None,
        }
    finally:
        # Phase 0.5: flush the SDK operations logged during this turn to
        # Langfuse without blocking the event loop. The flush is scheduled as a
        # background task that keeps its own reference, so no span is lost.
        try:
            task_uuid = uuid.UUID(str(state["task_id"]))
            flush_sdk_operations_to_langfuse(task_uuid, turn_num)
        except Exception:
            logger.debug(
                "Unable to schedule Langfuse SDK operation flush task_id=%s",
                state.get("task_id"),
            )


def _summarize_action(code: str) -> str:
    """Summarize action line from code — use the first line containing sdk."""
    for line in code.splitlines():
        line = line.strip()
        if line.startswith("sdk.") or "sdk." in line:
            return line[:120]
    # Fallback: first non-blank non-comment line
    for line in code.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line[:120]
    return "(no action)"


def _summarize_outcome(result) -> str:
    """Summarize outcome line from stdout/stderr."""
    if result.returncode != 0:
        first_err = (result.stderr or "").splitlines()[0] if result.stderr else "error"
        return f"FAILED: {first_err[:120]}"
    # Get last non-empty line of stdout
    lines = [l for l in (result.stdout or "").splitlines() if l.strip()]
    return lines[-1][:120] if lines else "OK (no output)"


_SPILL_HEAD_CHARS = 1200
_SPILL_TAIL_CHARS = 800


def _spilled_stdout_section(result, state_dir: Path | None, turn_num: int) -> str | None:
    """Offload oversized stdout to the run's spill store; ``None`` = keep legacy truncation."""
    stdout = result.stdout or ""
    if not _settings.MEMORY_SPILL_ENABLED or state_dir is None or not stdout:
        return None
    store = SpillStore(state_dir)
    if not store.exceeds_threshold(stdout):
        return None
    try:
        ref = store.store(stdout, turn=turn_num)
    except Exception:
        logger.warning("Failed to spill sandbox stdout turn=%s", turn_num, exc_info=True)
        return None
    if ref is None:
        return None
    head = stdout[:_SPILL_HEAD_CHARS]
    tail = stdout[-_SPILL_TAIL_CHARS:] if len(stdout) > _SPILL_HEAD_CHARS else ""
    try:
        MEMORY_SPILL_TOKENS_SAVED.inc(
            max(0, ref.total_tokens - count_tokens(head + tail))
        )
    except Exception:
        pass
    section = (
        f"[SPILLED] stdout exceeded the spill threshold "
        f"({ref.total_tokens} tokens, {ref.total_chars} chars). Full output was "
        f"written to this run's spill store with locator '{ref.locator}'. "
        f"Re-read slices with sdk.read_spill('{ref.locator}', offset_chars=<n>, "
        f"limit_chars=<n>) (max 8000 chars per call); the locator is valid only "
        f"until this run ends.\nHEAD:\n{head}"
    )
    if tail:
        section += f"\nTAIL:\n{tail}"
    return section


def _build_observation(result, state_files: list, turn_num: int, state_dir: Path | None = None) -> str:
    status = "✓ Success" if result.returncode == 0 else "✗ Error"
    spilled = _spilled_stdout_section(result, state_dir, turn_num)
    stdout_section = spilled if spilled is not None else (
        result.stdout[:3000] if result.stdout else "(empty)"
    )
    return f"""
=== EXECUTION RESULT (Turn {turn_num}) ===
Status: {status}
Return code: {result.returncode}

STDOUT:
{stdout_section}

{f"STDERR:{chr(10)}{result.stderr[:1000]}" if result.stderr else ""}

State files available: {state_files}
""".strip()


def uuid_from_str(val: Any) -> Any:
    import uuid
    if isinstance(val, uuid.UUID):
        return val
    try:
        return uuid.UUID(str(val))
    except Exception:
        return val
