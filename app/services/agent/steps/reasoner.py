import ast
import json
import logging
import re
from typing import Optional
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from app.config.settings import settings
from app.core.llm.retry import is_context_overflow_error
from app.services.agent.steps.agent_state import AgentState
from app.services.llm.gateway import prepare_gateway_call
from app.shared.enums import StopReason

logger = logging.getLogger(__name__)


from app.services.agent.steps.reasoning import (  # noqa: E402,F401
    _build_safe_retrieval_recovery_code,
    _extract_code_block,
    _extract_retrieve_query,
    _is_identifier_like_query,
    _is_short_or_nonenglish_query,
    _retrieval_query_parts,
    _same_script,
    _short_query_variants,
    _should_normalize_multifaceted_retrieval,
    _strip_await_on_sync_sdk_calls,
    build_working_memory,
)

async def reasoner_node(state: AgentState, config: Optional[RunnableConfig] = None) -> dict:
    """
    Node Reasoner: Node tư duy nhận thức của agent SaC.
    Tạo bộ nhớ làm việc ngắn gọn, gọi LLM, trích xuất code Python
    từ phản hồi, và lưu nó vào `_pending_code` cho Executor.
    """
    # 1. Lấy SystemMessage chứa các quy tắc SDK SaC
    # Nó nên là tin nhắn đầu tiên trong lịch sử được khởi tạo bởi Planner
    system_message = None
    for msg in state.get("messages", []):
        if isinstance(msg, SystemMessage):
            system_message = msg
            break

    if not system_message:
        raise ValueError("Không tìm thấy SystemMessage trong state['messages']. Node Planner đã chạy chưa?")

    if (
        state.get("artifact_recovery_required")
        and state.get("retrieval_artifact_error") == "unsafe_artifact_access"
        and not state.get("artifact_recovery_attempted")
        and not state.get("selected_evidence")
    ):
        recovery_code = _build_safe_retrieval_recovery_code(
            str(state.get("directive", ""))
        )
        logger.warning(
            "Using bounded SDK fanout recovery after generated code attempted artifact access",
            extra={"task_id": state.get("task_id"), "turn": state.get("current_turn", 0) + 1},
        )
        return {
            "_pending_code": recovery_code,
            "evidence_reuse_approved": False,
            "history_reuse_approved": False,
            "stop_reason": state.get("stop_reason"),
            "is_complete": False,
            "messages": [
                AIMessage(
                    content=(
                        "Generated code attempted to read private retrieval artifacts. "
                        "Running one backend-generated SDK fanout recovery."
                    )
                )
            ],
        }

    # 2. Biên dịch prompt bộ nhớ làm việc ngắn gọn
    working_memory = build_working_memory(state)

    # 3. Resolve the gateway route for this step's credentials/effort
    gateway, prepared_call = prepare_gateway_call(
        config, stream=True, caller="agent.reasoner"
    )

    # 4. Gọi LLM chỉ với system prompt và bộ nhớ làm việc
    # Điều này giữ cửa sổ ngữ cảnh nhỏ và ngăn chặn phình token.
    messages_payload = [
        system_message,
        HumanMessage(content=working_memory)
    ]

    model_call_failed = False
    try:
        response_parts: list[str] = []
        async for chunk in gateway.stream(prepared_call, messages_payload):
            if chunk.delta_text:
                response_parts.append(chunk.delta_text)
        response_text = "".join(response_parts)
    except Exception as e:
        if is_context_overflow_error(e):
            raise
        model_call_failed = True
        response_text = f"LLM error: {str(e)}"
        logger.error("Lỗi khi gọi mô hình qua LLMGateway: %s", str(e), exc_info=True)
        if not state.get("selected_evidence") and not state.get("history_evidence"):
            # No evidence anywhere to fall back on: do not disguise a
            # provider failure (e.g. 429 quota exhausted) as a model that
            # finished without code — the finalizer would invent a
            # "missing evidence" refusal. Re-raise so AgentLoopRunner can
            # map it to RecoverableAgentError/TerminalAgentError (direct-RAG
            # fallback or a truthful SSE error). With evidence already
            # collected, keep the graceful path below.
            raise

    # 5. Trích xuất code block
    code = _extract_code_block(response_text)
    if code and not model_call_failed:
        # Models often await synchronous SDK helpers (document_outline etc.);
        # strip the await deterministically instead of burning retry turns.
        code = _strip_await_on_sync_sdk_calls(code)
    if _should_normalize_multifaceted_retrieval(
        str(state.get("directive", "")), code
    ):
        logger.info(
            "Normalizing multi-part retrieval to one bounded SDK fanout",
            extra={"task_id": state.get("task_id")},
        )
        _extracted_query = _extract_retrieve_query(code or "")
        if (
            _extracted_query
            and _is_short_or_nonenglish_query(_extracted_query)
            and not _is_identifier_like_query(_extracted_query)
        ):
            # Short-query case: fan out over variants of the model's own
            # query rather than re-deriving facets from the directive.
            code = _build_safe_retrieval_recovery_code(
                str(state.get("directive", "")),
                base_query=_extracted_query,
                variants=_short_query_variants(_extracted_query),
            )
        else:
            code = _build_safe_retrieval_recovery_code(
                str(state.get("directive", ""))
            )
        response_text = (
            "A single parallel SDK fanout was prepared for the question's independent subtopics."
        )
    last_failed_code = state.get("last_failed_code")
    if (
        code
        and state.get("artifact_recovery_required")
        and isinstance(last_failed_code, str)
        and _same_script(code, last_failed_code)
    ):
        code = None
        response_text = (
            "The retrieval artifact recovery attempt repeated the failed script. "
            "Stopping rather than executing the same attempt again."
        )
        logger.warning("Repeated retrieval recovery script rejected")

    artifact_error = state.get("retrieval_artifact_error")
    evidence_reuse_approved = bool(
        code is None
        and state.get("selected_evidence")
        and not artifact_error
    )
    history_reuse_approved = bool(
        code is None
        and state.get("history_evidence")
        and not model_call_failed
        and not state.get("artifact_recovery_required")
        and not artifact_error
    )

    # 6. Xây dựng AIMessage để ghi log lịch sử
    ai_message = AIMessage(content=response_text)

    # A rejected identical recovery script ends the search with the previous
    # turn's evidence when reuse was approved; that is a completion via
    # evidence reuse, not a retrieval failure.
    recovery_exhausted = bool(
        code is None and state.get("artifact_recovery_required")
    )
    if recovery_exhausted:
        stop_reason = (
            StopReason.COMPLETED if evidence_reuse_approved
            else StopReason.RETRIEVAL_FAILURE
        )
    else:
        stop_reason = state.get("stop_reason")

    return {
        "_pending_code": code,
        "evidence_reuse_approved": evidence_reuse_approved,
        "history_reuse_approved": history_reuse_approved,
        "stop_reason": stop_reason,
        "is_complete": recovery_exhausted or state.get("is_complete", False),
        "messages": [ai_message],
    }

