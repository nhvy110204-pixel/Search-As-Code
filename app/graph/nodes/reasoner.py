import ast
import logging
import re
from typing import Optional
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from app.config.settings import settings
from app.graph.state.agent_state import AgentState
from app.core.llm_factory import get_llm_client
from app.shared.enums import StopReason

logger = logging.getLogger(__name__)

def build_working_memory(state: AgentState) -> str:
    """
    Biên dịch tóm tắt ngắn gọn của trạng thái thực thi hiện tại.
    Ngăn chặn phình token bằng cách thay thế các bản ghi stdout/stderr đầy đủ
    bằng các tóm tắt hành động-kết quả và danh sách các file trạng thái có sẵn.
    """
    current_turn = state.get("current_turn", 0)
    max_turns = state.get("max_turns", 10)
    constraints = state.get("constraints", [])
    turn_summaries = state.get("turn_summaries", [])
    state_files = state.get("state_files", [])
    last_error = state.get("last_error")

    memory_lines = [
        f"--- WORKING MEMORY (Turn {current_turn + 1}/{max_turns}) ---",
        f"Original User Directive: {state.get('directive', '')}",
    ]

    conversation_history = state.get("conversation_history", [])
    usable_history = [
        item
        for item in conversation_history
        if isinstance(item, dict)
        and item.get("role") in {"user", "assistant"}
        and isinstance(item.get("content"), str)
        and item["content"]
    ]
    if usable_history:
        memory_lines.append(
            "\n--- PRIOR CONVERSATION (context only; not independent evidence) ---"
        )
        for item in usable_history:
            memory_lines.append(f"{item['role'].upper()}:")
            memory_lines.append(item["content"])

    if constraints:
        memory_lines.append("Constraints:")
        for c in constraints:
            memory_lines.append(f"  - {c}")

    if turn_summaries:
        memory_lines.append("\nPrevious Turns History:")
        for ts in turn_summaries:
            memory_lines.append(f"  Turn {ts['turn']}:")
            memory_lines.append(f"    Action: {ts['action']}")
            memory_lines.append(f"    Outcome: {ts['outcome']}")
    else:
        memory_lines.append("\nNo previous turns executed yet. This is Turn 1.")

    memory_lines.append(f"\nFiles currently in workspace (STATE_DIR): {state_files}")
    selected_count = len(state.get("selected_evidence", []))
    selected_turn = state.get("selected_evidence_turn")
    artifact_status = state.get("retrieval_artifact_status", "not_run")
    if selected_count:
        memory_lines.append(
            f"The graph selected {selected_count} evidence items from turn {selected_turn} "
            f"(artifact status: {artifact_status}) for this run. Assess whether they still answer the original directive. "
            "If they do, you may finish without another retrieval; if not, retrieve fresh evidence."
        )
    else:
        memory_lines.append(
            "No citation evidence is currently selected. Retrieve evidence for the original directive; "
            "do not infer evidence from files in STATE_DIR."
        )
    if usable_history and state.get("history_evidence"):
        memory_lines.append(
            "The prior assistant answer has citation records that the finalizer will revalidate. "
            "If the current request only asks to translate, rephrase, or simplify that answer without adding facts, "
            "you may finish without another retrieval and preserve its citation markers. "
            "For a factual follow-up, retrieve evidence for the specific point instead."
        )
    elif usable_history:
        memory_lines.append(
            "Use prior turns to resolve references such as 'the second point', but retrieve current project evidence "
            "for factual claims. Prior answer text alone is not citation-grade evidence."
        )

    if state.get("artifact_recovery_required"):
        memory_lines.append(
            "\n[RECOVERY] The previous retrieval artifact could not be validated. "
            "Make one materially different retrieval attempt; do not repeat the failed script."
        )

    if last_error:
        memory_lines.append(f"\n[WARNING] Last execution encountered an error:")
        memory_lines.append(f"  {last_error}")
        if "Blocked call: open()" in last_error:
            memory_lines.append(
                "Use pathlib methods such as Path.read_text() or Path.write_text(); "
                "the sandbox intentionally blocks bare open()."
            )

    memory_lines.append(
        "\nBased on this history, write the next Python code block to execute.\n"
        "If you already have enough information, reply without code fences to finish."
    )

    return "\n".join(memory_lines)


def _extract_code_block(text: str) -> Optional[str]:
    """
    Trích xuất code Python từ Markdown code fences.
    Hỗ trợ ```python ... ``` và dự phòng ``` ... ```.
    """
    pattern = r"```python\s+(.*?)\s+```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()

    pattern_fallback = r"```\s+(.*?)\s+```"
    match_fallback = re.search(pattern_fallback, text, re.DOTALL)
    if match_fallback:
        return match_fallback.group(1).strip()

    return None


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

    # 2. Biên dịch prompt bộ nhớ làm việc ngắn gọn
    working_memory = build_working_memory(state)

    # 3. Khởi tạo mô hình ChatOpenAI thông qua LLM Factory
    llm = get_llm_client(config, streaming=False)

    # 4. Gọi LLM chỉ với system prompt và bộ nhớ làm việc
    # Điều này giữ cửa sổ ngữ cảnh nhỏ và ngăn chặn phình token.
    messages_payload = [
        system_message,
        HumanMessage(content=working_memory)
    ]

    model_call_failed = False
    try:
        response = await llm.ainvoke(messages_payload)
        response_text = response.content or ""
    except Exception as e:
        model_call_failed = True
        response_text = f"LLM error: {str(e)}"
        logger.error("Lỗi khi gọi mô hình ChatOpenAI: %s", str(e), exc_info=True)

    # 5. Trích xuất code block
    code = _extract_code_block(response_text)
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

    return {
        "_pending_code": code,
        "evidence_reuse_approved": evidence_reuse_approved,
        "history_reuse_approved": history_reuse_approved,
        "stop_reason": (
            StopReason.RETRIEVAL_FAILURE
            if code is None and state.get("artifact_recovery_required")
            else state.get("stop_reason")
        ),
        "is_complete": bool(
            code is None and state.get("artifact_recovery_required")
        ) or state.get("is_complete", False),
        "messages": [ai_message],
    }


def _same_script(first: str, second: str) -> bool:
    try:
        return ast.dump(ast.parse(first), include_attributes=False) == ast.dump(
            ast.parse(second),
            include_attributes=False,
        )
    except SyntaxError:
        return " ".join(first.split()) == " ".join(second.split())
