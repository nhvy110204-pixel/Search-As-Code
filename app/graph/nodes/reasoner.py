import ast
import json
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
                "[RECOVERY RULE] Do not read, open, or guess any retrieval-artifact path; "
                "do not replace open() with Path.read_text(), Path.open(), or another file API. "
                "Retrieval artifacts are private to the evidence validator. Retry with a fresh "
                "sdk.retrieve() or one sdk.fanout() call, inspect the returned SearchHit objects "
                "in that same script, and write only non-evidence outputs under STATE_DIR."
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


def _retrieval_query_parts(directive: str) -> tuple[str, list[str]]:
    """Keep question facets and drop trailing answer-format instructions."""
    normalized = re.sub(r"\s+", " ", directive).strip()
    query = re.split(
        r"\s+(?:nếu\s+(?:tài\s+liệu|văn\s+bản)\s+không\s+"
        r"(?:nêu|đề\s+cập|có)|if\s+(?:the\s+)?(?:document|source|text)\s+"
        r"(?:does\s+not|doesn't|lacks?)\b|với\s+mỗi\s+ý|dẫn\s+đúng\s+trang|"
        r"dẫn\s+trang(?:\s+phù\s+hợp)?|trả\s+lời\s+đủ\s+từng\s+ý|"
        r"nếu\s+chưa\s+có\s+căn\s+cứ\b)",
        normalized,
        maxsplit=1,
        flags=re.I,
    )[0]
    query = re.sub(
        r"(?:[;,]\s*|\s+)(?:hãy\s+(?:nói\s+rõ|dẫn\s+trang)|"
        r"please\s+(?:cite|show|state)|cite\s+each\s+(?:point|claim)).*$",
        "",
        query,
        flags=re.I,
    ).strip(" \t\r\n.,;:")

    clauses = [
        part.strip(" \t\r\n.,;:!?-")
        for part in re.split(r"[,;:!?]+|\s+(?:and|or|và|hoặc)\s+", query, flags=re.I)
        if len(part.strip()) >= 8
    ]
    variants: list[str] = []
    seen = {re.sub(r"\W+", " ", query).casefold().strip()}
    instruction_only = re.compile(
        r"(?:^\s*(?:hãy\s+)?(?:trả\s+lời|đối\s+chiếu)\b|"
        r"\b(?:với\s+mỗi\s+ý|mỗi\s+ý|dẫn\s+đúng\s+trang|"
        r"dẫn\s+trang(?:\s+phù\s+hợp)?|trả\s+lời\s+đủ\s+từng\s+ý|hậu\s+quả\s+gì|"
        r"nêu\s+(?:rõ\s+)?(?:hậu\s+quả|trang|điều))\b|"
        r"nếu\s+chưa\s+có\s+căn\s+cứ.{0,100}thì\s+nói|"
        r"hãy\s+(?:nói\s+rõ|dẫn\s+trang)|dẫn\s+trang\s+cho|"
        r"please\s+(?:cite|show|state)|cite\s+each\s+(?:point|claim)|"
        r"nếu\s+(?:tài\s+liệu|văn\s+bản)\s+không\s+(?:nêu|đề\s+cập))",
        flags=re.I,
    )
    for clause in clauses[1:]:
        key = re.sub(r"\W+", " ", clause).casefold().strip()
        if not key or key in seen or instruction_only.search(clause):
            continue
        seen.add(key)
        variants.append(clause)
        if len(variants) >= 8:
            break
    return query or normalized, variants


def _build_safe_retrieval_recovery_code(directive: str) -> str:
    """Build a single bounded SDK fanout over substantive question facets."""
    query, variants = _retrieval_query_parts(directive)

    # JSON string literals are valid Python string literals and safely preserve
    # arbitrary user text without interpolating it as executable Python.
    base_literal = json.dumps(query, ensure_ascii=False)
    variants_literal = json.dumps(variants, ensure_ascii=False)
    return (
        "from app.sdk import sdk\n"
        "import json\n\n"
        f"base_query = {base_literal}\n"
        f"variants = {variants_literal}\n"
        "hits = await sdk.fanout(base_query, variants, concurrency=4)\n"
        "print(json.dumps([{'id': hit.id, 'title': hit.title, 'score': hit.score, "
        "'page_number': (hit.metadata or {}).get('page_number')} for hit in hits], "
        "ensure_ascii=False, default=str))\n"
        "(STATE_DIR / 'completion_signal.json').write_text("
        "json.dumps({'is_complete': True, 'coverage_score': 0.8, 'confidence_score': 0.7})"
        ")\n"
    )


def _should_normalize_multifaceted_retrieval(directive: str, code: str | None) -> bool:
    if not code or not re.search(r"sdk\.(?:retrieve|search\.web_many|search\.deep_search)\s*\(", code):
        return False
    if re.search(
        r"(?:viết|tạo|chạy|sinh)\s+(?:mã|code|script)|"
        r"(?:write|generate|run)\s+(?:python\s+)?(?:code|script)",
        directive,
        flags=re.I,
    ):
        return False
    _, variants = _retrieval_query_parts(directive)
    return len(variants) >= 2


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

    # 3. Khởi tạo mô hình ChatOpenAI thông qua LLM Factory
    llm = get_llm_client(config, streaming=True)

    # 4. Gọi LLM chỉ với system prompt và bộ nhớ làm việc
    # Điều này giữ cửa sổ ngữ cảnh nhỏ và ngăn chặn phình token.
    messages_payload = [
        system_message,
        HumanMessage(content=working_memory)
    ]

    model_call_failed = False
    try:
        response_parts: list[str] = []
        async for chunk in llm.astream(messages_payload, config=config):
            content = getattr(chunk, "content", "")
            if isinstance(content, str):
                response_parts.append(content)
            elif isinstance(content, list):
                response_parts.extend(
                    block["text"]
                    for block in content
                    if isinstance(block, dict) and isinstance(block.get("text"), str)
                )
        response_text = "".join(response_parts)
    except Exception as e:
        model_call_failed = True
        response_text = f"LLM error: {str(e)}"
        logger.error("Lỗi khi gọi mô hình ChatOpenAI: %s", str(e), exc_info=True)

    # 5. Trích xuất code block
    code = _extract_code_block(response_text)
    if _should_normalize_multifaceted_retrieval(
        str(state.get("directive", "")), code
    ):
        logger.info(
            "Normalizing multi-part retrieval to one bounded SDK fanout",
            extra={"task_id": state.get("task_id")},
        )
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
