"""Pure reasoning helpers for the reasoner step.

Canonical implementations live here (Tier 5); the ``reasoner_node`` step
in this package re-imports them.
"""
from __future__ import annotations

import ast
import json
import re
import unicodedata
from collections.abc import Mapping
from typing import Any, Optional

from app.config.settings import settings
from app.core.utils import count_tokens


def _cap_text_to_tokens(text: str, max_tokens: int) -> str:
    """Hard-cap ``text`` at ``max_tokens`` (tiktoken), preserving the tail."""
    if max_tokens <= 0 or count_tokens(text) <= max_tokens:
        return text
    suffix = "\n[working memory truncated to fit the token budget]"
    budget = max(1, max_tokens - count_tokens(suffix))
    # Tokens are sub-linear in chars for most text; iterate a couple times.
    cut = text
    for _ in range(4):
        over = count_tokens(cut) - budget
        if over <= 0:
            break
        keep_chars = max(1, int(len(cut) * (budget / max(1, count_tokens(cut)))) - 16)
        cut = cut[:keep_chars]
    while count_tokens(cut) > budget and cut:
        cut = cut[: max(1, int(len(cut) * 0.9))]
    return cut + suffix


def build_working_memory(state: Mapping[str, Any]) -> str:
    """
    Biên dịch tóm tắt ngắn gọn của trạng thái thực thi hiện tại.
    Ngăn chặn phình token bằng cách thay thế các bản ghi stdout/stderr đầy đủ
    bằng các tóm tắt hành động-kết quả và danh sách các file trạng thái có sẵn.

    Token budget (M0): ``WORKING_MEMORY_MAX_TOKENS`` caps the whole emit.
    History keeps the newest messages that fit its section budget; turn
    summaries keep the last 3 turns in full detail and older turns as a
    single outcome line (the selected-evidence / last-failed-code notices
    below are always preserved).
    """
    current_turn = state.get("current_turn", 0)
    max_turns = state.get("max_turns", 10)
    constraints = state.get("constraints", [])
    turn_summaries = state.get("turn_summaries", [])
    state_files = state.get("state_files", [])
    last_error = state.get("last_error")
    max_tokens = int(settings.WORKING_MEMORY_MAX_TOKENS or 8000)
    history_budget = max(400, int(max_tokens * 0.45))
    summaries_budget = max(400, int(max_tokens * 0.30))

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
        # Keep newest messages first within the history section budget.
        kept: list[dict[str, Any]] = []
        used = 0
        for item in reversed(usable_history):
            cost = count_tokens(item["content"]) + 4
            if kept and used + cost > history_budget:
                break
            kept.append(item)
            used += cost
        kept.reverse()
        omitted = len(usable_history) - len(kept)
        if omitted > 0:
            memory_lines.append(
                f"[{omitted} earlier message(s) omitted from working memory to fit the token budget.]"
            )
        for item in kept:
            memory_lines.append(f"{item['role'].upper()}:")
            memory_lines.append(item["content"])

    if constraints:
        memory_lines.append("Constraints:")
        for c in constraints:
            memory_lines.append(f"  - {c}")

    if turn_summaries:
        memory_lines.append("\nPrevious Turns History:")
        selected_turn = state.get("selected_evidence_turn")
        detailed_from = max(0, len(turn_summaries) - 3)
        summary_lines: list[str] = []
        for idx, ts in enumerate(turn_summaries):
            if idx >= detailed_from:
                summary_lines.append(f"  Turn {ts['turn']}:")
                summary_lines.append(f"    Action: {ts['action']}")
                summary_lines.append(f"    Outcome: {ts['outcome']}")
            else:
                marker = (
                    " (evidence selected from this turn)"
                    if selected_turn is not None and ts.get("turn") == selected_turn
                    else ""
                )
                summary_lines.append(f"  Turn {ts['turn']}: {ts['outcome']}{marker}")
        # Drop oldest compressed lines first if the section is over budget.
        while summary_lines and count_tokens("\n".join(summary_lines)) > summaries_budget:
            summary_lines.pop(0)
        memory_lines.extend(summary_lines)
        if state.get("last_failed_code"):
            memory_lines.append(
                f"Last failed code (truncated): {str(state['last_failed_code'])[:500]}"
            )
    else:
        memory_lines.append("\nNo previous turns executed yet. This is Turn 1.")

    memory_lines.append(
        f"\nFiles currently in workspace (STATE_DIR): {str(state_files)[:1000]}"
    )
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
        if "KeyError" in last_error:
            memory_lines.append(
                "[RECOVERY RULE] A dict key you accessed does not exist in the SDK return value. "
                "sdk.check_facets() returns keys 'coverage', 'covered', 'missing', 'facets' (no 'coverage_score' key). "
                "sdk.document_outline() returns a per-document LIST; headings are outline[i]['headings'] dicts with keys "
                "'title', 'level', 'page_number', 'chunk_id'. SearchHit objects use attributes (hit.score, hit.title, hit.content), not dict keys."
            )
        if "can't be used in 'await' expression" in last_error:
            memory_lines.append(
                "[RECOVERY RULE] One of the synchronous SDK helpers was awaited. "
                "sdk.document_outline(), sdk.list_document_summaries(), sdk.check_facets(), "
                "sdk.rank(), sdk.dedupe() and sdk.read_spill() are SYNCHRONOUS — call them "
                "without await. Only sdk.retrieve(), sdk.fanout(), sdk.embed(), "
                "sdk.llm.query_llm() and sdk.llm.extract_many() take await."
            )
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

    return _cap_text_to_tokens("\n".join(memory_lines), max_tokens)


# SDK primitives that are synchronous (plain ``def``) in both the local and
# runner SDKs. Models frequently ``await`` them anyway (every neighbouring
# retrieval call is async), which fails turn after turn with
# ``TypeError: object list can't be used in 'await' expression`` — observed
# live with ``sdk.document_outline()`` repeating the same error 3 turns.
_SYNC_SDK_METHODS = (
    "document_outline",
    "list_document_summaries",
    "check_facets",
    "rank",
    "dedupe",
    "cluster",
    "chunk",
    "parse_field",
    "join_result_fields",
    "flatten",
    "unique",
    "summarize",
    "infer_vendor",
    "official_vendor_advisory",
    "read_spill",
)
_SYNC_SDK_CALL_RE = re.compile(
    r"\bawait\s+(sdk\.(?:"
    + "|".join(_SYNC_SDK_METHODS)
    + r"|llm\.parse_jsonl)\s*\()"
)


def _strip_await_on_sync_sdk_calls(code: str) -> str:
    """Remove ``await`` before synchronous SDK calls (deterministic fix)."""
    return _SYNC_SDK_CALL_RE.sub(r"\1", code)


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


def _extract_retrieve_query(code: str) -> str | None:
    """Return the first string argument of an ``sdk.retrieve(...)`` call,
    or the base query of an ``sdk.fanout(...)`` call (positional or
    ``base_query=`` keyword). Model-written fanout otherwise bypasses the
    short-query normalization entirely (Phase 4 review P1)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in {"retrieve", "fanout"}:
            continue
        value = node.func.value
        while isinstance(value, ast.Attribute):
            value = value.value
        if not (isinstance(value, ast.Name) and value.id == "sdk"):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.strip():
                return arg.value.strip()
        for keyword in node.keywords:
            if keyword.arg == "base_query" and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str) and keyword.value.value.strip():
                return keyword.value.value.strip()
    return None


_IDENTIFIER_LIKE_QUERY = re.compile(
    r"(?:cve-\d{4}-\d+|https?://|\b[0-9a-f]{16,}\b|\b[\w]+-\d{2,}[\w-]*\b)",
    flags=re.I,
)


def _is_identifier_like_query(query: str) -> bool:
    """True for CVE/URL/hash-style queries a fanout would only dilute."""
    return bool(_IDENTIFIER_LIKE_QUERY.search(query or ""))


_VIETNAMESE_DIACRITICS = re.compile(
    "[àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]",
    flags=re.I,
)


def _is_short_or_nonenglish_query(query: str) -> bool:
    """True when a single retrieve on this query is too brittle to trust.

    Short queries (≤3 words) have almost no embedding signal, and
    Vietnamese queries against predominantly English corpora retrieve
    weakly with a single phrasing — both benefit from a bounded fanout.
    Context-resolved English queries of 4+ words (e.g. a follow-up rewrite
    from conversation history) are left untouched.
    """
    words = (query or "").split()
    if len(words) <= 3:
        return True
    return len(words) <= 8 and bool(_VIETNAMESE_DIACRITICS.search(query or ""))


def _fold_vietnamese(query: str) -> str:
    """Strip Vietnamese diacritics (and đ/Đ) for an ASCII-folded variant."""
    decomposed = unicodedata.normalize("NFD", query or "")
    folded = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return folded.replace("đ", "d").replace("Đ", "D")


def _short_query_variants(query: str) -> list[str]:
    """Generic expansion variants for a short, ambiguous retrieve query.

    Includes the diacritic-folded query first: embedding/BM25 retrieval
    over predominantly English corpora handles the folded form more
    reliably than the accented one (Phase 4 review P1).
    """
    variants: list[str] = []
    seen = {re.sub(r"\W+", " ", query).casefold().strip()}
    folded = _fold_vietnamese(query)
    candidates: list[str] = []
    if folded and folded != query:
        candidates.append(f"{folded} tutorial")
        candidates.append(f"{folded} examples")
    candidates.extend(
        template.format(query)
        for template in ("{} tutorial", "{} methods", "{} examples", "{} explained")
    )
    for candidate in candidates:
        key = re.sub(r"\W+", " ", candidate).casefold().strip()
        if key and key not in seen:
            seen.add(key)
            variants.append(candidate)
        if len(variants) >= 6:
            break
    return variants


def _build_safe_retrieval_recovery_code(
    directive: str,
    *,
    base_query: str | None = None,
    variants: list[str] | None = None,
) -> str:
    """Build a single bounded SDK fanout over substantive question facets."""
    if base_query is not None:
        query = base_query
        variants = list(variants or [])
    else:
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
    if not code or not re.search(r"sdk\.(?:retrieve|fanout|search\.web_many|search\.deep_search)\s*\(", code):
        return False
    if "document_outline" in code:
        # Outline-aware code (whole-document/count/list questions) must not
        # be flattened into the fanout template: the deterministic heading
        # scan is the point of the plan, and replacing it loses the outline.
        return False
    if re.search(
        r"(?:viết|tạo|chạy|sinh)\s+(?:mã|code|script)|"
        r"(?:write|generate|run)\s+(?:python\s+)?(?:code|script)",
        directive,
        flags=re.I,
    ):
        return False
    _, variants = _retrieval_query_parts(directive)
    if len(variants) >= 2:
        return True
    # Short/ambiguous single-query retrievals ("list in Python", 3 words)
    # split into no facets, so clause variants never reach the threshold
    # and one weak retrieve decides the run. Normalize those to a bounded
    # fanout over the model's own query — unless the query is a specific
    # identifier (CVE, URL, hash), which a fanout would only dilute.
    extracted = _extract_retrieve_query(code)
    return bool(
        extracted
        and _is_short_or_nonenglish_query(extracted)
        and not _is_identifier_like_query(extracted)
    )


def _same_script(first: str, second: str) -> bool:
    try:
        return ast.dump(ast.parse(first), include_attributes=False) == ast.dump(
            ast.parse(second),
            include_attributes=False,
        )
    except SyntaxError:
        return " ".join(first.split()) == " ".join(second.split())
