"""Conservative routing for single fact questions that do not need an agent plan."""

from __future__ import annotations

import re

_COMPLEXITY_CUES = re.compile(
    r"\b(compare|comparison|analy[sz]e|evaluate|explain in detail|step by step|"
    r"summari[sz]e|write|create|generate|implement|debug|plan|pros and cons)\b|"
    r"(so sánh|đối chiếu|phân tích|đánh giá|chi tiết|từng bước|tóm tắt|viết|tạo|lập trình|"
    r"sửa lỗi|ưu và nhược điểm|nhiều khía cạnh)",
    re.IGNORECASE,
)
_DOCUMENT_CUES = re.compile(
    r"\b(according to|based on|in the (document|pdf|file|book)|from the (document|pdf|file))\b|"
    r"(theo|dựa trên|trong|từ)\s+(tài liệu|pdf|file|sách)|"
    r"trong\s+[^?\n]{1,120}\.(?:pdf|docx?|txt)\b",
    re.IGNORECASE,
)
_SINGLE_FACT_CUES = re.compile(
    r"\b(what is|what are|what does|which|when|where|who|how many|how much|define)\b|"
    r"(là gì|là những gì|cái nào|điều gì|nào\??|bao nhiêu|khi nào|ở đâu|ai\??|"
    r"dùng gì|sử dụng gì|có .{1,80} không\??)",
    re.IGNORECASE,
)
_MULTI_PART_CUES = re.compile(
    r"\b(?:lần lượt|từng\s+(?:ý|phần|câu hỏi|mục)|mỗi\s+(?:ý|phần|mục)|"
    r"các\s+(?:câu hỏi|mục)\s+sau|answer\s+each|each\s+of\s+the\s+following|"
    r"for\s+each\s+(?:point|part|item)|in\s+order|respectively)\b|"
    r"(?:^|\s)(?:\([a-z0-9]{1,2}\)|\d{1,2}[.)])(?=\s|$)",
    re.IGNORECASE | re.MULTILINE,
)


def should_use_simple_rag(question: str, history: list[dict] | None = None) -> bool:
    """Route only short, self-contained, document-grounded factual questions."""
    text = " ".join((question or "").split())
    if not text or len(text) > 320 or _COMPLEXITY_CUES.search(text):
        return False
    # Keep explicit multi-part requests on SaC: they need facet planning,
    # parallel retrieval, and per-claim evidence validation.
    if _MULTI_PART_CUES.search(text) or text.count(";") >= 2:
        return False
    if history:
        # Follow-ups may rely on prior context and keep the full agent path.
        return False
    if text.count("?") > 1 or text.count("？") > 1:
        return False
    return bool(_DOCUMENT_CUES.search(text) and _SINGLE_FACT_CUES.search(text))
