from __future__ import annotations

from typing import Any


_PIPELINE_STEPS = (
    ("Truy xuất", "Tìm các đoạn tài liệu liên quan cho từng hạng mục trong kế hoạch."),
    ("Đối chiếu", "Kiểm tra bằng chứng có thực sự hỗ trợ từng kết luận hay không."),
    ("Soạn câu trả lời", "Trả lời theo bằng chứng đã đối chiếu, kèm trích dẫn."),
)

_MAX_FACETS = 12


def _facet_texts(state: dict[str, Any]) -> list[str]:
    raw = state.get("facets")
    texts: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str) and item.strip():
                texts.append(item.strip())
            elif isinstance(item, dict):
                text = str(item.get("text") or "").strip()
                if text:
                    texts.append(text)
    if not texts:
        tracker = state.get("facet_tracker_state")
        if isinstance(tracker, dict) and isinstance(tracker.get("facets"), list):
            for item in tracker["facets"]:
                if isinstance(item, dict):
                    text = str(item.get("text") or "").strip()
                    if text:
                        texts.append(text)
    return texts[:_MAX_FACETS]


def build_plan_document(state: dict[str, Any], *, language: str = "vi") -> str:
    directive = str(state.get("directive") or "").strip()
    facets = _facet_texts(state)
    if language == "en":
        title = "Execution plan"
        goal_label = "**Goal:**"
        facets_label = "**Research aspects:**"
        no_facets = "- (the planner did not split this question into aspects)"
        steps_label = "**Steps to run:**"
    else:
        title = "Kế hoạch thực thi"
        goal_label = "**Mục tiêu:**"
        facets_label = "**Các hạng mục cần tra cứu:**"
        no_facets = "- (bộ lập kế hoạch không tách được câu hỏi thành hạng mục)"
        steps_label = "**Các bước sẽ chạy:**"

    lines: list[str] = [f"### {title}", ""]
    if directive:
        lines.extend([f"{goal_label} {directive}", ""])
    lines.append(facets_label)
    lines.extend([f"- {text}" for text in facets] or [no_facets])
    lines.extend(["", steps_label])
    for index, (name, detail) in enumerate(_PIPELINE_STEPS, start=1):
        lines.append(f"{index}. **{name}** — {detail}")
    return "\n".join(lines)


__all__ = ["build_plan_document"]
