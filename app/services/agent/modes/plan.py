from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any

logger = logging.getLogger(__name__)


_PIPELINE_STEPS = (
    ("Truy xuất", "Tìm các đoạn tài liệu liên quan cho từng hạng mục trong kế hoạch."),
    ("Đối chiếu", "Kiểm tra bằng chứng có thực sự hỗ trợ từng kết luận hay không."),
    ("Soạn câu trả lời", "Trả lời theo bằng chứng đã đối chiếu, kèm trích dẫn."),
)

_MAX_FACETS = 12

_NOTE_MARKERS = (
    "[Người dùng góp ý",
    "[User revision request:",
    "[Bản kế hoạch hiện tại:",
    "[Current plan:",
)


def _is_note_text(text: str) -> bool:
    stripped = text.lstrip()
    return any(stripped.startswith(marker) for marker in _NOTE_MARKERS)


_VERSION_SUFFIX_RE = re.compile(r"\s+v\d+\s*$", re.IGNORECASE)


def strip_plan_version(title: str) -> str:
    return _VERSION_SUFFIX_RE.sub("", str(title or "").strip()).strip()


def slugify_plan_title(title: str) -> str:
    text = unicodedata.normalize("NFKD", str(title or ""))
    ascii_text = "".join(ch for ch in text if not unicodedata.combining(ch))
    ascii_text = ascii_text.replace("đ", "d").replace("Đ", "D")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_text).strip("-").lower()
    slug = re.sub(r"-{2,}", "-", slug)[:60].strip("-")
    return slug or "plan"


def _truncate_words(text: str, max_words: int) -> str:
    return " ".join(str(text or "").split()[:max_words])


def fallback_plan_base_title(goal: str, language: str = "vi") -> str:
    cleaned = " ".join(str(goal or "").split()).strip().rstrip(".")
    is_en = str(language or "").lower().startswith("en")
    lowered = cleaned.lower()
    if is_en:
        for prefix in (
            "create a plan to",
            "make a plan to",
            "create a plan for",
            "make a plan for",
            "build a plan for",
            "plan for",
            "plan to",
        ):
            if lowered.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
                break
        if cleaned.lower().startswith("plan "):
            title = _truncate_words(cleaned, 8)
            return title[:1].upper() + title[1:] if title else "Execution plan"
        body = _truncate_words(cleaned, 6)
        return f"Plan {body}" if body else "Execution plan"
    for prefix in (
        "hãy lập kế hoạch",
        "lập kế hoạch",
        "hãy tạo kế hoạch",
        "tạo kế hoạch",
        "lên kế hoạch",
        "xây dựng kế hoạch",
    ):
        if lowered.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
            break
    if cleaned.lower().startswith("kế hoạch"):
        title = _truncate_words(cleaned, 8)
        return title[:1].upper() + title[1:] if title else "Kế hoạch thực thi"
    body = _truncate_words(cleaned, 6)
    return f"Kế hoạch {body}" if body else "Kế hoạch thực thi"


def clean_plan_base_title(raw: Any, language: str = "vi") -> str:
    is_en = str(language or "").lower().startswith("en")
    line = next(
        (part.strip() for part in str(raw or "").splitlines() if part.strip()),
        "",
    )
    line = line.strip().strip("#").strip().strip("\"'“”‘’`").strip()
    line = re.sub(r"^\d+[.)]\s*", "", line)
    line = strip_plan_version(line).rstrip(".").strip()
    line = " ".join(line.split())
    if not line:
        return ""
    if len(line.split()) > 10:
        line = " ".join(line.split()[:10])
    if len(line) > 80:
        line = line[:80].rsplit(" ", 1)[0].strip()
    lowered = line.lower()
    if is_en:
        if not lowered.startswith("plan "):
            line = f"Plan {line}"
    elif not lowered.startswith("kế hoạch"):
        line = f"Kế hoạch {line}"
    return line[:1].upper() + line[1:] if line else line


async def generate_plan_base_title(
    goal: str,
    facets: Any,
    language: str,
    config: Any,
) -> tuple[str, dict[str, Any] | None]:
    fallback = fallback_plan_base_title(goal, language)
    try:
        import asyncio
        import time

        from langchain_core.messages import HumanMessage, SystemMessage

        from app.services.agent.prompts import load_prompt
        from app.services.llm.gateway import prepare_gateway_call

        aspects = ", ".join(str(item) for item in (facets or [])) or "(none)"
        gateway, prepared = prepare_gateway_call(config, caller="agent.plan_title")
        started_at = time.monotonic()
        result = await asyncio.wait_for(
            gateway.complete(
                prepared,
                [
                    SystemMessage(content=load_prompt("plan_title_system.txt")),
                    HumanMessage(
                        content=f"Goal: {goal}\nAspects: {aspects}\nLanguage: {language}"
                    ),
                ],
                temperature=0.2,
                max_tokens=48,
            ),
            timeout=10.0,
        )
        cleaned = clean_plan_base_title(getattr(result, "content", "") or "", language)
        telemetry = {
            "caller": "agent.plan_title",
            "requested_provider": getattr(prepared, "provider", None) or getattr(result, "provider", None),
            "requested_model": getattr(prepared, "model", None) or getattr(result, "model", None),
            "duration_ms": int((time.monotonic() - started_at) * 1000),
        }
        return cleaned or fallback, telemetry if cleaned else None
    except Exception:
        logger.warning("Plan title LLM failed; using fallback title", exc_info=True)
        return fallback, None


def build_session_plan_context(doc: Any) -> str:
    if not isinstance(doc, dict) or not str(doc.get("content") or "").strip():
        return ""
    content = str(doc.get("content") or "")
    if len(content) > 8000:
        content = content[:8000] + "\n[...truncated]"
    status = str(doc.get("status") or "draft")
    guidance = (
        "approved; executing it is allowed when the user asks."
        if status == "approved"
        else "draft, not yet approved; discuss and evaluate only, do not execute."
    )
    guidance += (
        " The plan text below is included inline in this context; it is not a "
        "project document or a file attachment. Do not call document tools to "
        "read it; discuss and evaluate it directly from this text."
    )
    return (
        f"Title: {doc.get('title') or 'Plan'} (revision {doc.get('revision')}, status: {status})\n"
        f"Goal: {doc.get('goal') or ''}\n"
        f"Guidance: {guidance}\n"
        f"Plan document:\n{content}"
    )


def _goal_text(state: dict[str, Any]) -> str:
    planned_goal = str(state.get("plan_goal") or "").strip()
    if planned_goal:
        return planned_goal
    directive = str(state.get("directive") or "").strip()
    cut = len(directive)
    for marker in _NOTE_MARKERS:
        index = directive.find(marker)
        if index != -1:
            cut = min(cut, index)
    return directive[:cut].strip()


_PIPELINE_STEP_MARKERS = (
    "Truy xuất",
    "Đối chiếu",
    "Soạn câu trả lời",
    "Retrieve",
    "Cross-check",
    "Cross check",
    "Compose",
)


def _clean_facet_text(raw: Any) -> str | None:
    text = str(raw or "").strip()
    text = re.sub(r"^\d+[.)]\s*", "", text).strip()
    text = text.strip("*").strip()
    if text.endswith("]"):
        text = text[:-1].strip()
    if not text or _is_note_text(text):
        return None
    if any(text.startswith(marker) for marker in _PIPELINE_STEP_MARKERS):
        return None
    return text


def _facet_texts(state: dict[str, Any]) -> list[str]:
    raw = state.get("facets")
    texts: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            value = item if isinstance(item, str) else item.get("text") if isinstance(item, dict) else None
            cleaned = _clean_facet_text(value)
            if cleaned:
                texts.append(cleaned)
    if not texts:
        tracker = state.get("facet_tracker_state")
        if isinstance(tracker, dict) and isinstance(tracker.get("facets"), list):
            for item in tracker["facets"]:
                if isinstance(item, dict):
                    cleaned = _clean_facet_text(item.get("text"))
                    if cleaned:
                        texts.append(cleaned)
    return texts[:_MAX_FACETS]


def resolve_plan_facets(state: dict[str, Any], existing_doc: Any) -> list[str]:
    facets = _facet_texts(state)
    if facets:
        return facets
    if isinstance(existing_doc, dict):
        raw_existing = existing_doc.get("facets")
        if isinstance(raw_existing, list):
            fallback: list[str] = []
            for item in raw_existing:
                cleaned = _clean_facet_text(item)
                if cleaned:
                    fallback.append(cleaned)
            return fallback[:_MAX_FACETS]
    return []


def build_plan_document(state: dict[str, Any], *, language: str = "vi") -> str:
    directive = _goal_text(state)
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

    planned_title = str(state.get("plan_title") or "").strip()
    if planned_title:
        title = planned_title

    lines: list[str] = [f"### {title}", ""]
    if directive:
        lines.extend([f"{goal_label} {directive}", ""])
    lines.append(facets_label)
    lines.extend([f"- {text}" for text in facets] or [no_facets])
    lines.extend(["", steps_label])
    for index, (name, detail) in enumerate(_PIPELINE_STEPS, start=1):
        lines.append(f"{index}. **{name}** — {detail}")
    return "\n".join(lines)


def build_plan_chat_brief(
    state: dict[str, Any],
    plan_title: str,
    filename: str,
    *,
    language: str = "vi",
) -> str:
    goal = _goal_text(state)
    facets = _facet_texts(state)[:4]
    is_en = str(language or "").lower().startswith("en")
    lines: list[str] = [f"### {plan_title}", ""]
    if goal:
        lines.append(goal)
        lines.append("")
    if facets:
        label = "Main aspects:" if is_en else "Các hạng mục chính:"
        lines.append(f"**{label}** " + "; ".join(facets) + ".")
        lines.append("")
    if is_en:
        lines.append(
            f"The full plan is ready in **{filename}**. "
            "Send feedback here to revise it, or approve the plan card to execute it."
        )
    else:
        lines.append(
            f"Kế hoạch chi tiết đã được tạo trong **{filename}**. "
            "Hãy nhắn góp ý tại đây để sửa kế hoạch, hoặc bấm Duyệt trên thẻ kế hoạch để thực thi."
        )
    return "\n".join(lines)


PLAN_EVENT_TYPES = (
    "plan.presented",
    "plan.approved",
    "plan.mode_changed",
    "plan.execution_started",
)


def _ordered_plan_events(events: Any) -> list[tuple[str, dict[str, Any], Any]]:
    decoded: list[tuple[int, str, dict[str, Any], Any]] = []
    for position, event in enumerate(events or []):
        if isinstance(event, dict):
            event_type = str(event.get("event_type") or "")
            payload = event.get("payload") or {}
            seq = event.get("seq")
        else:
            event_type = str(getattr(event, "event_type", "") or "")
            payload = getattr(event, "payload", None) or {}
            seq = getattr(event, "seq", None)
        if not isinstance(payload, dict):
            payload = {}
        sort_seq = seq if isinstance(seq, (int, float)) and not isinstance(seq, bool) else float("inf")
        decoded.append((position, event_type, payload, sort_seq))
    decoded.sort(key=lambda item: (item[3], item[0]))
    return [(event_type, payload, sort_seq) for _pos, event_type, payload, sort_seq in decoded]


def _plan_revision_of(doc: Any) -> int:
    if not isinstance(doc, dict):
        return 0
    try:
        return int(doc.get("revision") or 0)
    except (TypeError, ValueError):
        return 0


def _plan_payload_revision(payload: dict[str, Any]) -> int | None:
    try:
        value = int(payload.get("revision"))
    except (TypeError, ValueError):
        return None
    return value


def fold_plan_events(events: Any) -> dict[str, Any]:
    state: dict[str, Any] = {"doc": None, "active": False, "pending_execution": False}
    history: list[dict[str, Any]] = []
    for event_type, payload, _seq in _ordered_plan_events(events):
        if event_type == "plan.presented":
            content = payload.get("content")
            if not isinstance(content, str) or not content:
                continue
            revision = _plan_payload_revision(payload)
            current = state["doc"]
            current_revision = _plan_revision_of(current)
            if current is not None and revision is not None and revision < current_revision:
                continue
            if (
                current is not None
                and revision is not None
                and revision > current_revision
                and current.get("content")
            ):
                prior_entry = {
                    "revision": current.get("revision"),
                    "title": current.get("title"),
                    "title_base": current.get("title_base"),
                    "filename": current.get("filename"),
                    "goal": current.get("goal"),
                    "content": current.get("content"),
                    "status": current.get("status"),
                    "updated_at": current.get("updated_at"),
                }
                if not any(item.get("revision") == prior_entry["revision"] for item in history):
                    history.append(prior_entry)
                history = history[-20:]
            payload_facets = payload.get("facets")
            if isinstance(payload_facets, list):
                facets = [f for f in payload_facets if isinstance(f, str) and f.strip()]
            elif current is not None and revision is not None and revision == current_revision:
                facets = current.get("facets") if isinstance(current.get("facets"), list) else []
            else:
                facets = []
            title = str(payload.get("title") or "")
            state["doc"] = {
                "revision": revision if revision is not None else current_revision,
                "title": title,
                "title_base": str(payload.get("title_base") or strip_plan_version(title)),
                "filename": str(payload.get("filename") or ""),
                "goal": str(payload.get("goal") or ""),
                "content": content,
                "status": "draft",
                "run_id": payload.get("run_id"),
                "facets": facets,
                "history": list(history),
            }
            state["active"] = True
            state["pending_execution"] = False
        elif event_type == "plan.approved":
            revision = _plan_payload_revision(payload)
            current = state["doc"]
            if (
                current is not None
                and revision is not None
                and revision < _plan_revision_of(current)
            ):
                continue
            if current is None:
                state["doc"] = {
                    "revision": revision if revision is not None else 0,
                    "title": str(payload.get("title") or ""),
                    "title_base": strip_plan_version(str(payload.get("title") or "")),
                    "filename": str(payload.get("filename") or ""),
                    "goal": str(payload.get("goal") or ""),
                    "content": "",
                    "status": "approved",
                    "run_id": payload.get("run_id"),
                    "facets": [],
                    "history": list(history),
                }
            else:
                state["doc"] = {**current, "status": "approved"}
            state["active"] = False
            state["pending_execution"] = True
        elif event_type == "plan.mode_changed":
            if "active" in payload:
                state["active"] = bool(payload.get("active"))
        elif event_type == "plan.execution_started":
            state["pending_execution"] = False
    return state


def reconcile_plan_state(metadata_state: Any, events: Any) -> dict[str, Any]:
    meta = metadata_state if isinstance(metadata_state, dict) else {}
    meta_doc = meta.get("doc") if isinstance(meta.get("doc"), dict) else None
    folded = fold_plan_events(events)
    fold_doc = folded.get("doc") if isinstance(folded.get("doc"), dict) else None
    meta_revision = _plan_revision_of(meta_doc)
    fold_revision = _plan_revision_of(fold_doc)
    if fold_doc is not None and fold_doc.get("content") and fold_revision > meta_revision:
        return {
            "doc": fold_doc,
            "active": bool(folded.get("active")),
            "pending_execution": bool(folded.get("pending_execution")),
        }
    if meta_revision > fold_revision:
        return {
            "doc": meta_doc,
            "active": bool(meta.get("active")),
            "pending_execution": bool(meta.get("pending_execution")),
        }
    if meta_doc is None and fold_doc is not None and fold_doc.get("content"):
        return {
            "doc": fold_doc,
            "active": bool(folded.get("active")),
            "pending_execution": bool(folded.get("pending_execution")),
        }
    result: dict[str, Any] = {
        "doc": meta_doc,
        "active": bool(meta.get("active")),
        "pending_execution": bool(meta.get("pending_execution")),
    }
    for event_type, payload, _seq in _ordered_plan_events(events):
        revision = _plan_payload_revision(payload)
        if revision is not None and revision != meta_revision:
            continue
        if event_type == "plan.approved":
            if isinstance(result.get("doc"), dict):
                result["doc"] = {**result["doc"], "status": "approved"}
            result["active"] = False
            result["pending_execution"] = True
        elif event_type == "plan.execution_started":
            result["pending_execution"] = False
        elif event_type == "plan.mode_changed" and "active" in payload:
            result["active"] = bool(payload.get("active"))
    return result


__all__ = [
    "PLAN_EVENT_TYPES",
    "build_plan_chat_brief",
    "build_session_plan_context",
    "build_plan_document",
    "clean_plan_base_title",
    "fallback_plan_base_title",
    "fold_plan_events",
    "generate_plan_base_title",
    "reconcile_plan_state",
    "resolve_plan_facets",
    "slugify_plan_title",
    "strip_plan_version",
]
