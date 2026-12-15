"""FacetTracker: per-facet coverage / draft / verdict state for one run (T3)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class FacetState:
    text: str
    index: int = 0
    covered: bool = False
    evidence_indexes: list[int] = field(default_factory=list)
    draft: str | None = None
    verdict: str | None = None  # supported | unsupported | missing_evidence
    verdict_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "index": self.index,
            "covered": self.covered,
            "evidence_indexes": list(self.evidence_indexes),
            "draft": self.draft,
            "verdict": self.verdict,
            "verdict_reason": self.verdict_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FacetState":
        return cls(
            text=str(data.get("text") or ""),
            index=int(data.get("index", 0) or 0),
            covered=bool(data.get("covered")),
            evidence_indexes=[int(i) for i in (data.get("evidence_indexes") or [])],
            draft=data.get("draft"),
            verdict=data.get("verdict"),
            verdict_reason=str(data.get("verdict_reason") or ""),
        )


_TODO_STATUSES = {"pending", "in_progress", "completed"}


def _normalize_todos(raw: Any) -> list[dict[str, str]]:
    """Normalize todo rows to ``{"content": str, "status": str}`` dicts.

    Unknown statuses fall back to ``pending`` and non-dict / empty-content
    rows are dropped, so legacy or hand-built states restore cleanly.
    """
    if not isinstance(raw, list):
        return []
    todos: list[dict[str, str]] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        content = str(row.get("content") or "")
        if not content.strip():
            continue
        status = str(row.get("status") or "pending")
        if status not in _TODO_STATUSES:
            status = "pending"
        todos.append({"content": content, "status": status})
    return todos


class FacetTracker:
    """Ordered facet list with coverage, drafts and verdicts per facet."""

    def __init__(
        self,
        facets: list[str] | None = None,
        todos: list[dict[str, str]] | None = None,
    ) -> None:
        self.facets: list[FacetState] = [
            FacetState(text=str(f), index=i) for i, f in enumerate(facets or [])
        ]
        self.todos: list[dict[str, str]] = _normalize_todos(todos)

    def set_todos(self, items: Any) -> list[dict[str, str]]:
        """Replace the whole todo list (``todo.write`` semantics)."""
        self.todos = _normalize_todos(items)
        return list(self.todos)

    @classmethod
    def single(cls, directive: str) -> "FacetTracker":
        """Fallback tracker: exactly one facet embracing the whole directive."""
        return cls([str(directive or "")])

    def facet_texts(self) -> list[str]:
        return [f.text for f in self.facets]

    def update_coverage(self, check_result: dict[str, Any]) -> None:
        """Apply a ``check_facets`` result by facet text."""
        by_text = {row.get("facet"): row for row in (check_result.get("facets") or [])}
        for facet in self.facets:
            row = by_text.get(facet.text)
            if row is None:
                continue
            facet.covered = bool(row.get("covered"))
            facet.evidence_indexes = [int(i) for i in (row.get("hit_ids") or []) if str(i).lstrip("-").isdigit()]

    def set_draft(self, index: int, draft: str, verdict: str | None = None, reason: str = "") -> None:
        if 0 <= index < len(self.facets):
            self.facets[index].draft = draft
            if verdict is not None:
                self.facets[index].verdict = verdict
            if reason:
                self.facets[index].verdict_reason = reason

    def missing_facets(self) -> list[FacetState]:
        return [f for f in self.facets if not f.covered]

    @property
    def coverage(self) -> float:
        if not self.facets:
            return 1.0
        return sum(1 for f in self.facets if f.covered) / len(self.facets)

    def to_state(self) -> dict[str, Any]:
        return {
            "facets": [f.to_dict() for f in self.facets],
            "coverage": self.coverage,
            "todos": [dict(t) for t in self.todos],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any] | None) -> "FacetTracker":
        tracker = cls()
        if state and isinstance(state.get("facets"), list):
            tracker.facets = [
                FacetState.from_dict(row) for row in state["facets"] if isinstance(row, dict)
            ]
        if state:
            # Missing key (pre-todos states) restores as an empty list.
            tracker.todos = _normalize_todos(state.get("todos"))
        return tracker


__all__ = ["FacetState", "FacetTracker"]
