"""Pending user interactions for a running turn (plan review / ask_user).

A turn that needs the user pauses *in place*: the SSE connection stays
open, the run keeps its state, and the answer arrives on a separate HTTP
call that resolves the pending interaction. Nothing is re-run and no new
message is created - the same turn continues where it stopped.

The broker keeps the pending interaction reachable from both sides:

- Redis holds the request and the answer, so the answering request may
  land on another worker than the running turn (the waiting turn polls
  Redis for the answer key);
- an in-process ``asyncio.Event`` is the fast path (same worker: the
  answer wakes the waiter immediately, no polling latency).

Redis is optional: without it the broker degrades to the in-process path,
which only works when the answer hits the same worker. That limitation is
deliberate and documented - the durable "resume after restart" path is a
separate slice (it needs a checkpoint table, see
``docs/plans/SPEED_ACCURACY_PLAN.md`` Lát J).

Reference patterns (read before changing):
- DeepTutor ``deeptutor/tools/ask_user.py``: the tool packages the
  questions and the pipeline interprets the result as "pause this same
  turn until the user answers".
- deepseek-harness ``packages/interaction/user-questions``: the question
  call waits with a timeout and resolves with a settled answer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from app.services.core.redis_service import redis_cache_service

logger = logging.getLogger(__name__)

#: Redis key prefixes (namespaced per interaction id).
_REQUEST_KEY = "ragflash:interaction:{interaction_id}:request"
_ANSWER_KEY = "ragflash:interaction:{interaction_id}:answer"

#: How often the waiting turn checks Redis for an answer written by
#: another worker. Small enough to feel instant, large enough to not
#: hammer Redis on a long wait.
_POLL_INTERVAL_S = 0.2

#: Upper bound of per-run answered-question records kept for duplicate
#: detection (oldest run evicted first; a run only needs its record while
#: it is still alive, which is minutes, not the process lifetime).
_MAX_ANSWERED_RUNS = 512


def _normalize_question(question: str) -> str:
    """Canonical form for duplicate detection: case/whitespace-insensitive."""
    return " ".join(str(question or "").strip().lower().split())


def _normalize_questions(questions: Any) -> tuple[dict[str, Any], ...]:
    """Canonical question batch: each item ``{question, options, context}``.

    Mirrors the harness/DeepTutor batch shape (several questions asked in
    one pause, answered together). Items may be dicts or plain strings.
    """
    normalized: list[dict[str, Any]] = []
    for item in questions or ():
        if isinstance(item, dict):
            text = str(item.get("question") or "").strip()
            options = _normalize_options(item.get("options"))
            context = str(item.get("context") or "").strip()
        else:
            text = str(item or "").strip()
            options = ()
            context = ""
        if text:
            normalized.append(
                {"question": text, "options": options, "context": context}
            )
    return tuple(normalized)


def _normalize_options(options: Any) -> tuple[dict[str, str], ...]:
    """Canonical option shape: ``{"label": ..., "description": ...}``.

    Mirrors the harness ``AskUserQuestionOption`` (and DeepTutor's v3 card):
    a suggestion is a label plus optional context the UI shows under it.
    Plain strings (older callers, the plan gate's approve/reject) become
    label-only options.
    """
    normalized: list[dict[str, str]] = []
    for item in options or ():
        if isinstance(item, dict):
            label = str(item.get("label") or "").strip()
            description = str(item.get("description") or "").strip()
        else:
            label = str(item or "").strip()
            description = ""
        if label:
            normalized.append({"label": label, "description": description})
    return tuple(normalized)


class InteractionKind:
    """Kinds of pending interaction the broker can carry."""

    PLAN_REVIEW = "plan_review"
    QUESTION = "question"
    SANDBOX_APPROVAL = "sandbox_approval"


@dataclass(frozen=True)
class InteractionRequest:
    """One pending question addressed to the user."""

    id: str
    kind: str
    run_id: str
    session_id: str
    user_id: str
    question: str
    options: tuple[dict[str, str], ...] = ()
    plan_content: str = ""
    #: Full question batch (single-question asks normalize to one entry).
    questions: tuple[dict[str, Any], ...] = ()
    #: Epoch seconds when the wait expires (0 = unknown); drives the
    #: client's countdown, mirroring the harness timed-ask surface.
    expires_at: float = 0.0
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        # Frozen dataclass: normalize via object.__setattr__ so every
        # construction path (create/from_dict/direct) shares one shape.
        object.__setattr__(self, "options", _normalize_options(self.options))
        questions = _normalize_questions(self.questions)
        if not questions and self.question:
            questions = (
                {
                    "question": self.question,
                    "options": self.options,
                    "context": self.plan_content if self.kind == InteractionKind.QUESTION else "",
                },
            )
        object.__setattr__(self, "questions", questions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "question": self.question,
            "options": list(self.options),
            "plan_content": self.plan_content,
            "questions": [
                {
                    "question": item["question"],
                    "options": list(item["options"]),
                    "context": item["context"],
                }
                for item in self.questions
            ],
            "expires_at": self.expires_at,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InteractionRequest":
        return cls(
            id=str(data.get("id") or ""),
            kind=str(data.get("kind") or InteractionKind.QUESTION),
            run_id=str(data.get("run_id") or ""),
            session_id=str(data.get("session_id") or ""),
            user_id=str(data.get("user_id") or ""),
            question=str(data.get("question") or ""),
            options=_normalize_options(data.get("options")),
            plan_content=str(data.get("plan_content") or ""),
            questions=_normalize_questions(data.get("questions")),
            expires_at=float(data.get("expires_at") or 0.0),
            created_at=float(data.get("created_at") or 0.0),
        )


@dataclass(frozen=True)
class InteractionAnswer:
    """The user's answer to one pending interaction."""

    answer: str = ""
    decision: str | None = None
    answered_by: str | None = None
    answered_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "decision": self.decision,
            "answered_by": self.answered_by,
            "answered_at": self.answered_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InteractionAnswer":
        return cls(
            answer=str(data.get("answer") or ""),
            decision=data.get("decision"),
            answered_by=data.get("answered_by"),
            answered_at=float(data.get("answered_at") or 0.0),
        )


@dataclass
class _Pending:
    """In-process state of one pending interaction."""

    request: InteractionRequest
    answered: asyncio.Event = field(default_factory=asyncio.Event)
    answer: InteractionAnswer | None = None


class InteractionBroker:
    """Registry of pending interactions with a Redis-backed answer handoff.

    No ``@service_boundary`` by design: in-process plumbing whose owning
    boundaries are the agent runtime (which pauses) and the chat
    controller (which answers), mirroring ``StreamRegistry``.
    """

    def __init__(self) -> None:
        self._pending: dict[str, _Pending] = {}
        # run_id -> {normalized question: answer}. A model that re-asks the
        # exact question it already got answered must not reopen the panel
        # (observed live: gpt-4o-mini re-asked the same question turn after
        # turn, trapping the user in an answer loop).
        self._answered_questions: dict[str, dict[str, str]] = {}

    # -- duplicate-question guard -------------------------------------------
    def find_answered_question(self, run_id: str, question: str) -> str | None:
        """The earlier answer when this run already asked ``question``."""
        per_run = self._answered_questions.get(str(run_id or ""))
        if not per_run:
            return None
        return per_run.get(_normalize_question(question))

    def last_answered_question(self, run_id: str) -> tuple[str, str] | None:
        """Most recent ``(normalized question, answer)`` of this run.

        The live loop showed models re-ask with *reworded* text, so exact
        matching alone does not stop the loop. Production policy therefore
        allows at most one answered question per run: a second ask (any
        wording) returns the first answer instead of reopening the panel.
        """
        per_run = self._answered_questions.get(str(run_id or ""))
        if not per_run:
            return None
        question, answer = next(reversed(per_run.items()))
        return question, answer

    def record_answered_question(self, run_id: str, question: str, answer: str) -> None:
        """Remember one answered question for duplicate detection."""
        run_key = str(run_id or "")
        normalized = _normalize_question(question)
        if not run_key or not normalized:
            return
        per_run = self._answered_questions.get(run_key)
        if per_run is None:
            if len(self._answered_questions) >= _MAX_ANSWERED_RUNS:
                self._answered_questions.pop(next(iter(self._answered_questions)), None)
            per_run = {}
            self._answered_questions[run_key] = per_run
        per_run[normalized] = str(answer or "")

    # -- creation ------------------------------------------------------------
    def create(
        self,
        *,
        kind: str,
        run_id: str,
        session_id: str,
        user_id: str,
        question: str = "",
        options: Any = (),
        plan_content: str = "",
        questions: Any = (),
        ttl_s: int = 900,
    ) -> InteractionRequest:
        normalized_questions = _normalize_questions(questions)
        if not normalized_questions and question:
            normalized_questions = (
                {
                    "question": question,
                    "options": _normalize_options(options),
                    "context": plan_content if kind == InteractionKind.QUESTION else "",
                },
            )
        first = normalized_questions[0] if normalized_questions else None
        request = InteractionRequest(
            id=uuid.uuid4().hex,
            kind=kind,
            run_id=str(run_id),
            session_id=str(session_id),
            user_id=str(user_id),
            question=question or (first["question"] if first else ""),
            options=options if options else (first["options"] if first else ()),
            plan_content=plan_content,
            questions=normalized_questions,
            expires_at=time.time() + max(1, int(ttl_s)),
        )
        self._pending[request.id] = _Pending(request=request)
        # Redis rejects a zero TTL; the wait itself keeps its own timeout.
        self._write_request(request, max(1, int(ttl_s)))
        logger.info(
            "Interaction opened kind=%s interaction_id=%s run_id=%s",
            kind,
            request.id,
            request.run_id,
        )
        return request

    def _write_request(self, request: InteractionRequest, ttl_s: int) -> None:
        redis = redis_cache_service.redis
        if redis is None:
            return
        try:
            redis.setex(
                _REQUEST_KEY.format(interaction_id=request.id),
                ttl_s,
                json.dumps(request.to_dict(), ensure_ascii=False),
            )
        except Exception:
            logger.warning(
                "Could not publish interaction request to Redis interaction_id=%s",
                request.id,
                exc_info=True,
            )

    # -- reading -------------------------------------------------------------
    def get(self, interaction_id: str) -> InteractionRequest | None:
        """The pending request, from memory or from Redis (other worker)."""
        pending = self._pending.get(interaction_id)
        if pending is not None:
            return pending.request
        raw = self._read_redis(_REQUEST_KEY.format(interaction_id=interaction_id))
        if not raw:
            return None
        try:
            return InteractionRequest.from_dict(json.loads(raw))
        except (TypeError, ValueError):
            logger.warning(
                "Malformed interaction request in Redis interaction_id=%s",
                interaction_id,
            )
            return None

    def _read_redis(self, key: str) -> str | None:
        redis = redis_cache_service.redis
        if redis is None:
            return None
        try:
            return redis.get(key)
        except Exception:
            logger.warning("Could not read interaction key %s", key, exc_info=True)
            return None

    # -- answering -----------------------------------------------------------
    def answer(
        self,
        interaction_id: str,
        answer: InteractionAnswer,
    ) -> bool:
        """Deliver an answer to the waiting turn.

        The first answer wins: a second submit for the same interaction is
        rejected so a double click cannot change the outcome of a run.
        """
        pending = self._pending.get(interaction_id)
        if pending is not None:
            if pending.answer is not None:
                return False
            pending.answer = answer
            pending.answered.set()
            if pending.request.kind == InteractionKind.QUESTION:
                self.record_answered_question(
                    pending.request.run_id, pending.request.question, answer.answer
                )
        # Redis is written first: a waiter in another worker polls this key.
        redis = redis_cache_service.redis
        if redis is not None:
            try:
                stored = redis.set(
                    _ANSWER_KEY.format(interaction_id=interaction_id),
                    json.dumps(answer.to_dict(), ensure_ascii=False),
                    ex=900,
                    nx=True,
                )
                if not stored and pending is None:
                    # Another worker already settled this interaction.
                    return False
            except Exception:
                logger.warning(
                    "Could not publish interaction answer to Redis interaction_id=%s",
                    interaction_id,
                    exc_info=True,
                )
        logger.info(
            "Interaction answered interaction_id=%s decision=%s",
            interaction_id,
            answer.decision,
        )
        return True

    # -- waiting -------------------------------------------------------------
    async def wait(
        self,
        request: InteractionRequest,
        timeout_s: float,
        is_cancelled: Any = None,
    ) -> InteractionAnswer | None:
        """Wait for the answer; ``None`` when the wait times out.

        ``is_cancelled`` (optional) is the turn's cancellation probe: a
        user stop / client disconnect / budget trip ends the wait early
        instead of holding a dead turn open until the timeout.
        """
        pending = self._pending.get(request.id)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            if is_cancelled is not None:
                try:
                    if is_cancelled():
                        return None
                except Exception:
                    logger.debug("is_cancelled probe failed", exc_info=True)
            if pending is not None and pending.answer is not None:
                return pending.answer
            remote = self._read_redis(_ANSWER_KEY.format(interaction_id=request.id))
            if remote:
                try:
                    answer = InteractionAnswer.from_dict(json.loads(remote))
                except (TypeError, ValueError):
                    answer = None
                if answer is not None:
                    if pending is not None and pending.answer is None:
                        pending.answer = answer
                        pending.answered.set()
                    return answer
            if time.monotonic() >= deadline:
                return None
            if pending is not None:
                try:
                    await asyncio.wait_for(
                        pending.answered.wait(), timeout=_POLL_INTERVAL_S
                    )
                    return pending.answer
                except asyncio.TimeoutError:
                    continue
            await asyncio.sleep(_POLL_INTERVAL_S)

    def release(self, interaction_id: str) -> None:
        """Drop the in-process state of a settled interaction."""
        self._pending.pop(interaction_id, None)


_default_broker: InteractionBroker | None = None


def get_interaction_broker() -> InteractionBroker:
    global _default_broker
    if _default_broker is None:
        _default_broker = InteractionBroker()
    return _default_broker


def pause_turn_deadline(cancellation: Any) -> None:
    """Freeze the turn's total deadline while it waits for the user.

    Guarded (``getattr``): any cancellation controller that does not
    implement the pause (a test double, the planner batch path) is left
    untouched — the wait then obeys the run's normal deadline.
    """
    pauser = getattr(cancellation, "pause_deadline", None)
    if callable(pauser):
        try:
            pauser()
        except Exception:
            logger.warning("pause_deadline failed", exc_info=True)


def resume_turn_deadline(cancellation: Any) -> None:
    """Undo :func:`pause_turn_deadline` (guarded the same way)."""
    resumer = getattr(cancellation, "resume_deadline", None)
    if callable(resumer):
        try:
            resumer()
        except Exception:
            logger.warning("resume_deadline failed", exc_info=True)


__all__ = [
    "InteractionAnswer",
    "InteractionBroker",
    "InteractionKind",
    "InteractionRequest",
    "get_interaction_broker",
    "pause_turn_deadline",
    "resume_turn_deadline",
]
