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


_REQUEST_KEY = "ragflash:interaction:{interaction_id}:request"
_ANSWER_KEY = "ragflash:interaction:{interaction_id}:answer"
_RUN_INDEX_KEY = "ragflash:interaction:by-run:{run_id}"
_SESSION_INDEX_KEY = "ragflash:interaction:by-session:{session_id}"


_POLL_INTERVAL_S = 0.2


_MAX_ANSWERED_RUNS = 512


def _normalize_question(question: str) -> str:
    return " ".join(str(question or "").strip().lower().split())


def _normalize_questions(questions: Any) -> tuple[dict[str, Any], ...]:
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
    PLAN_REVIEW = "plan_review"
    QUESTION = "question"
    SANDBOX_APPROVAL = "sandbox_approval"


@dataclass(frozen=True)
class InteractionRequest:
    id: str
    kind: str
    run_id: str
    session_id: str
    user_id: str
    question: str
    options: tuple[dict[str, str], ...] = ()
    plan_content: str = ""

    questions: tuple[dict[str, Any], ...] = ()

    expires_at: float = 0.0
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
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
    request: InteractionRequest
    answered: asyncio.Event = field(default_factory=asyncio.Event)
    answer: InteractionAnswer | None = None


class InteractionBroker:
    def __init__(self) -> None:
        self._pending: dict[str, _Pending] = {}

        self._answered_questions: dict[str, dict[str, str]] = {}
        self._redis_down_client_id: int | None = None
        self._redis_down_until = 0.0

    def _redis(self) -> Any:
        client = redis_cache_service.redis
        if client is None:
            return None
        if (
            id(client) == self._redis_down_client_id
            and time.monotonic() < self._redis_down_until
        ):
            return None
        return client

    def _mark_redis_down(self, client: Any) -> None:
        self._redis_down_client_id = id(client)
        self._redis_down_until = time.monotonic() + 30.0

    def find_answered_question(self, run_id: str, question: str) -> str | None:
        per_run = self._answered_questions.get(str(run_id or ""))
        if not per_run:
            return None
        return per_run.get(_normalize_question(question))

    def last_answered_question(self, run_id: str) -> tuple[str, str] | None:
        per_run = self._answered_questions.get(str(run_id or ""))
        if not per_run:
            return None
        question, answer = next(reversed(per_run.items()))
        return question, answer

    def record_answered_question(self, run_id: str, question: str, answer: str) -> None:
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
            expires_at=time.time() + max(0.0, float(ttl_s)),
        )
        self._pending[request.id] = _Pending(request=request)

        self._write_request(request, max(1, int(ttl_s)))
        logger.info(
            "Interaction opened kind=%s interaction_id=%s run_id=%s",
            kind,
            request.id,
            request.run_id,
        )
        return request

    def _write_request(self, request: InteractionRequest, ttl_s: int) -> None:
        redis = self._redis()
        if redis is None:
            return
        try:
            redis.setex(
                _REQUEST_KEY.format(interaction_id=request.id),
                ttl_s,
                json.dumps(request.to_dict(), ensure_ascii=False),
            )
            redis.setex(
                _RUN_INDEX_KEY.format(run_id=request.run_id),
                ttl_s,
                request.id,
            )
            if request.session_id:
                redis.setex(
                    _SESSION_INDEX_KEY.format(session_id=request.session_id),
                    ttl_s,
                    request.id,
                )
        except Exception:
            self._mark_redis_down(redis)
            logger.warning(
                "Could not publish interaction request to Redis interaction_id=%s",
                request.id,
                exc_info=True,
            )

    def get(self, interaction_id: str) -> InteractionRequest | None:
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
        redis = self._redis()
        if redis is None:
            return None
        try:
            return redis.get(key)
        except Exception:
            self._mark_redis_down(redis)
            logger.warning("Could not read interaction key %s", key, exc_info=True)
            return None

    def answer(
        self,
        interaction_id: str,
        answer: InteractionAnswer,
    ) -> bool:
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

        redis = self._redis()
        if redis is not None:
            try:
                stored = redis.set(
                    _ANSWER_KEY.format(interaction_id=interaction_id),
                    json.dumps(answer.to_dict(), ensure_ascii=False),
                    ex=900,
                    nx=True,
                )
                if not stored and pending is None:
                    return False
            except Exception:
                self._mark_redis_down(redis)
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

    async def wait(
        self,
        request: InteractionRequest,
        timeout_s: float,
        is_cancelled: Any = None,
    ) -> InteractionAnswer | None:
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
            if time.monotonic() >= deadline:
                return None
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

    def get_by_run(self, run_id: str) -> InteractionRequest | None:
        for pending in self._pending.values():
            if pending.request.run_id == str(run_id):
                return pending.request
        interaction_id = self._read_redis(_RUN_INDEX_KEY.format(run_id=str(run_id)))
        if not interaction_id:
            return None
        return self.get(interaction_id)

    def get_by_session(self, session_id: str) -> InteractionRequest | None:
        for pending in self._pending.values():
            if pending.request.session_id == str(session_id):
                return pending.request
        interaction_id = self._read_redis(
            _SESSION_INDEX_KEY.format(session_id=str(session_id))
        )
        if not interaction_id:
            return None
        return self.get(interaction_id)

    def release(self, interaction_id: str) -> None:
        pending = self._pending.pop(interaction_id, None)
        redis = self._redis()
        if redis is None:
            return
        try:
            if pending is not None:
                run_index_key = _RUN_INDEX_KEY.format(run_id=pending.request.run_id)
                if redis.get(run_index_key) == interaction_id:
                    redis.delete(run_index_key)
                if pending.request.session_id:
                    session_index_key = _SESSION_INDEX_KEY.format(
                        session_id=pending.request.session_id
                    )
                    if redis.get(session_index_key) == interaction_id:
                        redis.delete(session_index_key)
        except Exception:
            self._mark_redis_down(redis)
            logger.warning(
                "Could not clear interaction run index interaction_id=%s",
                interaction_id,
                exc_info=True,
            )


_default_broker: InteractionBroker | None = None


def get_interaction_broker() -> InteractionBroker:
    global _default_broker
    if _default_broker is None:
        _default_broker = InteractionBroker()
    return _default_broker


def pause_turn_deadline(cancellation: Any) -> None:
    pauser = getattr(cancellation, "pause_deadline", None)
    if callable(pauser):
        try:
            pauser()
        except Exception:
            logger.warning("pause_deadline failed", exc_info=True)


def resume_turn_deadline(cancellation: Any) -> None:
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
