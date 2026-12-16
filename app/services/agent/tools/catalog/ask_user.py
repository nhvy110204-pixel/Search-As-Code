"""ask.user tool: the model asks the user a question mid-run (Lát J3).

The handler *pauses the turn in place*: it opens a pending interaction,
emits the public ``agent.question`` event (the client renders the takeover
composer), waits for the answer on the interaction answer endpoint, and
hands the answer back to the model as the tool result. Nothing is re-run,
no state is discarded — the same turn continues from where it stopped,
exactly the DeepTutor ``ToolResult.pause_for_user`` shape.

The emit hook travels in ``ToolContext.extras["emit_event"]`` (host-side
only, like the bus itself): a turn without a host bus (unit test, planner
batch) answers with a clear business failure instead of silently blocking.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from app.config.settings import settings
from app.services.agent.runtime.interaction import (
    InteractionKind,
    get_interaction_broker,
    pause_turn_deadline,
    resume_turn_deadline,
)
from app.services.agent.tools.contract import (
    ToolContext,
    ToolDefinition,
    ToolError,
    ToolMode,
    ToolResult,
)

logger = logging.getLogger(__name__)

#: Max options the model may propose (kept small so the takeover composer
#: stays one short column).
_MAX_OPTIONS = 6


class AskUserArgs(BaseModel):
    """Arguments of ``ask.user`` (model-facing)."""

    question: str = Field(
        ...,
        description=(
            "The single question you need the user to answer before you can "
            "continue. Written in the language of the conversation."
        ),
    )
    options: list[str] = Field(
        default_factory=list,
        description=(
            "Optional 2-5 suggested answers, shown as buttons. Leave empty to "
            "let the user type a free-form answer."
        ),
    )
    context: str = Field(
        default="",
        description="One short sentence explaining why the answer is needed.",
    )


def _emit(ctx: ToolContext, payload: dict[str, Any]) -> None:
    emit = (ctx.extras or {}).get("emit_event")
    if not callable(emit):
        return
    try:
        emit("agent.question", payload)
    except Exception:
        logger.warning("ask.user: emit hook failed", exc_info=True)


async def _ask_user_handler(ctx: ToolContext, args: AskUserArgs) -> ToolResult:
    question = (args.question or "").strip()
    if not question:
        raise ToolError("ask.user requires a non-empty question")

    broker = get_interaction_broker()
    if ctx.run_id is not None:
        previous = broker.find_answered_question(str(ctx.run_id), question)
        if previous is not None:
            # The model re-asked a question it already got answered (seen
            # live: same question every turn). Hand the earlier answer back
            # instead of reopening the panel and trapping the user in a loop.
            logger.info(
                "ask.user duplicate question run_id=%s question=%r",
                ctx.run_id,
                question[:120],
            )
            return ToolResult(
                content=(
                    f"User answer (already given to this exact question earlier "
                    f"in this run): {previous}. Do not ask again - continue with "
                    "this answer now."
                ),
                success=True,
                metadata={
                    "tool": "ask.user",
                    "duplicate_question": True,
                    "answer": previous,
                },
            )

    emit_hook = (ctx.extras or {}).get("emit_event")
    if not callable(emit_hook) or ctx.run_id is None:
        # No host bus / no run identity: pausing would hang the turn with
        # nobody able to answer it. Fail closed and let the model continue
        # with the best answer it can give.
        return ToolResult(
            content=(
                "The user could not be asked (no interactive session is attached "
                "to this run). Continue with the best assumption you can make and "
                "state it explicitly in your answer."
            ),
            success=False,
            metadata={"error_type": "NoInteractionChannel", "tool": "ask.user"},
        )

    request = broker.create(
        kind=InteractionKind.QUESTION,
        run_id=str(ctx.run_id),
        session_id=str(ctx.session_id or ""),
        user_id=str(ctx.user_id or ""),
        question=question,
        options=tuple(str(o).strip() for o in (args.options or []) if str(o).strip())[
            :_MAX_OPTIONS
        ],
        plan_content=str(args.context or ""),
        ttl_s=int(getattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 600) or 600),
    )
    _emit(
        ctx,
        {
            "interaction_id": request.id,
            "kind": InteractionKind.QUESTION,
            "status": "pending",
            "question": request.question,
            "options": list(request.options),
            "context": str(args.context or ""),
            "run_id": str(ctx.run_id),
        },
    )
    # Human time, not run time (see CancellationController.pause_deadline).
    pause_turn_deadline(ctx.cancellation)
    try:
        answer = await broker.wait(
            request,
            float(getattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 600) or 600),
            ctx.is_cancelled,
        )
    except BaseException:
        raise
    finally:
        # Always drop the pending state (a late answer must not linger for
        # the TTL) and hand the run deadline back.
        resume_turn_deadline(ctx.cancellation)
        broker.release(request.id)
    if answer is None:
        if ctx.is_cancelled():
            # The turn is being cancelled; the model never sees this result.
            raise ToolError("ask.user aborted: the run was cancelled")
        _emit(
            ctx,
            {
                "interaction_id": request.id,
                "kind": InteractionKind.QUESTION,
                "status": "timeout",
                "question": request.question,
                "run_id": str(ctx.run_id),
            },
        )
        return ToolResult(
            content=(
                "The user did not answer in time. Continue with the best "
                "assumption you can make and state it explicitly."
            ),
            success=True,
            metadata={"error_type": "AnswerTimeout", "tool": "ask.user"},
        )
    # Record even when the answer arrived via Redis from another worker
    # (``answer()`` only sees the pending request in its own process).
    broker.record_answered_question(str(ctx.run_id), question, answer.answer)
    _emit(
        ctx,
        {
            "interaction_id": request.id,
            "kind": InteractionKind.QUESTION,
            "status": "answered",
            "question": request.question,
            "answer": answer.answer,
            "run_id": str(ctx.run_id),
        },
    )
    return ToolResult(
        content=f"User answer: {answer.answer}",
        success=True,
        metadata={
            "tool": "ask.user",
            "interaction_id": request.id,
            "answer": answer.answer,
        },
    )


def register_ask_user_tools(register) -> None:
    """Register ``ask.user`` (model-callable; mounted only in interactive runs)."""
    register(
        ToolDefinition(
            name="ask.user",
            description=(
                "Ask the user one blocking question when you cannot continue "
                "without their input (ambiguity, missing choice, permission to "
                "use an assumption). The turn pauses until they answer."
            ),
            args_model=AskUserArgs,
            handler=_ask_user_handler,
            timeout_s=float(getattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 600) or 600),
            mode=ToolMode.MODEL_CALLABLE,
            read_only=True,
            concurrency_safe=False,
            budget_cost=0,
            when_to_use=(
                "Only when the answer changes what you do next: two readings of "
                "the question, a missing parameter, or a destructive action that "
                "needs confirmation. Never ask for something already in the "
                "conversation or the documents."
            ),
            input_format=(
                '{"question": "<one question>", "options": ["<suggested answer>"], '
                '"context": "<why you need it>"}'
            ),
            guideline=(
                "Ask at most one question per call; the user sees it as a takeover "
                "panel instead of the composer, so keep it short and answerable."
            ),
            note=(
                "The turn resumes with your answer when the user replies, or with "
                "an 'answer timeout' notice if they stay silent - assume a "
                "reasonable default and say that you did. Asking the exact same "
                "question again in this run returns the earlier answer instead of "
                "reopening the panel - act on it."
            ),
            phase="interaction",
        )
    )


__all__ = ["AskUserArgs", "register_ask_user_tools"]