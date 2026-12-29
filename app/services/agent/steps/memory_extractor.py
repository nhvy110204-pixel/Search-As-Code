import logging
import uuid
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig

from app.config.settings import settings
from app.services.agent.memory_consolidator import MemoryConsolidatorService
from app.services.agent.steps.agent_state import AgentState

logger = logging.getLogger(__name__)


def _plain_turn_summaries(state: AgentState) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for ts in state.get("turn_summaries", []) or []:
        if isinstance(ts, dict):
            summaries.append(
                {
                    "turn": ts.get("turn"),
                    "action": str(ts.get("action") or ""),
                    "outcome": str(ts.get("outcome") or ""),
                }
            )
    return summaries


async def _consolidate_inline(state: AgentState, config, payload: dict) -> None:
    service = MemoryConsolidatorService()
    await service.consolidate(
        user_id=payload["user_id"],
        project_id=payload["project_id"],
        directive=payload["directive"],
        turn_summaries=payload["turn_summaries"],
        source_task_id=payload["source_task_id"],
        config=config,
    )


async def memory_extractor_node(state: AgentState, config: Optional[RunnableConfig] = None) -> dict:
    if not settings.MEMORY_CONSOLIDATION_ENABLED:
        logger.info("Memory consolidation disabled; skipping memory extraction.")
        return {}

    user_id = state.get("user_id")
    if not user_id:
        logger.info("No user_id found in AgentState. Skipping memory extraction.")
        return {}

    turn_summaries = _plain_turn_summaries(state)
    if not turn_summaries:
        logger.info("No execution turns recorded. Skipping memory extraction.")
        return {}

    try:
        user_uuid = uuid.UUID(str(user_id))
    except (TypeError, ValueError):
        logger.warning("Invalid user_id in AgentState. Skipping memory extraction.")
        return {}

    payload = {
        "user_id": str(user_uuid),
        "project_id": str(state["project_id"]) if state.get("project_id") else None,
        "directive": str(state.get("directive") or ""),
        "turn_summaries": turn_summaries,
        "source_task_id": str(state["task_id"]) if state.get("task_id") else None,
    }

    try:
        from app.tasks.memory_tasks import consolidate_user_memory_task

        consolidate_user_memory_task.delay(**payload)
        logger.info("Enqueued memory consolidation for user %s", user_id)
    except Exception as exc:
        logger.warning(
            "Failed to enqueue memory consolidation (%s); running inline", exc
        )
        try:
            await _consolidate_inline(state, config, payload)
        except Exception:
            logger.error("Inline memory consolidation failed", exc_info=True)

    return {}
