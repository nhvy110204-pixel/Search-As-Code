from __future__ import annotations

from typing import Any, Protocol

from app.core.llm.types import LLMError
from app.services.agent.runtime.state import AgentRunState
from app.services.agent.steps.citation_validator import citation_validator_node
from app.services.agent.steps.execution_validator import execution_validator_node
from app.services.agent.steps.executor import executor_node
from app.services.agent.steps.finalizer import finalizer_node
from app.services.agent.steps.memory_extractor import memory_extractor_node
from app.services.agent.steps.observer import observer_node
from app.services.agent.steps.planner import planner_node
from app.services.agent.steps.reasoner import reasoner_node

_RECOVERABLE_PROVIDER_ERRORS = {
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "RateLimitError",
    "ConnectTimeout",
    "ReadTimeout",
    "ConnectError",
    "RemoteProtocolError",
    "TimeoutError",
}


class RecoverableAgentError(RuntimeError):
    pass


class TerminalAgentError(RuntimeError):
    pass


class AgentHost(Protocol):
    async def planner(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]: ...
    async def reasoner(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]: ...
    async def executor(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]: ...
    async def execution_validator(
        self, state: dict[str, Any], config: Any = None
    ) -> dict[str, Any]: ...
    async def observer(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]: ...
    async def finalizer(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]: ...
    async def citation_validator(
        self, state: dict[str, Any], config: Any = None
    ) -> dict[str, Any]: ...
    async def memory_extractor(
        self, state: dict[str, Any], config: Any = None
    ) -> dict[str, Any]: ...


class NodeHost:
    async def planner(self, state, config=None):
        return await planner_node(state)

    async def reasoner(self, state, config=None):
        return await reasoner_node(state, config)

    async def executor(self, state, config=None):
        return await executor_node(state)

    async def execution_validator(self, state, config=None):
        return await execution_validator_node(state)

    async def observer(self, state, config=None):
        return await observer_node(state)

    async def finalizer(self, state, config=None):
        return await finalizer_node(state, config)

    async def citation_validator(self, state, config=None):
        return await citation_validator_node(state, config)

    async def memory_extractor(self, state, config=None):
        return await memory_extractor_node(state, config)


def _is_llm_failure(exc: BaseException) -> bool:
    if isinstance(exc, LLMError):
        return True
    if type(exc).__name__ in _RECOVERABLE_PROVIDER_ERRORS:
        return True
    return isinstance(getattr(exc, "status_code", None), int)


_OVERALL_STATUS_RANK = {
    "SUPPORTED": 3,
    "PARTIALLY_SUPPORTED": 2,
    "SOURCE_CHANGED": 1,
    "AMBIGUOUS_REFERENCE": 1,
    "INVALID_REFERENCE": 1,
    "UNSUPPORTED": 0,
}


def _status_value(raw: Any) -> str:
    value = getattr(raw, "value", raw)
    return str(value or "").rsplit(".", 1)[-1].upper()


def _draft_score(results: Any, overall_status: Any) -> tuple[int, int]:
    supported_count = 0
    for item in results or []:
        status = item.get("status") if isinstance(item, dict) else getattr(item, "status", None)
        if _status_value(status) == "SUPPORTED":
            supported_count += 1
    return supported_count, _OVERALL_STATUS_RANK.get(_status_value(overall_status), 0)


def _draft_snapshot(values: dict[str, Any]) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for key in (
        "final_answer",
        "validated_evidence",
        "citation_validation_results",
        "citation_overall_status",
        "unverified_claims",
        "citation_retry_counter",
        "stop_reason",
        "evidence",
        "evidence_issues",
    ):
        value = values.get(key)
        snapshot[key] = list(value) if isinstance(value, list) else value
    return snapshot


def _state_has_seeded_facets(values: dict[str, Any]) -> bool:
    tracker = values.get("facet_tracker")
    tracker_facets = getattr(tracker, "facets", None)
    if isinstance(tracker_facets, list) and tracker_facets:
        return True
    snapshot = values.get("facet_tracker_state") or values.get("facet_tracker")
    if isinstance(snapshot, dict):
        for row in snapshot.get("facets") or []:
            text = row.get("text") if isinstance(row, dict) else row
            if str(text or "").strip():
                return True
    facets = values.get("facets")
    return isinstance(facets, list) and any(str(f or "").strip() for f in facets)


def _has_valid_selected_evidence(run_state: AgentRunState) -> bool:
    values = run_state.values
    selected = values.get("selected_evidence") or []
    if not selected:
        return False
    if values.get("selected_evidence_run_id") not in (
        None,
        str(run_state.identity.run_id),
        str(run_state.identity.task_id),
    ):
        return False
    return any(isinstance(item, dict) and item for item in selected)
