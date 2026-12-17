import logging
import uuid
from pathlib import Path
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage
from sqlalchemy.orm import Session
from app.config.settings import settings
from app.repositories.user_preference import UserPreferenceRepository
from app.services.agent.runtime.db import run_db_task
from app.services.agent.steps.agent_state import AgentState
from app.services.agent.memory_service import MemoryService
from app.services.agent.prompts import load_prompt
from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools.contract import ToolContext
from app.services.agent.tools.facet_split import facet_groups_for_split, split_facets
from app.services.agent.tools.mount import ToolMountFlags, compose_enabled_tools, readiness_flags
from app.services.agent.tools.registry import ToolCallRequest

logger = logging.getLogger(__name__)


def _load_explicit_preferences(session: Session, user_id: str) -> dict | None:
    """Explicit UserPreference (authoritative) as plain data for the prompt."""
    pref = UserPreferenceRepository(session).get_by_user_id(user_id)
    if pref is None:
        return None
    return dict(pref.preferences or {})


def _render_preferences_block(preferences: dict) -> str:
    lines = []
    for key in sorted(preferences.keys()):
        value = preferences[key]
        rendered = repr(value)
        if len(rendered) > 300:
            rendered = rendered[:300] + "..."
        lines.append(f"- {key}: {rendered}")
    return "\n".join(lines)[:2000]

async def planner_node(state: AgentState) -> dict:
    """
    Planner Node: Entry point of the Search-as-Code execution graph.
    Initializes execution variables, prepares the local workspace directory,
    and sets up system prompts with available SDK primitive instructions.
    """
    # 1. Ensure/Generate state_dir for the task
    task_id = state.get("task_id")
    if not task_id:
        raise ValueError("task_id is required in AgentState")

    # Use a system-independent temporary directory for cross-platform support
    state_dir_path = Path(state.get("state_dir") or (Path("storage/sandbox-workspaces") / str(task_id)))
    state_dir_path.mkdir(parents=True, exist_ok=True)
    state_dir = str(state_dir_path)

    # 2. Compile standard system instructions detailing the SaC SDK primitives
    system_prompt = (
        load_prompt("planner_system.txt")
    )
    # Registered-tool guidance (DeepTutor-style per-tool hints rendered from
    # the catalog definitions, so prompt guidance and tool contracts share
    # one source of truth). Pipeline-only tools are excluded: in sandbox
    # mode the model reaches these operations through the sdk.* calls above.
    try:
        from app.services.agent.tools.catalog import build_default_registry

        _tool_hints = build_default_registry().prompt_hints_text([
            "retrieval.query",
            "retrieval.fanout",
            "document.outline",
            "document.summaries",
            "facets.check",
            "spill.read",
            "sandbox.exec",
        ])
    except Exception as _hint_exc:  # never let prompt decoration break planning
        logger.warning("Failed to render registered-tool hints: %s", _hint_exc)
        _tool_hints = ""
    if _tool_hints:
        system_prompt += (
            "\n\n### Registered tools (typed equivalents of the SDK calls above)\n"
            + _tool_hints
        )

    # 3. Recall memories as 3 blocks (M2): L1 stamps / L2 project / L3 global,
    # with explicit UserPreference rendered before L3 as the authoritative
    # source. No zero-UUID fallback: without a user there is no recall.
    # Phase 0.5 invariant kept: all DB/Qdrant work runs off the event loop.
    # Lát C: when the facet pipeline is on, facet-seeding joins the recall
    # in one registry batch (deterministic label split first, facet.plan
    # only without explicit labels); with the flag off this block keeps
    # the exact legacy behaviour below.
    directive = state.get("directive", "")
    domain_context = state.get("domain_context", "")
    constraints = state.get("constraints", [])
    user_id = state.get("user_id")
    recall_context = None
    explicit_preferences = None
    seeded_facets: list[str] = []
    seeded_facet_groups: list[str] = []
    from app.services.admin.runtime_config_service import get_runtime_bool
    facet_pipeline_enabled = get_runtime_bool("AGENT_FACET_PIPELINE_ENABLED", False)
    user_uuid = None
    if user_id:
        try:
            user_uuid = uuid.UUID(str(user_id))
        except (TypeError, ValueError):
            user_uuid = None
    memory_eligible = bool(settings.MEMORY_RECALL_ENABLED and user_uuid is not None)

    async def _direct_memory_fallback() -> None:
        """Direct recall/preferences fallback for the batch path."""
        nonlocal recall_context, explicit_preferences
        if recall_context is None:
            try:
                recall_context = await MemoryService.recall_context(
                    user_id=user_uuid,
                    project_id=state.get("project_id"),
                    query=directive,
                )
            except Exception as direct_e:
                logger.warning("Failed to recall long-term memories: %s", str(direct_e), exc_info=True)
        if explicit_preferences is None:
            try:
                explicit_preferences = await run_db_task(
                    _load_explicit_preferences, str(user_uuid),
                    operation="planner.explicit_preferences",
                )
            except Exception as pref_e:
                logger.warning("Failed to load explicit preferences: %s", str(pref_e))

    if get_runtime_bool("AGENT_TOOLS_ENABLED", True):
        deterministic_facets = (
            split_facets(directive) if facet_pipeline_enabled else []
        )
        if deterministic_facets:
            seeded_facets = list(deterministic_facets)
            # A later facet asking for a total derived from its siblings
            # (e.g. total income = base + bonus) must compose together
            # with them, never independently.
            seeded_facet_groups = facet_groups_for_split(deterministic_facets)
        need_facet_plan = facet_pipeline_enabled and not deterministic_facets
        if memory_eligible and not facet_pipeline_enabled:
            # T1: planner recall goes through the tool registry. The
            # injected callables read this module's MemoryService /
            # _load_explicit_preferences globals at call time, preserving
            # the existing test seam; any registry failure falls back to
            # the direct calls below so behaviour never regresses.
            async def _planner_recall(ctx, query):
                return await MemoryService.recall_context(
                    user_id=ctx.user_id, project_id=ctx.project_id, query=query
                )

            async def _planner_preferences(ctx):
                if ctx.user_id is None:
                    return None
                return await run_db_task(
                    _load_explicit_preferences, str(ctx.user_id),
                    operation="planner.explicit_preferences",
                )

            try:
                _registry = build_default_registry(
                    recall_fn=_planner_recall, preferences_fn=_planner_preferences,
                    register_llm_tools=False,
                )
                _flags = ToolMountFlags(
                    has_documents=bool(state.get("project_id")),
                    memory_enabled=True,
                    agent_tools_enabled=True,
                    **readiness_flags(),
                )
                _ctx = ToolContext.from_state(
                    state,
                    mounted_tools=frozenset(compose_enabled_tools(_flags)),
                    budget_limit=getattr(settings, "TOOL_CALL_BUDGET_PER_RUN", None),
                )
                _ctx.user_id = user_uuid
                _result = await _registry.execute(
                    "memory.recall_context", _ctx, {"query": directive}
                )
                if _result.success:
                    recall_context = _result.metadata.get("recall_context")
                    explicit_preferences = _result.metadata.get("explicit_preferences")
                else:
                    logger.warning(
                        "memory.recall_context tool failed (%s); using direct recall",
                        _result.content,
                    )
                    raise RuntimeError("memory tool failed")
            except Exception as e:
                if recall_context is None:
                    try:
                        recall_context = await MemoryService.recall_context(
                            user_id=user_uuid,
                            project_id=state.get("project_id"),
                            query=directive,
                        )
                    except Exception as direct_e:
                        logger.warning("Failed to recall long-term memories: %s", str(direct_e), exc_info=True)
                if explicit_preferences is None:
                    try:
                        explicit_preferences = await run_db_task(
                            _load_explicit_preferences, str(user_uuid),
                            operation="planner.explicit_preferences",
                        )
                    except Exception as pref_e:
                        logger.warning("Failed to load explicit preferences: %s", str(pref_e))
        elif memory_eligible or need_facet_plan:
            # Lát C batch: memory.recall_context (concurrency-safe) first,
            # then facet.plan as the barrier call -- one batch_id, and the
            # scheduler keeps facet.plan's declared barrier semantics.
            # facet.plan is only mounted when the facet pipeline flag is
            # on (compose_enabled_tools), exactly as in the pipeline.
            async def _planner_recall(ctx, query):
                return await MemoryService.recall_context(
                    user_id=ctx.user_id, project_id=ctx.project_id, query=query
                )

            async def _planner_preferences(ctx):
                if ctx.user_id is None:
                    return None
                return await run_db_task(
                    _load_explicit_preferences, str(ctx.user_id),
                    operation="planner.explicit_preferences",
                )

            try:
                _registry = build_default_registry(
                    recall_fn=_planner_recall, preferences_fn=_planner_preferences,
                    register_llm_tools=True,
                )
                _flags = ToolMountFlags(
                    has_documents=bool(state.get("project_id")),
                    memory_enabled=memory_eligible,
                    agent_tools_enabled=True,
                    facet_pipeline_enabled=facet_pipeline_enabled,
                    **readiness_flags(),
                )
                _ctx = ToolContext.from_state(
                    state,
                    mounted_tools=frozenset(compose_enabled_tools(_flags)),
                    budget_limit=getattr(settings, "TOOL_CALL_BUDGET_PER_RUN", None),
                )
                if user_uuid is not None:
                    _ctx.user_id = user_uuid
                # Host-injected gateway seams (tests / ToolHost); the run
                # config itself only reaches the pipeline at synthesis.
                _factory = state.get("prepared_call_factory")
                if callable(_factory):
                    _ctx.prepared_call_factory = _factory
                elif state.get("gateway_config") is not None:
                    _ctx.gateway_config = state.get("gateway_config")
                _calls: list[ToolCallRequest] = []
                _call_names: list[str] = []
                if memory_eligible:
                    _calls.append(ToolCallRequest(
                        "memory.recall_context", {"query": directive}
                    ))
                    _call_names.append("memory.recall_context")
                if need_facet_plan:
                    _calls.append(ToolCallRequest(
                        "facet.plan", {"directive": directive}
                    ))
                    _call_names.append("facet.plan")
                _results = await _registry.execute_batch(_calls, _ctx)
                for _name, _batch_result in zip(_call_names, _results):
                    if _name == "memory.recall_context":
                        if _batch_result.success:
                            recall_context = _batch_result.metadata.get("recall_context")
                            explicit_preferences = _batch_result.metadata.get("explicit_preferences")
                        else:
                            logger.warning(
                                "memory.recall_context tool failed (%s); using direct recall",
                                _batch_result.content,
                            )
                            await _direct_memory_fallback()
                    elif _batch_result.success and not _batch_result.metadata.get("fallback"):
                        _raw_facets = [
                            str(f).strip()
                            for f in (_batch_result.metadata.get("facets") or [])
                        ]
                        _raw_facets = [f for f in _raw_facets if f]
                        if _raw_facets:
                            _groups = [
                                str(g or "")
                                for g in (_batch_result.metadata.get("facet_groups") or [])
                            ]
                            seeded_facets = _raw_facets
                            seeded_facet_groups = (
                                _groups + [""] * len(_raw_facets)
                            )[: len(_raw_facets)]
                    else:
                        # facet.plan unavailable (its handler reports
                        # fallback single-facet on any gateway error):
                        # stay unseeded so the pipeline plans again with
                        # the run config, exactly as before this lát.
                        logger.warning(
                            "facet.plan seeding unavailable; pipeline will re-plan"
                        )
            except Exception as batch_exc:
                logger.warning(
                    "planner recall/facet batch failed: %s", batch_exc
                )
                if memory_eligible:
                    await _direct_memory_fallback()
    elif memory_eligible:
        try:
            recall_context = await MemoryService.recall_context(
                user_id=user_uuid,
                project_id=state.get("project_id"),
                query=directive,
            )
        except Exception as e:
            logger.warning("Failed to recall long-term memories: %s", str(e), exc_info=True)
        try:
            explicit_preferences = await run_db_task(
                _load_explicit_preferences, str(user_uuid),
                operation="planner.explicit_preferences",
            )
        except Exception as e:
            logger.warning("Failed to load explicit preferences: %s", str(e))

    # 4. Compile Human directive message
    human_prompt = f"Directive: {directive}\n"
    if domain_context:
        human_prompt += f"Domain Context: {domain_context}\n"
    if constraints:
        human_prompt += "Constraints:\n" + "\n".join(f"- {c}" for c in constraints) + "\n"

    if recall_context is not None:
        if recall_context.l1_recent:
            human_prompt += "\n### L1 — Recent Activity (last 7 days):\n"
            for stamp in recall_context.l1_recent:
                surface = getattr(stamp.surface, "value", stamp.surface)
                human_prompt += (
                    f"- [{surface}, {stamp.days_ago}d ago] {stamp.label}\n"
                )
        if recall_context.l2_project:
            human_prompt += "\n### L2 — Project Memory:\n"
            for m in recall_context.l2_project:
                human_prompt += f"- {m}\n"
        if explicit_preferences:
            human_prompt += (
                "\n### Explicit User Preferences (authoritative; "
                "wins over inferred memory):\n"
                + _render_preferences_block(explicit_preferences)
                + "\n"
            )
        elif recall_context.explicit_preferences:
            human_prompt += (
                "\n### Explicit User Preferences (authoritative; "
                "wins over inferred memory):\n"
                + _render_preferences_block(recall_context.explicit_preferences)
                + "\n"
            )
        if recall_context.l3_global:
            human_prompt += "\n### L3 — User Profile (inferred):\n"
            for m in recall_context.l3_global:
                human_prompt += f"- {m}\n"

    # 5. Construct messages payload
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ]

    # Return state updates
    update = {
        "turns": state.get("turns") or [],
        "current_turn": 0,
        "max_turns": state.get("max_turns") or 10,
        "state_dir": state_dir,
        "evidence_dir": state.get("evidence_dir"),
        "state_files": state.get("state_files") or [],
        "turn_summaries": state.get("turn_summaries") or [],
        "coverage_score": state.get("coverage_score") or 0.0,
        "confidence_score": state.get("confidence_score") or 0.0,
        "evidence_count": 0,
        "retrieval_score": 0.0,
        "low_retrieval_counter": 0,
        "stagnation_counter": 0,
        "final_answer": None,
        "evidence": [],
        "evidence_issues": [],
        "validated_evidence": [],
        "citation_validation_results": [],
        "citation_overall_status": None,
        "unverified_claims": None,
        "citation_retry_counter": 0,
        "error_info": None,
        "total_sdk_calls": state.get("total_sdk_calls") or 0,
        "total_tokens": state.get("total_tokens") or 0,
        "cost_usd": state.get("cost_usd") or 0.0,
        "is_complete": state.get("is_complete") or False,
        "_pending_code": None,
        "messages": messages,
        "user_id": str(user_id) if user_id else None,
        "project_id": str(state.get("project_id")) if state.get("project_id") else None
    }
    if seeded_facets:
        # Pipeline seam (Lát C): resolve_facet_tracker rebuilds the
        # tracker from state["facets"], so the pipeline skips its own
        # facet.plan. The tracker snapshot applies the same grouping the
        # pipeline would (shared-total facets compose as one), keeping
        # the seeded facets identical to a pipeline-planned run.
        update["facets"] = seeded_facets
        update["facet_groups"] = seeded_facet_groups
        try:
            from app.services.agent.facet_tracker import FacetTracker
            from app.services.agent.tools.facet_pipeline import group_facets

            update["facet_tracker_state"] = FacetTracker(
                group_facets(seeded_facets, seeded_facet_groups)
            ).to_state()
        except Exception:
            logger.warning("Failed to snapshot seeded facet tracker", exc_info=True)
    return update
