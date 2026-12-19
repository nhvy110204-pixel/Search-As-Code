"""Mount policy: pure ``compose_enabled_tools(flags)`` (§3.3)."""

from __future__ import annotations

from dataclasses import dataclass

from app.services.agent.tools.contract import ToolMode

#: Tool name groups (catalog §4).
ALWAYS_MOUNTED = (
    "memory.recall_context",
    "retrieval.query",
    "retrieval.fanout",
    "document.outline",
    "document.summaries",
    "facets.check",
)
PIPELINE_ONLY = (
    "facet.plan",
    "answer.compose_facet",
    "citation.verify_facet",
)
MODEL_CALLABLE = (
    "retrieval.query",
    "retrieval.fanout",
    "document.outline",
    "document.summaries",
    "document.list",
    "document.read",
    "facets.check",
    "spill.read",
    "sandbox.exec",
    "skill.list",
    "skill.read",
    "memory.remember",
    "todo.write",
    "web.search",
    "web.fetch",
    # Lát J: pausing the turn for the user is only useful when a live
    # session can answer it, so it is a feature flag (off = no interaction).
    "ask.user",
)


@dataclass(frozen=True)
class ToolMountFlags:
    has_documents: bool = True
    memory_enabled: bool = True
    has_skills: bool = False
    has_web: bool = False
    has_spill: bool = False
    exhaustive_intent: bool = False
    tool_calling_enabled: bool = False
    sandbox_enabled: bool = True
    allow_sandbox: bool = True
    facet_pipeline_enabled: bool = False
    agent_tools_enabled: bool = True
    # Lát J: interactive turn-pause (ask.user). Off keeps the tool out of
    # the model-visible surface, so a run that cannot answer a question
    # never asks one.
    interaction_enabled: bool = False
    #: Slice H: canonical model-callable tool names the user disabled in
    #: settings. Only the model-visible surface honours this;
    #: ``compose_enabled_tools`` (the internal pipeline mount) ignores it.
    disabled_tools: frozenset[str] = frozenset()


def readiness_flags() -> dict[str, bool]:
    """Mount-readiness probes for optional tool groups (lazy imports only).

    ``has_skills``: at least one SKILL.md exists under the skills root.
    ``has_web``: a Tavily API key is configured (env or settings). Both fail
    closed to False so unconfigured groups never mount.
    """
    try:
        from app.services.agent.tools.catalog.skills_memory_todo import skills_available

        has_skills = bool(skills_available())
    except Exception:
        has_skills = False
    try:
        from app.services.agent.tools.catalog.web import web_search_configured

        has_web = bool(web_search_configured())
    except Exception:
        has_web = False
    return {"has_skills": has_skills, "has_web": has_web}


def compose_enabled_tools(flags: ToolMountFlags) -> list[str]:
    """Pure mount policy: flags -> ordered tool names visible this turn."""
    if not flags.agent_tools_enabled:
        return []
    mounted: list[str] = []

    def _add(name: str) -> None:
        if name not in mounted:
            mounted.append(name)

    if flags.memory_enabled:
        _add("memory.recall_context")
        _add("memory.remember")
    if flags.has_documents:
        _add("retrieval.query")
        _add("retrieval.fanout")
        _add("document.outline")
        _add("document.summaries")
        _add("document.list")
        _add("document.read")
        _add("facets.check")
    if flags.has_skills:
        _add("skill.list")
        _add("skill.read")
    if flags.has_web:
        _add("web.search")
        _add("web.fetch")
    if flags.facet_pipeline_enabled:
        _add("facet.plan")
        _add("answer.compose_facet")
        _add("citation.verify_facet")
    else:
        # facet.plan is still a pipeline concern at the planner in T3 when
        # the facet pipeline flag is on; without it, nothing mounts it.
        pass
    if flags.has_spill:
        _add("spill.read")
    if flags.tool_calling_enabled:
        for name in MODEL_CALLABLE:
            if name == "sandbox.exec" and (not flags.sandbox_enabled or not flags.allow_sandbox):
                continue
            if name == "spill.read" and not flags.has_spill:
                continue
            if name.startswith("skill.") and not flags.has_skills:
                continue
            if name.startswith("web.") and not flags.has_web:
                continue
            if name == "memory.remember" and not flags.memory_enabled:
                continue
            if name == "ask.user" and not flags.interaction_enabled:
                continue
            if name in ("document.list", "document.read") and not flags.has_documents:
                continue
            if name not in PIPELINE_ONLY:
                _add(name)
    # Pipeline-only tools are mounted for the loop (not the model) whenever
    # their governing feature flag is on; tool-calling never exposes them.
    return mounted


def model_visible_tools(flags: ToolMountFlags) -> list[str]:
    """Subset of mounted tools the model may call directly this turn.

    Slice H: tools the user disabled in settings (canonical names in
    ``flags.disabled_tools``) are removed from the model-visible surface
    only; the internal pipeline mount (``compose_enabled_tools``) is
    untouched, so planner/facet-seed batch calls keep working.
    """
    if not flags.tool_calling_enabled:
        return []
    disabled = {str(name).strip() for name in (flags.disabled_tools or ()) if str(name).strip()}
    return [
        name
        for name in compose_enabled_tools(flags)
        if name in MODEL_CALLABLE and name not in disabled
    ]


def pipeline_tools(flags: ToolMountFlags) -> list[str]:
    return [
        name
        for name in compose_enabled_tools(flags)
        if name not in MODEL_CALLABLE or not flags.tool_calling_enabled
    ]


__all__ = [
    "ALWAYS_MOUNTED",
    "MODEL_CALLABLE",
    "PIPELINE_ONLY",
    "ToolMountFlags",
    "ToolMode",
    "compose_enabled_tools",
    "model_visible_tools",
    "pipeline_tools",
    "readiness_flags",
]
