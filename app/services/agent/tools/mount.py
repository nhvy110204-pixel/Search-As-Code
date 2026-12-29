from __future__ import annotations

from dataclasses import dataclass

from app.services.agent.tools.contract import ToolMode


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

    interaction_enabled: bool = False

    disabled_tools: frozenset[str] = frozenset()


def readiness_flags() -> dict[str, bool]:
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

    return mounted


def model_visible_tools(flags: ToolMountFlags) -> list[str]:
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
