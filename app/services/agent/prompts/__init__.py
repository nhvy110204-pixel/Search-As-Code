from __future__ import annotations

from pathlib import Path
from string import Template
from typing import Any

_PROMPT_DIR = Path(__file__).parent

_ALLOWED_PROMPTS = frozenset({
    "citation_verifier_system.txt",
    "compose_discipline.txt",
    "compose_system.txt",
    "direct_rag_fallback_system.txt",
    "facet_plan_system.txt",
    "followup_classify_system.txt",
    "history_compaction_system.txt",
    "history_meta_system.txt",
    "finalizer_compute_system.txt",
    "finalizer_discipline.txt",
    "finalizer_history.txt",
    "finalizer_repair_system.txt",
    "finalizer_system.txt",
    "memory_consolidator_system.txt",
    "plan_title_system.txt",
    "planner_system.txt",
    "scope_classify_system.txt",
    "verify_facet_system.txt",
})


_cache: dict[tuple[str, int, int], str] = {}


def _resolve(name: str) -> Path:
    if name not in _ALLOWED_PROMPTS:
        raise ValueError(f"unknown prompt template: {name!r}")
    return _PROMPT_DIR / name


def load_prompt(name: str) -> str:
    path = _resolve(name)
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _cache.get(key)
    if cached is not None:
        return cached
    text = path.read_bytes().decode("utf-8")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    _cache[key] = text
    return text


def render_prompt(name: str, /, **subs: Any) -> str:
    return Template(load_prompt(name)).safe_substitute(subs)


__all__ = ["load_prompt", "render_prompt"]
