"""Prompt-template loader for the agent's system prompts.

Templates live next to this module as ``.txt`` files (one per prompt
source). ``load_prompt`` returns a template verbatim; ``render_prompt``
substitutes ``$name`` tokens (``string.Template``) for the few dynamic
points, because ``str.format`` would break on the ``{}`` braces that
appear in JSON/code examples inside the prompts.

Loading is cwd-independent (paths resolve relative to this file) and
cached by ``(path, mtime_ns, size)`` so editing a template in dev takes
effect without a restart.
"""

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
    "planner_system.txt",
    "scope_classify_system.txt",
    "verify_facet_system.txt",
})

# (resolved path, mtime_ns, size) -> text
_cache: dict[tuple[str, int, int], str] = {}


def _resolve(name: str) -> Path:
    # Allowlist-only: names are never interpreted as paths, so traversal
    # sequences ("../", "/", "\\") can never resolve outside _PROMPT_DIR.
    if name not in _ALLOWED_PROMPTS:
        raise ValueError(f"unknown prompt template: {name!r}")
    return _PROMPT_DIR / name


def load_prompt(name: str) -> str:
    """Return the template named ``name`` (e.g. ``"planner_system.txt"``) verbatim."""
    path = _resolve(name)
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _cache.get(key)
    if cached is not None:
        return cached
    text = path.read_bytes().decode("utf-8")
    # Normalize CRLF/CR to LF so the loaded text matches the original
    # string literals regardless of checkout line-ending conversion.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    _cache[key] = text
    return text


def render_prompt(name: str, /, **subs: Any) -> str:
    """Load template ``name`` and substitute ``$token`` placeholders.

    Uses ``safe_substitute``: tokens without a supplied value are left
    untouched rather than raising.
    """
    return Template(load_prompt(name)).safe_substitute(subs)


__all__ = ["load_prompt", "render_prompt"]
