"""Shared helpers for extracting/sanitizing model text content.

Leaf module (no app imports) so both the chat presentation layer and the
agent steps can use it without cross-service coupling.
"""
from __future__ import annotations

import re
from typing import Any

_THINK_BLOCK_PATTERN = re.compile(
    r"<think\b[^>]*>.*?</think\s*>|<think\b[^>]*>.*\Z",
    flags=re.IGNORECASE | re.DOTALL,
)


def extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
            and part.get("type") in {None, "text", "output_text"}
            and isinstance(part.get("text"), str)
        )
    return ""


def sanitize_user_facing_content(content: str) -> str:
    """Remove explicitly tagged private reasoning from assistant output."""
    without_thinking = _THINK_BLOCK_PATTERN.sub("", content)
    return re.sub(
        r"</think\s*>", "", without_thinking, flags=re.IGNORECASE
    )
