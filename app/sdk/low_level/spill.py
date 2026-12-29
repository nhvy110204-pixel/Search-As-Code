from __future__ import annotations

import os
import re
import uuid
from contextvars import ContextVar
from pathlib import Path


LOCATOR_RE = re.compile(r"^spill_[A-Za-z0-9_-]+\.txt$")
READ_MAX_CHARS = 8000


def spill_dir_for(state_dir: str | Path) -> Path:
    return Path(state_dir) / "spill"


def validate_locator(locator: str) -> str:
    if not isinstance(locator, str) or not LOCATOR_RE.match(locator):
        raise ValueError(f"Invalid spill locator: {locator!r}")
    return locator


def new_locator(turn: int | None = None) -> str:
    suffix = uuid.uuid4().hex[:12]
    return f"spill_turn{int(turn or 0)}_{suffix}.txt"


def resolve_spill_path(spill_dir: str | Path, locator: str) -> Path:
    validate_locator(locator)
    base = Path(spill_dir).resolve()
    target = (base / locator).resolve()
    if target.parent != base:
        raise ValueError(f"Invalid spill locator: {locator!r}")
    return target


def read_spill_slice(
    spill_dir: str | Path,
    locator: str,
    offset_chars: int = 0,
    limit_chars: int = READ_MAX_CHARS,
) -> dict:
    offset = max(0, int(offset_chars or 0))
    limit = int(limit_chars or READ_MAX_CHARS)
    if limit < 1:
        raise ValueError("limit_chars must be >= 1")
    limit = min(limit, READ_MAX_CHARS)
    path = resolve_spill_path(spill_dir, locator)
    if not path.is_file():
        raise FileNotFoundError(f"Spill file not found: {locator}")
    text = path.read_text(encoding="utf-8", errors="replace")
    total = len(text)
    chunk = text[offset : offset + limit]
    return {
        "locator": locator,
        "offset_chars": offset,
        "limit_chars": limit,
        "total_chars": total,
        "text": chunk,
        "truncated": offset + len(chunk) < total,
    }


_state_dir_ctx: ContextVar[str | None] = ContextVar(
    "sdk_state_dir", default=None
)


def set_state_dir_context(state_dir: str | None):
    return _state_dir_ctx.set(str(state_dir) if state_dir else None)


def reset_state_dir_context(token) -> None:
    _state_dir_ctx.reset(token)


def _local_spill_dir() -> Path:
    state_dir = _state_dir_ctx.get() or os.environ.get("STATE_DIR")
    if not state_dir:
        raise RuntimeError(
            "read_spill is unavailable: no STATE_DIR in this execution context"
        )
    return spill_dir_for(state_dir)


def read_spill(
    locator: str,
    offset_chars: int = 0,
    limit_chars: int = READ_MAX_CHARS,
) -> dict:
    return read_spill_slice(
        _local_spill_dir(), locator,
        offset_chars=offset_chars, limit_chars=limit_chars,
    )
