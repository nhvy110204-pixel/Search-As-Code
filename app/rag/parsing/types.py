from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ParserError(RuntimeError):
    """Raised when parsing fails or the selected parser is not ready."""


@dataclass(frozen=True)
class ParsedDocument:
    markdown: str
    blocks: list[dict[str, Any]] | None = None
    asset_dir: Path | None = None
    source_hash: str = ""
    parser_signature: str = ""
    engine: str = ""
    workdir: Path | None = None
    pages: list[dict[str, Any]] | None = None

    @property
    def has_structure(self) -> bool:
        return bool(self.blocks or self.pages)


__all__ = ["ParsedDocument", "ParserError"]
