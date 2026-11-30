from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from app.config.settings import settings
from app.rag.parsing import cache
from app.rag.parsing.engines.pymupdf4llm.engine import PyMuPDF4LLMParser
from app.rag.parsing.types import ParsedDocument, ParserError

logger = logging.getLogger(__name__)


class ParseService:
    def __init__(self, cache_root: Path | None = None) -> None:
        self._cache_root_override = Path(cache_root) if cache_root else None
        self._parser = PyMuPDF4LLMParser()

    def _cache_root(self) -> Path:
        return self._cache_root_override or Path(settings.PARSE_CACHE_ROOT)

    def active_engine(self) -> str:
        return self._parser.name

    def supports(self, source_path: str | Path) -> bool:
        suffix = Path(source_path).suffix.lower()
        return suffix in self._parser.supported_formats()

    def parse(
        self,
        source_path: str | Path,
        *,
        on_output: Callable[[str], None] | None = None,
    ) -> ParsedDocument:
        source = Path(source_path)
        if not source.is_file():
            raise ParserError(f"File to parse not found: {source}")
        if not self.supports(source):
            raise ParserError(f"Unsupported file format: {source.suffix or source.name}")

        config = self._parser.resolve_config()
        signature = self._parser.signature(config).hash()
        source_hash = cache.source_hash_from_path(source)
        cache_root = self._cache_root()
        hit = cache.lookup(cache_root, source_hash, signature)
        if hit is not None:
            markdown, blocks, pages, asset_dir = cache.load_ir(hit)
            pages_required = isinstance(self._parser, PyMuPDF4LLMParser) and config.page_chunks
            if (markdown.strip() or blocks or pages) and (
                not pages_required or pages is not None
            ):
                logger.info("Parse cache hit for %s (%s)", source.name, signature)
                return ParsedDocument(
                    markdown=markdown,
                    blocks=blocks,
                    pages=pages,
                    asset_dir=asset_dir,
                    source_hash=source_hash,
                    parser_signature=signature,
                    engine=self._parser.name,
                    workdir=hit,
                )
            (hit / cache.MANIFEST_FILENAME).unlink(missing_ok=True)

        ready, reason = self._parser.is_ready(config)
        if not ready:
            raise ParserError(reason or "The parser is not ready.")
        workdir = cache.reserve(cache_root, source_hash, signature)
        completed = False
        try:
            self._parser.parse(source, workdir, config=config, on_output=on_output)
            markdown, blocks, pages, asset_dir = cache.load_ir(workdir)
            if not markdown.strip() and not blocks and not pages:
                raise ParserError(f"The parser produced no content for {source.name}.")
            if (
                isinstance(self._parser, PyMuPDF4LLMParser)
                and config.page_chunks
                and pages is None
            ):
                raise ParserError("The parser did not preserve page boundaries.")
            cache.write_manifest(
                workdir,
                {
                    "engine": self._parser.name,
                    "signature": signature,
                    "source_hash": source_hash,
                    "source_name": source.name,
                },
            )
            parsed = ParsedDocument(
                markdown=markdown,
                blocks=blocks,
                pages=pages,
                asset_dir=asset_dir,
                source_hash=source_hash,
                parser_signature=signature,
                engine=self._parser.name,
                workdir=workdir,
            )
            completed = True
            return parsed
        finally:
            if not completed:
                cache.cleanup_failed(workdir)


_service: ParseService | None = None


def get_parse_service() -> ParseService:
    global _service
    if _service is None:
        _service = ParseService()
    return _service


__all__ = ["ParseService", "get_parse_service"]
