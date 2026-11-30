from pathlib import Path

import pytest

from app.config.settings import settings
from app.rag.parsing import cache
from app.rag.parsing.service import ParseService
from app.rag.parsing.signature import ParserSignature
from app.rag.parsing.types import ParserError


class FakeConfig:
    def __init__(self, value: str = "one") -> None:
        self.value = value


class FakeParser:
    name = "fake"

    def __init__(self, signature_value: str = "one") -> None:
        self.signature_value = signature_value
        self.parse_calls = 0

    def resolve_config(self) -> FakeConfig:
        return FakeConfig(self.signature_value)

    def supported_formats(self) -> frozenset[str]:
        return frozenset({".txt"})

    def signature(self, config: FakeConfig) -> ParserSignature:
        return ParserSignature.build("fake", "1", {"value": config.value})

    def is_ready(self, config: FakeConfig) -> tuple[bool, str | None]:
        return True, None

    def parse(self, source: Path, workdir: Path, *, config: FakeConfig, on_output=None) -> None:
        self.parse_calls += 1
        (workdir / f"{source.stem}.md").write_text(
            f"parsed:{source.read_text(encoding='utf-8')}",
            encoding="utf-8",
        )


def make_service(tmp_path: Path, parser: FakeParser) -> ParseService:
    service = ParseService(cache_root=tmp_path / "cache")
    service._parser = parser
    return service


def test_parse_cache_hit_does_not_parse_again(tmp_path: Path) -> None:
    source = tmp_path / "document.txt"
    source.write_text("same bytes", encoding="utf-8")
    parser = FakeParser()
    service = make_service(tmp_path, parser)

    first = service.parse(source)
    second = service.parse(source)

    assert first.markdown == "parsed:same bytes"
    assert second.workdir == first.workdir
    assert parser.parse_calls == 1


def test_corrupt_cache_manifest_is_invalidated_and_reparsed(tmp_path: Path) -> None:
    source = tmp_path / "document.txt"
    source.write_text("same bytes", encoding="utf-8")
    parser = FakeParser()
    service = make_service(tmp_path, parser)

    first = service.parse(source)
    manifest = first.workdir / cache.MANIFEST_FILENAME
    manifest.write_text("{not-json", encoding="utf-8")

    second = service.parse(source)

    assert second.markdown == "parsed:same bytes"
    assert parser.parse_calls == 2
    assert cache.is_ready(second.workdir)


def test_signature_change_uses_a_new_cache_entry(tmp_path: Path) -> None:
    source = tmp_path / "document.txt"
    source.write_text("same bytes", encoding="utf-8")
    parser = FakeParser("one")
    service = make_service(tmp_path, parser)

    first = service.parse(source)
    parser.signature_value = "two"
    second = service.parse(source)

    assert first.parser_signature != second.parser_signature
    assert first.workdir != second.workdir
    assert parser.parse_calls == 2


def test_missing_file_raises_parser_error(tmp_path: Path) -> None:
    service = make_service(tmp_path, FakeParser())

    with pytest.raises(ParserError, match="File to parse not found"):
        service.parse(tmp_path / "missing.txt")


def test_real_pdf_parser_and_configured_cache_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitz = pytest.importorskip("fitz")
    cache_root = tmp_path / "configured-cache"
    monkeypatch.setattr(settings, "PARSE_CACHE_ROOT", str(cache_root))

    pdf_path = tmp_path / "smoke.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "RAGFlash real parser smoke test")
    document.save(pdf_path)
    document.close()

    service = ParseService()
    first = service.parse(pdf_path)
    second = service.parse(pdf_path)

    assert first.markdown.strip()
    assert first.source_hash
    assert len(first.source_hash) == 64
    assert first.parser_signature
    assert first.engine == "pymupdf4llm"
    assert first.blocks
    assert all(block.get("page_index") == 0 for block in first.blocks if block.get("type") == "text")
    assert first.pages
    assert all(
        page["text"] == first.markdown[page["start"]:page["end"]]
        for page in first.pages
    )
    assert second.pages == first.pages
    assert second.workdir == first.workdir
    assert cache_root.is_dir()
