import importlib
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock
from uuid import uuid4

from app.core.compression import compress_data
from app.rag.ingestion.pipeline_state import PipelineState
from app.rag.parsing.types import ParsedDocument, ParserError

parse_handler_module = importlib.import_module(
    "app.rag.ingestion.handlers.parse_handler"
)


def _document(content: bytes | None, compressed: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        file_name="sample.pdf",
        file_content=content,
        is_compressed=compressed,
        storage_path=None,
        markdown_content=None,
        processing_metadata={},
    )


class TestParseHandler(IsolatedAsyncioTestCase):
    async def test_parse_handler_parses_pdf_and_handles_compression(self) -> None:
        for compressed in (False, True):
            source = b"%PDF-1.7 mocked PDF"
            document = _document(
                compress_data(source) if compressed else source,
                compressed,
            )
            uow = SimpleNamespace(documents=Mock(), commit=Mock())
            uow.documents.get.return_value = document
            parser = Mock()
            parser.parse.return_value = ParsedDocument(
                markdown="# Parsed PDF",
                blocks=[{
                    "type": "text",
                    "text": "Parsed PDF",
                    "page_index": 0,
                    "file_path": "C:\\private.pdf",
                }],
                source_hash="source-hash",
                parser_signature="signature",
                engine="pymupdf4llm",
            )

            original = parse_handler_module.get_parse_service
            parse_handler_module.get_parse_service = lambda: parser
            try:
                state = PipelineState()
                state.parse.metadata["blocks"] = [
                    {"type": "text", "text": "stale", "page_index": 9}
                ]
                state.parse.metadata["pages"] = [
                    {"page_index": 9, "start": 0, "end": 5}
                ]
                result = await parse_handler_module.parse_handler(
                    uow, document.id, uuid4(), state
                )
            finally:
                parse_handler_module.get_parse_service = original

            parser.parse.assert_called_once()
            temporary_path = Path(parser.parse.call_args.args[0])
            self.assertFalse(temporary_path.exists())
            self.assertEqual(document.markdown_content, "# Parsed PDF")
            self.assertEqual(state.parse.metadata["parser_signature"], "signature")
            self.assertEqual(
                state.parse.metadata["blocks"][0]["page_index"],
                0,
            )
            self.assertNotIn("file_path", state.parse.metadata["blocks"][0])
            self.assertEqual(state.parse.metadata["pages"], [])
            self.assertEqual(
                document.processing_metadata["parser"]["source_hash"],
                "source-hash",
            )
            self.assertEqual(result["parser_engine"], "pymupdf4llm")

    async def test_parse_handler_propagates_parser_error_and_cleans_temp(self) -> None:
        document = _document(b"%PDF-1.7 mocked PDF")
        uow = SimpleNamespace(documents=Mock(), commit=Mock())
        uow.documents.get.return_value = document
        parser = Mock()
        parser.parse.side_effect = ParserError("PyMuPDF4LLM failed")

        original = parse_handler_module.get_parse_service
        parse_handler_module.get_parse_service = lambda: parser
        try:
            with self.assertRaisesRegex(ParserError, "PyMuPDF4LLM failed"):
                await parse_handler_module.parse_handler(
                    uow, document.id, uuid4(), PipelineState()
                )
        finally:
            parse_handler_module.get_parse_service = original

        temporary_path = Path(parser.parse.call_args.args[0])
        self.assertFalse(temporary_path.exists())
        uow.commit.assert_not_called()

    async def test_parse_handler_reads_storage_path_when_content_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "stored.pdf"
            source_path.write_bytes(b"%PDF-1.7 stored PDF")
            document = _document(None)
            document.storage_path = str(source_path)
            uow = SimpleNamespace(documents=Mock(), commit=Mock())
            uow.documents.get.return_value = document
            parser = Mock()
            parser.parse.return_value = ParsedDocument(
                markdown="# Stored PDF",
                source_hash="hash",
                parser_signature="sig",
                engine="pymupdf4llm",
            )

            original = parse_handler_module.get_parse_service
            parse_handler_module.get_parse_service = lambda: parser
            try:
                await parse_handler_module.parse_handler(
                    uow, document.id, uuid4(), PipelineState()
                )
            finally:
                parse_handler_module.get_parse_service = original

            temporary_path = Path(parser.parse.call_args.args[0])
            self.assertFalse(temporary_path.exists())
