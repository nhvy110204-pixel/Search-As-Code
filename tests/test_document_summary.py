from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import pytest

from app.rag.ingestion.handlers.summary_handler import summary_handler
from app.rag.ingestion.pipeline_state import PipelineState
from app.sdk.low_level.retrieval import list_document_summaries
from app.config.settings import settings

summary_handler_module = import_module("app.rag.ingestion.handlers.summary_handler")


@pytest.mark.anyio
async def test_summary_handler_records_generated_summary_with_source_provenance(
    monkeypatch,
):
    source_digest = "a" * 64
    document = SimpleNamespace(
        markdown_content="Source document contents.",
        processing_metadata={
            "parser": {
                "source_hash": source_digest,
                "parser_signature": "parser-v1",
            }
        },
    )
    uow = SimpleNamespace(documents=SimpleNamespace(get=lambda _id: document))
    pipeline_state = PipelineState()
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="A real summary."))],
        usage=None,
    )
    monkeypatch.setattr(settings, "LITELLM_PROXY_KEY", "configured")
    monkeypatch.setattr(settings, "LITELLM_PROXY_URL", "https://proxy.invalid")
    monkeypatch.setattr(settings, "CHAT_MODEL_NAME", "test-model")
    monkeypatch.setattr(summary_handler_module, "AsyncOpenAI", Mock(return_value=object()))
    monkeypatch.setattr(
        summary_handler_module,
        "_call_summarizer_api",
        AsyncMock(return_value=response),
    )

    result = await summary_handler(uow, uuid4(), uuid4(), pipeline_state)

    assert result["global_summary"] == "A real summary."
    assert result["summary_metadata"] == {
        "status": "generated",
        "source_digest": source_digest,
        "parser_signature": "parser-v1",
        "model": "test-model",
    }


@pytest.mark.anyio
async def test_summary_handler_marks_missing_llm_configuration_as_placeholder(monkeypatch):
    document = SimpleNamespace(
        markdown_content="Source document contents.",
        processing_metadata={"parser": {"source_hash": "b" * 64}},
    )
    uow = SimpleNamespace(documents=SimpleNamespace(get=lambda _id: document))
    pipeline_state = PipelineState()
    monkeypatch.setattr(settings, "LITELLM_PROXY_KEY", "")

    result = await summary_handler(uow, uuid4(), uuid4(), pipeline_state)

    assert result["global_summary"] is None
    assert result["summary_metadata"]["status"] == "placeholder"
    assert result["summary_metadata"]["source_digest"] == "b" * 64


@pytest.mark.anyio
async def test_summary_handler_marks_provider_failure_without_placeholder_text(monkeypatch):
    document = SimpleNamespace(
        markdown_content="Source document contents.",
        processing_metadata={"parser": {"source_hash": "c" * 64}},
    )
    uow = SimpleNamespace(documents=SimpleNamespace(get=lambda _id: document))
    pipeline_state = PipelineState()
    monkeypatch.setattr(settings, "LITELLM_PROXY_KEY", "configured")
    monkeypatch.setattr(settings, "LITELLM_PROXY_URL", "https://proxy.invalid")
    monkeypatch.setattr(settings, "CHAT_MODEL_NAME", "test-model")
    monkeypatch.setattr(summary_handler_module, "AsyncOpenAI", Mock(return_value=object()))
    monkeypatch.setattr(
        summary_handler_module,
        "_call_summarizer_api",
        AsyncMock(side_effect=RuntimeError("provider failure with private details")),
    )

    result = await summary_handler(uow, uuid4(), uuid4(), pipeline_state)

    assert result["global_summary"] is None
    assert result["summary_metadata"]["status"] == "failed"
    assert "private details" not in str(result)


def test_document_summaries_are_project_scoped_and_digest_fresh(monkeypatch):
    project_id = uuid4()
    documents = [
        SimpleNamespace(
            id=uuid4(),
            file_name="fresh.pdf",
            status="ready",
            processing_metadata={
                "parser": {"source_hash": "a" * 64},
                "summary": {"status": "generated", "source_digest": "a" * 64},
                "global_summary": "Fresh summary.",
            },
        ),
        SimpleNamespace(
            id=uuid4(),
            file_name="stale.pdf",
            status="ready",
            processing_metadata={
                "parser": {"source_hash": "b" * 64},
                "summary": {"status": "generated", "source_digest": "old"},
                "global_summary": "Stale summary.",
            },
        ),
        SimpleNamespace(
            id=uuid4(),
            file_name="placeholder.pdf",
            status="ready",
            processing_metadata={
                "parser": {"source_hash": "c" * 64},
                "summary": {"status": "placeholder", "source_digest": "c" * 64},
            },
        ),
        SimpleNamespace(
            id=uuid4(),
            file_name="legacy.pdf",
            status="ready",
            processing_metadata={"global_summary": "Legacy summary."},
        ),
        SimpleNamespace(
            id=uuid4(),
            file_name="missing.pdf",
            status="ready",
            processing_metadata={},
        ),
    ]

    class Uow:
        def __enter__(self):
            self.documents = SimpleNamespace(
                get_multi=Mock(return_value=documents),
            )
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setenv("PROJECT_ID", str(project_id))
    monkeypatch.setattr(
        "app.sdk.low_level.retrieval.SessionLocal",
        Mock(return_value=Mock()),
    )
    monkeypatch.setattr("app.sdk.low_level.retrieval.UnitOfWork", lambda *_args, **_kwargs: Uow())

    summaries = list_document_summaries()

    by_title = {item["title"]: item for item in summaries}
    assert by_title["fresh.pdf"]["status"] == "generated"
    assert by_title["fresh.pdf"]["summary"] == "Fresh summary."
    assert by_title["stale.pdf"]["status"] == "stale"
    assert by_title["stale.pdf"]["summary"] is None
    assert by_title["placeholder.pdf"]["status"] == "placeholder"
    assert by_title["placeholder.pdf"]["summary"] is None
    assert by_title["legacy.pdf"]["status"] == "stale"
    assert by_title["legacy.pdf"]["summary"] is None
    assert by_title["missing.pdf"]["status"] == "missing"
    assert by_title["missing.pdf"]["summary"] is None
