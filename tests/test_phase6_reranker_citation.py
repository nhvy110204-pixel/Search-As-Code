from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app.schemas.dto.search import SearchRequest
from app.services.rag.citation_manager import CitationManager
from app.services.rag.reranker import SearchHit, clear_reranker_cache, rerank_hits
from app.services.search.search_service import SearchService


def _hit(index: int, *, project_id: str | None = None) -> SearchHit:
    document_id = str(uuid4())
    chunk_id = str(uuid4())
    return SearchHit(
        embedding_id=str(uuid4()),
        document_id=document_id,
        project_id=project_id or str(uuid4()),
        chunk_id=chunk_id,
        content=f"candidate {index}",
        retrieval_score=0.1 * index,
        page_index=index % 2,
        page_number=index % 2 + 1,
        source_digest="a" * 64,
    )


@pytest.fixture(autouse=True)
def clear_cache() -> None:
    clear_reranker_cache()


def test_reranker_empty_query_and_candidates() -> None:
    candidates = [_hit(1), _hit(2)]
    assert rerank_hits("", candidates, top_k=1) == candidates[:1]
    assert rerank_hits("query", [], top_k=2) == []


def test_reranker_orders_with_sigmoid_and_preserves_retrieval_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Model:
        def predict(self, pairs, batch_size):
            assert len(pairs) == 2
            return [-8.0, 8.0]

    monkeypatch.setattr(
        "app.services.rag.reranker._load_model",
        lambda name: Model(),
    )
    candidates = [_hit(1), _hit(2)]
    ranked = rerank_hits("query", candidates, top_k=2, model_name="fake")

    assert ranked[0].content == "candidate 2"
    assert ranked[0].rerank_score > 0.99
    assert ranked[1].rerank_score < 0.01
    assert ranked[0].retrieval_score == candidates[1].retrieval_score


def test_reranker_duplicate_malformed_output_and_failure_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    candidate = _hit(1)
    class BadModel:
        def predict(self, pairs, batch_size):
            return [float("nan"), 1.0]

    monkeypatch.setattr("app.services.rag.reranker._load_model", lambda name: BadModel())
    with caplog.at_level("WARNING"):
        result = rerank_hits("query", [candidate, candidate], top_k=2, model_name="bad")
    assert result == [candidate]
    assert "Reranker scoring failed" in caplog.text


def test_reranker_missing_dependency_falls_back_with_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    candidates = [_hit(1)]
    monkeypatch.setattr(
        "app.services.rag.reranker._load_model",
        lambda name: (_ for _ in ()).throw(ImportError("missing")),
    )
    with caplog.at_level("WARNING"):
        result = rerank_hits("query", candidates, top_k=1, model_name="missing")
    assert result == candidates
    assert "dependency unavailable" in caplog.text


def test_reranker_cache_hit_and_bounded_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class Model:
        def predict(self, pairs, batch_size):
            return [1.0] * len(pairs)

    def loader(name):
        calls.append(name)
        return Model()

    monkeypatch.setattr("app.services.rag.reranker.settings.RERANKER_CACHE_SIZE", 1)
    candidate = _hit(1)
    rerank_hits("query", [candidate], top_k=1, model_name="one", loader=loader)
    rerank_hits("query", [candidate], top_k=1, model_name="one", loader=loader)
    rerank_hits("query", [candidate], top_k=1, model_name="two", loader=loader)
    rerank_hits("query", [candidate], top_k=1, model_name="one", loader=loader)
    assert calls == ["one", "two", "one"]


def test_reranker_concurrent_first_load_is_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    class Model:
        def predict(self, pairs, batch_size):
            return [1.0] * len(pairs)

    def loader(name):
        nonlocal calls
        calls += 1
        return Model()

    candidate = _hit(1)
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(
                rerank_hits,
                "query",
                [candidate],
                top_k=1,
                model_name="concurrent",
                loader=loader,
            )
            for _ in range(4)
        ]
        assert all(future.result() for future in futures)
    assert calls == 1


def test_citation_identity_is_deterministic_and_preview_safe() -> None:
    manager = CitationManager()
    hit = _hit(1)
    first = manager.build([hit])
    second = manager.build([hit])
    assert first == second
    citation_id, source_ref = next(iter(first.items()))
    assert citation_id == CitationManager.identity(hit)
    assert source_ref.page_index == 1
    assert "file_path" not in source_ref.model_dump()
    assert "storage_path" not in source_ref.model_dump()
    assert "source_digest=" in CitationManager.preview_url(source_ref)


def test_citation_skips_missing_identity_and_invalid_metadata(
    caplog: pytest.LogCaptureFixture,
) -> None:
    missing = _hit(1)
    invalid = SearchHit(
        embedding_id=str(uuid4()),
        document_id=str(uuid4()),
        project_id=str(uuid4()),
        chunk_id=None,
        content="content",
        retrieval_score=0.5,
    )
    with caplog.at_level("WARNING"):
        result = CitationManager().build([missing, invalid])
    assert len(result) == 1
    assert "without source identity" in caplog.text


class _Uow:
    def __init__(self, project_id):
        self.projects = SimpleNamespace(
            list_projects=lambda **kwargs: ([{"id": project_id}], 1)
        )
        self.documents = SimpleNamespace(
            get_active_documents=lambda limit, **kwargs: [],
            get_by_ids=lambda document_ids: [],
        )
        self.users = SimpleNamespace(get_multi=lambda **kwargs: [])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


class _Qdrant:
    def __init__(self, project_id, other_project_id):
        self.project_id = project_id
        self.other_project_id = other_project_id
        self.query_filter = None

    def search_vectors(self, **kwargs):
        self.query_filter = kwargs["query_filter"]
        return [
            {
                "embedding_id": uuid4(),
                "score": 0.9,
                "payload": {
                    "document_id": str(uuid4()),
                    "project_id": self.project_id,
                    "chunk_id": str(uuid4()),
                    "content": "fixture page content",
                    "page_index": 0,
                    "page_number": 99,
                    "asset_type": "table",
                    "image_refs": [],
                    "source_digest": "b" * 64,
                },
            },
            {
                "embedding_id": uuid4(),
                "score": 0.99,
                "payload": {
                    "document_id": str(uuid4()),
                    "project_id": self.other_project_id,
                    "chunk_id": str(uuid4()),
                    "content": "private project content",
                },
            },
        ]


def test_search_qdrant_rerank_citation_and_project_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = Path(__file__).parent / "fixtures" / "documents" / "phase4_page_aware_sample.pdf"
    import fitz

    with fitz.open(fixture) as document:
        fixture_text = document[0].get_text().strip()
    assert fixture_text
    project_id = str(uuid4())
    other_project_id = str(uuid4())
    qdrant = _Qdrant(project_id, other_project_id)
    def search_vectors(**kwargs):
        qdrant.query_filter = kwargs["query_filter"]
        return [
        {
            "embedding_id": uuid4(),
            "score": 0.9,
            "payload": {
                "document_id": str(uuid4()),
                "project_id": project_id,
                "chunk_id": str(uuid4()),
                "content": fixture_text,
                "page_index": 0,
                "page_number": 99,
                "crop": [0.0, 0.0, 1.0, 1.0],
                "asset_type": "text",
                "image_refs": [],
                "source_digest": "b" * 64,
            },
        }
        ]

    qdrant.search_vectors = search_vectors
    embedding = SimpleNamespace(embed_text=lambda query: [0.1, 0.2])
    service = SearchService(
        lambda: _Uow(project_id),
        embedding_service=embedding,
        qdrant=qdrant,
    )
    monkeypatch.setattr("app.services.search.search_service.rerank_hits", lambda query, hits, top_k: hits[:top_k])
    monkeypatch.setattr("app.services.search.search_service.settings.RERANKER_ENABLED", True)

    result = service.search_knowledge(
        SearchRequest(query="fixture", limit=5),
        SimpleNamespace(id=uuid4(), email="user@example.com"),
    )

    assert len(result.results) == 1
    item = result.results[0]
    assert item.asset_type == "text"
    assert item.page_index == 0
    assert item.page_number == 1
    assert item.source_ref is not None
    assert item.citation_id is not None
    assert "source-preview" in item.source_url
    assert "file_path" not in item.model_dump()
    assert "storage_path" not in item.model_dump()
    assert "file_content" not in item.model_dump()
    assert qdrant.query_filter is not None
