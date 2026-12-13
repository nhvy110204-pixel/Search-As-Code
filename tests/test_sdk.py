import pytest
import asyncio
from uuid import uuid4
from unittest.mock import AsyncMock, patch, MagicMock
from app.sdk import RetrievalFilters, sdk
from app.sdk.types import SearchHit, ExtractionResult
from app.sdk.low_level.retrieval import _build_query_filter
from pydantic import ValidationError
from qdrant_client.http.models import MatchAny, MatchValue

# 1. Test utilities
def test_sdk_utilities():
    # Test flatten
    assert sdk.flatten([[1, 2], [3], [4, 5]]) == [1, 2, 3, 4, 5]
    
    # Test unique
    assert sdk.unique([1, 2, 2, 3, 1, 4]) == [1, 2, 3, 4]
    assert sdk.unique([{"a": 1}, {"a": 1}, {"b": 2}]) == [{"a": 1}, {"b": 2}]

    # Test join_result_fields
    hits = [
        SearchHit(id="1", title="T1", content="Content one"),
        SearchHit(id="2", title="T2", content="Content two")
    ]
    assert sdk.join_result_fields(hits, separator=" | ") == "Content one | Content two"
    
    # Test summarize
    text = "This is a very long text that we want to summarize using our simple character truncation helper."
    assert sdk.summarize(text, max_chars=10) == "This is a ..."

    # Test infer_vendor & official_vendor_advisory
    assert sdk.infer_vendor("This is a vulnerability in Apple Kernel.") == "apple"
    assert sdk.official_vendor_advisory("https://support.apple.com/en-us/HT213841") is True
    assert sdk.official_vendor_advisory("https://malicious-site.com/exploit") is False

# 2. Test transform primitives
def test_sdk_transforms():
    # Test chunk
    text = "Paragraph 1\n\nParagraph 2\n\nParagraph 3"
    chunks = sdk.chunk(text, strategy="paragraph", size=20)
    assert len(chunks) == 3
    assert chunks[0] == "Paragraph 1"
    
    # Test parse_field
    hit = SearchHit(
        id="cve-123",
        title="CVE Info",
        content="Severity is CRITICAL, CVE-2023-38606 is verified. Published on 2023-07-24."
    )
    assert sdk.parse_field(hit, "cve_id") == "CVE-2023-38606"
    assert sdk.parse_field(hit, "severity") == "critical"
    assert sdk.parse_field(hit, "published_date") == "2023-07-24"

    # Test K-Means clustering (pure python)
    items = ["A", "B", "C", "D"]
    vectors = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]
    clusters = sdk.cluster(items, vectors, n_clusters=2)
    assert len(clusters) == 2
    # Check that similar vectors are grouped together
    assert ("A" in clusters[0] and "B" in clusters[0]) or ("A" in clusters[1] and "B" in clusters[1])

# 3. Test low-level processing primitives
def test_sdk_processing():
    # Test rank
    hits = [
        SearchHit(id="1", content="H1", score=0.5),
        SearchHit(id="2", content="H2", score=0.9),
        SearchHit(id="3", content="H3", score=0.7)
    ]
    ranked = sdk.rank(hits, top_k=2)
    assert len(ranked) == 2
    assert ranked[0].id == "2"
    assert ranked[1].id == "3"

    # Test dedupe
    items = [{"url": "abc", "val": 1}, {"url": "def", "val": 2}, {"url": "abc", "val": 3}]
    deduped = sdk.dedupe(items, key="url")
    assert len(deduped) == 2
    assert deduped[0]["val"] == 1
    assert deduped[1]["val"] == 2

def test_sdk_check_facets():
    hits = [
        SearchHit(
            id="emb-1",
            content="Sáng: Từ 8:30 đến 12:00. Chiều: Từ 13:00 đến 17:30.",
            metadata={"chunk_id": "chunk-a"},
        ),
        SearchHit(
            id="emb-2",
            content="Nghỉ trưa từ 12:00 đến 13:00. Nghỉ hàng tuần thứ Bảy và Chủ nhật.",
            metadata={"chunk_id": "chunk-b"},
        ),
    ]
    result = sdk.check_facets(
        [
            "sáng từ 8:30 đến 12:00",
            "nghỉ hàng tuần thứ bảy chủ nhật",
            "nghỉ phép năm 30 ngày",
        ],
        hits,
    )
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["covered"] == [
        "sáng từ 8:30 đến 12:00",
        "nghỉ hàng tuần thứ bảy chủ nhật",
    ]
    assert result["missing"] == ["nghỉ phép năm 30 ngày"]
    assert result["facets"][0]["hit_ids"] == ["chunk-a"]
    assert result["facets"][1]["hit_ids"] == ["chunk-b"]
    assert "phep" in result["facets"][2]["missing_terms"]
    # No facets -> nothing missing.
    assert sdk.check_facets([], hits)["coverage"] == 1.0


def test_extract_outline_headings():
    from app.sdk.low_level.retrieval import _extract_outline_headings

    content = (
        "## **Điều 5. Thời giờ làm việc và nghỉ ngơi**\n"
        "1. Thời giờ làm việc như sau:\n"
        "**2. Thời giờ nghỉ ngơi:**\n"
        "Điều 7. Nghỉ phép năm\n"
        "Người lao động được nghỉ phép năm.\n"
    )
    headings = _extract_outline_headings(content)
    assert headings == [
        {"title": "Điều 5. Thời giờ làm việc và nghỉ ngơi", "level": 1},
        {"title": "2. Thời giờ nghỉ ngơi:", "level": 2},
        {"title": "Điều 7. Nghỉ phép năm", "level": 1},
    ]


@pytest.mark.anyio
@patch("app.core.qdrant.qdrant_manager.search_vectors")
@patch("app.rag.embeddings.manager.EmbeddingManager.get_provider")
async def test_sdk_low_level_retrieval(mock_get_provider, mock_search_vectors, tmp_path):
    # Mock embedding provider
    mock_provider = MagicMock()
    mock_provider.embed_text = MagicMock(return_value=[0.1, 0.2, 0.3])
    mock_get_provider.return_value = mock_provider

    # Mock Qdrant results
    first_result = {
            "embedding_id": "cve-1",
            "score": 0.99,
            "payload": {
                "title": "Mock CVE Title",
                "content": "Mock CVE content detail",
                "url": "https://example.com/cve-1",
                "document_id": "doc-123",
                "project_id": "proj-456",
                "chunk_index": 0,
                "chunk_id": "chunk-uuid",
                "source_digest": "a" * 64,
                "page_index": 0,
                "page_number": 99,
                "crop": [0.0, 0.0, 1.0, 1.0],
                "parser_signature": "phase7-test-parser",
                "asset_type": "table",
                "image_refs": ["figure-1"],
                "source_schema_version": 1,
            }
        }
    mock_search_vectors.return_value = [
        first_result,
        {**first_result, "embedding_id": "cve-2"},
        {**first_result, "embedding_id": "cve-3"},
    ]

    # Test retrieve (index source)
    hits = await sdk.retrieve("CVE-2023-38606 apple kernel", source="index", limit=2)
    assert len(hits) == 2
    # Hybrid retrieval fetches a wider candidate pool, then returns only `limit`
    # fused hits so lexical matches can enter the final ranking.
    assert mock_search_vectors.call_args.kwargs["limit"] == 20
    assert hits[0].id == "cve-1"
    assert "Mock CVE Title" in hits[0].title
    assert hits[0].metadata["chunk_id"] == "chunk-uuid"
    assert hits[0].metadata["source_digest"] == "a" * 64
    assert hits[0].metadata["page_index"] == 0
    assert hits[0].metadata["page_number"] == 1
    assert hits[0].metadata["crop"] == [0.0, 0.0, 1.0, 1.0]
    assert hits[0].metadata["parser_signature"] == "phase7-test-parser"
    assert hits[0].metadata["asset_type"] == "table"
    assert hits[0].metadata["image_refs"] == ["figure-1"]

    # Test that source="web" redirects to "index"
    hits_web = await sdk.retrieve("CVE-2023-38606 apple kernel", source="web", limit=2)
    assert len(hits_web) == 2
    assert hits_web[0].id == "cve-1"

    # Test fanout
    variants = [
        "CVE {q} details",
        "{q} kernel vulnerability"
    ]
    with patch("app.sdk.low_level.retrieval.retrieve", new_callable=AsyncMock) as mock_ret:
        mock_ret.return_value = [SearchHit(id="fan-1", title="F1", content="C1")]
        fanout_hits = await sdk.fanout(base_query="CVE-2023-38606", variants=variants)
        assert len(fanout_hits) > 0
        unique_ids = [h.id for h in fanout_hits]
        assert len(unique_ids) == len(set(unique_ids))


def test_retrieval_filter_translation_is_exact_and_project_scoped():
    project_id = str(uuid4())
    document_id = str(uuid4())
    query_filter = _build_query_filter(
        project_id,
        RetrievalFilters(
            document_id=document_id,
            asset_type="diagram_image",
            page_number=[3, 4, 5],
        ),
    )

    assert len(query_filter.must) == 4
    by_key = {condition.key: condition for condition in query_filter.must}
    assert by_key["project_id"].match == MatchValue(value=project_id)
    assert by_key["document_id"].match == MatchValue(value=document_id)
    assert by_key["asset_type"].match == MatchValue(value="diagram_image")
    assert by_key["page_index"].match == MatchAny(any=[2, 3, 4])

    single = _build_query_filter(None, RetrievalFilters(page_number=3))
    assert single.must[0].key == "page_index"
    assert single.must[0].match == MatchValue(value=2)
    assert _build_query_filter(None, None) is None


@pytest.mark.parametrize(
    "filters",
    [
        {"asset_type": "unknown"},
        {"page_number": 0},
        {"page_number": -1},
        {"page_number": True},
        {"page_number": "3"},
        {"page_number": []},
        {"page_number": [3, False]},
        {"unsupported": "value"},
        {"asset_type": None},
        {"document_id": "not-a-uuid"},
    ],
)
@pytest.mark.anyio
async def test_invalid_retrieve_filters_fail_before_embedding_or_qdrant(filters):
    with (
        patch("app.rag.embeddings.manager.EmbeddingManager.get_provider") as get_provider,
        patch("app.core.qdrant.qdrant_manager.search_vectors") as search_vectors,
    ):
        with pytest.raises((ValidationError, ValueError)):
            await sdk.retrieve("valid query", filters=filters)
        get_provider.assert_not_called()
        search_vectors.assert_not_called()


@pytest.mark.anyio
async def test_retrieve_validates_query_limit_and_project_id_before_embedding(monkeypatch):
    with (
        patch("app.rag.embeddings.manager.EmbeddingManager.get_provider") as get_provider,
        patch("app.core.qdrant.qdrant_manager.search_vectors") as search_vectors,
    ):
        with pytest.raises(ValueError):
            await sdk.retrieve("  ")
        with pytest.raises(ValueError):
            await sdk.retrieve("query", limit=0)
        monkeypatch.setenv("PROJECT_ID", "not-a-uuid")
        with pytest.raises(ValueError):
            await sdk.retrieve("query")
        get_provider.assert_not_called()
        search_vectors.assert_not_called()


@pytest.mark.anyio
async def test_retrieve_combines_project_and_filters_in_real_qdrant_filter(monkeypatch):
    project_id = str(uuid4())
    monkeypatch.setenv("PROJECT_ID", project_id)
    provider = MagicMock()
    provider.embed_text.return_value = [0.1, 0.2]
    with (
        patch("app.rag.embeddings.manager.EmbeddingManager.get_provider", return_value=provider),
        patch("app.core.qdrant.qdrant_manager.search_vectors", return_value=[]) as search_vectors,
        patch("app.sdk.low_level.retrieval.SessionLocal") as session_local,
        patch("app.sdk.low_level.retrieval.UnitOfWork") as uow_type,
    ):
        session = MagicMock()
        session_local.return_value = session
        uow = MagicMock()
        uow.documents.get_multi.return_value = []
        uow_type.return_value.__enter__.return_value = uow

        assert await sdk.retrieve(
            "fixture page",
            filters={"asset_type": "table", "page_number": 4},
        ) == []

    query_filter = search_vectors.call_args.kwargs["query_filter"]
    by_key = {condition.key: condition for condition in query_filter.must}
    assert by_key["project_id"].match == MatchValue(value=project_id)
    assert by_key["asset_type"].match == MatchValue(value="table")
    assert by_key["page_index"].match == MatchValue(value=3)

@pytest.mark.anyio
@patch("app.rag.embeddings.manager.EmbeddingManager.get_provider")
async def test_sdk_low_level_embed(mock_get_provider):
    # Mock embedding provider
    mock_provider = MagicMock()
    mock_provider.embed_texts = MagicMock(return_value=[[0.1, 0.2, 0.3]])
    mock_get_provider.return_value = mock_provider

    res = await sdk.embed(["test text"])
    assert res == [[0.1, 0.2, 0.3]]
    mock_provider.embed_texts.assert_called_once_with(["test text"])

# 4. Test high-level abstractions with LLM mocks
@pytest.mark.anyio
@patch("openai.resources.chat.completions.AsyncCompletions.create", new_callable=AsyncMock)
async def test_sdk_high_level_llm(mock_chat_create):
    # Mock OpenAI response for extract_single / query_llm
    mock_choice = MagicMock()
    mock_choice.message.content = '{"cve": "CVE-2023-38606", "vendor": "Apple"}'
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    mock_chat_create.return_value = mock_resp

    # Test query_llm
    res_query = await sdk.llm.query_llm("test prompt")
    assert "CVE-2023-38606" in res_query

    # Test extract_many
    items = [{"raw_text": "Apple kernel CVE-2023-38606 patched in iOS 16.6"}]
    schema = {"type": "object", "properties": {"cve": {"type": "string"}}}
    extracted = await sdk.llm.extract_many(items, "Extract CVE info", schema=schema)
    assert len(extracted) == 1
    assert extracted[0]["matches"] is True
    assert extracted[0]["data"]["cve"] == "CVE-2023-38606"

@pytest.mark.anyio
@patch("app.sdk.low_level.retrieval.retrieve", new_callable=AsyncMock)
@patch("app.sdk.high_level.llm.LLMSDK.query_llm", new_callable=AsyncMock)
async def test_sdk_high_level_search(mock_query_llm, mock_retrieve):
    # Mock LLM query refinement
    mock_query_llm.return_value = "apple support CVE-2023-38606"

    # Mock retrieve output
    mock_hit = SearchHit(
        id="cve-1",
        title="Mock CVE Title",
        content="Mock CVE content detail",
        url="https://example.com/cve-1"
    )
    mock_retrieve.return_value = [mock_hit]

    # Test web_many
    queries = [{"query": "CVE-2023-38606"}, {"query": "apple kernel exploit"}]
    many_results = await sdk.search.web_many(queries, limit_per_query=2)
    assert len(many_results) == 2
    assert len(many_results[0]) > 0
    assert many_results[0][0].id == "cve-1"

    # Test deep_search
    deep_results = await sdk.search.deep_search("CVE-2023-38606", depth=2)
    assert len(deep_results) > 0
    assert deep_results[0].id == "cve-1"
    # Refinement LLM call is invoked
    mock_query_llm.assert_called_once()
