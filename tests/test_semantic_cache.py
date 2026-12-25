import uuid
import json
import asyncio
import pytest
from unittest.mock import MagicMock, patch
from app.services.chat.semantic_cache import (
    SemanticCacheManager,
    semantic_query_hash,
    should_cache_answer,
)
from app.shared.enums import CitationValidationStatus
from qdrant_client.models import PointIdsList
from app.core.qdrant import qdrant_manager

# Thiết lập Mock Redis cục bộ cho kiểm thử
class MockRedis:
    def __init__(self):
        self.store = {}
        self.ttls = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None, nx=False):
        if nx and key in self.store:
            return None
        self.store[key] = value
        if ex:
            self.ttls[key] = ex
        return True

    def setex(self, key, ttl, value):
        self.store[key] = value
        self.ttls[key] = ttl
        return True

    def exists(self, key):
        return 1 if key in self.store else 0

    def delete(self, key):
        if key in self.store:
            del self.store[key]
            if key in self.ttls:
                del self.ttls[key]
            return 1
        return 0


# Giả lập cho Qdrant client
class MockQdrantClient:
    def __init__(self):
        self.collection_store = {}

    def upsert(self, collection_name, points):
        if collection_name not in self.collection_store:
            self.collection_store[collection_name] = []
        self.collection_store[collection_name].extend(points)

    def delete(self, collection_name, points_selector):
        # Giả lập xóa hàng loạt
        if collection_name in self.collection_store:
            ids_to_delete = points_selector.points
            self.collection_store[collection_name] = [
                p for p in self.collection_store[collection_name]
                if p.id not in ids_to_delete
            ]

    def scroll(self, collection_name, limit=100, with_payload=True, with_vectors=False, offset=None):
        points = self.collection_store.get(collection_name, [])
        return points, None


def test_semantic_cache_stampede_protection():
    """
    Kiểm nghiệm cơ chế chống Cache Stampede bằng lock của Semantic Cache.
    """
    # 1. Khởi tạo mock cho Redis và Qdrant
    mock_redis = MockRedis()
    mock_qdrant = MockQdrantClient()

    # Lưu lại client cũ để restore sau test
    old_client = qdrant_manager._client
    qdrant_manager._client = mock_qdrant

    try:
        with patch("app.services.core.redis_service.redis_cache_service.redis", mock_redis), \
             patch("app.core.qdrant.qdrant_manager.search_vectors", return_value=[]), \
             patch("app.core.qdrant.qdrant_manager.upsert_vector") as mock_upsert, \
             patch("app.rag.embeddings.manager.EmbeddingManager.get_provider") as mock_embed_provider:

            # Giả lập sinh embedding
            mock_provider = MagicMock()
            mock_provider.embed_text.return_value = [0.1] * 1536
            mock_embed_provider.return_value = mock_provider

            manager = SemanticCacheManager()
            query = "Học Python có khó không?"
            language = "vi"
            query_hash = semantic_query_hash(query, language)
            redis_key, lock_key = manager._keys(query_hash, None, language)

            async def run_stampede_flow():
                # 2. Request thứ nhất gọi get_or_lock -> Trượt cache (Cache Miss) và giành được lock
                cached_data, lock_acquired = await manager.get_or_lock(query, language=language)
                assert cached_data is None
                assert lock_acquired is True
                assert mock_redis.exists(lock_key) == 1

                # 3. Request thứ hai gọi đồng thời get_or_lock cho cùng câu hỏi
                # Giả lập tiến trình thứ nhất lưu cache thành công sau 0.2s
                async def mock_first_request_success():
                    await asyncio.sleep(0.2)
                    # Giả lập Celery worker lưu cache đồng bộ và nhả lock
                    manager.save_sync(
                        query,
                        "Không khó, rất dễ học!",
                        10,
                        20,
                        query_hash,
                        language=language,
                        citations=[{"evidence_index": 1}],
                        citation_evidence=[{"evidence_id": "cit-123456789012345678901234"}],
                    )

                # Chạy đồng thời request thứ 2 và quá trình hoàn tất của request thứ 1
                async def mock_second_request():
                    cached_data_2, lock_acquired_2 = await manager.get_or_lock(query, language=language)
                    return cached_data_2, lock_acquired_2

                results = await asyncio.gather(
                    mock_first_request_success(),
                    mock_second_request()
                )

                cached_data_2, lock_acquired_2 = results[1]

                # Kiểm tra request thứ 2 trúng cache (Cache Hit) sau khi đợi lock giải phóng
                assert cached_data_2 is not None
                assert cached_data_2["content"] == "Không khó, rất dễ học!"
                assert lock_acquired_2 is False
                assert mock_redis.exists(lock_key) == 0  # Lock đã được giải phóng

            asyncio.run(run_stampede_flow())
    finally:
        qdrant_manager._client = old_client


def test_should_cache_answer_only_allows_fully_supported_non_refusals():
    assert should_cache_answer("SUPPORTED", "Câu trả lời có trích dẫn [1].")
    assert should_cache_answer(CitationValidationStatus.SUPPORTED, "Answer [1].")
    assert not should_cache_answer("PARTIALLY_SUPPORTED", "Partial answer [1].")
    assert not should_cache_answer("UNSUPPORTED", "Answer [1].")
    assert not should_cache_answer(None, "Answer [1].")
    refusal = "Mình chưa thể xác minh câu trả lời từ tài liệu của dự án."
    assert not should_cache_answer("SUPPORTED", refusal)


def test_cache_rejects_entries_written_before_beneficiary_validation_rules():
    old_payload = {
        "cache_version": "v2",
        "language": "vi",
        "mode": "normal",
        "query": "sinh nghỉ được mấy ngày ạ",
        "content": "Câu trả lời cũ [8].",
        "citations": [{"evidence_index": 8}],
        "citation_evidence": [{"evidence_id": "cit-123456789012345678901234"}],
        "citation_overall_status": "SUPPORTED",
    }

    assert not SemanticCacheManager._usable_payload(
        old_payload,
        "sinh nghỉ được mấy ngày ạ",
        "vi",
        "normal",
    )


def test_save_sync_skips_partial_and_refusal_answers():
    mock_redis = MockRedis()
    with patch("app.services.core.redis_service.redis_cache_service.redis", mock_redis), \
         patch("app.core.qdrant.qdrant_manager.upsert_vector") as mock_upsert, \
         patch("app.rag.embeddings.manager.EmbeddingManager.get_provider") as mock_embed:
        provider = MagicMock()
        provider.embed_text.return_value = [0.1] * 1536
        mock_embed.return_value = provider
        manager = SemanticCacheManager()
        base = dict(
            query="Python là gì?",
            prompt_tokens=1,
            completion_tokens=2,
            language="vi",
            citations=[{"evidence_index": 1}],
            citation_evidence=[{"evidence_id": "cit-123456789012345678901234"}],
        )
        manager.save_sync(
            content="Câu trả lời một phần [1].",
            citation_overall_status="PARTIALLY_SUPPORTED",
            **base,
        )
        manager.save_sync(
            content="Mình chưa thể xác minh câu trả lời từ tài liệu của dự án.",
            citation_overall_status="SUPPORTED",
            **base,
        )
        assert mock_redis.store == {}
        mock_upsert.assert_not_called()


def test_save_sync_supported_writes_project_and_status_into_payload():
    mock_redis = MockRedis()
    project_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())
    with patch("app.services.core.redis_service.redis_cache_service.redis", mock_redis), \
         patch("app.core.qdrant.qdrant_manager.upsert_vector") as mock_upsert, \
         patch("app.rag.embeddings.manager.EmbeddingManager.get_provider") as mock_embed:
        provider = MagicMock()
        provider.embed_text.return_value = [0.1] * 1536
        mock_embed.return_value = provider
        manager = SemanticCacheManager()
        manager.save_sync(
            "Python là gì?",
            "Python là ngôn ngữ lập trình [1].",
            1,
            2,
            project_id=project_id,
            language="vi",
            user_id=user_id,
            citation_overall_status="SUPPORTED",
            citations=[{"evidence_index": 1}],
            citation_evidence=[{"evidence_id": "cit-123456789012345678901234"}],
        )
        (stored_key,) = list(mock_redis.store)
        payload = json.loads(mock_redis.store[stored_key])
        assert payload["project_id"] == project_id
        assert payload["user_id"] == user_id
        assert payload["citation_overall_status"] == "SUPPORTED"
        mock_upsert.assert_called_once()
        qdrant_payload = mock_upsert.call_args.kwargs["payload"]
        assert qdrant_payload["project_id"] == project_id
        assert qdrant_payload["citation_overall_status"] == "SUPPORTED"


def test_save_sync_persists_exact_cache_without_waiting_for_vector_index():
    mock_redis = MockRedis()
    with patch("app.services.core.redis_service.redis_cache_service.redis", mock_redis), \
         patch("app.core.qdrant.qdrant_manager.upsert_vector") as mock_upsert, \
         patch("app.rag.embeddings.manager.EmbeddingManager.get_provider") as mock_embed:
        manager = SemanticCacheManager()
        query = "sinh nghỉ được mấy ngày ạ"
        project_id = str(uuid.uuid4())
        assert manager.save_sync(
            query,
            "Câu trả lời đã được xác minh [8].",
            130,
            25,
            project_id=project_id,
            language="vi",
            citations=[{"evidence_index": 8}],
            citation_evidence=[{"evidence_id": "cit-123456789012345678901234"}],
            citation_overall_status="SUPPORTED",
            index_vector=False,
        )

        assert len(mock_redis.store) == 1
        mock_upsert.assert_not_called()
        mock_embed.assert_not_called()
        cached, lock_acquired = manager._get_or_lock_sync(query, project_id, "vi")
        assert cached is not None
        assert cached["prompt_tokens"] == 130
        assert cached["completion_tokens"] == 25
        assert lock_acquired is False


@pytest.mark.anyio
async def test_cache_is_exact_and_language_scoped():
    mock_redis = MockRedis()
    with patch("app.services.core.redis_service.redis_cache_service.redis", mock_redis), \
         patch("app.core.qdrant.qdrant_manager.upsert_vector"), \
         patch("app.rag.embeddings.manager.EmbeddingManager.get_provider") as mock_embed_provider:
        provider = MagicMock()
        provider.embed_text.return_value = [0.1] * 1536
        mock_embed_provider.return_value = provider
        manager = SemanticCacheManager()
        query = "Python tốt ở điểm nào?"
        query_hash = semantic_query_hash(query, "vi")

        assert await manager.get_or_lock(query, language="vi") == (None, True)
        manager.save_sync(
            query,
            "Python dễ đọc và có hệ sinh thái thư viện rộng.",
            12,
            14,
            query_hash,
            language="vi",
            citations=[{"evidence_index": 1}],
            citation_evidence=[{"evidence_id": "cit-123456789012345678901234"}],
        )

        cached, lock_acquired = await manager.get_or_lock(query, language="vi")
        assert cached is not None
        assert cached["language"] == "vi"
        assert cached["citations"] == [{"evidence_index": 1}]
        assert lock_acquired is False

        # Same text in another requested language and merely similar questions miss.
        english_cached, english_lock = await manager.get_or_lock(query, language="en")
        assert english_cached is None
        assert english_lock is True
        similar_cached, similar_lock = await manager.get_or_lock(
            "Python có ưu điểm gì?",
            language="vi",
        )
        assert similar_cached is None
        assert similar_lock is True


def test_semantic_cache_cleanup_orphans():
    """
    Kiểm nghiệm cơ chế dọn dẹp các vector mồ côi (orphans) hàng đêm.
    """
    mock_redis = MockRedis()
    mock_qdrant = MockQdrantClient()

    # Lưu lại client cũ để restore sau test
    old_client = qdrant_manager._client
    qdrant_manager._client = mock_qdrant

    try:
        with patch("app.services.core.redis_service.redis_cache_service.redis", mock_redis):
            manager = SemanticCacheManager()

            # Tạo 3 vector trong Qdrant
            # Vector 1: Trỏ tới khóa Redis còn hoạt động
            # Vector 2: Trỏ tới khóa Redis đã hết hạn (không tồn tại trong Redis)
            # Vector 3: Trỏ tới khóa Redis đã hết hạn (không tồn tại trong Redis)
            uuid_active = str(uuid.uuid4())
            uuid_orphan1 = str(uuid.uuid4())
            uuid_orphan2 = str(uuid.uuid4())

            # Ghi nhận khóa của Vector 1 hoạt động trên Redis
            mock_redis.set(f"semantic_cache:{uuid_active}", "Active Cache")

            # Mock PointStruct cho Qdrant scroll
            from qdrant_client.http.models import PointStruct
            point_active = PointStruct(id=uuid_active, vector=[0.1]*1536, payload={"redis_key": f"semantic_cache:{uuid_active}"})
            point_orphan1 = PointStruct(id=uuid_orphan1, vector=[0.1]*1536, payload={"redis_key": f"semantic_cache:{uuid_orphan1}"})
            point_orphan2 = PointStruct(id=uuid_orphan2, vector=[0.1]*1536, payload={"redis_key": f"semantic_cache:{uuid_orphan2}"})

            mock_qdrant.collection_store[manager.collection_name] = [
                point_active,
                point_orphan1,
                point_orphan2
            ]

            # Chạy tác vụ quét dọn mồ côi
            manager.cleanup_orphans()

            # Xác nhận chỉ có vector active còn lại, 2 vector mồ côi đã bị xóa
            remaining_points = mock_qdrant.collection_store[manager.collection_name]
            assert len(remaining_points) == 1
            assert remaining_points[0].id == uuid_active
    finally:
        qdrant_manager._client = old_client


@pytest.mark.anyio
async def test_semantic_cache_project_isolation():
    """
    Xác minh rằng hai dự án (project_id) khác nhau truy vấn cùng câu hỏi
    sẽ được lưu ở hai khóa Redis/Qdrant riêng biệt, không bị leak xuyên dự án.
    """
    mock_redis = MockRedis()
    mock_qdrant = MockQdrantClient()

    old_client = qdrant_manager._client
    qdrant_manager._client = mock_qdrant

    try:
        with patch("app.services.core.redis_service.redis_cache_service.redis", mock_redis), \
             patch("app.core.qdrant.qdrant_manager.search_vectors") as mock_search, \
             patch("app.rag.embeddings.manager.EmbeddingManager.get_provider") as mock_embed_provider:

            mock_provider = MagicMock()
            mock_provider.embed_text.return_value = [0.1] * 1536
            mock_embed_provider.return_value = mock_provider

            manager = SemanticCacheManager()
            query = "Cấu hình mạng VPN thế nào?"
            project_a = str(uuid.uuid4())
            project_b = str(uuid.uuid4())
            language = "vi"
            query_hash = semantic_query_hash(query, language)
            cache_key_a, lock_key_a = manager._keys(query_hash, project_a, language)
            _cache_key_b, lock_key_b = manager._keys(query_hash, project_b, language)

            # 1. Project A cache miss, acquire lock
            mock_search.return_value = [] # Không tìm thấy vector tương đồng cho Project A
            cached_data_a, lock_a = await manager.get_or_lock(query, project_id=project_a, language=language)
            assert cached_data_a is None
            assert lock_a is True

            # Kiểm tra xem lock có chứa project_id của A
            assert mock_redis.exists(lock_key_a) == 1

            # 2. Lưu cache cho Project A
            manager.save_sync(
                query,
                "Hướng dẫn VPN của dự án A",
                10,
                20,
                query_hash,
                project_id=project_a,
                language=language,
                citations=[{"evidence_index": 1}],
                citation_evidence=[{"evidence_id": "cit-123456789012345678901234"}],
            )
            assert mock_redis.exists(lock_key_a) == 0 # Đã nhả lock
            assert mock_redis.exists(cache_key_a) == 1 # Đã lưu cache

            # 3. Project B truy vấn cùng câu hỏi đó
            # Giả lập search_vectors trả về rỗng vì Qdrant filter project_id=project_b ngăn cản trả về cache của A
            mock_search.return_value = []
            cached_data_b, lock_b = await manager.get_or_lock(query, project_id=project_b, language=language)
            
            # Project B phải bị cache miss và giành được lock mới của riêng nó
            assert cached_data_b is None
            assert lock_b is True
            assert mock_redis.exists(lock_key_b) == 1

            # 4. Khi search_vectors cho Project A, nó trả về thông tin Qdrant trỏ tới cache của A
            mock_search.return_value = [{"payload": {"redis_key": cache_key_a}, "score": 0.99}]
            cached_data_a_hit, lock_a_hit = await manager.get_or_lock(query, project_id=project_a, language=language)
            assert cached_data_a_hit is not None
            assert cached_data_a_hit["content"] == "Hướng dẫn VPN của dự án A"
            assert cached_data_a_hit["citations"] == [{"evidence_index": 1}]
            assert lock_a_hit is False

    finally:
        qdrant_manager._client = old_client

