from app.services.rag.hybrid_retrieval import reciprocal_rank_fusion


def _hit(identity: str, content: str = "text", score: float = 0.5) -> dict:
    return {
        "embedding_id": identity,
        "score": score,
        "payload": {"chunk_id": identity, "content": content},
    }


def test_rrf_prefers_a_candidate_seen_in_both_retrievers():
    dense = [_hit("shared"), _hit("dense-only")]
    lexical = [_hit("lexical-only"), _hit("shared")]

    result = reciprocal_rank_fusion(dense, lexical, limit=3)

    assert result[0]["embedding_id"] == "shared"
    assert {item["embedding_id"] for item in result} == {"shared", "dense-only", "lexical-only"}
    assert all(0 < item["score"] <= 1 for item in result)


def test_rrf_uses_chunk_identity_when_embedding_id_is_missing():
    dense = [{"payload": {"chunk_id": "chunk-a", "content": "a"}, "score": 0.4}]
    lexical = [{"payload": {"chunk_id": "chunk-a", "content": "a"}, "score": 0.0}]

    result = reciprocal_rank_fusion(dense, lexical, limit=5)

    assert len(result) == 1
    assert result[0]["embedding_id"] == "chunk-a"

