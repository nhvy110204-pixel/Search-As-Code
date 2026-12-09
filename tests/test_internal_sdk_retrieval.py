from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest

from app.api.controllers import internal_sdk
from app.sdk.types import SearchHit


@pytest.mark.anyio
async def test_vietnamese_weak_retrieval_adds_translated_results(monkeypatch):
    project_id = uuid4()
    context = SimpleNamespace(project_id=project_id, task_id=uuid4(), user_id=uuid4())
    weak_hit = SearchHit(id="weak", title="Other page", content="Unrelated", score=0.30)
    relevant_hit = SearchHit(id="relevant", title="Python Programming.pdf", content="Variables are defined with the assignment operator.", score=0.65)
    retrieve = AsyncMock(side_effect=[[weak_hit], [relevant_hit]])
    translate = AsyncMock(return_value=("Which operator defines variables in Python?", 20, 9))

    monkeypatch.setattr(internal_sdk, "_context_manager", lambda _context: nullcontext())
    monkeypatch.setattr(internal_sdk, "backend_retrieve", retrieve)
    monkeypatch.setattr(internal_sdk, "_record_embedding_usage", AsyncMock(return_value=0.0))
    monkeypatch.setattr(internal_sdk, "_resolve_user_keys", lambda *_: {})
    monkeypatch.setattr(internal_sdk, "_llm_response", translate)
    monkeypatch.setattr(internal_sdk, "_record_llm_usage", AsyncMock(return_value=0.0))
    internal_sdk._translated_query_cache.clear()

    result = await internal_sdk.retrieve(
        internal_sdk.RetrieveRequest(query="biến trong Python được định nghĩa bằng toán tử nào?", limit=5),
        context,
        SimpleNamespace(),
    )

    assert [item["id"] for item in result] == ["relevant", "weak"]
    assert retrieve.await_args_list[1].args[0] == "Which operator defines variables in Python?"
    translate.assert_awaited_once()
    assert internal_sdk._translated_query_cache[(str(project_id), "biến trong python được định nghĩa bằng toán tử nào?")]
    internal_sdk._translated_query_cache.clear()


@pytest.mark.anyio
async def test_vietnamese_strong_retrieval_skips_translation(monkeypatch):
    hit = SearchHit(id="relevant", title="Python Programming.pdf", content="assignment operator", score=0.70)
    retrieve = AsyncMock(return_value=[hit])
    translate = AsyncMock()

    monkeypatch.setattr(internal_sdk, "_context_manager", lambda _context: nullcontext())
    monkeypatch.setattr(internal_sdk, "backend_retrieve", retrieve)
    monkeypatch.setattr(internal_sdk, "_record_embedding_usage", AsyncMock(return_value=0.0))
    monkeypatch.setattr(internal_sdk, "_llm_response", translate)

    result = await internal_sdk.retrieve(
        internal_sdk.RetrieveRequest(query="Theo tài liệu, toán tử nào định nghĩa biến?", limit=5),
        SimpleNamespace(project_id=uuid4(), task_id=uuid4(), user_id=uuid4()),
        SimpleNamespace(),
    )

    assert len(result) == 1
    retrieve.assert_awaited_once()
    translate.assert_not_awaited()
