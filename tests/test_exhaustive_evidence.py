"""Exhaustive evidence (SPEED_ACCURACY_PLAN slice D): small projects read whole.

The fake ``document.list`` / ``document.read`` tools are installed on the
real default registry (same pattern as tests/test_facet_grouping.py: fake
gateway + fake citation service), with ``document.read`` honouring the
real handler contract — ``offset_chunks``/``limit_chunks`` paging capped
at 20 chunks per call. A "hidden" chunk that top-k retrieval missed sits
on the second page of a 25-chunk document; only exhaustive loading can
put it in front of compose.
"""
from __future__ import annotations

import hashlib
import uuid

import pytest

from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools.catalog.document_read import DocumentListArgs, DocumentReadArgs
from app.services.agent.tools.contract import ToolDefinition, ToolMode, ToolResult
from app.services.agent.tools import facet_pipeline as facet_pipeline_module
from app.services.agent.tools.facet_pipeline import FacetPipeline
from tests.test_facet_grouping import (
    _FAKE_CONTENTS,
    _FakeCitationService,
    _FakeGateway,
    _FakePrepared,
)


# --------------------------------------------------------------------- fakes
class _AuditFake:
    rows = []

    @staticmethod
    async def record_start(**kwargs):
        row = {"id": uuid.uuid4(), **kwargs, "status": "started"}
        _AuditFake.rows.append(row)
        return row["id"]

    @staticmethod
    async def settle(call_id, **kwargs):
        return True


@pytest.fixture(autouse=True)
def _fake_audit(monkeypatch):
    _AuditFake.rows = []
    monkeypatch.setattr("app.services.agent.tools.registry.ToolCallAuditService", _AuditFake)


class _CapturingGateway(_FakeGateway):
    """Fake gateway that also records the compose prompts it receives."""

    def __init__(self, **kwargs):
        super().__init__(plan_payload={}, **kwargs)
        self.humans: list[str] = []

    async def stream(self, prepared, messages):
        self.humans.append(str(messages[1].content) if len(messages) > 1 else "")
        async for event in super().stream(prepared, messages):
            yield event


_PROJECT_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
DIRECTIVE = "What does the policy say about the hiddenove clause and the topk clause?"
FACET = "hiddenove clause"
HIDDEN_CONTENT = "hiddenove clause zzzhidden special term omega"


def _chunk_hit(content, *, document_id, page_number=1):
    chunk_id = uuid.uuid4()
    _FAKE_CONTENTS[str(chunk_id)] = content
    digest = hashlib.sha256(f"{chunk_id}:{content}".encode()).hexdigest()
    return {
        "id": str(chunk_id), "title": "doc.pdf", "content": content, "score": 0.5,
        "metadata": {
            "document_id": str(document_id), "chunk_id": str(chunk_id),
            "source_digest": digest, "page_index": page_number - 1,
            "page_number": page_number, "parser_signature": "test-parser",
            "crop": None, "project_id": str(_PROJECT_ID),
            "asset_type": "text", "image_refs": [],
        },
    }


class _FakeCatalog:
    """document.list/document.read stand-ins over fixed chunk lists."""

    def __init__(self, docs):
        # docs: list of (document_id, file_name, [hit, ...])
        self.docs = docs
        self.list_calls = 0
        self.read_calls: list[tuple[str, int, int]] = []

    def install(self, registry, *, list_error=False):
        docs = self.docs

        async def list_handler(ctx, args):
            self.list_calls += 1
            if list_error:
                raise RuntimeError("inventory boom")
            documents = [{
                "document_id": str(doc_id),
                "file_name": file_name,
                "status": "completed",
                "chunk_count": len(hits),
                "page_count": 1,
                "mime_type": "application/pdf",
            } for doc_id, file_name, hits in docs]
            return ToolResult(
                content="fake inventory",
                metadata={
                    "documents": documents,
                    "count": len(documents),
                    "total": len(documents),
                    "project_id": str(ctx.project_id),
                },
            )

        async def read_handler(ctx, args):
            self.read_calls.append((args.document_id, args.offset_chunks, args.limit_chunks))
            doc_id, file_name, hits = next(
                (d for d in docs if str(d[0]) == args.document_id), (None, "", [])
            )
            page = [dict(h) for h in hits[args.offset_chunks:args.offset_chunks + args.limit_chunks]]
            blocks = []
            for hit in page:
                meta = hit["metadata"]
                blocks.append(
                    f"[chunk_id={meta['chunk_id']} document_id={meta['document_id']} "
                    f"page={meta['page_number']} chunk_index=0 asset_type=text]\n"
                    f"{hit['content']}"
                )
            return ToolResult(
                content="\n\n".join(blocks),
                sources=page,
                metadata={
                    "chunks": page,
                    "sources": page,
                    "count": len(page),
                    "document_id": str(doc_id) if doc_id else None,
                    "file_name": file_name,
                    "project_id": str(ctx.project_id),
                },
            )

        registry.register(ToolDefinition(
            name="document.list", description="fake inventory",
            args_model=DocumentListArgs, handler=list_handler,
            timeout_s=10.0, mode=ToolMode.MODEL_CALLABLE, concurrency_safe=True,
        ))
        registry.register(ToolDefinition(
            name="document.read", description="fake read",
            args_model=DocumentReadArgs, handler=read_handler,
            timeout_s=15.0, mode=ToolMode.MODEL_CALLABLE, concurrency_safe=True,
        ))


def _big_catalog():
    """doc1 = top-k hit only; doc2 = 25 chunks with the hidden one at idx 23."""
    doc1_id, doc2_id = uuid.uuid4(), uuid.uuid4()
    topk_hit = _chunk_hit("topk clause ordinary text", document_id=doc1_id)
    hidden_hit = _chunk_hit(HIDDEN_CONTENT, document_id=doc2_id)
    doc2_hits = [
        hidden_hit if idx == 23 else _chunk_hit(f"filler chunk {idx}", document_id=doc2_id)
        for idx in range(25)
    ]
    catalog = _FakeCatalog([
        (doc1_id, "one.pdf", [topk_hit]),
        (doc2_id, "two.pdf", doc2_hits),
    ])
    return catalog, topk_hit, hidden_hit, doc2_id


async def _run(monkeypatch, gateway, hits, catalog, *, list_error=False):
    monkeypatch.setattr(
        "app.services.agent.tools.facet_pipeline.create_citation_evidence_service",
        lambda: _FakeCitationService(),
    )
    registry = build_default_registry()
    catalog.install(registry, list_error=list_error)
    pipeline = FacetPipeline(registry)
    orig_context = pipeline._context

    def _ctx_with_fake(st, config, *, tracker, evidence_registry):
        ctx = orig_context(st, config, tracker=tracker, evidence_registry=evidence_registry)
        ctx.prepared_call_factory = lambda caller: (gateway, _FakePrepared())
        return ctx

    pipeline._context = _ctx_with_fake  # type: ignore[method-assign]
    run_id = uuid.uuid4()
    state = {
        "task_id": str(run_id), "run_id": str(run_id),
        "directive": DIRECTIVE,
        "user_id": str(uuid.uuid4()), "project_id": str(_PROJECT_ID),
        "facets": [FACET],
        "selected_evidence": hits,
        "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 1, "current_turn": 1,
        "evidence_reuse_approved": False, "history_evidence": [],
        "state_dir": "", "evidence_dir": "",
    }
    return await pipeline.run(state, config={"configurable": {}})


# --------------------------------------------------------------------- tests
@pytest.mark.anyio
async def test_default_threshold_zero_never_calls_document_tools(monkeypatch):
    assert facet_pipeline_module.EXHAUSTIVE_MAX_CHUNKS == 0
    catalog, topk_hit, hidden_hit, _ = _big_catalog()
    gateway = _CapturingGateway()
    update = await _run(monkeypatch, gateway, [topk_hit], catalog)
    assert catalog.list_calls == 0
    assert catalog.read_calls == []
    assert "zzzhidden" not in "\n".join(gateway.humans)
    assert "exhaustive_evidence_chunks" not in update
    assert f"{FACET} answered" in update["final_answer"]


@pytest.mark.anyio
async def test_exhaustive_loads_hidden_chunk_across_pages(monkeypatch):
    monkeypatch.setattr(facet_pipeline_module, "EXHAUSTIVE_MAX_CHUNKS", 100)
    catalog, topk_hit, hidden_hit, doc2_id = _big_catalog()
    gateway = _CapturingGateway()
    update = await _run(monkeypatch, gateway, [topk_hit], catalog)
    assert catalog.list_calls == 1
    # Paging respected the handler cap and walked to the second page.
    doc2_offsets = [off for doc, off, _lim in catalog.read_calls if doc == str(doc2_id)]
    assert doc2_offsets == [0, 20]
    assert all(lim == 20 for _doc, _off, lim in catalog.read_calls)
    # Compose saw the chunk top-k missed; the answer still uses the old hit.
    assert HIDDEN_CONTENT in "\n".join(gateway.humans)
    assert update["exhaustive_evidence_chunks"] == 26
    selected_ids = [h["id"] for h in update["selected_evidence"]]
    assert selected_ids.count(topk_hit["id"]) == 1  # deduped against top-k
    assert hidden_hit["id"] in selected_ids
    assert f"{FACET} answered" in update["final_answer"]


@pytest.mark.anyio
async def test_char_ceiling_aborts_exhaustive(monkeypatch):
    monkeypatch.setattr(facet_pipeline_module, "EXHAUSTIVE_MAX_CHUNKS", 100)
    monkeypatch.setattr(facet_pipeline_module, "EXHAUSTIVE_MAX_CHARS", 10)
    doc1_id, doc2_id = uuid.uuid4(), uuid.uuid4()
    topk_hit = _chunk_hit("topk clause ordinary text", document_id=doc1_id)
    hidden_hit = _chunk_hit(HIDDEN_CONTENT, document_id=doc2_id)
    catalog = _FakeCatalog([
        (doc1_id, "one.pdf", [topk_hit]),
        (doc2_id, "two.pdf", [hidden_hit]),
    ])
    gateway = _CapturingGateway()
    update = await _run(monkeypatch, gateway, [topk_hit], catalog)
    assert catalog.list_calls == 1  # exhaustive was attempted...
    assert "zzzhidden" not in "\n".join(gateway.humans)  # ...but discarded
    assert "exhaustive_evidence_chunks" not in update
    assert f"{FACET} answered" in update["final_answer"]


@pytest.mark.anyio
async def test_document_list_failure_falls_back_to_old_hits(monkeypatch):
    monkeypatch.setattr(facet_pipeline_module, "EXHAUSTIVE_MAX_CHUNKS", 100)
    catalog, topk_hit, _hidden_hit, _ = _big_catalog()
    gateway = _CapturingGateway()
    update = await _run(monkeypatch, gateway, [topk_hit], catalog, list_error=True)
    assert catalog.list_calls == 1
    assert catalog.read_calls == []
    assert "zzzhidden" not in "\n".join(gateway.humans)
    assert "exhaustive_evidence_chunks" not in update
    assert f"{FACET} answered" in update["final_answer"]
