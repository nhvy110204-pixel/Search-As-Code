from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from fastapi import HTTPException
import pytest

from app.api.controllers.source_preview import (
    get_citation_preview,
    get_source_page,
)
from app.schemas.dto.source import CitationPreviewResponse, SourceRefResponse
from app.services.rag.source_preview import (
    MAX_RENDER_BYTES,
    SourceAssetError,
    SourceDigestMismatchError,
    SourceForbiddenError,
    SourceLocatorError,
    SourceNotFoundError,
    SourcePreviewService,
    VisualAssetStore,
)

FIXTURE = Path(__file__).parent / "fixtures" / "documents" / "phase4_page_aware_sample.pdf"


def _service(tmp_path: Path, *, owner_id=None, chunk=None):
    user_id = owner_id or uuid4()
    document_id = uuid4()
    document = SimpleNamespace(
        id=document_id,
        project_id=uuid4(),
        file_name=FIXTURE.name,
        mime_type="application/pdf",
        file_content=FIXTURE.read_bytes(),
        is_compressed=False,
        storage_path=None,
    )
    project = SimpleNamespace(owner_user_id=user_id)
    uow = SimpleNamespace(
        documents=SimpleNamespace(get=lambda requested_id: document if requested_id == document_id else None),
        projects=SimpleNamespace(get_project=lambda requested_id: project if requested_id == document.project_id else None),
        document_chunks=SimpleNamespace(
            get_chunks_for_citation=lambda _document_id, chunk_ids: (
                [chunk] if chunk and chunk.id in chunk_ids else []
            )
        ),
    )
    return SourcePreviewService(uow, tmp_path), user_id, document, chunk


def test_real_pdf_renders_both_pages_and_normalizes_crop(tmp_path: Path) -> None:
    service, user_id, document, _ = _service(tmp_path)
    digest = sha256(FIXTURE.read_bytes()).hexdigest()

    page_zero = service.render_page(document.id, user_id, digest, 0)
    page_one = service.render_page(document.id, user_id, digest, 1)
    cropped = service.render_page(document.id, user_id, digest, 0, (0.1, 0.2, 0.8, 0.9))

    assert page_zero.page_index == 0
    assert page_zero.page_number == 1
    assert page_one.page_index == 1
    assert page_one.page_number == 2
    assert page_zero.data.startswith(b"\x89PNG")
    assert cropped.crop == (0.1, 0.2, 0.8, 0.9)
    assert len(cropped.data) > 0


@pytest.mark.parametrize(
    "page_index",
    [-1, 2],
)
def test_invalid_page_locator_is_rejected(tmp_path: Path, page_index: int) -> None:
    service, user_id, document, _ = _service(tmp_path)
    digest = sha256(FIXTURE.read_bytes()).hexdigest()

    with pytest.raises(RuntimeError) as error:
        service.render_page(document.id, user_id, digest, page_index)
    assert isinstance(error.value.__cause__, (SourceLocatorError, SourceNotFoundError))


@pytest.mark.parametrize(
    "crop",
    [(-0.1, 0, 0.5, 1), (0, 0, 1.1, 1), (0, 0.8, 0.5, 0.2), (0, 0, 0, 1)],
)
def test_invalid_crop_is_rejected(tmp_path: Path, crop: tuple[float, float, float, float]) -> None:
    service, user_id, document, _ = _service(tmp_path)
    digest = sha256(FIXTURE.read_bytes()).hexdigest()

    with pytest.raises(RuntimeError) as error:
        service.render_page(document.id, user_id, digest, 0, crop)
    assert isinstance(error.value.__cause__, SourceLocatorError)


def test_stale_digest_and_unauthorized_document_are_rejected(tmp_path: Path) -> None:
    service, user_id, document, _ = _service(tmp_path)
    digest = sha256(FIXTURE.read_bytes()).hexdigest()

    with pytest.raises(RuntimeError) as error:
        service.render_page(document.id, user_id, "a" * 64, 0)
    assert isinstance(error.value.__cause__, SourceDigestMismatchError)

    with pytest.raises(RuntimeError) as error:
        service.render_page(document.id, uuid4(), digest, 0)
    assert isinstance(error.value.__cause__, SourceForbiddenError)


def test_missing_document_and_chunk_are_rejected(tmp_path: Path) -> None:
    service, user_id, document, _ = _service(tmp_path)
    digest = sha256(FIXTURE.read_bytes()).hexdigest()

    with pytest.raises(RuntimeError) as error:
        service.render_page(uuid4(), user_id, digest, 0)
    assert isinstance(error.value.__cause__, SourceNotFoundError)

    with pytest.raises(RuntimeError) as error:
        service.citation_preview(document.id, uuid4(), user_id, digest)
    assert isinstance(error.value.__cause__, SourceNotFoundError)


def test_render_output_limit_is_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePixmap:
        def tobytes(self, image_format: str, **kwargs: object) -> bytes:
            return b"x" * (MAX_RENDER_BYTES + 1)

    fake_page = SimpleNamespace(
        rect=SimpleNamespace(x0=0, y0=0, width=100, height=100),
        get_pixmap=lambda **kwargs: FakePixmap(),
    )
    with pytest.raises(SourceAssetError):
        SourcePreviewService._render_bytes(fake_page, None, 144)


def test_cache_hit_and_corrupt_cache_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service, user_id, document, _ = _service(tmp_path)
    digest = sha256(FIXTURE.read_bytes()).hexdigest()
    first = service.render_page(document.id, user_id, digest, 0)
    assert first.cache_hit is False
    cache_file = next(tmp_path.rglob("*.asset"))
    cache_file.write_bytes(b"corrupt")

    calls = 0
    original = SourcePreviewService._render_bytes

    def counted(page, crop, dpi):
        nonlocal calls
        calls += 1
        return original(page, crop, dpi)

    monkeypatch.setattr(SourcePreviewService, "_render_bytes", staticmethod(counted))
    recovered = service.render_page(document.id, user_id, digest, 0)
    assert recovered.cache_hit is False
    assert calls == 1
    assert service.render_page(document.id, user_id, digest, 0).cache_hit is True


def test_cache_write_failure_serves_rendered_page_uncached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, user_id, document, _ = _service(tmp_path)
    digest = sha256(FIXTURE.read_bytes()).hexdigest()

    def failing_write(path: Path, data: bytes) -> None:
        raise PermissionError("destination locked")

    monkeypatch.setattr(service.asset_store, "write", failing_write)

    asset = service.render_page(document.id, user_id, digest, 0)
    assert asset.cache_hit is False
    assert asset.data.startswith(b"\x89PNG")


def test_asset_store_write_retries_transient_replace_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = VisualAssetStore(tmp_path)
    target = tmp_path / "page.asset"
    attempts = 0
    real_replace = Path.replace

    def flaky_replace(self: Path, other: Path) -> Path:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError("locked")
        return real_replace(self, other)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    monkeypatch.setattr("app.services.rag.source_preview.time.sleep", lambda _s: None)

    store.write(target, b"\x89PNG\r\n\x1a\npayload")

    assert attempts == 3
    assert store.read(target) == (b"\x89PNG\r\n\x1a\npayload", "image/png")


def test_citation_preview_preserves_asset_type_and_hides_private_fields(tmp_path: Path) -> None:
    owner_id = uuid4()
    chunk_id = uuid4()
    document_id = uuid4()
    digest = sha256(FIXTURE.read_bytes()).hexdigest()
    chunk = SimpleNamespace(
        id=chunk_id,
        source_digest=digest,
        page_index=1,
        crop=None,
        parser_signature="signature",
        source_schema_version=1,
        asset_type="diagram_image",
        content="diagram",
    )
    service, _, document, _ = _service(tmp_path, owner_id=owner_id, chunk=chunk)
    document_id = document.id
    response, asset = service.citation_preview(
        document_id, chunk_id, owner_id, digest
    )

    payload = response.model_dump()
    assert response.asset_type == "diagram_image"
    assert response.page_number == 2
    assert asset.crop is None
    assert "file_path" not in payload
    assert "storage_path" not in payload
    assert "file_content" not in payload

    chunk.crop = [0.1, 0.1, 0.8, 0.8]
    cropped_response, cropped_asset = service.citation_preview(
        document_id, chunk_id, owner_id, digest
    )
    assert cropped_asset.crop == (0.1, 0.1, 0.8, 0.8)
    assert "crop=" in cropped_response.preview_url


def _wrapped(error: ValueError) -> RuntimeError:
    wrapped = RuntimeError("Service error")
    wrapped.__cause__ = error
    return wrapped


def _api_user() -> SimpleNamespace:
    return SimpleNamespace(id=uuid4())


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (SourceNotFoundError("chunk not found"), 404),
        (SourceDigestMismatchError("stale digest"), 409),
        (SourceForbiddenError("forbidden"), 403),
        (SourceLocatorError("no page locator"), 400),
    ],
)
def test_citation_endpoint_maps_wrapped_business_errors(
    error: ValueError, expected_status: int
) -> None:
    class FakeService:
        def citation_preview(self, **kwargs):
            raise _wrapped(error)

    service = FakeService()

    with pytest.raises(HTTPException) as raised:
        get_citation_preview(
            uuid4(), uuid4(), "a" * 64, 144, _api_user(), service
        )
    assert raised.value.status_code == expected_status
    assert "Service error" not in str(raised.value.detail)


def test_citation_endpoint_returns_valid_response_without_private_fields() -> None:
    document_id = uuid4()
    chunk_id = uuid4()
    source_ref = SourceRefResponse(
        document_id=document_id,
        chunk_id=chunk_id,
        source_digest="a" * 64,
        page_index=0,
    )
    response = CitationPreviewResponse(
        citation_id=str(chunk_id),
        document_id=document_id,
        chunk_id=chunk_id,
        title="fixture.pdf",
        page_number=1,
        source_ref=source_ref,
        preview_text="page text",
    )
    service = SimpleNamespace(citation_preview=lambda **kwargs: (response, None))

    result = get_citation_preview(
        document_id, chunk_id, "a" * 64, 144, _api_user(), service
    )

    payload = result.model_dump()
    assert payload["page_number"] == 1
    assert "file_path" not in payload
    assert "storage_path" not in payload
    assert "file_content" not in payload


def test_page_endpoint_maps_invalid_crop_and_page() -> None:
    class FakeService:
        def render_page(self, **kwargs):
            if kwargs["crop"] == (0.0, 0.0, 1.1, 1.0):
                raise _wrapped(SourceLocatorError("invalid crop"))
            raise _wrapped(SourceNotFoundError("page not found"))

    service = FakeService()
    with pytest.raises(HTTPException) as raised:
        get_source_page(
            uuid4(), 9, "a" * 64, "0,0,1.1,1", 144, _api_user(), service
        )
    assert raised.value.status_code == 400

    with pytest.raises(HTTPException) as raised:
        get_source_page(
            uuid4(), 9, "a" * 64, None, 144, _api_user(), service
        )
    assert raised.value.status_code == 404
