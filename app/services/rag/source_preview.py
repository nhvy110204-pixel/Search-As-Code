from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import logging
import math
from pathlib import Path
import tempfile
import time
from uuid import UUID
from urllib.parse import urlencode

import pymupdf

from app.config.settings import settings
from app.core.compression import decompress_data
from app.core.logger import service_boundary
from app.core.unit_of_work import UnitOfWork
from app.models.document import Document, DocumentChunk
from app.schemas.dto.source import CitationPreviewResponse, Crop, SourceRefResponse

logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 512 * 1024 * 1024
MAX_RENDER_BYTES = 5 * 1024 * 1024
MAX_RENDER_DPI = 300
MIN_RENDER_DPI = 36


class SourcePreviewError(ValueError):
    """Base error for safe source preview resolution."""


class SourceNotFoundError(SourcePreviewError):
    pass


class SourceForbiddenError(SourcePreviewError):
    pass


class SourceDigestMismatchError(SourcePreviewError):
    pass


class SourceLocatorError(SourcePreviewError):
    pass


class SourceAssetError(SourcePreviewError):
    pass


@dataclass(frozen=True)
class RenderedAsset:
    document_id: UUID
    source_digest: str
    page_index: int
    crop: Crop | None
    mime_type: str
    data: bytes
    cache_hit: bool

    @property
    def page_number(self) -> int:
        return self.page_index + 1


class VisualAssetStore:
    """Deterministic, private cache for rendered source-page media."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path_for(
        self,
        document_id: UUID,
        digest: str,
        page_index: int,
        crop: Crop | None,
        dpi: int,
    ) -> Path:
        render_config = f"v1|{dpi}|{crop!r}".encode("utf-8")
        signature = sha256(render_config).hexdigest()[:32]
        return (
            self.root
            / digest[:2]
            / str(document_id)
            / f"page-{page_index}-{signature}.asset"
        )

    @staticmethod
    def read(path: Path) -> tuple[bytes, str] | None:
        try:
            data = path.read_bytes()
            if not data or len(data) > MAX_RENDER_BYTES:
                return None
            if data.startswith(b"\x89PNG\r\n\x1a\n"):
                return data, "image/png"
            if data.startswith(b"\xff\xd8\xff"):
                return data, "image/jpeg"
        except OSError:
            return None
        return None

    def _replace_with_retry(self, source: Path, target: Path) -> None:
        # On Windows, os.replace raises PermissionError when the destination
        # is briefly locked (antivirus scanning the new file, or a concurrent
        # request reading/writing the same cached page). The lock is
        # transient, so retry with a small backoff before giving up.
        attempts = 5
        for attempt in range(attempts):
            try:
                source.replace(target)
                return
            except PermissionError:
                if attempt == attempts - 1:
                    # A concurrent writer may already have produced a valid
                    # cache entry for this deterministic asset; keep it.
                    if self.read(target) is not None:
                        return
                    raise
                time.sleep(0.05 * (2**attempt))

    def write(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix="ragflash-asset-",
                suffix=".tmp",
                dir=path.parent,
                delete=False,
            ) as temporary_file:
                temporary_file.write(data)
                temporary_path = temporary_file.name
            self._replace_with_retry(Path(temporary_path), path)
        finally:
            if temporary_path:
                temporary = Path(temporary_path)
                if temporary.exists():
                    try:
                        temporary.unlink()
                    except OSError:
                        logger.warning("Unable to clean source preview temporary file")


def _validate_crop(crop: Crop | None) -> Crop | None:
    if crop is None:
        return None
    if len(crop) != 4 or any(not math.isfinite(value) for value in crop):
        raise SourceLocatorError("crop must contain four finite coordinates")
    x0, y0, x1, y1 = crop
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise SourceLocatorError(
            "crop must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1"
        )
    return tuple(float(value) for value in crop)


def _source_bytes(document: Document) -> bytes:
    if document.file_content:
        try:
            return (
                decompress_data(document.file_content)
                if document.is_compressed
                else document.file_content
            )
        except (OSError, EOFError) as exc:
            raise SourceAssetError("Stored document content could not be decoded") from exc
    if not document.storage_path:
        raise SourceAssetError("Document source content is unavailable")
    source_path = Path(document.storage_path)
    if source_path.is_symlink() or not source_path.is_file():
        raise SourceAssetError("Document source content is unavailable")
    try:
        return source_path.read_bytes()
    except OSError as exc:
        raise SourceAssetError("Document source content could not be read") from exc


def _source_digest(source: bytes) -> str:
    digest = sha256(source).hexdigest()
    if len(source) > MAX_PDF_BYTES:
        raise SourceAssetError("PDF exceeds the page preview size limit")
    return digest


class SourcePreviewService:
    def __init__(self, uow: UnitOfWork, cache_root: str | Path | None = None):
        self.uow = uow
        self.asset_store = VisualAssetStore(
            Path(cache_root or settings.PARSE_CACHE_ROOT) / "visual_assets"
        )

    def _authorize_document(self, document_id: UUID, user_id: UUID) -> Document:
        document = self.uow.documents.get(document_id)
        if not document:
            raise SourceNotFoundError("Document not found")
        project = self.uow.projects.get_project(document.project_id)
        if not project or project.owner_user_id != user_id:
            raise SourceForbiddenError("You do not have access to this document")
        return document

    @staticmethod
    def _validate_digest(document: Document, source: bytes, expected: str) -> str:
        actual = _source_digest(source)
        if expected != actual:
            raise SourceDigestMismatchError(
                "The source document changed. Refresh its parser metadata."
            )
        return actual

    @service_boundary("validate_source_reference")
    def validate_reference(
        self,
        document_id: UUID,
        user_id: UUID,
        source_digest: str,
        page_index: int,
        crop: Crop | None = None,
    ) -> None:
        if not 64 == len(source_digest) or any(
            character not in "0123456789abcdef" for character in source_digest
        ):
            raise SourceDigestMismatchError("source_digest must be a SHA-256 digest")
        crop = _validate_crop(crop)
        document = self._authorize_document(document_id, user_id)
        source = _source_bytes(document)
        self._validate_digest(document, source, source_digest)
        if document.mime_type != "application/pdf" and Path(document.file_name).suffix.lower() != ".pdf":
            # Page-preview rendering is PDF-only, but citation *reference*
            # validation is not: ownership and source digest were verified
            # above, and the caller additionally matches the chunk row
            # (page_index/crop/parser signature). Rejecting non-PDF sources
            # here marked every .md/.txt/.docx citation INVALID_REFERENCE,
            # which made those documents unanswerable.
            return None
        try:
            with pymupdf.open(stream=source, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise SourceAssetError("Encrypted PDFs cannot supply a page preview")
                self._validate_page(page_index, pdf.page_count)
                if crop is not None:
                    _validate_crop(crop)
        except (SourcePreviewError, ValueError):
            raise
        except (OSError, RuntimeError) as exc:
            raise SourceAssetError("PDF page could not be decoded") from exc

    @staticmethod
    def _validate_page(page_index: int, page_count: int) -> None:
        if page_index < 0:
            raise SourceLocatorError("page_index must be zero-based and non-negative")
        if page_index >= page_count:
            raise SourceNotFoundError("PDF page not found")

    @staticmethod
    def _render_bytes(page: pymupdf.Page, crop: Crop | None, dpi: int) -> tuple[bytes, str]:
        clip = page.rect
        if crop is not None:
            x0, y0, x1, y1 = crop
            clip = pymupdf.Rect(
                page.rect.x0 + x0 * page.rect.width,
                page.rect.y0 + y0 * page.rect.height,
                page.rect.x0 + x1 * page.rect.width,
                page.rect.y0 + y1 * page.rect.height,
            )
        if clip.width <= 0 or clip.height <= 0:
            raise SourceLocatorError("PDF page has invalid dimensions")
        scale = dpi / 72
        max_pixels = 30_000_000
        scale = min(scale, math.sqrt(max_pixels / (clip.width * clip.height)))
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False)
        data = pixmap.tobytes("png")
        mime_type = "image/png"
        if len(data) > MAX_RENDER_BYTES:
            data = pixmap.tobytes("jpeg", jpg_quality=88)
            mime_type = "image/jpeg"
        if len(data) > MAX_RENDER_BYTES:
            raise SourceAssetError("Rendered page exceeds the output size limit")
        return data, mime_type

    @service_boundary("render_source_page")
    def render_page(
        self,
        document_id: UUID,
        user_id: UUID,
        source_digest: str,
        page_index: int,
        crop: Crop | None = None,
        dpi: int = 144,
    ) -> RenderedAsset:
        if not 64 == len(source_digest) or any(
            character not in "0123456789abcdef" for character in source_digest
        ):
            raise SourceDigestMismatchError("source_digest must be a SHA-256 digest")
        if dpi < MIN_RENDER_DPI or dpi > MAX_RENDER_DPI:
            raise SourceLocatorError(
                f"dpi must be between {MIN_RENDER_DPI} and {MAX_RENDER_DPI}"
            )
        crop = _validate_crop(crop)
        document = self._authorize_document(document_id, user_id)
        source = _source_bytes(document)
        digest = self._validate_digest(document, source, source_digest)
        if document.mime_type != "application/pdf" and Path(document.file_name).suffix.lower() != ".pdf":
            raise SourceAssetError("Page preview supports PDF documents only")
        cache_path = self.asset_store.path_for(
            document_id, digest, page_index, crop, dpi
        )
        cached = self.asset_store.read(cache_path) if cache_path.is_file() else None
        if cached is not None:
            cached_data, cached_mime = cached
            return RenderedAsset(
                document_id, digest, page_index, crop, cached_mime, cached_data, True
            )
        if cache_path.exists():
            try:
                cache_path.unlink()
            except OSError:
                logger.warning("Unable to remove invalid source preview cache", extra={"document_id": str(document_id)})
        try:
            with pymupdf.open(stream=source, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise SourceAssetError("Encrypted PDFs cannot supply a page preview")
                self._validate_page(page_index, pdf.page_count)
                data, mime_type = self._render_bytes(pdf[page_index], crop, dpi)
        except (SourcePreviewError, ValueError):
            raise
        except (OSError, RuntimeError) as exc:
            raise SourceAssetError("PDF page could not be decoded") from exc
        try:
            self.asset_store.write(cache_path, data)
        except OSError as exc:
            # The cache is only an optimization: the page rendered fine, so
            # serve it uncached instead of failing the whole preview (e.g.
            # transient Windows file locks on the destination).
            logger.warning(
                "Unable to cache rendered source page; serving uncached asset: %s",
                exc,
                extra={"document_id": str(document_id)},
            )
        return RenderedAsset(document_id, digest, page_index, crop, mime_type, data, False)

    @service_boundary("build_citation_preview")
    def citation_preview(
        self,
        document_id: UUID,
        chunk_id: UUID,
        user_id: UUID,
        source_digest: str,
        dpi: int = 144,
    ) -> tuple[CitationPreviewResponse, RenderedAsset]:
        document = self._authorize_document(document_id, user_id)
        chunk = self.uow.document_chunks.get_chunks_for_citation(
            document_id, chunk_ids=[chunk_id]
        )
        if not chunk:
            raise SourceNotFoundError("Document chunk not found")
        selected: DocumentChunk = chunk[0]
        if selected.source_digest != source_digest:
            raise SourceDigestMismatchError("Citation source digest is stale")
        page_index = selected.page_index
        if page_index is None:
            raise SourceLocatorError("Citation has no page locator")
        asset = self.render_page(
            document_id=document_id,
            user_id=user_id,
            source_digest=source_digest,
            page_index=page_index,
            crop=tuple(selected.crop) if selected.crop else None,
            dpi=dpi,
        )
        query = {"source_digest": source_digest, "dpi": dpi}
        if asset.crop is not None:
            query["crop"] = ",".join(str(value) for value in asset.crop)
        preview_url = (
            f"/api/v1/source-preview/documents/{document_id}/pages/{page_index}"
            f"?{urlencode(query)}"
        )
        source_ref = SourceRefResponse(
            document_id=document_id,
            chunk_id=chunk_id,
            source_digest=source_digest,
            page_index=page_index,
            crop=asset.crop,
            parser_signature=selected.parser_signature or "",
            source_schema_version=selected.source_schema_version,
        )
        response = CitationPreviewResponse(
            citation_id=str(chunk_id),
            document_id=document_id,
            chunk_id=chunk_id,
            title=document.file_name,
            page_number=asset.page_number,
            source_ref=source_ref,
            preview_text=selected.content[:6000],
            asset_type=selected.asset_type if selected.asset_type in {"text", "table", "diagram_image"} else "text",
            crop=asset.crop,
            preview_url=preview_url,
            mime_type=asset.mime_type,
            image_size_bytes=len(asset.data),
        )
        return response, asset
