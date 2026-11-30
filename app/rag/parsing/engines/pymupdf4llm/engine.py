from __future__ import annotations

import importlib.util
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
from typing import Callable

import pymupdf

try:
    import pymupdf4llm
except ImportError:
    pymupdf4llm = None

from app.rag.parsing.engines.pymupdf4llm.config import (
    PyMuPDF4LLMConfig,
    resolve_pymupdf4llm_config,
)
from app.rag.parsing.engines.pymupdf4llm.formats import (
    MIN_PYMUPDF4LLM_VERSION,
    PYMUPDF4LLM_FORMATS,
)
from app.rag.parsing.signature import ParserSignature
from app.rag.parsing.types import ParserError

_IMAGE_LINK_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _package_version() -> str:
    try:
        return version("pymupdf4llm")
    except PackageNotFoundError:
        return ""


def _version_at_least(current: str, required: str) -> bool:
    try:
        return tuple(int(part) for part in current.split(".")[:3]) >= tuple(
            int(part) for part in required.split(".")[:3]
        )
    except ValueError:
        return False


class PyMuPDF4LLMParser:
    name = "pymupdf4llm"

    @staticmethod
    def is_available() -> bool:
        return (
            pymupdf4llm is not None
            and importlib.util.find_spec("pymupdf4llm") is not None
        )

    def resolve_config(self) -> PyMuPDF4LLMConfig:
        return resolve_pymupdf4llm_config()

    def supported_formats(self) -> frozenset[str]:
        return PYMUPDF4LLM_FORMATS

    def signature(self, config: PyMuPDF4LLMConfig) -> ParserSignature:
        return ParserSignature.build(
            self.name,
            _package_version(),
            {
                "write_images": config.write_images,
                "image_format": config.image_format,
                "image_dpi": config.image_dpi,
                "page_chunks": config.page_chunks,
            },
        )

    def is_ready(self, config: PyMuPDF4LLMConfig) -> tuple[bool, str | None]:
        if not self.is_available():
            return False, "pymupdf4llm is not installed."
        installed = _package_version()
        if not _version_at_least(installed, MIN_PYMUPDF4LLM_VERSION):
            return False, (
                f"pymupdf4llm {installed or 'unknown'} is too old; "
                f"version {MIN_PYMUPDF4LLM_VERSION} or newer is required."
            )
        return True, None

    def parse(
        self,
        source_path: Path,
        workdir: Path,
        *,
        config: PyMuPDF4LLMConfig,
        on_output: Callable[[str], None] | None = None,
    ) -> None:
        if on_output:
            on_output(f"Converting {source_path.name} via PyMuPDF4LLM")
        if pymupdf4llm is None:
            raise ParserError("pymupdf4llm is not installed.")

        images_dir = workdir / "images"
        kwargs: dict[str, object] = {
            "show_progress": False,
            "page_chunks": config.page_chunks,
        }
        if config.write_images:
            images_dir.mkdir(parents=True, exist_ok=True)
            kwargs.update(
                write_images=True,
                image_path=str(images_dir),
                image_format=config.image_format,
                dpi=config.image_dpi,
            )
        try:
            parsed_pages = pymupdf4llm.to_markdown(str(source_path), **kwargs)
        except Exception as exc:
            raise ParserError(
                f"PyMuPDF4LLM failed to convert {source_path.name}: {exc}"
            ) from exc

        if not isinstance(parsed_pages, list):
            raise ParserError("PyMuPDF4LLM did not return page-aware output.")

        pages: list[dict[str, object]] = []
        blocks: list[dict[str, object]] = []
        with pymupdf.open(source_path) as document:
            if len(document) != len(parsed_pages):
                raise ParserError("PyMuPDF4LLM page output does not match the source PDF.")
            for page_index, (parsed_page, source_page) in enumerate(zip(parsed_pages, document)):
                if not isinstance(parsed_page, dict) or not isinstance(parsed_page.get("text"), str):
                    raise ParserError("PyMuPDF4LLM returned an invalid page record.")
                page_text = parsed_page["text"]
                if config.write_images:
                    page_text = self._portable_image_links(page_text, images_dir)
                pages.append({"page_index": page_index, "text": page_text})
                blocks.extend(
                    self._page_blocks(
                        page_index,
                        parsed_page,
                        source_page.rect.width,
                        source_page.rect.height,
                        images_dir if config.write_images else None,
                    )
                )

        markdown = "\n\n".join(str(page["text"]) for page in pages)
        if not markdown.strip() and not blocks:
            native_blocks = self._native_page_blocks(source_path)
            native_pages: list[dict[str, object]] = []
            with pymupdf.open(source_path) as document:
                for page_index, _source_page in enumerate(document):
                    page_text = "\n\n".join(
                        str(block["text"])
                        for block in native_blocks
                        if block.get("page_index") == page_index
                        and block.get("type") == "text"
                        and block.get("text")
                    )
                    native_pages.append({"page_index": page_index, "text": page_text})
            pages = native_pages
            markdown = "\n\n".join(str(page["text"]) for page in pages)
            blocks = native_blocks

        offset = 0
        for page_index, page in enumerate(pages):
            if page_index:
                offset += 2
            page["start"] = offset
            offset += len(str(page["text"]))
            page["end"] = offset

        if config.write_images:
            if images_dir.is_dir() and not any(images_dir.iterdir()):
                images_dir.rmdir()
        (workdir / f"{source_path.stem}.md").write_text(markdown, encoding="utf-8")
        blocks_path = workdir / f"{source_path.stem}_content_list.json"
        blocks_path.write_text(
            json.dumps(blocks, ensure_ascii=False),
            encoding="utf-8",
        )
        (workdir / "page_chunks.json").write_text(
            json.dumps(pages, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def _page_blocks(
        cls,
        page_index: int,
        parsed_page: dict[str, object],
        page_width: float,
        page_height: float,
        images_dir: Path | None,
    ) -> list[dict[str, object]]:
        page_text = parsed_page["text"]
        if not isinstance(page_text, str):
            return []
        page_boxes = parsed_page.get("page_boxes")
        if not isinstance(page_boxes, list):
            return []

        blocks: list[dict[str, object]] = []
        for box_index, box in enumerate(page_boxes):
            if not isinstance(box, dict):
                continue
            block: dict[str, object] = {
                "type": str(box.get("class") or "text"),
                "page_index": page_index,
            }
            position = box.get("pos")
            if (
                isinstance(position, (list, tuple))
                and len(position) == 2
                and all(type(value) is int for value in position)
                and 0 <= position[0] <= position[1] <= len(page_text)
            ):
                raw_text = page_text[position[0]:position[1]].strip()
                if images_dir is not None:
                    raw_text = cls._portable_image_links(raw_text, images_dir)
                if raw_text:
                    block["text"] = raw_text

            bbox = box.get("bbox")
            if (
                isinstance(bbox, (list, tuple))
                and len(bbox) == 4
                and page_width > 0
                and page_height > 0
            ):
                try:
                    x0, y0, x1, y1 = (float(value) for value in bbox)
                except (TypeError, ValueError):
                    pass
                else:
                    crop = [
                        max(0.0, min(1.0, x0 / page_width)),
                        max(0.0, min(1.0, y0 / page_height)),
                        max(0.0, min(1.0, x1 / page_width)),
                        max(0.0, min(1.0, y1 / page_height)),
                    ]
                    if crop[0] < crop[2] and crop[1] < crop[3]:
                        block["crop"] = crop

            block_class = str(box.get("class") or "").lower()
            if block_class in {"picture", "image", "figure"}:
                block["image_refs"] = [f"page-{page_index}-visual-{box_index}"]
            blocks.append(block)
        return blocks

    @staticmethod
    def _native_page_blocks(source_path: Path) -> list[dict[str, object]]:
        blocks: list[dict[str, object]] = []
        with pymupdf.open(source_path) as document:
            for page_index, page in enumerate(document):
                page_width = page.rect.width
                page_height = page.rect.height
                for block in page.get_text("blocks"):
                    text = str(block[4]).strip()
                    if text:
                        x0, y0, x1, y1 = block[:4]
                        blocks.append(
                            {
                                "type": "text",
                                "text": text,
                                "page_index": page_index,
                                "bounding_box": [
                                    max(0.0, min(1.0, x0 / page_width)),
                                    max(0.0, min(1.0, y0 / page_height)),
                                    max(0.0, min(1.0, x1 / page_width)),
                                    max(0.0, min(1.0, y1 / page_height)),
                                ],
                            }
                        )
                if page.get_images() or page.get_drawings():
                    blocks.append(
                        {
                            "type": "diagram_image",
                            "page_index": page_index,
                            "image_refs": [f"page-{page_index}-visual"],
                        }
                    )
        return blocks

    @staticmethod
    def _portable_image_links(markdown: str, images_dir: Path) -> str:
        names = {path.name for path in images_dir.iterdir()} if images_dir.is_dir() else set()

        def replace(match: re.Match[str]) -> str:
            alt, target = match.group(1), match.group(2)
            basename = os.path.basename(target.replace("\\", "/"))
            return (
                f"![{alt}](images/{basename})"
                if basename in names
                else match.group(0)
            )

        return _IMAGE_LINK_RE.sub(replace, markdown)


__all__ = ["PyMuPDF4LLMParser"]
