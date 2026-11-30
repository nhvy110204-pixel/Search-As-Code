from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PyMuPDF4LLMConfig:
    write_images: bool = True
    image_format: str = "png"
    image_dpi: int = 150
    page_chunks: bool = True


def resolve_pymupdf4llm_config() -> PyMuPDF4LLMConfig:
    return PyMuPDF4LLMConfig()


__all__ = ["PyMuPDF4LLMConfig", "resolve_pymupdf4llm_config"]
