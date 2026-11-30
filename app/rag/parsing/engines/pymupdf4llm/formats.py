from __future__ import annotations

MIN_PYMUPDF4LLM_VERSION = "1.28.2"

PYMUPDF4LLM_FORMATS = frozenset(
    {
        ".bmp", ".cbz", ".epub", ".fb2", ".gif", ".jpeg", ".jpg", ".jp2",
        ".jpx", ".jxr", ".markdown", ".md", ".mobi", ".oxps", ".pam", ".pbm",
        ".pdf", ".pgm", ".png", ".pnm", ".ppm", ".psd", ".svg", ".text",
        ".tif", ".tiff", ".txt", ".xps",
    }
)


__all__ = ["MIN_PYMUPDF4LLM_VERSION", "PYMUPDF4LLM_FORMATS"]
