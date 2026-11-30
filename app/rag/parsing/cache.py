from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"
_READ_CHUNK = 1 << 20


def source_hash_from_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_READ_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature_dir(cache_root: Path, source_hash: str, sig_hash: str) -> Path:
    return cache_root / source_hash[:2] / source_hash / sig_hash


def is_ready(workdir: Path | None) -> bool:
    if workdir is None:
        return False
    try:
        manifest = json.loads(
            (workdir / MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        return isinstance(manifest, dict) and bool(manifest.get("created_at"))
    except (OSError, ValueError):
        return False


def lookup(cache_root: Path, source_hash: str, sig_hash: str) -> Path | None:
    target = signature_dir(cache_root, source_hash, sig_hash)
    return target if is_ready(target) else None


def reserve(cache_root: Path, source_hash: str, sig_hash: str) -> Path:
    target = signature_dir(cache_root, source_hash, sig_hash)
    if target.exists() and not is_ready(target):
        cleanup_failed(target)
        if target.exists():
            raise OSError(f"Could not retain incomplete parse output: {target}")
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_manifest(workdir: Path, meta: dict[str, Any]) -> None:
    payload = {
        **meta,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary = workdir / f".{MANIFEST_FILENAME}.{uuid4().hex}.tmp"
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(workdir / MANIFEST_FILENAME)


def cleanup_failed(workdir: Path) -> None:
    try:
        if workdir.is_dir() and not is_ready(workdir):
            retained = workdir.with_name(f".{workdir.name}.failed-{uuid4().hex}")
            workdir.rename(retained)
            logger.warning("Retained incomplete parse output at %s", retained)
    except OSError as exc:
        logger.warning("Could not clean up failed parse dir %s: %s", workdir, exc)


def find_content_dir(workdir: Path) -> Path:
    candidates = []
    for preferred_name in ("auto", "hybrid_auto"):
        preferred = workdir / preferred_name
        if preferred.is_dir():
            candidates.append(preferred)
    if workdir.is_dir():
        candidates.extend(
            child for child in sorted(workdir.iterdir())
            if child.is_dir() and child not in candidates
        )
    for candidate in candidates:
        if list(candidate.glob("*.md")):
            return candidate
    return candidates[0] if candidates else workdir


def load_ir(
    workdir: Path,
) -> tuple[
    str,
    list[dict[str, Any]] | None,
    list[dict[str, Any]] | None,
    Path | None,
]:
    content_dir = find_content_dir(workdir)
    markdown_files = list(content_dir.glob("*.md"))
    if not markdown_files:
        markdown_files = list(workdir.glob("*.md"))
    markdown = (
        markdown_files[0].read_text(encoding="utf-8") if markdown_files else ""
    )
    blocks = None
    json_files = list(content_dir.glob("*_content_list.json"))
    if not json_files:
        json_files = list(workdir.glob("*_content_list.json"))
    if json_files:
        try:
            loaded = json.loads(json_files[0].read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                blocks = loaded
        except (OSError, UnicodeError, ValueError) as exc:
            logger.warning("Failed to read content list %s: %s", json_files[0], exc)
    pages = None
    pages_path = workdir / "page_chunks.json"
    if pages_path.is_file():
        try:
            loaded_pages = json.loads(pages_path.read_text(encoding="utf-8"))
            if isinstance(loaded_pages, list) and all(
                isinstance(page, dict)
                and type(page.get("page_index")) is int
                and isinstance(page.get("text"), str)
                for page in loaded_pages
            ):
                pages = loaded_pages
        except (OSError, UnicodeError, ValueError) as exc:
            logger.warning("Failed to read page chunks %s: %s", pages_path, exc)
    images = content_dir / "images"
    return markdown, blocks, pages, images if images.is_dir() else None


__all__ = [
    "MANIFEST_FILENAME",
    "cleanup_failed",
    "find_content_dir",
    "is_ready",
    "load_ir",
    "lookup",
    "reserve",
    "signature_dir",
    "source_hash_from_path",
    "write_manifest",
]
