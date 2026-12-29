from __future__ import annotations

import logging
import threading
import uuid
from typing import Any

logger = logging.getLogger(__name__)


def hit_key(hit: Any) -> tuple[str, str]:
    if isinstance(hit, dict):
        metadata = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
        chunk_id = str(metadata.get("chunk_id") or hit.get("chunk_id") or hit.get("id") or "")
        digest = str(metadata.get("source_digest") or hit.get("source_digest") or "")
        return chunk_id, digest
    metadata = getattr(hit, "metadata", None) or {}
    if isinstance(metadata, dict):
        chunk_id = str(metadata.get("chunk_id") or getattr(hit, "id", "") or "")
        digest = str(metadata.get("source_digest") or "")
        return chunk_id, digest
    return str(getattr(hit, "id", "") or ""), ""


def _hit_to_dict(hit: Any) -> dict[str, Any]:
    if isinstance(hit, dict):
        return dict(hit)
    dump = getattr(hit, "model_dump", None)
    if callable(dump):
        try:
            return dict(dump(mode="json"))
        except TypeError:
            return dict(dump())
    return {"id": str(getattr(hit, "id", "")), "content": str(getattr(hit, "content", ""))}


class EvidenceRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_key: dict[tuple[str, str], dict[str, Any]] = {}
        self._by_index: dict[int, dict[str, Any]] = {}
        self._next_index = 1

    def register_hit(
        self, hit: Any, *, evidence_index: int | None = None
    ) -> dict[str, Any]:
        data = _hit_to_dict(hit)
        chunk_id, digest = hit_key(data)
        key = (chunk_id, digest)
        with self._lock:
            existing = self._by_key.get(key) if chunk_id else None
            if existing is not None:
                return dict(existing)
            if evidence_index is not None and evidence_index not in self._by_index:
                index = int(evidence_index)
            else:
                index = self._next_index
                while index in self._by_index:
                    index += 1
            self._next_index = max(self._next_index, index + 1)
            record = dict(data)
            metadata = dict(record.get("metadata") or {}) if isinstance(record.get("metadata"), dict) else {}
            metadata.setdefault("chunk_id", chunk_id or None)
            metadata.setdefault("source_digest", digest or None)
            record["metadata"] = metadata
            record["chunk_id"] = chunk_id or None
            record["source_digest"] = digest or None
            record["evidence_index"] = index
            record["registry_index"] = index
            if chunk_id:
                self._by_key[key] = record
            self._by_index[index] = record
            return dict(record)

    def register_hits(
        self, hits: list[Any], *, evidence_indexes: list[int] | None = None
    ) -> list[dict[str, Any]]:
        indexes = evidence_indexes or [None] * len(hits or [])
        return [
            self.register_hit(hit, evidence_index=index)
            for hit, index in zip(hits or [], indexes)
        ]

    def get_by_index(self, evidence_index: int) -> dict[str, Any] | None:
        with self._lock:
            record = self._by_index.get(int(evidence_index))
            return dict(record) if record else None

    def get_by_key(self, chunk_id: str, source_digest: str = "") -> dict[str, Any] | None:
        with self._lock:
            record = self._by_key.get((str(chunk_id), str(source_digest or "")))
            return dict(record) if record else None

    def __contains__(self, key: tuple[str, str]) -> bool:
        with self._lock:
            return key in self._by_key

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_index)

    def list_records(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(self._by_index[i]) for i in sorted(self._by_index)]

    def to_state(self) -> dict[str, Any]:
        return {
            "next_index": self._next_index,
            "records": self.list_records(),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any] | None) -> "EvidenceRegistry":
        registry = cls()
        if not state:
            return registry
        for record in state.get("records", []) or []:
            if not isinstance(record, dict):
                continue
            chunk_id, digest = hit_key(record)
            index = record.get("evidence_index") or record.get("registry_index")

            registry.register_hit(record, evidence_index=int(index) if index else None)
        nxt = state.get("next_index")
        if isinstance(nxt, int) and nxt > registry._next_index:
            registry._next_index = nxt
        return registry


def register_sandbox_hits(
    registry: EvidenceRegistry, hits: list[Any]
) -> list[dict[str, Any]]:
    return registry.register_hits(list(hits or []))


__all__ = ["EvidenceRegistry", "hit_key", "register_sandbox_hits"]
