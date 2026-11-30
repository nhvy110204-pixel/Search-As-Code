from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping


@dataclass(frozen=True)
class ParserSignature:
    engine: str
    engine_version: str
    params: tuple[tuple[str, str], ...]

    def hash(self) -> str:
        payload = {
            "engine": self.engine,
            "engine_version": self.engine_version,
            "params": [list(item) for item in self.params],
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def build(
        cls, engine: str, engine_version: str, params: Mapping[str, object]
    ) -> ParserSignature:
        items = tuple(sorted((str(key), str(value)) for key, value in params.items()))
        return cls(engine=engine, engine_version=engine_version or "", params=items)


__all__ = ["ParserSignature"]
