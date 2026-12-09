from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.shared.retrieval_artifacts import RETRIEVAL_ARTIFACT_SCHEMA_VERSION


_RETRIEVAL_FILE = re.compile(
    r"retrieval_turn_(\d+)_(\d+)_([0-9a-f-]{36})\.json$"
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvidenceArtifactLoad:
    status: str
    hits: list[Any]
    retrieval_count: int = 0
    error_types: tuple[str, ...] = ()
    degraded: bool = False
    variant_status: dict[str, str] = field(default_factory=dict)


def load_turn_evidence(
    state_dir: Path,
    run_id: str,
    turn_id: int,
) -> EvidenceArtifactLoad:
    """Load and deterministically aggregate only artifacts for this run and turn."""
    candidates = sorted(
        (
            path
            for path in state_dir.glob(f"retrieval_turn_{turn_id}_*.json")
            if _RETRIEVAL_FILE.fullmatch(path.name)
        ),
        key=lambda path: (
            int(_RETRIEVAL_FILE.fullmatch(path.name).group(2)),
            _RETRIEVAL_FILE.fullmatch(path.name).group(3),
        ),
    )
    if not candidates:
        return EvidenceArtifactLoad(status="missing", hits=[])

    artifacts: list[tuple[int, str, list[Any]]] = []
    structural_errors: list[str] = []
    soft_errors: list[str] = []
    degraded = False
    variant_status: dict[str, str] = {}
    for path in candidates:
        if path.is_symlink():
            structural_errors.append("invalid_file_type")
            continue
        filename_match = _RETRIEVAL_FILE.fullmatch(path.name)
        if filename_match is None:
            structural_errors.append("invalid_filename")
            continue
        filename_turn = int(filename_match.group(1))
        filename_sequence = int(filename_match.group(2))
        filename_retrieval_id = filename_match.group(3)
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            logger.warning(
                "Unable to read retrieval artifact",
                extra={"error_type": type(exc).__name__},
            )
            structural_errors.append("unreadable")
            continue

        if not isinstance(artifact, dict):
            structural_errors.append("invalid_shape")
            continue
        if (
            type(artifact.get("schema_version")) is not int
            or artifact.get("schema_version") != RETRIEVAL_ARTIFACT_SCHEMA_VERSION
        ):
            structural_errors.append("unsupported_schema")
            continue
        if (
            artifact.get("run_id") != run_id
            or type(artifact.get("turn_id")) is not int
            or artifact.get("turn_id") != turn_id
            or filename_turn != turn_id
        ):
            structural_errors.append("scope_mismatch")
            continue
        if (
            artifact.get("retrieval_id") != filename_retrieval_id
            or type(artifact.get("sequence")) is not int
            or artifact.get("sequence") != filename_sequence
        ):
            structural_errors.append("identity_mismatch")
            continue

        artifact_variant_status = artifact.get("variant_status")
        if isinstance(artifact_variant_status, dict):
            variant_status.update(
                {
                    str(key): value
                    for key, value in artifact_variant_status.items()
                    if isinstance(value, str)
                }
            )
        if artifact.get("degraded") is True:
            degraded = True

        status = artifact.get("status")
        if status == "failed":
            error_type = artifact.get("error_type")
            soft_errors.append(
                "provider_error"
                if isinstance(error_type, str) and error_type
                else "failed_retrieval"
            )
            degraded = True
            continue
        if status == "started":
            soft_errors.append("incomplete")
            degraded = True
            continue
        if status not in {"completed", "partial"} or not isinstance(
            artifact.get("hits"), list
        ):
            structural_errors.append("invalid_shape")
            continue
        if status == "partial":
            degraded = True
        artifacts.append(
            (filename_sequence, filename_retrieval_id, artifact["hits"])
        )

    if structural_errors:
        status = "provider_error" if "provider_error" in structural_errors else "invalid"
        logger.warning(
            "Retrieval artifact validation failed",
            extra={"error_types": sorted(set(structural_errors))},
        )
        return EvidenceArtifactLoad(
            status=status,
            hits=[],
            retrieval_count=len(candidates),
            error_types=tuple(sorted(set(structural_errors))),
            degraded=degraded,
            variant_status=variant_status,
        )

    artifacts.sort(key=lambda item: (item[0], item[1]))
    aggregated_hits: list[Any] = []
    seen_sources: set[tuple[str, str, str]] = set()
    for _, _, hits in artifacts:
        for hit in hits:
            source_key = _source_identity(hit)
            if source_key is not None and source_key in seen_sources:
                continue
            if source_key is not None:
                seen_sources.add(source_key)
            aggregated_hits.append(hit)

    if aggregated_hits:
        return EvidenceArtifactLoad(
            status="partial" if degraded or soft_errors else "completed",
            hits=aggregated_hits,
            retrieval_count=len(artifacts),
            error_types=tuple(sorted(set(soft_errors))),
            degraded=degraded or bool(soft_errors),
            variant_status=variant_status,
        )
    if soft_errors:
        return EvidenceArtifactLoad(
            status=(
                "provider_error" if "provider_error" in soft_errors else "invalid"
            ),
            hits=[],
            retrieval_count=len(artifacts),
            error_types=tuple(sorted(set(soft_errors))),
            degraded=True,
            variant_status=variant_status,
        )
    return EvidenceArtifactLoad(
        status="empty",
        hits=[],
        retrieval_count=len(artifacts),
        degraded=degraded,
        variant_status=variant_status,
    )


def _source_identity(hit: Any) -> tuple[str, str, str] | None:
    if not isinstance(hit, dict):
        return None
    metadata = hit.get("metadata")
    if not isinstance(metadata, dict):
        return None
    document_id = metadata.get("document_id")
    chunk_id = metadata.get("chunk_id")
    if isinstance(document_id, str) and document_id and isinstance(chunk_id, str) and chunk_id:
        return ("chunk", document_id, chunk_id)
    hit_id = hit.get("id")
    if isinstance(hit_id, str) and hit_id:
        return ("hit", hit_id, "")
    return None


__all__ = ["EvidenceArtifactLoad", "load_turn_evidence"]
