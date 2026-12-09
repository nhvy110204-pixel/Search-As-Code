from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any


RETRIEVAL_ARTIFACT_SCHEMA_VERSION = 1
logger = logging.getLogger(__name__)
_sequence_lock = threading.Lock()
_last_sequence = 0


def _next_sequence() -> int:
    """Return a process-wide monotonic sequence even on coarse Windows clocks."""
    global _last_sequence
    with _sequence_lock:
        _last_sequence = max(time.monotonic_ns(), _last_sequence + 1)
        return _last_sequence


class RetrievalArtifactWriteError(RuntimeError):
    """Raised when a retrieval result cannot be persisted for graph validation."""


def begin_retrieval_artifact(
    state_dir: Path,
    run_id: str,
    turn_id: int,
) -> tuple[Path, dict[str, Any]]:
    # Monotonic time preserves call order if the wall clock is adjusted during a turn.
    sequence = _next_sequence()
    retrieval_id = str(uuid.uuid4())
    artifact = {
        "schema_version": RETRIEVAL_ARTIFACT_SCHEMA_VERSION,
        "run_id": run_id,
        "turn_id": turn_id,
        "retrieval_id": retrieval_id,
        "sequence": sequence,
        "status": "started",
    }
    path = state_dir / f"retrieval_turn_{turn_id}_{sequence}_{retrieval_id}.json"
    write_retrieval_artifact(path, artifact)
    return path, artifact


def complete_retrieval_artifact(
    path: Path,
    artifact: dict[str, Any],
    hits: list[Any],
    *,
    status: str = "completed",
    variant_status: dict[str, str] | None = None,
    degraded: bool | None = None,
    total_before_dedup: int | None = None,
    error_type: str | None = None,
) -> None:
    if status not in {"completed", "partial", "failed"}:
        raise ValueError("retrieval artifact status must be completed, partial, or failed")
    completed = {
        **artifact,
        "status": status,
        "hits": hits,
    }
    if variant_status is not None:
        completed["variant_status"] = variant_status
    if degraded is not None:
        completed["degraded"] = degraded
    if total_before_dedup is not None:
        completed["total_before_dedup"] = total_before_dedup
    if error_type is not None:
        completed["error_type"] = error_type
    write_retrieval_artifact(path, completed)


def fail_retrieval_artifact(
    path: Path,
    artifact: dict[str, Any],
    error_type: str,
) -> None:
    failed = {
        **artifact,
        "status": "failed",
        "error_type": error_type,
    }
    write_retrieval_artifact(path, failed)


def write_retrieval_artifact(path: Path, artifact: dict[str, Any]) -> None:
    temporary_path: Path | None = None
    try:
        # This trusted SDK writer runs inside the same process as generated code.
        # The sandbox patches Path.is_dir() to block reads outside STATE_DIR, so
        # Path.mkdir(exist_ok=True) would invoke that guard when the separately
        # mounted evidence directory already exists. Use the OS primitive here;
        # generated code still cannot inspect this private directory.
        os.makedirs(os.fspath(path.parent), exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=os.fspath(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(artifact, temporary_file, ensure_ascii=False)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    except (OSError, TypeError, ValueError) as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Unable to clean temporary retrieval artifact",
                    extra={"error_type": type(exc).__name__},
                )
        logger.error(
            "Unable to persist retrieval artifact (%s)",
            type(exc).__name__,
            extra={"error_type": type(exc).__name__},
        )
        raise RetrievalArtifactWriteError(
            "Retrieval artifact could not be persisted."
        ) from exc
