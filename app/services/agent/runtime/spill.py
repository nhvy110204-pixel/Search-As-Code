"""SpillStore: offload oversized sandbox output to ``state_dir/spill/``.

When sandbox stdout exceeds ``MEMORY_SPILL_THRESHOLD_TOKENS`` the executor
writes the full payload here and the observation only carries an opaque
locator plus head/tail previews. The model re-reads slices through
``sdk.read_spill()`` (local direct read or the internal SDK endpoint in
runner mode). Spill files live under the run's ``state_dir`` which
``chat/stream.py`` ``rmtree``s at end of run, so a locator is only valid
within the run that created it — that is a deliberate, documented limit
(cross-run spill would need object storage, out of scope for M0).
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from app.config.settings import settings
from app.core.utils import count_tokens
from app.sdk.low_level.spill import new_locator, spill_dir_for

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpillRef:
    locator: str
    total_chars: int
    total_tokens: int
    bytes_written: int


class SpillStore:
    """Write-only spill store bound to one run's ``state_dir``."""

    def __init__(self, state_dir: str | Path, *, max_bytes_per_run: int | None = None):
        self.state_dir = Path(state_dir)
        self.spill_dir = spill_dir_for(self.state_dir)
        self.max_bytes_per_run = (
            settings.MEMORY_SPILL_MAX_BYTES_PER_RUN
            if max_bytes_per_run is None
            else max_bytes_per_run
        )

    def _current_bytes(self) -> int:
        total = 0
        if self.spill_dir.is_dir():
            for entry in self.spill_dir.iterdir():
                if entry.is_file():
                    try:
                        total += entry.stat().st_size
                    except OSError:
                        continue
        return total

    def exceeds_threshold(self, text: str) -> bool:
        return bool(text) and count_tokens(text) > settings.MEMORY_SPILL_THRESHOLD_TOKENS

    def store(self, text: str, *, turn: int | None = None) -> SpillRef | None:
        """Persist ``text``; return ``None`` when the per-run budget is spent
        (caller then falls back to plain truncation)."""
        if not text:
            return None
        payload = text.encode("utf-8", errors="replace")
        if self._current_bytes() + len(payload) > self.max_bytes_per_run:
            logger.warning(
                "Spill budget exhausted state_dir=%s bytes=%s limit=%s",
                self.state_dir, self._current_bytes(), self.max_bytes_per_run,
            )
            return None
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        locator = new_locator(turn)
        target = self.spill_dir / locator
        # Write via a temp sibling + rename so a partial write never leaves a
        # half file visible under the final locator.
        tmp = self.spill_dir / f".{locator}.tmp"
        tmp.write_bytes(payload)
        os.replace(tmp, target)
        ref = SpillRef(
            locator=locator,
            total_chars=len(text),
            total_tokens=count_tokens(text),
            bytes_written=len(payload),
        )
        try:
            from app.observability.metrics import MEMORY_SPILL_TOTAL

            MEMORY_SPILL_TOTAL.labels(source="stdout").inc()
        except Exception:
            logger.debug("Failed to record spill metric", exc_info=True)
        return ref
