"""Runtime helpers for the agent execution loop.

Phase 0.5 introduces :mod:`app.services.agent.runtime.db`, the seam that keeps
blocking database work off the FastAPI event loop while the synchronous
SQLAlchemy engine is still in use.
"""

from __future__ import annotations

__all__ = ["db", "cancellation", "telemetry"]
