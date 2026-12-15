"""One-off Qdrant backfill for the M1 payload schema.

Scrolls the memories collection and sets ``project_id=""`` /
``memory_layer="l3_global"`` on points that predate the project-scoped
payload (recall filters on those fields would otherwise miss every legacy
point; recall also tolerates missing fields while this runs).

Usage (from ``backend/``):  python scripts/backfill_memory_payloads.py
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import settings  # noqa: E402
from app.core.qdrant import qdrant_manager  # noqa: E402

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def main() -> None:
    client = qdrant_manager.client
    collection = settings.QDRANT_COLLECTION_MEMORIES
    offset = None
    scanned = updated = 0
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            scanned += 1
            payload = point.payload or {}
            patch = {}
            if "project_id" not in payload or payload.get("project_id") is None:
                patch["project_id"] = ""
            if not payload.get("memory_layer"):
                patch["memory_layer"] = "l3_global"
            if patch:
                client.set_payload(
                    collection_name=collection,
                    payload=patch,
                    points=[point.id],
                )
                updated += 1
        if offset is None:
            break
    logger.info("Memory payload backfill done: scanned=%s updated=%s", scanned, updated)


if __name__ == "__main__":
    main()
