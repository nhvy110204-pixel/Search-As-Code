"""Agent graph compilation with production-persistent state checkpoints."""
import logging

from langgraph.checkpoint.memory import MemorySaver
from app.graph.builders.graph_builder import build_agent_graph
from app.config.settings import settings

logger = logging.getLogger(__name__)


def _build_checkpointer():
    # RedisSaver requires RedisJSON and RediSearch. Local development and tests
    # use the regular Redis image, so keep startup independent of those modules.
    # Production compose uses Redis 8, which bundles the required capabilities.
    if settings.APP_ENV != "prod":
        return MemorySaver()
    try:
        from langgraph.checkpoint.redis import RedisSaver
        from app.services.core.redis_service import redis_cache_service

        if redis_cache_service.redis is None:
            raise RuntimeError("Redis client is unavailable")
        saver = RedisSaver(redis_client=redis_cache_service.redis)
        saver.setup()
        return saver
    except Exception:
        raise RuntimeError("Production LangGraph Redis checkpointer could not be initialized")

saver = _build_checkpointer()

agent_graph = build_agent_graph(checkpointer=saver)
