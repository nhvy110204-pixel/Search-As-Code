"""Agent graph compilation with in-memory checkpoints."""
import logging

from langgraph.checkpoint.memory import MemorySaver

from app.graph.builders.graph_builder import build_agent_graph

logger = logging.getLogger(__name__)

# Each SaC run uses its own thread id and the graph has no resume logic, so an
# in-memory checkpointer is sufficient. This avoids requiring RedisJSON and
# RediSearch in production just to persist checkpoints nobody reads back.
saver = MemorySaver()

agent_graph = build_agent_graph(checkpointer=saver)
