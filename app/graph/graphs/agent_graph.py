"""Agent graph compilation with checkpointer."""

from langgraph.checkpoint.memory import MemorySaver
from app.graph.builders.graph_builder import build_agent_graph

# MemorySaver hỗ trợ đầy đủ các phương thức async (aget_tuple, aput, astream_events)
saver = MemorySaver()

# Biên dịch đồ thị agent với checkpointer
agent_graph = build_agent_graph(checkpointer=saver)
