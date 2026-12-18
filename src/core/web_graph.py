"""Compiled web search fallback LangGraph subgraph with retry loop."""

from langgraph.graph import END, START, StateGraph

from src.core.nodes import (
    web_query_rewriting_node,
    web_search_extraction_node,
    web_search_node,
)
from src.core.routing import route_web_search_extraction
from src.core.schema import State

web_graph = StateGraph(state_schema=State)

web_graph.add_node("web_query_rewriting", web_query_rewriting_node)
web_graph.add_node("web_search", web_search_node)
web_graph.add_node("web_search_extraction", web_search_extraction_node)

web_graph.add_edge(START, "web_query_rewriting")
web_graph.add_edge("web_query_rewriting", "web_search")
web_graph.add_edge("web_search", "web_search_extraction")

web_graph.add_conditional_edges(
    source="web_search_extraction",
    path=route_web_search_extraction,
    path_map={
        "retry_web_search": "web_query_rewriting",
        "exit_web_search": END,
    },
)

web_subgraph = web_graph.compile()


__all__: list[str] = [
    "web_graph",
    "web_subgraph",
]
