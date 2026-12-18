"""Main LangGraph Self-RAG StateGraph assembly and compiled workflow."""

from langgraph.graph import END, START, StateGraph

from src.core.nodes import (
    direct_generation_node,
    grounded_generation_node,
    query_routing_node,
    rag_query_rewriting_node,
    rag_retrieval_evaluation_node,
    rag_retrieval_node,
    support_evaluation_node,
    utility_assessment_node,
)
from src.core.routing import (
    route_query_routing,
    route_rag_retrieval_evaluation,
    route_support_evaluation,
    route_utility_assessment,
)
from src.core.schema import State
from src.core.web_graph import web_subgraph

graph = StateGraph(state_schema=State)

graph.add_node("query_routing", query_routing_node)

graph.add_node("rag_query_rewriting", rag_query_rewriting_node)
graph.add_node("rag_retrieval", rag_retrieval_node)
graph.add_node("rag_retrieval_evaluation", rag_retrieval_evaluation_node)
graph.add_node("support_evaluation", support_evaluation_node)

graph.add_node("direct_generation", direct_generation_node)
graph.add_node("grounded_generation", grounded_generation_node)
graph.add_node("utility_assessment", utility_assessment_node)

graph.add_node("web_search", web_subgraph)

graph.add_edge(START, "query_routing")
graph.add_conditional_edges(
    source="query_routing",
    path=route_query_routing,
    path_map={
        "invoke_rag_retrieval": "rag_query_rewriting",
        "search_web": "web_search",
        "generate_directly": "direct_generation",
    },
)
graph.add_edge("direct_generation", END)

graph.add_edge("rag_query_rewriting", "rag_retrieval")
graph.add_edge("rag_retrieval", "rag_retrieval_evaluation")

graph.add_conditional_edges(
    source="rag_retrieval_evaluation",
    path=route_rag_retrieval_evaluation,
    path_map={
        "generate_rag_response": "grounded_generation",
        "search_web": "web_search",
    },
)

graph.add_edge("web_search", "grounded_generation")


graph.add_edge("grounded_generation", "support_evaluation")

graph.add_conditional_edges(
    source="support_evaluation",
    path=route_support_evaluation,
    path_map={
        "retry_generate_rag_response": "grounded_generation",
        "assess_utility": "utility_assessment",
    },
)

graph.add_conditional_edges(
    source="utility_assessment",
    path=route_utility_assessment,
    path_map={
        "retry_rag_query_rewriting": "rag_query_rewriting",
        "complete_workflow": END,
    },
)


workflow = graph.compile()


__all__: list[str] = [
    "graph",
    "workflow",
]
