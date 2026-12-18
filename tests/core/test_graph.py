"""Unit tests for src.core.graph."""

from typing import Any
from unittest.mock import patch

from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

from src.core.graph import workflow
from src.core.schema import QueryRoutingSchema, State


def test_compiled_workflow_has_expected_nodes() -> None:
    """Compiled workflow exposes core routing, RAG, and evaluation nodes."""
    node_names = set(workflow.get_graph().nodes.keys())
    assert {"query_routing", "rag_retrieval", "grounded_generation", "support_evaluation", "utility_assessment"} <= node_names


def test_workflow_compiled() -> None:
    """Compiled workflow contains all expected nodes and core edges."""
    assert workflow is not None
    assert hasattr(workflow, "invoke")
    graph_repr = workflow.get_graph()
    expected_nodes = {
        "__start__",
        "query_routing",
        "rag_query_rewriting",
        "rag_retrieval",
        "rag_retrieval_evaluation",
        "support_evaluation",
        "direct_generation",
        "grounded_generation",
        "utility_assessment",
        "web_search",
        "__end__",
    }
    assert expected_nodes.issubset(set(graph_repr.nodes.keys()))

    edges = graph_repr.edges
    assert any(edge.source == "__start__" and edge.target == "query_routing" for edge in edges)
    assert any(edge.source == "direct_generation" and edge.target == "__end__" for edge in edges)
    assert any(edge.source == "rag_query_rewriting" and edge.target == "rag_retrieval" for edge in edges)
    assert any(edge.source == "rag_retrieval" and edge.target == "rag_retrieval_evaluation" for edge in edges)
    assert any(edge.source == "grounded_generation" and edge.target == "support_evaluation" for edge in edges)
    assert any(edge.source == "utility_assessment" and edge.target == "__end__" and edge.conditional for edge in edges)


def test_support_evaluation_wired_to_grounded_generation_and_utility_assessment() -> None:
    """support_evaluation routes conditionally to grounded_generation and utility_assessment."""
    graph_edges = workflow.get_graph().edges
    assert any(edge.source == "support_evaluation" and edge.target == "grounded_generation" and edge.conditional for edge in graph_edges)
    assert any(edge.source == "support_evaluation" and edge.target == "utility_assessment" and edge.conditional for edge in graph_edges)


def test_web_search_wired_to_grounded_generation() -> None:
    """web_search connects unconditionally to grounded_generation."""
    graph_edges = workflow.get_graph().edges
    assert any(edge.source == "web_search" and edge.target == "grounded_generation" and not edge.conditional for edge in graph_edges)


def test_rag_retrieval_evaluation_edges_wired() -> None:
    """rag_retrieval_evaluation wires incoming and conditional outgoing edges."""
    graph_edges = workflow.get_graph().edges
    assert any(edge.source == "rag_retrieval" and edge.target == "rag_retrieval_evaluation" and not edge.conditional for edge in graph_edges)
    assert any(edge.source == "rag_retrieval_evaluation" and edge.target == "grounded_generation" and edge.conditional for edge in graph_edges)
    assert any(edge.source == "rag_retrieval_evaluation" and edge.target == "web_search" and edge.conditional for edge in graph_edges)


def test_direct_generation_wired() -> None:
    """query_routing conditionally routes to direct_generation which terminates at __end__."""
    graph_edges = workflow.get_graph().edges
    assert any(edge.source == "query_routing" and edge.target == "direct_generation" and edge.conditional for edge in graph_edges)
    assert any(edge.source == "direct_generation" and edge.target == "__end__" and not edge.conditional for edge in graph_edges)


def test_direct_web_search_wired_from_query_routing() -> None:
    """query_routing conditionally routes directly to web_search."""
    graph_edges = workflow.get_graph().edges
    assert any(edge.source == "query_routing" and edge.target == "web_search" and edge.conditional for edge in graph_edges)


def test_workflow_invoke_end_to_end_mocked() -> None:
    """Compiled workflow executes query_routing -> direct_generation -> END with mocked model."""

    class _StubChatModel(Runnable[Any, str]):
        def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> str:
            return "Mocked end-to-end answer."

        def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, QueryRoutingSchema]:
            def _route(_: Any) -> QueryRoutingSchema:
                return QueryRoutingSchema(query_routing="direct_generation")

            return RunnableLambda(_route)

    with patch("src.core.nodes.get_model", return_value=_StubChatModel()):
        final_state = workflow.invoke(State(user_query="What is 2 + 2?"))

    assert final_state["query_routing"] == "direct_generation"
    assert final_state["generated_response"] == "Mocked end-to-end answer."
