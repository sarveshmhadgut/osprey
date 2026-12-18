"""Unit tests for src.core.web_graph."""

from unittest.mock import MagicMock, patch

from langchain_core.runnables import RunnableLambda

from src.core.routing import route_web_search_extraction
from src.core.schema import State
from src.core.web_graph import web_subgraph


def test_web_subgraph_compiled_structure() -> None:
    """web_subgraph exposes expected nodes, linear flow, and conditional retry/exit edges."""
    graph_repr = web_subgraph.get_graph()
    node_ids = set(graph_repr.nodes.keys())
    assert {"__start__", "web_query_rewriting", "web_search", "web_search_extraction", "__end__"}.issubset(node_ids)

    edges = graph_repr.edges
    assert any(edge.source == "__start__" and edge.target == "web_query_rewriting" for edge in edges)
    assert any(edge.source == "web_query_rewriting" and edge.target == "web_search" for edge in edges)
    assert any(edge.source == "web_search" and edge.target == "web_search_extraction" for edge in edges)
    assert any(edge.source == "web_search_extraction" and edge.target == "web_query_rewriting" and edge.conditional for edge in edges)
    assert any(edge.source == "web_search_extraction" and edge.target == "__end__" and edge.conditional for edge in edges)


def test_web_subgraph_terminates_without_retry_when_relevant() -> None:
    """Compiled web_subgraph completes in one pass when search returns relevant content."""
    mock_web_search = MagicMock()
    mock_web_search.invoke.return_value = {"status": "success", "response": "Relevant content"}

    with (
        patch("src.core.nodes.get_model", return_value=RunnableLambda(lambda _: "Relevant content")),
        patch("src.core.nodes.web_search", mock_web_search),
    ):
        result = web_subgraph.invoke(State(user_query="osprey self-rag"))

    assert mock_web_search.invoke.call_count == 1
    assert result["web_search_results"] == "Relevant content"
    assert result["web_search_retry_count"] == 0


def test_web_subgraph_retries_and_terminates() -> None:
    """Compiled web_subgraph retries once when extraction is empty and recovers on the second attempt."""
    call_count = {"search": 0}

    def _fake_search(payload: dict[str, str], config: object | None = None) -> dict[str, str]:
        call_count["search"] += 1
        if call_count["search"] == 1:
            return {"status": "no_results", "response": ""}
        return {"status": "success", "response": "Recovered content"}

    def _fake_model(prompt_value: object) -> str:
        text = str(prompt_value)
        if "<web_search_context>" in text:
            return "Recovered content" if "Recovered content" in text else ""
        return f"osprey query attempt {call_count['search'] + 1}"

    mock_web_search = MagicMock()
    mock_web_search.invoke.side_effect = _fake_search

    with (
        patch("src.core.nodes.get_model", return_value=RunnableLambda(_fake_model)),
        patch("src.core.nodes.web_search", mock_web_search),
    ):
        result = web_subgraph.invoke(
            State(user_query="osprey self-rag"),
            config={"configurable": {"web_search_max_retries": 2}},
        )

    assert call_count["search"] == 2
    assert result["web_search_results"] == "Recovered content"
    assert result["web_search_retry_count"] == 1


def test_route_web_search_extraction_exhausted_returns_end() -> None:
    """route_web_search_extraction stops retrying once retry limit is reached."""
    state = State(user_query="osprey", web_search_results="", web_search_retry_count=2)
    assert route_web_search_extraction(state, config={"configurable": {"web_search_max_retries": 2}}) == "exit_web_search"
