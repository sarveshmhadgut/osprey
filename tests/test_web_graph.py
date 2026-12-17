from langgraph.graph import END, START, StateGraph

from src.core.nodes import route_web_search_extraction
from src.core.schema import State
from src.core.web_graph import web_subgraph


def test_web_subgraph_compiled_structure() -> None:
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
    rewritten_calls: list[int] = []

    def fake_rewrite(state: State) -> dict[str, object]:
        rewritten_calls.append(1)
        return {"rewritten_web_query": f"{state.user_query} rewritten"}

    def fake_search(state: State) -> dict[str, object]:
        return {"web_search_results": "Relevant content"}

    def fake_extract(state: State) -> dict[str, object]:
        return {"web_search_retry_count": state.web_search_retry_count}

    graph = StateGraph(state_schema=State)
    graph.add_node("web_query_rewriting", fake_rewrite)
    graph.add_node("web_search", fake_search)
    graph.add_node("web_search_extraction", fake_extract)
    graph.add_edge(START, "web_query_rewriting")
    graph.add_edge("web_query_rewriting", "web_search")
    graph.add_edge("web_search", "web_search_extraction")
    graph.add_conditional_edges(
        source="web_search_extraction",
        path=route_web_search_extraction,
        path_map={
            "invoke_web_search_extraction": END,
            "retry_web_search": "web_query_rewriting",
            "end_workflow": END,
        },
    )

    compiled = graph.compile()
    result = compiled.invoke(State(user_query="osprey self-rag"))

    assert len(rewritten_calls) == 1
    assert result["web_search_results"] == "Relevant content"


def test_web_subgraph_retries_and_terminates() -> None:
    attempts = {"count": 0}

    def fake_rewrite(state: State) -> dict[str, object]:
        return {"rewritten_web_query": f"{state.user_query} attempt {attempts['count']}"}

    def fake_search(state: State) -> dict[str, object]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return {"web_search_results": ""}
        return {"web_search_results": "Recovered content"}

    def fake_extract(state: State) -> dict[str, object]:
        if attempts["count"] == 1:
            return {"web_search_retry_count": 1}
        return {"web_search_retry_count": 1}

    graph = StateGraph(state_schema=State)
    graph.add_node("web_query_rewriting", fake_rewrite)
    graph.add_node("web_search", fake_search)
    graph.add_node("web_search_extraction", fake_extract)
    graph.add_edge(START, "web_query_rewriting")
    graph.add_edge("web_query_rewriting", "web_search")
    graph.add_edge("web_search", "web_search_extraction")
    graph.add_conditional_edges(
        source="web_search_extraction",
        path=route_web_search_extraction,
        path_map={
            "invoke_web_search_extraction": END,
            "retry_web_search": "web_query_rewriting",
            "end_workflow": END,
        },
    )

    compiled = graph.compile()
    result = compiled.invoke(
        State(user_query="osprey self-rag"),
        config={"configurable": {"web_search_max_retries": 2}},
    )

    assert attempts["count"] == 2
    assert result["web_search_results"] == "Recovered content"
