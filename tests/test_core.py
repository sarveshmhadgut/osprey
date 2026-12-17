from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from pytest import MonkeyPatch

import src.config as config_module
from src.core.graph import workflow
from src.core.nodes import (
    route_query_routing,
    route_rag_retrieval_evaluation,
    route_support_evaluation,
    route_utility_assessment,
)
from src.core.schema import State
from src.util.helpers import generate_uuid, get_available_rag_documents


def test_state_defaults() -> None:
    state = State(user_query="What is Self-RAG?")
    assert state.user_query == "What is Self-RAG?"
    assert state.query_routing == "direct_generation"
    assert state.generated_response == ""


def test_generate_uuid_deterministic() -> None:
    first = generate_uuid("self-rag-test")
    second = generate_uuid("self-rag-test")
    assert first == second
    assert len(first) == 36


def test_workflow_compiled() -> None:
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


def test_route_support_evaluation_retries_rag() -> None:
    state = State(
        user_query="What is Self-RAG?",
        query_routing="local_rag",
        support_status="partially_supported",
        rag_retrieval_retry_count=0,
    )
    config: RunnableConfig = {"configurable": {"rag_retrieval_max_retries": 1}}
    assert route_support_evaluation(state, config=config) == "retry_generate_rag_response"


def test_route_support_evaluation_skips_when_fully_supported() -> None:
    state = State(
        user_query="What is Self-RAG?",
        query_routing="local_rag",
        support_status="fully_supported",
        rag_retrieval_retry_count=0,
    )
    assert route_support_evaluation(state) == "assess_utility"


def test_route_support_evaluation_exhausted_retries() -> None:
    state = State(
        user_query="What is Self-RAG?",
        query_routing="local_rag",
        support_status="no_support",
        rag_retrieval_retry_count=2,
    )
    assert route_support_evaluation(state) == "assess_utility"


def test_support_evaluation_wired_to_grounded_generation_and_utility_assessment() -> None:
    graph_edges = workflow.get_graph().edges
    assert any(edge.source == "support_evaluation" and edge.target == "grounded_generation" and edge.conditional for edge in graph_edges)
    assert any(edge.source == "support_evaluation" and edge.target == "utility_assessment" and edge.conditional for edge in graph_edges)


def test_route_support_evaluation_respects_configurable_overrides() -> None:
    state = State(
        user_query="What is Self-RAG?",
        query_routing="local_rag",
        support_status="partially_supported",
        rag_retrieval_retry_count=1,
    )
    config: RunnableConfig = {"configurable": {"rag_retrieval_max_retries": 1}}
    assert route_support_evaluation(state, config=config) == "assess_utility"


def test_web_search_wired_to_grounded_generation() -> None:
    graph_edges = workflow.get_graph().edges
    assert any(edge.source == "web_search" and edge.target == "grounded_generation" and not edge.conditional for edge in graph_edges)


def test_route_rag_retrieval_evaluation() -> None:
    relevant_state = State(
        user_query="What is Self-RAG?",
        retrieved_rag_documents=[Document(page_content="Self-RAG uses reflection tokens.")],
        rag_retrieval_relevance=True,
    )
    assert route_rag_retrieval_evaluation(relevant_state) == "generate_rag_response"

    irrelevant_state = State(
        user_query="What is Self-RAG?",
        retrieved_rag_documents=[],
        rag_retrieval_relevance=False,
    )
    assert route_rag_retrieval_evaluation(irrelevant_state) == "search_web"


def test_rag_retrieval_evaluation_edges_wired() -> None:
    graph_edges = workflow.get_graph().edges
    assert any(edge.source == "rag_retrieval" and edge.target == "rag_retrieval_evaluation" and not edge.conditional for edge in graph_edges)
    assert any(edge.source == "rag_retrieval_evaluation" and edge.target == "grounded_generation" and edge.conditional for edge in graph_edges)
    assert any(edge.source == "rag_retrieval_evaluation" and edge.target == "web_search" and edge.conditional for edge in graph_edges)


def test_direct_generation_wired() -> None:
    graph_edges = workflow.get_graph().edges
    assert any(edge.source == "query_routing" and edge.target == "direct_generation" and edge.conditional for edge in graph_edges)
    assert any(edge.source == "direct_generation" and edge.target == "__end__" and not edge.conditional for edge in graph_edges)


def test_route_utility_assessment_retries_query_rewriting() -> None:
    state = State(
        user_query="What is Self-RAG?",
        utility_category="not_useful",
        rag_query_rewriting_current_retries=0,
    )
    config: RunnableConfig = {"configurable": {"rag_query_rewriting_max_retries": 2}}
    assert route_utility_assessment(state, config=config) == "retry_rag_query_rewriting"


def test_route_utility_assessment_skips_when_useful_or_exhausted() -> None:
    useful_state = State(
        user_query="What is Self-RAG?",
        utility_category="useful",
        rag_query_rewriting_current_retries=0,
    )
    exhausted_state = State(
        user_query="What is Self-RAG?",
        utility_category="not_useful",
        rag_query_rewriting_current_retries=2,
    )
    config: RunnableConfig = {"configurable": {"rag_query_rewriting_max_retries": 2}}
    assert route_utility_assessment(useful_state, config=config) == "end_workflow"
    assert route_utility_assessment(exhausted_state, config=config) == "end_workflow"


def test_route_utility_assessment_skips_for_direct_web_route() -> None:
    web_state = State(
        user_query="What is the latest Python release?",
        query_routing="web_search",
        utility_category="not_useful",
        rag_query_rewriting_current_retries=0,
    )
    config: RunnableConfig = {"configurable": {"rag_query_rewriting_max_retries": 2}}
    assert route_utility_assessment(web_state, config=config) == "end_workflow"


def test_route_query_routing_three_way() -> None:
    assert route_query_routing(State(user_query="PL/SQL cursor?", query_routing="local_rag")) == "invoke_rag_retrieval"
    assert route_query_routing(State(user_query="Latest Python?", query_routing="web_search")) == "search_web"
    assert route_query_routing(State(user_query="2 + 2?", query_routing="direct_generation")) == "generate_directly"


def test_direct_web_search_wired_from_query_routing() -> None:
    graph_edges = workflow.get_graph().edges
    assert any(edge.source == "query_routing" and edge.target == "web_search" and edge.conditional for edge in graph_edges)


def test_get_available_rag_documents_recursive(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    nested_dir = tmp_path / "sql"
    nested_dir.mkdir(parents=True)
    (tmp_path / "root.pdf").write_text("root", encoding="utf-8")
    (nested_dir / "8.3-PL_SQL.pdf").write_text("plsql", encoding="utf-8")
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")

    monkeypatch.setattr(config_module, "get_app_paths", lambda: SimpleNamespace(documents_dirpath=tmp_path))
    assert get_available_rag_documents() == "root.pdf, sql/8.3-PL_SQL.pdf"
