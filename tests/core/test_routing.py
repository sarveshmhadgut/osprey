"""Unit tests for src.core.routing."""

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig

from src.core.routing import (
    route_query_routing,
    route_rag_retrieval_evaluation,
    route_support_evaluation,
    route_utility_assessment,
    route_web_search_extraction,
)
from src.core.schema import State
from src.exception import ValidationError


def test_route_web_search_extraction_branches() -> None:
    """route_web_search_extraction extracts when results exist, retries when empty, or ends."""
    config: RunnableConfig = {"configurable": {"web_search_max_retries": 2}}

    with_results = State(user_query="latest Python", web_search_results="Python 3.14 released.")
    assert route_web_search_extraction(with_results, config=config) == "exit_web_search"

    empty_can_retry = State(user_query="latest Python", web_search_results="", web_search_retry_count=0)
    assert route_web_search_extraction(empty_can_retry, config=config) == "retry_web_search"

    empty_exhausted = State(user_query="latest Python", web_search_results="   ", web_search_retry_count=2)
    assert route_web_search_extraction(empty_exhausted, config=config) == "exit_web_search"


def test_routing_functions_direct_import() -> None:
    """Routing functions imported from src.core.routing return expected edge labels."""
    assert route_query_routing(State(user_query="hi", query_routing="direct_generation")) == "generate_directly"
    assert route_rag_retrieval_evaluation(State(user_query="hi", rag_retrieval_relevance=False)) == "search_web"
    assert route_support_evaluation(State(user_query="hi", query_routing="local_rag", support_status="fully_supported")) == "assess_utility"
    assert route_utility_assessment(State(user_query="hi", utility_category="useful")) == "complete_workflow"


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


def test_route_support_evaluation_respects_configurable_overrides() -> None:
    state = State(
        user_query="What is Self-RAG?",
        query_routing="local_rag",
        support_status="partially_supported",
        rag_retrieval_retry_count=1,
    )
    config: RunnableConfig = {"configurable": {"rag_retrieval_max_retries": 1}}
    assert route_support_evaluation(state, config=config) == "assess_utility"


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
    assert route_utility_assessment(useful_state, config=config) == "complete_workflow"
    assert route_utility_assessment(exhausted_state, config=config) == "complete_workflow"


def test_route_utility_assessment_skips_for_direct_web_route() -> None:
    web_state = State(
        user_query="What is the latest Python release?",
        query_routing="web_search",
        utility_category="not_useful",
        rag_query_rewriting_current_retries=0,
    )
    config: RunnableConfig = {"configurable": {"rag_query_rewriting_max_retries": 2}}
    assert route_utility_assessment(web_state, config=config) == "complete_workflow"


def test_route_query_routing_three_way() -> None:
    assert route_query_routing(State(user_query="SQL cursor?", query_routing="local_rag")) == "invoke_rag_retrieval"
    assert route_query_routing(State(user_query="Latest Python?", query_routing="web_search")) == "search_web"
    assert route_query_routing(State(user_query="2 + 2?", query_routing="direct_generation")) == "generate_directly"


def test_routing_handles_none_and_rejects_bool_or_negative_overrides() -> None:
    """Routing retry limits treat explicit None as default and reject bool or negative values."""
    state = State(
        user_query="What is Self-RAG?",
        query_routing="local_rag",
        support_status="no_support",
        utility_category="not_useful",
        web_search_results="",
    )
    assert route_support_evaluation(state, config={"configurable": {"rag_retrieval_max_retries": None}}) == "retry_generate_rag_response"
    assert route_utility_assessment(state, config={"configurable": {"rag_query_rewriting_max_retries": None}}) == "retry_rag_query_rewriting"
    assert route_web_search_extraction(state, config={"configurable": {"web_search_max_retries": None}}) == "retry_web_search"

    for router, key in (
        (route_support_evaluation, "rag_retrieval_max_retries"),
        (route_utility_assessment, "rag_query_rewriting_max_retries"),
        (route_web_search_extraction, "web_search_max_retries"),
    ):
        with pytest.raises(ValidationError, match=key):
            router(state, config={"configurable": {key: True}})
        with pytest.raises(ValidationError, match=key):
            router(state, config={"configurable": {key: -1}})
