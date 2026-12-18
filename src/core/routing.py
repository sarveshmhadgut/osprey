"""Pure conditional routing functions for the osprey LangGraph workflows."""

import sys
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig

from src.config import get_params
from src.core.schema import State
from src.exception import ValidationError


def _resolve_retry_limit(
    config: RunnableConfig | None,
    key: str,
    params_path: str,
    default: int = 1,
) -> int:
    """Resolve a non-negative integer retry limit from configurable or params.yml."""
    configurable: dict[str, Any] = (config.get("configurable") or {}) if config else {}
    raw_value: Any = configurable.get(key)
    if raw_value is None:
        raw_value = get_params(params_path, default)
    if isinstance(raw_value, bool) or not isinstance(raw_value, int) or raw_value < 0:
        raise ValidationError(f"{key} must be a non-negative integer, got {raw_value!r}.", sys)
    return raw_value


def route_query_routing(state: State) -> Literal["invoke_rag_retrieval", "search_web", "generate_directly"]:
    """Route an incoming query to local RAG, web search, or direct generation."""
    if state.query_routing == "local_rag":
        return "invoke_rag_retrieval"
    if state.query_routing == "web_search":
        return "search_web"
    return "generate_directly"


def route_rag_retrieval_evaluation(state: State) -> Literal["generate_rag_response", "search_web"]:
    """Route to grounded generation when retrieved docs are relevant, else web search."""
    if state.rag_retrieval_relevance and state.retrieved_rag_documents:
        return "generate_rag_response"
    return "search_web"


def route_utility_assessment(
    state: State,
    config: RunnableConfig | None = None,
) -> Literal["retry_rag_query_rewriting", "complete_workflow"]:
    """Retry RAG query rewriting if not useful and retries remain (local RAG only)."""
    rag_query_rewriting_max_retries: int = _resolve_retry_limit(
        config,
        "rag_query_rewriting_max_retries",
        "retries/rag_query_rewriting_max_retries",
        default=1,
    )
    if (
        state.query_routing != "web_search"
        and state.utility_category == "not_useful"
        and state.rag_query_rewriting_current_retries < rag_query_rewriting_max_retries
    ):
        return "retry_rag_query_rewriting"
    return "complete_workflow"


def route_support_evaluation(
    state: State,
    config: RunnableConfig | None = None,
) -> Literal["retry_generate_rag_response", "assess_utility"]:
    """Retry grounded generation if response is not fully supported and retries remain."""
    rag_retrieval_max_retries: int = _resolve_retry_limit(
        config,
        "rag_retrieval_max_retries",
        "retries/rag_retrieval_max_retries",
        default=1,
    )
    if (
        state.query_routing in ("local_rag", "web_search")
        and state.support_status != "fully_supported"
        and state.rag_retrieval_retry_count < rag_retrieval_max_retries
    ):
        return "retry_generate_rag_response"
    return "assess_utility"


def route_web_search_extraction(
    state: State,
    config: RunnableConfig | None = None,
) -> Literal["retry_web_search", "exit_web_search"]:
    """Finish when extracted web results exist or retries are exhausted, else retry."""
    web_search_max_retries: int = _resolve_retry_limit(
        config,
        "web_search_max_retries",
        "retries/web_search_max_retries",
        default=1,
    )
    web_search_results: str = state.web_search_results
    if web_search_results.strip():
        return "exit_web_search"
    if state.web_search_retry_count < web_search_max_retries:
        return "retry_web_search"
    return "exit_web_search"


__all__: list[str] = [
    "route_query_routing",
    "route_rag_retrieval_evaluation",
    "route_support_evaluation",
    "route_utility_assessment",
    "route_web_search_extraction",
]
