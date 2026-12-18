import html
import math
import sys
from functools import lru_cache
from typing import Any, cast

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import get_params, get_prompts
from src.core.rag import get_rag_engine
from src.core.schema import (
    QueryRoutingSchema,
    RagRetrievalEvaluationSchema,
    State,
    SupportEvaluationSchema,
    UtilityAssessmentSchema,
)
from src.core.tools import web_search
from src.exception import ConfigurationError, MyException, ValidationError, WorkflowCancelledError, raise_if_cancelled
from src.logger import logging
from src.util.helpers import (
    format_numbered_documents,
    get_available_rag_documents,
    sanitize_response,
)


@lru_cache(maxsize=1)
def get_model() -> ChatGoogleGenerativeAI:
    """Lazily instantiate and cache the configured Gemini chat model."""
    raw_params: Any = get_params("llm")
    if raw_params is None:
        llm_params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        llm_params = dict(raw_params)
    else:
        raise ConfigurationError("Configured 'llm' section must be a mapping.", sys)
    if "timeout" not in llm_params and "request_timeout" not in llm_params:
        llm_params["timeout"] = 60
    else:
        for timeout_key in ("timeout", "request_timeout"):
            if timeout_key in llm_params:
                raw_timeout: Any = llm_params[timeout_key]
                if (
                    isinstance(raw_timeout, bool)
                    or not isinstance(raw_timeout, (int, float))
                    or not math.isfinite(float(raw_timeout))
                    or float(raw_timeout) <= 0
                ):
                    raise ConfigurationError(f"llm/{timeout_key} must be a positive finite number, got {raw_timeout!r}.", sys)
    return ChatGoogleGenerativeAI(**llm_params)


def _escape_xml_input(value: str) -> str:
    """Escape XML special characters in untrusted text to preserve prompt sandboxing."""
    return html.escape(value, quote=True)


STR_PARSER: StrOutputParser = StrOutputParser()
DEFAULT_EVAL_MAX_CONCURRENCY: int = 5


def query_routing_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    try:
        raise_if_cancelled(config)
        query_routing_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("query_routing/system")),
                ("human", get_prompts("query_routing/human")),
            ]
        )

        query_routing_model = get_model().with_structured_output(schema=QueryRoutingSchema)

        query_routing_chain = query_routing_prompt | query_routing_model

        available_documents_text: str = get_available_rag_documents()
        query_routing_result = cast(
            QueryRoutingSchema,
            query_routing_chain.invoke(
                {
                    "user_query": _escape_xml_input(state.user_query),
                    "available_documents": _escape_xml_input(available_documents_text),
                },
                config=config,
            ),
        )

        raise_if_cancelled(config)
        return {"query_routing": query_routing_result.query_routing}

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute query_routing_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def direct_generation_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    try:
        raise_if_cancelled(config)
        generation_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("direct_generation/system")),
                ("human", get_prompts("direct_generation/human")),
            ]
        )
        generation_chain = generation_prompt | get_model() | STR_PARSER

        generated_response = generation_chain.invoke(
            {"user_query": _escape_xml_input(state.user_query)},
            config=config,
        )
        raise_if_cancelled(config)
        return {"generated_response": sanitize_response(generated_response)}

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute direct_generation_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def rag_query_rewriting_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Rewrite the user query into a hybrid-retrieval-optimized query."""
    try:
        raise_if_cancelled(config)
        rag_query_rewriting_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("rag_query_rewriting/system")),
                ("human", get_prompts("rag_query_rewriting/human")),
            ]
        )
        rag_query_rewriting_chain = rag_query_rewriting_prompt | get_model() | STR_PARSER
        rewritten_rag_query: str = sanitize_response(
            rag_query_rewriting_chain.invoke(
                {"user_query": _escape_xml_input(state.user_query)},
                config=config,
            )
        ).strip()

        raise_if_cancelled(config)
        return {
            "rewritten_rag_query": rewritten_rag_query or state.user_query,
            "rag_query_rewriting_current_retries": state.rag_query_rewriting_current_retries + (1 if state.rewritten_rag_query.strip() else 0),
            "web_search_retry_count": 0,
            "rag_retrieval_retry_count": 0,
            "support_status": "initial",
            "support_evidence": [],
            "rewritten_web_query": "",
            "web_search_results": "",
        }

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute rag_query_rewriting_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def rag_retrieval_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    try:
        raise_if_cancelled(config)

        configurable: dict[str, Any] = (config.get("configurable") or {}) if config else {}
        rag_k: Any = configurable.get("rag_k")
        rag_alpha: Any = configurable.get("rag_alpha")
        rag_rrf_k: Any = configurable.get("rag_rrf_k")
        if rag_k is not None and (isinstance(rag_k, bool) or not isinstance(rag_k, int) or rag_k < 1):
            raise ValidationError(f"rag_k must be a positive integer, got {rag_k!r}.", sys)
        if rag_alpha is not None and (
            isinstance(rag_alpha, bool)
            or not isinstance(rag_alpha, (int, float))
            or not math.isfinite(float(rag_alpha))
            or not (0.0 <= float(rag_alpha) <= 1.0)
        ):
            raise ValidationError(f"rag_alpha must be a finite number between 0.0 and 1.0, got {rag_alpha!r}.", sys)
        if rag_rrf_k is not None and (isinstance(rag_rrf_k, bool) or not isinstance(rag_rrf_k, int) or rag_rrf_k < 1):
            raise ValidationError(f"rag_rrf_k must be a positive integer, got {rag_rrf_k!r}.", sys)

        retriever: BaseRetriever = get_rag_engine().get_retriever(
            k=rag_k,
            alpha=float(rag_alpha) if rag_alpha is not None else None,
            rrf_k=rag_rrf_k,
        )

        retrieved_rag_documents: list[Document] = retriever.invoke(
            state.rewritten_rag_query or state.user_query,
            config={**(config or {}), "run_name": "vectorstore_retrieval"},
        )

        raise_if_cancelled(config)
        return {
            "retrieved_rag_documents": retrieved_rag_documents,
        }

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute rag_retrieval_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def rag_retrieval_evaluation_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Evaluate retrieved documents for topic-level relevance and filter off-topic documents."""
    try:
        raise_if_cancelled(config)
        if not state.retrieved_rag_documents:
            return {"rag_retrieval_relevance": False}

        rag_retrieval_evaluation_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("rag_retrieval_evaluation/system")),
                ("human", get_prompts("rag_retrieval_evaluation/human")),
            ]
        )
        rag_retrieval_evaluation_model = get_model().with_structured_output(schema=RagRetrievalEvaluationSchema)
        rag_retrieval_evaluation_chain = rag_retrieval_evaluation_prompt | rag_retrieval_evaluation_model

        batch_config: RunnableConfig = {**(config or {})}
        raw_max_concurrency: Any = batch_config.get("max_concurrency")
        if raw_max_concurrency is None:
            batch_config["max_concurrency"] = DEFAULT_EVAL_MAX_CONCURRENCY
        elif isinstance(raw_max_concurrency, bool) or not isinstance(raw_max_concurrency, int) or raw_max_concurrency <= 0:
            raise ValidationError(
                f"max_concurrency must be a positive integer (got value_type={type(raw_max_concurrency).__name__}).",
                sys,
            )

        rag_retrieval_evaluation_results = cast(
            list[RagRetrievalEvaluationSchema],
            rag_retrieval_evaluation_chain.batch(
                [
                    {
                        "user_query": _escape_xml_input(state.user_query),
                        "document": _escape_xml_input(document.page_content),
                    }
                    for document in state.retrieved_rag_documents
                ],
                config=batch_config,
            ),
        )

        relevant_rag_documents: list[Document] = [
            document
            for document, evaluation in zip(
                state.retrieved_rag_documents,
                rag_retrieval_evaluation_results,
                strict=True,
            )
            if evaluation.is_relevant
        ]
        raise_if_cancelled(config)
        return {
            "retrieved_rag_documents": relevant_rag_documents,
            "rag_retrieval_relevance": bool(relevant_rag_documents),
        }

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute rag_retrieval_evaluation_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def support_evaluation_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Verify whether the generated response is supported by the retrieved context."""
    try:
        raise_if_cancelled(config)
        web_search_results: str = state.web_search_results.strip()
        if not state.retrieved_rag_documents and not web_search_results:
            return {"support_status": "no_support", "support_evidence": []}

        context_parts: list[str] = []
        if state.retrieved_rag_documents:
            context_parts.append(format_numbered_documents(state.retrieved_rag_documents))
        if web_search_results:
            context_parts.append(f"[Web Search Results]\n{web_search_results}" if state.retrieved_rag_documents else web_search_results)
        retrieved_context: str = "\n\n".join(context_parts)

        support_evaluation_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("support_evaluation/system")),
                ("human", get_prompts("support_evaluation/human")),
            ]
        )
        support_evaluation_model = get_model().with_structured_output(schema=SupportEvaluationSchema)
        support_evaluation_chain = support_evaluation_prompt | support_evaluation_model

        support_evaluation_result = cast(
            SupportEvaluationSchema,
            support_evaluation_chain.invoke(
                {
                    "user_query": _escape_xml_input(state.user_query),
                    "generated_answer": _escape_xml_input(state.generated_response),
                    "retrieved_context": _escape_xml_input(retrieved_context),
                },
                config=config,
            ),
        )

        raise_if_cancelled(config)
        return {
            "support_status": support_evaluation_result.support_category,
            "support_evidence": [sanitize_response(item) for item in support_evaluation_result.evidence],
        }

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute support_evaluation_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def utility_assessment_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    try:
        raise_if_cancelled(config)
        utility_assessment_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("utility_assessment/system")),
                ("human", get_prompts("utility_assessment/human")),
            ]
        )
        utility_assessment_model = get_model().with_structured_output(schema=UtilityAssessmentSchema)
        utility_assessment_chain = utility_assessment_prompt | utility_assessment_model
        utility_assessment_result = cast(
            UtilityAssessmentSchema,
            utility_assessment_chain.invoke(
                {
                    "user_query": _escape_xml_input(state.user_query),
                    "generated_answer": _escape_xml_input(state.generated_response),
                },
                config=config,
            ),
        )

        raise_if_cancelled(config)
        return {
            "utility_category": utility_assessment_result.utility_category,
            "utility_reason": sanitize_response(utility_assessment_result.utility_reason),
        }

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute utility_assessment_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def web_query_rewriting_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Rewrite the user query into a search-engine-optimized keyword query."""
    try:
        raise_if_cancelled(config)
        rewriting_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("web_query_rewriting/system")),
                ("human", get_prompts("web_query_rewriting/human")),
            ]
        )
        web_query_rewriting_chain = rewriting_prompt | get_model() | STR_PARSER
        previous_web_query: str = state.rewritten_web_query

        rewritten_web_query: str = sanitize_response(
            web_query_rewriting_chain.invoke(
                {
                    "user_query": _escape_xml_input(state.user_query),
                    "previous_query": _escape_xml_input(previous_web_query or "None"),
                },
                config=config,
            )
        ).strip()

        raise_if_cancelled(config)
        return {
            "rewritten_web_query": rewritten_web_query or previous_web_query or state.user_query,
            "web_search_retry_count": state.web_search_retry_count + (1 if previous_web_query.strip() else 0),
        }

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute web_query_rewriting_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def web_search_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Execute web search to augment context when retrieved documents are insufficient."""
    try:
        raise_if_cancelled(config)

        web_search_response: dict[str, Any] = web_search.invoke(
            {"search_query": state.rewritten_web_query or state.user_query},
            config={**(config or {}), "run_name": "duckduckgo_web_search"},
        )
        web_search_results: str = str(web_search_response.get("response", "")).strip()

        raise_if_cancelled(config)
        return {"web_search_results": web_search_results}

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute web_search_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def web_search_extraction_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Filter noise and irrelevant snippets from web search results."""
    try:
        raise_if_cancelled(config)

        web_search_context: str = state.web_search_results.strip()
        if not web_search_context:
            return {"web_search_results": ""}

        web_search_extraction_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("web_search_extraction/system")),
                ("human", get_prompts("web_search_extraction/human")),
            ]
        )
        web_search_extraction_chain = web_search_extraction_prompt | get_model() | STR_PARSER
        extracted_web_search_results: str = sanitize_response(
            web_search_extraction_chain.invoke(
                {
                    "user_query": _escape_xml_input(state.user_query),
                    "web_search_context": _escape_xml_input(web_search_context),
                },
                config=config,
            )
        ).strip()

        raise_if_cancelled(config)
        return {"web_search_results": extracted_web_search_results}

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute web_search_extraction_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def grounded_generation_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    try:
        raise_if_cancelled(config)
        generation_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("grounded_generation/system")),
                ("human", get_prompts("grounded_generation/human")),
            ]
        )
        generation_chain = generation_prompt | get_model() | STR_PARSER

        web_search_results: str = state.web_search_results.strip()
        documents_text: str = format_numbered_documents(state.retrieved_rag_documents) or (
            "No local documents retrieved." if web_search_results else "No external context provided."
        )
        support_evidence_text: str = "\n".join(state.support_evidence) if state.support_evidence else "None"
        generated_response = generation_chain.invoke(
            {
                "user_query": _escape_xml_input(state.user_query),
                "documents_text": _escape_xml_input(documents_text),
                "web_search_results": _escape_xml_input(web_search_results or "None"),
                "support_status": _escape_xml_input(str(state.support_status)),
                "support_evidence": _escape_xml_input(support_evidence_text),
            },
            config=config,
        )
        raise_if_cancelled(config)
        is_retry: bool = state.support_status != "initial"
        return {
            "generated_response": sanitize_response(generated_response),
            "rag_retrieval_retry_count": state.rag_retrieval_retry_count + (1 if is_retry else 0),
        }

    except WorkflowCancelledError, MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to execute grounded_generation_node (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


__all__: list[str] = [
    "direct_generation_node",
    "grounded_generation_node",
    "query_routing_node",
    "rag_query_rewriting_node",
    "rag_retrieval_evaluation_node",
    "rag_retrieval_node",
    "support_evaluation_node",
    "utility_assessment_node",
    "web_query_rewriting_node",
    "web_search_extraction_node",
    "web_search_node",
]
