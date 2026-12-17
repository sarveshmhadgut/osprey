import html
import sys
from functools import lru_cache
from typing import Any, Literal, cast

from dotenv import load_dotenv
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
from src.exception import MyException, WorkflowCancelledError, _raise_if_cancelled
from src.logger import logging
from src.util.helpers import (
    format_numbered_documents,
    get_available_rag_documents,
    sanitize_response,
)

load_dotenv()


@lru_cache(maxsize=1)
def get_model() -> ChatGoogleGenerativeAI:
    """Lazily instantiate and cache the configured Gemini chat model."""
    llm_params: dict[str, Any] = dict(get_params("llm", {}))
    if "timeout" not in llm_params and "request_timeout" not in llm_params:
        llm_params["timeout"] = 60
    return ChatGoogleGenerativeAI(**llm_params)


def _escape_xml_input(value: str) -> str:
    """Escape XML special characters in untrusted text to preserve prompt sandboxing."""
    return html.escape(value, quote=True)


STR_PARSER: StrOutputParser = StrOutputParser()


def query_routing_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    try:
        _raise_if_cancelled(config)
        query_routing_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("query_routing/system")),
                ("human", get_prompts("query_routing/human")),
            ]
        )

        query_routing_model = get_model().with_structured_output(schema=QueryRoutingSchema)

        query_routing_chain = query_routing_prompt | query_routing_model

        available_documents_raw: Any = get_available_rag_documents()
        available_documents_text: str = (
            ", ".join(str(item) for item in available_documents_raw) if isinstance(available_documents_raw, list) else str(available_documents_raw)
        )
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

        _raise_if_cancelled(config)
        return {"query_routing": query_routing_result.query_routing}

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute query_routing_node: {e}")
        raise MyException(e, sys) from e


def route_query_routing(state: State) -> Literal["invoke_rag_retrieval", "search_web", "generate_directly"]:
    if state.query_routing == "local_rag":
        return "invoke_rag_retrieval"
    if state.query_routing == "web_search":
        return "search_web"
    return "generate_directly"


def direct_generation_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    try:
        _raise_if_cancelled(config)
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
        _raise_if_cancelled(config)
        return {"generated_response": sanitize_response(generated_response)}

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute direct_generation_node: {e}")
        raise MyException(e, sys) from e


def rag_query_rewriting_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Rewrite the user query into a hybrid-retrieval-optimized query."""
    try:
        _raise_if_cancelled(config)
        rag_query_rewriting_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("rag_query_rewriting/system", "")),
                ("human", get_prompts("rag_query_rewriting/human", "<user_query>{user_query}</user_query>")),
            ]
        )
        rag_query_rewriting_chain = rag_query_rewriting_prompt | get_model() | STR_PARSER
        rewritten_rag_query: str = rag_query_rewriting_chain.invoke(
            {"user_query": _escape_xml_input(state.user_query)},
            config=config,
        ).strip()

        _raise_if_cancelled(config)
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

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute rag_query_rewriting_node: {e}")
        raise MyException(e, sys) from e


def rag_retrieval_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    try:
        _raise_if_cancelled(config)

        configurable: dict[str, Any] = config.get("configurable", {}) if config else {}
        rag_k: Any = configurable.get("rag_k")
        rag_alpha: Any = configurable.get("rag_alpha")
        rag_rrf_k: Any = configurable.get("rag_rrf_k")

        retriever: BaseRetriever = get_rag_engine().get_retriever(
            k=int(rag_k) if rag_k is not None else None,
            alpha=float(rag_alpha) if rag_alpha is not None else None,
            rrf_k=int(rag_rrf_k) if rag_rrf_k is not None else None,
        )

        retrieved_rag_documents: list[Document] = retriever.invoke(
            state.rewritten_rag_query or state.user_query,
            config={**(config or {}), "run_name": "vectorstore_retrieval"},
        )

        _raise_if_cancelled(config)
        return {
            "retrieved_rag_documents": retrieved_rag_documents,
        }

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute retrieval_node: {e}")
        raise MyException(e, sys) from e


def rag_retrieval_evaluation_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Evaluate retrieved documents for topic-level relevance and filter off-topic documents."""
    try:
        _raise_if_cancelled(config)
        if not state.retrieved_rag_documents:
            return {"rag_retrieval_relevance": False}

        rag_retrieval_evaluation_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("rag_retrieval_evaluation/system", "")),
                (
                    "human",
                    get_prompts(
                        "rag_retrieval_evaluation/human",
                        "Question:\n<user_query>\n{user_query}\n</user_query>\n\nDocument:\n<document>\n{document}\n</document>",
                    ),
                ),
            ]
        )
        rag_retrieval_evaluation_model = get_model().with_structured_output(schema=RagRetrievalEvaluationSchema)
        rag_retrieval_evaluation_chain = rag_retrieval_evaluation_prompt | rag_retrieval_evaluation_model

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
                config=config,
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
        _raise_if_cancelled(config)
        return {
            "retrieved_rag_documents": relevant_rag_documents,
            "rag_retrieval_relevance": bool(relevant_rag_documents),
        }

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute rag_retrieval_evaluation_node: {e}")
        raise MyException(e, sys) from e


def route_rag_retrieval_evaluation(state: State) -> Literal["generate_rag_response", "search_web"]:
    if state.rag_retrieval_relevance and state.retrieved_rag_documents:
        return "generate_rag_response"
    return "search_web"


def support_evaluation_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Verify whether the generated response is supported by the retrieved context."""
    try:
        _raise_if_cancelled(config)
        web_search_results: str = str(getattr(state, "web_search_results", "") or "").strip()
        if not state.retrieved_rag_documents and not web_search_results:
            return {"support_status": "no_support", "support_evidence": []}

        retrieved_context: str = format_numbered_documents(state.retrieved_rag_documents) if state.retrieved_rag_documents else web_search_results

        support_evaluation_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("support_evaluation/system", "")),
                ("human", get_prompts("support_evaluation/human", "")),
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
                    "retrieved_rag_context": _escape_xml_input(retrieved_context),
                },
                config=config,
            ),
        )

        _raise_if_cancelled(config)
        return {
            "support_status": support_evaluation_result.support_category,
            "support_evidence": support_evaluation_result.evidence,
        }

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute support_evaluation_node: {e}")
        raise MyException(e, sys) from e


def utility_assessment_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    try:
        _raise_if_cancelled(config)
        utility_assessment_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("utility_assessment/system", "")),
                ("human", get_prompts("utility_assessment/human", "")),
            ]
        )
        utility_assessment_model = get_model().with_structured_output(schema=UtilityAssessmentSchema)
        utility_assessment_chain = utility_assessment_prompt | utility_assessment_model
        web_search_results: str = str(getattr(state, "web_search_results", "") or "").strip()
        retrieved_context: str = format_numbered_documents(state.retrieved_rag_documents) if state.retrieved_rag_documents else web_search_results

        utility_assessment_result = cast(
            UtilityAssessmentSchema,
            utility_assessment_chain.invoke(
                {
                    "user_query": _escape_xml_input(state.user_query),
                    "generated_answer": _escape_xml_input(state.generated_response),
                    "retrieved_rag_context": _escape_xml_input(retrieved_context),
                },
                config=config,
            ),
        )

        _raise_if_cancelled(config)
        return {
            "utility_category": utility_assessment_result.utility_category,
            "utility_reason": utility_assessment_result.utility_reason,
        }

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute utility_assessment_node: {e}")
        raise MyException(e, sys) from e


def route_utility_assessment(
    state: State,
    config: RunnableConfig | None = None,
) -> Literal["retry_rag_query_rewriting", "end_workflow"]:
    configurable: dict[str, Any] = config.get("configurable", {}) if config else {}
    rag_query_rewriting_max_retries: int = int(
        configurable.get("rag_query_rewriting_max_retries", int(get_params("retries/rag_query_rewriting_max_retries", 2)))
    )
    if (
        state.query_routing != "web_search"
        and state.utility_category == "not_useful"
        and state.rag_query_rewriting_current_retries < rag_query_rewriting_max_retries
    ):
        return "retry_rag_query_rewriting"
    return "end_workflow"


def route_support_evaluation(
    state: State,
    config: RunnableConfig | None = None,
) -> Literal["retry_generate_rag_response", "assess_utility"]:
    configurable: dict[str, Any] = config.get("configurable", {}) if config else {}
    rag_retrieval_max_retries: int = int(configurable.get("rag_retrieval_max_retries", int(get_params("retries/rag_retrieval_max_retries", 2))))

    if (
        state.query_routing in ("local_rag", "web_search")
        and state.support_status != "fully_supported"
        and state.rag_retrieval_retry_count < rag_retrieval_max_retries
    ):
        return "retry_generate_rag_response"
    return "assess_utility"


def web_query_rewriting_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Rewrite the user query into a search-engine-optimized keyword query."""
    try:
        _raise_if_cancelled(config)
        rewriting_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("web_query_rewriting/system", "")),
                (
                    "human",
                    get_prompts(
                        "web_query_rewriting/human",
                        "<user_query>{user_query}</user_query>\n<previous_query>{previous_query}</previous_query>",
                    ),
                ),
            ]
        )
        web_query_rewriting_chain = rewriting_prompt | get_model() | STR_PARSER
        previous_web_query: str = str(getattr(state, "rewritten_web_query", "") or "")

        rewritten_web_query: str = web_query_rewriting_chain.invoke(
            {
                "user_query": _escape_xml_input(state.user_query),
                "previous_query": _escape_xml_input(previous_web_query or "None"),
            },
            config=config,
        ).strip()

        _raise_if_cancelled(config)
        return {
            "rewritten_web_query": rewritten_web_query or previous_web_query or state.user_query,
            "web_search_retry_count": getattr(state, "web_search_retry_count", 0) + (1 if previous_web_query.strip() else 0),
        }

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute web_query_rewriting_node: {e}")
        raise MyException(e, sys) from e


def web_search_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Execute web search to augment context when retrieved documents are insufficient."""
    try:
        _raise_if_cancelled(config)

        web_search_response: dict[str, Any] = web_search.invoke(
            {"search_query": str(getattr(state, "rewritten_web_query", "") or "") or state.user_query},
            config={**(config or {}), "run_name": "duckduckgo_web_search"},
        )
        web_search_results: str = str(web_search_response.get("response", "")).strip()

        _raise_if_cancelled(config)
        return {"web_search_results": web_search_results}

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute web_search_node: {e}")
        raise MyException(e, sys) from e


def web_search_extraction_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Filter noise and irrelevant snippets from web search results."""
    try:
        _raise_if_cancelled(config)

        web_search_extraction_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("web_search_extraction/system", "")),
                (
                    "human",
                    get_prompts(
                        "web_search_extraction/human",
                        "<user_query>{user_query}</user_query>\n<web_search_context>{web_search_context}</web_search_context>",
                    ),
                ),
            ]
        )
        web_search_extraction_chain = web_search_extraction_prompt | get_model() | STR_PARSER
        extracted_web_search_results: str = web_search_extraction_chain.invoke(
            {
                "user_query": _escape_xml_input(state.user_query),
                "web_search_context": _escape_xml_input(str(getattr(state, "web_search_results", "") or "")),
            },
            config=config,
        ).strip()

        _raise_if_cancelled(config)
        return {"web_search_results": extracted_web_search_results}

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute web_search_extraction_node: {e}")
        raise MyException(e, sys) from e


def route_web_search_extraction(
    state: State,
    config: RunnableConfig | None = None,
) -> Literal["invoke_web_search_extraction", "retry_web_search", "end_workflow"]:
    configurable: dict[str, Any] = config.get("configurable", {}) if config else {}
    web_search_max_retries: int = int(configurable.get("web_search_max_retries", int(get_params("retries/web_search_max_retries", 2))))

    web_search_results: str = str(getattr(state, "web_search_results", "") or "")
    if web_search_results.strip():
        return "invoke_web_search_extraction"
    if state.web_search_retry_count < web_search_max_retries:
        return "retry_web_search"
    return "end_workflow"


def grounded_generation_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    try:
        _raise_if_cancelled(config)
        generation_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", get_prompts("grounded_generation/system")),
                ("human", get_prompts("grounded_generation/human")),
            ]
        )
        generation_chain = generation_prompt | get_model() | STR_PARSER

        documents_text: str = format_numbered_documents(state.retrieved_rag_documents) or "No external context provided."
        web_search_results: str = str(getattr(state, "web_search_results", "") or "").strip()
        support_evidence_text: str = "\n".join(state.support_evidence) if state.support_evidence else "None"
        generated_response = generation_chain.invoke(
            {
                "user_query": _escape_xml_input(state.user_query),
                "documents_text": _escape_xml_input(documents_text),
                "web_search_results": _escape_xml_input(web_search_results),
                "support_status": _escape_xml_input(str(state.support_status)),
                "support_evidence": _escape_xml_input(support_evidence_text),
            },
            config=config,
        )
        _raise_if_cancelled(config)
        is_retry: bool = state.support_status != "initial"
        return {
            "generated_response": sanitize_response(generated_response),
            "rag_retrieval_retry_count": state.rag_retrieval_retry_count + (1 if is_retry else 0),
        }

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.info(f"Failed to execute grounded_generation_node: {e}")
        raise MyException(e, sys) from e


__all__: list[str] = [
    "direct_generation_node",
    "grounded_generation_node",
    "query_routing_node",
    "rag_query_rewriting_node",
    "rag_retrieval_evaluation_node",
    "rag_retrieval_node",
    "route_query_routing",
    "route_rag_retrieval_evaluation",
    "route_support_evaluation",
    "route_utility_assessment",
    "route_web_search_extraction",
    "support_evaluation_node",
    "utility_assessment_node",
    "web_query_rewriting_node",
    "web_search_extraction_node",
    "web_search_node",
]
