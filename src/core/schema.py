"""Pydantic workflow state and structured LLM output schemas."""

from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, Field, field_validator


class State(BaseModel):
    user_query: str = Field(
        min_length=1,
        max_length=2000,
        description="The input query submitted by the user.",
    )

    @field_validator("user_query")
    @classmethod
    def _reject_blank_user_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("user_query cannot be blank or whitespace-only.")
        return value

    query_routing: Literal["local_rag", "web_search", "direct_generation"] = Field(
        default="direct_generation",
        description=(
            "Routing decision for local RAG retrieval ('local_rag'), direct web search ('web_search'), or direct generation ('direct_generation')."
        ),
    )

    rag_query_rewriting_current_retries: int = Field(
        default=0,
        ge=0,
        description="Number of RAG query rewriting retry attempts performed so far.",
    )
    rewritten_rag_query: str = Field(
        default="",
        description="Query rewritten for optimal hybrid vectorstore and BM25 retrieval.",
    )
    retrieved_rag_documents: list[Document] = Field(
        default_factory=list,
        description="Documents retrieved from the hybrid retriever (Chroma + BM25) for the user query.",
    )
    rag_retrieval_relevance: bool = Field(
        default=False,
        description="Whether at least one retrieved document is relevant to the user query at a topic level.",
    )

    web_search_retry_count: int = Field(
        default=0,
        ge=0,
        description="Number of web search retry attempts performed so far.",
    )
    rewritten_web_query: str = Field(
        default="",
        description="Query rewritten for optimal web search retrieval.",
    )
    web_search_results: str = Field(
        default="",
        description="Formatted web search context retrieved when local documents are insufficient.",
    )

    generated_response: str = Field(
        default="",
        description="The final generated response returned to the user.",
    )

    rag_retrieval_retry_count: int = Field(
        default=0,
        ge=0,
        description="Number of local RAG retrieval retry attempts performed so far.",
    )
    support_status: Literal["fully_supported", "partially_supported", "no_support", "initial"] = Field(
        default="initial",
        description="Support evaluation classification for the generated response against retrieved context.",
    )
    support_evidence: list[str] = Field(
        default_factory=list,
        description="Up to 3 short verbatim quotes from context supporting the generated response.",
    )

    utility_category: Literal["useful", "not_useful"] | None = Field(
        default=None,
        description="Utility assessment classification for the generated response.",
    )
    utility_reason: str = Field(
        default="",
        description="Brief justification for the utility assessment classification.",
    )


class QueryRoutingSchema(BaseModel):
    """Structured decision schema for routing queries to local RAG, web search, or direct generation."""

    query_routing: Literal["local_rag", "web_search", "direct_generation"] = Field(
        description=(
            "Return 'local_rag' if local knowledge base retrieval is needed (topic overlap with available documents or personal/local files), "
            "'web_search' for time-sensitive/latest/recent/current/version-release queries needing external verification, "
            "or 'direct_generation' strictly for timeless general-knowledge queries with no local document overlap."
        ),
    )


class RagRetrievalEvaluationSchema(BaseModel):
    """Structured topic-level document relevance evaluation response."""

    is_relevant: bool = Field(
        description=("True if the document discusses the same entity or topic area as the question; False if it is unrelated."),
    )


class SupportEvaluationSchema(BaseModel):
    """Structured support evaluation response for a generated answer against context."""

    support_category: Literal["fully_supported", "partially_supported", "no_support"] = Field(
        description=("Whether the generated answer is fully_supported, partially_supported, or no_support by the context."),
    )
    evidence: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 short direct quotes from the context that support the supported parts of the answer.",
    )


class UtilityAssessmentSchema(BaseModel):
    """Structured utility assessment response for a generated answer against a user query."""

    utility_category: Literal["useful", "not_useful"] = Field(
        description="Whether the generated answer is useful or not_useful for addressing the user query.",
    )
    utility_reason: str = Field(
        description="One short sentence explaining why the generated answer is useful or not_useful.",
    )


__all__: list[str] = [
    "QueryRoutingSchema",
    "RagRetrievalEvaluationSchema",
    "State",
    "SupportEvaluationSchema",
    "UtilityAssessmentSchema",
]
