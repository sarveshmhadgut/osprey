"""Unit tests for src.core.retriever."""

from typing import Any

import pytest
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ValidationError as PydanticValidationError

from src.core.retriever import HybridRetriever


def test_hybrid_retriever_returns_empty_when_sources_empty() -> None:
    """HybridRetriever returns an empty list when both retrievers yield nothing."""

    class _EmptyRetriever(BaseRetriever):
        def _get_relevant_documents(self, query: str, **kwargs: Any) -> list[Document]:
            return []

    retriever = HybridRetriever(dense_retriever=_EmptyRetriever(), bm25_retriever=None, k=3)
    assert retriever.invoke("osprey") == []


def test_hybrid_retriever_rrf_fusion_deduplicates_and_limits() -> None:
    """HybridRetriever merges dense and BM25 results without duplicates."""
    doc_a = Document(page_content="alpha", metadata={"source": "a.pdf"})
    doc_b = Document(page_content="beta", metadata={"source": "b.pdf"})
    doc_c = Document(page_content="gamma", metadata={"source": "c.pdf"})

    class _StubRetriever(BaseRetriever):
        docs: list[Document]

        def _get_relevant_documents(self, query: str, **kwargs: Any) -> list[Document]:
            return self.docs

    dense_retriever = _StubRetriever(docs=[doc_a, doc_b])
    bm25_retriever = BM25Retriever.from_documents([doc_b, doc_c])

    retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        bm25_retriever=bm25_retriever,
        k=2,
    )
    results = retriever.invoke("test query")
    assert len(results) == 2
    assert results[0].page_content == "beta"


def test_hybrid_retriever_expands_neighbor_context() -> None:
    """HybridRetriever expands hits with ordered neighboring chunks without duplicates."""
    chunk_0 = Document(id="c0", page_content="chunk zero", metadata={"source": "guide.md", "chunk_index": 0})
    chunk_1 = Document(id="c1", page_content="chunk one", metadata={"source": "guide.md", "chunk_index": 1})
    chunk_2 = Document(id="c2", page_content="chunk two", metadata={"source": "guide.md", "chunk_index": 2})

    class _StubRetriever(BaseRetriever):
        docs: list[Document]

        def _get_relevant_documents(self, query: str, **kwargs: Any) -> list[Document]:
            return self.docs

    retriever = HybridRetriever(
        dense_retriever=_StubRetriever(docs=[chunk_1]),
        bm25_retriever=None,
        corpus_documents=[chunk_2, chunk_0, chunk_1],
        k=1,
        context_window=1,
    )
    results = retriever.invoke("chunk one")
    assert [document.id for document in results] == ["c0", "c1", "c2"]


def test_hybrid_retriever_validates_bounds() -> None:
    """HybridRetriever rejects invalid k, alpha, rrf_k, and context_window bounds."""

    class _EmptyRetriever(BaseRetriever):
        def _get_relevant_documents(self, query: str, **kwargs: Any) -> list[Document]:
            return []

    dense = _EmptyRetriever()
    with pytest.raises(PydanticValidationError):
        HybridRetriever(dense_retriever=dense, k=0)
    with pytest.raises(PydanticValidationError):
        HybridRetriever(dense_retriever=dense, alpha=1.5)
    with pytest.raises(PydanticValidationError):
        HybridRetriever(dense_retriever=dense, rrf_k=0)
    with pytest.raises(PydanticValidationError):
        HybridRetriever(dense_retriever=dense, context_window=-1)


def test_hybrid_retriever_ignores_bool_chunk_index() -> None:
    """Boolean chunk_index metadata must fall back to list position rather than sorting as 0 or 1."""
    chunk_zero = Document(id="c0", page_content="zero", metadata={"source": "guide.md", "chunk_index": 0})
    chunk_one = Document(id="c1", page_content="one", metadata={"source": "guide.md", "chunk_index": 1})
    chunk_bool = Document(id="cb", page_content="bool", metadata={"source": "guide.md", "chunk_index": True})

    class _StubRetriever(BaseRetriever):
        def _get_relevant_documents(self, query: str, **kwargs: Any) -> list[Document]:
            return [chunk_one]

    retriever = HybridRetriever(
        dense_retriever=_StubRetriever(),
        bm25_retriever=None,
        corpus_documents=[chunk_zero, chunk_one, chunk_bool],
        k=1,
        context_window=1,
    )
    results = retriever.invoke("one")
    assert [document.id for document in results] == ["c0", "c1", "cb"]
