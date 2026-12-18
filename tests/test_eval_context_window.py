"""Unit tests for scripts.eval_context_window."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from scripts.eval_context_window import _score_case, evaluate_context_window
from src.core.retriever import HybridRetriever


def test_score_case_empty_partial_and_full_match() -> None:
    """_score_case computes hit flag, recall ratio, and character length."""
    documents = [Document(page_content="Primary Lavender #B5A3FF accent.")]

    assert _score_case(documents, []) == (True, 1.0, len(documents[0].page_content))
    assert _score_case(documents, ["#B5A3FF", "#000000"]) == (False, 0.5, len(documents[0].page_content))
    assert _score_case(documents, ["lavender", "#b5a3ff"]) == (True, 1.0, len(documents[0].page_content))


def test_evaluate_context_window_compares_windows() -> None:
    """evaluate_context_window computes metrics per context_window using HybridRetriever."""
    chunk_0 = Document(id="c0", page_content="Neighbor token #000000.", metadata={"source": "palette.md", "chunk_index": 0})
    chunk_1 = Document(id="c1", page_content="Main token #B5A3FF.", metadata={"source": "palette.md", "chunk_index": 1})

    class _StubRetriever(BaseRetriever):
        def _get_relevant_documents(self, query: str, **kwargs: Any) -> list[Document]:
            return [chunk_1]

    hybrid = HybridRetriever(
        dense_retriever=_StubRetriever(),
        bm25_retriever=None,
        corpus_documents=[chunk_0, chunk_1],
        k=1,
        context_window=0,
    )
    mock_engine = MagicMock()
    mock_engine.get_retriever.return_value = hybrid

    cases = [{"query": "palette", "expected_terms": ["#B5A3FF", "#000000"]}]
    with patch("scripts.eval_context_window.get_rag_engine", return_value=mock_engine):
        metrics = evaluate_context_window(cases=cases, windows=[0, 1], k=1)

    assert metrics[0]["hit_rate"] == 0.0
    assert metrics[0]["avg_term_recall"] == 0.5
    assert metrics[0]["avg_chunks"] == 1.0
    assert metrics[1]["hit_rate"] == 1.0
    assert metrics[1]["avg_term_recall"] == 1.0
    assert metrics[1]["avg_chunks"] == 2.0

    with patch("scripts.eval_context_window.get_rag_engine", return_value=mock_engine):
        with pytest.raises(ValueError, match="non-negative"):
            evaluate_context_window(cases=cases, windows=[-1], k=1)
        with pytest.raises(ValueError, match="non-negative integer"):
            evaluate_context_window(cases=cases, windows=[True], k=1)
        with pytest.raises(ValueError, match="positive integer"):
            evaluate_context_window(cases=cases, windows=[0], k=0)
        with pytest.raises(ValueError, match="positive integer"):
            evaluate_context_window(cases=cases, windows=[0], k=True)
        with pytest.raises(ValueError, match="expected_terms must be a list"):
            evaluate_context_window(cases=[{"query": "palette", "expected_terms": "not-a-list"}], windows=[0], k=1)
