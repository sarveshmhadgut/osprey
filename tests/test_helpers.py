from types import SimpleNamespace

from langchain_core.documents import Document

from src.util.helpers import (
    build_scoring_rubric,
    format_numbered_documents,
    partition_documents_by_score,
    sanitize_response,
)


def test_sanitize_response_strips_control_chars() -> None:
    assert sanitize_response("ok\x00\x07\n\ttext") == "ok\n\ttext"


def test_format_numbered_documents() -> None:
    documents = [Document(page_content="alpha"), Document(page_content="beta")]
    assert format_numbered_documents(documents) == "[Document 1]\nalpha\n\n[Document 2]\nbeta"


def test_build_scoring_rubric_thresholds() -> None:
    rubric = build_scoring_rubric(relevance_threshold=7.0)
    assert "7.0 to 10.0 (Relevant)" in rubric
    assert "0.0 to 6.9 (Irrelevant)" in rubric


def test_partition_documents_by_score() -> None:
    documents = [
        Document(page_content="hit"),
        Document(page_content="ambiguous"),
        Document(page_content="miss"),
    ]
    evaluations = [
        SimpleNamespace(document_index=1, score=8.5),
        SimpleNamespace(document_index=2, score=5.0),
        SimpleNamespace(document_index=3, score=2.0),
    ]
    hit_documents, ambiguous_documents, miss_documents = partition_documents_by_score(
        documents,
        evaluations,
        hit_min_threshold=7.0,
        miss_max_threshold=3.0,
    )
    assert [document.page_content for document in hit_documents] == ["hit"]
    assert [document.page_content for document in ambiguous_documents] == ["ambiguous"]
    assert [document.page_content for document in miss_documents] == ["miss"]
