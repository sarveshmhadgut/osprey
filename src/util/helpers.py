"""
helpers.py: Helper utilities for UUID generation.
"""

import sys
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from langchain_core.documents import Document

from src.exception import MyException, ValidationError
from src.logger import logging


def generate_uuid(
    name: str | None = None,
    namespace: UUID | str = NAMESPACE_URL,
    as_hex: bool = False,
    *,
    text: str | None = None,
) -> str:
    """Generate a deterministic UUID5 string from `name` (or keyword-only `text`) and `namespace`.

    Returns a 32-char hex string when `as_hex` is True, or a 36-char hyphenated UUID otherwise.
    Raises `ValidationError` if `name`/`text` is missing or `namespace` is invalid.
    """
    try:
        logging.info("Generating UUID...")

        target_name: str | None = text if name is None else name
        if target_name is None or not isinstance(target_name, str):
            raise ValidationError(
                f"Expected 'name' or 'text' to be a string for UUID5 generation, got {type(target_name).__name__}",
                sys,
            )

        if not isinstance(as_hex, bool):
            raise ValidationError(
                f"Expected 'as_hex' to be a boolean, got {type(as_hex).__name__}",
                sys,
            )

        target_namespace: UUID
        if isinstance(namespace, UUID):
            target_namespace = namespace
        elif isinstance(namespace, str):
            try:
                target_namespace = UUID(namespace)
            except Exception as exc:
                raise ValidationError(
                    f"Invalid namespace UUID string '{namespace}': {exc}",
                    sys,
                ) from exc
        else:
            raise ValidationError(
                f"Expected 'namespace' to be a UUID or str, got {type(namespace).__name__}",
                sys,
            )

        uuid_obj: UUID = uuid5(target_namespace, target_name)
        result_id: str = uuid_obj.hex if as_hex else str(uuid_obj)
        logging.info(f"Generated UUID successfully: {result_id[:8]}...")
        return result_id

    except MyException:
        raise
    except Exception as e:
        logging.info(f"Failed to generate UUID: {e}")
        raise MyException(e, sys) from e


def sanitize_response(text: str) -> str:
    """Strip non-printable ASCII control characters while preserving newlines and tabs."""
    return "".join(character for character in text if character == "\n" or character == "\t" or ord(character) >= 32)


def build_scoring_rubric(relevance_threshold: float = 7.0) -> str:
    """Build a 2-tier dynamic scoring rubric string based on the relevance threshold."""
    irrelevant_upper: float = round(relevance_threshold - 0.1, 1)
    relevant_description: str = "The document directly addresses the query or provides key factual context needed to formulate an accurate answer."
    irrelevant_description: str = "The document is off-topic, unrelated, or insufficient to help answer the query."
    return (
        f"Scoring Rubric (0.0 to 10.0):\n"
        f"  - {relevance_threshold:.1f} to 10.0 (Relevant): {relevant_description}\n"
        f"  - 0.0 to {irrelevant_upper:.1f} (Irrelevant): {irrelevant_description}"
    )


def format_numbered_documents(documents: list[Document]) -> str:
    """Format retrieved documents with 1-based [Document i] headers for batch evaluation."""
    return "\n\n".join(f"[Document {index}]\n{document.page_content}" for index, document in enumerate(documents, start=1))


def partition_documents_by_score(
    documents: list[Document],
    evaluations: list[Any],
    hit_min_threshold: float,
    miss_max_threshold: float,
) -> tuple[list[Document], list[Document], list[Document]]:
    """Partition documents into (hit, ambiguous, miss) lists based on evaluation scores."""
    scores_by_index: dict[int, float] = {item.document_index: item.score for item in evaluations}
    hit_documents: list[Document] = []
    ambiguous_documents: list[Document] = []
    miss_documents: list[Document] = []
    for index, document in enumerate(documents, start=1):
        score: float = scores_by_index.get(index, 0.0)
        if score >= hit_min_threshold:
            hit_documents.append(document)
        elif score <= miss_max_threshold:
            miss_documents.append(document)
        else:
            ambiguous_documents.append(document)
    return hit_documents, ambiguous_documents, miss_documents


def get_available_rag_documents() -> str:
    """Return a formatted list of available local RAG document filenames."""
    from pathlib import Path

    from src.config import get_app_paths

    documents_dirpath: Path = get_app_paths().documents_dirpath
    if not documents_dirpath.exists():
        return "None"
    document_names: list[str] = sorted(
        path.relative_to(documents_dirpath).as_posix()
        for path in documents_dirpath.rglob("*")
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(documents_dirpath).parts)
    )
    return ", ".join(document_names) if document_names else "None"


__all__: list[str] = [
    "build_scoring_rubric",
    "format_numbered_documents",
    "generate_uuid",
    "get_available_rag_documents",
    "partition_documents_by_score",
    "sanitize_response",
]
