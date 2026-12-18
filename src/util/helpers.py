"""
helpers.py: Helper utilities for UUID generation, text sanitization, and document formatting.
"""

import sys
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from langchain_core.documents import Document

from src.config import SUPPORTED_DOCUMENT_SUFFIXES, get_app_paths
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
        logging.debug("Generating UUID...")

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
                    f"Invalid namespace UUID string (error_type={type(exc).__name__}).",
                    sys,
                ) from exc
        else:
            raise ValidationError(
                f"Expected 'namespace' to be a UUID or str, got {type(namespace).__name__}",
                sys,
            )

        uuid_obj: UUID = uuid5(target_namespace, target_name)
        result_id: str = uuid_obj.hex if as_hex else str(uuid_obj)
        logging.debug(f"Generated UUID successfully: {result_id[:8]}...")
        return result_id

    except MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to generate UUID (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def sanitize_response(text: str) -> str:
    """Strip non-printable ASCII control characters while preserving newlines and tabs."""
    return "".join(character for character in text if character == "\n" or character == "\t" or ord(character) >= 32)


def format_numbered_documents(documents: list[Document]) -> str:
    """Format retrieved documents with 1-based [Document i] headers for batch evaluation."""
    return "\n\n".join(f"[Document {index}]\n{document.page_content}" for index, document in enumerate(documents, start=1))


def get_available_rag_documents() -> str:
    """Return a formatted list of available local RAG document filenames."""
    documents_dirpath: Path = get_app_paths().documents_dirpath
    if not documents_dirpath.exists():
        return "None"
    base_dirpath: Path = documents_dirpath.resolve()
    document_names: list[str] = []
    for path in documents_dirpath.rglob("*"):
        if path.suffix.lower() not in SUPPORTED_DOCUMENT_SUFFIXES:
            continue
        relative_path: Path = path.relative_to(documents_dirpath)
        if any(part.startswith(".") for part in relative_path.parts):
            continue
        try:
            if not path.is_file():
                continue
            resolved_path: Path = path.resolve()
        except OSError:
            continue
        if not resolved_path.is_relative_to(base_dirpath):
            continue
        if any(part.startswith(".") for part in resolved_path.relative_to(base_dirpath).parts):
            continue
        document_names.append(relative_path.as_posix())
    document_names.sort()
    return ", ".join(document_names) if document_names else "None"


__all__: list[str] = [
    "format_numbered_documents",
    "generate_uuid",
    "get_available_rag_documents",
    "sanitize_response",
]
