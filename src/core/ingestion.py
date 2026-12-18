"""Document extraction helpers for PDF, Markdown, and plain-text ingestion."""

import re
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from src.util.helpers import generate_uuid
from src.util.pdf_cleaning import clean_pdf


def _resolve_source_label(file_path: Path, base_dirpath: Path | None) -> str:
    """Return a relative POSIX source label inside `base_dirpath`, handling symlinked or relative roots."""
    if base_dirpath is None:
        return file_path.name
    try:
        return file_path.relative_to(base_dirpath).as_posix()
    except ValueError:
        return file_path.resolve().relative_to(base_dirpath.resolve()).as_posix()


def extract_pdf_pages(pdf_path: Path, base_dirpath: Path | None = None) -> list[Document]:
    """Extract and clean page-level Document objects from a PDF file.

    Args:
        pdf_path (Path): Path to the source PDF document.
        base_dirpath (Path | None): Optional root directory to store relative POSIX source paths.

    Returns:
        list[Document]: Non-empty, preprocessed page Document instances.
    """
    source_label: str = _resolve_source_label(pdf_path, base_dirpath)
    pages: list[Document] = []
    with pymupdf.open(pdf_path) as document:
        for index, page in enumerate(document.pages()):
            cleaned_text: str = clean_pdf(page.get_text())
            if not cleaned_text:
                continue
            pages.append(
                Document(
                    id=generate_uuid(name=f"{source_label}:{index + 1}:{cleaned_text}", as_hex=True),
                    page_content=cleaned_text,
                    metadata={
                        "source": source_label,
                        "page": index + 1,
                        "word_count": len(re.findall(r"\w+", cleaned_text)),
                        "character_count": len(cleaned_text),
                    },
                )
            )
    return pages


def extract_text_file(text_path: Path, base_dirpath: Path | None = None) -> list[Document]:
    """Read a plain-text or Markdown file into a Document with metadata."""
    source_label: str = _resolve_source_label(text_path, base_dirpath)
    raw_text: str = text_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    return [
        Document(
            id=generate_uuid(name=f"{source_label}:1:{raw_text}", as_hex=True),
            page_content=raw_text,
            metadata={
                "source": source_label,
                "page": 1,
                "word_count": len(re.findall(r"\w+", raw_text)),
                "character_count": len(raw_text),
            },
        )
    ]


__all__: list[str] = [
    "extract_pdf_pages",
    "extract_text_file",
]
