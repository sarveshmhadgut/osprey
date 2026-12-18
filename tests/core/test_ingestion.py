"""Unit tests for src.core.ingestion."""

from pathlib import Path

import pymupdf

from src.core.ingestion import extract_pdf_pages, extract_text_file


def test_extract_text_file_md_and_empty(tmp_path: Path) -> None:
    """extract_text_file parses non-empty Markdown/text files and skips empty ones."""
    markdown_file = tmp_path / "guide.md"
    markdown_file.write_text("# Overview\nOsprey uses hybrid retrieval.", encoding="utf-8")
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n", encoding="utf-8")

    documents = extract_text_file(markdown_file)
    assert len(documents) == 1
    assert documents[0].metadata["source"] == "guide.md"
    assert documents[0].metadata["page"] == 1
    assert "hybrid retrieval" in documents[0].page_content
    assert extract_text_file(empty_file) == []


def test_extract_pdf_pages_returns_cleaned_documents(tmp_path: Path) -> None:
    """extract_pdf_pages extracts text pages with deterministic metadata."""
    pdf_path = tmp_path / "sample.pdf"
    pdf_document = pymupdf.open()
    page = pdf_document.new_page()
    page.insert_text((72, 72), "Self-RAG uses reflection tokens.")
    pdf_document.save(pdf_path)
    pdf_document.close()

    pages = extract_pdf_pages(pdf_path)
    assert len(pages) == 1
    assert pages[0].metadata["source"] == "sample.pdf"
    assert pages[0].metadata["page"] == 1
    assert "reflection tokens" in pages[0].page_content


def test_extract_handles_resolved_path_under_symlinked_base(tmp_path: Path) -> None:
    """extract_text_file and extract_pdf_pages resolve symlinked base directories cleanly."""
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)

    text_file = real_dir / "note.txt"
    text_file.write_text("Symlink safe text.", encoding="utf-8")
    pdf_path = real_dir / "note.pdf"
    pdf_document = pymupdf.open()
    page = pdf_document.new_page()
    page.insert_text((72, 72), "Symlink safe PDF.")
    pdf_document.save(pdf_path)
    pdf_document.close()

    assert extract_text_file(text_file.resolve(), base_dirpath=link_dir)[0].metadata["source"] == "note.txt"
    assert extract_pdf_pages(pdf_path.resolve(), base_dirpath=link_dir)[0].metadata["source"] == "note.pdf"
