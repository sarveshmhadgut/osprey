from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document
from pytest import MonkeyPatch

import src.util.helpers as helpers_module
from src.util.helpers import (
    format_numbered_documents,
    generate_uuid,
    get_available_rag_documents,
    sanitize_response,
)


def test_sanitize_response_strips_control_chars() -> None:
    assert sanitize_response("ok\x00\x07\n\ttext") == "ok\n\ttext"


def test_format_numbered_documents() -> None:
    documents = [Document(page_content="alpha"), Document(page_content="beta")]
    assert format_numbered_documents(documents) == "[Document 1]\nalpha\n\n[Document 2]\nbeta"


def test_generate_uuid_deterministic() -> None:
    first = generate_uuid("self-rag-test")
    second = generate_uuid("self-rag-test")
    assert first == second
    assert len(first) == 36


def test_get_available_rag_documents_recursive(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    docs_dir = tmp_path / "docs"
    nested_dir = docs_dir / "sql"
    nested_dir.mkdir(parents=True)
    outside_file = tmp_path / "outside.pdf"
    outside_file.write_text("secret", encoding="utf-8")
    (docs_dir / "root.pdf").write_text("root", encoding="utf-8")
    (nested_dir / "notes.pdf").write_text("notes", encoding="utf-8")
    (docs_dir / "ignored.json").write_text("{}", encoding="utf-8")
    (docs_dir / "escape.pdf").symlink_to(outside_file)
    hidden_doc = docs_dir / ".hidden.pdf"
    hidden_doc.write_text("hidden", encoding="utf-8")
    (docs_dir / "hidden_alias.pdf").symlink_to(hidden_doc)
    (docs_dir / ".gitkeep").write_text("", encoding="utf-8")

    monkeypatch.setattr(helpers_module, "get_app_paths", lambda: SimpleNamespace(documents_dirpath=docs_dir))
    assert get_available_rag_documents() == "root.pdf, sql/notes.pdf"


def test_generate_uuid_redacts_invalid_namespace() -> None:
    """generate_uuid omits raw caller namespace and exception detail from ValidationError."""
    import pytest

    from src.exception import ValidationError

    with pytest.raises(ValidationError) as exc_info:
        generate_uuid("osprey", namespace="not-a-uuid-secret")
    assert "error_type=ValueError" in str(exc_info.value)
    assert "not-a-uuid-secret" not in str(exc_info.value)
