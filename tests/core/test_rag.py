import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.core.rag import RAGEngine, get_embedding_model
from src.exception import ConfigurationError, ValidationError


class FakeEmbeddings(Embeddings):
    """Deterministic offline embeddings for unit testing ChromaDB indexing and querying."""

    def _embed(self, text: str) -> list[float]:
        length = float(len(text) or 1)
        return [
            (sum(ord(char) for char in text) % 97) / 97.0,
            length / (length + 10.0),
            0.25,
            0.75,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _create_sample_pdf(pdf_path: Path, text: str) -> None:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    document.save(pdf_path)
    document.close()


def test_rag_extract_text_file_md_and_txt(tmp_path: Path) -> None:
    engine = RAGEngine(
        files_dirpath=tmp_path,
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    md_file = tmp_path / "notes.md"
    md_file.write_text("# Heading\nSelf-RAG uses reflection tokens.", encoding="utf-8")
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n", encoding="utf-8")

    md_docs = engine._extract_text_file(md_file)
    assert len(md_docs) == 1
    assert md_docs[0].metadata["source"] == "notes.md"
    assert md_docs[0].metadata["page"] == 1
    assert "reflection tokens" in md_docs[0].page_content

    assert engine._extract_text_file(empty_file) == []


def test_rag_extract_pdf_pages_and_ingest_documents(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    _create_sample_pdf(docs_dir / "guide.pdf", "Osprey Self-RAG architecture guide.")
    (docs_dir / "readme.md").write_text("Markdown knowledge base entry.", encoding="utf-8")
    (docs_dir / "notes.txt").write_text("Plain text knowledge base entry.", encoding="utf-8")
    (docs_dir / "ignored.json").write_text('{"ignored": true}', encoding="utf-8")

    engine = RAGEngine(
        files_dirpath=docs_dir,
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )

    ingested = engine._ingest_documents(docs_dir)
    sources = {document.metadata["source"] for document in ingested}
    assert sources == {"guide.pdf", "readme.md", "notes.txt"}


def test_rag_split_documents(tmp_path: Path) -> None:
    engine = RAGEngine(
        files_dirpath=tmp_path,
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    long_text = "Self-RAG retrieval augmented generation. " * 60
    chunks = engine._split_documents([Document(page_content=long_text, metadata={"source": "long.txt", "page": 1})])
    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "long.txt" for chunk in chunks)
    assert all(chunk.id for chunk in chunks)


def test_rag_chromadb_indexing_querying_and_orphan_sync(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    persist_dir = tmp_path / "chroma"
    docs_dir.mkdir()
    (docs_dir / "alpha.md").write_text("Alpha document about vector databases.", encoding="utf-8")
    beta_path = docs_dir / "beta.txt"
    beta_path.write_text("Beta document about hybrid BM25 retrieval.", encoding="utf-8")

    engine = RAGEngine(
        files_dirpath=docs_dir,
        persist_dirpath=persist_dir,
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    store = engine.get_vector_store()
    assert store is not None
    assert engine.get_indexed_sources(sync_disk=False) == {"alpha.md", "beta.txt"}

    retriever = engine.get_retriever(k=2)
    results = retriever.invoke("hybrid BM25 retrieval")
    assert len(results) >= 1
    assert any("Alpha" in document.page_content or "Beta" in document.page_content for document in results)

    beta_path.unlink()
    remaining_sources = engine.get_indexed_sources(sync_disk=True)
    assert remaining_sources == {"alpha.md"}


def test_rag_engine_empty_directory_initializes_empty_store(tmp_path: Path) -> None:
    """Empty documents directory initializes an empty vector store and retriever without crashing."""
    empty_docs = tmp_path / "empty_docs"
    empty_docs.mkdir()
    engine = RAGEngine(
        files_dirpath=empty_docs,
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    store = engine.get_vector_store()
    assert store is not None
    assert engine.get_indexed_sources() == set()
    retriever = engine.get_retriever(k=2)
    assert retriever.invoke("anything") == []


def test_rag_engine_tracks_and_removes_same_named_files_independently(tmp_path: Path) -> None:
    """Same-named files in different subdirectories are tracked and removed by relative path."""
    docs_dir = tmp_path / "docs"
    dir_a = docs_dir / "a"
    dir_b = docs_dir / "b"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    file_a = dir_a / "notes.md"
    file_b = dir_b / "notes.md"
    file_a.write_text("Notes from folder A.", encoding="utf-8")
    file_b.write_text("Notes from folder B.", encoding="utf-8")

    engine = RAGEngine(
        files_dirpath=docs_dir,
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    engine.get_vector_store()
    assert engine.get_indexed_sources(sync_disk=False) == {"a/notes.md", "b/notes.md"}

    assert engine.remove_document("a/notes.md") is True
    assert not file_a.exists()
    assert file_b.exists()
    assert engine.get_indexed_sources(sync_disk=True) == {"b/notes.md"}


def test_rag_engine_remove_document_path_traversal_guard(tmp_path: Path) -> None:
    """RAGEngine.remove_document rejects traversal, absolute paths, and escaping symlinks before mutating ChromaDB."""
    files_dir = tmp_path / "files"
    persist_dir = tmp_path / "chroma"
    files_dir.mkdir()
    persist_dir.mkdir()

    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("do not delete", encoding="utf-8")
    same_name_inside = files_dir / "secret.txt"
    same_name_inside.write_text("safe local copy", encoding="utf-8")
    escape_link = files_dir / "escape.txt"
    escape_link.symlink_to(outside_file)

    engine = RAGEngine(
        files_dirpath=files_dir,
        persist_dirpath=persist_dir,
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    store = engine.get_vector_store()
    store.add_documents(
        documents=[Document(page_content="indexed escape", metadata={"source": "escape.txt"})],
        ids=["escape-chunk-1"],
    )

    with pytest.raises(ValidationError):
        engine.remove_document("")

    with pytest.raises(ValidationError):
        engine.remove_document("../secret.txt")
    assert outside_file.exists()
    assert same_name_inside.exists()

    with pytest.raises(ValidationError):
        engine.remove_document("/etc/passwd")

    # Symlink escaping base directory raises ValidationError before ChromaDB deletion.
    with pytest.raises(ValidationError):
        engine.remove_document("escape.txt")
    assert outside_file.exists()
    assert "escape.txt" in engine.get_indexed_sources(sync_disk=False)


def test_rag_engine_remove_document_rejects_ambiguous_basename(tmp_path: Path) -> None:
    """remove_document rejects ambiguous basenames matching files in multiple subdirectories."""
    docs_dir = tmp_path / "docs"
    dir_a = docs_dir / "a"
    dir_b = docs_dir / "b"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    file_a = dir_a / "notes.md"
    file_b = dir_b / "notes.md"
    file_a.write_text("Folder A", encoding="utf-8")
    file_b.write_text("Folder B", encoding="utf-8")

    engine = RAGEngine(files_dirpath=docs_dir, persist_dirpath=tmp_path / "chroma", embedding_model=FakeEmbeddings(), use_existing=False)
    with pytest.raises(ValidationError, match="Ambiguous"):
        engine.remove_document("notes.md")
    assert file_a.exists()
    assert file_b.exists()


def test_rag_ingest_skips_dotfiles_escaping_symlinks_and_oversized_files(tmp_path: Path) -> None:
    """_ingest_documents excludes hidden dotfiles, external symlinks, and files exceeding max_file_size_mb."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    outside_file = tmp_path / "outside.md"
    outside_file.write_text("External secret", encoding="utf-8")

    (docs_dir / "valid.md").write_text("Safe document content.", encoding="utf-8")
    (docs_dir / ".hidden.md").write_text("Hidden dotfile.", encoding="utf-8")
    (docs_dir / "link.md").symlink_to(outside_file)
    (docs_dir / "oversized.txt").write_bytes(b"a" * (2 * 1024 * 1024))

    engine = RAGEngine(files_dirpath=docs_dir, persist_dirpath=tmp_path / "chroma", embedding_model=FakeEmbeddings(), use_existing=False)
    with patch("src.core.rag.get_params", return_value=1):
        ingested = engine._ingest_documents(docs_dir)

    assert {document.metadata["source"] for document in ingested} == {"valid.md"}


def test_rag_embed_documents_preserves_validation_error(tmp_path: Path) -> None:
    """_embed_documents propagates ValidationError instead of wrapping it as EmbeddingError."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    engine = RAGEngine(files_dirpath=docs_dir, persist_dirpath=tmp_path / "chroma", embedding_model=FakeEmbeddings(), use_existing=False)
    with patch.object(engine, "_ingest_documents", side_effect=ValidationError("bad input", __import__("sys"))):
        with pytest.raises(ValidationError):
            engine._embed_documents(documents=None, force_recreate=True)


def test_ingest_single_document_rejects_outside_base_dir(tmp_path: Path) -> None:
    """ingest_single_document rejects files outside files_dirpath."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")

    engine = RAGEngine(files_dirpath=docs_dir, persist_dirpath=tmp_path / "chroma", embedding_model=MagicMock())
    with pytest.raises(ValidationError):
        engine.ingest_single_document(outside_file)


def test_ingest_single_document_rejects_oversized_file(tmp_path: Path) -> None:
    """ingest_single_document rejects files exceeding max_file_size_mb."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    large_file = docs_dir / "large.txt"
    large_file.write_bytes(b"a" * (2 * 1024 * 1024))

    engine = RAGEngine(files_dirpath=docs_dir, persist_dirpath=tmp_path / "chroma", embedding_model=MagicMock())
    with patch("src.core.rag.get_params", return_value=1):
        with pytest.raises(ValidationError):
            engine.ingest_single_document(large_file)


def test_ingest_single_document_indexes_valid_file_and_rejects_dotfile(tmp_path: Path) -> None:
    """ingest_single_document indexes valid supported files and rejects hidden dotfiles."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    valid_file = docs_dir / "guide.md"
    valid_file.write_text("# Guide\nOsprey Self-RAG indexing test.", encoding="utf-8")
    hidden_file = docs_dir / ".secret.md"
    hidden_file.write_text("Hidden content", encoding="utf-8")

    engine = RAGEngine(
        files_dirpath=docs_dir,
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    chunk_count = engine.ingest_single_document(valid_file)
    assert chunk_count >= 1
    assert engine.get_indexed_sources(sync_disk=False) == {"guide.md"}

    with pytest.raises(ValidationError, match="dotfiles"):
        engine.ingest_single_document(hidden_file)


def test_remove_document_unlinks_internal_symlink_not_target(tmp_path: Path) -> None:
    """remove_document removes the symlink itself rather than its target file inside files_dirpath."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    real_file = docs_dir / "original.md"
    real_file.write_text("Keep me.", encoding="utf-8")
    link_file = docs_dir / "alias.md"
    link_file.symlink_to(real_file)

    engine = RAGEngine(
        files_dirpath=docs_dir,
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    assert engine.remove_document("alias.md") is True
    assert not link_file.is_symlink()
    assert real_file.exists()


def test_get_retriever_preserves_my_exception(tmp_path: Path) -> None:
    """get_retriever re-raises MyException subclasses without re-wrapping as ConfigurationError."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    engine = RAGEngine(
        files_dirpath=docs_dir,
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    with patch.object(engine, "_embed_documents", side_effect=ValidationError("bad state", __import__("sys"))):
        with pytest.raises(ValidationError, match="bad state"):
            engine.get_retriever()


def test_rag_skips_dotfile_target_symlink_and_validates_non_hybrid_k(tmp_path: Path) -> None:
    """Dotfile-target symlinks are excluded from ingest and orphan sync, and non-hybrid k must be positive."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    hidden_file = docs_dir / ".secret.md"
    hidden_file.write_text("Hidden content.", encoding="utf-8")
    (docs_dir / "alias.md").symlink_to(hidden_file)
    (docs_dir / "public.md").write_text("Public content.", encoding="utf-8")

    engine = RAGEngine(
        files_dirpath=docs_dir,
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    ingested = engine._ingest_documents(docs_dir)
    assert {document.metadata["source"] for document in ingested} == {"public.md"}

    store = engine.get_vector_store()
    store.add_documents(
        documents=[Document(page_content="stale alias", metadata={"source": "alias.md"})],
        ids=["alias-chunk-1"],
    )
    assert engine.get_indexed_sources(sync_disk=True) == {"public.md"}

    with patch("src.core.rag.get_params", return_value="similarity"):
        with pytest.raises(ConfigurationError, match="retriever/k"):
            engine.get_retriever(k=0)


def test_rag_dotfile_guards_symlinked_ingest_and_param_validation(tmp_path: Path) -> None:
    """RAGEngine handles symlinked ingest roots, blocks dotfiles/hidden symlinks, and validates retriever/chunk/embedding config."""
    real_dir = tmp_path / "real_docs"
    real_dir.mkdir()
    link_dir = tmp_path / "link_docs"
    link_dir.symlink_to(real_dir)
    public_file = real_dir / "public.md"
    public_file.write_text("Safe content.", encoding="utf-8")
    hidden_symlink = real_dir / ".link.md"
    hidden_symlink.symlink_to(public_file)
    gitkeep = real_dir / ".gitkeep"
    gitkeep.write_text("", encoding="utf-8")
    hidden_dir = real_dir / ".hidden"
    hidden_dir.mkdir()
    hidden_pdf = hidden_dir / "secret.pdf"
    hidden_pdf.write_text("Secret content.", encoding="utf-8")

    engine = RAGEngine(
        files_dirpath=link_dir,
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    assert engine.ingest_single_document(public_file) >= 1
    assert engine.get_indexed_sources(sync_disk=False) == {"public.md"}

    with pytest.raises(ValidationError, match="dotfiles"):
        engine.ingest_single_document(hidden_symlink)
    with pytest.raises(ValidationError, match="dotfiles"):
        engine.remove_document(".gitkeep")
    assert gitkeep.exists()
    assert engine.remove_document("secret.pdf") is False
    assert hidden_pdf.exists()

    with pytest.raises(ConfigurationError, match="chunk_size"):
        engine._split_documents([Document(page_content="hello")], chunk_size=True)
    with pytest.raises(ConfigurationError, match="chunk_overlap"):
        engine._split_documents([Document(page_content="hello")], chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ConfigurationError, match="chunk_overlap"):
        engine._split_documents([Document(page_content="hello")], chunk_size=100, chunk_overlap=100)

    with pytest.raises(ConfigurationError, match="retriever/alpha"):
        engine.get_retriever(alpha=True)
    with pytest.raises(ConfigurationError, match="retriever/alpha"):
        engine.get_retriever(alpha=1.5)
    with pytest.raises(ConfigurationError, match="retriever/rrf_k"):
        engine.get_retriever(rrf_k=0)
    with pytest.raises(ConfigurationError, match="retriever/rrf_k"):
        engine.get_retriever(rrf_k=False)
    with patch("src.core.rag.get_params", side_effect=lambda key, default=None: True if key == "retriever/context_window" else default):
        with pytest.raises(ConfigurationError, match="retriever/context_window"):
            engine.get_retriever()

    get_embedding_model.cache_clear()
    try:
        with patch("src.core.rag.get_params", return_value=["bad"]):
            with pytest.raises(ConfigurationError, match="mapping"):
                get_embedding_model()
    finally:
        get_embedding_model.cache_clear()


def test_rag_reversed_symlink_dotfile_search_type_embeddings_and_redacted_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """RAGEngine blocks reversed-symlink dot-parents, allowlists search_type, validates embeddings, and redacts logs."""
    real_dir = tmp_path / "real_docs"
    hidden_dir = real_dir / ".hidden"
    hidden_dir.mkdir(parents=True)
    public_file = real_dir / "public.md"
    public_file.write_text("Public text.", encoding="utf-8")
    hidden_parent_link = hidden_dir / "link.md"
    hidden_parent_link.symlink_to(public_file)
    sym_dir = tmp_path / "sym_docs"
    sym_dir.symlink_to(real_dir)

    engine = RAGEngine(
        files_dirpath=real_dir.resolve(),
        persist_dirpath=tmp_path / "chroma",
        embedding_model=FakeEmbeddings(),
        use_existing=False,
    )
    with pytest.raises(ValidationError, match="dotfiles"):
        engine.ingest_single_document(sym_dir / ".hidden" / "link.md")

    for bad_search_type in ("bogus", "   "):
        with patch(
            "src.core.rag.get_params",
            side_effect=lambda key, default=None, value=bad_search_type: value if key == "retriever/search_type" else default,
        ):
            with pytest.raises(ConfigurationError, match="search_type"):
                engine.get_retriever()

    engine._vector_store = MagicMock()
    with patch("src.core.rag.get_params", side_effect=lambda key, default=None: "  SIMILARITY  " if key == "retriever/search_type" else default):
        engine.get_retriever(k=2, alpha=0.5, rrf_k=60)
    engine._vector_store.as_retriever.assert_called_once_with(search_type="similarity", search_kwargs={"k": 2})

    get_embedding_model.cache_clear()
    try:
        for bad_options, match in (
            ("bad", "mapping"),
            ({"timeout": 0}, "timeout"),
            ({"timeout": True}, "timeout"),
            ({"timeout": float("nan")}, "timeout"),
        ):
            with patch("src.core.rag.get_params", return_value={"model": "gemini-embedding-2", "request_options": bad_options}):
                with pytest.raises(ConfigurationError, match=match):
                    get_embedding_model()
            get_embedding_model.cache_clear()
    finally:
        get_embedding_model.cache_clear()

    with caplog.at_level(logging.ERROR), patch("src.core.rag.get_params", side_effect=RuntimeError("secret-rag-error")):
        with pytest.raises(ConfigurationError):
            engine.get_retriever()
    assert "error_type=RuntimeError" in caplog.text
    assert "secret-rag-error" not in caplog.text

    from src.exception import DocumentParsingError, MyException

    secret_file = real_dir / "parse_fail.md"
    secret_file.write_text("content", encoding="utf-8")
    with patch.object(engine, "_extract_text_file", side_effect=RuntimeError("secret-parse-detail")):
        with pytest.raises(DocumentParsingError) as parse_exc:
            engine.ingest_single_document(secret_file)
    assert "error_type=RuntimeError" in str(parse_exc.value)
    assert "secret-parse-detail" not in str(parse_exc.value)

    caplog.clear()
    with caplog.at_level(logging.ERROR), patch("src.core.rag.Path.resolve", side_effect=RuntimeError("boom")):
        with pytest.raises(MyException):
            engine.remove_document("evil\ninjected_name.pdf")
    assert "error_type=RuntimeError" in caplog.text
    assert "evil\ninjected_name.pdf" not in caplog.text
