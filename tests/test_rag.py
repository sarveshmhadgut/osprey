from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.core.rag import RAGEngine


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
    assert any("Alpha" in doc.page_content or "Beta" in doc.page_content for doc in results)

    beta_path.unlink()
    remaining_sources = engine.get_indexed_sources(sync_disk=True)
    assert remaining_sources == {"alpha.md"}
