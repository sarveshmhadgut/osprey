"""
rag.py: Vector store management, embeddings, RAG chains, and class-based RAGEngine.
"""

import math
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import SUPPORTED_DOCUMENT_SUFFIXES, get_app_paths, get_params
from src.core.ingestion import extract_pdf_pages, extract_text_file
from src.core.retriever import HybridRetriever
from src.exception import (
    ConfigurationError,
    DocumentParsingError,
    EmbeddingError,
    MyException,
    ValidationError,
)
from src.logger import logging
from src.util.helpers import generate_uuid

DEFAULT_DOCUMENT_MAX_FILE_SIZE_MB: int = 25
DEFAULT_INDEX_BATCH_SIZE: int = 100
ALLOWED_RETRIEVER_SEARCH_TYPES: frozenset[str] = frozenset({"hybrid", "similarity", "mmr", "similarity_score_threshold"})


def _get_max_file_size_mb() -> int:
    """Return validated positive maximum document size in megabytes from params.yml."""
    raw_limit: Any = get_params("document_ingestion/max_file_size_mb", DEFAULT_DOCUMENT_MAX_FILE_SIZE_MB)
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit <= 0:
        raise ConfigurationError(
            f"document_ingestion/max_file_size_mb must be a positive integer, got {raw_limit!r}.",
            sys,
        )
    return raw_limit


@lru_cache(maxsize=1)
def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """Lazily instantiate and cache the configured Gemini embeddings model."""
    raw_params: Any = get_params("embeddings")
    if raw_params is None:
        embedding_params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        embedding_params = dict(raw_params)
    else:
        raise ConfigurationError("Configured 'embeddings' section must be a mapping.", sys)
    raw_request_options: Any = embedding_params.get("request_options")
    if raw_request_options is None:
        embedding_params["request_options"] = {"timeout": 60}
    elif not isinstance(raw_request_options, dict):
        raise ConfigurationError("embeddings/request_options must be a mapping.", sys)
    else:
        request_options: dict[str, Any] = dict(raw_request_options)
        if not request_options:
            request_options["timeout"] = 60
        elif "timeout" in request_options:
            raw_timeout: Any = request_options["timeout"]
            if (
                isinstance(raw_timeout, bool)
                or not isinstance(raw_timeout, (int, float))
                or not math.isfinite(float(raw_timeout))
                or float(raw_timeout) <= 0
            ):
                raise ConfigurationError(f"embeddings/request_options/timeout must be a positive finite number, got {raw_timeout!r}.", sys)
        embedding_params["request_options"] = request_options
    return GoogleGenerativeAIEmbeddings(**embedding_params)


def _resolve_chunk_params(chunk_size: int | None = None, chunk_overlap: int | None = None) -> tuple[int, int]:
    """Resolve and validate positive chunk_size and bounded non-negative chunk_overlap."""
    raw_chunk_size: Any = chunk_size if chunk_size is not None else get_params("document_splitting/chunk_size", 1000)
    raw_chunk_overlap: Any = chunk_overlap if chunk_overlap is not None else get_params("document_splitting/chunk_overlap", 200)
    if isinstance(raw_chunk_size, bool) or not isinstance(raw_chunk_size, int) or raw_chunk_size <= 0:
        raise ConfigurationError(f"document_splitting/chunk_size must be a positive integer, got {raw_chunk_size!r}.", sys)
    if isinstance(raw_chunk_overlap, bool) or not isinstance(raw_chunk_overlap, int) or raw_chunk_overlap < 0:
        raise ConfigurationError(f"document_splitting/chunk_overlap must be a non-negative integer, got {raw_chunk_overlap!r}.", sys)
    if raw_chunk_overlap >= raw_chunk_size:
        raise ConfigurationError(
            f"document_splitting/chunk_overlap ({raw_chunk_overlap}) must be less than chunk_size ({raw_chunk_size}).",
            sys,
        )
    return raw_chunk_size, raw_chunk_overlap


class RAGEngine:
    """Encapsulates vector store lifecycle, embeddings, ingestion, and retriever access."""

    def __init__(
        self,
        files_dirpath: Path | str | None = None,
        persist_dirpath: Path | str | None = None,
        embedding_model: Embeddings | None = None,
        use_existing: bool = True,
    ) -> None:
        """Initialize RAGEngine with directory paths and embeddings model."""
        try:
            logging.info("Initializing RAGEngine...")
            if files_dirpath is None or persist_dirpath is None:
                app_paths = get_app_paths()
                resolved_files_dirpath: Path | str = files_dirpath if files_dirpath is not None else app_paths.documents_dirpath
                resolved_persist_dirpath: Path | str = persist_dirpath if persist_dirpath is not None else app_paths.persist_dirpath
            else:
                resolved_files_dirpath = files_dirpath
                resolved_persist_dirpath = persist_dirpath
            self.files_dirpath: Path = Path(resolved_files_dirpath)
            self.persist_dirpath: Path = Path(resolved_persist_dirpath)
            self.use_existing: bool = use_existing

            self.embedding_model: Embeddings = embedding_model if embedding_model is not None else get_embedding_model()
            self._vector_store: Chroma | None = None
            logging.info("RAGEngine initialized successfully.")

        except MyException:
            raise
        except Exception as e:
            logging.error(f"Failed to initialize RAGEngine (error_type={type(e).__name__}).")
            raise ValidationError(e, sys) from e

    @property
    def vector_store(
        self,
    ) -> Chroma:
        """Lazily load or return the active Chroma vector store."""
        if self._vector_store is None:
            self._vector_store = self.get_vector_store()
        return self._vector_store

    @staticmethod
    def _get_collection_records(
        store: Chroma,
        include: list[Literal["documents", "embeddings", "metadatas", "distances", "uris", "data"]] | None = None,
    ) -> dict[str, Any]:
        """Encapsulate Chroma collection record reads behind a single seam."""
        if include is not None:
            return dict(store._collection.get(include=include))
        return dict(store._collection.get())

    @staticmethod
    def _delete_collection_ids(store: Chroma, ids: list[str]) -> None:
        """Encapsulate Chroma collection record deletions behind a single seam."""
        if ids:
            store._collection.delete(ids=ids)

    @staticmethod
    def _build_split_ids(split_documents: list[Document], start_index: int = 0) -> list[str]:
        """Return existing or deterministic UUID5 IDs for a batch of document splits."""
        return [
            getattr(split_document, "id", None)
            or generate_uuid(
                name=(
                    f"{split_document.metadata.get('source', '')}:"
                    f"{split_document.metadata.get('page', '')}:"
                    f"{start_index + offset}:{split_document.page_content}"
                ),
                as_hex=True,
            )
            for offset, split_document in enumerate(split_documents)
        ]

    @staticmethod
    def _resolve_contained_file(file_path: Path, base_dirpath: Path) -> Path | None:
        """Resolve `file_path` and return it only when contained within `base_dirpath`."""
        try:
            resolved_path: Path = file_path.resolve()
        except OSError as file_error:
            logging.warning(f"Skipping unreadable document '{file_path.name}' (error_type={type(file_error).__name__}).")
            return None
        if not resolved_path.is_relative_to(base_dirpath):
            logging.warning(f"Skipping document outside base directory: {file_path.name}")
            return None
        return resolved_path

    @staticmethod
    def _is_safe_document_file(file_path: Path, root_dirpath: Path, base_dirpath: Path, max_file_size_bytes: int) -> bool:
        """Check dotfile exclusion, symlink containment, and max file size for batch/incremental ingestion."""
        try:
            if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_DOCUMENT_SUFFIXES:
                return False
        except OSError as file_error:
            logging.warning(f"Skipping unreadable document '{file_path.name}' (error_type={type(file_error).__name__}).")
            return False
        relative_parts: tuple[str, ...] = file_path.relative_to(root_dirpath).parts
        if any(part.startswith(".") for part in relative_parts):
            return False
        resolved_path: Path | None = RAGEngine._resolve_contained_file(file_path, base_dirpath)
        if resolved_path is None:
            return False
        if any(part.startswith(".") for part in resolved_path.relative_to(base_dirpath).parts):
            return False
        try:
            if resolved_path.stat().st_size > max_file_size_bytes:
                logging.warning(f"Skipping oversized document '{file_path.name}' (limit {max_file_size_bytes} bytes).")
                return False
        except OSError as file_error:
            logging.warning(f"Skipping unreadable document '{file_path.name}' (error_type={type(file_error).__name__}).")
            return False
        return True

    def get_indexed_sources(self, sync_disk: bool = True) -> set[str]:
        """Return the set of document filenames already indexed in the vector store.

        Args:
            sync_disk (bool): If True, automatically removes orphaned chunk records
                whose physical documents (.pdf, .txt, .md) no longer exist on disk.

        Returns:
            set[str]: Lowercase relative POSIX filenames of indexed documents.
        """
        try:
            store_exists: bool = self.persist_dirpath.exists() and any(self.persist_dirpath.iterdir())
            if not store_exists:
                return set()
            if self._vector_store is None:
                self._vector_store = Chroma(
                    persist_directory=str(self.persist_dirpath),
                    embedding_function=self.embedding_model,
                )
            records: dict[str, Any] = self._get_collection_records(self._vector_store, include=["metadatas"])
            all_ids: list[str] = records.get("ids", []) or []
            metadatas: list[dict[str, Any]] = records.get("metadatas", []) or []

            base_dirpath: Path = self.files_dirpath.resolve()
            disk_files: set[str] = set()
            if self.files_dirpath.exists():
                for file in self.files_dirpath.rglob("*"):
                    try:
                        if not file.is_file() or file.suffix.lower() not in SUPPORTED_DOCUMENT_SUFFIXES:
                            continue
                    except OSError as file_error:
                        logging.warning(f"Skipping unreadable document '{file.name}' (error_type={type(file_error).__name__}).")
                        continue
                    relative_path: Path = file.relative_to(self.files_dirpath)
                    if any(part.startswith(".") for part in relative_path.parts):
                        continue
                    resolved_file: Path | None = self._resolve_contained_file(file, base_dirpath)
                    if resolved_file is None:
                        continue
                    if any(part.startswith(".") for part in resolved_file.relative_to(base_dirpath).parts):
                        continue
                    disk_files.add(relative_path.as_posix().lower())

            orphaned_ids: list[str] = []
            active_sources: set[str] = set()

            for chunk_id, metadata in zip(all_ids, metadatas, strict=True):
                if metadata and metadata.get("source"):
                    source_name: str = str(metadata["source"]).replace("\\", "/").lower()
                    if sync_disk and self.files_dirpath.exists() and source_name not in disk_files:
                        orphaned_ids.append(chunk_id)
                    else:
                        active_sources.add(source_name)

            if orphaned_ids:
                logging.info(f"Purging {len(orphaned_ids)} orphaned chunk records from vector store...")
                self._delete_collection_ids(self._vector_store, orphaned_ids)

            return active_sources

        except (OSError, ValueError, KeyError, RuntimeError) as e:
            logging.error(f"Failed to check indexed sources (error_type={type(e).__name__}).")
            return set()

    def update_paths(
        self,
        files_dirpath: Path | str | None = None,
        persist_dirpath: Path | str | None = None,
    ) -> None:
        """Update source files and persistence directory paths dynamically.

        Args:
            files_dirpath (Path | str | None): Optional new source files directory path.
            persist_dirpath (Path | str | None): Optional new persistence directory path.
        """
        if files_dirpath is not None:
            self.files_dirpath = Path(files_dirpath)
        if persist_dirpath is not None:
            new_persist_dirpath: Path = Path(persist_dirpath)
            if new_persist_dirpath != self.persist_dirpath:
                self._vector_store = None
            self.persist_dirpath = new_persist_dirpath

    def _extract_pdf_pages(self, pdf_path: Path) -> list[Document]:
        """Extract and clean page-level Document objects from a PDF file."""
        resolved_base: Path = self.files_dirpath.resolve()
        base_dirpath: Path | None = self.files_dirpath if pdf_path.resolve().is_relative_to(resolved_base) else None
        return extract_pdf_pages(pdf_path, base_dirpath=base_dirpath)

    def _extract_text_file(self, text_path: Path) -> list[Document]:
        """Read a plain-text or Markdown file into a Document with metadata."""
        resolved_base: Path = self.files_dirpath.resolve()
        base_dirpath: Path | None = self.files_dirpath if text_path.resolve().is_relative_to(resolved_base) else None
        return extract_text_file(text_path, base_dirpath=base_dirpath)

    def _ingest_documents(
        self,
        dirpath: Path | str,
    ) -> list[Document]:
        """Ingest supported documents (.pdf, .txt, .md) from a directory with metadata and deterministic IDs.

        Args:
            dirpath (Path | str): Directory containing supported source documents.

        Returns:
            list[Document]: Ingested LangChain Document objects.

        Raises:
            ValidationError: If directory does not exist or input is invalid.
            DocumentParsingError: If reading or parsing documents fails.
        """
        try:
            path: Path = Path(dirpath)
            if not path.exists():
                raise ValidationError(f"Directory not found: {path}", sys)

            logging.info(f"Ingesting documents from: {path}")
            documents: list[Document] = []

            base_dirpath: Path = path.resolve()
            max_file_size_mb: int = _get_max_file_size_mb()
            max_file_size_bytes: int = max_file_size_mb * 1024 * 1024

            for file in path.rglob("*"):
                if not self._is_safe_document_file(file, path, base_dirpath, max_file_size_bytes):
                    continue
                suffix: str = file.suffix.lower()
                if suffix == ".pdf":
                    try:
                        documents.extend(self._extract_pdf_pages(file))
                    except Exception as file_error:
                        logging.warning(f"Skipping unreadable or corrupt PDF document '{file.name}' (error_type={type(file_error).__name__}).")
                elif suffix in {".txt", ".md"}:
                    try:
                        documents.extend(self._extract_text_file(file))
                    except Exception as file_error:
                        logging.warning(f"Skipping unreadable text document '{file.name}' (error_type={type(file_error).__name__}).")

            logging.info(f"Successfully ingested {len(documents)} document pages.")
            return documents

        except MyException:
            raise
        except Exception as e:
            logging.error(f"Failed to ingest documents (error_type={type(e).__name__}).")
            raise DocumentParsingError(e, sys) from e

    def _split_documents(
        self,
        documents: list[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> list[Document]:
        """Split documents into splits using RecursiveCharacterTextSplitter.

        Args:
            documents (list[Document]): List of documents to split.
            chunk_size (int): Maximum chunk character length.
            chunk_overlap (int): Character overlap between consecutive splits.

        Returns:
            list[Document]: Chunked document objects.

        Raises:
            ValidationError: If documents input is empty or invalid.
            DocumentParsingError: If splitting fails.
        """
        try:
            if not documents:
                raise ValidationError("documents cannot be empty", sys)
            chunk_size, chunk_overlap = _resolve_chunk_params(chunk_size, chunk_overlap)

            logging.info(f"Splitting {len(documents)} documents (chunk_size={chunk_size}, overlap={chunk_overlap})...")

            splitter: RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            raw_splits: list[Document] = splitter.split_documents(documents)
            splits: list[Document] = []

            for split_index, split in enumerate(raw_splits):
                # Sanitize document text encoding and trim boundary whitespace
                cleaned_content: str = split.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore").strip()
                if not cleaned_content:
                    continue
                split.page_content = cleaned_content
                split.metadata["chunk_index"] = split_index
                # Deterministic UUID5 including source, page, and index prevents collisions on identical text
                source_name: str = str(split.metadata.get("source", ""))
                page_number: Any = split.metadata.get("page", "")
                split.id = generate_uuid(
                    name=f"{source_name}:{page_number}:{split_index}:{cleaned_content}",
                    as_hex=True,
                )
                splits.append(split)

            logging.info(f"Successfully created {len(splits)} document splits.")
            return splits

        except MyException:
            raise
        except Exception as e:
            logging.error(f"Failed to split documents (error_type={type(e).__name__}).")
            raise DocumentParsingError(e, sys) from e

    def _embed_documents(
        self,
        documents: list[Document] | None = None,
        force_recreate: bool = False,
    ) -> Chroma:
        """Load existing Chroma vector store or create a new one from documents.

        Args:
            documents (list[Document] | None): Document splits to embed.
            force_recreate (bool): Whether to force indexing even if store exists.

        Returns:
            Chroma: Active Chroma vector store.

        Raises:
            EmbeddingError: If embedding or vector store persistence fails.
        """
        try:
            persist_directory_path: str = str(self.persist_dirpath)
            store_exists: bool = self.persist_dirpath.exists() and any(self.persist_dirpath.iterdir())

            if self.use_existing and store_exists and not force_recreate:
                logging.info(f"Loading existing vector store from: {persist_directory_path}...")

                self._vector_store = Chroma(
                    persist_directory=persist_directory_path,
                    embedding_function=self.embedding_model,
                )
                logging.info("Vector store loaded successfully from disk.")

                # Ingest any documents in files_dirpath that are not yet indexed in the vector store
                target_path: Path = Path(self.files_dirpath)
                if target_path.exists():
                    existing_sources: set[str] = self.get_indexed_sources()
                    base_dirpath: Path = target_path.resolve()
                    max_file_size_mb: int = _get_max_file_size_mb()
                    max_file_size_bytes: int = max_file_size_mb * 1024 * 1024
                    all_source_files: list[Path] = [
                        file for file in target_path.rglob("*") if self._is_safe_document_file(file, target_path, base_dirpath, max_file_size_bytes)
                    ]
                    missing_source_files: list[Path] = [
                        source_path
                        for source_path in all_source_files
                        if source_path.relative_to(target_path).as_posix().lower() not in existing_sources
                    ]

                    if missing_source_files:
                        logging.info(
                            f"Detected {len(missing_source_files)} unindexed document(s): "
                            f"{[source_path.relative_to(target_path).as_posix() for source_path in missing_source_files]}. "
                            "Ingesting and embedding..."
                        )
                        missing_documents: list[Document] = []

                        for source_file in missing_source_files:
                            try:
                                if source_file.suffix.lower() == ".pdf":
                                    missing_documents.extend(self._extract_pdf_pages(source_file))
                                else:
                                    missing_documents.extend(self._extract_text_file(source_file))
                            except Exception as file_error:
                                logging.warning(
                                    f"Skipping unreadable or corrupt document '{source_file.name}' (error_type={type(file_error).__name__})."
                                )

                        if missing_documents:
                            chunk_size, chunk_overlap = _resolve_chunk_params()
                            missing_splits: list[Document] = self._split_documents(
                                documents=missing_documents,
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap,
                            )

                            for batch_start_index in range(0, len(missing_splits), DEFAULT_INDEX_BATCH_SIZE):
                                batch: list[Document] = missing_splits[batch_start_index : batch_start_index + DEFAULT_INDEX_BATCH_SIZE]
                                batch_ids: list[str] = self._build_split_ids(batch, start_index=batch_start_index)
                                self._vector_store.add_documents(documents=batch, ids=batch_ids)

                            logging.info(f"Successfully indexed {len(missing_splits)} new splits into vector store.")

            else:
                if store_exists:
                    logging.info(f"Clearing existing vector store at {persist_directory_path} before re-indexing...")
                    try:
                        clear_store: Chroma = Chroma(
                            persist_directory=persist_directory_path,
                            embedding_function=self.embedding_model,
                        )
                        existing_records: dict[str, Any] = self._get_collection_records(clear_store)
                        existing_ids: list[str] = existing_records.get("ids", []) or []
                        if existing_ids:
                            self._delete_collection_ids(clear_store, existing_ids)
                            logging.info(f"Cleared {len(existing_ids)} existing chunks for fresh index.")
                    except Exception as clear_error:
                        logging.warning(f"Notice while clearing existing collection (error_type={type(clear_error).__name__}).")

                if documents is None:
                    logging.info("No documents provided; auto-ingesting from files directory...")

                    if self.files_dirpath.exists():
                        ingested_documents: list[Document] = self._ingest_documents(self.files_dirpath)
                    else:
                        ingested_documents = []

                    if ingested_documents:
                        chunk_size, chunk_overlap = _resolve_chunk_params()
                        documents = self._split_documents(
                            documents=ingested_documents,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                        )
                    else:
                        documents = []

                if not documents:
                    logging.warning(f"No documents available to index at {self.files_dirpath}; initializing empty vector store.")
                    self._vector_store = Chroma(
                        persist_directory=persist_directory_path,
                        embedding_function=self.embedding_model,
                    )
                    return self._vector_store

                logging.info(f"Creating new vector store with {len(documents)} splits...")
                ids: list[str] = self._build_split_ids(documents)

                if len(documents) > DEFAULT_INDEX_BATCH_SIZE:
                    first_batch: list[Document] = documents[:DEFAULT_INDEX_BATCH_SIZE]
                    first_ids: list[str] = ids[:DEFAULT_INDEX_BATCH_SIZE]
                    self._vector_store = Chroma.from_documents(
                        documents=first_batch,
                        embedding=self.embedding_model,
                        persist_directory=persist_directory_path,
                        ids=first_ids,
                    )
                    for batch_start_index in range(DEFAULT_INDEX_BATCH_SIZE, len(documents), DEFAULT_INDEX_BATCH_SIZE):
                        batch = documents[batch_start_index : batch_start_index + DEFAULT_INDEX_BATCH_SIZE]
                        batch_ids = ids[batch_start_index : batch_start_index + DEFAULT_INDEX_BATCH_SIZE]
                        self._vector_store.add_documents(documents=batch, ids=batch_ids)
                else:
                    self._vector_store = Chroma.from_documents(
                        documents=documents,
                        embedding=self.embedding_model,
                        persist_directory=persist_directory_path,
                        ids=ids,
                    )
                logging.info("New vector store created and persisted.")

            return self._vector_store

        except MyException:
            raise
        except Exception as e:
            logging.error(f"Failed to embed documents into vector store (error_type={type(e).__name__}).")
            raise EmbeddingError(e, sys) from e

    def run_ingestion_pipeline(
        self,
        files_dirpath: Path | str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> Chroma:
        """Execute complete pipeline: ingest documents, split documents, and embed into vector store.

        Args:
            files_dirpath (Path | str | None): Directory containing source documents.
            chunk_size (int | None): Optional chunk size override. Defaults to configured value.
            chunk_overlap (int | None): Optional chunk overlap override. Defaults to configured value.

        Returns:
            Chroma: Active vector store after ingestion.

        Raises:
            MyException: If any pipeline stage fails.
        """
        try:
            target_dirpath: Path = Path(files_dirpath) if files_dirpath is not None else self.files_dirpath
            logging.info(f"Running ingestion pipeline on: {target_dirpath}...")
            documents: list[Document] = self._ingest_documents(target_dirpath)

            resolved_chunk_size, resolved_chunk_overlap = _resolve_chunk_params(chunk_size, chunk_overlap)

            splits: list[Document] = self._split_documents(
                documents=documents,
                chunk_size=resolved_chunk_size,
                chunk_overlap=resolved_chunk_overlap,
            )

            logging.info("Ingestion pipeline ran successfully.")
            return self._embed_documents(documents=splits, force_recreate=True)

        except MyException:
            raise
        except Exception as e:
            logging.error(f"Ingestion pipeline failed (error_type={type(e).__name__}).")
            raise MyException(e, sys) from e

    def get_vector_store(self) -> Chroma:
        """Get the active Chroma vector store, initializing if necessary.

        Returns:
            Chroma: The Chroma vector store instance.
        """
        return self._embed_documents(documents=None, force_recreate=False)

    def get_retriever(
        self,
        k: int | None = None,
        alpha: float | None = None,
        rrf_k: int | None = None,
    ) -> BaseRetriever:
        """Retrieve documents using hybrid (dense + BM25 RRF) or similarity search.

        Args:
            k (int | None): Number of documents to retrieve. Defaults to configured value.
            alpha (float | None): Weight for dense vs sparse RRF (0.0-1.0). Defaults to configured value.
            rrf_k (int | None): Reciprocal Rank Fusion constant. Defaults to configured value.

        Returns:
            BaseRetriever: Configured retriever instance.

        Raises:
            ConfigurationError: If retriever construction fails.
        """
        try:
            raw_k: Any = k if k is not None else get_params("retriever/k", 5)
            if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k < 1:
                raise ConfigurationError(f"retriever/k must be a positive integer, got {raw_k!r}.", sys)
            k_value: int = raw_k
            raw_search_type: Any = get_params("retriever/search_type", "hybrid")
            if raw_search_type is None:
                raw_search_type = "hybrid"
            if not isinstance(raw_search_type, str) or not raw_search_type.strip():
                raise ConfigurationError(f"retriever/search_type must be a non-empty string, got {raw_search_type!r}.", sys)
            search_type: str = raw_search_type.strip().lower()
            if search_type not in ALLOWED_RETRIEVER_SEARCH_TYPES:
                raise ConfigurationError(
                    f"Unsupported retriever/search_type: {search_type!r} (expected one of {sorted(ALLOWED_RETRIEVER_SEARCH_TYPES)}).",
                    sys,
                )
            raw_alpha: Any = alpha if alpha is not None else get_params("retriever/alpha", 0.5)
            if (
                isinstance(raw_alpha, bool)
                or not isinstance(raw_alpha, (int, float))
                or not math.isfinite(float(raw_alpha))
                or not (0.0 <= float(raw_alpha) <= 1.0)
            ):
                raise ConfigurationError(f"retriever/alpha must be a finite number between 0.0 and 1.0, got {raw_alpha!r}.", sys)
            alpha_value: float = float(raw_alpha)
            raw_rrf_k: Any = rrf_k if rrf_k is not None else get_params("retriever/rrf_k", 60)
            if isinstance(raw_rrf_k, bool) or not isinstance(raw_rrf_k, int) or raw_rrf_k < 1:
                raise ConfigurationError(f"retriever/rrf_k must be a positive integer, got {raw_rrf_k!r}.", sys)
            rrf_k_value: int = raw_rrf_k
            raw_context_window: Any = get_params("retriever/context_window", 1)
            if isinstance(raw_context_window, bool) or not isinstance(raw_context_window, int) or raw_context_window < 0:
                raise ConfigurationError(f"retriever/context_window must be a non-negative integer, got {raw_context_window!r}.", sys)
            context_window_value: int = raw_context_window

            logging.info(f"Configuring retriever (k={k_value}, search_type={search_type}, alpha={alpha_value}, rrf_k={rrf_k_value})...")

            dense_search_type: str = "similarity" if search_type == "hybrid" else search_type
            dense_retriever: VectorStoreRetriever = self.vector_store.as_retriever(
                search_type=dense_search_type,
                search_kwargs={"k": k_value},
            )

            if search_type != "hybrid":
                logging.info("Retriever configured.")
                return dense_retriever

            records: dict[str, Any] = self._get_collection_records(self.vector_store, include=["documents", "metadatas"])
            raw_documents: list[str] = records.get("documents", []) or []
            raw_metadatas: list[dict[str, Any]] = records.get("metadatas", []) or []
            raw_document_ids: list[str] = records.get("ids", []) or []

            corpus_documents: list[Document] = [
                Document(id=document_id, page_content=content, metadata=metadata or {})
                for document_id, content, metadata in zip(raw_document_ids, raw_documents, raw_metadatas, strict=True)
                if content
            ]

            bm25_retriever: BM25Retriever | None = BM25Retriever.from_documents(corpus_documents, k=k_value) if corpus_documents else None

            retriever: HybridRetriever = HybridRetriever(
                dense_retriever=dense_retriever,
                bm25_retriever=bm25_retriever,
                corpus_documents=corpus_documents,
                k=k_value,
                alpha=alpha_value,
                rrf_k=rrf_k_value,
                context_window=context_window_value,
            )

            logging.info("Hybrid retriever configured.")
            return retriever

        except MyException:
            raise
        except Exception as e:
            logging.error(f"Failed to create retriever (error_type={type(e).__name__}).")
            raise ConfigurationError(e, sys) from e

    def ingest_single_document(
        self,
        file_path: Path | str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> int:
        """Parse, split, and embed a single supported document (.pdf, .txt, .md) into the Chroma vector store.

        Args:
            file_path (Path | str): Path to the target document file.
            chunk_size (int | None): Custom chunk size. Defaults to configured value.
            chunk_overlap (int | None): Custom chunk overlap. Defaults to configured value.

        Returns:
            int: Number of chunk splits successfully added to the vector store.

        Raises:
            ValidationError: If file does not exist or has an unsupported format.
            DocumentParsingError: If document parsing fails.
            EmbeddingError: If vector store addition fails.
        """
        try:
            raw_path: Path = Path(file_path)
            base_dirpath: Path = self.files_dirpath.resolve()
            try:
                path: Path = raw_path.resolve()
                is_regular_file: bool = path.is_file()
            except OSError as file_error:
                raise ValidationError(f"Unreadable document path '{raw_path.name}' (error_type={type(file_error).__name__}).", sys) from file_error
            if not path.is_relative_to(base_dirpath):
                raise ValidationError(f"Invalid document path outside base directory: {path.name}", sys)
            if not is_regular_file:
                raise ValidationError(f"Document file not found: {path}", sys)
            raw_relative_parts: tuple[str, ...] | None = None
            for candidate_parent in (self.files_dirpath, *raw_path.parents):
                try:
                    if candidate_parent.resolve() == base_dirpath:
                        raw_relative_parts = raw_path.relative_to(candidate_parent).parts
                        break
                except OSError, ValueError:
                    continue
            if raw_relative_parts is None:
                raw_relative_parts = (raw_path.name,)
            raw_parent_parts: tuple[str, ...] = ()
            try:
                resolved_raw_parent: Path = raw_path.parent.resolve()
                if resolved_raw_parent.is_relative_to(base_dirpath):
                    raw_parent_parts = resolved_raw_parent.relative_to(base_dirpath).parts
            except OSError:
                raw_parent_parts = ()
            dotfile_check_parts: tuple[str, ...] = (*raw_relative_parts, *raw_parent_parts, *path.relative_to(base_dirpath).parts)
            if any(part.startswith(".") and part not in {".", ".."} for part in dotfile_check_parts):
                raise ValidationError(f"Hidden dotfiles are not allowed: {path.name}", sys)
            suffix: str = path.suffix.lower()
            if suffix not in SUPPORTED_DOCUMENT_SUFFIXES:
                raise ValidationError(f"Unsupported file format (expected .pdf, .txt, or .md): {path.name}", sys)
            max_file_size_mb: int = _get_max_file_size_mb()
            max_file_size_bytes: int = max_file_size_mb * 1024 * 1024
            try:
                file_size_bytes: int = path.stat().st_size
            except OSError as file_error:
                raise ValidationError(f"Unreadable document path '{path.name}' (error_type={type(file_error).__name__}).", sys) from file_error
            if file_size_bytes > max_file_size_bytes:
                raise ValidationError(
                    f"Document exceeds maximum allowed size ({max_file_size_mb} MB): {path.name}",
                    sys,
                )

            logging.info(f"Ingesting single document: {path}")
            pages: list[Document] = []
            try:
                pages = self._extract_pdf_pages(path) if suffix == ".pdf" else self._extract_text_file(path)
            except Exception as read_error:
                logging.error(f"Failed to open/parse document {path.name} (error_type={type(read_error).__name__}).")
                raise DocumentParsingError(f"Failed to open/parse {path.name} (error_type={type(read_error).__name__}).", sys) from read_error

            if not pages:
                logging.warning(f"Document {path.name} contains no readable content.")
                return 0

            chunk_size_value, chunk_overlap_value = _resolve_chunk_params(chunk_size, chunk_overlap)

            splits: list[Document] = self._split_documents(
                documents=pages,
                chunk_size=chunk_size_value,
                chunk_overlap=chunk_overlap_value,
            )

            store: Chroma = self.vector_store
            for batch_start_index in range(0, len(splits), DEFAULT_INDEX_BATCH_SIZE):
                batch: list[Document] = splits[batch_start_index : batch_start_index + DEFAULT_INDEX_BATCH_SIZE]
                batch_ids: list[str] = self._build_split_ids(batch, start_index=batch_start_index)
                store.add_documents(documents=batch, ids=batch_ids)

            logging.info(f"Successfully ingested and indexed {len(splits)} splits from {path.name}.")
            return len(splits)

        except MyException:
            raise
        except Exception as e:
            logging.error(f"Failed to ingest single document (error_type={type(e).__name__}).")
            raise DocumentParsingError(e, sys) from e

    def remove_document(self, filename: str) -> bool:
        """Remove a document's chunks from ChromaDB and delete its physical file.

        Args:
            filename (str): Name of the file to remove (e.g. 'database_guide.pdf').

        Returns:
            bool: True if removed successfully, False if document was not found.

        Raises:
            ValidationError: If filename contains invalid characters or directory traversal.
        """
        try:
            normalized_input: str = filename.replace("\\", "/").strip()
            if not normalized_input or "\x00" in normalized_input:
                raise ValidationError("Filename cannot be empty or contain null bytes", sys)
            input_path: Path = Path(normalized_input)
            if input_path.is_absolute() or ".." in input_path.parts or normalized_input in {".", "./"}:
                raise ValidationError(f"Invalid document path: {filename}", sys)
            if any(part.startswith(".") and part not in {".", ".."} for part in input_path.parts):
                raise ValidationError(f"Hidden dotfiles are not allowed: {filename}", sys)
            safe_filename: str = input_path.as_posix()
            if not safe_filename or safe_filename == ".":
                raise ValidationError("Filename cannot be empty", sys)
            has_relative_subdir: bool = "/" in safe_filename

            # 1. Validate path containment and ambiguity before mutating ChromaDB or disk
            base_dirpath: Path = self.files_dirpath.resolve()
            raw_target_file: Path = base_dirpath / safe_filename
            try:
                target_file: Path = raw_target_file.resolve()
                raw_is_symlink: bool = raw_target_file.is_symlink()
                target_is_file: bool = target_file.is_file()
            except OSError as file_error:
                raise ValidationError(
                    f"Unreadable document path '{safe_filename}' (error_type={type(file_error).__name__}).",
                    sys,
                ) from file_error
            if not target_file.is_relative_to(base_dirpath):
                raise ValidationError(f"Invalid document path outside base directory: {safe_filename}", sys)

            matched_disk_files: list[Path] = []
            if raw_is_symlink and raw_target_file.parent.resolve().is_relative_to(base_dirpath):
                matched_disk_files = [raw_target_file]
            elif target_is_file:
                matched_disk_files = [target_file]
            elif not has_relative_subdir and base_dirpath.exists():
                for candidate in base_dirpath.rglob("*"):
                    try:
                        candidate_is_symlink: bool = candidate.is_symlink()
                        if not (candidate_is_symlink or candidate.is_file()):
                            continue
                    except OSError:
                        continue
                    if candidate.name.lower() != safe_filename.lower():
                        continue
                    if any(part.startswith(".") for part in candidate.relative_to(base_dirpath).parts):
                        continue
                    try:
                        resolved_candidate: Path = candidate.resolve()
                    except OSError as file_error:
                        raise ValidationError(
                            f"Unreadable document path '{candidate.name}' (error_type={type(file_error).__name__}).",
                            sys,
                        ) from file_error
                    if not resolved_candidate.is_relative_to(base_dirpath):
                        raise ValidationError(f"Invalid document path outside base directory: {candidate.name}", sys)
                    if candidate_is_symlink:
                        matched_disk_files.append(candidate)
                    else:
                        if any(part.startswith(".") for part in resolved_candidate.relative_to(base_dirpath).parts):
                            continue
                        try:
                            if resolved_candidate.is_file():
                                matched_disk_files.append(resolved_candidate)
                        except OSError:
                            continue
                if len(matched_disk_files) > 1:
                    raise ValidationError(
                        f"Ambiguous document filename '{safe_filename}'; specify a relative path.",
                        sys,
                    )

            logging.info(f"Removing document '{safe_filename}' from vector store and disk...")

            # 2. Delete matching chunk records from active Chroma vector store (relative-path aware)
            removed_from_store: bool = False
            try:
                store_exists: bool = self.persist_dirpath.exists() and any(self.persist_dirpath.iterdir())
                if self._vector_store is not None or store_exists:
                    store: Chroma = self.vector_store
                    records: dict[str, Any] = self._get_collection_records(store, include=["metadatas"])
                    target_lower: str = safe_filename.lower()
                    if len(matched_disk_files) == 1 and not has_relative_subdir:
                        target_lower = matched_disk_files[0].relative_to(base_dirpath).as_posix().lower()
                        match_exact_relative: bool = True
                    else:
                        match_exact_relative = has_relative_subdir
                    matching_ids: list[str] = []
                    for chunk_id, metadata in zip(records.get("ids", []) or [], records.get("metadatas", []) or [], strict=True):
                        if not metadata:
                            continue
                        metadata_source: str = str(metadata.get("source", "")).replace("\\", "/").lower()
                        matches_source: bool = (
                            metadata_source == target_lower
                            if match_exact_relative
                            else (metadata_source == target_lower or Path(metadata_source).name.lower() == target_lower)
                        )
                        if matches_source:
                            matching_ids.append(chunk_id)
                    if matching_ids:
                        self._delete_collection_ids(store, matching_ids)
                        logging.info(f"Deleted {len(matching_ids)} vector chunks matching '{safe_filename}'.")
                        removed_from_store = True
            except Exception as chroma_error:
                logging.error(f"Failed to delete '{safe_filename}' from Chroma vector store (error_type={type(chroma_error).__name__}).")
                raise EmbeddingError(chroma_error, sys) from chroma_error

            # 3. Delete validated physical document file from disk if present
            removed_from_disk: bool = False
            for disk_file in matched_disk_files:
                disk_file.unlink(missing_ok=True)
                logging.info(f"Deleted physical file: {disk_file}")
                removed_from_disk = True

            return removed_from_store or removed_from_disk

        except MyException:
            raise
        except Exception as e:
            logging.error(f"Failed to remove document (error_type={type(e).__name__}).")
            raise MyException(e, sys) from e


_RAG_ENGINE: RAGEngine | None = None
_RAG_ENGINE_LOCK: threading.Lock = threading.Lock()


def get_rag_engine() -> RAGEngine:
    """Return a lazily initialized singleton RAGEngine instance."""
    global _RAG_ENGINE
    if _RAG_ENGINE is None:
        with _RAG_ENGINE_LOCK:
            if _RAG_ENGINE is None:
                _RAG_ENGINE = RAGEngine()
    return _RAG_ENGINE


__all__: list[str] = [
    "RAGEngine",
    "get_embedding_model",
    "get_rag_engine",
]
