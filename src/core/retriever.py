"""
retriever.py: Hybrid dense + sparse BM25 retriever using weighted Reciprocal Rank Fusion (RRF).
"""

from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining dense vector search and sparse BM25 via weighted RRF."""

    dense_retriever: BaseRetriever
    bm25_retriever: BM25Retriever | None = None
    corpus_documents: list[Document] = Field(default_factory=list)
    k: int = Field(default=5, ge=1)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, gt=0)
    context_window: int = Field(default=1, ge=0)

    def _expand_with_neighbor_context(self, selected_documents: list[Document]) -> list[Document]:
        """Expand selected chunks with neighboring chunks from the same source document."""
        if self.context_window <= 0 or not self.corpus_documents:
            return selected_documents

        source_buckets: dict[str, list[tuple[int, Document]]] = {}
        for position, document in enumerate(self.corpus_documents):
            source_name: str = str(document.metadata.get("source", ""))
            raw_chunk_index = document.metadata.get("chunk_index")
            order_key: int = int(raw_chunk_index) if isinstance(raw_chunk_index, int) and not isinstance(raw_chunk_index, bool) else position
            source_buckets.setdefault(source_name, []).append((order_key, document))

        ordered_by_source: dict[str, list[Document]] = {
            source_name: [document for _, document in sorted(entries, key=lambda entry: entry[0])] for source_name, entries in source_buckets.items()
        }

        location_map: dict[str, tuple[str, int]] = {}
        for source_name, documents in ordered_by_source.items():
            for position, document in enumerate(documents):
                document_key: str = document.id or document.page_content
                location_map.setdefault(document_key, (source_name, position))

        expanded_documents: list[Document] = []
        seen_keys: set[str] = set()
        for document in selected_documents:
            document_key = document.id or document.page_content
            location = location_map.get(document_key)
            if location is None:
                if document_key not in seen_keys:
                    seen_keys.add(document_key)
                    expanded_documents.append(document)
                continue

            source_name, position = location
            source_documents: list[Document] = ordered_by_source[source_name]
            start_index: int = max(0, position - self.context_window)
            end_index: int = min(len(source_documents), position + self.context_window + 1)
            for neighbor in source_documents[start_index:end_index]:
                neighbor_key: str = neighbor.id or neighbor.page_content
                if neighbor_key not in seen_keys:
                    seen_keys.add(neighbor_key)
                    expanded_documents.append(neighbor)

        return expanded_documents

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        """Fuse dense and sparse retrieval results using weighted Reciprocal Rank Fusion."""
        child_callbacks = run_manager.get_child()
        dense_documents: list[Document] = self.dense_retriever.invoke(query, config={"callbacks": child_callbacks})
        sparse_documents: list[Document] = (
            self.bm25_retriever.invoke(query, config={"callbacks": child_callbacks}) if self.bm25_retriever is not None else []
        )

        rrf_scores: dict[str, float] = {}
        document_map: dict[str, Document] = {}

        for rank, document in enumerate(dense_documents, start=1):
            key: str = document.id or document.page_content
            document_map.setdefault(key, document)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + self.alpha / (self.rrf_k + rank)

        for rank, document in enumerate(sparse_documents, start=1):
            key = document.id or document.page_content
            document_map.setdefault(key, document)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 - self.alpha) / (self.rrf_k + rank)

        ranked_keys: list[str] = sorted(rrf_scores, key=lambda key: rrf_scores[key], reverse=True)
        selected_documents: list[Document] = [document_map[key] for key in ranked_keys[: self.k]]
        return self._expand_with_neighbor_context(selected_documents)


__all__: list[str] = [
    "HybridRetriever",
]
