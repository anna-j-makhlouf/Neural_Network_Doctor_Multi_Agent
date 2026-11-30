"""Persistent Chroma index with explicit embedding identity and provenance."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from neural_network_doctor.agents.research import ResearchSource, validate_sources
from neural_network_doctor.rag.documents import KnowledgeDocument, chunk_document


DEFAULT_STORE = Path(__file__).resolve().parents[3] / ".chroma" / "research"
_COLLECTION_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,62}\Z")


class RAGStoreError(ValueError):
    """The vector index, metadata, or embedding configuration is invalid."""


class ResearchVectorStore:
    """Use one named collection and normalized dense vectors with L2 distance."""

    def __init__(
        self, embeddings: Embeddings, *, model_id: str, dimension: int,
        persist_directory: Path = DEFAULT_STORE, collection_name: str = "doctor_research",
    ) -> None:
        if not _COLLECTION_NAME.fullmatch(collection_name):
            raise RAGStoreError("Invalid collection name")
        if not model_id or not isinstance(dimension, int) or dimension <= 0:
            raise RAGStoreError("Embedding identity and dimension are required")
        declared_model = getattr(embeddings, "model_id", None)
        if declared_model is not None and declared_model != model_id:
            raise RAGStoreError("Embedding model identity does not match the supplied model ID")
        try:
            probe = embeddings.embed_query("embedding dimension probe")
        except Exception:
            raise RAGStoreError("Embedding initialization or probe failed") from None
        if len(probe) != dimension or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in probe):
            raise RAGStoreError("Embedding dimension or values are invalid")
        if not math.isclose(math.sqrt(sum(value * value for value in probe)), 1.0, abs_tol=1e-3):
            raise RAGStoreError("Embedding vectors must have unit length for L2 relevance filtering")
        self.model_id = model_id
        self.dimension = dimension
        self.persist_directory = Path(persist_directory)
        expected = {"embedding_model_id": model_id, "embedding_dimension": dimension, "distance_metric": "l2"}
        try:
            client = chromadb.PersistentClient(path=str(self.persist_directory))
            try:
                collection = client.get_collection(collection_name)
            except chromadb.errors.NotFoundError:
                collection = client.create_collection(
                    collection_name, metadata=expected, configuration={"hnsw": {"space": "l2"}},
                )
            if collection.metadata != expected or collection.configuration["hnsw"]["space"] != "l2":
                raise RAGStoreError("Collection embedding configuration is incompatible")
            self._store = Chroma(
                client=client, collection_name=collection_name, embedding_function=embeddings,
                create_collection_if_not_exists=False,
            )
        except RAGStoreError:
            raise
        except Exception:
            raise RAGStoreError("Persistent vector database is unavailable or corrupt") from None

    def count(self) -> int:
        try:
            return len(self._store.get(include=[])["ids"])
        except Exception:
            raise RAGStoreError("Vector database read failed") from None

    def index_documents(
        self, documents: Sequence[KnowledgeDocument], *, chunk_size: int = 900,
        overlap: int = 180, synchronize: bool = False,
    ) -> int:
        """Upsert stable IDs, then remove stale chunks for those documents only."""
        if len(documents) > 100:
            raise RAGStoreError("Knowledge base is limited to 100 documents per indexing operation")
        validated = [KnowledgeDocument.model_validate(item) for item in documents]
        ids = [item.document_id for item in validated]
        if len(ids) != len(set(ids)):
            raise RAGStoreError("Knowledge document IDs must be unique")
        chunks = [chunk for doc in validated for chunk in chunk_document(doc, chunk_size=chunk_size, overlap=overlap)]
        if len(chunks) > 500:
            raise RAGStoreError("Knowledge base exceeds 500 chunks per indexing operation")
        for chunk in chunks:
            try:
                chunk.as_research_source()
            except Exception:
                raise RAGStoreError("Knowledge chunk is incompatible with ResearchSource") from None
        try:
            for doc in validated:
                own = [chunk for chunk in chunks if chunk.document_id == doc.document_id]
                previous = set(self._store.get(where={"document_id": doc.document_id}, include=[])["ids"])
                self._store.add_texts(
                    texts=[chunk.text for chunk in own], ids=[chunk.chunk_id for chunk in own],
                    metadatas=[{
                        "chunk_id": chunk.chunk_id, "document_id": chunk.document_id,
                        "title": chunk.title, "source_reference": chunk.source_reference,
                        "topic": chunk.topic, "source_type": chunk.source_type,
                    } for chunk in own],
                )
                stale = previous - {chunk.chunk_id for chunk in own}
                if stale:
                    self._store.delete(ids=sorted(stale))
            if synchronize:
                existing = set(self._store.get(include=[])["ids"])
                stale = existing - {chunk.chunk_id for chunk in chunks}
                if stale:
                    self._store.delete(ids=sorted(stale))
        except Exception:
            raise RAGStoreError("Knowledge indexing failed") from None
        return len(chunks)

    def search(
        self, query: str, *, top_k: int = 4, max_distance: float | None = 1.4,
    ) -> tuple[ResearchSource, ...]:
        """Retrieve by vector distance; a bounded threshold rejects weak matches."""
        if not isinstance(query, str) or not query.strip():
            raise RAGStoreError("Retrieval query is empty")
        if not 1 <= top_k <= 4:
            raise RAGStoreError("top_k must be between 1 and 4")
        if max_distance is not None and (not math.isfinite(max_distance) or max_distance < 0):
            raise RAGStoreError("max_distance must be finite and nonnegative")
        count = self.count()
        if not count:
            return ()
        if count > 500:
            raise RAGStoreError("Collection exceeds the supported retrieval size")
        try:
            ranked = self._store.similarity_search_with_score(query, k=count)
        except Exception:
            raise RAGStoreError("Vector retrieval failed") from None
        candidates: list[tuple[float, ResearchSource, str]] = []
        for document, distance in ranked:
            metadata = document.metadata
            try:
                if not isinstance(distance, (int, float)) or not math.isfinite(distance) or distance < 0:
                    raise ValueError("Invalid distance")
                source = ResearchSource(
                    source_id=metadata["chunk_id"], title=metadata["title"],
                    source_reference=metadata["source_reference"],
                    excerpt=document.page_content,
                )
                if not metadata.get("document_id") or not metadata.get("topic"):
                    raise ValueError("Missing source identity")
            except Exception:
                raise RAGStoreError("Retrieved chunk has invalid source metadata") from None
            if max_distance is None or distance <= max_distance:
                candidates.append((float(distance), source, str(metadata["document_id"])))
        candidates.sort(key=lambda item: (item[0], item[1].source_id))
        chosen: list[ResearchSource] = []
        seen: set[str] = set()
        for _, source, document_id in candidates:
            if document_id not in seen:
                chosen.append(source)
                seen.add(document_id)
            if len(chosen) == top_k:
                break
        return validate_sources(chosen)
