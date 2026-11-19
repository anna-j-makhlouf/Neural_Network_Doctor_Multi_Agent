"""Optional CPU-only local dense embeddings; loading never downloads by default."""

from __future__ import annotations

import math
from langchain_core.embeddings import Embeddings


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingSetupError(RuntimeError):
    """The requested local embedding model is unavailable or incompatible."""


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Use one cached SentenceTransformer for both document and query vectors."""

    def __init__(self, model_id: str = DEFAULT_EMBEDDING_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise EmbeddingSetupError(
                "Install the optional sentence-transformers package for local semantic embeddings."
            ) from None
        try:
            self._model = SentenceTransformer(
                model_id, device="cpu", local_files_only=True, trust_remote_code=False,
            )
            dimension = self._model.get_sentence_embedding_dimension()
        except Exception:
            raise EmbeddingSetupError(
                "Local embedding model is unavailable. Download it explicitly before real-local mode."
            ) from None
        if not isinstance(dimension, int) or dimension <= 0:
            raise EmbeddingSetupError("Embedding model has no supported fixed dimension")
        self.model_id = model_id
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        matrix = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False,
        )
        result = matrix.tolist()
        if any(len(vector) != self.dimension or not all(math.isfinite(v) for v in vector) for vector in result):
            raise EmbeddingSetupError("Embedding model returned invalid vectors")
        return result

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
