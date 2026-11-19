"""The production embedding adapter is exercised without a model download."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from neural_network_doctor.rag.embeddings import (
    EmbeddingSetupError, LocalSentenceTransformerEmbeddings,
)


def test_local_adapter_uses_one_cpu_model_for_documents_and_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[object, ...]] = []

    class FakeModel:
        def __init__(self, model_id: str, **kwargs: object) -> None:
            calls.append((model_id, kwargs))

        def get_sentence_embedding_dimension(self) -> int:
            return 2

        def encode(self, texts: list[str], **kwargs: object) -> object:
            calls.append((tuple(texts), kwargs))
            return SimpleNamespace(tolist=lambda: [[1.0, 0.0] for _ in texts])

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeModel))
    embeddings = LocalSentenceTransformerEmbeddings("cached-model")
    assert embeddings.dimension == 2
    assert embeddings.embed_documents(["first", "second"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert embeddings.embed_query("question") == [1.0, 0.0]
    assert calls[0] == ("cached-model", {"device": "cpu", "local_files_only": True, "trust_remote_code": False})
    assert all(call[1]["normalize_embeddings"] is True for call in calls[1:])


def test_local_adapter_rejects_unavailable_or_invalid_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: object, **kwargs: object) -> object:
        raise RuntimeError("private provider detail")

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=unavailable))
    with pytest.raises(EmbeddingSetupError, match="Download it explicitly") as exc:
        LocalSentenceTransformerEmbeddings()
    assert "private provider detail" not in str(exc.value)


def test_local_adapter_rejects_invalid_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def get_sentence_embedding_dimension(self) -> int:
            return 2

        def encode(self, texts: list[str], **kwargs: object) -> object:
            return SimpleNamespace(tolist=lambda: [[float("nan"), 1.0] for _ in texts])

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeModel))
    with pytest.raises(EmbeddingSetupError, match="invalid vectors"):
        LocalSentenceTransformerEmbeddings().embed_query("question")
