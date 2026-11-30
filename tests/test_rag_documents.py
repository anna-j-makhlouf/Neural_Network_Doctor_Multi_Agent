"""Metadata, provenance, and stable paragraph chunks for the local corpus."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neural_network_doctor.rag.documents import KnowledgeDocument, bundled_documents, chunk_document, expanded_documents


def test_expanded_documents_are_unique_bounded_and_attributed() -> None:
    documents = expanded_documents()
    assert len(documents) >= 50
    assert len({item.document_id for item in documents}) == len(documents)
    assert {"diagnosis", "optimization", "architecture", "regularization", "initialization", "data", "experimentation", "adaptive_reasoning"} <= {item.topic for item in documents}
    for document in documents:
        assert document.source_reference.startswith("https://")
        assert all(chunk.as_research_source() for chunk in chunk_document(document))


def test_bundled_documents_have_verified_local_summary_provenance() -> None:
    documents = bundled_documents()
    assert {item.topic for item in documents} == {
        "dropout", "l2", "learning_rate", "layer_width", "early_stopping",
    }
    assert len({item.document_id for item in documents}) == len(documents) == 5
    for item in documents:
        assert item.title.endswith("(local summary of Keras documentation)")
        assert item.source_reference.startswith("https://keras.io/")
        assert item.source_type == "original_summary_of_official_documentation"
        source = chunk_document(item)[0].as_research_source()
        assert source.excerpt == item.text
        assert source.source_reference == item.source_reference


def test_paragraph_chunks_have_stable_ids_overlap_and_exact_text() -> None:
    doc = KnowledgeDocument(
        document_id="example", title="Local example", source_reference="local://example",
        topic="dropout", source_type="local_demonstration",
        text="First paragraph gives a complete observation.\n\nSecond paragraph adds useful detail.\n\nThird paragraph has another complete point.",
    )
    chunks = chunk_document(doc, chunk_size=100, overlap=45)
    assert [item.chunk_id for item in chunks] == ["example_c0", "example_c1"]
    assert chunks[0].text == "First paragraph gives a complete observation.\n\nSecond paragraph adds useful detail."
    assert chunks[1].text == "Second paragraph adds useful detail.\n\nThird paragraph has another complete point."
    assert chunk_document(doc, chunk_size=100, overlap=45) == chunks
    assert all(item.document_id == doc.document_id for item in chunks)


@pytest.mark.parametrize("changes", [
    {"document_id": "bad id"}, {"document_id": "1bad"},
    {"title": ""}, {"text": " "}, {"source_reference": " "},
    {"source_reference": "http://example.com/untrusted"},
    {"source_reference": "not-a-reference"},
    {"source_type": "unknown"},
])
def test_invalid_document_metadata_fails(changes: dict[str, object]) -> None:
    data = bundled_documents()[0].model_dump()
    data.update(changes)
    with pytest.raises(ValidationError):
        KnowledgeDocument.model_validate(data)


def test_oversized_paragraph_is_rejected_not_truncated() -> None:
    doc = KnowledgeDocument(
        document_id="long_doc", title="Local example", source_reference="local://example",
        topic="dropout", text="a" * 901,
    )
    with pytest.raises(ValueError, match="split it explicitly"):
        chunk_document(doc, chunk_size=900)
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_document(doc, chunk_size=1801)
