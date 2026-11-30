"""Diagnosis-driven vector queries and bounded relevant source selection."""

from __future__ import annotations

from langchain_core.documents import Document
import pytest

from scripts.demo_rag import DemoFakeEmbeddings
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState, OptimizationObjective
from neural_network_doctor.rag.documents import bundled_documents
from neural_network_doctor.rag.retrieval import (
    DiagnosisRetriever, build_diagnosis_query, retrieve_research_sources,
)
from neural_network_doctor.rag.store import RAGStoreError, ResearchVectorStore
from neural_network_doctor.utils.metrics import StandardMetrics


def _store(tmp_path) -> ResearchVectorStore:
    store = ResearchVectorStore(
        DemoFakeEmbeddings(), model_id="test-fake-v1",
        dimension=len(DemoFakeEmbeddings._TERMS) + 1,
        persist_directory=tmp_path,
    )
    store.index_documents(bundled_documents())
    return store


def _state(issue: str = "Possible overfitting") -> DoctorState:
    return DoctorState(
        diagnosis_findings=[DiagnosisFinding(issue=issue, evidence="Supplied measured gap.")],
        diagnosis_summary="A hypothesis needs testing.",
        optimization_objective=OptimizationObjective(metric_name="validation_accuracy", direction="maximize"),
    )


def test_query_comes_from_actual_diagnosis_and_objective() -> None:
    query = build_diagnosis_query(_state("Possible overfitting"))
    assert "Possible overfitting" in query
    assert "validation_accuracy maximize" in query
    assert build_diagnosis_query(DoctorState()) is None
    with pytest.raises(RAGStoreError, match="query limit"):
        build_diagnosis_query(_state().with_updates(diagnosis_summary="x" * 2500))


def test_query_includes_available_measured_metrics_and_learning_rate() -> None:
    state = _state().with_updates(
        baseline_metrics=StandardMetrics(validation_accuracy=0.6, validation_loss=1.2),
        baseline_learning_rate=0.001,
    )
    query = build_diagnosis_query(state)
    assert "validation_accuracy=0.6" in query
    assert "validation_loss=1.2" in query
    assert "learning rate: 0.001" in query


def test_retrieval_ranks_relevant_excerpt_and_preserves_exact_source(tmp_path) -> None:
    store = _store(tmp_path)
    sources = retrieve_research_sources(_state(), store, top_k=2)
    assert sources and sources[0].source_id == "keras_dropout_c0"
    assert sources[0].excerpt == bundled_documents()[0].text
    assert sources[0].source_reference == bundled_documents()[0].source_reference
    assert len(sources) <= 2
    assert DiagnosisRetriever(store, top_k=1)(_state()) == sources[:1]
    assert retrieve_research_sources(DoctorState(), store) == ()


def test_weak_relevance_returns_no_sources(tmp_path) -> None:
    store = _store(tmp_path)
    assert retrieve_research_sources(_state("unrelated astronomy topic"), store, max_distance=0.1) == ()


def test_equal_distances_sort_by_source_id_and_deduplicate(tmp_path, monkeypatch) -> None:
    store = _store(tmp_path)
    def result(identifier: str):
        return Document(page_content="A complete local excerpt.", metadata={
            "chunk_id": identifier, "document_id": identifier.split("_c")[0],
            "title": "Local document", "source_reference": "local://example", "topic": "demo",
        })
    monkeypatch.setattr(store._store, "similarity_search_with_score", lambda *a, **k: [
        (result("zeta_c0"), 0.5), (result("alpha_c0"), 0.5),
        (result("alpha_c0"), 0.5),
    ])
    assert [item.source_id for item in store.search("query", top_k=2)] == ["alpha_c0", "zeta_c0"]
