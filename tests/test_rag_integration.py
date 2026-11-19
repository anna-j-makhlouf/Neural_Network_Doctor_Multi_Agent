"""Actual Chroma retrieval passes through the existing four-agent graph."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.integrated_workflow import invoke_integrated_graph
from neural_network_doctor.graph.state import DoctorState, OptimizationObjective
from neural_network_doctor.rag.documents import bundled_documents
from neural_network_doctor.rag.retrieval import DiagnosisRetriever
from neural_network_doctor.rag.store import ResearchVectorStore
from neural_network_doctor.utils.metrics import StandardMetrics
from scripts.demo_rag import DemoFakeEmbeddings


def _state() -> DoctorState:
    return DoctorState(
        optimization_objective=OptimizationObjective(metric_name="validation_accuracy", direction="maximize"),
        evaluation_metrics=StandardMetrics(training_accuracy=0.97, validation_accuracy=0.71),
    )


def _client(response: dict[str, object]) -> tuple[MagicMock, MagicMock]:
    factory = MagicMock()
    runnable = factory.return_value.with_structured_output.return_value
    runnable.invoke.return_value = response
    return factory, runnable


def _clients(*, findings: bool = True) -> dict[str, tuple[MagicMock, MagicMock]]:
    return {
        "diagnosis": _client({
            "findings": [{
                "issue": "Possible overfitting",
                "evidence": "Training accuracy is 0.97 and latest validation accuracy is 0.71.",
                "certainty": "suspected",
            }] if findings else [],
            "summary": "The accuracy gap may be consistent with overfitting.",
        }),
        "research": _client({
            "recommendations": [{
                "source_id": "keras_dropout_c0", "related_issue": "Possible overfitting",
                "recommendation": "Consider testing dropout in a controlled experiment.",
                "supporting_quote": "can help prevent overfitting",
                "supporting_rationale": "The local summary describes dropout as a possible regularizer.",
            }],
            "summary": "The retrieved passage supports testing, not a measured improvement.",
        }),
        "modification": _client({
            "proposals": [{
                "kind": "dropout", "parameters": {"rate": 0.25},
                "rationale": "Test this supported change for the suspected issue.",
                "research_evidence_index": 0,
            }],
            "summary": "A controlled experiment is proposed; improvement is unmeasured.",
        }),
        "evaluation": _client({
            "interpretation": "insufficient_evidence", "findings": [],
            "summary": "No measured experiment is available.",
            "recommended_decision": "stop", "rationale": "No completed experiment can be compared.",
        }),
    }


def _invoke(
    clients: dict[str, tuple[MagicMock, MagicMock]], *,
    retriever: object = None, sources: tuple[ResearchSource, ...] = (),
) -> DoctorState:
    return invoke_integrated_graph(
        _state(), research_sources=sources, research_retriever=retriever,
        diagnosis_client_factory=clients["diagnosis"][0],
        research_client_factory=clients["research"][0],
        modification_client_factory=clients["modification"][0],
        evaluation_client_factory=clients["evaluation"][0],
    )


def _store(path: Path) -> ResearchVectorStore:
    store = ResearchVectorStore(
        DemoFakeEmbeddings(), model_id="offline-test-fake-v1", dimension=8,
        persist_directory=path, collection_name="doctor_research_test",
    )
    store.index_documents(bundled_documents())
    return store


def test_retrieval_runs_after_diagnosis_and_reaches_modification(tmp_path: Path) -> None:
    clients = _clients()
    delegate = DiagnosisRetriever(_store(tmp_path), top_k=1)
    seen: list[tuple[str, str]] = []

    def retriever(state: DoctorState) -> tuple[ResearchSource, ...]:
        assert clients["diagnosis"][1].invoke.called
        seen.append((state.stage, state.diagnosis_findings[0].issue))
        return delegate(state)

    result = _invoke(clients, retriever=retriever)
    assert seen == [("diagnosis", "Possible overfitting")]
    assert [entry.node for entry in result.execution_trace] == [
        "diagnosis", "research", "modification", "evaluation",
    ]
    research_payload = json.loads(clients["research"][1].invoke.call_args.args[0][1].content)
    source = research_payload["sources"][0]
    assert source["source_id"] == "keras_dropout_c0"
    assert source["source_reference"] == "https://keras.io/api/layers/regularization_layers/dropout/"
    assert "can help prevent overfitting" in source["excerpt"]
    assert "Supporting excerpt: can help prevent overfitting" in result.research_evidence[0].recommendation
    modification_payload = json.loads(clients["modification"][1].invoke.call_args.args[0][1].content)
    assert modification_payload["research_evidence"][0]["source"] == result.research_evidence[0].source
    assert result.proposed_modifications[0].research_evidence_index == 0
    assert result.experiment_history == [] and result.current_experiment == 0
    clients["evaluation"][0].assert_not_called()


def test_missing_diagnosis_does_not_retrieve_or_call_downstream_clients() -> None:
    clients = _clients(findings=False)
    retriever = MagicMock()
    result = _invoke(clients, retriever=retriever)
    retriever.assert_not_called()
    for name in ("research", "modification", "evaluation"):
        clients[name][0].assert_not_called()
    assert not result.research_evidence and not result.proposed_modifications


@pytest.mark.parametrize("return_value,side_effect", [((), None), (None, RuntimeError("private path"))])
def test_empty_or_failed_retrieval_clears_evidence_without_research_call(
    return_value: object, side_effect: Exception | None,
) -> None:
    clients = _clients()
    retriever = MagicMock(return_value=return_value, side_effect=side_effect)
    result = _invoke(clients, retriever=retriever)
    clients["research"][0].assert_not_called()
    clients["modification"][0].assert_not_called()
    assert not result.research_evidence and not result.proposed_modifications
    assert "private path" not in result.model_dump_json()


def test_manual_source_path_remains_available() -> None:
    clients = _clients()
    clients["research"][1].invoke.return_value["recommendations"][0]["source_id"] = "manual_dropout"
    source = ResearchSource(
        source_id="manual_dropout", title="Manual local summary",
        source_reference="https://keras.io/api/layers/regularization_layers/dropout/",
        excerpt="Dropout can help prevent overfitting during training.",
    )
    result = _invoke(clients, sources=(source,))
    assert result.research_evidence[0].source.startswith("manual_dropout |")
    assert result.proposed_modifications[0].kind == "dropout"


def test_manual_sources_and_retriever_cannot_be_combined() -> None:
    clients = _clients()
    source = ResearchSource(source_id="manual", title="Manual", source_reference="local", excerpt="Evidence")
    with pytest.raises(ValueError, match="manual research sources or a retrieval provider"):
        _invoke(clients, retriever=MagicMock(), sources=(source,))
