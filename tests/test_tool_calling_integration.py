"""Mocked Gemini requests real Chroma retrieval inside the four-agent graph."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from neural_network_doctor.graph.integrated_workflow import invoke_integrated_graph
from neural_network_doctor.graph.state import DoctorState, OptimizationObjective
from neural_network_doctor.rag.documents import bundled_documents
from neural_network_doctor.rag.retrieval import DiagnosisRetriever
from neural_network_doctor.rag.store import ResearchVectorStore
from neural_network_doctor.tools.agent_tools import RETRIEVAL_TOOL
from neural_network_doctor.utils.metrics import StandardMetrics
from scripts.demo_rag import DemoFakeEmbeddings


def _state() -> DoctorState:
    return DoctorState(
        optimization_objective=OptimizationObjective(metric_name="validation_accuracy", direction="maximize"),
        evaluation_metrics=StandardMetrics(training_accuracy=0.97, validation_accuracy=0.71),
    )


def _clients(*, diagnosis_findings: bool = True, tool_name: str = RETRIEVAL_TOOL):
    diagnosis = MagicMock()
    diagnosis.return_value.with_structured_output.return_value.invoke.return_value = {
        "findings": [{
            "issue": "Possible overfitting",
            "evidence": "Training accuracy is 0.97 and latest validation accuracy is 0.71.",
            "certainty": "suspected",
        }] if diagnosis_findings else [],
        "summary": "The measured gap may be consistent with overfitting.",
    }
    research = MagicMock()
    research.return_value.bind_tools.return_value.invoke.return_value = AIMessage(
        content="", tool_calls=[{
            "name": tool_name, "args": {}, "id": "call_research_1", "type": "tool_call",
        }],
    )
    research.return_value.with_structured_output.return_value.invoke.return_value = {
        "recommendations": [{
            "source_id": "keras_dropout_c0", "related_issue": "Possible overfitting",
            "recommendation": "Consider testing dropout in a controlled experiment.",
            "supporting_quote": "can help prevent overfitting",
            "supporting_rationale": "The local passage discusses dropout as an option.",
        }],
        "summary": "The source supports a possible test, not a measured improvement.",
    }
    modification = MagicMock()
    modification.return_value.with_structured_output.return_value.invoke.return_value = {
        "proposals": [{
            "kind": "dropout", "parameters": {"rate": 0.25},
            "rationale": "Test this source-backed option for the suspected issue.",
            "research_evidence_index": 0,
        }],
        "summary": "A controlled experiment is proposed; no model was changed.",
    }
    evaluation = MagicMock()
    return diagnosis, research, modification, evaluation


def _store(path: Path) -> ResearchVectorStore:
    store = ResearchVectorStore(
        DemoFakeEmbeddings(), model_id="tool-test-fake-v1", dimension=8,
        persist_directory=path, collection_name="doctor_tool_test",
    )
    store.index_documents(bundled_documents())
    return store


def _invoke(clients, retriever) -> DoctorState:
    diagnosis, research, modification, evaluation = clients
    return invoke_integrated_graph(
        _state(), research_retriever=retriever, research_tool_calling=True,
        diagnosis_client_factory=diagnosis, research_client_factory=research,
        modification_client_factory=modification, evaluation_client_factory=evaluation,
    )


def test_tool_requested_retrieval_reaches_research_then_modification(tmp_path: Path) -> None:
    clients = _clients()
    retriever = DiagnosisRetriever(_store(tmp_path), top_k=1)
    seen: list[str] = []

    def after_diagnosis(state: DoctorState):
        assert clients[0].return_value.with_structured_output.return_value.invoke.called
        seen.append(state.diagnosis_findings[0].issue)
        return retriever(state)

    result = _invoke(clients, after_diagnosis)
    assert seen == ["Possible overfitting"]
    assert not result.errors
    assert [item.node for item in result.execution_trace] == [
        "diagnosis", "research", "modification", "evaluation",
    ]
    assert [item.note.split(":", 1)[0] for item in result.execution_trace] == [
        "executed", "executed", "executed", "skipped",
    ]
    assert isinstance(result.messages[0], AIMessage)
    assert isinstance(result.messages[1], ToolMessage)
    assert result.messages[0].tool_calls[0]["id"] == result.messages[1].tool_call_id
    tool_payload = json.loads(result.messages[1].content)
    source = tool_payload["sources"][0]
    assert source["source_id"] == "keras_dropout_c0"
    assert source["source_reference"] == "https://keras.io/api/layers/regularization_layers/dropout/"
    final_messages = clients[1].return_value.with_structured_output.return_value.invoke.call_args.args[0]
    assert final_messages[-1].tool_call_id == "call_research_1"
    assert json.loads(final_messages[1].content)["sources"] == tool_payload["sources"]
    assert result.research_evidence[0].source.startswith("keras_dropout_c0 |")
    mod_payload = json.loads(clients[2].return_value.with_structured_output.return_value.invoke.call_args.args[0][1].content)
    assert mod_payload["research_evidence"][0]["source"] == result.research_evidence[0].source
    assert result.proposed_modifications[0].research_evidence_index == 0
    assert result.experiment_history == [] and result.current_experiment == 0
    clients[3].assert_not_called()
    assert DoctorState.model_validate_json(result.model_dump_json()) == result


def test_missing_diagnosis_skips_retrieval_and_downstream_models() -> None:
    clients = _clients(diagnosis_findings=False)
    retriever = MagicMock()
    result = _invoke(clients, retriever)
    retriever.assert_not_called()
    for client in clients[1:]:
        client.assert_not_called()
    assert not result.research_evidence and not result.proposed_modifications


@pytest.mark.parametrize("bad_tool", ["run_shell", "get_verified_diagnostic_observations"])
def test_missing_retrieval_evidence_cannot_reach_modification(bad_tool: str) -> None:
    clients = _clients(tool_name=bad_tool)
    retriever = MagicMock()
    result = _invoke(clients, retriever)
    retriever.assert_not_called()
    clients[2].assert_not_called()
    assert not result.research_evidence and not result.proposed_modifications


def test_retrieval_failure_keeps_valid_diagnosis_and_sanitizes_error() -> None:
    clients = _clients()

    def broken(state: DoctorState):
        raise RuntimeError("secret-store-path")

    result = _invoke(clients, broken)
    assert result.diagnosis_findings[0].issue == "Possible overfitting"
    assert result.errors and "secret-store-path" not in result.model_dump_json()
    clients[2].assert_not_called()
    assert not result.research_evidence and not result.proposed_modifications


def test_empty_vector_index_yields_no_research_or_modification(tmp_path: Path) -> None:
    store = ResearchVectorStore(
        DemoFakeEmbeddings(), model_id="empty-tool-test-fake-v1", dimension=8,
        persist_directory=tmp_path, collection_name="empty_tool_collection",
    )
    clients = _clients()
    result = _invoke(clients, DiagnosisRetriever(store))
    assert result.warnings and not result.research_evidence
    clients[1].return_value.with_structured_output.assert_not_called()
    clients[2].assert_not_called()


def test_no_relevant_vector_result_yields_no_recommendation(tmp_path: Path) -> None:
    clients = _clients()
    result = _invoke(clients, DiagnosisRetriever(_store(tmp_path), max_distance=0.0))
    assert result.warnings and not result.research_evidence
    clients[1].return_value.with_structured_output.assert_not_called()
    clients[2].assert_not_called()
