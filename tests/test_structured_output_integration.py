"""Task 12: rejected structured output cannot become trusted downstream state."""

from __future__ import annotations

from scripts.demo_integrated import DEMO_SOURCES, mocked_clients, synthetic_state

from neural_network_doctor.graph.integrated_workflow import invoke_integrated_graph
from neural_network_doctor.graph.state import DoctorState


def _run(clients, *, with_history: bool = False, state: DoctorState | None = None):
    initial = state or synthetic_state(with_history=with_history)
    result = invoke_integrated_graph(
        initial,
        research_sources=DEMO_SOURCES,
        diagnosis_client_factory=lambda: clients[0],
        research_client_factory=lambda: clients[1],
        modification_client_factory=lambda: clients[2],
        evaluation_client_factory=lambda: clients[3],
    )
    calls = tuple(client.with_structured_output.return_value.invoke.call_count for client in clients)
    return initial, result, calls


def test_missing_diagnosis_field_blocks_research_and_modification() -> None:
    clients = mocked_clients()
    clients[0].with_structured_output.return_value.invoke.return_value = {
        "summary": "No finding was supplied."
    }
    _, result, calls = _run(clients)
    assert result.diagnosis_findings == []
    assert result.research_evidence == []
    assert result.proposed_modifications == []
    assert calls == (1, 0, 0, 0)
    assert any(error.startswith("Diagnosis: ") for error in result.errors)
    assert "No finding was supplied." not in " ".join(result.errors)


def test_schema_valid_diagnosis_reasoning_is_preserved_for_downstream_agents() -> None:
    clients = mocked_clients()
    clients[0].with_structured_output.return_value.invoke.return_value = {
        "findings": [{
            "issue": "Possible overfitting",
            "evidence": "Latest evaluation validation accuracy is 0.99.",
            "certainty": "suspected",
        }],
        "summary": "The latest evaluation may indicate a gap.",
    }
    _, result, calls = _run(clients)
    assert calls == (1, 1, 1, 0)
    assert result.diagnosis_findings[0].evidence == "Latest evaluation validation accuracy is 0.99."
    assert result.research_evidence
    assert not any(error.startswith("Diagnosis: ") for error in result.errors)


def test_invalid_research_quote_preserves_diagnosis_and_blocks_modification() -> None:
    clients = mocked_clients()
    response = clients[1].with_structured_output.return_value.invoke.return_value
    response["recommendations"][0]["supporting_quote"] = "a fabricated exact quotation"
    _, result, calls = _run(clients)
    assert calls == (1, 1, 0, 0)
    assert len(result.diagnosis_findings) == 1
    assert result.research_evidence == []
    assert result.proposed_modifications == []
    assert any(error.startswith("Research: ") for error in result.errors)


def test_invalid_modification_parameters_cannot_enter_future_engine_state() -> None:
    clients = mocked_clients()
    response = clients[2].with_structured_output.return_value.invoke.return_value
    response["proposals"][0]["parameters"] = {"rate": True}
    _, result, calls = _run(clients)
    assert calls == (1, 1, 1, 0)
    assert len(result.diagnosis_findings) == 1
    assert len(result.research_evidence) == 1
    assert result.proposed_modifications == []
    assert any(error.startswith("Modification: ") for error in result.errors)


def test_contradictory_evaluation_prose_cannot_change_python_verified_values() -> None:
    clients = mocked_clients()
    response = clients[3].with_structured_output.return_value.invoke.return_value
    response["summary"] = "Validation accuracy reached 0.99."
    initial, result, calls = _run(clients, with_history=True)
    assert calls == (1, 1, 1, 1)
    assert not any(error.startswith("Evaluation: ") for error in result.errors)
    assert result.evaluation_summary == "Validation accuracy reached 0.99."
    assert result.evaluation_decision == "continue"
    assert result.best_validation_score == 0.79
    assert result.best_model_ref == "synthetic-existing-experiment.keras"
    assert result.current_experiment == initial.current_experiment
    assert result.experiment_history == initial.experiment_history
    assert DoctorState.model_validate_json(result.model_dump_json()) == result


def test_exhausted_budget_overrides_model_continue_decision() -> None:
    clients = mocked_clients()
    initial = synthetic_state(with_history=True).with_updates(max_experiments=1)
    _, result, calls = _run(clients, state=initial)
    assert calls == (1, 1, 1, 1)
    assert result.evaluation_decision == "stop"
    assert result.best_validation_score == 0.79
    assert result.current_experiment == initial.current_experiment
    assert result.experiment_history == initial.experiment_history

