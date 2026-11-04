"""Task 2A tests for validated, serializable shared state."""

import math

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError
import pytest

from neural_network_doctor.graph.state import (
    DiagnosisFinding,
    DoctorState,
    ExperimentResult,
    ModificationProposal,
    OptimizationObjective,
    ResearchEvidence,
)
from neural_network_doctor.utils.metrics import MetricHistory, StandardMetrics


def test_minimal_state_has_no_fabricated_results() -> None:
    state = DoctorState()

    assert state.max_experiments == 3
    assert state.current_experiment == 0
    assert state.model_ref is None
    assert state.optimization_objective is None
    assert state.baseline_metrics is None
    assert state.experiment_history == []
    assert state.best_model_ref is None
    assert state.best_validation_score is None
    assert state.messages == []


def test_valid_inputs_and_metrics() -> None:
    state = DoctorState(
        model_ref="saved/model.keras",
        architecture_summary="Two dense layers",
        training_history=MetricHistory(
            training_loss=[0.8, 0.5], validation_accuracy=[0.4, 0.7]
        ),
        evaluation_metrics=StandardMetrics(
            validation_accuracy=0.68, validation_loss=0.55
        ),
        dataset_ref="dataset-1",
        dataset_summary="100 labeled examples",
        optimization_objective=OptimizationObjective(
            metric_name="validation_loss", direction="minimize"
        ),
        baseline_metrics=StandardMetrics(
            validation_loss=0.6, validation_accuracy=0.65
        ),
    )

    assert state.optimization_objective.direction == "minimize"
    assert state.training_history.validation_accuracy[-1] == 0.7
    assert state.baseline_metrics.validation_loss == 0.6


@pytest.mark.parametrize("counter", [-1, True, "1"])
def test_invalid_experiment_counter_is_rejected(counter: object) -> None:
    with pytest.raises(ValidationError, match="current_experiment"):
        DoctorState(current_experiment=counter)


@pytest.mark.parametrize("limit", [0, -1, True, "3"])
def test_invalid_experiment_limit_is_rejected(limit: object) -> None:
    with pytest.raises(ValidationError, match="max_experiments"):
        DoctorState(max_experiments=limit)


def test_counter_cannot_exceed_limit() -> None:
    with pytest.raises(ValidationError, match="current_experiment cannot exceed"):
        DoctorState(current_experiment=4, max_experiments=3)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_nonfinite_metrics_are_rejected(invalid: float) -> None:
    with pytest.raises(ValidationError, match="baseline_metrics"):
        DoctorState(baseline_metrics={"validation_loss": invalid})
    with pytest.raises(ValidationError, match="training_history"):
        DoctorState(training_history={"training_loss": [invalid]})
    with pytest.raises(ValidationError, match="best_validation_score"):
        DoctorState(best_validation_score=invalid)


@pytest.mark.parametrize("invalid", [-0.01, 1.01])
def test_accuracy_metrics_use_zero_to_one_scale(invalid: float) -> None:
    with pytest.raises(ValidationError, match="validation_accuracy"):
        DoctorState(baseline_metrics={"validation_accuracy": invalid})
    with pytest.raises(ValidationError, match="validation_accuracy"):
        DoctorState(training_history={"validation_accuracy": [invalid, 0.5]})
    with pytest.raises(ValidationError, match="validation_accuracy"):
        DoctorState(
            current_experiment=1,
            experiment_history=[
                ExperimentResult(
                    experiment_number=1,
                    validation_metrics={"validation_accuracy": invalid},
                )
            ],
        )


def test_objective_direction_respects_accuracy_and_loss() -> None:
    with pytest.raises(ValidationError, match="validation_loss must be minimized"):
        OptimizationObjective(metric_name="validation_loss", direction="maximize")
    with pytest.raises(ValidationError, match="validation_accuracy must be maximized"):
        OptimizationObjective(metric_name="validation_accuracy", direction="minimize")
    assert OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    with pytest.raises(ValidationError, match="metric_name"):
        OptimizationObjective(metric_name="custom_accuracy", direction="maximize")


def test_invalid_input_types_have_useful_validation_errors() -> None:
    with pytest.raises(ValidationError, match="model_ref"):
        DoctorState(model_ref=123)
    with pytest.raises(ValidationError, match="dataset_ref"):
        DoctorState(dataset_ref={"data": "large object"})
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DoctorState(unknown_input="value")


def test_diagnosis_preserves_evidence_and_certainty() -> None:
    finding = DiagnosisFinding(
        issue="Possible overfitting",
        evidence="Validation loss rises while training loss falls",
    )
    state = DoctorState(diagnosis_findings=[finding])

    assert state.diagnosis_findings[0].certainty == "suspected"
    assert "Validation loss" in state.diagnosis_findings[0].evidence


def test_research_evidence_keeps_source() -> None:
    evidence = ResearchEvidence(
        source="https://example.org/troubleshooting",
        recommendation="Consider early stopping",
    )
    state = DoctorState(research_evidence=[evidence])

    assert state.research_evidence[0].source == evidence.source


def test_supported_proposals_keep_typed_parameters() -> None:
    proposal = ModificationProposal(
        kind="early_stopping",
        parameters={"patience": 3, "restore_best_weights": True},
        rationale="Validation loss has stopped improving",
    )
    state = DoctorState(proposed_modifications=[proposal])

    assert state.proposed_modifications[0].parameters["patience"] == 3
    assert state.proposed_modifications[0].parameters["restore_best_weights"] is True
    with pytest.raises(ValidationError, match="kind"):
        ModificationProposal(kind="execute_python", rationale="unsafe")
    with pytest.raises(ValidationError, match="parameters"):
        ModificationProposal(
            kind="learning_rate", parameters={"rate": math.inf}, rationale="test"
        )


def test_valid_experiment_result_and_best_score() -> None:
    state = DoctorState(
        optimization_objective=OptimizationObjective(
            metric_name="validation_accuracy", direction="maximize"
        ),
        baseline_metrics={"validation_accuracy": 0.6},
        current_experiment=1,
        experiment_history=[
            ExperimentResult(
                experiment_number=1,
                validation_metrics={
                    "validation_accuracy": 0.72,
                    "validation_loss": 0.5,
                },
                model_ref="model-experiment-1.keras",
            )
        ],
        best_model_ref="model-experiment-1.keras",
        best_validation_score=0.72,
        evaluation_findings=["Validation accuracy improved over baseline"],
        evaluation_decision="stop",
    )

    assert state.experiment_history[0].validation_metrics.validation_accuracy == 0.72
    assert state.best_validation_score == 0.72
    assert state.evaluation_decision == "stop"


def test_best_accuracy_score_respects_objective_scale() -> None:
    with pytest.raises(ValidationError, match="best_validation_score must be on a 0–1 scale"):
        DoctorState(
            optimization_objective=OptimizationObjective(
                metric_name="validation_accuracy", direction="maximize"
            ),
            best_validation_score=1.2,
        )


def test_history_rejects_future_and_duplicate_experiments() -> None:
    first = ExperimentResult(
        experiment_number=1, validation_metrics={"validation_loss": 0.5}
    )
    duplicate = ExperimentResult(
        experiment_number=1, validation_metrics={"validation_loss": 0.4}
    )
    with pytest.raises(ValidationError, match="experiment_history"):
        DoctorState(current_experiment=0, experiment_history=[first])
    with pytest.raises(ValidationError, match="numbers must increase"):
        DoctorState(current_experiment=2, experiment_history=[first, duplicate])


def test_json_round_trip_preserves_results_and_message_types() -> None:
    state = DoctorState(
        model_ref="model.keras",
        optimization_objective=OptimizationObjective(
            metric_name="validation_loss", direction="minimize"
        ),
        diagnosis_findings=[DiagnosisFinding(issue="Overfitting", evidence="Metric gap")],
        research_evidence=[
            ResearchEvidence(source="paper-1", recommendation="Use regularization")
        ],
        proposed_modifications=[
            ModificationProposal(
                kind="dropout", parameters={"rate": 0.2}, rationale="Reduce overfitting"
            )
        ],
        current_experiment=1,
        experiment_history=[
            ExperimentResult(
                experiment_number=1, validation_metrics={"validation_loss": 0.5}
            )
        ],
        messages=[
            HumanMessage(content="Investigate model"),
            AIMessage(
                content="Inspecting",
                tool_calls=[{"name": "inspect", "args": {"model": "model.keras"}, "id": "call-1"}],
            ),
            ToolMessage(content="Two layers", tool_call_id="call-1"),
        ],
    )

    restored = DoctorState.model_validate_json(state.model_dump_json())

    assert restored == state
    assert [type(message) for message in restored.messages] == [
        HumanMessage, AIMessage, ToolMessage
    ]
    assert restored.messages[1].tool_calls[0]["name"] == "inspect"


def test_missing_optional_inputs_and_list_defaults_are_independent() -> None:
    first = DoctorState()
    second = DoctorState()
    updated = first.with_updates(
        messages=[HumanMessage(content="First conversation")],
        warnings=["No history supplied"],
    )

    assert second.model_ref is None
    assert second.dataset_ref is None
    assert second.messages == []
    assert second.warnings == []
    assert first.messages == []
    assert updated.messages[0].content == "First conversation"


def test_direct_field_assignment_is_rejected_without_changing_state() -> None:
    state = DoctorState()

    with pytest.raises(ValidationError, match="frozen"):
        state.current_experiment = 4

    assert state.current_experiment == 0
    assert state.max_experiments == 3


def test_controlled_update_validates_and_preserves_existing_data() -> None:
    original = DoctorState(
        model_ref="baseline.keras",
        baseline_metrics={"validation_accuracy": 0.6},
        messages=[HumanMessage(content="Improve validation accuracy")],
    )
    updated = original.with_updates(
        current_experiment=1,
        experiment_history=[
            ExperimentResult(
                experiment_number=1,
                validation_metrics={"validation_accuracy": 0.7},
            )
        ],
        stage="evaluation",
    )

    assert updated.model_ref == "baseline.keras"
    assert updated.baseline_metrics.validation_accuracy == 0.6
    assert isinstance(updated.messages[0], HumanMessage)
    assert original.current_experiment == 0
    assert original.experiment_history == []
    with pytest.raises(ValidationError, match="current_experiment cannot exceed"):
        original.with_updates(current_experiment=4)
